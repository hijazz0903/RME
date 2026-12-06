import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """Causal dilated residual block following Bai et al. (2018) [3]."""

    def __init__(self, n_inputs: int, n_outputs: int, kernel_size: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.norm = nn.LayerNorm(n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        out = self.drop1(self.relu1(self.chomp1(self.conv1(x))))
        out = self.drop2(self.relu2(self.chomp2(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        out = out + res
        # LayerNorm over channel dim
        out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        return out


class TCN(nn.Module):
    """Temporal Convolutional Network (2 causal dilated residual blocks)."""

    def __init__(self, dim: int, num_levels: int = 2, kernel_size: int = 2, dropout: float = 0.1):
        super().__init__()
        layers = []
        for i in range(num_levels):
            dilation = 2 ** i
            layers.append(TemporalBlock(dim, dim, kernel_size=kernel_size, dilation=dilation, dropout=dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D) -> (B, D, L) -> (B, L, D)
        return self.network(x.transpose(1, 2)).transpose(1, 2)


class HTPathEncoder(nn.Module):
    """
    Section 3.5: Time-Decayed Head-to-Tail Path Encoding (Eqs. 8-13) +
    Multi-path Aggregation (Section 4.3.2 & Table 5).
    """

    def __init__(
        self,
        dim: int,
        max_paths: int = 8,
        ht_agg: str = "len-weight",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.max_paths = max_paths
        self.ht_agg = ht_agg

        self.tcn = TCN(dim, num_levels=2, kernel_size=2, dropout=dropout)

        # Self-attention over intra-path steps (Eqs. 10-12)
        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)

        # Multi-path aggregation modules for Table 5 ablations
        if ht_agg == "concat":
            self.concat_proj = nn.Linear(max_paths * dim, dim)
        elif ht_agg == "self-attn":
            self.p_Wq = nn.Linear(dim, dim, bias=False)
            self.p_Wk = nn.Linear(dim, dim, bias=False)
            self.p_Wv = nn.Linear(dim, dim, bias=False)
        elif ht_agg == "attn":
            self.path_attn = nn.Sequential(
                nn.Linear(dim, dim // 2),
                nn.Tanh(),
                nn.Linear(dim // 2, 1, bias=False),
            )
        elif ht_agg == "w-mean":
            # Fixed non-learnable static decreasing weights across path slots
            w = torch.tensor([1.0 / (i + 1) for i in range(max_paths)], dtype=torch.float32)
            self.register_buffer("fixed_weights", w)

    def forward(
        self,
        rel_emb_table: nn.Embedding,
        path_rels: torch.Tensor,   # (B, M, K) long
        path_dts: torch.Tensor,    # (B, M, K) float/long
        path_lens: torch.Tensor,   # (B, M) long
        decay_lambda: float,
    ) -> torch.Tensor:
        B, M, K = path_rels.shape
        device = path_rels.device
        d = self.dim

        # Mask of valid hops within each path
        pos = torch.arange(K, device=device).view(1, 1, K)
        hop_mask = pos < path_lens.unsqueeze(-1)  # (B, M, K) bool
        path_valid = path_lens > 0                # (B, M) bool

        # Eq. (8): p_{ht,i} = gamma_i * RelEmb(r_i), gamma_i = lambda^(T - tau_i)
        emb = rel_emb_table(path_rels)            # (B, M, K, D)
        gamma = (decay_lambda ** path_dts.float()).unsqueeze(-1)  # (B, M, K, 1)
        p_ht = emb * gamma * hop_mask.unsqueeze(-1).float()       # (B, M, K, D)

        # Flatten only valid paths for TCN + intra-path self-attention (saves compute!)
        flat_valid = path_valid.view(-1)  # (B*M,)
        h_paths = torch.zeros(B * M, d, device=device, dtype=p_ht.dtype)

        if flat_valid.any():
            p_v = p_ht.view(B * M, K, d)[flat_valid]          # (Nv, K, D)
            hm_v = hop_mask.view(B * M, K)[flat_valid]        # (Nv, K)
            lens_v = path_lens.view(-1)[flat_valid].float()   # (Nv,)

            # Eq. (9): h_ht^TCN = TCN([p_{ht,1}, ..., p_{ht,k}])
            h_tcn = self.tcn(p_v) * hm_v.unsqueeze(-1).float()  # (Nv, K, D)

            # Eqs. (10)-(12): intra-path self-attention with Mask(i, j)
            Q = self.W_q(h_tcn)
            K_mat = self.W_k(h_tcn)
            V = self.W_v(h_tcn)
            attn_scores = torch.bmm(Q, K_mat.transpose(1, 2)) / math.sqrt(d)  # (Nv, K, K)
            # Mask invalid key positions j
            key_mask = ~hm_v.unsqueeze(1)  # (Nv, 1, K)
            attn_scores = attn_scores.masked_fill(key_mask, -1e9)
            attn_weights = F.softmax(attn_scores, dim=-1)
            a_ht = torch.bmm(attn_weights, V)  # (Nv, K, D)

            # Eq. (13): average over valid steps 1..k
            a_ht = a_ht * hm_v.unsqueeze(-1).float()
            h_valid = a_ht.sum(dim=1) / lens_v.unsqueeze(-1).clamp(min=1.0)  # (Nv, D)
            h_paths[flat_valid] = h_valid

        h_paths = h_paths.view(B, M, d)  # (B, M, D)
        pv_f = path_valid.float()        # (B, M)

        # Aggregate across M paths per query (Section 4.3.2 & Table 5)
        if self.ht_agg == "len-weight":
            # Weight each valid path by reciprocal of path length: w_m = (1 / len_m) / sum(1 / len_j)
            inv_len = torch.where(path_valid, 1.0 / path_lens.float().clamp(min=1.0), torch.zeros_like(pv_f))
            denom = inv_len.sum(dim=1, keepdim=True).clamp(min=1e-8)
            w = inv_len / denom  # (B, M)
            h_ht = (h_paths * w.unsqueeze(-1)).sum(dim=1)
        elif self.ht_agg == "mean":
            denom = pv_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            h_ht = (h_paths * pv_f.unsqueeze(-1)).sum(dim=1) / denom
        elif self.ht_agg == "concat":
            h_ht = self.concat_proj(h_paths.reshape(B, M * d))
            # Zero out queries with no paths so gate can detect missing H-T cleanly
            has_any = path_valid.any(dim=1, keepdim=True).float()
            h_ht = h_ht * has_any
        elif self.ht_agg == "w-mean":
            w_raw = self.fixed_weights.unsqueeze(0) * pv_f
            denom = w_raw.sum(dim=1, keepdim=True).clamp(min=1e-8)
            w = w_raw / denom
            h_ht = (h_paths * w.unsqueeze(-1)).sum(dim=1)
        elif self.ht_agg == "attn":
            scores = self.path_attn(h_paths).squeeze(-1)  # (B, M)
            scores = scores.masked_fill(~path_valid, -1e9)
            w = F.softmax(scores, dim=-1) * pv_f
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-8)
            h_ht = (h_paths * w.unsqueeze(-1)).sum(dim=1)
        elif self.ht_agg == "self-attn":
            Qp = self.p_Wq(h_paths)
            Kp = self.p_Wk(h_paths)
            Vp = self.p_Wv(h_paths)
            sc = torch.bmm(Qp, Kp.transpose(1, 2)) / math.sqrt(d)
            sc = sc.masked_fill(~path_valid.unsqueeze(1), -1e9)
            aw = F.softmax(sc, dim=-1)
            out = torch.bmm(aw, Vp) * pv_f.unsqueeze(-1)
            denom = pv_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            h_ht = out.sum(dim=1) / denom
        else:
            raise ValueError(f"Unknown ht_agg: {self.ht_agg}")

        return h_ht


class SharedPathEncoder(nn.Module):
    """
    Section 3.4 & 3.5 (Eqs. 2-7, 14-15):
    Exact GPU EmbeddingBag pooling over P_hh(tau_k) and P_tt(tau_k),
    time-decayed by gamma_k = lambda^(t_q - tau_k), chronologically ordered,
    and independently encoded via TCN_hh and TCN_tt.
    """

    def __init__(self, dim: int, num_e: int, num_t: int, csr: dict, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_e = num_e
        self.num_t = num_t

        self.register_buffer("hh_offsets", torch.from_numpy(csr["hh_offsets"]).long())
        self.register_buffer("hh_rels", torch.from_numpy(csr["hh_rels"]).long())
        self.register_buffer("hh_weights", torch.from_numpy(csr["hh_weights"]).float())

        self.register_buffer("tt_offsets", torch.from_numpy(csr["tt_offsets"]).long())
        self.register_buffer("tt_rels", torch.from_numpy(csr["tt_rels"]).long())
        self.register_buffer("tt_weights", torch.from_numpy(csr["tt_weights"]).float())

        self.tcn_hh = TCN(dim, num_levels=2, kernel_size=2, dropout=dropout)
        self.tcn_tt = TCN(dim, num_levels=2, kernel_size=2, dropout=dropout)

    @staticmethod
    def _pool_slots(
        slots: torch.Tensor,          # (N,) long, -1 for invalid timestamp (< 0)
        offsets: torch.Tensor,        # (num_slots + 1,) long
        rels: torch.Tensor,           # (nnz,) long
        weights: torch.Tensor,        # (nnz,) float
        emb_weight: torch.Tensor,     # (V, D)
    ) -> torch.Tensor:
        device = slots.device
        N = slots.numel()
        D = emb_weight.shape[1]

        valid_slot = slots >= 0
        safe_slots = slots.clamp(min=0)
        starts = offsets[safe_slots]
        ends = offsets[safe_slots + 1]
        lens = torch.where(valid_slot, ends - starts, torch.zeros_like(starts))

        total = int(lens.sum().item())
        if total == 0:
            return torch.zeros(N, D, device=device, dtype=emb_weight.dtype)

        bag_offsets = torch.zeros(N, dtype=torch.long, device=device)
        if N > 1:
            bag_offsets[1:] = lens[:-1].cumsum(0)

        flat_pos = (
            torch.arange(total, device=device)
            - bag_offsets.repeat_interleave(lens)
            + starts.repeat_interleave(lens)
        )
        flat_rels = rels[flat_pos]
        flat_weights = weights[flat_pos]

        # Note: if the last bag(s) are empty, bag_offsets[-1] == total, which PyTorch
        # F.embedding_bag handles cleanly and outputs zero vector!
        pooled = F.embedding_bag(
            flat_rels,
            emb_weight,
            bag_offsets,
            mode="sum",
            per_sample_weights=flat_weights,
        )
        return pooled

    def forward(
        self,
        rel_emb_weight: torch.Tensor,
        e_s: torch.Tensor,       # (B,) long
        e_o: torch.Tensor,       # (B,) long
        t_q: torch.Tensor,       # (B,) long
        history_len: int,
        decay_lambda: float,
    ):
        B = e_s.shape[0]
        L = history_len
        device = e_s.device

        # Chronological timestamps: tau_1 = t_q - L, ..., tau_L = t_q - 1
        # Corresponding dt = t_q - tau_k = L, L-1, ..., 1
        dts = torch.arange(L, 0, -1, device=device)  # [L, L-1, ..., 1]
        tau = t_q.unsqueeze(1) - dts.unsqueeze(0)    # (B, L)
        valid_t = tau >= 0

        hh_slots = torch.where(valid_t, tau * self.num_e + e_s.unsqueeze(1), torch.full_like(tau, -1))
        tt_slots = torch.where(valid_t, tau * self.num_e + e_o.unsqueeze(1), torch.full_like(tau, -1))

        # Pool P_hh and P_tt across all B * L slots in one GPU call each
        p_hh = self._pool_slots(
            hh_slots.reshape(-1), self.hh_offsets, self.hh_rels, self.hh_weights, rel_emb_weight
        ).view(B, L, self.dim)
        p_tt = self._pool_slots(
            tt_slots.reshape(-1), self.tt_offsets, self.tt_rels, self.tt_weights, rel_emb_weight
        ).view(B, L, self.dim)

        # Eqs. (4)-(5): exponential time decay gamma_k = lambda^(t_q - tau_k)
        gamma = (decay_lambda ** dts.float()).view(1, L, 1)  # (1, L, 1)
        V_hh = p_hh * gamma  # (B, L, D)
        V_tt = p_tt * gamma  # (B, L, D)

        # Eqs. (14)-(15): independent TCNs, take causal final step
        h_h = self.tcn_hh(V_hh)[:, -1, :]  # (B, D)
        h_t = self.tcn_tt(V_tt)[:, -1, :]  # (B, D)
        return h_h, h_t


class GatedAggregation(nn.Module):
    """
    Section 3.6: Gated Relation Graph Information Aggregation (Eqs. 16-17)
    + Table 4 ablation strategies: 'gate', 'main', 'mean', 'concat'.
    """

    def __init__(self, dim: int, fusion_mode: str = "gate"):
        super().__init__()
        self.fusion_mode = fusion_mode
        if fusion_mode == "gate":
            self.gate_linear = nn.Linear(3 * dim, dim)
        elif fusion_mode == "concat":
            self.concat_linear = nn.Linear(3 * dim, dim)
        elif fusion_mode in ("main", "mean"):
            pass
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    def forward(self, h_ht: torch.Tensor, h_h: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        if self.fusion_mode == "gate":
            # Eq. (16): g = sigmoid(W_g [h_ht || h_h || h_t] + b_g)
            g = torch.sigmoid(self.gate_linear(torch.cat([h_ht, h_h, h_t], dim=-1)))
            # Eq. (17): h_fused = g * h_ht + (1 - g) * (h_h + h_t)
            return g * h_ht + (1.0 - g) * (h_h + h_t)
        elif self.fusion_mode == "main":
            return h_ht
        elif self.fusion_mode == "mean":
            return (h_ht + h_h + h_t) / 3.0
        elif self.fusion_mode == "concat":
            return self.concat_linear(torch.cat([h_ht, h_h, h_t], dim=-1))


class RME(nn.Module):
    """
    Relational Multi-Path Enhancement Network (CIKM '25).
    """

    def __init__(
        self,
        num_r_total: int,
        num_e: int,
        num_t: int,
        csr: dict,
        dim: int = 256,
        history_len: int = 3,
        decay_lambda: float = 0.9,
        max_paths: int = 8,
        fusion_mode: str = "gate",
        ht_agg: str = "len-weight",
        dropout: float = 0.1,
        tie_decoder: bool = False,
    ):
        super().__init__()
        self.num_r_total = num_r_total
        self.pad_rel = num_r_total
        self.dim = dim
        self.history_len = history_len
        self.decay_lambda = decay_lambda
        self.tie_decoder = tie_decoder

        # Relation embedding table (last index = PAD_REL with zero vector)
        self.rel_emb = nn.Embedding(num_r_total + 1, dim, padding_idx=self.pad_rel)

        # Module 3a: Time-Decayed H-T Path Encoder
        self.ht_encoder = HTPathEncoder(
            dim=dim, max_paths=max_paths, ht_agg=ht_agg, dropout=dropout
        )
        # Module 2 & 3b: Shared-Head & Shared-Tail Path Extractor + TCN Encoder
        self.shared_encoder = SharedPathEncoder(
            dim=dim, num_e=num_e, num_t=num_t, csr=csr, dropout=dropout
        )
        # Module 4: Gated Relation Graph Information Aggregation
        self.fusion = GatedAggregation(dim=dim, fusion_mode=fusion_mode)

        # Module 5: Attention Decoder relation matrix R in R^{|R| x d} (Section 3.7, Eq. 18)
        if not tie_decoder:
            self.decoder_R = nn.Parameter(torch.empty(num_r_total, dim))
        else:
            self.decoder_R = None
        self.use_decoder_bias = False
        self.decoder_bias = nn.Parameter(torch.zeros(num_r_total)) if self.use_decoder_bias else None

        self._init_parameters()

    def _init_parameters(self):
        """Xavier initialization (Section 4.1.3)."""
        for name, p in self.named_parameters():
            if "bias" in name or "norm" in name:
                if "weight" in name:
                    nn.init.ones_(p)
                else:
                    nn.init.zeros_(p)
            elif p.dim() >= 2:
                nn.init.xavier_uniform_(p)
        # Ensure PAD_REL row stays zero
        with torch.no_grad():
            self.rel_emb.weight[self.pad_rel].zero_()

    def forward(
        self,
        e_s: torch.Tensor,        # (B,)
        e_o: torch.Tensor,        # (B,)
        t_q: torch.Tensor,        # (B,)
        path_rels: torch.Tensor,  # (B, M, K)
        path_dts: torch.Tensor,   # (B, M, K)
        path_lens: torch.Tensor,  # (B, M)
    ) -> torch.Tensor:
        # 1. Encode Head-to-Tail paths
        h_ht = self.ht_encoder(
            self.rel_emb, path_rels, path_dts, path_lens, self.decay_lambda
        )
        # 2. Encode Shared-Head and Shared-Tail paths
        h_h, h_t = self.shared_encoder(
            self.rel_emb.weight, e_s, e_o, t_q, self.history_len, self.decay_lambda
        )
        # 3. Gated Aggregation
        h_fused = self.fusion(h_ht, h_h, h_t)

        # 4. Attention Decoding (Eq. 18): Score(h_fused, r) = (h_fused^T R_r) / sqrt(d)
        R_mat = self.rel_emb.weight[:self.num_r_total] if self.tie_decoder else self.decoder_R
        scores = torch.matmul(h_fused, R_mat.t()) / math.sqrt(self.dim)
        if self.decoder_bias is not None:
            scores = scores + self.decoder_bias
        return scores

    def compute_loss(
        self,
        scores: torch.Tensor,     # (B, |R|)
        target_r: torch.Tensor,   # (B,)
        neg_rels: torch.Tensor = None,  # (B, K_neg) with pad_rel for invalid
        neg_weight: float = 1.0,
    ) -> torch.Tensor:
        """
        Eq. (20):
        L = - (1/N) sum_i [ log p(r_i^* | Q_i) + (1/|K|) sum_{r in R_neg^i} log(1 - p(r | Q_i)) ]
        """
        log_probs = F.log_softmax(scores, dim=-1)
        pos_loss = F.nll_loss(log_probs, target_r, reduction="none")  # (B,)

        if neg_rels is not None and neg_weight > 0.0:
            probs = log_probs.exp()
            valid_neg = (neg_rels < self.num_r_total) & (neg_rels != target_r.unsqueeze(1))
            safe_neg = neg_rels.clamp(min=0, max=self.num_r_total - 1)
            neg_p = probs.gather(1, safe_neg)  # (B, K_neg)
            neg_term = -torch.log((1.0 - neg_p).clamp(min=1e-6)) * valid_neg.float()
            denom = valid_neg.float().sum(dim=1).clamp(min=1.0)
            neg_loss = (neg_term.sum(dim=1) / denom) * (valid_neg.any(dim=1).float())
            return (pos_loss + neg_weight * neg_loss).mean()

        return pos_loss.mean()
