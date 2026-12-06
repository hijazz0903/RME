import torch
import numpy as np
from rme.dataset import load_raw_tkg, build_snapshot_csr, extract_or_load_paths
from rme.model import RME

def analyze_gates_and_cases():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for ds, ckpt in [("YAGO", "checkpoints/yago_main.pt"), ("ICEWS14", "checkpoints/icews14_main.pt")]:
        tkg = load_raw_tkg(ds)
        csr = build_snapshot_csr(tkg)
        pd = extract_or_load_paths(tkg, history_len=3)
        m = RME(tkg["num_r_total"], tkg["num_e"], tkg["num_t"], csr).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()

        q = tkg["test"]
        es = torch.from_numpy(q[:, 0]).long().to(device)
        rg = torch.from_numpy(q[:, 1]).long().to(device)
        eo = torch.from_numpy(q[:, 2]).long().to(device)
        tq = torch.from_numpy(q[:, 3]).long().to(device)
        pr = torch.from_numpy(pd["test_path_rels"]).long().to(device)
        pdt = torch.from_numpy(pd["test_path_dts"]).long().to(device)
        pl = torch.from_numpy(pd["test_path_lens"]).long().to(device)

        with torch.no_grad():
            h_ht = m.ht_encoder(m.rel_emb, pr, pdt, pl, m.decay_lambda)
            h_h, h_t = m.shared_encoder(m.rel_emb.weight, es, eo, tq, m.history_len, m.decay_lambda)
            g = torch.sigmoid(m.fusion.gate_linear(torch.cat([h_ht, h_h, h_t], dim=-1)))
            scores = m(es, eo, tq, pr, pdt, pl)
            _, idx = torch.sort(scores, dim=1, descending=True)
            ranks = (torch.nonzero(idx == rg.view(-1, 1), as_tuple=False)[:, 1] + 1).float()

        has_ht = (pl[:, 0] > 0)
        has_1hop = (pl[:, 0] == 1)
        has_multihop_only = has_ht & (~has_1hop)
        no_ht = ~has_ht

        print(f"\n=== Gate & Breakdown Analysis: {ds} ===")
        print(f"  Overall (N={len(q):,}): MRR={(1/ranks).mean():.4f} H@1={(ranks<=1).float().mean():.4f} | mean(g)={g.mean():.4f}")
        for label, mask in [
            ("1-hop H-T present", has_1hop),
            ("Multi-hop H-T only (>=2 hop)", has_multihop_only),
            ("No H-T path (H-H/T-T only)", no_ht),
        ]:
            cnt = int(mask.sum().item())
            if cnt > 0:
                print(f"  {label:30s} (n={cnt:5d}, {cnt/len(q)*100:5.1f}%): "
                      f"MRR={(1/ranks[mask]).mean():.4f} H@1={(ranks[mask]<=1).float().mean():.4f} | "
                      f"mean(g)={g[mask].mean():.4f}")

if __name__ == "__main__":
    analyze_gates_and_cases()
