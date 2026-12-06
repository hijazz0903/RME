import os
import time
import random
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch


DATASET_DIRS = {
    "YAGO": "data/YAGO",
    "ICEWS14": "data/ICEWS14",
    "WIKI": "data/WIKI",
    "GDELT": "data/GDELT_REGCN",
    "GDELT_REGCN": "data/GDELT_REGCN",
    "GDELT_500": "data/GDELT",
}


def load_raw_tkg(dataset_name: str):
    """Load dataset splits with consecutive timestamp indices 0..T-1."""
    data_dir = DATASET_DIRS.get(dataset_name, f"data/{dataset_name}")
    with open(os.path.join(data_dir, "stat.txt")) as f:
        stat = f.read().strip().split()
    num_e, num_r = int(stat[0]), int(stat[1])

    splits = {}
    all_ts = set()
    for sp in ("train", "valid", "test"):
        rows = []
        with open(os.path.join(data_dir, f"{sp}.txt")) as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                s, r, o, t = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                rows.append((s, r, o, t))
                all_ts.add(t)
        splits[sp] = rows

    sorted_ts = sorted(all_ts)
    ts_map = {t: i for i, t in enumerate(sorted_ts)}
    for sp in ("train", "valid", "test"):
        splits[sp] = np.array(
            [(s, r, o, ts_map[t]) for s, r, o, t in splits[sp]], dtype=np.int32
        )

    return {
        "name": dataset_name,
        "num_e": num_e,
        "num_r": num_r,            # original relations
        "num_r_total": 2 * num_r,  # forward + inverse
        "pad_rel": 2 * num_r,
        "num_t": len(sorted_ts),
        "train": splits["train"],
        "valid": splits["valid"],
        "test": splits["test"],
    }


def build_snapshot_csr(tkg: dict, unique_relations: bool = False):
    """
    Build CSR tables indexed by slot = t * num_e + e for exact GPU EmbeddingBag
    computation of P_hh(e, t) (outgoing rels) and P_tt(e, t) (incoming rels).

    Each original quadruple (s, r, o, t) is augmented with inverse (o, r + num_r, s, t).
    """
    num_e = tkg["num_e"]
    num_r = tkg["num_r"]
    num_t = tkg["num_t"]
    num_slots = num_t * num_e

    all_quads = np.concatenate([tkg["train"], tkg["valid"], tkg["test"]], axis=0)
    s = all_quads[:, 0].astype(np.int64)
    r = all_quads[:, 1].astype(np.int64)
    o = all_quads[:, 2].astype(np.int64)
    t = all_quads[:, 3].astype(np.int64)

    # Augmented edges: (src, rel, dst, t)
    src = np.concatenate([s, o])
    dst = np.concatenate([o, s])
    rel = np.concatenate([r, r + num_r])
    ts = np.concatenate([t, t])

    def _build_one(entity_arr, rel_arr, ts_arr):
        slots = ts_arr * num_e + entity_arr
        # Pack (slot, rel) to aggregate counts per (slot, rel)
        num_r_tot = 2 * num_r
        keys = slots * num_r_tot + rel_arr
        uniq_keys, counts = np.unique(keys, return_counts=True)
        u_slots = uniq_keys // num_r_tot
        u_rels = (uniq_keys % num_r_tot).astype(np.int32)

        if unique_relations:
            weights = np.ones_like(counts, dtype=np.float32)
        else:
            weights = counts.astype(np.float32)

        # Normalize weights per slot so sum(weights) == 1 for every non-empty slot
        slot_counts = np.bincount(u_slots, minlength=num_slots)
        offsets = np.zeros(num_slots + 1, dtype=np.int64)
        np.cumsum(slot_counts, out=offsets[1:])

        slot_weight_sums = np.bincount(u_slots, weights=weights, minlength=num_slots)
        norm_weights = (weights / slot_weight_sums[u_slots]).astype(np.float32)

        return offsets, u_rels, norm_weights

    hh_offsets, hh_rels, hh_weights = _build_one(src, rel, ts)
    tt_offsets, tt_rels, tt_weights = _build_one(dst, rel, ts)

    return {
        "hh_offsets": hh_offsets,
        "hh_rels": hh_rels,
        "hh_weights": hh_weights,
        "tt_offsets": tt_offsets,
        "tt_rels": tt_rels,
        "tt_weights": tt_weights,
    }


def _extract_chunk_worker(args):
    """
    Worker function that processes a subset of target timestamps t_q.
    Implements Module 1: Controlled Random Walk (Section 3.3) with exact 1-hop & 2-hop
    coverage plus controlled random walks (termination prob rho) for multi-hop H-T paths
    and hard negative relations R_neg.
    """
    (
        t_list,
        snap_edges_slice,  # dict: t -> list of (s, r, o) original quadruples
        queries_by_t,      # dict: t -> list of (global_idx, s, r, o)
        num_r,
        history_len,
        max_paths,
        max_path_len,
        rho,
        num_walks,
        max_neg,
        seed,
    ) = args

    rng = random.Random(seed)
    pad_rel = 2 * num_r
    total_q = sum(len(queries_by_t[t_q]) for t_q in t_list)
    out_idx = np.empty((total_q,), dtype=np.int32)
    out_pr = np.full((total_q, max_paths, max_path_len), pad_rel, dtype=np.int16)
    out_pd = np.zeros((total_q, max_paths, max_path_len), dtype=np.uint8)
    out_pl = np.zeros((total_q, max_paths), dtype=np.uint8)
    out_nf = np.full((total_q, max_neg), pad_rel, dtype=np.int16)
    out_ni = np.full((total_q, max_neg), pad_rel, dtype=np.int16)
    cursor = 0

    for t_q in t_list:
        q_list = queries_by_t[t_q]
        if not q_list:
            continue

        # Build historical graph over [t_q - history_len, t_q - 1]
        out_adj = defaultdict(list)
        out_map = defaultdict(lambda: defaultdict(list))
        in_map = defaultdict(lambda: defaultdict(list))

        for dt in range(1, history_len + 1):
            tt = t_q - dt
            if tt < 0 or tt not in snap_edges_slice:
                continue
            for s, r, o in snap_edges_slice[tt]:
                r_inv = r + num_r
                out_adj[s].append((o, r, dt))
                out_adj[o].append((s, r_inv, dt))
                out_map[s][o].append((r, dt))
                out_map[o][s].append((r_inv, dt))
                in_map[o][s].append((r, dt))
                in_map[s][o].append((r_inv, dt))

        for g_idx, e_s, r_gt, e_o in q_list:
            # 1) Extract H-T paths from e_s to e_o (forward direction)
            paths = []
            seen_sigs = set()

            # Step 1a: Exact 1-hop H-T paths
            if e_s in out_map and e_o in out_map[e_s]:
                for r1, dt1 in out_map[e_s][e_o]:
                    sig = ((r1, dt1),)
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        paths.append([(r1, dt1)])
                        if len(paths) >= max_paths:
                            break

            # Step 1b: Exact 2-hop H-T paths (meet-in-the-middle)
            if len(paths) < max_paths and max_path_len >= 2 and (e_s in out_map) and (e_o in in_map):
                s_nbrs = out_map[e_s]
                o_in = in_map[e_o]
                if len(s_nbrs) <= len(o_in):
                    common = [m for m in s_nbrs if m in o_in and m != e_s and m != e_o]
                else:
                    common = [m for m in o_in if m in s_nbrs and m != e_s and m != e_o]
                if len(common) > max_paths * 2:
                    common = rng.sample(common, max_paths * 2)
                for mid in common:
                    r1, dt1 = s_nbrs[mid][0]
                    r2, dt2 = o_in[mid][0]
                    sig = ((r1, dt1), (r2, dt2))
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        paths.append([(r1, dt1), (r2, dt2)])
                        if len(paths) >= max_paths:
                            break

            # Step 1c: Controlled Random Walk (termination prob rho) for 3..max_path_len H-T paths
            # AND hard negative relations from prematurely terminated walks
            neg_fwd = []
            neg_fwd_set = {r_gt}
            s_edges = out_adj.get(e_s)
            o_in = in_map.get(e_o)

            if s_edges:
                max_steps_walk = max_path_len
                for _ in range(num_walks):
                    cur = e_s
                    cur_path = []
                    reached = False
                    for step in range(max_steps_walk):
                        if step > 0 and rng.random() < rho:
                            break
                        nbrs = out_adj.get(cur)
                        if not nbrs:
                            break
                        nxt, rel_step, dt_step = nbrs[rng.randrange(len(nbrs))]
                        cur_path.append((rel_step, dt_step))
                        cur = nxt
                        if cur == e_o:
                            reached = True
                            if len(paths) < max_paths:
                                sig = tuple(cur_path)
                                if sig not in seen_sigs:
                                    seen_sigs.add(sig)
                                    paths.append(list(cur_path))
                            break
                        if (
                            len(paths) < max_paths
                            and o_in is not None
                            and len(cur_path) < max_path_len
                            and cur in o_in
                        ):
                            r_end, dt_end = o_in[cur][0]
                            full_p = cur_path + [(r_end, dt_end)]
                            sig = tuple(full_p)
                            if sig not in seen_sigs:
                                seen_sigs.add(sig)
                                paths.append(full_p)
                    if not reached and cur_path and len(neg_fwd) < max_neg:
                        cand_r = cur_path[0][0] if rng.random() < 0.7 else cur_path[-1][0]
                        if cand_r not in neg_fwd_set:
                            neg_fwd_set.add(cand_r)
                            neg_fwd.append(cand_r)
                    if len(paths) >= max_paths and len(neg_fwd) >= max_neg:
                        break

            # Negative samples for inverse query (e_o, ?, e_s, t_q)
            neg_inv = []
            neg_inv_set = {r_gt + num_r}
            o_edges = out_adj.get(e_o)
            if o_edges and max_neg > 1:
                for _ in range(max_neg * 2):
                    nxt, rel_step, _ = o_edges[rng.randrange(len(o_edges))]
                    if nxt != e_s and rel_step not in neg_inv_set:
                        neg_inv_set.add(rel_step)
                        neg_inv.append(rel_step)
                        if len(neg_inv) >= max_neg:
                            break

            # Write directly into contiguous chunk arrays
            out_idx[cursor] = g_idx
            paths.sort(key=len)
            for m, p in enumerate(paths[:max_paths]):
                plen = len(p)
                out_pl[cursor, m] = plen
                for k_i, (rv, dv) in enumerate(p):
                    out_pr[cursor, m, k_i] = rv
                    out_pd[cursor, m, k_i] = dv
            for i_n, rv in enumerate(neg_fwd[:max_neg]):
                out_nf[cursor, i_n] = rv
            for i_n, rv in enumerate(neg_inv[:max_neg]):
                out_ni[cursor, i_n] = rv
            cursor += 1

    return out_idx, out_pr, out_pd, out_pl, out_nf, out_ni


def extract_or_load_paths(
    tkg: dict,
    history_len: int = 3,
    max_paths: int = 8,
    max_path_len: int = 4,
    rho: float = 0.05,
    num_walks: int = 16,
    max_neg: int = 5,
    num_workers: int = 10,
    cache_dir: str = "cache",
    force_recompute: bool = False,
):
    """
    Extract (or load cached) H-T paths and controlled-random-walk hard negatives
    for all train/valid/test quadruples.
    Returns dict with arrays per split plus wall-clock extraction time in seconds.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(
        cache_dir,
        f"{tkg['name']}_L{history_len}_M{max_paths}_K{max_path_len}_W{num_walks}_N{max_neg}.npz",
    )

    if os.path.exists(cache_path) and not force_recompute:
        t0 = time.time()
        data = np.load(cache_path)
        res = {k: data[k] for k in data.files}
        res["loaded_from_cache"] = True
        res["load_time"] = time.time() - t0
        return res

    t0 = time.time()
    num_r = tkg["num_r"]
    pad_rel = tkg["pad_rel"]

    # Build snapshot edge dictionary (all timestamps from train+valid+test)
    # Note: for each query at t_q, worker ONLY reads snapshots t < t_q!
    snap_edges = defaultdict(list)
    for sp in ("train", "valid", "test"):
        arr = tkg[sp]
        for row in arr:
            snap_edges[int(row[3])].append((int(row[0]), int(row[1]), int(row[2])))

    result = {}
    for sp in ("train", "valid", "test"):
        arr = tkg[sp]
        n = len(arr)
        path_rels = np.full((n, max_paths, max_path_len), pad_rel, dtype=np.int16)
        path_dts = np.zeros((n, max_paths, max_path_len), dtype=np.uint8)
        path_lens = np.zeros((n, max_paths), dtype=np.uint8)
        neg_fwd = np.full((n, max_neg), pad_rel, dtype=np.int16)
        neg_inv = np.full((n, max_neg), pad_rel, dtype=np.int16)

        queries_by_t = defaultdict(list)
        for idx, row in enumerate(arr):
            queries_by_t[int(row[3])].append((idx, int(row[0]), int(row[1]), int(row[2])))

        ts_keys = sorted(queries_by_t.keys())
        # Partition timestamps evenly by query load across workers
        n_workers = min(num_workers, max(1, len(ts_keys)))
        # Greedy bin-packing of timestamps by query count
        buckets = [[] for _ in range(n_workers)]
        loads = [0] * n_workers
        for t_q in sorted(ts_keys, key=lambda x: len(queries_by_t[x]), reverse=True):
            b = int(np.argmin(loads))
            buckets[b].append(t_q)
            loads[b] += len(queries_by_t[t_q])

        tasks = []
        for b_idx, t_chunk in enumerate(buckets):
            if not t_chunk:
                continue
            needed_ts = set()
            q_slice = {}
            for t_q in t_chunk:
                q_slice[t_q] = queries_by_t[t_q]
                for dt in range(1, history_len + 1):
                    if t_q - dt >= 0:
                        needed_ts.add(t_q - dt)
            s_slice = {tt: snap_edges[tt] for tt in needed_ts if tt in snap_edges}
            # For valid/test we don't need negative samples (only H-T paths), fewer walks if needed
            sp_walks = num_walks if sp == "train" else max(8, num_walks // 2)
            tasks.append((
                t_chunk,
                s_slice,
                q_slice,
                num_r,
                history_len,
                max_paths,
                max_path_len,
                rho,
                sp_walks,
                max_neg if sp == "train" else 1,
                42 + b_idx * 997,
            ))

        if n_workers == 1:
            outputs = [_extract_chunk_worker(tasks[0])]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                outputs = list(ex.map(_extract_chunk_worker, tasks))

        for out_idx, out_pr, out_pd, out_pl, out_nf, out_ni in outputs:
            path_rels[out_idx] = out_pr
            path_dts[out_idx] = out_pd
            path_lens[out_idx] = out_pl
            if sp == "train":
                neg_fwd[out_idx] = out_nf
                neg_inv[out_idx] = out_ni

        result[f"{sp}_path_rels"] = path_rels
        result[f"{sp}_path_dts"] = path_dts
        result[f"{sp}_path_lens"] = path_lens
        if sp == "train":
            result["train_neg_fwd"] = neg_fwd
            result["train_neg_inv"] = neg_inv

    extract_time = time.time() - t0
    result["extract_time"] = np.array([extract_time], dtype=np.float64)
    np.savez(cache_path, **result)
    result["loaded_from_cache"] = False
    result["load_time"] = extract_time
    return result


def reverse_paths_batch(path_rels: torch.Tensor, path_dts: torch.Tensor, path_lens: torch.Tensor, num_r: int):
    """
    Given forward H-T paths (B, M, K) for (e_s -> e_o), compute the exact inverse H-T paths
    for (e_o -> e_s) on GPU in O(1) vectorized ops:
      - Reverse valid positions [0..len-1]
      - Flip relation direction: r -> (r + num_r) % (2 * num_r)
    """
    B, M, K = path_rels.shape
    pad_rel = 2 * num_r
    device = path_rels.device

    pos = torch.arange(K, device=device).view(1, 1, K)  # [1, 1, K]
    lens = path_lens.long().unsqueeze(-1)               # [B, M, 1]
    valid = pos < lens                                  # [B, M, K]

    rev_idx = torch.where(valid, (lens - 1 - pos).clamp(min=0), pos)
    inv_rels = torch.gather(path_rels.long(), 2, rev_idx)
    inv_dts = torch.gather(path_dts.long(), 2, rev_idx)

    # Flip forward <-> inverse relation IDs for valid entries
    flipped_rels = torch.where(inv_rels < num_r, inv_rels + num_r, inv_rels - num_r)
    inv_rels = torch.where(valid, flipped_rels, torch.full_like(inv_rels, pad_rel))
    inv_dts = torch.where(valid, inv_dts, torch.zeros_like(inv_dts))
    return inv_rels, inv_dts, path_lens
