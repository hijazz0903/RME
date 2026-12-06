import time
from collections import defaultdict
import numpy as np

def load_dataset(name, path):
    stat = open(f"{path}/stat.txt").read().strip().split()
    num_e, num_r = int(stat[0]), int(stat[1])
    splits = {}
    all_ts = set()
    for sp in ["train", "valid", "test"]:
        rows = []
        with open(f"{path}/{sp}.txt") as f:
            for line in f:
                p = line.strip().split()
                if not p:
                    continue
                s, r, o, t = int(p[0]), int(p[1]), int(p[2]), int(p[3])
                rows.append((s, r, o, t))
                all_ts.add(t)
        splits[sp] = rows
    ts_map = {t: i for i, t in enumerate(sorted(all_ts))}
    for sp in splits:
        splits[sp] = [(s, r, o, ts_map[t]) for s, r, o, t in splits[sp]]
    return num_e, num_r, len(ts_map), splits

def diagnose(name, path, L=3, sample_n=5000):
    t0 = time.time()
    num_e, num_r, num_t, splits = load_dataset(name, path)
    # Build per-snapshot adjacency (with inverses)
    snap_out = [defaultdict(list) for _ in range(num_t)]
    for sp in ["train", "valid", "test"]:
        for s, r, o, t in splits[sp]:
            snap_out[t][s].append((o, r))
            snap_out[t][o].append((s, r + num_r))
    # Analyze test queries (sample if huge)
    test = splits["test"]
    if len(test) > sample_n:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(test), sample_n, replace=False)
        test_sub = [test[i] for i in idx]
    else:
        test_sub = test

    has_hh = 0
    has_tt = 0
    has_1hop = 0
    has_2hop = 0
    has_any = 0
    degs = []
    # group by t
    by_t = defaultdict(list)
    for s, r, o, t in test_sub:
        by_t[t].append((s, r, o))

    for t, queries in by_t.items():
        # union adjacency in [t-L, t-1]
        adj = defaultdict(set)
        for dt in range(1, L + 1):
            tt = t - dt
            if tt < 0:
                continue
            for u, edges in snap_out[tt].items():
                for v, _ in edges:
                    adj[u].add(v)
        for s, r, o in queries:
            ns = adj.get(s, set())
            no = adj.get(o, set())
            degs.append(len(ns))
            hh = len(ns) > 0
            tt_flag = len(no) > 0
            hop1 = o in ns
            hop2 = (not hop1) and bool(ns & no) if (hh and tt_flag) else False
            if hh: has_hh += 1
            if tt_flag: has_tt += 1
            if hop1: has_1hop += 1
            if hop1 or hop2: has_2hop += 1
            if hh or tt_flag: has_any += 1

    n = len(test_sub)
    print(f"[{name:11s}] E={num_e:5d} R={num_r:3d} T={num_t:4d} | L={L} test_sample={n}: "
          f"hh={has_hh/n:.3f} tt={has_tt/n:.3f} any={has_any/n:.3f} | "
          f"1hop={has_1hop/n:.3f} <=2hop={has_2hop/n:.3f} | avg_deg={np.mean(degs):.1f} p95_deg={np.percentile(degs,95):.0f} ({time.time()-t0:.1f}s)")

if __name__ == "__main__":
    for name, path in [
        ("YAGO", "data/YAGO"),
        ("ICEWS14", "data/ICEWS14"),
        ("WIKI", "data/WIKI"),
        ("GDELT_REGCN", "data/GDELT_REGCN"),
        ("GDELT_500", "data/GDELT"),
    ]:
        diagnose(name, path, L=3)
