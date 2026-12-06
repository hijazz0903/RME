import os
import json
import subprocess
import sys

def run_cmd(cmd):
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

def main():
    os.makedirs("results/params", exist_ok=True)
    py = sys.executable

    # Figure 5: Decay factor lambda in {0.7, 0.8, 0.9, 1.0, 1.1} on WIKI (L=3)
    # lambda=0.9 is already in results/wiki_main.json
    for lam in [0.7, 0.8, 1.0, 1.1]:
        tag = str(lam).replace(".", "p")
        out_path = f"results/params/wiki_decay_{tag}.json"
        if os.path.exists(out_path):
            print(f"Skipping existing {out_path}")
            continue
        run_cmd([
            py, "train.py", "--dataset", "WIKI", "--query_dir", "forward",
            "--history_len", "3", "--decay", str(lam),
            "--fusion", "gate", "--ht_agg", "len-weight",
            "--epochs", "20", "--patience", "6",
            "--save_json", out_path,
        ])

    # Figure 6: History length L in {1, 2, 3, 4, 5} on WIKI (lambda=0.9)
    # L=3 is already in results/wiki_main.json
    for L in [1, 2, 4, 5]:
        out_path = f"results/params/wiki_hist_L{L}.json"
        if os.path.exists(out_path):
            print(f"Skipping existing {out_path}")
            continue
        run_cmd([
            py, "train.py", "--dataset", "WIKI", "--query_dir", "forward",
            "--history_len", str(L), "--decay", "0.9",
            "--fusion", "gate", "--ht_agg", "len-weight",
            "--epochs", "20", "--patience", "6",
            "--num_workers", "12",
            "--save_json", out_path,
        ])

    print("\n" + "="*70)
    print("FIGURE 5 SUMMARY (WIKI - Decay Factor lambda)")
    print("="*70)
    for lam, path in [
        (0.7, "results/params/wiki_decay_0p7.json"),
        (0.8, "results/params/wiki_decay_0p8.json"),
        (0.9, "results/wiki_main.json"),
        (1.0, "results/params/wiki_decay_1p0.json"),
        (1.1, "results/params/wiki_decay_1p1.json"),
    ]:
        d = json.load(open(path))["test"]
        print(f"  lambda={lam:.1f} | MRR={d['mrr']:.4f}  H@1={d['hits1']:.4f}  H@3={d['hits3']:.4f}  H@10={d['hits10']:.4f}")

    print("\n" + "="*70)
    print("FIGURE 6 SUMMARY (WIKI - History Length L)")
    print("="*70)
    for L, path in [
        (1, "results/params/wiki_hist_L1.json"),
        (2, "results/params/wiki_hist_L2.json"),
        (3, "results/wiki_main.json"),
        (4, "results/params/wiki_hist_L4.json"),
        (5, "results/params/wiki_hist_L5.json"),
    ]:
        j = json.load(open(path))
        d = j["test"]
        t = j["timing"]
        print(f"  L={L} | MRR={d['mrr']:.4f}  H@1={d['hits1']:.4f} | extract={t['extract_sec']:.1f}s  train={t['train_sec']:.1f}s  total={t['total_with_extract_sec']:.1f}s")

if __name__ == "__main__":
    main()
