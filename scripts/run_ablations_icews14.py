import os
import json
import subprocess
import sys

def run_cmd(cmd):
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

def main():
    os.makedirs("results/ablations", exist_ok=True)
    py = sys.executable

    # Table 4 equivalents on ICEWS14
    for fusion in ["main", "mean", "concat"]:
        run_cmd([
            py, "train.py", "--dataset", "ICEWS14", "--query_dir", "forward",
            "--fusion", fusion, "--ht_agg", "len-weight",
            "--epochs", "35", "--patience", "8",
            "--save_json", f"results/ablations/icews14_fusion_{fusion}.json",
        ])

    # Table 5 equivalents on ICEWS14
    for ht_agg in ["mean", "concat", "self-attn", "w-mean", "attn"]:
        run_cmd([
            py, "train.py", "--dataset", "ICEWS14", "--query_dir", "forward",
            "--fusion", "gate", "--ht_agg", ht_agg,
            "--epochs", "35", "--patience", "8",
            "--save_json", f"results/ablations/icews14_htagg_{ht_agg}.json",
        ])

    print("\n" + "="*70)
    print("ICEWS14 FUSION ABLATION SUMMARY")
    print("="*70)
    for name, path in [
        ("main", "results/ablations/icews14_fusion_main.json"),
        ("mean", "results/ablations/icews14_fusion_mean.json"),
        ("concat", "results/ablations/icews14_fusion_concat.json"),
        ("gate (Ours)", "results/icews14_main.json"),
    ]:
        d = json.load(open(path))["test"]
        print(f"  {name:14s} | MRR={d['mrr']:.4f}  H@1={d['hits1']:.4f}  H@3={d['hits3']:.4f}  H@10={d['hits10']:.4f}")

    print("\n" + "="*70)
    print("ICEWS14 H-T AGGREGATION ABLATION SUMMARY")
    print("="*70)
    for name, path in [
        ("mean", "results/ablations/icews14_htagg_mean.json"),
        ("concat", "results/ablations/icews14_htagg_concat.json"),
        ("self-attn", "results/ablations/icews14_htagg_self-attn.json"),
        ("w-mean", "results/ablations/icews14_htagg_w-mean.json"),
        ("attn", "results/ablations/icews14_htagg_attn.json"),
        ("len-weight", "results/icews14_main.json"),
    ]:
        d = json.load(open(path))["test"]
        print(f"  {name:14s} | MRR={d['mrr']:.4f}  H@1={d['hits1']:.4f}  H@3={d['hits3']:.4f}  H@10={d['hits10']:.4f}")

if __name__ == "__main__":
    main()
