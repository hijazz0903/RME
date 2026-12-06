import os
import json
import subprocess
import sys

def run_cmd(cmd):
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

def main():
    os.makedirs("results/ablations", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    py = sys.executable

    # Save clean main YAGO and ICEWS14 checkpoints & JSONs
    run_cmd([
        py, "train.py", "--dataset", "YAGO", "--query_dir", "forward",
        "--fusion", "gate", "--ht_agg", "len-weight",
        "--epochs", "25", "--patience", "7",
        "--save_json", "results/yago_main.json",
        "--save_ckpt", "checkpoints/yago_main.pt",
    ])
    run_cmd([
        py, "train.py", "--dataset", "ICEWS14", "--query_dir", "forward",
        "--fusion", "gate", "--ht_agg", "len-weight",
        "--epochs", "35", "--patience", "8",
        "--save_json", "results/icews14_main.json",
        "--save_ckpt", "checkpoints/icews14_main.pt",
    ])

    # Table 4: Fusion strategies on YAGO (main, mean, concat; gate already saved in yago_main.json)
    for fusion in ["main", "mean", "concat"]:
        run_cmd([
            py, "train.py", "--dataset", "YAGO", "--query_dir", "forward",
            "--fusion", fusion, "--ht_agg", "len-weight",
            "--epochs", "25", "--patience", "7",
            "--save_json", f"results/ablations/yago_table4_{fusion}.json",
        ])

    # Table 5: H-T path aggregation strategies on YAGO (mean, concat, self-attn, w-mean, attn; len-weight in yago_main.json)
    for ht_agg in ["mean", "concat", "self-attn", "w-mean", "attn"]:
        run_cmd([
            py, "train.py", "--dataset", "YAGO", "--query_dir", "forward",
            "--fusion", "gate", "--ht_agg", ht_agg,
            "--epochs", "25", "--patience", "7",
            "--save_json", f"results/ablations/yago_table5_{ht_agg}.json",
        ])

    # Print summary tables
    print("\n" + "="*70)
    print("TABLE 4 SUMMARY (YAGO - Fusion Strategies)")
    print("="*70)
    t4_files = {
        "main": "results/ablations/yago_table4_main.json",
        "mean": "results/ablations/yago_table4_mean.json",
        "concat": "results/ablations/yago_table4_concat.json",
        "gate (Ours)": "results/yago_main.json",
    }
    for name, path in t4_files.items():
        d = json.load(open(path))["test"]
        print(f"  {name:14s} | MRR={d['mrr']:.4f}  H@1={d['hits1']:.4f}  H@3={d['hits3']:.4f}  H@10={d['hits10']:.4f}")

    print("\n" + "="*70)
    print("TABLE 5 SUMMARY (YAGO - H-T Path Aggregation Strategies)")
    print("="*70)
    t5_files = {
        "mean": "results/ablations/yago_table5_mean.json",
        "concat": "results/ablations/yago_table5_concat.json",
        "self-attn": "results/ablations/yago_table5_self-attn.json",
        "w-mean": "results/ablations/yago_table5_w-mean.json",
        "attn": "results/ablations/yago_table5_attn.json",
        "len-weight": "results/yago_main.json",
    }
    for name, path in t5_files.items():
        d = json.load(open(path))["test"]
        print(f"  {name:14s} | MRR={d['mrr']:.4f}  H@1={d['hits1']:.4f}  H@3={d['hits3']:.4f}  H@10={d['hits10']:.4f}")

if __name__ == "__main__":
    main()
