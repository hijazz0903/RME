# RME: Relational Multi-Path Enhancement for Extrapolative Relation Reasoning in Temporal Knowledge Graphs

Independent PyTorch reproduction of **CIKM '25**:  
*Linlin Zong, Chi Ma, Jiahui Zhou, Xinyue Liu, Wenxin Liang, Xianchao Zhang, and Bo Xu. "Relational Multi-Path Enhancement for Extrapolative Relation Reasoning in Temporal Knowledge Graph."*

## Project Structure

- `rme/dataset.py`: Dataset loading, timestamp normalization, GPU CSR indexing for shared-head (`P_hh`) and shared-tail (`P_tt`) paths, and multiprocess Controlled Random Walk H-T path & hard-negative extraction with disk caching.
- `rme/model.py`: Complete RME architecture:
  1. Controlled Random Walk H-T paths (Module 1, handled in `dataset.py`)
  2. Exact GPU `EmbeddingBag` Shared-Head & Shared-Tail Path Extraction (Module 2, Eqs. 2–7)
  3. Time-Decayed Path Encoding with Causal Dilated TCN + Masked Intra-Path Self-Attention + `len-weight` multi-path aggregation & Table 5 variants (Module 3, Eqs. 8–15)
  4. Gated Relation Graph Information Aggregation & Table 4 variants (Module 4, Eqs. 16–17)
  5. Scaled Dot-Product Attention Decoding & Positive/Hard-Negative Cross-Entropy Loss (Module 5, Eqs. 18–20)
- `rme/evaluate.py`: Raw-setting relation ranking evaluation (`MRR`, `Hits@1`, `Hits@3`, `Hits@10`).
- `train.py`: Unified training & evaluation CLI.
- `scripts/`:
  - `test_rme.py`: Unit tests covering CSR pooling edge cases, path reversal, and all 24 fusion × H-T aggregation combinations.
  - `run_ablations_yago.py`: Reproduces Table 4 and Table 5 on YAGO.
  - `run_ablations_icews14.py`: Supplementary Table 4 & Table 5 ablations on ICEWS14.
  - `run_wiki_param_study.py`: Reproduces Figure 5 (decay factor $\lambda$) and Figure 6 (history length $L$) on WIKI.
  - `analyze_gates.py`: Quantitative analysis of learned gating vector $\mathbf{g}$ across path-availability regimes.
  - `generate_plots_and_summary.py`: Generates all comparison plots in `results/figures/`.

## Quick Reproduction Commands

```bash
# Main benchmarks (Tables 2 & 3)
python train.py --dataset YAGO --query_dir forward --save_json results/yago_main.json --save_ckpt checkpoints/yago_main.pt
python train.py --dataset ICEWS14 --query_dir forward --save_json results/icews14_main.json --save_ckpt checkpoints/icews14_main.pt
python train.py --dataset WIKI --query_dir forward --save_json results/wiki_main.json --save_ckpt checkpoints/wiki_main.pt
python train.py --dataset GDELT --query_dir forward --num_walks 10 --lr 0.002 --dropout 0.0 --neg_weight 0.2 --epochs 12 --patience 4 --save_json results/gdelt_tuned.json --save_ckpt checkpoints/gdelt_tuned.pt

# Ablations (Tables 4 & 5)
python scripts/run_ablations_yago.py
python scripts/run_ablations_icews14.py

# Parameter studies (Figures 5 & 6)
python scripts/run_wiki_param_study.py

# Gate behavior analysis & figures
set PYTHONPATH=.
python scripts/analyze_gates.py
python scripts/generate_plots_and_summary.py
```

## Summary of Reproduced Main Results (Raw Setting)

| Dataset | Paper MRR | Ours MRR | Paper Hits@1 | Ours Hits@1 | Paper Hits@3 | Ours Hits@3 | Paper Hits@10 | Ours Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **YAGO** | 0.952 | **0.989** | 0.944 | **0.983** | 0.961 | **0.992** | 0.999 | **1.000** |
| **ICEWS14** | 0.431 | **0.454** | 0.301 | **0.306** | 0.449 | **0.521** | 0.723 | **0.765** |
| **WIKI** | 0.983 | **0.988** | 0.981 | **0.980** | 0.995 | **0.994** | 0.998 | **0.999** |
| **GDELT** | 0.223 | **0.260** | 0.144 | **0.121** | 0.236 | **0.279** | 0.591 | **0.597** |
