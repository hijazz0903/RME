import os
import json
import time
import argparse
import random
import numpy as np
import torch

from rme.dataset import (
    load_raw_tkg,
    build_snapshot_csr,
    extract_or_load_paths,
    reverse_paths_batch,
)
from rme.model import RME
from rme.evaluate import evaluate_split


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_and_eval(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    t_total_start = time.time()

    print(f"\n{'='*72}")
    print(f"RME | dataset={args.dataset} L={args.history_len} lambda={args.decay} "
          f"fusion={args.fusion} ht_agg={args.ht_agg} d={args.dim} bs={args.batch_size} lr={args.lr}")
    print(f"{'='*72}")

    # 1. Load dataset & build CSR for shared-head / shared-tail paths
    tkg = load_raw_tkg(args.dataset)
    csr = build_snapshot_csr(tkg, unique_relations=args.unique_shared)

    # 2. Extract (or load cached) Controlled Random Walk H-T paths + hard negatives
    paths_data = extract_or_load_paths(
        tkg,
        history_len=args.history_len,
        max_paths=args.max_paths,
        max_path_len=args.max_path_len,
        rho=args.rho,
        num_walks=args.num_walks,
        max_neg=args.max_neg,
        num_workers=args.num_workers,
        cache_dir=args.cache_dir,
        force_recompute=args.recompute_paths,
    )
    extract_sec = float(paths_data["extract_time"][0])
    print(f"Data loaded: E={tkg['num_e']}, R={tkg['num_r']} (2R={tkg['num_r_total']}), T={tkg['num_t']} | "
          f"train={len(tkg['train']):,}, valid={len(tkg['valid']):,}, test={len(tkg['test']):,} | "
          f"path_extract={extract_sec:.1f}s (cached={paths_data['loaded_from_cache']})")

    # Path coverage stats
    tr_pl = paths_data["train_path_lens"]
    te_pl = paths_data["test_path_lens"]
    print(f"H-T path coverage: train={(tr_pl[:,0]>0).mean():.3f} (avg paths={(tr_pl>0).sum(1).mean():.2f}), "
          f"test={(te_pl[:,0]>0).mean():.3f} (avg paths={(te_pl>0).sum(1).mean():.2f})")

    # 3. Build model
    model = RME(
        num_r_total=tkg["num_r_total"],
        num_e=tkg["num_e"],
        num_t=tkg["num_t"],
        csr=csr,
        dim=args.dim,
        history_len=args.history_len,
        decay_lambda=args.decay,
        max_paths=args.max_paths,
        fusion_mode=args.fusion,
        ht_agg=args.ht_agg,
        dropout=args.dropout,
        tie_decoder=args.tie_decoder,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,} | device={device}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_quads = tkg["train"]
    tr_pr = paths_data["train_path_rels"]
    tr_pd = paths_data["train_path_dts"]
    tr_pl = paths_data["train_path_lens"]
    tr_nf = paths_data["train_neg_fwd"]
    tr_ni = paths_data["train_neg_inv"]
    n_train = len(train_quads)
    num_r = tkg["num_r"]

    # Effective batch size for original quadruples
    bidirectional_queries = (args.query_dir == "both")
    quad_bs = max(1, args.batch_size // 2) if bidirectional_queries else args.batch_size

    best_val_mrr = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0

    t_train_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(n_train)
        total_loss = 0.0
        total_samples = 0
        ep_t0 = time.time()

        for start in range(0, n_train, quad_bs):
            idx = perm[start:start + quad_bs]
            q = train_quads[idx]

            e_s = torch.from_numpy(q[:, 0]).long().to(device)
            r_gt = torch.from_numpy(q[:, 1]).long().to(device)
            e_o = torch.from_numpy(q[:, 2]).long().to(device)
            t_q = torch.from_numpy(q[:, 3]).long().to(device)

            pr_f = torch.from_numpy(tr_pr[idx]).long().to(device)
            pd_f = torch.from_numpy(tr_pd[idx]).long().to(device)
            pl_f = torch.from_numpy(tr_pl[idx]).long().to(device)
            nf = torch.from_numpy(tr_nf[idx]).long().to(device)

            if bidirectional_queries:
                ni = torch.from_numpy(tr_ni[idx]).long().to(device)
                pr_i, pd_i, pl_i = reverse_paths_batch(pr_f, pd_f, pl_f, num_r)
                b_es = torch.cat([e_s, e_o], dim=0)
                b_eo = torch.cat([e_o, e_s], dim=0)
                b_tq = torch.cat([t_q, t_q], dim=0)
                b_r = torch.cat([r_gt, r_gt + num_r], dim=0)
                b_pr = torch.cat([pr_f, pr_i], dim=0)
                b_pd = torch.cat([pd_f, pd_i], dim=0)
                b_pl = torch.cat([pl_f, pl_i], dim=0)
                b_neg = torch.cat([nf, ni], dim=0)
            else:
                b_es, b_eo, b_tq, b_r = e_s, e_o, t_q, r_gt
                b_pr, b_pd, b_pl, b_neg = pr_f, pd_f, pl_f, nf

            optimizer.zero_grad(set_to_none=True)
            scores = model(b_es, b_eo, b_tq, b_pr, b_pd, b_pl)
            loss = model.compute_loss(scores, b_r, b_neg, neg_weight=args.neg_weight)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            bs_cur = b_r.numel()
            total_loss += loss.item() * bs_cur
            total_samples += bs_cur

        avg_loss = total_loss / max(1, total_samples)
        ep_time = time.time() - ep_t0

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_metrics = evaluate_split(
                model,
                tkg["valid"],
                paths_data["valid_path_rels"],
                paths_data["valid_path_dts"],
                paths_data["valid_path_lens"],
                num_r,
                device,
                batch_size=args.batch_size,
                bidirectional=bidirectional_queries,
            )
            val_mrr = val_metrics["mrr"]
            improved = ""
            if val_mrr > best_val_mrr + 1e-5:
                best_val_mrr = val_mrr
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
                improved = " *"
            else:
                no_improve += 1

            print(
                f"Epoch {epoch:03d} | loss={avg_loss:.4f} | "
                f"val MRR={val_mrr:.4f} H@1={val_metrics['hits1']:.4f} "
                f"H@3={val_metrics['hits3']:.4f} H@10={val_metrics['hits10']:.4f} | "
                f"{ep_time:.1f}s{improved}",
                flush=True,
            )
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}, best val MRR={best_val_mrr:.4f})")
                break

    train_sec = time.time() - t_train_start

    # 4. Load best checkpoint and evaluate on test set
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    t_eval_start = time.time()
    val_final = evaluate_split(
        model,
        tkg["valid"],
        paths_data["valid_path_rels"],
        paths_data["valid_path_dts"],
        paths_data["valid_path_lens"],
        num_r,
        device,
        batch_size=args.batch_size,
        bidirectional=bidirectional_queries,
    )
    test_final = evaluate_split(
        model,
        tkg["test"],
        paths_data["test_path_rels"],
        paths_data["test_path_dts"],
        paths_data["test_path_lens"],
        num_r,
        device,
        batch_size=args.batch_size,
        bidirectional=bidirectional_queries,
    )
    eval_sec = time.time() - t_eval_start

    print(f"\n[TEST RESULT] {args.dataset} (L={args.history_len}, lambda={args.decay}, fusion={args.fusion}, ht_agg={args.ht_agg})")
    print(f"  Bidirectional Raw : MRR={test_final['mrr']:.4f}  Hits@1={test_final['hits1']:.4f}  "
          f"Hits@3={test_final['hits3']:.4f}  Hits@10={test_final['hits10']:.4f}")
    print(f"  Forward-only Raw  : MRR={test_final['fwd_mrr']:.4f}  Hits@1={test_final['fwd_hits1']:.4f}  "
          f"Hits@3={test_final['fwd_hits3']:.4f}  Hits@10={test_final['fwd_hits10']:.4f}")
    print(f"  Timing: extract={extract_sec:.1f}s, train={train_sec:.1f}s, eval={eval_sec:.1f}s, "
          f"total_with_extract={extract_sec + train_sec + eval_sec:.1f}s")

    out = {
        "config": vars(args),
        "best_epoch": best_epoch,
        "valid": val_final,
        "test": test_final,
        "timing": {
            "extract_sec": extract_sec,
            "train_sec": train_sec,
            "eval_sec": eval_sec,
            "total_with_extract_sec": extract_sec + train_sec + eval_sec,
            "wall_sec": time.time() - t_total_start,
        },
    }

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(out, f, indent=2)

    if args.save_ckpt and best_state is not None:
        os.makedirs(os.path.dirname(args.save_ckpt) or ".", exist_ok=True)
        torch.save(best_state, args.save_ckpt)

    return out


def parse_args():
    p = argparse.ArgumentParser(description="RME: Relational Multi-Path Enhancement for TKG Relation Reasoning")
    p.add_argument("--dataset", type=str, default="YAGO", choices=["YAGO", "ICEWS14", "WIKI", "GDELT", "GDELT_REGCN", "GDELT_500"])
    p.add_argument("--history_len", type=int, default=3)
    p.add_argument("--decay", type=float, default=0.9)
    p.add_argument("--rho", type=float, default=0.05)
    p.add_argument("--max_paths", type=int, default=8)
    p.add_argument("--max_path_len", type=int, default=4)
    p.add_argument("--num_walks", type=int, default=16)
    p.add_argument("--max_neg", type=int, default=5)
    p.add_argument("--fusion", type=str, default="gate", choices=["gate", "main", "mean", "concat"])
    p.add_argument("--ht_agg", type=str, default="len-weight", choices=["len-weight", "mean", "concat", "self-attn", "w-mean", "attn"])
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=5000)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--neg_weight", type=float, default=1.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=10)
    p.add_argument("--cache_dir", type=str, default="cache")
    p.add_argument("--recompute_paths", action="store_true")
    p.add_argument("--unique_shared", action="store_true")
    p.add_argument("--tie_decoder", action="store_true")
    p.add_argument("--query_dir", type=str, default="forward", choices=["forward", "both"])
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--save_json", type=str, default="")
    p.add_argument("--save_ckpt", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_eval(args)
