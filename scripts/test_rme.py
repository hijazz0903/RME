import numpy as np
import torch
from rme.dataset import reverse_paths_batch
from rme.model import RME, SharedPathEncoder

def test_pool_slots():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 4 slots: slot 0 empty, slot 1 has rels [0, 2] weights [0.25, 0.75], slot 2 has rel [1] weight [1.0], slot 3 empty
    offsets = torch.tensor([0, 0, 2, 3, 3], dtype=torch.long, device=device)
    rels = torch.tensor([0, 2, 1], dtype=torch.long, device=device)
    weights = torch.tensor([0.25, 0.75, 1.0], dtype=torch.float32, device=device)
    emb = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 4.0],
        [0.0, 0.0, 0.0],
    ], device=device)
    # Test empty first, non-empty middle, invalid -1, empty last!
    slots = torch.tensor([0, 1, -1, 2, 3], dtype=torch.long, device=device)
    out = SharedPathEncoder._pool_slots(slots, offsets, rels, weights, emb)
    expected = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 3.0],
        [0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0],
    ], device=device)
    assert torch.allclose(out, expected, atol=1e-6), f"Mismatch:\n{out}\nvs\n{expected}"
    print("[PASS] test_pool_slots (empty first, middle -1, empty last)")

def test_reverse_paths():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_r = 10
    pad = 20
    # Path 0: len 3: [(2, 1), (13, 2), (5, 3)] -> rev: [(15, 3), (3, 2), (12, 1)]
    # Path 1: len 0: empty
    pr = torch.tensor([[[2, 13, 5, pad], [pad, pad, pad, pad]]], device=device)
    pd = torch.tensor([[[1, 2, 3, 0], [0, 0, 0, 0]]], device=device)
    pl = torch.tensor([[3, 0]], device=device)
    ir, idt, il = reverse_paths_batch(pr, pd, pl, num_r)
    assert ir[0, 0].tolist() == [15, 3, 12, pad], f"Got {ir[0,0].tolist()}"
    assert idt[0, 0].tolist() == [3, 2, 1, 0], f"Got {idt[0,0].tolist()}"
    assert ir[0, 1].tolist() == [pad, pad, pad, pad]
    print("[PASS] test_reverse_paths")

def test_all_modes():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csr = {
        "hh_offsets": np.array([0, 1, 1, 2, 2], dtype=np.int64),
        "hh_rels": np.array([0, 3], dtype=np.int32),
        "hh_weights": np.array([1.0, 1.0], dtype=np.float32),
        "tt_offsets": np.array([0, 1, 1, 2, 2], dtype=np.int64),
        "tt_rels": np.array([2, 1], dtype=np.int32),
        "tt_weights": np.array([1.0, 1.0], dtype=np.float32),
    }
    B, M, K = 4, 4, 3
    e_s = torch.tensor([0, 1, 0, 1], device=device)
    e_o = torch.tensor([1, 0, 1, 0], device=device)
    t_q = torch.tensor([1, 1, 0, 1], device=device)
    pr = torch.tensor([
        [[0, 4, 4], [1, 2, 4], [4, 4, 4], [4, 4, 4]],
        [[4, 4, 4], [4, 4, 4], [4, 4, 4], [4, 4, 4]],  # empty paths!
        [[3, 1, 0], [4, 4, 4], [4, 4, 4], [4, 4, 4]],
        [[2, 4, 4], [4, 4, 4], [4, 4, 4], [4, 4, 4]],
    ], device=device)
    pd = torch.tensor([
        [[1, 0, 0], [1, 2, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[1, 1, 2], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[2, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ], device=device)
    pl = torch.tensor([[1, 2, 0, 0], [0, 0, 0, 0], [3, 0, 0, 0], [1, 0, 0, 0]], device=device)
    target = torch.tensor([0, 1, 2, 3], device=device)
    neg = torch.tensor([[1, 2], [4, 4], [0, 3], [1, 4]], device=device)

    for fusion in ["gate", "main", "mean", "concat"]:
        for ht_agg in ["len-weight", "mean", "concat", "self-attn", "w-mean", "attn"]:
            m = RME(4, 2, 2, csr, dim=32, history_len=3, max_paths=M, fusion_mode=fusion, ht_agg=ht_agg).to(device)
            sc = m(e_s, e_o, t_q, pr, pd, pl)
            loss = m.compute_loss(sc, target, neg)
            loss.backward()
            assert torch.isfinite(loss), f"Non-finite loss for {fusion}/{ht_agg}"
    print("[PASS] test_all_modes (4 fusions x 6 ht_aggs = 24 combinations, all finite grads)")

if __name__ == "__main__":
    test_pool_slots()
    test_reverse_paths()
    test_all_modes()
