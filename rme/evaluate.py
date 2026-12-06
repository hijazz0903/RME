import torch
import numpy as np
from rme.dataset import reverse_paths_batch


@torch.no_grad()
def evaluate_split(
    model,
    quads: np.ndarray,
    path_rels: np.ndarray,
    path_dts: np.ndarray,
    path_lens: np.ndarray,
    num_r: int,
    device: torch.device,
    batch_size: int = 5000,
    bidirectional: bool = True,
):
    """
    Evaluate relation prediction under the raw setting (Section 4.1.4, Tables 2 & 3),
    matching RE-GCN / CEN sort_and_rank protocol over all 2 * num_r candidate relations.
    """
    model.eval()
    n = len(quads)
    ranks_fwd = []
    ranks_inv = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        q = quads[start:end]
        e_s = torch.from_numpy(q[:, 0]).long().to(device)
        r_gt = torch.from_numpy(q[:, 1]).long().to(device)
        e_o = torch.from_numpy(q[:, 2]).long().to(device)
        t_q = torch.from_numpy(q[:, 3]).long().to(device)

        pr = torch.from_numpy(path_rels[start:end]).long().to(device)
        pd = torch.from_numpy(path_dts[start:end]).long().to(device)
        pl = torch.from_numpy(path_lens[start:end]).long().to(device)

        # Forward queries: (e_s, ?, e_o, t_q) -> r_gt
        scores_f = model(e_s, e_o, t_q, pr, pd, pl)
        ranks_fwd.append(_compute_ranks(scores_f, r_gt))

        if bidirectional:
            # Inverse queries: (e_o, ?, e_s, t_q) -> r_gt + num_r
            pr_inv, pd_inv, pl_inv = reverse_paths_batch(pr, pd, pl, num_r)
            scores_i = model(e_o, e_s, t_q, pr_inv, pd_inv, pl_inv)
            ranks_inv.append(_compute_ranks(scores_i, r_gt + num_r))

    rf = torch.cat(ranks_fwd).float()
    if bidirectional:
        ri = torch.cat(ranks_inv).float()
        all_ranks = torch.cat([rf, ri])
    else:
        all_ranks = rf

    metrics = {
        "mrr": float((1.0 / all_ranks).mean().item()),
        "hits1": float((all_ranks <= 1).float().mean().item()),
        "hits3": float((all_ranks <= 3).float().mean().item()),
        "hits10": float((all_ranks <= 10).float().mean().item()),
        "fwd_mrr": float((1.0 / rf).mean().item()),
        "fwd_hits1": float((rf <= 1).float().mean().item()),
        "fwd_hits3": float((rf <= 3).float().mean().item()),
        "fwd_hits10": float((rf <= 10).float().mean().item()),
    }
    return metrics


def _compute_ranks(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Exact raw ranking matching RE-GCN / CEN sort_and_rank (1-indexed).
    Uses optimistic/exact sort order: rank = 1 + position in descending sorted scores.
    """
    _, indices = torch.sort(scores, dim=1, descending=True)
    matches = torch.nonzero(indices == targets.view(-1, 1), as_tuple=False)
    return matches[:, 1] + 1
