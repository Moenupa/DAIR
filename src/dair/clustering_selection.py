from enum import StrEnum, auto

import numpy as np
import torch
import torch.nn.functional as F

from .budget import assign_budget
from .random_selection import RandomSelection, random_selection
from .scoring_selection import ScoreBasedSelection, score_based_selection
from .util import group_sampleid_by_clusterid


class ClusterAllocationStrategy(StrEnum):
    uniform = auto()
    semdedup = auto()
    weighted = auto()


def select_cluster_stratified(
    per_sample_clusterid: torch.Tensor,
    budget: int | float,
    method: ScoreBasedSelection | RandomSelection = RandomSelection.random,
    scores: torch.Tensor | None = None,
    per_cluster_probs: torch.Tensor | None = None,
    bins: int = 50,
    seed: int | None = None,
) -> np.ndarray:
    """Two-hop selection: budget allocation then within-cluster selection.

    **Hop 1** — :func:`~dair.budget.assign_budget` distributes ``budget``
    across clusters, optionally weighted by ``per_cluster_probs``.

    **Hop 2** — within each cluster the chosen ``method`` selects the
    allocated number of samples.

    Args:
        per_sample_clusterid: 1-D integer tensor of cluster IDs (length n_samples).
        budget: Total number of samples to select (positive int) or a keep
            ratio in ``(0, 1]``.
        scores: Optional 1-D score array (length n_samples).  Required for
            methods other than ``"random"``.
        method: Within-cluster selection strategy.
        per_cluster_probs: Optional (n_clusters,) tensor with cluster weights
            for score-weighted budget allocation.
        bins: Number of bins for CCS (ignored for other methods).
        seed: Optional random seed (applied per-cluster with an offset).

    Returns:
        Boolean selection mask of length n_samples.
    """
    per_cluster_budget = assign_budget(per_sample_clusterid, budget, per_cluster_probs)
    per_cluster_sampleidx = group_sampleid_by_clusterid(per_sample_clusterid)

    selection_mask = np.zeros(len(per_sample_clusterid), dtype=bool)
    for cluster_id, sample_idxs in per_cluster_sampleidx.items():
        cluster_budget = per_cluster_budget[cluster_id]
        cluster_seed = None if seed is None else seed + cluster_id

        if method == RandomSelection.random:
            local_mask = random_selection(
                len(sample_idxs),
                cluster_budget,
                seed=cluster_seed,
            )
        else:
            assert scores is not None, "Scores are required for non-random selection"
            local_mask = score_based_selection(
                method,
                scores[sample_idxs],
                cluster_budget,
                seed=cluster_seed,
                ccs_bins=bins,
            )

        selection_mask[sample_idxs[local_mask]] = True

    return selection_mask


def semdedup(
    embeddings: torch.Tensor,
    per_sample_clusterid: torch.Tensor,
    ratio: float = 0.9,
) -> torch.Tensor:
    """Semantic deduplication: remove near-duplicate samples within each cluster.

    For each cluster, samples are ranked by their maximum pairwise cosine similarity
    to any other sample in the cluster. The least-similar (most unique) samples are
    kept up to the cluster's budget.

    Args:
        embeddings: 2D tensor of shape (num_samples, embedding_dim).
        per_sample_clusterid: 1D tensor of shape (num_samples,) with cluster IDs.
        ratio: Fraction of samples to retain, in (0, 1].

    Returns:
        selection_mask: 1D boolean tensor of shape (num_samples,), True for samples to keep.
    """
    per_cluster_budget = assign_budget(per_sample_clusterid, budget=ratio)
    per_cluster_sampleidx = group_sampleid_by_clusterid(per_sample_clusterid)

    selection_mask = torch.zeros(
        len(embeddings), dtype=torch.bool, device=embeddings.device
    )
    max_sim = torch.empty(
        len(embeddings), dtype=embeddings.dtype, device=embeddings.device
    )

    for clusterid, local_idx in per_cluster_sampleidx.items():
        cluster_emb = F.normalize(embeddings[local_idx].float(), p=2, dim=-1)
        # pairwise cosine similarity; upper triangle only to avoid self-similarity
        sim = torch.triu(cluster_emb @ cluster_emb.T, diagonal=1)
        # max similarity each sample has with any other sample in the cluster
        M = sim.max(dim=0).values

        max_sim[local_idx] = M.to(embeddings.dtype)

        # keep the `budget` samples with the lowest max similarity (most unique)
        budget = per_cluster_budget[clusterid]
        local_mask = torch.argsort(M)[:budget]
        selection_mask[local_idx[local_mask]] = True

    return selection_mask
