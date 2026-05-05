import logging
from enum import StrEnum, auto

import numpy as np
import torch

from ..budget import assign_budget
from ..cacheio import EmbeddingTypes, ProbTypes, ScoreTypes
from ..constants import VERBOSE
from ..ops import (
    calc_divbased_priority_cluster_probs,
    calc_scorebased_cluster_probs,
    get_cluster_ids_and_centers,
)
from ..util import group_sampleid_by_clusterid
from .embedding import semdedup
from .random import random_selection
from .scoring import score_based_selection

logger = logging.getLogger(__name__)


class IntraClusterSelection(StrEnum):
    rand = auto()
    semdedup = auto()
    top = auto()
    bot = auto()
    mid = auto()
    ccs = auto()


def select_cluster_stratified(
    per_sample_clusterid: torch.Tensor,
    budget: int | float,
    method: IntraClusterSelection = IntraClusterSelection.rand,
    scores: torch.Tensor | None = None,
    embeddings: torch.Tensor | None = None,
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
        scores: Optional 1-D score tensor of shape (n_samples,).
        embeddings: Optional 2-D tensor of shape (n_samples, embedding_dim).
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
    for cluster_id, local_idxs in per_cluster_sampleidx.items():
        cluster_budget = per_cluster_budget[cluster_id]
        cluster_seed = None if seed is None else seed + cluster_id

        if method == IntraClusterSelection.rand:
            local_mask = random_selection(
                len(local_idxs),
                cluster_budget,
                seed=cluster_seed,
            )
        elif method == IntraClusterSelection.semdedup:
            assert embeddings is not None, "Embeddings are required for semdedup"
            local_mask = semdedup(embeddings[local_idxs], cluster_budget)
        else:
            assert scores is not None, "Scores are required for non-random selection"
            local_mask = score_based_selection(
                method,  # ty:ignore[invalid-argument-type]
                scores[local_idxs],
                cluster_budget,
                seed=cluster_seed,
                ccs_bins=bins,
            )

        if VERBOSE:
            logger.info(
                f"Cluster {cluster_id}: budget={cluster_budget}, selected={local_mask.sum()}"
            )

        selection_mask[local_idxs[local_mask]] = True

    return selection_mask


def select_samples_by_clustering(
    per_model_stats: dict[
        tuple[str, str], dict[EmbeddingTypes | ScoreTypes | ProbTypes, torch.Tensor]
    ],
    budget: int | float,
    n_clusters: int,
    method: IntraClusterSelection = IntraClusterSelection.rand,
    # embeddings of shape (n_samples, embedding_dim)
    embedding_type: EmbeddingTypes = EmbeddingTypes.grad_tokenmean_layer_n,
    # scores of shape (n_samples,)
    score_type: ScoreTypes | None = None,
    prob_type: ProbTypes | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    embeddings = torch.cat([v[embedding_type] for v in per_model_stats.values()])
    scores = (
        torch.cat([v[score_type] for v in per_model_stats.values()])
        if score_type is not None
        else None
    )

    # 1. cluster into fake labels, n_clusters as a hyperparam
    per_sample_clusterid, per_cluster_centeroid = get_cluster_ids_and_centers(
        embeddings, n_clusters=n_clusters
    )
    cluster_probs: torch.Tensor | None = None
    if prob_type is not None:
        # load source values for calculating probs
        cluster_probs = torch.cat([v[prob_type] for v in per_model_stats.values()])
        # then calculate according to type of source
        if prob_type in ScoreTypes:
            cluster_probs = calc_scorebased_cluster_probs(
                cluster_probs, per_sample_clusterid, per_cluster_centeroid
            )
        elif prob_type in EmbeddingTypes:
            cluster_probs = calc_divbased_priority_cluster_probs(
                cluster_probs, per_sample_clusterid, per_cluster_centeroid
            )
        else:
            raise ValueError(f"Unsupported prob_type: {prob_type}")

    # 2. selection samples by method
    # and returns a global selection mask (i.e. all datasets combined)
    selection_mask = select_cluster_stratified(
        per_sample_clusterid=per_sample_clusterid,
        budget=budget,
        method=method,
        scores=scores,
        embeddings=embeddings,
        per_cluster_probs=cluster_probs,
    )
    return per_sample_clusterid, selection_mask
