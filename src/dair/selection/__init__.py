import logging
from enum import StrEnum, auto

import numpy as np
import torch

from ..budget import assign_budget
from ..cacheio import EmbeddingTypes, ProbTypes, ScoreTypes
from ..constants import SEED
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

        logger.info(
            f"Cluster {cluster_id}: budget={cluster_budget}, selected={local_mask.sum()}"
        )

        selection_mask[local_idxs[local_mask]] = True

    return selection_mask


def _select_with_method(
    scores: torch.Tensor,
    embeddings: torch.Tensor,
    budget: int,
    method: IntraClusterSelection,
    seed: int | None = None,
    ccs_bins: int = 50,
) -> np.ndarray:
    n_samples = len(scores)

    if method == IntraClusterSelection.rand:
        return random_selection(n_samples, budget, seed=seed)
    if method == IntraClusterSelection.semdedup:
        return semdedup(embeddings, budget).cpu().numpy()

    return score_based_selection(
        method,  # ty:ignore[invalid-argument-type]
        scores,
        budget,
        seed=seed,
        ccs_bins=ccs_bins,
    )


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


def _match_sample_count(values: torch.Tensor, target_len: int) -> torch.Tensor:
    if values.shape[0] == target_len:
        return values
    if values.shape[0] < target_len:
        idxs = torch.randint(
            0,
            values.shape[0],
            (target_len,),
            device=values.device,
        )
        return values[idxs]
    idxs = torch.randperm(values.shape[0], device=values.device)[:target_len]
    return values[idxs]


def select_samples_by_grad_difference(
    per_model_stats: dict[
        tuple[str, str], dict[EmbeddingTypes | ScoreTypes | ProbTypes, torch.Tensor]
    ],
    budget: float,
    n_clusters: int,
    # scores of shape (n_samples,)
    method: IntraClusterSelection = IntraClusterSelection.mid,
) -> tuple[torch.Tensor, np.ndarray]:
    _per_model_stats = dict(per_model_stats)

    # be aware: different dataset may have different num of samples.
    new_task_key = get_new_task_key(_per_model_stats)
    new_task_values = _per_model_stats.pop(new_task_key)
    logger.info(f"[oldnew] split 1. {new_task_key} 2. {_per_model_stats.keys()}")

    composite_scores = []
    old_embeddings = []
    # stage 1: calculate continual-learning metrics for each sample in the old datasets and then select from old datasets
    for (_m, _d), v in _per_model_stats.items():
        model_seen = _m.lower()
        each_dataset = _d.split("@")[-1].lower()

        if each_dataset not in model_seen:
            logger.warning(f"skipping {_m} {_d}")
            continue

        logger.info(f"loading {_m} {_d}")
        # each value has one or three keys:
        # - for the current model M0:D1:D2 (i.e. grad(M0, seen_dataset_sample))
        #   grad_tokenmean_layer_n
        # - just before learning a seen dataset (e.g. for D1, it is grad(M0, seen_dataset_sample))
        #   f"prev_grad_tokenmean_layer_n" (if model has seen the dataset before)
        # - just after learning a seen dataset (i.e. for D1, it is grad(M0:D1, seen_dataset_sample))
        #   f"next_grad_tokenmean_layer_n" (if model has seen the dataset before)

        # compute: (you may choose a random new_dataset_sample for each seen_dataset_sample)

        # 1. interference:
        #   -cos(grad(M0:D1:D2, seen_dataset_sample), grad(M0:D1:D2, new_dataset_sample))
        # 2. drift:
        #   cos(grad(M0:D1:D2, seen_dataset_sample), grad(M0:D1, seen_dataset_sample))
        #   - cos(grad(M0:D1:D2, seen_dataset_sample), grad(M0, seen_dataset_sample))
        # 3. rarity: -cos(grad(M0:D1:D2, seen_dataset_sample), grad(M0, seen_dataset_sample))
        #   calculate
        g_old_current = v[EmbeddingTypes.grad_tokenmean_layer_n]
        g_old_beforelearn = v[f"prev_{EmbeddingTypes.grad_tokenmean_layer_n}"]  # ty:ignore[invalid-argument-type]
        g_old_afterlearn = v[f"next_{EmbeddingTypes.grad_tokenmean_layer_n}"]  # ty:ignore[invalid-argument-type]
        old_embeddings.append(g_old_current)

        # select new_task_sample for each old sample to form a tensor of shape (n_samples, embedding_dim)
        g_new_current = _match_sample_count(
            new_task_values[EmbeddingTypes.grad_tokenmean_layer_n],
            g_old_current.shape[0],
        )

        interference = -torch.cosine_similarity(g_old_current, g_new_current)
        drift = torch.cosine_similarity(
            g_old_current, g_old_beforelearn
        ) - torch.cosine_similarity(g_old_current, g_old_afterlearn)
        rarity = -torch.cosine_similarity(g_old_current, g_old_beforelearn)

        composite_score = interference + drift + rarity
        composite_scores.append(composite_score)

    # then use this score to do old sample selection, 5% of the total
    assert len(composite_scores) > 0
    composite_scores = torch.cat(composite_scores, dim=0)
    grad_seen_current = torch.cat(old_embeddings, dim=0)
    old_per_sample_clusterid, _ = get_cluster_ids_and_centers(
        grad_seen_current, n_clusters=n_clusters, seed=SEED
    )
    old_dataset_selection_mask = select_cluster_stratified(
        per_sample_clusterid=old_per_sample_clusterid,
        budget=int(len(composite_scores) * budget),
        method=method,
        scores=composite_scores,
        embeddings=grad_seen_current,
        seed=SEED,
    )

    # stage 2: determine "new task samples" that are less destructive
    # and now we are using interference.
    g_new_current = new_task_values[EmbeddingTypes.grad_tokenmean_layer_n]
    if grad_seen_current is None or len(grad_seen_current) == 0:
        new_interference = torch.zeros(len(g_new_current), device=g_new_current.device)
    else:
        g_old_for_new = _match_sample_count(grad_seen_current, len(g_new_current))
        new_interference = -torch.cosine_similarity(g_new_current, g_old_for_new)

    new_dataset_selection_mask = _select_with_method(
        new_interference,
        g_new_current,
        int(len(g_new_current) * (1 - budget)),
        method=method,
        seed=SEED,
    )

    # concat, respecting: index of new_task_key in per_model_stats
    start_idx = 0
    old_start_idx = 0
    final_selection_mask = np.zeros(
        len(composite_scores) + len(g_new_current), dtype=bool
    )
    for k, v in per_model_stats.items():
        n_samples = len(v[EmbeddingTypes.grad_tokenmean_layer_n])
        if k == new_task_key:
            final_selection_mask[start_idx : start_idx + n_samples] = (
                new_dataset_selection_mask[:n_samples]
            )
        else:
            final_selection_mask[start_idx : start_idx + n_samples] = (
                old_dataset_selection_mask[old_start_idx : old_start_idx + n_samples]
            )
            old_start_idx += n_samples

        start_idx += n_samples

    return old_per_sample_clusterid, final_selection_mask


def get_new_task_key(per_model_stats: dict[tuple[str, str], dict]) -> tuple[str, str]:
    """Get the new task key that is being learned in this round."""
    for (_m, _d), v in per_model_stats.items():
        model_seen = _m.lower()
        each_dataset = _d.split("@")[-1].lower()
        if each_dataset not in model_seen:
            return (_m, _d)

    raise ValueError("No valid task key found in per_model_stats")
