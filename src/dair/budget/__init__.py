import logging
import warnings

import torch

from ..util import num_sample_by_clusterid
from .uniform import assign_budget_uniform
from .weighted import assign_budget_weighted


def assign_budget(
    per_sample_clusterid: torch.Tensor,
    budget: int | float,
    per_cluster_probs: torch.Tensor | None = None,
    verbose: bool = False,
) -> dict[int, int]:
    """Assign a sample budget to each cluster.

    Args:
        per_sample_clusterid (torch.Tensor): Cluster IDs for each sample.
        budget (int | float): Total Budget size (positive int) or ratio in range `(0, 1]`.
        per_cluster_probs (torch.Tensor, optional): Probabilities for each cluster. Defaults to None.
        verbose (bool, optional): Whether to log budget before and after assignment. Defaults to False.

    Raises:
        ValueError: If the budget is not a positive int or a ratio in range `(0, 1]`.

    Returns:
        dict[int, int]: Budgets for each cluster `{cluster_id: budget}`.
    """
    if budget <= 0 or (budget > 1 and int(budget) != budget):
        raise ValueError(
            f"budget {budget} must be either 1. a ratio (0,1], 2. a positive int"
        )

    # we treat 1 as ratio, because a total budget of 1 sample does not make sense
    per_cluster_samplecount = num_sample_by_clusterid(per_sample_clusterid)
    if budget >= sum(per_cluster_samplecount.values()) or budget == 1:
        warnings.warn(
            f"Budget or ratio {budget} >= {sum(per_cluster_samplecount.values())}. Not applying deduplication."
        )
        return per_cluster_samplecount

    # convert budget to target num of samples
    budget = (
        int(sum(per_cluster_samplecount.values()) * budget)
        if 0 < budget < 1.0
        else int(budget)
    )

    # CASE 1: Uniform Budget Allocation
    if per_cluster_probs is None and per_sample_clusterid is None:
        return logging_wrapper(
            before=per_cluster_samplecount,
            after=assign_budget_uniform(per_cluster_samplecount, budget),
            verbose=verbose,
        )

    # CASE 2: Score-Weighted Budget Allocation
    if per_cluster_probs is None or per_sample_clusterid is None:
        raise ValueError(
            "Both per_cluster_probs and per_sample_clusterid must be provided for score-weighted budget assignment."
        )
    if len(per_cluster_probs) != len(per_sample_clusterid):
        raise ValueError(
            f"Length of per_cluster_probs ({len(per_cluster_probs)}) != per_sample_clusterid ({len(per_sample_clusterid)})."
        )

    return logging_wrapper(
        before=per_cluster_samplecount,
        after=assign_budget_weighted(
            per_cluster_samplecount, budget, per_cluster_probs
        ),
        verbose=verbose,
    )


def logging_wrapper(before: dict, after: dict, verbose: bool = False):
    if verbose:
        logging.info(f"Before budget assignment: {before}")
        logging.info(f"After budget assignment: {after}")

    return after
