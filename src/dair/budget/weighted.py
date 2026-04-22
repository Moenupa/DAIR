from typing import TYPE_CHECKING

from .uniform import assign_budget_uniform

if TYPE_CHECKING:
    import torch


def assign_budget_weighted(
    per_cluster_samplecount: dict[int, int],
    budget: int,
    per_cluster_probs: "torch.Tensor",
) -> dict[int, int]:
    n_clusters = len(per_cluster_samplecount)
    assert n_clusters == len(per_cluster_probs)

    # a total probs of 0 means all samples in clusters are eqivalent,
    # so we end up with a uniform distribution
    # of course probs can never <0, but we check for <= 0 to be safe against numerical issues
    if per_cluster_probs.sum().item() <= 0:
        return assign_budget_uniform(per_cluster_samplecount, budget)

    # normalize for probability distribution
    # to get per-cluster budgets
    per_cluster_probs = per_cluster_probs.float() * budget / per_cluster_probs.sum()
    per_cluster_budgets = {
        cluster_id: int(cluster_budget.item())
        for cluster_id, cluster_budget in enumerate(per_cluster_probs)
    }

    # adjust budgets to not exceed cluster sizes, distributing overflow to subsequent clusters
    for seen_clusters, (cluster_id, original_budget) in enumerate(
        per_cluster_budgets.items()
    ):
        # do not adjust if budget <= original size
        # to preserve the score-weighted distribution as much as possible
        if original_budget <= per_cluster_samplecount[cluster_id]:
            continue

        # trigger redistribution if budget > original size
        # adjust budget -> original size and reallocate the excess budget to remaining clusters
        overflow = original_budget - per_cluster_samplecount[cluster_id]  # >0
        per_cluster_budgets[cluster_id] = per_cluster_samplecount[cluster_id]

        remaining_clusters = n_clusters - seen_clusters - 1
        if remaining_clusters > 0:
            a, b = overflow // remaining_clusters, overflow % remaining_clusters
            for next_cluster_id, _ in list(per_cluster_budgets.items())[
                seen_clusters + 1 :
            ]:
                per_cluster_budgets[next_cluster_id] += a
                if b > 0:
                    per_cluster_budgets[next_cluster_id] += 1
                    b -= 1

    return per_cluster_budgets
