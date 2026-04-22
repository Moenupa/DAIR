from ..util import sort_dict_by_key, sort_dict_by_val


def assign_budget_uniform(
    per_cluster_samplecount: dict[int, int],
    budget: int,
) -> dict[int, int]:
    remaining_clusters = len(per_cluster_samplecount)
    per_cluster_samplecount_increasing = sort_dict_by_val(per_cluster_samplecount)
    remaining_budget = budget
    out: dict[int, int] = {}

    for seen_clusters, (cluster_id, cluster_size) in enumerate(
        per_cluster_samplecount_increasing.items()
    ):
        share = (remaining_budget + remaining_clusters - 1) // remaining_clusters

        if cluster_size < share:
            # This cluster cannot use its full fair share; give it all it can take.
            out[cluster_id] = cluster_size
            remaining_budget -= cluster_size
            remaining_clusters -= 1
        else:
            # This cluster and all larger ones can take the current share.
            for remaining_cluster_id, _ in list(
                per_cluster_samplecount_increasing.items()
            )[seen_clusters:]:
                out[remaining_cluster_id] = share

            break

    return sort_dict_by_key(out)
