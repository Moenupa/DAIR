import torch


def sort_dict_by_key(d: dict[int, int]) -> dict[int, int]:
    return dict(sorted(d.items(), key=lambda item: item[0]))


def sort_dict_by_val(d: dict[int, int]) -> dict[int, int]:
    return dict(sorted(d.items(), key=lambda item: item[1]))


def group_sampleid_by_clusterid(
    per_sample_clusterid: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """Group embeddings by their cluster labels.

    Args:
        per_sample_clusterid: 1D tensor of shape (num_samples,) containing cluster labels for each sample.

    Returns:
        A dictionary mapping each unique cluster label to a tensor of embeddings-idx belonging to that cluster.
    """
    if len(per_sample_clusterid) == 0:
        raise ValueError("sampleIDX-to-clusterIDX mapping tensor is empty.")

    k = int(per_sample_clusterid.max().item())
    # assume you have [0, k] in cluster labels
    per_cluster_sampleidx = {
        i: (per_sample_clusterid == i).nonzero(as_tuple=True)[0] for i in range(k + 1)
    }
    return per_cluster_sampleidx


def num_sample_by_clusterid(
    per_sample_clusterid: torch.Tensor,
) -> dict[int, int]:
    """Count the number of samples in each cluster.

    Args:
        per_sample_clusterid: 1D tensor of shape (num_samples,) containing cluster labels for each sample.

    Returns:
        A dictionary mapping each unique cluster label to the number of samples in that cluster.
    """
    if len(per_sample_clusterid) == 0:
        raise ValueError("sampleIDX-to-clusterIDX mapping tensor is empty.")

    k = int(per_sample_clusterid.max().item())
    # assume you have [0, k] in cluster labels
    per_cluster_samplecount = {
        i: int((per_sample_clusterid == i).sum().item()) for i in range(k + 1)
    }
    return per_cluster_samplecount
