import torch
from sklearn.cluster import MiniBatchKMeans

from ..constants import SEED

DEFAULT_KMEANS_BATCH_SIZE = 8192


def kmeans(
    embeddings: torch.Tensor,
    n_clusters: int,
    batch_size: int = DEFAULT_KMEANS_BATCH_SIZE,
    seed: int | None = None,
) -> MiniBatchKMeans:
    """Fit a MiniBatchKMeans model on the given embeddings.

    Args:
        embeddings (torch.Tensor): Input embeddings of shape (n_samples, dim).
        n_clusters (int): Number of clusters to form.
        batch_size (int, optional): Mini-batch size for KMeans. Defaults to DEFAULT_KMEANS_BATCH_SIZE.
        seed (int | None, optional): Random seed for reproducibility. Defaults to None.

    Returns:
        MiniBatchKMeans: Fitted KMeans model with labels_ and cluster_centers_ attributes.
    """
    kms = MiniBatchKMeans(
        n_clusters=n_clusters, batch_size=batch_size, random_state=seed or SEED
    )
    kms.fit(embeddings.cpu().float().numpy())
    return kms


def get_cluster_ids_and_centers(
    embeddings: torch.Tensor,
    n_clusters: int,
    batch_size: int = DEFAULT_KMEANS_BATCH_SIZE,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get cluster IDs and cluster centers using KMeans.

    Args:
        embeddings (torch.Tensor): Input embeddings of shape (n_samples, dim).
        n_clusters (int): Number of clusters to form.
        batch_size (int, optional): Size of the mini-batches. Defaults to DEFAULT_KMEANS_BATCH_SIZE.
        seed (int | None, optional): Random seed for reproducibility. Defaults to None.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - per_sample_clusterid (torch.Tensor): Cluster assignments for each sample.
            - cluster_centers (torch.Tensor): Coordinates of cluster centers of shape (n_clusters, dim).
    """
    kms = kmeans(embeddings, n_clusters, batch_size=batch_size, seed=seed)
    per_sample_clusterid = torch.from_numpy(kms.labels_).long()
    cluster_centers = torch.from_numpy(kms.cluster_centers_).float()
    return per_sample_clusterid, cluster_centers


def calc_prototypicality_scores(
    embeddings: torch.Tensor,
    per_sample_clusterid: torch.Tensor,
    cluster_centers: torch.Tensor,
) -> torch.Tensor:
    """Distance of each sample from its cluster centroid.

    Smaller = more prototypical (closer to cluster center).

    Args:
        embeddings: (n_samples, dim) tensor of sample embeddings.
        per_sample_clusterid: (n_samples,) integer tensor of cluster assignments.
        cluster_centers: (n_clusters, dim) tensor of cluster centroids.

    Returns:
        (n_samples,) tensor of L2 distances to the assigned centroid.
    """
    return torch.linalg.vector_norm(
        embeddings - cluster_centers[per_sample_clusterid], dim=-1
    )


def calc_divbased_priority_cluster_probs(
    embeddings: torch.Tensor,
    per_sample_clusterid: torch.Tensor,
    cluster_centers: torch.Tensor,
) -> torch.Tensor:
    """Diversity-Based Priority cluster probabilities.

    Each cluster's probability is proportional to the product of:
    - mean intra-cluster distance to centroid (internal spread), and
    - mean inter-cluster distance to all other centroids (isolation).

    Args:
        embeddings: (n_samples, dim) tensor.
        per_sample_clusterid: (n_samples,) integer tensor.
        cluster_centers: (n_clusters, dim) tensor of centroids.

    Returns:
        (n_clusters,) probability tensor (sums to 1).
    """
    n_clusters = len(cluster_centers)
    device = embeddings.device

    per_cluster_weights = torch.zeros(n_clusters, device=device)
    for i in range(n_clusters):
        idxs = (per_sample_clusterid == i).nonzero().squeeze(-1)
        if len(idxs) == 0:
            continue
        intra = torch.mean(
            torch.linalg.vector_norm(embeddings[idxs] - cluster_centers[i], dim=-1)
        )
        inter = torch.mean(
            torch.linalg.vector_norm(cluster_centers - cluster_centers[i], dim=-1)
        )
        per_cluster_weights[i] = intra * inter

    sum_of_weights = per_cluster_weights.sum()
    if sum_of_weights == 0:
        return torch.ones(n_clusters, device=device) / n_clusters
    return per_cluster_weights / sum_of_weights
