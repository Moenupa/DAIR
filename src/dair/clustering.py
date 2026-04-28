import torch
from sklearn.cluster import MiniBatchKMeans

DEFAULT_KMEANS_BATCH_SIZE = 8192


def kmeans(
    x: torch.Tensor,
    n_clusters: int,
    batch_size: int = DEFAULT_KMEANS_BATCH_SIZE,
    seed: int | None = None,
) -> MiniBatchKMeans:
    kms = MiniBatchKMeans(
        n_clusters=n_clusters, batch_size=batch_size, random_state=seed
    )
    kms.fit(x.cpu().float().numpy())
    return kms
