from enum import StrEnum, auto

import torch
import torch.nn.functional as F


class EmbeddingBasedSelection(StrEnum):
    semdedup = auto()


def semdedup(
    local_embeddings: torch.Tensor,
    budget: int,
) -> torch.Tensor:
    """Semantic deduplication: remove near-duplicate samples within each cluster.

    For each cluster, samples are ranked by their maximum pairwise cosine similarity
    to any other sample in the cluster. The least-similar (most unique) samples are
    kept up to the cluster's budget.

    Args:
        local_embeddings: 2D tensor of shape (num_samples_in_cluster, embedding_dim).
        budget: Number of samples to retain.

    Returns:
        selection_mask: 1D boolean tensor of shape (num_samples_in_cluster,), True for samples to keep.
    """
    selection_mask = torch.zeros(
        len(local_embeddings), dtype=torch.bool, device=local_embeddings.device
    )

    cluster_emb = F.normalize(local_embeddings.float(), p=2, dim=-1)
    # pairwise cosine similarity; upper triangle only to avoid self-similarity
    sim = torch.triu(cluster_emb @ cluster_emb.T, diagonal=1)
    # max similarity each sample has with any other sample in the cluster
    M = sim.max(dim=0).values

    # keep the `budget` samples with the lowest max similarity (most unique)
    local_mask = torch.argsort(M)[:budget]
    selection_mask[local_mask] = True

    return selection_mask
