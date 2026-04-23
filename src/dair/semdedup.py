import torch
import torch.nn.functional as F

from .budget import assign_budget
from .util import group_sampleid_by_clusterid


def semdedup(
    # a 2D tensor of shape (num_samples, embedding_dim)
    embeddings: torch.Tensor,
    per_sample_clusterid: torch.Tensor,
    ratio: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Semantic deduplication: remove near-duplicate samples within each cluster.

    For each cluster, samples are ranked by their maximum pairwise cosine similarity
    to any other sample in the cluster. The least-similar (most unique) samples are
    kept up to the cluster's budget.

    Args:
        embeddings: 2D tensor of shape (num_samples, embedding_dim).
        per_sample_clusterid: 1D tensor of shape (num_samples,) with cluster IDs.
        ratio: Fraction of samples to retain, in (0, 1].

    Returns:
        kept_idxs: 1D tensor of indices (into the original embeddings) to keep.
        max_sim: 1D tensor of the per-sample maximum pairwise cosine similarity.
    """
    per_cluster_budget = assign_budget(per_sample_clusterid, budget=ratio)
    per_cluster_sampleidx = group_sampleid_by_clusterid(per_sample_clusterid)

    kept_idxs = []
    max_sim = torch.empty(
        len(embeddings), dtype=embeddings.dtype, device=embeddings.device
    )

    for clusterid, sampleidx in per_cluster_sampleidx.items():
        cluster_emb = F.normalize(embeddings[sampleidx].float(), p=2, dim=-1)
        # pairwise cosine similarity; upper triangle only to avoid self-similarity
        sim = torch.triu(cluster_emb @ cluster_emb.T, diagonal=1)
        # max similarity each sample has with any other sample in the cluster
        M = sim.max(dim=0).values

        max_sim[sampleidx] = M.to(embeddings.dtype)

        # keep the `budget` samples with the lowest max similarity (most unique)
        budget = per_cluster_budget[clusterid]
        local_keep = torch.argsort(M)[:budget]
        kept_idxs.append(sampleidx[local_keep])

    return torch.cat(kept_idxs), max_sim
