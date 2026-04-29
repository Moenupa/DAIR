import numpy as np
import torch
import torch.nn.functional as F


def calc_scorebased_cluster_probs(
    scores: torch.Tensor,
    per_sample_clusterid: torch.Tensor,
    cluster_centers: torch.Tensor,
) -> torch.Tensor:
    """Score-Based cluster probabilities.

    Each cluster's probability is proportional to the std (the spread) of scores
    of samples assigned to that cluster.

    Args:
        scores: (n_samples,) tensor of sample scores.
        per_sample_clusterid: (n_samples,) integer tensor of cluster assignments.
        cluster_centers: (n_clusters, dim) tensor of centroids.

    Returns:
        (n_clusters,) probability tensor (sums to 1).
    """
    n_clusters = len(cluster_centers)
    device = scores.device

    per_cluster_weights = torch.zeros(n_clusters, device=device)
    for i in range(n_clusters):
        idxs = (per_sample_clusterid == i).nonzero().squeeze(-1)
        if len(idxs) == 0:
            continue
        per_cluster_weights[i] = scores[idxs].std()

    sum_of_weights = per_cluster_weights.sum()
    if sum_of_weights == 0:
        return torch.ones(n_clusters, device=device) / n_clusters
    return per_cluster_weights / sum_of_weights


def calc_distribution_entropy(scores: torch.Tensor, nbins: int = 50) -> float:
    """Shannon entropy (bits) of the empirical distribution of scores.

    The distribution is estimated by binning the z-score-normalised values
    into `nbins` equal-width bins spanning ±4 standard deviations.

    Args:
        scores: 1-D array of scalar scores.
        nbins: Number of histogram bins.

    Returns:
        Shannon entropy in bits.
    """
    x_std = torch.std(scores).item()
    if x_std == 0:
        return 0.0
    scores = F.normalize(scores, dim=0).cpu().float().numpy()

    bins = np.linspace(-4 * x_std, 4 * x_std, nbins)
    counts = np.zeros(nbins)
    for i in range(1, nbins):
        counts[i] = np.sum((scores > bins[i - 1]) & (scores <= bins[i]))

    p = counts / counts.sum()
    p = np.where(p == 0, np.finfo(float).eps, p)
    p = np.nan_to_num(p)
    return float(-np.sum(p * np.log2(p)))


def select_scoretype_by_highest_entropy(
    per_scoretype_scores: dict[str, torch.Tensor], idxs: torch.Tensor | None = None
) -> str:
    """Return the score key whose distribution has the highest entropy.

    Useful for automatically selecting the most informative scoring signal
    (the "Most Weighted Predictor" heuristic from the backup script).

    Args:
        per_scoretype_scores: Mapping of score name → 1-D score array.
        idxs: Optional subset of indices to evaluate entropy on.

    Returns:
        The key in `per_scoretype_scores` with the highest distribution entropy.
    """
    if not per_scoretype_scores:
        raise ValueError("scores dict is empty.")

    best_scoretype, best_ent = None, None
    for k, v in per_scoretype_scores.items():
        ent = calc_distribution_entropy(v[idxs] if idxs is not None else v)
        if best_ent is None or ent > best_ent:
            best_ent = ent
            best_scoretype = k

    if best_scoretype is None:
        raise RuntimeError(f"No best score type found in {per_scoretype_scores}.")
    return best_scoretype
