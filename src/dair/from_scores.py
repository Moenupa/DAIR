import numpy as np


def calc_distribution_entropy(scores: np.ndarray, nbins: int = 50) -> float:
    """Shannon entropy (bits) of the empirical distribution of scores.

    The distribution is estimated by binning the z-score-normalised values
    into `nbins` equal-width bins spanning ±4 standard deviations.

    Args:
        scores: 1-D array of scalar scores.
        nbins: Number of histogram bins.

    Returns:
        Shannon entropy in bits.
    """
    x_std = np.std(scores)
    if x_std == 0:
        return 0.0
    scores = (scores - np.mean(scores)) / x_std

    bins = np.linspace(-4 * x_std, 4 * x_std, nbins)
    counts = np.zeros(nbins)
    for i in range(1, nbins):
        counts[i] = np.sum((scores > bins[i - 1]) & (scores <= bins[i]))

    p = counts / counts.sum()
    p = np.where(p == 0, np.finfo(float).eps, p)
    p = np.nan_to_num(p)
    return float(-np.sum(p * np.log2(p)))


def select_scoretype_by_highest_entropy(
    per_scoretype_scores: dict[str, np.ndarray], idxs: np.ndarray | None = None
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
        v_sub = v[idxs] if idxs is not None else v
        ent = calc_distribution_entropy(v_sub)
        if best_ent is None or ent > best_ent:
            best_ent = ent
            best_scoretype = k

    if best_scoretype is None:
        raise RuntimeError(f"No best score type found in {per_scoretype_scores}.")
    return best_scoretype
