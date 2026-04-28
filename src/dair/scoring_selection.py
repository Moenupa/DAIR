import math
from enum import StrEnum, auto
from itertools import pairwise

import numpy as np

from .random_selection import _random


class ScoreBasedSelection(StrEnum):
    top = auto()
    bottom = auto()
    mid = auto()
    ccs = auto()


def score_based_selection(
    method: ScoreBasedSelection,
    scores: np.ndarray,
    budget: int,
    seed: int | None = None,
    ccs_bins: int = 50,
):
    if budget <= 0:
        raise ValueError(f"Budget must be positive, got {budget}.")
    if budget >= len(scores):
        raise ValueError(f"Budget {budget} exceeds number of samples {len(scores)}.")

    match method:
        case ScoreBasedSelection.top:
            return _topk(scores, budget)
        case ScoreBasedSelection.bottom:
            return _botk(scores, budget)
        case ScoreBasedSelection.mid:
            return _midk(scores, budget)
        case ScoreBasedSelection.ccs:
            return _ccs(scores, budget, bins=ccs_bins, seed=seed)
        case _:
            raise ValueError(f"Unknown method: {method!r}")


def _topk(scores: np.ndarray, budget: int) -> np.ndarray:
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(scores)[:budget]] = True
    return mask


def _botk(scores: np.ndarray, budget: int) -> np.ndarray:
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(scores)[-budget:]] = True
    return mask


def _midk(scores: np.ndarray, budget: int) -> np.ndarray:
    sorted_idxs = np.argsort(scores)
    start = (len(scores) - budget) // 2
    mask = np.zeros(len(scores), dtype=bool)
    mask[sorted_idxs[start : start + budget]] = True
    return mask


def _ccs(
    scores: np.ndarray,
    budget: int,
    bins: int = 50,
    seed: int | None = None,
) -> np.ndarray:
    """Confidence-based Curriculum Sampling (CCS).

    Divides the score range [5th, 95th percentile] into ``bins`` equal-width
    bins and samples proportionally from each, redistributing the budget when
    a bin has fewer candidates than requested.  This ensures broad coverage
    of the difficulty spectrum.

    Args:
        scores: 1-D score array of length n_samples.
        budget: Total number of samples to select.
        bins: Number of histogram bins.
        seed: Optional random seed.

    Returns:
        Boolean selection mask of length n_samples.
    """
    rng = np.random.default_rng(seed)
    low = float(np.percentile(scores, 5))
    high = float(np.percentile(scores, 95))
    if high == low:
        return _random(len(scores), budget, seed)

    remaining = budget
    per_bin_budget = math.ceil(budget / bins)

    selected: list[int] = []
    bins_left = bins
    for right, left in pairwise(np.linspace(high, low, bins + 1)):
        candidates = [j for j, s in enumerate(scores) if left < s <= right]
        take = min(per_bin_budget, len(candidates))
        selected.extend(rng.choice(candidates, size=take, replace=False))
        remaining -= take
        if remaining <= 0:
            break
        bins_left -= 1
        if bins_left > 0:
            per_bin_budget = math.ceil(remaining / bins_left)

    mask = np.zeros(len(scores), dtype=bool)
    mask[selected] = True
    return mask
