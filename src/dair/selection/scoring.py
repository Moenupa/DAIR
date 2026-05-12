import math
from enum import StrEnum, auto
from typing import TYPE_CHECKING

import numpy as np

from .random import random_selection

if TYPE_CHECKING:
    import torch


class ScoreBasedSelection(StrEnum):
    top = auto()
    bot = auto()
    mid = auto()
    ccs = auto()


def score_based_selection(
    method: ScoreBasedSelection,
    scores: "torch.Tensor",
    budget: int,
    seed: int | None = None,
    ccs_bins: int = 50,
):
    if budget <= 0:
        raise ValueError(f"Budget must be positive, got {budget}.")
    if budget > len(scores):
        raise ValueError(f"Budget {budget} exceeds number of samples {len(scores)}.")
    if budget == len(scores):
        return np.ones(len(scores), dtype=bool)

    scores_np = scores.cpu().float().numpy()
    match method:
        case ScoreBasedSelection.top:
            return _topk(scores_np, budget)
        case ScoreBasedSelection.bot:
            return _botk(scores_np, budget)
        case ScoreBasedSelection.mid:
            return _midk(scores_np, budget)
        case ScoreBasedSelection.ccs:
            return _ccs(scores_np, budget, bins=ccs_bins, seed=seed)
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
        return random_selection(len(scores), budget, seed)

    # Use digitize for efficient binning and to include outliers/boundaries correctly
    bin_edges = np.linspace(low, high, bins + 1)
    bin_indices = np.digitize(scores, bin_edges)
    # np.digitize:
    # 0: x < bin_edges[0]
    # i: bin_edges[i-1] <= x < bin_edges[i]
    # len(bin_edges): x >= bin_edges[-1]

    remaining = budget
    selected: list[int] = []

    # Iterate from high to low (bins down to 1)
    for b in range(bins, 0, -1):
        if remaining <= 0:
            break

        # Candidates in the current bin
        if b == bins:
            # Include right outliers in the top bin
            candidate_indices = np.where(bin_indices >= bins)[0]
        elif b == 1:
            # Include left outliers in the bottom bin
            candidate_indices = np.where(bin_indices <= 1)[0]
        else:
            candidate_indices = np.where(bin_indices == b)[0]

        # Filter out already selected
        # Convert selected to set for O(1) lookups
        selected_set = set(selected)
        candidates = [idx for idx in candidate_indices if idx not in selected_set]

        if not candidates:
            continue

        per_bin_budget = math.ceil(remaining / b)
        take = min(per_bin_budget, len(candidates))
        selected.extend(rng.choice(candidates, size=take, replace=False))
        remaining -= take

    # Fallback to fill remaining budget from any unselected samples
    if remaining > 0:
        selected_set = set(selected)
        others = [i for i in range(len(scores)) if i not in selected_set]
        if others:
            take = min(remaining, len(others))
            selected.extend(rng.choice(others, size=take, replace=False))

    mask = np.zeros(len(scores), dtype=bool)
    mask[selected] = True
    return mask
