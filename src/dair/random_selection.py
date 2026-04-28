from enum import StrEnum, auto

import numpy as np
import torch


class RandomSelection(StrEnum):
    random = auto()


def _random(
    n_total: int,
    budget: int,
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros(n_total, dtype=bool)
    mask[rng.choice(n_total, size=min(budget, n_total), replace=False)] = True
    return mask


def random_selection(
    method: RandomSelection,
    score_or_embedding: torch.Tensor,
    budget: int,
    seed: int | None = None,
):
    assert method == RandomSelection.random, f"Unsupported method: {method!r}"
    return _random(len(score_or_embedding), budget, seed=seed)
