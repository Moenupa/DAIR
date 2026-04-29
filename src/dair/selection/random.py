from enum import StrEnum, auto

import numpy as np


class RandomSelection(StrEnum):
    random = auto()


def _random(
    n_samples: int,
    budget: int,
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros(n_samples, dtype=bool)
    mask[rng.choice(n_samples, size=min(budget, n_samples), replace=False)] = True
    return mask


def random_selection(
    n_samples: int,
    budget: int,
    seed: int | None = None,
):
    return _random(n_samples, budget, seed=seed)
