import numpy as np

from dair.selection.random import random_selection


def test_select_random_count():
    mask = random_selection(1000, 100, seed=0)
    assert mask.sum() == 100


def test_select_random_reproducible():
    a = random_selection(200, 50, seed=42)
    b = random_selection(200, 50, seed=42)
    assert np.array_equal(a, b)
