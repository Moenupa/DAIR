import numpy as np

from dair.scoring_selection import (
    _botk,
    _ccs,
    _midk,
    _random,
    _topk,
)


def test_select_random_count():
    mask = _random(1000, 100, seed=0)
    assert mask.sum() == 100


def test_select_random_reproducible():
    a = _random(200, 50, seed=42)
    b = _random(200, 50, seed=42)
    assert np.array_equal(a, b)


def test_select_topk_picks_lowest():
    scores = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    mask = _topk(scores, 2)
    # indices of the two lowest scores: 1 (1.0) and 3 (2.0)
    assert set(np.where(mask)[0]) == {1, 3}


def test_select_topk_count():
    scores = np.arange(10, dtype=float)[::-1]
    mask = _topk(scores, 5)
    assert mask.sum() == 5


def test_select_botk_picks_highest():
    scores = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    mask = _botk(scores, 2)
    # indices of the two highest scores: 0 (5.0) and 4 (4.0)
    assert set(np.where(mask)[0]) == {0, 4}


def test_select_mid_centred():
    scores = np.arange(10, dtype=float)
    mask = _midk(scores, 4)
    # sorted idxs = [0,1,...,9], midpoint=5, start=3 → picks [3,4,5,6]
    assert set(np.where(mask)[0]) == {3, 4, 5, 6}


def test_select_ccs_count():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 1, 500)
    mask = _ccs(scores, 100, bins=10, seed=0)
    assert mask.sum() <= 100
    assert mask.sum() > 0
