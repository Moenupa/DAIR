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
    assert mask.sum() == 100


def test_select_ccs_all_same():
    # If all scores are same, should fallback to random and return EXACTLY budget
    scores = np.ones(100)
    mask = _ccs(scores, 20, seed=42)
    assert mask.sum() == 20


def test_ccs_distribution_coverage():
    # Simple test to see if CCS picks from different ranges
    # scores 0 to 99
    scores = np.arange(100, dtype=float)
    # 5th percentile is ~5, 95th is ~95
    # If we pick 10 samples with 10 bins, it should ideally pick 1 from each bin area
    mask = _ccs(scores, 10, bins=10, seed=0)
    assert mask.sum() == 10
    selected_scores = scores[mask]
    # Check that we didn't just pick from one end
    assert selected_scores.min() < 20
    assert selected_scores.max() > 80


def test_ccs_outliers_included():
    # scores from -100 to 200, but 5-95 percentile will be around 0-100
    scores = np.concatenate(
        [
            np.array([-100, -50]),
            np.arange(100, dtype=float),
            np.array([150, 200]),
        ]
    )
    # Total samples: 104
    # Percentiles (5, 95) will exclude the extreme outliers
    mask = _ccs(scores, 10, bins=5, seed=0)
    assert mask.sum() == 10
    # Outliers should be eligible for selection in the boundary bins
    # -100, -50 should be in bin 1
    # 150, 200 should be in bin 5
    # (Just verifying no crash and budget met for now)


def test_ccs_budget_larger_than_bins():
    scores = np.arange(100, dtype=float)
    # budget 50, bins 10 -> approx 5 per bin
    mask = _ccs(scores, 50, bins=10, seed=0)
    assert mask.sum() == 50


def test_ccs_empty_bins_redistribution():
    # Gap in scores should result in empty bins
    scores = np.concatenate([np.arange(10), np.arange(90, 100)])
    # scores are 0-9 and 90-99. Huge gap in middle.
    # 10 bins across 0-99 mean bins for ~10-80 will be empty.
    mask = _ccs(scores, 10, bins=10, seed=0)
    assert mask.sum() == 10
    # Redistribution should ensure we still get 10 samples from available bins


def test_ccs_small_dataset():
    scores = np.array([1.0, 2.0, 3.0])
    # percentile 5 is 1.1, 95 is 2.9 (depending on interpolation, but fixed for small data)
    # _ccs handles high == low check but what about high > low with very few samples?
    mask = _ccs(scores, 2, bins=5, seed=0)
    assert mask.sum() == 2


def test_ccs_exact_budget_fill():
    # Test that it fills exactly if budget > available some-bins items
    scores = np.arange(20, dtype=float)
    # 5 bins -> 4 items per bin area roughly
    # if budget is 15, it should work fine
    mask = _ccs(scores, 15, bins=5, seed=0)
    assert mask.sum() == 15
