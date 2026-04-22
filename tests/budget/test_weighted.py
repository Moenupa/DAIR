import pytest
import torch

from dair.budget.weighted import assign_budget_weighted


@pytest.mark.parametrize(
    "cluster_sizes, budget, probs, expected",
    [
        # uniform probs, same as uniform budget
        ({0: 10, 1: 10, 2: 10}, 9, [0, 0, 0], {0: 3, 1: 3, 2: 3}),
        ({0: 10, 1: 10, 2: 10}, 9, [1, 1, 1], {0: 3, 1: 3, 2: 3}),
        # some=0 case
        ({0: 0, 1: 10, 2: 0, 3: 20}, 15, [1, 1, 1, 1], {0: 0, 1: 4, 2: 0, 3: 8}),
    ],
)
def test_assign_budget_weighted(
    cluster_sizes: dict[int, int],
    budget: int,
    probs: list[float],
    expected: dict[int, int],
):
    result = assign_budget_weighted(cluster_sizes, budget, torch.tensor(probs))
    assert result == expected
