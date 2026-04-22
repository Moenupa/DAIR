import pytest

from dair.budget.uniform import assign_budget_uniform


@pytest.mark.parametrize(
    "cluster_sizes, budget, expected",
    [
        # a uniform cluster size
        ({0: 10, 1: 10, 2: 10}, 9, {0: 3, 1: 3, 2: 3}),
        # some=0 case
        ({0: 0, 1: 10, 2: 0, 3: 20}, 15, {0: 0, 1: 8, 2: 0, 3: 8}),
        # small-and-big cluster cases
        ({0: 10, 1: 100, 2: 100, 3: 100}, 100, {0: 10, 1: 30, 2: 30, 3: 30}),
        ({0: 1, 1: 10, 2: 10, 3: 10}, 10, {0: 1, 1: 3, 2: 3, 3: 3}),
        ({0: 1, 1: 1000, 2: 1000, 3: 1000}, 25, {0: 1, 1: 8, 2: 8, 3: 8}),
        # even more imbalanced case
        ({0: 10, 1: 20, 2: 30, 3: 40}, 50, {0: 10, 1: 14, 2: 14, 3: 14}),
        ({0: 10, 1: 20, 2: 30, 3: 40}, 80, {0: 10, 1: 20, 2: 25, 3: 25}),
        # ceil case
        ({0: 10, 1: 10, 2: 10}, 10, {0: 4, 1: 4, 2: 4}),
        ({0: 2, 1: 5, 2: 5}, 8, {0: 2, 1: 3, 2: 3}),
    ],
)
def test_assign_budget_uniform(
    cluster_sizes: dict[int, int], budget: int, expected: dict[int, int]
):
    result = assign_budget_uniform(cluster_sizes, budget)
    assert result == expected


# @pytest.mark.parametrize(
#     "cluster_sizes, budget, expected",
#     [
#         # a uniform cluster size
#         ({0: 10, 1: 10, 2: 10}, 9, {0: 3, 1: 3, 2: 3}),
#         # some=0 case
#         ({0: 0, 1: 10, 2: 0, 3: 20}, 15, {0: 0, 1: 8, 2: 0, 3: 8}),
#         # small-and-big cluster cases
#         ({0: 10, 1: 100, 2: 100, 3: 100}, 100, {0: 10, 1: 30, 2: 30, 3: 30}),
#         ({0: 1, 1: 10, 2: 10, 3: 10}, 10, {0: 1, 1: 3, 2: 3, 3: 3}),
#         ({0: 1, 1: 1000, 2: 1000, 3: 1000}, 25, {0: 1, 1: 8, 2: 8, 3: 8}),
#         # even more imbalanced case
#         ({0: 10, 1: 20, 2: 30, 3: 40}, 50, {0: 10, 1: 14, 2: 14, 3: 14}),
#         ({0: 10, 1: 20, 2: 30, 3: 40}, 80, {0: 10, 1: 20, 2: 25, 3: 25}),
#         # ceil case
#         ({0: 10, 1: 10, 2: 10}, 10, {0: 4, 1: 4, 2: 4}),
#         ({0: 2, 1: 5, 2: 5}, 8, {0: 2, 1: 3, 2: 3}),
#     ],
# )
# def test_assign_budget_uniform_backup(
#     cluster_sizes: dict[int, int], budget: int, expected: dict[int, int]
# ):
#     from dair.backup.adapt_inf import assign_budget_to_cluster
#     result = assign_budget_to_cluster(list(cluster_sizes.values()), budget)
#     assert result == list(expected.values())
