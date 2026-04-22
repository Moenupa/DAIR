import pytest
import torch

from dair.util import group_sampleid_by_clusterid


def test_group_sampleid_by_clusterid_basic_grouping():
    labels = torch.tensor([0, 1, 0, 2, 1, 2, 2])

    clusters = group_sampleid_by_clusterid(labels)

    assert set(clusters.keys()) == {0, 1, 2}
    assert torch.equal(clusters[0], torch.tensor([0, 2]))
    assert torch.equal(clusters[1], torch.tensor([1, 4]))
    assert torch.equal(clusters[2], torch.tensor([3, 5, 6]))


def test_group_sampleid_by_clusterid_includes_empty_cluster_for_missing_label():
    labels = torch.tensor([0, 2, 2, 0])

    clusters = group_sampleid_by_clusterid(labels)

    assert set(clusters.keys()) == {0, 1, 2}
    assert torch.equal(clusters[0], torch.tensor([0, 3]))
    assert torch.equal(clusters[1], torch.tensor([], dtype=torch.int64))
    assert torch.equal(clusters[2], torch.tensor([1, 2]))


def test_group_sampleid_by_clusterid_raises_on_empty_labels():
    labels = torch.tensor([], dtype=torch.int64)

    with pytest.raises(ValueError):
        group_sampleid_by_clusterid(labels)
