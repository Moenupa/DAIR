import torch

from dair.from_embeddings import (
    calc_divbased_priority_cluster_probs,
    calc_prototypicality_scores,
    get_cluster_ids_and_centers,
    kmeans,
)


def make_embeddings(n=100, dim=8, seed=0):
    torch.manual_seed(seed)
    return torch.randn(n, dim)


# --- kmeans ---


def test_kmeans_returns_fitted_model():
    emb = make_embeddings()
    kms = kmeans(emb, n_clusters=5, seed=0)
    assert hasattr(kms, "labels_")
    assert len(kms.labels_) == len(emb)


def test_kmeans_cluster_count():
    emb = make_embeddings()
    kms = kmeans(emb, n_clusters=7, seed=0)
    assert kms.cluster_centers_.shape == (7, emb.shape[1])


def test_kmeans_reproducible():
    emb = make_embeddings()
    a = kmeans(emb, n_clusters=5, seed=42)
    b = kmeans(emb, n_clusters=5, seed=42)
    assert (a.labels_ == b.labels_).all()


# --- get_cluster_ids_and_centers ---


def test_get_cluster_ids_shape():
    emb = make_embeddings(n=80, dim=4)
    ids, centers = get_cluster_ids_and_centers(emb, n_clusters=5, seed=0)
    assert ids.shape == (80,)
    assert centers.shape == (5, 4)


def test_get_cluster_ids_dtype():
    emb = make_embeddings()
    ids, centers = get_cluster_ids_and_centers(emb, n_clusters=4, seed=0)
    assert ids.dtype == torch.long
    assert centers.dtype == torch.float32


def test_get_cluster_ids_valid_range():
    emb = make_embeddings()
    n_clusters = 6
    ids, _ = get_cluster_ids_and_centers(emb, n_clusters=n_clusters, seed=0)
    assert ids.min() >= 0
    assert ids.max() < n_clusters


def test_get_cluster_ids_reproducible():
    emb = make_embeddings()
    ids_a, centers_a = get_cluster_ids_and_centers(emb, n_clusters=5, seed=7)
    ids_b, centers_b = get_cluster_ids_and_centers(emb, n_clusters=5, seed=7)
    assert torch.equal(ids_a, ids_b)
    assert torch.allclose(centers_a, centers_b)


# --- calc_prototypicality_scores ---


def test_prototypicality_shape():
    emb = make_embeddings(n=50, dim=4)
    ids, centers = get_cluster_ids_and_centers(emb, n_clusters=5, seed=0)
    scores = calc_prototypicality_scores(emb, ids, centers)
    assert scores.shape == (50,)


def test_prototypicality_non_negative():
    emb = make_embeddings(n=50, dim=4)
    ids, centers = get_cluster_ids_and_centers(emb, n_clusters=5, seed=0)
    scores = calc_prototypicality_scores(emb, ids, centers)
    assert (scores >= 0).all()


def test_prototypicality_zero_for_centroid():
    """A point exactly at its cluster centroid should have distance 0."""
    centers = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    # two samples that are exactly the cluster centers
    emb = centers.clone()
    ids = torch.tensor([0, 1])
    scores = calc_prototypicality_scores(emb, ids, centers)
    assert torch.allclose(scores, torch.zeros(2))


def test_prototypicality_known_distance():
    centers = torch.tensor([[0.0, 0.0]])
    emb = torch.tensor([[3.0, 4.0]])  # L2 distance = 5
    ids = torch.tensor([0])
    scores = calc_prototypicality_scores(emb, ids, centers)
    assert torch.allclose(scores, torch.tensor([5.0]))


# --- calc_divbased_priority_cluster_probs ---


def test_divbased_probs_shape():
    emb = make_embeddings(n=60, dim=4)
    ids, centers = get_cluster_ids_and_centers(emb, n_clusters=4, seed=0)
    probs = calc_divbased_priority_cluster_probs(emb, ids, centers)
    assert probs.shape == (4,)


def test_divbased_probs_sum_to_one():
    emb = make_embeddings(n=60, dim=4)
    ids, centers = get_cluster_ids_and_centers(emb, n_clusters=4, seed=0)
    probs = calc_divbased_priority_cluster_probs(emb, ids, centers)
    assert torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-5)


def test_divbased_probs_non_negative():
    emb = make_embeddings(n=60, dim=4)
    ids, centers = get_cluster_ids_and_centers(emb, n_clusters=4, seed=0)
    probs = calc_divbased_priority_cluster_probs(emb, ids, centers)
    assert (probs >= 0).all()


def test_divbased_probs_uniform_when_all_zero():
    """When all raw scores are 0 (single cluster, one sample), fall back to uniform."""
    emb = torch.zeros(1, 4)
    ids = torch.tensor([0])
    centers = torch.zeros(1, 4)
    probs = calc_divbased_priority_cluster_probs(emb, ids, centers)
    assert torch.allclose(probs, torch.tensor([1.0]))


def test_divbased_probs_empty_cluster_skipped():
    """Clusters with no members should not cause errors and get zero probability."""
    # Force a scenario with 3 declared clusters but only 2 used
    centers = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    emb = torch.tensor([[0.1, 0.0], [-0.1, 0.0]])
    ids = torch.tensor([0, 0])  # cluster 1 and 2 are empty
    probs = calc_divbased_priority_cluster_probs(emb, ids, centers)
    assert probs.shape == (3,)
    assert torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-5)
    assert probs[1] == 0.0
    assert probs[2] == 0.0
