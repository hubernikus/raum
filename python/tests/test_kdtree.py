"""Tests of the KdTree binding against brute force."""

import numpy as np
import pytest

import raum


def brute(pts: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All points ordered by squared distance to `q`, ties by index."""
    d2 = ((pts - q) ** 2).sum(axis=1, dtype=np.float32)
    order = np.lexsort((np.arange(len(pts)), d2))
    return order, d2[order]


@pytest.fixture
def pts() -> np.ndarray:
    """Return a random cloud with duplicates."""
    rng = np.random.default_rng(0)
    p = rng.random((500, 3), dtype=np.float32)
    p[100:110] = p[0]
    return p


def test_knn_matches_brute_force(pts: np.ndarray) -> None:
    """Indices are int64, distances squared float32, ordered by distance then index."""
    tree = raum.KdTree(pts)
    assert len(tree) == len(pts)
    queries = np.vstack([pts[:5], np.full((1, 3), 0.5, dtype=np.float32)])
    idx, d2 = tree.knn(queries, 12)
    assert idx.dtype == np.int64
    assert d2.dtype == np.float32
    assert idx.shape == d2.shape == (6, 12)
    for i, q in enumerate(queries):
        order, dist = brute(pts, q)
        np.testing.assert_array_equal(idx[i], order[:12])
        np.testing.assert_allclose(d2[i], dist[:12], rtol=1e-5, atol=1e-7)


def test_knn_pads_and_nan_finds_nothing() -> None:
    """Fewer than k points, or a NaN query, pad with -1 and inf."""
    tree = raum.KdTree(raum.PointCloud([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    idx, d2 = tree.knn([[0.9, 0.0, 0.0], [np.nan, 0.0, 0.0]], 3)
    np.testing.assert_array_equal(idx, [[1, 0, -1], [-1, -1, -1]])
    assert np.isinf(d2[0, 2])
    assert np.isinf(d2[1]).all()
    idx, d2 = raum.KdTree(np.zeros((0, 3))).knn(np.zeros((2, 3)), 1)
    np.testing.assert_array_equal(idx, [[-1], [-1]])


def test_radius_returns_flat_lists_with_offsets(pts: np.ndarray) -> None:
    """Query i found indices[offsets[i]:offsets[i + 1]], radius inclusive."""
    tree = raum.KdTree(pts)
    queries = pts[:4]
    idx, d2, offsets = tree.radius(queries, 0.2)
    assert offsets.dtype == np.int64
    assert offsets.shape == (5,)
    assert len(idx) == len(d2) == offsets[-1]
    for i, q in enumerate(queries):
        order, dist = brute(pts, q)
        want = order[dist <= np.float32(0.2) ** 2]
        np.testing.assert_array_equal(idx[offsets[i] : offsets[i + 1]], want)
    idx, _, _ = tree.radius(pts[:1], 0.0)
    np.testing.assert_array_equal(idx, [0, *range(100, 110)])


def test_hybrid_caps_radius_search(pts: np.ndarray) -> None:
    """At most k points within r, padded like knn."""
    tree = raum.KdTree(pts)
    idx, _ = tree.hybrid(pts[:1], 0.0, 4)
    np.testing.assert_array_equal(idx, [[0, 100, 101, 102]])
    idx, d2 = tree.hybrid([[5.0, 5.0, 5.0]], 0.1, 2)
    np.testing.assert_array_equal(idx, [[-1, -1]])
    assert np.isinf(d2).all()


def test_rejects_bad_input(pts: np.ndarray) -> None:
    """Wrong shapes and negative radii raise ValueError."""
    tree = raum.KdTree(pts)
    with pytest.raises(ValueError, match="shape"):
        raum.KdTree(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="shape"):
        tree.knn(np.zeros(3), 1)
    with pytest.raises(ValueError, match="radius"):
        tree.radius(pts[:1], -1.0)
    with pytest.raises(ValueError, match="radius"):
        tree.hybrid(pts[:1], float("nan"), 1)


def test_batched_tree_searches_within_each_cloud() -> None:
    """Query cloud b of a batch only finds points of cloud b."""
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float32)
    tree = raum.KdTree(raum.PointCloud.batched(pts, [0, 2, 3]))
    queries = raum.PointCloud.batched(np.zeros((2, 3)), [0, 1, 2])
    idx, _ = tree.knn(queries, 2)
    np.testing.assert_array_equal(idx, [[0, 1], [2, -1]])
    idx, _, offsets = tree.radius(queries, 0.5)
    np.testing.assert_array_equal(idx, [0, 2])
    np.testing.assert_array_equal(offsets, [0, 1, 2])
    idx, _ = tree.hybrid(queries, 0.5, 2)
    np.testing.assert_array_equal(idx, [[0, -1], [2, -1]])
    with pytest.raises(ValueError, match="segments"):
        tree.knn(np.zeros((1, 3)), 1)


def test_huge_k_raises_memory_error(pts: np.ndarray) -> None:
    """A result that cannot be allocated raises instead of aborting."""
    with pytest.raises(MemoryError):
        raum.KdTree(pts).knn(pts[:2], 2**62)


def test_scalar_arguments_follow_the_array_rules(pts: np.ndarray) -> None:
    """Bools raise TypeError; floats that overflow float32 and negative k raise ValueError."""
    tree = raum.KdTree(pts)
    flag = True  # not a literal: ruff flags positional bool literals, and a bool is the point
    for call in [
        lambda: tree.knn(pts[:1], flag),
        lambda: tree.radius(pts[:1], flag),
        lambda: tree.hybrid(pts[:1], 0.1, flag),
    ]:
        with pytest.raises(TypeError, match="bool"):
            call()
    with pytest.raises(ValueError, match="r has finite values that overflow float32"):
        tree.radius(pts[:1], 1e39)
    with pytest.raises(ValueError, match="k must not be negative"):
        tree.knn(pts[:1], -1)
    idx, _ = tree.knn(pts[:1], np.int64(2))  # ty: ignore[invalid-argument-type]
    assert idx.shape == (1, 2)
