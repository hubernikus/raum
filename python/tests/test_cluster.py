"""Tests of raum.cluster: exact results on known inputs and parity with scikit-learn."""

import numpy as np
import pytest
from numpy.typing import NDArray

import raum
from raum import cluster

SQUARE = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [10.0, 0.0, 0.0], [10.0, 0.0, 1.0]]


def blobs(n: int, seed: int = 0) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Return 8 Gaussian blobs of different widths plus 5 % uniform noise, and their labels."""
    rng = np.random.default_rng(seed)
    centers, widths = rng.uniform(-5, 5, (8, 3)), rng.uniform(0.1, 0.5, 8)
    labels = rng.integers(0, 8, n)
    points = centers[labels] + rng.normal(size=(n, 3)) * widths[labels, None]
    noise = n // 20
    points[:noise] = rng.uniform(-6, 6, (noise, 3))
    labels[:noise] = -1
    return points.astype(np.float32), labels


def test_dbscan_known_labels() -> None:
    """Two pairs within eps form clusters with min_samples 2; a lone point is noise."""
    pts = [*SQUARE, [50.0, 0.0, 0.0], [np.nan, 0.0, 0.0]]
    labels = cluster.dbscan(pts, 1.0, 2)
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels, [0, 0, 1, 1, -1, -1])
    np.testing.assert_array_equal(cluster.dbscan(raum.PointCloud(pts), 1.0, 2), labels)
    # Each cloud of a batch is numbered on its own.
    batch = raum.PointCloud.batched(np.array(SQUARE * 2, np.float32), [0, 4, 8])
    np.testing.assert_array_equal(cluster.dbscan(batch, 1.0, 2), [0, 0, 1, 1] * 2)


def test_kmeans_known_result() -> None:
    """Given centers converge to the pair means in two iterations."""
    r = cluster.kmeans(SQUARE, 2, init=[[0, 0, 0], [10, 0, 0]])
    assert isinstance(r, cluster.KMeansResult)
    labels, centers, inertia, n_iter = r.labels, r.centers, r.inertia, r.iterations
    assert (labels.dtype, centers.dtype, inertia.dtype, n_iter.dtype) == (
        np.int32,
        np.float32,
        np.float64,
        np.int64,
    )
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    np.testing.assert_array_equal(centers, [[0, 0, 0.5], [10, 0, 0.5]])
    np.testing.assert_array_equal(inertia, [1.0])
    np.testing.assert_array_equal(n_iter, [2])
    r = cluster.kmeans(SQUARE, 2, seed=3)
    labels, inertia = r.labels, r.inertia
    assert labels[0] == labels[1] != labels[2] == labels[3]
    assert inertia[0] == pytest.approx(1.0, abs=1e-12)


def test_hdbscan_known_groups() -> None:
    """Two separated groups become two clusters, a far point noise."""
    points, _ = blobs(200)
    rng = np.random.default_rng(1)
    pts = np.concatenate([rng.normal(size=(40, 3)), rng.normal(size=(40, 3)) + 20, [[99, 99, 99]]])
    labels = cluster.hdbscan(pts, 10)
    assert labels.dtype == np.int32
    assert len(set(labels[:40]) - {-1}) == len(set(labels[40:80]) - {-1}) == 1
    assert labels[0] != labels[40]
    assert labels[80] == -1
    assert len(cluster.hdbscan(points)) == len(points)


def test_optics_known_result() -> None:
    """Pairs are reached at their distance, each pair's first point is unreachable."""
    r = cluster.optics(SQUARE, 2, cluster_method="dbscan", eps=2.0)
    assert isinstance(r, cluster.OpticsResult)
    labels, ordering, reach = r.labels, r.ordering, r.reachability
    assert (labels.dtype, ordering.dtype, reach.dtype) == (np.int32, np.int64, np.float64)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    np.testing.assert_array_equal(ordering, [0, 1, 2, 3])
    np.testing.assert_array_equal(reach, [np.inf, 1.0, 10.0, 1.0])
    labels = cluster.optics(SQUARE, 2, max_eps=2.0, cluster_method="dbscan").labels
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    assert len(cluster.optics(SQUARE, 2).labels) == len(SQUARE)


def test_mean_shift_known_result() -> None:
    """Each pair shifts to its mean; batches number and offset their modes per cloud."""
    r = cluster.mean_shift(SQUARE, 2.0)
    assert isinstance(r, cluster.MeanShiftResult)
    labels, centers, offsets = r.labels, r.centers, r.offsets
    assert (labels.dtype, centers.dtype, offsets.dtype) == (np.int32, np.float32, np.int64)
    # Equal counts rank by decreasing coordinates, as in scikit-learn.
    np.testing.assert_array_equal(labels, [1, 1, 0, 0])
    np.testing.assert_array_equal(centers, [[10, 0, 0.5], [0, 0, 0.5]])
    np.testing.assert_array_equal(offsets, [0, 2])
    batch = raum.PointCloud.batched(np.array(SQUARE[:2] + SQUARE, np.float32), [0, 2, 6])
    r = cluster.mean_shift(batch, 2.0, bin_seeding=True)
    labels, offsets = r.labels, r.offsets
    np.testing.assert_array_equal(labels, [0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(offsets, [0, 1, 3])


def test_gaussian_mixture_known_result() -> None:
    """Two pairs give two components at the pair means with the pair covariances."""
    eye = np.repeat(np.eye(3, dtype=np.float32)[None], 2, 0)
    r = cluster.gaussian_mixture(
        SQUARE, 2, weights=[0.5, 0.5], means=[[0, 0, 0], [10, 0, 0]], covariances=eye
    )
    assert isinstance(r, cluster.GaussianMixtureResult)
    labels, weights, means, covs = r.labels, r.weights, r.means, r.covariances
    lower_bound, n_iter = r.lower_bound, r.iterations
    assert (weights.dtype, covs.dtype, lower_bound.dtype, n_iter.dtype) == (
        np.float32,
        np.float32,
        np.float64,
        np.int64,
    )
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    np.testing.assert_allclose(weights, [0.5, 0.5], rtol=1e-6)
    np.testing.assert_allclose(means, [[0, 0, 0.5], [10, 0, 0.5]], atol=1e-6)
    expected = np.diag([1e-6, 1e-6, 0.25 + 1e-6])
    np.testing.assert_allclose(covs, [expected, expected], rtol=1e-6, atol=1e-12)
    assert covs.shape == (2, 3, 3)
    labels = cluster.gaussian_mixture(SQUARE, 2, seed=1).labels
    assert labels[0] == labels[1] != labels[2] == labels[3]


def test_argument_validation() -> None:
    """Bad arguments raise the errors of the other bindings."""
    with pytest.raises(ValueError, match="eps"):
        cluster.dbscan(SQUARE, 0.0)
    with pytest.raises(TypeError):
        cluster.dbscan(SQUARE, True)  # noqa: FBT003 -- the bool is the point
    with pytest.raises(ValueError, match="negative"):
        cluster.dbscan(SQUARE, 1.0, -1)
    with pytest.raises(ValueError, match="overflow"):
        cluster.dbscan(SQUARE, 1e39)
    with pytest.raises(ValueError, match="cluster_selection_method"):
        cluster.hdbscan(SQUARE, cluster_selection_method="tree")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="min_cluster_size"):
        cluster.hdbscan(SQUARE, 1)
    with pytest.raises(ValueError, match="not both"):
        cluster.kmeans(SQUARE, 2, init=SQUARE[:2], seed=1)
    with pytest.raises(ValueError, match="init"):
        cluster.kmeans(SQUARE, 2, init=SQUARE[:3])
    with pytest.raises(ValueError, match="k = 5"):
        cluster.kmeans(SQUARE, 5)
    with pytest.raises(ValueError, match="shape"):
        cluster.dbscan([[0.0, 1.0]], 1.0)
    with pytest.raises(ValueError, match="min_samples"):
        cluster.optics(SQUARE, 1)
    with pytest.raises(ValueError, match="cluster_method"):
        cluster.optics(SQUARE, cluster_method="tree")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="eps"):
        cluster.optics(SQUARE, 2, max_eps=1.0, cluster_method="dbscan", eps=2.0)
    with pytest.raises(ValueError, match="bandwidth"):
        cluster.mean_shift(SQUARE, -1.0)
    with pytest.raises(ValueError, match="negative"):
        cluster.mean_shift(SQUARE, 1.0, max_iter=-1)
    with pytest.raises(ValueError, match="together"):
        cluster.gaussian_mixture(SQUARE, 2, weights=[0.5, 0.5])
    with pytest.raises(ValueError, match="sum to 1"):
        cluster.gaussian_mixture(
            SQUARE, 1, weights=[0.5], means=[[0, 0, 0]], covariances=[np.eye(3)]
        )
    with pytest.raises(ValueError, match="ill-defined"):
        cluster.gaussian_mixture(
            SQUARE, 1, weights=[1.0], means=[[0, 0, 0]], covariances=[-np.eye(3)]
        )
    with pytest.raises(ValueError, match="shape"):
        cluster.gaussian_mixture(SQUARE, 1, weights=[1.0], means=[[0, 0, 0]], covariances=[1.0])


def test_empty_input() -> None:
    """No points, no labels."""
    empty = np.empty((0, 3), np.float32)
    assert len(cluster.dbscan(empty, 1.0)) == 0
    assert len(cluster.hdbscan(empty)) == 0
    assert len(cluster.optics(empty).labels) == 0
    assert cluster.mean_shift(empty, 1.0).centers.shape == (0, 3)


sklearn = pytest.importorskip("sklearn.cluster", reason="scikit-learn is in the bench image only")
metrics = pytest.importorskip("sklearn.metrics")


@pytest.mark.parametrize(("eps", "min_samples"), [(0.3, 10), (0.15, 4), (0.6, 30), (0.05, 1)])
def test_dbscan_equals_sklearn(eps: float, min_samples: int) -> None:
    """The very same labels as scikit-learn, not only up to a permutation.

    raum tests the radius in float32, sklearn in float64; no pair of this data lies within the
    rounding of eps, so both find the same neighbors.
    """
    points, _ = blobs(5000)
    expected = sklearn.DBSCAN(eps=eps, min_samples=min_samples).fit(points.astype(np.float64))
    np.testing.assert_array_equal(cluster.dbscan(points, eps, min_samples), expected.labels_)


@pytest.mark.parametrize(
    ("kwargs", "min_ari"),
    [
        ({}, 0.999),
        ({"min_cluster_size": 20}, 0.998),
        ({"min_cluster_size": 10, "cluster_selection_epsilon": 0.5}, 1.0),
        ({"min_cluster_size": 200, "allow_single_cluster": True}, 1.0),
        # sklearn's own labels move by as much when only its tie order changes (see below).
        ({"min_cluster_size": 15, "min_samples": 5, "cluster_selection_method": "leaf"}, 0.986),
    ],
)
def test_hdbscan_matches_sklearn(kwargs: dict[str, object], min_ari: float) -> None:
    """Labels agree with scikit-learn's up to a permutation and equal-distance tie order."""
    points, _ = blobs(5000)
    expected = sklearn.HDBSCAN(**kwargs).fit(points.astype(np.float64)).labels_
    labels = cluster.hdbscan(points, **kwargs)  # ty: ignore[invalid-argument-type]
    assert metrics.adjusted_rand_score(labels, expected) >= min_ari
    assert abs(int((labels == -1).sum()) - int((expected == -1).sum())) <= len(points) // 200


def test_hdbscan_differences_are_sklearns_tie_order() -> None:
    """Re-sorting sklearn's own MST with raum's tie order moves its labels to raum's.

    Mutual reachability distances tie whenever a pair lies within both core distances, and
    scikit-learn sorts its MST edges with an unstable argsort, so equal edges merge in an
    arbitrary order. With raum's order (weight, then end points) sklearn's tree gives raum's
    labels up to a permutation and the few points whose ties differ in float32.
    """
    linkage = pytest.importorskip("sklearn.cluster._hdbscan._linkage")
    tree = pytest.importorskip("sklearn.cluster._hdbscan._tree")
    neighbors = pytest.importorskip("sklearn.neighbors")
    points, _ = blobs(5000)
    x = points.astype(np.float64)
    min_cluster_size, min_samples = 15, 5
    dist, _ = neighbors.NearestNeighbors(n_neighbors=min_samples).fit(x).kneighbors(x)
    core = np.ascontiguousarray(dist[:, -1])
    euclidean = metrics.DistanceMetric.get_metric("euclidean")
    mst = linkage.mst_from_data_matrix(x, core, euclidean, 1.0)
    a = np.minimum(mst["current_node"], mst["next_node"])
    b = np.maximum(mst["current_node"], mst["next_node"])
    order = np.lexsort((b, a, mst["distance"]))
    mst = mst[order]
    mst["current_node"], mst["next_node"] = a[order], b[order]
    retied, _ = tree.tree_to_labels(
        linkage.make_single_linkage(mst),
        min_cluster_size,
        cluster_selection_method="leaf",
        allow_single_cluster=False,
    )
    labels = cluster.hdbscan(
        points, min_cluster_size, min_samples=min_samples, cluster_selection_method="leaf"
    )
    assert metrics.adjusted_rand_score(labels, retied) >= 0.998  # noqa: PLR2004


def test_kmeans_from_given_centers_equals_sklearn() -> None:
    """Same centers in, same labels, centers, inertia and iteration count out."""
    points, _ = blobs(5000)
    x = points.astype(np.float64)
    for seed, k in [(0, 8), (1, 3), (2, 20)]:
        init = points[np.random.default_rng(seed).choice(len(points), k, replace=False)]
        km = sklearn.KMeans(k, init=init.astype(np.float64), n_init=1).fit(x)
        r = cluster.kmeans(points, k, init=init)
        np.testing.assert_array_equal(r.labels, km.labels_)
        np.testing.assert_allclose(r.centers, km.cluster_centers_, rtol=0, atol=1e-6)
        assert r.inertia[0] == pytest.approx(km.inertia_, rel=1e-12)
        assert r.iterations[0] == km.n_iter_


def test_kmeans_relocates_empty_clusters_as_sklearn() -> None:
    """A center that no point picks moves to the farthest point, as in scikit-learn."""
    points, _ = blobs(2000)
    init = np.concatenate([points[:3], [[100, 100, 100]]]).astype(np.float32)
    km = sklearn.KMeans(4, init=init.astype(np.float64), n_init=1).fit(points.astype(np.float64))
    r = cluster.kmeans(points, 4, init=init)
    np.testing.assert_array_equal(r.labels, km.labels_)
    np.testing.assert_allclose(r.centers, km.cluster_centers_, rtol=0, atol=1e-6)
    assert r.inertia[0] == pytest.approx(km.inertia_, rel=1e-12)


def test_kmeans_plus_plus_inertia_is_comparable_to_sklearn() -> None:
    """Own k-means++ seeds reach sklearn's inertia within 1 % on the median of 5 seeds."""
    points, truth = blobs(5000)
    x = points.astype(np.float64)
    ours = np.median([cluster.kmeans(points, 8, seed=s).inertia[0] for s in range(5)])
    theirs = np.median([sklearn.KMeans(8, random_state=s).fit(x).inertia_ for s in range(5)])
    assert ours <= theirs * 1.01
    labels = cluster.kmeans(points, 8, seed=0).labels
    assert metrics.adjusted_rand_score(labels[truth >= 0], truth[truth >= 0]) > 0.9  # noqa: PLR2004


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"min_samples": 20, "xi": 0.1},
        {"min_samples": 5, "max_eps": 0.5},
        {"min_samples": 10, "cluster_method": "dbscan", "eps": 0.3},
        {"min_samples": 10, "min_cluster_size": 50, "predecessor_correction": False},
    ],
)
def test_optics_equals_sklearn(kwargs: dict[str, object]) -> None:
    """The very same ordering, reachability and labels as scikit-learn."""
    points, _ = blobs(5000)
    expected = sklearn.OPTICS(**kwargs).fit(points.astype(np.float64))
    r = cluster.optics(points, **kwargs)  # ty: ignore[invalid-argument-type]
    np.testing.assert_array_equal(r.ordering, expected.ordering_)
    np.testing.assert_array_equal(r.reachability, expected.reachability_)
    np.testing.assert_array_equal(r.labels, expected.labels_)


@pytest.mark.parametrize(
    ("bandwidth", "kwargs"),
    [
        (0.8, {}),
        (0.8, {"bin_seeding": True}),
        (1.5, {"bin_seeding": True, "min_bin_freq": 5, "cluster_all": False}),
    ],
)
def test_mean_shift_equals_sklearn(bandwidth: float, kwargs: dict[str, object]) -> None:
    """The same modes, in the same order, and the same labels as scikit-learn."""
    points, _ = blobs(2000)
    expected = sklearn.MeanShift(bandwidth=bandwidth, **kwargs).fit(points.astype(np.float64))
    r = cluster.mean_shift(points, bandwidth, **kwargs)  # ty: ignore[invalid-argument-type]
    np.testing.assert_allclose(r.centers, expected.cluster_centers_, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(r.labels, expected.labels_)
    np.testing.assert_array_equal(r.offsets, [0, len(r.centers)])


mixture = pytest.importorskip("sklearn.mixture")


@pytest.mark.parametrize(("k", "seed"), [(8, 0), (3, 1), (12, 2)])
def test_gaussian_mixture_from_given_parameters_equals_sklearn(k: int, seed: int) -> None:
    """Same parameters in, same labels, parameters, likelihood and iteration count out."""
    points, _ = blobs(5000)
    x = points.astype(np.float64)
    weights = np.full(k, 1 / k, np.float32)
    means = points[np.random.default_rng(seed).choice(len(points), k, replace=False)]
    covs = np.repeat(np.eye(3, dtype=np.float32)[None], k, 0)
    expected = mixture.GaussianMixture(
        k,
        weights_init=weights / weights.sum(dtype=np.float64),
        means_init=means.astype(np.float64),
        precisions_init=np.linalg.inv(covs.astype(np.float64)),
    ).fit(x)
    r = cluster.gaussian_mixture(points, k, weights=weights, means=means, covariances=covs)
    np.testing.assert_array_equal(r.labels, expected.predict(x))
    np.testing.assert_allclose(r.weights, expected.weights_, rtol=0, atol=1e-7)
    np.testing.assert_allclose(r.means, expected.means_, rtol=0, atol=1e-6)
    np.testing.assert_allclose(r.covariances, expected.covariances_, rtol=0, atol=1e-6)
    assert r.lower_bound[0] == pytest.approx(expected.lower_bound_, rel=1e-12)
    assert r.iterations[0] == expected.n_iter_


def test_gaussian_mixture_likelihood_is_comparable_to_sklearn() -> None:
    """Own k-means starts reach sklearn's log-likelihood on the median of 5 seeds."""
    points, truth = blobs(5000)
    x = points.astype(np.float64)
    ours = np.median([cluster.gaussian_mixture(points, 8, seed=s).lower_bound[0] for s in range(5)])
    theirs = np.median(
        [mixture.GaussianMixture(8, random_state=s).fit(x).lower_bound_ for s in range(5)]
    )
    assert ours >= theirs - 1e-3
    labels = cluster.gaussian_mixture(points, 8, seed=0).labels
    assert metrics.adjusted_rand_score(labels[truth >= 0], truth[truth >= 0]) > 0.9  # noqa: PLR2004
