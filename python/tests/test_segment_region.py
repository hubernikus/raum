"""Tests of raum.segment's Euclidean clusters and region growing.

Euclidean clusters must equal the connected components of scipy's radius graph up to label
names. Region growing must equal a line-by-line transcription of PCL's RegionGrowing (PCL is not
available in Python) and recover the faces of a synthetic scene.
"""

import os
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

import raum
from raum import segment


def same_partition(a: NDArray[np.int32], b: NDArray[np.int64]) -> bool:
    """Tell whether `a` and `b` are the same labelling up to names, -1 matching -1 only."""
    if a.shape != b.shape or not np.array_equal(a == -1, b == -1):
        return False
    pairs = np.unique(np.column_stack([a, b]), axis=0)
    return len(np.unique(pairs[:, 0])) == len(np.unique(pairs[:, 1])) == len(pairs)


def scene(n: int, seed: int = 0) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Return `n` points of a floor, two walls and a ball 2 mm noisy, with their part labels."""
    rng = np.random.default_rng(seed)
    part = rng.integers(0, 4, n)
    u, v = rng.uniform(0.05, 2, (2, n))
    ball = rng.normal(size=(n, 3))
    ball = ball / np.linalg.norm(ball, axis=1, keepdims=True) * 0.4 + [1.0, 1.0, 1.0]
    p = np.select(
        [part[:, None] == i for i in range(3)],
        [np.column_stack(c) for c in ([u, v, 0 * u], [0 * u, u, v], [u, 0 * u, v])],
        ball,
    )
    return (p + rng.normal(0, 0.002, p.shape)).astype(np.float32), part


def test_euclidean_clusters_by_size_then_index() -> None:
    """The hand-computed case of the Rust tests: inclusive tolerance, size order, size limits."""
    xs = [0, 1, 2, 10, 11, 20, 21, 22, 23, 30, 40, 41, 42]
    pc = raum.PointCloud([[x, 0, 0] for x in xs])
    labels = segment.euclidean_clusters(pc, 1.0)
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels, [1, 1, 1, 3, 3, 0, 0, 0, 0, 4, 2, 2, 2])
    labels = segment.euclidean_clusters(pc, 1, min_size=2, max_size=3)
    np.testing.assert_array_equal(labels, [0, 0, 0, 2, 2, -1, -1, -1, -1, -1, 1, 1, 1])


def test_euclidean_clusters_batches_and_non_finite_points() -> None:
    """Each cloud of a batch numbers from 0; NaN and inf points are unassigned."""
    pts = [[0, 0, 0], [5, 0, 0], [5.5, 0, 0], [0, 0, 0], [0.2, 0, 0]]
    pc = raum.PointCloud.batched(pts, [0, 3, 3, 5])
    np.testing.assert_array_equal(segment.euclidean_clusters(pc, 1.0), [1, 0, 0, 0, 0])
    pc = raum.PointCloud([[0, 0, 0], [np.nan, 0, 0], [0.5, 0, 0], [np.inf, 0, 0]])
    np.testing.assert_array_equal(segment.euclidean_clusters(pc, 1.0), [0, -1, 0, -1])
    empty = segment.euclidean_clusters(raum.PointCloud(np.zeros((0, 3))), 1.0)
    assert empty.shape == (0,)
    assert empty.dtype == np.int32


@pytest.mark.parametrize(("n", "tolerance"), [(3000, 0.04), (20000, 0.02), (20000, 0.05)])
def test_euclidean_clusters_equal_scipy_connected_components(n: int, tolerance: float) -> None:
    """The same partition as the components of scipy's radius graph, numbered by size."""
    spatial = pytest.importorskip("scipy.spatial")
    csgraph = pytest.importorskip("scipy.sparse.csgraph")
    sparse = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(n)
    p = rng.random((n, 3), dtype=np.float32) * np.float32(n / 3000) ** (1 / 3)
    pairs = spatial.KDTree(p).query_pairs(tolerance, output_type="ndarray")
    graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    count, reference = csgraph.connected_components(graph, directed=False)
    labels = segment.euclidean_clusters(raum.PointCloud(p), tolerance)
    assert 10 < count < n - 10  # noqa: PLR2004 -- neither all singletons nor one cluster
    assert same_partition(labels, reference)
    sizes = np.bincount(labels)
    assert np.all(np.diff(sizes) <= 0)
    # Ties by smallest index: among equal sizes, first points increase with the label.
    first = np.array([np.flatnonzero(labels == lab)[0] for lab in range(len(sizes))])
    assert np.all((np.diff(sizes) < 0) | (np.diff(first) > 0))
    kept = segment.euclidean_clusters(raum.PointCloud(p), tolerance, min_size=2, max_size=5)
    ref_sizes = np.bincount(reference)[reference]
    np.testing.assert_array_equal(kept >= 0, (ref_sizes >= 2) & (ref_sizes <= 5))  # noqa: PLR2004


def pcl_region_growing(  # noqa: PLR0913 -- PCL's settings
    p: NDArray[np.float32],
    normals: NDArray[np.float32],
    curvature: NDArray[np.float32],
    *,
    k: int,
    angle_deg: float,
    curvature_threshold: float | None,
    residual_threshold: float | None,
    smooth_mode: bool,
    min_size: int,
) -> NDArray[np.int64]:
    """Return PCL 1.14.1's RegionGrowing labels, transcribed from region_growing.hpp."""
    spatial = pytest.importorskip("scipy.spatial")
    _, neighbors = spatial.KDTree(p).query(p, k)
    cos = np.float32(np.cos(np.float32(np.radians(angle_deg))))
    labels = np.full(len(p), -1)
    sizes = []
    for initial_seed in np.argsort(curvature, kind="stable"):
        if labels[initial_seed] != -1:
            continue
        segment_number = len(sizes)
        labels[initial_seed] = segment_number
        seeds, size = deque([initial_seed]), 1
        while seeds:
            cur = seeds.popleft()
            for j in neighbors[cur]:
                if labels[j] != -1:
                    continue
                ref = normals[cur] if smooth_mode else normals[initial_seed]
                if abs(np.dot(normals[j], ref)) < cos:
                    continue
                labels[j] = segment_number
                size += 1
                is_a_seed = curvature_threshold is None or curvature[j] <= curvature_threshold
                residual = abs(np.dot(normals[cur], p[cur] - p[j]))
                if residual_threshold is not None and residual > residual_threshold:
                    is_a_seed = False
                if is_a_seed:
                    seeds.append(j)
        sizes.append(size)
    kept = np.array(sizes) >= min_size
    ids = np.where(kept, np.cumsum(kept) - 1, -1)
    return np.where(labels >= 0, ids[labels], -1)


def scene_cloud(n: int, k: int = 20) -> tuple[raum.PointCloud, NDArray[np.int64]]:
    """Return the scene as a cloud with normals and curvature from `k` neighbors."""
    p, part = scene(n)
    pc = raum.PointCloud(p)
    pc.estimate_normals(knn=k)
    return pc, part


SETTINGS = [
    {},
    {"smooth_mode": False, "angle_deg": 20.0},
    {"curvature_threshold": None, "residual_threshold": 0.004, "k": 15},
    {"curvature_threshold": 0.01, "residual_threshold": 0.01, "min_size": 30},
]


@pytest.mark.parametrize("settings", SETTINGS)
def test_region_growing_equals_pcl(settings: dict[str, object]) -> None:
    """Exactly PCL's labels, from the same normals and curvature."""
    pc, _ = scene_cloud(4000)
    normals, curvature = pc.normals, pc.attribute("curvature")
    assert normals is not None
    kwargs = {
        "k": 30,
        "angle_deg": 30.0,
        "curvature_threshold": 0.05,
        "residual_threshold": None,
        "smooth_mode": True,
        "min_size": 1,
    } | settings
    labels = segment.region_growing(pc, **kwargs)  # ty: ignore[invalid-argument-type]
    reference = pcl_region_growing(pc.positions, normals, curvature, **kwargs)  # ty: ignore[invalid-argument-type]
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels, reference)


def test_region_growing_recovers_the_scene() -> None:
    """The floor, the walls and the ball, 7 cm apart at the edges, are exactly the regions."""
    adjusted_rand_score = pytest.importorskip("sklearn.metrics").adjusted_rand_score
    pc, part = scene_cloud(40000)
    labels = segment.region_growing(pc, min_size=200)
    assert adjusted_rand_score(part, labels) == 1.0
    assert same_partition(labels, part)


def test_region_growing_inputs() -> None:
    """Normals are needed, curvature unless its threshold is None; settings are checked."""
    pc = raum.PointCloud([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    with pytest.raises(ValueError, match="normals"):
        segment.region_growing(pc)
    pc.normals = [[0, 0, 1]] * 3
    with pytest.raises(ValueError, match="curvature"):
        segment.region_growing(pc)
    np.testing.assert_array_equal(segment.region_growing(pc, curvature_threshold=None), [0, 0, 0])
    pc.set_attribute("curvature", np.array([0.0, 0.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(segment.region_growing(pc, k=2, max_size=1), [-1, -1, 0])
    for kwargs, error in [
        ({"k": 0}, ValueError),
        ({"k": -1}, ValueError),
        ({"min_size": -1}, ValueError),
        ({"max_size": -1}, ValueError),
        ({"min_size": 3, "max_size": 2}, ValueError),
        ({"angle_deg": -1.0}, ValueError),
        ({"angle_deg": 1e39}, ValueError),
        ({"residual_threshold": 0.0}, ValueError),
        ({"k": True}, TypeError),
        ({"smooth_mode": 1}, TypeError),
        ({"curvature_threshold": "0.1"}, TypeError),
    ]:
        with pytest.raises(error):
            segment.region_growing(pc, **kwargs)  # ty: ignore[invalid-argument-type]
    for args, error in [
        ((-1.0,), ValueError),
        ((np.nan,), ValueError),
        ((1e39,), ValueError),
        ((True,), TypeError),
    ]:
        with pytest.raises(error):
            segment.euclidean_clusters(pc, *args)
    with pytest.raises(TypeError):
        segment.euclidean_clusters(pc, 1.0, min_size=False)


def test_results_do_not_depend_on_thread_count() -> None:
    """One thread and all threads label the scene identically."""
    code = (
        "import sys, numpy as np, raum\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from test_segment_region import scene_cloud\n"
        "pc, _ = scene_cloud(20000)\n"
        "e = raum.segment.euclidean_clusters(pc, 0.01)\n"
        "r = raum.segment.region_growing(pc)\n"
        "sys.stdout.buffer.write(np.concatenate([e, r]).tobytes())\n"
    )
    here = str(Path(__file__).parent)

    def run(threads: str) -> bytes:
        env = os.environ | {"RAYON_NUM_THREADS": threads}
        cmd = [sys.executable, "-c", code, here]
        return subprocess.run(cmd, env=env, check=True, capture_output=True).stdout  # noqa: S603

    one = run("1")
    assert len(one) == 2 * 20000 * 4
    assert run("4") == one
