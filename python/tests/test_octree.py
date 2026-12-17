"""Tests of raum.spatial.Octree.

Neighbor searches must equal the kd-tree's exactly and scipy's up to its tie order; box and
ray queries must equal brute force over the points and the leaf cells.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

import raum
from raum.spatial import KdTree, Octree


def cloud(n: int, seed: int = 0, grid: float | None = None) -> NDArray[np.float32]:
    """Return `n` random points in a 2 m cube, snapped to `grid` meters for ties."""
    p = np.random.default_rng(seed).uniform(-1, 1, (n, 3))
    if grid is not None:
        p = np.round(p / grid) * grid
    return p.astype(np.float32)


@pytest.mark.parametrize(("n", "grid"), [(1, None), (500, None), (5000, None), (4000, 0.25)])
@pytest.mark.parametrize(("leaf_size", "max_depth"), [(1, 21), (32, 16), (8, 3)])
def test_neighbors_equal_the_kd_tree(
    n: int, grid: float | None, leaf_size: int, max_depth: int
) -> None:
    """knn, radius and hybrid return the kd-tree's indices and distances, tie order included."""
    p = cloud(n, n, grid)
    q = np.concatenate([cloud(200, 1, grid), p[:20], [[np.nan, 0, 0]]]).astype(np.float32)
    tree, kd = Octree(p, leaf_size=leaf_size, max_depth=max_depth), KdTree(p)
    assert len(tree) == n
    for k in (1, 7, n + 3):
        for a, b in zip(tree.knn(q, k), kd.knn(q, k), strict=True):
            np.testing.assert_array_equal(a, b)
    for r in (0.0, 0.25, 0.6):
        for a, b in zip(tree.radius(q, r), kd.radius(q, r), strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(tree.hybrid(q, r, 5), kd.hybrid(q, r, 5), strict=True):
            np.testing.assert_array_equal(a, b)


def test_neighbors_equal_scipy() -> None:
    """The same neighbor sets as scipy's KDTree; distinct distances fix the order."""
    spatial = pytest.importorskip("scipy.spatial")
    p, q = cloud(20000, 3), cloud(500, 4)
    tree, ref = Octree(p), spatial.KDTree(p)
    idx, d2 = tree.knn(q, 10)
    ref_d, ref_i = ref.query(q, 10)
    np.testing.assert_array_equal(idx, ref_i)
    np.testing.assert_allclose(d2, ref_d**2, rtol=1e-5, atol=1e-7)
    idx, _, offsets = tree.radius(q, 0.1)
    for i, found in enumerate(ref.query_ball_point(q, 0.1)):
        assert set(idx[offsets[i] : offsets[i + 1]]) == set(found)


def test_box_matches_brute_force() -> None:
    """Points on the faces are inside; indices come sorted; NaN points are never found."""
    p = cloud(3000, 5, grid=1 / 16)
    p[7] = np.nan
    tree = Octree(p, leaf_size=8)
    rng = np.random.default_rng(6)
    for _ in range(30):
        a, b = np.round(rng.uniform(-1.2, 1.2, (2, 3)) * 8) / 8
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        want = np.flatnonzero(((p >= lo) & (p <= hi)).all(axis=1))
        np.testing.assert_array_equal(tree.in_box(lo, hi), want)
    assert tree.in_box([1, 1, 1], [0, 0, 0]).shape == (0,)
    assert len(tree.in_box([-np.inf] * 3, [np.inf] * 3)) == 2999  # noqa: PLR2004 -- all but the NaN point


def slab(
    o: NDArray[np.float64],
    d: NDArray[np.float64],
    lo: NDArray[np.float64],
    side: NDArray,
    t_max: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return where the ray enters and leaves each cell; it misses where entry > exit."""
    hi = lo + side[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ta, tb = (lo - o) / d, (hi - o) / d
    flat = d == 0
    near = np.where(flat, -np.inf, np.minimum(ta, tb))
    far = np.where(flat, np.inf, np.maximum(ta, tb))
    t0, t1 = np.maximum(near.max(axis=1), 0), np.minimum(far.min(axis=1), t_max)
    inside = (((o >= lo) & (o <= hi)) | ~flat).all(axis=1)
    return np.where(inside, t0, np.inf), t1


def test_ray_crosses_the_leaf_cells_of_brute_force() -> None:
    """The leaves whose cells the ray crosses, by entry distance, ties by node id."""
    p = cloud(5000, 7)
    tree = Octree(p, leaf_size=16)
    leaves = tree.leaves
    lo, side, depth = tree.cells(leaves)
    assert (depth <= tree.max_depth).all()
    rng = np.random.default_rng(8)
    for _ in range(20):
        o, d = rng.uniform(-2, 2, 3), rng.normal(size=3)
        d[rng.integers(0, 3)] = 0  # rays parallel to a face too
        nodes, enter, exit_ = tree.ray(o.astype(np.float32), d.astype(np.float32), 3.0)
        u = d.astype(np.float32).astype(np.float64)
        u /= np.linalg.norm(u)
        o64 = o.astype(np.float32).astype(np.float64)
        t0, t1 = slab(o64, u, lo.astype(np.float64), side.astype(np.float64), 3.0)
        hit, maybe = t0 < t1 - 1e-5, t0 <= t1 + 1e-5
        # Cells only grazed may differ by rounding of the corners; all others must agree.
        assert set(leaves[hit]) <= set(nodes) <= set(leaves[hit | maybe])
        assert (np.diff(enter) >= 0).all()
        assert (enter <= exit_).all()


def test_layout_points_cells_and_leaves() -> None:
    """The unit cube's corners: one leaf per octant, cells of side 0.5."""
    corners = np.array([[(o >> d) & 1 for d in range(3)] for o in range(8)], np.float32)
    tree = Octree(corners, leaf_size=1, max_depth=3)
    assert (tree.num_nodes, tree.leaf_size, tree.max_depth) == (9, 1, 3)
    np.testing.assert_array_equal(tree.leaves, np.arange(1, 9))
    lo, side, depth = tree.cells(tree.leaves)
    np.testing.assert_array_equal(lo, corners * 0.5)
    np.testing.assert_array_equal(side, [0.5] * 8)
    np.testing.assert_array_equal(depth, [1] * 8)
    np.testing.assert_array_equal(tree.points(0), np.arange(8))
    for o in range(8):
        np.testing.assert_array_equal(tree.points(1 + o), [o])
    nodes, enter, exit_ = tree.ray([-1, 0.25, 0.25], [2, 0, 0])
    np.testing.assert_array_equal(nodes, [1, 2])
    np.testing.assert_array_equal(enter, [1.0, 1.5])
    np.testing.assert_array_equal(exit_, [1.5, 2.0])
    assert nodes.dtype == np.int64
    assert enter.dtype == lo.dtype == side.dtype == np.float32
    assert depth.dtype == np.int32


def test_batches_search_within_their_cloud() -> None:
    """Each cloud has its own root; batched queries stay in their cloud, as in the kd-tree."""
    a, b = cloud(300, 9), cloud(400, 10)
    pc = raum.PointCloud.batched(np.concatenate([a, b]), [0, 300, 300, 700])
    tree, kd = Octree(pc), KdTree(pc)
    for x, y in zip(tree.knn(pc, 4), kd.knn(pc, 4), strict=True):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="segments"):
        tree.knn(raum.PointCloud(a), 1)


def test_inputs_are_checked() -> None:
    """Settings, node ids and query arguments are validated; empty trees find nothing."""
    p = cloud(10)
    for kwargs, error in [
        ({"leaf_size": 0}, ValueError),
        ({"leaf_size": -1}, ValueError),
        ({"max_depth": 22}, ValueError),
        ({"max_depth": 300}, ValueError),
        ({"max_depth": -1}, ValueError),
        ({"leaf_size": True}, TypeError),
        ({"max_depth": 2.5}, TypeError),
    ]:
        with pytest.raises(error):
            Octree(p, **kwargs)  # ty: ignore[invalid-argument-type]
    tree = Octree(p)
    with pytest.raises(IndexError):
        tree.points(tree.num_nodes)
    with pytest.raises(IndexError):
        tree.cells([-1])
    with pytest.raises(ValueError, match="shape"):
        tree.in_box([0, 0], [1, 1, 1])
    with pytest.raises(ValueError, match="NaN"):
        tree.in_box([np.nan, 0, 0], [1, 1, 1])
    for args in [([0, 0, 0], [0, 0, 0]), ([np.nan, 0, 0], [1, 0, 0]), ([0, 0, 0], [1, 0, 0], -1.0)]:
        with pytest.raises(ValueError, match="ray"):
            tree.ray(*args)
    with pytest.raises(ValueError, match="radius"):
        tree.radius(p, -1.0)
    with pytest.raises(TypeError):
        tree.knn(p, True)  # noqa: FBT003
    empty = Octree(np.zeros((0, 3), np.float32))
    assert (len(empty), empty.num_nodes) == (0, 0)
    np.testing.assert_array_equal(empty.knn(p[:2], 2)[0], [[-1, -1], [-1, -1]])
    assert empty.ray([0, 0, 0], [1, 0, 0])[0].shape == (0,)


def test_results_do_not_depend_on_thread_count() -> None:
    """One thread and four build the same tree and find the same neighbors."""
    code = (
        "import sys\n"
        "sys.path[:0] = sys.argv[1:]\n"
        "import raum\n"
        "from test_octree import cloud\n"
        "p = cloud(100000, 11)\n"
        "pc = raum.PointCloud.batched(p, [0, 30000, 100000])\n"
        "t = raum.spatial.Octree(pc, leaf_size=16)\n"
        "lo, side, depth = t.cells(t.leaves)\n"
        "for a in (*t.knn(pc, 8), t.leaves, lo, side, depth):\n"
        "    sys.stdout.buffer.write(a.tobytes())\n"
    )
    here = str(Path(__file__).parent)

    def run(threads: str) -> bytes:
        env = os.environ | {"RAYON_NUM_THREADS": threads}
        cmd = [sys.executable, "-c", code, here, str(Path(here).parent)]
        return subprocess.run(cmd, env=env, check=True, capture_output=True).stdout  # noqa: S603

    one = run("1")
    assert len(one) > 100000 * 8 * 12
    assert run("4") == one
