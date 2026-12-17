"""Tests of raum.segment.supervoxels.

Supervoxels must equal a line-by-line transcription of PCL's SupervoxelClustering (PCL is not
available in Python) with raum's documented orders and its seed fix, and score well against the
parts of a synthetic scene by boundary recall and undersegmentation error.
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

import raum
from benchmarks.tasks import boundary_recall, undersegmentation_error
from raum import segment

F32 = np.float32
F32_MAX = F32(np.finfo(np.float32).max)
# The 27 voxel offsets in raum's VoxelHash::neighbors order: z, then y, then x.
OFFSETS = [(dx, dy, dz) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def seq_sum(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sum `rows` one after the other, as Rust's iterator sum (numpy's sum is pairwise)."""
    return np.cumsum(rows, axis=0)[-1]


def voxel_grid(
    points: NDArray[np.float32], size: float
) -> tuple[list[list[int]], dict[tuple[int, ...], int]]:
    """Return the occupied voxels' point lists in order of their first point, and key -> index."""
    keys = np.floor(points.astype(np.float64) / np.float64(F32(size))).astype(np.int64)
    index: dict[tuple[int, ...], int] = {}
    members: list[list[int]] = []
    for i, k in enumerate(map(tuple, keys.tolist())):
        if not np.isfinite(points[i]).all():
            continue
        if k not in index:
            index[k] = len(members)
            members.append([])
        members[index[k]].append(i)
    return members, index


def unit(v: NDArray[np.float64]) -> NDArray[np.float32]:
    """Normalize in f64, the zero vector staying zero."""
    norm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v / norm if norm > 0 else v).astype(F32)


def pcl_supervoxels(  # noqa: C901, PLR0912, PLR0913, PLR0915 -- one transcription of PCL
    points: NDArray[np.float32],
    voxel: float,
    seed: float,
    *,
    normals: NDArray[np.float32] | None = None,
    colors: NDArray[np.float32] | None = None,
    spatial: float = 0.4,
    normal: float = 1.0,
    color: float = 0.1,
) -> tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.float32], NDArray[np.int64]]:
    """Transcribe PCL 1.14.1's SupervoxelClustering::extract for one cloud.

    Orders and fixes follow raum's documentation: the voxel grid starts at the origin, voxels
    are numbered by first point, seed cells by first voxel centroid, leaves visit by index, each
    helper starts at its seed voxel with distance 0, duplicate seeds are dropped.
    """
    voxel_f, seed_f = F32(voxel), F32(seed)
    w_spatial, w_normal, w_color = F32(spatial), F32(normal), F32(color)
    # OctreePointCloudAdjacency: leaves with their mean point, 26 neighbors and themselves.
    members, index = voxel_grid(points, voxel)
    keys = list(index)
    near = [
        [index[n] for o in OFFSETS if (n := (k[0] + o[0], k[1] + o[1], k[2] + o[2])) in index]
        for k in keys
    ]
    xyz = np.array([seq_sum(points[m].astype(np.float64)) / len(m) for m in members])
    xyz = xyz.astype(F32).reshape(-1, 3)
    rgb = np.zeros_like(xyz)
    if colors is not None:
        rgb = np.array([seq_sum(colors[m].astype(np.float64)) / len(m) for m in members], F32)
    # computeVoxelData: normals of the voxel, its neighbors and theirs, towards the origin.
    nrm = np.zeros_like(xyz)
    for v in range(len(members)):
        if normals is not None:
            given = normals[members[v]].astype(np.float64)
            nrm[v] = unit(seq_sum(given[np.isfinite(given).all(axis=1)]))
            continue
        idx = [v] + [i for n in near[v] for i in [n, *near[n]]]
        p = xyz[idx].astype(np.float64)
        mean = seq_sum(p) / len(idx)
        d = p - mean
        cov = seq_sum(d[:, :, None] * d[:, None, :]) / len(idx)
        if np.trace(cov) <= 0:
            continue
        values, vectors = np.linalg.eigh(cov)
        n = vectors[:, np.argmin(values)]
        n = (n / np.linalg.norm(n)).astype(F32)
        nrm[v] = -n if np.dot(n, xyz[v]) > 0 else n

    def distance(ca: tuple[NDArray, ...], b: int) -> np.float32:
        """VoxelDataDistance in f32: the centroid `ca` against voxel `b`."""
        cx, cr, cn = ca
        dx, dy, dz = cx[0] - xyz[b][0], cx[1] - xyz[b][1], cx[2] - xyz[b][2]
        s = F32(math.sqrt(dx * dx + dy * dy + dz * dz)) / seed_f
        rx, ry, rz = cr[0] - rgb[b][0], cr[1] - rgb[b][1], cr[2] - rgb[b][2]
        c = F32(math.sqrt(rx * rx + ry * ry + rz * rz))
        g = F32(1) - abs(cn[0] * nrm[b][0] + cn[1] * nrm[b][1] + cn[2] * nrm[b][2])
        return F32(g * w_normal + c * w_color + s * w_spatial)

    # selectInitialSupervoxelSeeds: the voxel nearest each seed cell center, if dense enough.
    radius = F32(0.5) * seed_f
    min_points = F32(0.05) * radius * radius * F32(math.pi) / (voxel_f * voxel_f)
    cells, _ = voxel_grid(xyz, seed)
    cell_keys = np.floor(xyz.astype(np.float64) / np.float64(seed_f)).astype(np.int64)
    seeds: list[int] = []
    for cell in cells:
        center = ((cell_keys[cell[0]] + 0.5) * np.float64(seed_f)).astype(F32)
        d2 = [(xyz[:, k] - center[k]) * (xyz[:, k] - center[k]) for k in range(3)]
        nearest = int(np.argmin(d2[0] + d2[1] + d2[2]))
        d2 = [(xyz[:, k] - xyz[nearest, k]) * (xyz[:, k] - xyz[nearest, k]) for k in range(3)]
        count = F32(np.count_nonzero(d2[0] + d2[1] + d2[2] <= radius * radius))
        if nearest not in seeds and count > min_points:
            seeds.append(nearest)
    # createHelpersFromSeedIndices, with the centroid and distance of the seed voxel set.
    owner = [-1] * len(members)
    dist = [F32_MAX] * len(members)
    leaves: list[set[int]] = []
    centroid: list[tuple[NDArray, ...]] = []
    for h, s in enumerate(seeds):
        leaves.append({s})
        owner[s], dist[s] = h, F32(0)
        centroid.append((xyz[s], rgb[s], nrm[s]))
    alive = list(range(len(seeds)))
    # expandSupervoxels: SupervoxelHelper::expand, drop the empty ones, updateCentroid.
    for _ in range(1, int(F32(1.8) * seed_f / voxel_f)):
        for h in alive:
            new_owned = []
            for leaf in sorted(leaves[h]):
                for n in near[leaf]:
                    if owner[n] == h:
                        continue
                    d = distance(centroid[h], n)
                    if d < dist[n]:
                        dist[n] = d
                        if owner[n] >= 0:
                            leaves[owner[n]].discard(n)
                        owner[n] = h
                        new_owned.append(n)
            leaves[h].update(new_owned)
        alive = [h for h in alive if leaves[h]]
        for h in alive:
            ls = sorted(leaves[h])
            centroid[h] = (
                (seq_sum(xyz[ls].astype(np.float64)) / len(ls)).astype(F32),
                (seq_sum(rgb[ls].astype(np.float64)) / len(ls)).astype(F32),
                unit(seq_sum(nrm[ls].astype(np.float64))),
            )
    # getLabeledCloud and getSupervoxelAdjacency.
    label = {h: i for i, h in enumerate(alive)}
    labels = np.full(len(points), -1, np.int32)
    for v, m in enumerate(members):
        if owner[v] >= 0:
            labels[m] = label[owner[v]]
    edges = {
        (min(label[owner[v]], label[owner[n]]), max(label[owner[v]], label[owner[n]]))
        for v in range(len(members))
        for n in near[v]
        if owner[v] >= 0 and owner[n] >= 0 and owner[v] != owner[n]
    }
    return (
        labels,
        np.array([centroid[h][0] for h in alive], F32).reshape(-1, 3),
        np.array([centroid[h][2] for h in alive], F32).reshape(-1, 3),
        np.array(sorted(edges), np.int64).reshape(-1, 2),
    )


def scene(n: int, seed: int = 0) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray]:
    """Return `n` points of a floor, a wall and a ball, 2 mm noisy, their normals and parts.

    The scene lies away from the origin, which the estimated normals turn towards.
    """
    rng = np.random.default_rng(seed)
    part = rng.integers(0, 3, n)
    u, v = rng.uniform(0, 1, (2, n))
    ball = rng.normal(size=(n, 3))
    ball /= np.linalg.norm(ball, axis=1, keepdims=True)
    p = np.select(
        [part[:, None] == 0, part[:, None] == 1],
        [np.column_stack([u, v, 0 * u]), np.column_stack([0 * u, u, v])],
        ball * 0.25 + [0.5, 0.5, 0.5],
    )
    nrm = np.select(
        [part[:, None] == 0, part[:, None] == 1],
        [np.array([0.0, 0, 1]), np.array([1.0, 0, 0])],
        ball,
    )
    p = p + rng.normal(0, 0.002, p.shape) + 2.0
    return p.astype(np.float32), nrm.astype(np.float32), part


def check_equal(pc: raum.PointCloud, reference: tuple[NDArray, ...], **settings: float) -> None:
    """Assert that raum's supervoxels of `pc` equal `reference` exactly."""
    g = segment.supervoxels(pc, **settings)
    labels, centroids, normals, edges = reference
    assert len(centroids) > 10  # noqa: PLR2004 -- a non-trivial case
    np.testing.assert_array_equal(g.labels, labels)
    np.testing.assert_array_equal(g.centroids, centroids)
    np.testing.assert_array_equal(g.normals, normals)
    np.testing.assert_array_equal(g.edges, edges)
    np.testing.assert_array_equal(g.offsets, [0, len(centroids)])


@pytest.mark.parametrize(
    "settings",
    [
        {"voxel_size": 0.05, "seed_size": 0.2},
        {"voxel_size": 0.04, "seed_size": 0.25, "spatial_importance": 1.0},
        {"voxel_size": 0.05, "seed_size": 0.15, "normal_importance": 4.0, "color_importance": 1.0},
    ],
)
def test_supervoxels_equal_pcl_with_given_normals(settings: dict[str, float]) -> None:
    """Given normals make every step exact, so labels, centroids and edges are bit-identical."""
    p, nrm, part = scene(4000)
    rgb = (np.eye(3)[part] * 0.8 + 0.1).astype(np.float32)
    pc = raum.PointCloud(p)
    pc.normals = nrm
    pc.colors = rgb
    weights = {k.removesuffix("_importance"): v for k, v in settings.items() if "importance" in k}
    reference = pcl_supervoxels(
        p, settings["voxel_size"], settings["seed_size"], normals=nrm, colors=rgb, **weights
    )
    check_equal(pc, reference, **settings)


@pytest.mark.parametrize(("n", "seed"), [(4000, 0), (20000, 3)])
def test_supervoxels_equal_pcl_with_estimated_normals(n: int, seed: int) -> None:
    """Nalgebra's and LAPACK's eigenvectors agree to f32 here, so the results are identical."""
    p, _, _ = scene(n, seed)
    check_equal(raum.PointCloud(p), pcl_supervoxels(p, 0.05, 0.2), voxel_size=0.05, seed_size=0.2)


def test_hand_computed_row() -> None:
    """The Rust tests' row: 12 unit voxels, seed cells of 4 seed voxels 1, 5 and 9."""
    pc = raum.PointCloud([[i + 0.5, 0.5, 0.5] for i in range(12)])
    pc.normals = [[0, 0, 1]] * 12
    g = segment.supervoxels(pc, 1.0, 4.0)
    assert g.labels.dtype == np.int32
    assert g.offsets.dtype == g.edges.dtype == np.int64
    assert g.centroids.dtype == g.normals.dtype == np.float32
    np.testing.assert_array_equal(g.labels, np.repeat([0, 1, 2], 4))
    np.testing.assert_array_equal(g.centroids, [[2, 0.5, 0.5], [6, 0.5, 0.5], [10, 0.5, 0.5]])
    np.testing.assert_array_equal(g.normals, [[0, 0, 1]] * 3)
    np.testing.assert_array_equal(g.edges, [[0, 1], [1, 2]])
    assert len(g) == 3  # noqa: PLR2004
    assert repr(g) == "SupervoxelGraph(supervoxels=3, edges=2, points=12)"


def test_supervoxels_recover_the_scene() -> None:
    """Boundaries follow the parts better than the seed grid's cells of the same count do."""
    pytest.importorskip("scipy.spatial")
    p, _, part = scene(40000, seed=1)
    g = segment.supervoxels(raum.PointCloud(p), 0.03, 0.15)
    assert (g.labels >= 0).all()
    grid = np.unique(np.floor(p / 0.15), axis=0, return_inverse=True)[1].ravel()
    assert len(np.unique(grid)) == len(g)
    ue, grid_ue = undersegmentation_error(g.labels, part), undersegmentation_error(grid, part)
    br, grid_br = boundary_recall(p, g.labels, part, 0.03), boundary_recall(p, grid, part, 0.03)
    # Measured: UE 0.017 against 0.063, BR 0.74 against 0.35.
    assert ue < min(0.025, grid_ue / 3), (ue, grid_ue)
    assert br > max(0.65, 1.5 * grid_br), (br, grid_br)


def test_metrics_on_hand_made_labels() -> None:
    """Undersegmentation error and boundary recall of small hand-checked labelings."""
    pytest.importorskip("scipy.spatial")
    truth = np.array([0, 0, 0, 1, 1, 1])
    # The middle supervoxel straddles both parts by one point each.
    assert undersegmentation_error(np.array([0, 0, 1, 1, 2, 2]), truth) == pytest.approx(2 / 6)
    assert undersegmentation_error(np.array([0, 1, 2, 3, 4, 5]), truth) == 0
    p = np.array([[x, 0, 0] for x in range(6)], np.float32)
    # The truth's boundary points are 2 and 3; [0 0 1 1 2 2] has boundaries at 1|2 and 3|4.
    assert boundary_recall(p, np.array([0, 0, 1, 1, 2, 2]), truth, 1.0) == 1
    assert boundary_recall(p, np.array([0, 0, 0, 0, 1, 1]), truth, 1.0) == 0.5  # noqa: PLR2004
    assert boundary_recall(p, np.zeros(6, np.int32), truth, 1.0) == 0
    assert boundary_recall(p, np.array([0, 0, 0, 1, 1, 1]), truth, 1.0) == 1


def test_batches_and_non_finite_points() -> None:
    """Each cloud numbers from 0, edges use global indices; NaN points get -1."""
    row = [[i + 0.5, 0.5, 0.5] for i in range(12)]
    pc = raum.PointCloud.batched(row + row, [0, 12, 12, 24])
    pc.normals = [[0, 0, 1]] * 24
    g = segment.supervoxels(pc, 1.0, 4.0)
    np.testing.assert_array_equal(g.labels, np.tile(np.repeat([0, 1, 2], 4), 2))
    np.testing.assert_array_equal(g.offsets, [0, 3, 3, 6])
    np.testing.assert_array_equal(g.edges, [[0, 1], [1, 2], [3, 4], [4, 5]])
    row[3] = [np.nan, 0, 0]
    pc = raum.PointCloud(row)
    pc.normals = [[0, 0, 1]] * 12
    labels = segment.supervoxels(pc, 1.0, 4.0).labels
    assert labels[3] == -1
    assert (np.delete(labels, 3) >= 0).all()
    g = segment.supervoxels(raum.PointCloud(np.zeros((0, 3))), 1.0, 4.0)
    assert g.labels.shape == (0,)
    assert g.centroids.shape == g.normals.shape == (0, 3)
    assert g.edges.shape == (0, 2)
    np.testing.assert_array_equal(g.offsets, [0, 0])


def test_supervoxels_inputs() -> None:
    """Sizes and importances are checked; bools and strings are no numbers."""
    pc = raum.PointCloud([[0, 0, 0], [1, 0, 0]])
    for args, kwargs, error in [
        ((0.0, 1.0), {}, ValueError),
        ((-1.0, 1.0), {}, ValueError),
        ((1.0, 0.5), {}, ValueError),
        ((np.nan, 1.0), {}, ValueError),
        ((1.0, np.inf), {}, ValueError),
        ((1e39, 1e39), {}, ValueError),
        ((1.0, 2.0), {"spatial_importance": -1.0}, ValueError),
        ((1.0, 2.0), {"normal_importance": np.nan}, ValueError),
        ((1.0, 2.0), {"color_importance": 1e39}, ValueError),
        ((True, 2.0), {}, TypeError),
        ((1.0, "2"), {}, TypeError),
        ((1.0, 2.0), {"color_importance": False}, TypeError),
    ]:
        with pytest.raises(error):
            segment.supervoxels(pc, *args, **kwargs)  # ty: ignore[invalid-argument-type]


def test_results_do_not_depend_on_thread_count() -> None:
    """One thread and all threads give the same supervoxels."""
    code = (
        "import sys\n"
        "sys.path[:0] = sys.argv[1:]\n"
        "import raum\n"
        "from test_segment_supervoxel import scene\n"
        "p, _, _ = scene(40000)\n"
        "pc = raum.PointCloud.batched(p, [0, 15000, 40000])\n"
        "g = raum.segment.supervoxels(pc, 0.03, 0.15)\n"
        "for a in (g.labels, g.offsets, g.centroids, g.normals, g.edges):\n"
        "    sys.stdout.buffer.write(a.tobytes())\n"
    )
    here = str(Path(__file__).parent)

    def run(threads: str) -> bytes:
        env = os.environ | {"RAYON_NUM_THREADS": threads}
        cmd = [sys.executable, "-c", code, here, str(Path(here).parent)]
        return subprocess.run(cmd, env=env, check=True, capture_output=True).stdout  # noqa: S603

    one = run("1")
    assert len(one) > 40000 * 4
    assert run("4") == one
