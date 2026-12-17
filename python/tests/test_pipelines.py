"""Pose graph optimization, information matrices and multiway registration, with Open3D parity."""

from typing import Any

import numpy as np
import pytest

import raum
from raum.pipelines import (
    PoseGraph,
    get_information_matrix,
    global_optimization,
    multiway_registration,
)

NODES = 10
SCANS = 4
# Loop closures kept, the share of the room each scan samples, and the coin of box sides.
HALF = 0.5
OUTLIER_SHARE = 0.3
MAX_DRIFT_M = 0.1
MIN_CORRESPONDENCES = 1000
ROT_TOL_RAD = 2e-3
TRANS_TOL_M = 5e-3


def pose(rng: np.random.Generator, rot: float, trans: float) -> np.ndarray:
    """Return a pose with a rotation of Gaussian angles about x, y, z and a Gaussian translation."""
    m = np.eye(4)
    for axis, a in enumerate(rng.normal(0, rot, 3)):
        c, s = np.cos(a), np.sin(a)
        r = np.eye(3)
        i, j = [k for k in range(3) if k != axis]
        r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
        m[:3, :3] = r @ m[:3, :3]
    m[:3, 3] = rng.normal(0, trans, 3)
    return m


def information(rng: np.random.Generator) -> np.ndarray:
    """Return a random symmetric positive definite 6x6 matrix with about 1000 correspondences."""
    a = rng.normal(size=(6, 6))
    m = a @ a.T + 6 * np.eye(6)
    return m * rng.uniform(500, 2000) / m[5, 5]


def noisy_graph(seed: int) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Truth and a graph: noisy odometry, half the loop closures, 30% of those outliers."""
    rng = np.random.default_rng(seed)
    truth = [np.eye(4)] + [pose(rng, 0.3, 1.0) for _ in range(NODES - 1)]
    edges, tfs, infos, uncertain = [], [], [], []
    for i in range(NODES):
        for j in range(i + 1, NODES):
            loop = j != i + 1
            if loop and rng.random() < HALF:
                continue
            noise = (
                pose(rng, 0.5, 0.5)
                if loop and rng.random() < OUTLIER_SHARE
                else pose(rng, 0.01, 0.01)
            )
            edges.append((i, j))
            tfs.append(noise @ np.linalg.inv(truth[j]) @ truth[i])
            infos.append(information(rng))
            uncertain.append(loop)
    nodes = [truth[0]] + [t @ pose(rng, 0.05, 0.05) for t in truth[1:]]
    graph = {
        "nodes": np.array(nodes),
        "edges": np.array(edges),
        "transformations": np.array(tfs),
        "information": np.array(infos),
        "uncertain": uncertain,
    }
    return truth, graph


def test_pose_graph_round_trip() -> None:
    """Every array comes back as given, with confidence 1 by default."""
    _, g = noisy_graph(0)
    pg = PoseGraph(**g)
    np.testing.assert_allclose(pg.nodes, g["nodes"], atol=1e-15)
    np.testing.assert_array_equal(pg.edges, g["edges"])
    np.testing.assert_allclose(pg.transformations, g["transformations"], atol=1e-15)
    np.testing.assert_array_equal(pg.information, g["information"])
    np.testing.assert_array_equal(pg.uncertain, g["uncertain"])
    assert pg.uncertain.dtype == np.bool_
    np.testing.assert_array_equal(pg.confidence, np.ones(len(g["edges"])))
    assert repr(pg) == f"PoseGraph(nodes={NODES}, edges={len(g['edges'])})"
    alone = PoseGraph(np.eye(4)[None])
    assert alone.edges.shape == (0, 2)
    assert alone.information.shape == (0, 6, 6)


def test_bad_input_raises() -> None:
    """Shapes, counts, node ids, connectivity and settings are checked."""
    _, g = noisy_graph(0)
    with pytest.raises(ValueError, match="shape"):
        PoseGraph(np.eye(4))
    with pytest.raises(ValueError, match="need transformations"):
        PoseGraph(g["nodes"], g["edges"])
    with pytest.raises(ValueError, match="entries"):
        PoseGraph(**{**g, "uncertain": [True]})
    with pytest.raises(ValueError, match="not be negative"):
        PoseGraph(**{**g, "edges": -g["edges"]})
    scaled = g["nodes"].copy()
    scaled[:, :3, :3] *= 2
    with pytest.raises(ValueError, match="not a rotation"):
        PoseGraph(**{**g, "nodes": scaled})
    with pytest.raises(ValueError, match="without edges"):
        PoseGraph(g["nodes"], uncertain=[])
    with pytest.raises(ValueError, match="10 nodes"):
        global_optimization(PoseGraph(**{**g, "edges": g["edges"] + 1}))
    split = PoseGraph(np.array([np.eye(4)] * 3), [[0, 1]], [np.eye(4)], [np.eye(6)], [False])
    with pytest.raises(ValueError, match="not connected"):
        global_optimization(split)
    pg = PoseGraph(**g)
    with pytest.raises(ValueError, match="reference_node"):
        global_optimization(pg, reference_node=NODES)
    with pytest.raises(ValueError, match="edge_prune_threshold"):
        global_optimization(pg, edge_prune_threshold=2.0)
    with pytest.raises(TypeError):
        global_optimization(pg, max_iterations=True)


@pytest.mark.parametrize("seed", range(5))
def test_global_optimization_matches_open3d(seed: int) -> None:
    """Poses, kept edges and confidences equal Open3D's global_optimization to rounding."""
    o3d: Any = pytest.importorskip("open3d")
    reg = o3d.pipelines.registration
    truth, g = noisy_graph(seed)
    ref = reg.PoseGraph()
    for p in g["nodes"]:
        ref.nodes.append(reg.PoseGraphNode(p))
    for (i, j), t, info, unc in zip(
        g["edges"], g["transformations"], g["information"], g["uncertain"], strict=True
    ):
        ref.edges.append(reg.PoseGraphEdge(int(i), int(j), t, info, uncertain=unc))
    option = reg.GlobalOptimizationOption(
        max_correspondence_distance=0.075,
        edge_prune_threshold=0.25,
        preference_loop_closure=1.0,
        reference_node=0,
    )
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    reg.global_optimization(
        ref,
        reg.GlobalOptimizationLevenbergMarquardt(),
        reg.GlobalOptimizationConvergenceCriteria(),
        option,
    )
    got = global_optimization(PoseGraph(**g), reference_node=0)
    want_nodes = np.array([np.asarray(n.pose) for n in ref.nodes])
    np.testing.assert_allclose(got.nodes, want_nodes, rtol=0, atol=1e-9)
    want_edges = np.array([(e.source_node_id, e.target_node_id) for e in ref.edges])
    np.testing.assert_array_equal(got.edges, want_edges)
    np.testing.assert_allclose(got.confidence, [e.confidence for e in ref.edges], rtol=0, atol=1e-9)
    assert len(got.edges) < len(g["edges"]), "some outliers are pruned"
    err = [np.abs(p - t)[:3, 3].max() for p, t in zip(got.nodes, truth, strict=True)]
    assert max(err) < MAX_DRIFT_M


def room(rng: np.random.Generator, n: int) -> np.ndarray:
    """Points on the inside of a room with two boxes in it, constraining all six motions."""
    boxes = [
        ([0.0, 0.0, 1.0], [3.0, 2.0, 1.0]),
        ([1.0, 0.5, 0.3], [0.4, 0.3, 0.3]),
        ([-1.2, -0.6, 0.5], [0.3, 0.5, 0.5]),
    ]
    which = np.where(np.arange(n) % 4 == 0, 1 + (np.arange(n) // 4) % 2, 0)
    c = np.array([boxes[k][0] for k in which])
    h = np.array([boxes[k][1] for k in which])
    p = c + rng.uniform(-1, 1, (n, 3)) * h
    axis = rng.integers(0, 3, n)
    side = np.where(rng.random(n) < HALF, -1.0, 1.0)
    rows = np.arange(n)
    p[rows, axis] = c[rows, axis] + side * h[rows, axis]
    return p


def scans(seed: int) -> tuple[list[np.ndarray], list[raum.PointCloud]]:
    """Ground-truth poses and scans of the room seen from them, each half of the points."""
    rng = np.random.default_rng(seed)
    world = room(rng, 40_000)
    truth = []
    out = []
    for i in range(SCANS):
        a = 0.3 * i
        t = np.eye(4)
        t[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
        t[:3, 3] = [0.3 * a, 0.1 * a, 1.0]
        truth.append(t)
        pts = world[rng.random(len(world)) < HALF]
        local = (pts - t[:3, 3]) @ t[:3, :3]
        pc = raum.PointCloud(local)
        pc.estimate_normals(knn=10)
        out.append(pc)
    return truth, out


def test_get_information_matrix_matches_open3d() -> None:
    """Equal to Open3D's get_information_matrix_from_point_clouds up to float32 positions."""
    o3d: Any = pytest.importorskip("open3d")
    truth, clouds = scans(1)
    tf = np.linalg.inv(truth[1]) @ truth[0]
    got = get_information_matrix(clouds[0], clouds[1], 0.02, tf)

    def ref_cloud(pc: raum.PointCloud) -> Any:  # noqa: ANN401 -- Open3D is untyped
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc.positions.astype(np.float64)))

    want = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        ref_cloud(clouds[0]), ref_cloud(clouds[1]), 0.02, tf
    )
    assert got.shape == (6, 6)
    assert got[5, 5] > MIN_CORRESPONDENCES
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-6)
    np.testing.assert_array_equal(get_information_matrix(clouds[0], clouds[1], 1e-9), 0)


def test_multiway_registration_recovers_the_poses() -> None:
    """From poses off by about 3 degrees and 5 cm, every scan lands within 2 mrad and 5 mm."""
    truth, clouds = scans(2)
    rng = np.random.default_rng(0)
    init = np.array([truth[0]] + [t @ pose(rng, 0.03, 0.03) for t in truth[1:]])
    got = multiway_registration(
        clouds, max_correspondence_distance=0.05, coarse_distance=0.3, init=init
    )
    assert got.edges.shape == (SCANS * (SCANS - 1) // 2, 2)
    np.testing.assert_array_equal(got.nodes[0], truth[0])
    for p, t in zip(got.nodes, truth, strict=True):
        d = np.linalg.inv(t) @ p
        angle = np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))
        assert angle < ROT_TOL_RAD
        assert np.linalg.norm(d[:3, 3]) < TRANS_TOL_M
    with pytest.raises(ValueError, match="unknown method"):
        multiway_registration(clouds, max_correspondence_distance=0.05, method="ndt")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="initial poses"):
        multiway_registration(clouds, max_correspondence_distance=0.05, init=init[:2])
    with pytest.raises(ValueError, match="normals"):
        multiway_registration(
            [raum.PointCloud(c.positions) for c in clouds], max_correspondence_distance=0.05
        )
