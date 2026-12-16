"""Tests of the global registration bindings, with parity against Open3D and KISS-Matcher."""

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import raum
from raum.registration import ransac, robust

ANGLE = np.deg2rad(120.0)
AXIS = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])


def rotation(axis: NDArray[np.float64], angle: float) -> NDArray[np.float64]:
    """Return the rotation matrix of `angle` radians about the unit `axis` (Rodrigues)."""
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


TRUTH = np.eye(4)
TRUTH[:3, :3] = rotation(AXIS, ANGLE)
TRUTH[:3, 3] = [1.5, -2.0, 0.7]

type Problem = tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64]]


def problem(n: int, inliers: int, seed: int) -> Problem:
    """Return points in a 4 x 3 x 2 m box, their image with 2 mm noise and `n` correspondences.

    The first `inliers` are `(i, i)`; the others pair `i` with a target point at least 0.3 m
    from its true image.
    """
    rng = np.random.default_rng(seed)
    src = rng.uniform(0, 1, (n, 3)) * [4.0, 3.0, 2.0]
    image = src @ TRUTH[:3, :3].T + TRUTH[:3, 3]
    tgt = image + rng.uniform(-0.002, 0.002, (n, 3))
    corr = np.stack([np.arange(n), np.arange(n)], axis=1)
    for i in range(inliers, n):
        while True:
            j = int(rng.integers(n))
            if np.linalg.norm(tgt[j] - image[i]) >= 0.3:  # noqa: PLR2004 - the outlier margin
                corr[i, 1] = j
                break
    return src.astype(np.float32), tgt.astype(np.float32), corr


def errors(t: NDArray[np.float64]) -> tuple[float, float]:
    """Return the rotation error in degrees and the translation error in metres."""
    d = TRUTH[:3, :3].T @ t[:3, :3]
    angle = np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))
    return float(np.rad2deg(angle)), float(np.linalg.norm(t[:3, 3] - TRUTH[:3, 3]))


def clouds(p: Problem) -> tuple[raum.PointCloud, raum.PointCloud]:
    """Return the raum clouds of a problem."""
    return raum.PointCloud(p[0]), raum.PointCloud(p[1])


def corr_inliers(p: Problem, t: NDArray[np.float64], max_m: float) -> NDArray[np.int64]:
    """Return the correspondences within `max_m` under `t`, computed in float64."""
    src, tgt, corr = p
    moved = src[corr[:, 0]].astype(np.float64) @ t[:3, :3].T + t[:3, 3]
    return np.flatnonzero(np.linalg.norm(tgt[corr[:, 1]] - moved, axis=1) <= max_m)


@pytest.mark.parametrize("inliers", [400, 200, 40])
def test_ransac_recovers_the_pose(inliers: int) -> None:
    """RANSAC finds the pose at 0, 50 and 90 % outliers, with the exact inlier set."""
    p = problem(400, inliers, inliers)
    r = ransac(
        *clouds(p),
        p[2],
        max_correspondence_distance=0.05,
        edge_length_threshold=0.9,
        distance_threshold=0.05,
    )
    rot, trans = errors(r.transformation)
    assert r.valid
    assert rot < 0.5  # noqa: PLR2004
    assert trans < 0.02  # noqa: PLR2004
    np.testing.assert_array_equal(r.inliers, np.arange(inliers))
    assert r.inliers.dtype == np.int64
    assert r.transformation.dtype == np.float64
    assert r.fitness > 0.99  # noqa: PLR2004
    assert 0 < r.validations <= r.iterations
    assert "RansacResult(valid=True" in repr(r)


@pytest.mark.parametrize("pruning", ["max_core", "max_clique"])
@pytest.mark.parametrize("inliers", [1000, 500, 100, 10])
def test_robust_recovers_the_pose(inliers: int, pruning: str) -> None:
    """The robust pipeline finds the pose from 0 to 99 % outliers, with the exact inlier set."""
    p = problem(1000, inliers, inliers)
    r = robust(*clouds(p), p[2], noise_bound=0.02, solver_noise_bound=0.015, pruning=pruning)  # ty: ignore[invalid-argument-type]
    rot, trans = errors(r.transformation)
    assert r.valid
    assert rot < 0.5  # noqa: PLR2004
    assert trans < 0.02  # noqa: PLR2004
    np.testing.assert_array_equal(r.inliers, np.arange(inliers))
    assert np.isin(r.inliers, r.pruned).all()
    assert r.rotation_inliers > 0
    assert "RobustResult(valid=True" in repr(r)


def test_degenerate_and_tiny_sets_are_invalid() -> None:
    """Too few or collinear correspondences give an invalid identity result."""
    line = np.zeros((20, 3), np.float32)
    line[:, 0] = np.arange(20) * 0.1
    image = (line @ TRUTH[:3, :3].T + TRUTH[:3, 3]).astype(np.float32)
    corr = np.stack([np.arange(20), np.arange(20)], axis=1)
    src, tgt = raum.PointCloud(line), raum.PointCloud(image)
    for c in [corr, corr[:2], np.zeros((0, 2), np.int64)]:
        r = ransac(src, tgt, c, max_correspondence_distance=0.05)
        assert not r.valid
        np.testing.assert_array_equal(r.transformation, np.eye(4))
        g = robust(src, tgt, c, noise_bound=0.02)
        assert not g.valid


def test_results_do_not_depend_on_threads_and_follow_the_seed() -> None:
    """Calls with the same seed agree exactly; the documented thread independence is in Rust."""
    p = problem(300, 60, 1)
    a = ransac(*clouds(p), p[2], max_correspondence_distance=0.05, seed=3)
    b = ransac(*clouds(p), p[2], max_correspondence_distance=0.05, seed=3)
    np.testing.assert_array_equal(a.transformation, b.transformation)
    assert a.iterations == b.iterations
    g = robust(*clouds(p), p[2], noise_bound=0.02)
    h = robust(*clouds(p), p[2], noise_bound=0.02)
    np.testing.assert_array_equal(g.transformation, h.transformation)


def test_bad_input_raises() -> None:
    """Bad indices, shapes and settings raise ValueError, bools TypeError."""
    p = problem(20, 20, 2)
    src, tgt = clouds(p)
    cases = [
        lambda: ransac(src, tgt, [[0, 20]], max_correspondence_distance=0.1),
        lambda: ransac(src, tgt, [[-1, 0]], max_correspondence_distance=0.1),
        lambda: ransac(src, tgt, [[0, 1, 2]], max_correspondence_distance=0.1),
        lambda: ransac(src, tgt, p[2], max_correspondence_distance=0.1, ransac_n=2),
        lambda: ransac(src, tgt, p[2], max_correspondence_distance=0.1, confidence=2.0),
        lambda: ransac(src, tgt, p[2], max_correspondence_distance=0.1, seed=-1),
        lambda: ransac(src, tgt, p[2], max_correspondence_distance=0.1, max_iterations=-1),
        lambda: robust(src, tgt, p[2], noise_bound=0.0),
        lambda: robust(src, tgt, p[2], noise_bound=0.1, pruning="best"),  # ty: ignore[invalid-argument-type]
        lambda: robust(src, tgt, [[0, 0x1_0000_0000]], noise_bound=0.1),
    ]
    for case in cases:
        with pytest.raises(ValueError):  # noqa: PT011 - each case has its own message
            case()
    with pytest.raises(ValueError, match="noise_bound overflows float32"):
        robust(src, tgt, p[2], noise_bound=1e300)
    with pytest.raises(TypeError, match="bool"):
        ransac(src, tgt, p[2], max_correspondence_distance=True)
    with pytest.raises(TypeError):
        ransac(src, tgt, np.ones((2, 2), bool), max_correspondence_distance=0.1)
    with pytest.raises(TypeError):
        robust(src, tgt, np.ones((2, 2), np.float32), noise_bound=0.1)


@pytest.mark.parametrize("inliers", [300, 150, 60])
def test_ransac_parity_with_open3d(inliers: int) -> None:
    """Open3D and raum, given the same correspondences and checkers, find the same inliers.

    Their random samples differ, so the transforms agree to the noise, not to the last bit.
    """
    o3d = pytest.importorskip("open3d")
    reg = o3d.pipelines.registration
    p = problem(300, inliers, 10 + inliers)
    max_m = 0.05
    r = ransac(
        *clouds(p),
        p[2],
        max_correspondence_distance=max_m,
        edge_length_threshold=0.9,
        distance_threshold=max_m,
    )
    o3d.utility.random.seed(0)
    pcd = [o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x.astype(np.float64))) for x in p[:2]]
    o = reg.registration_ransac_based_on_correspondence(
        pcd[0],
        pcd[1],
        o3d.utility.Vector2iVector(p[2].astype(np.int32)),
        max_m,
        reg.TransformationEstimationPointToPoint(with_scaling=False),
        3,
        [
            reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            reg.CorrespondenceCheckerBasedOnDistance(max_m),
        ],
        reg.RANSACConvergenceCriteria(100000, 0.999),
    )
    np.testing.assert_array_equal(r.inliers, corr_inliers(p, o.transformation, max_m))
    assert abs(r.fitness - o.fitness) <= 1 / 300 + 1e-12
    assert abs(r.inlier_rmse - o.inlier_rmse) < 1e-3  # noqa: PLR2004
    for t in (r.transformation, o.transformation):
        rot, trans = errors(t)
        assert rot < 0.5  # noqa: PLR2004
        assert trans < 0.02  # noqa: PLR2004


@pytest.mark.parametrize("inliers", [1000, 300, 50, 20, 10])
def test_robust_parity_with_kiss_matcher(inliers: int) -> None:
    """The robust pipeline matches KISS-Matcher's prune_and_solve on the same correspondences.

    Both prune by the maximum core and solve in float64 from the same float32 points, so the
    transforms agree to rounding and the inlier counts exactly. At 99 % outliers here the
    outliers form the larger core, and both fail.
    """
    km: Any = pytest.importorskip("kiss_matcher")
    p = problem(1000, inliers, 20 + inliers)
    noise, solver = 0.02, 0.015
    config = km.KISSMatcherConfig(voxel_size=noise)
    config.robin_noise_bound = noise
    config.solver_noise_bound = solver
    matcher = km.KISSMatcher(config)
    src, tgt, corr = p
    sol = matcher.prune_and_solve(list(src[corr[:, 0]]), list(tgt[corr[:, 1]]))
    r = robust(*clouds(p), corr, noise_bound=noise, solver_noise_bound=solver)
    assert r.valid == sol.valid == (inliers > 10)  # noqa: PLR2004
    if not r.valid:
        return
    np.testing.assert_allclose(r.transformation[:3, :3], sol.rotation, atol=1e-9)
    np.testing.assert_allclose(r.transformation[:3, 3], sol.translation, atol=1e-9)
    assert r.rotation_inliers == matcher.get_num_rotation_inliers()
    assert len(r.inliers) == matcher.get_num_final_inliers()
