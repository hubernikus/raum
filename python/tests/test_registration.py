"""Tests of the registration bindings on a synthetic scan with a known transform."""

import numpy as np
import pytest

import raum
from raum.registration import (
    IcpTarget,
    evaluate_registration,
    icp,
    icp_batch,
    preprocess_points,
)

ANGLE = np.deg2rad(5.0)
RMSE_TOL = 1e-4
TRUTH = np.array(
    [
        [np.cos(ANGLE), -np.sin(ANGLE), 0.0, 0.05],
        [np.sin(ANGLE), np.cos(ANGLE), 0.0, -0.03],
        [0.0, 0.0, 1.0, 0.02],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def bumpy(n: int, seed: int) -> np.ndarray:
    """Return `n` points on a bumpy sphere, so every method is fully constrained."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = 1.0 + 0.1 * np.sin(3 * d[:, 0]) * np.cos(2 * d[:, 1])
    return (d * r[:, None]).astype(np.float32)


@pytest.fixture
def pair() -> tuple[raum.PointCloud, raum.PointCloud]:
    """Return the source with features and the target, the source moved by TRUTH."""
    pts = bumpy(3000, 0)
    tgt = preprocess_points(pts, 0.01)
    tgt.transform(TRUTH)
    return preprocess_points(pts, 0.01), tgt


@pytest.mark.parametrize(
    ("method", "optimizer"),
    [
        ("point_to_point", "gauss_newton"),
        ("point_to_point", "closed_form"),
        ("point_to_plane", "gauss_newton"),
        ("gicp", "gauss_newton"),
        ("gicp", "levenberg_marquardt"),
    ],
)
def test_icp_recovers_the_transform(
    pair: tuple[raum.PointCloud, raum.PointCloud], method: str, optimizer: str
) -> None:
    """Every method finds TRUTH with float64 outputs of the documented shapes."""
    src, tgt = pair
    r = icp(
        src,
        tgt,
        max_correspondence_distance=0.5,
        method=method,  # ty: ignore[invalid-argument-type]
        optimizer=optimizer,  # ty: ignore[invalid-argument-type]
        max_iterations=100,
    )
    assert r.converged
    assert r.transformation.dtype == np.float64
    np.testing.assert_allclose(r.transformation, TRUTH, atol=1e-4)
    assert r.num_inliers == len(src)
    assert r.fitness == 1.0
    assert r.inlier_rmse < RMSE_TOL
    assert r.information.shape == (6, 6)
    assert r.rotation_eigenvalues.shape == r.translation_eigenvalues.shape == (3,)
    assert r.iterations >= 1
    assert "converged=True" in repr(r)


def test_vgicp_and_kernel(pair: tuple[raum.PointCloud, raum.PointCloud]) -> None:
    """VGICP with a robust kernel lands near TRUTH, within the voxel discretisation."""
    src, tgt = pair
    r = icp(
        src,
        tgt,
        max_correspondence_distance=0.5,
        method="vgicp",
        voxel_size=0.15,
        voxel_neighbors=7,
        kernel="huber",
        kernel_scale=0.1,
        max_iterations=100,
    )
    np.testing.assert_allclose(r.transformation, TRUTH, atol=1e-2)


def test_init_and_evaluate(pair: tuple[raum.PointCloud, raum.PointCloud]) -> None:
    """Starting at TRUTH stays there; evaluate matches the result's statistics."""
    src, tgt = pair
    r = icp(src, tgt, max_correspondence_distance=0.5, init=TRUTH)
    np.testing.assert_allclose(r.transformation, TRUTH, atol=1e-5)
    fitness, rmse = evaluate_registration(src, tgt, 0.5, TRUTH)
    assert fitness == pytest.approx(r.fitness)
    assert rmse == pytest.approx(r.inlier_rmse, abs=1e-6)
    assert evaluate_registration(src, tgt, 1e-9)[0] < 1.0


def test_batch_matches_single(pair: tuple[raum.PointCloud, raum.PointCloud]) -> None:
    """Cloud b registers to cloud b; a [B, 4, 4] init gives one start per cloud."""
    src, tgt = pair
    srcs = raum.PointCloud.from_clouds([src, src])
    tgts = raum.PointCloud.from_clouds([tgt, tgt])
    init = np.stack([np.eye(4), TRUTH])
    out = icp_batch(srcs, tgts, max_correspondence_distance=0.5, method="gicp", init=init)
    assert len(out) == len(init)
    for r, i in zip(out, init, strict=True):
        single = icp(src, tgt, max_correspondence_distance=0.5, method="gicp", init=i)
        np.testing.assert_array_equal(r.transformation, single.transformation)
    with pytest.raises(ValueError, match="icp_batch"):
        icp(srcs, tgts, max_correspondence_distance=0.5)
    with pytest.raises(ValueError, match=r"offsets|batch"):
        icp_batch(srcs, tgt, max_correspondence_distance=0.5)


def test_init_accepts_drifted_ground_truth(pair: tuple[raum.PointCloud, raum.PointCloud]) -> None:
    """A pose orthonormal only to 1e-4, as in 3DMatch gt.log files, is a valid init."""
    src, tgt = pair
    u, s, vt = np.linalg.svd(TRUTH[:3, :3])
    drifted = TRUTH.copy()
    drifted[:3, :3] = u @ np.diag(s * [1.0, 1.0, 1.0 + 1e-4]) @ vt
    r = icp(src, tgt, max_correspondence_distance=0.5, init=drifted)
    np.testing.assert_allclose(r.transformation, TRUTH, atol=1e-5)
    out = icp_batch(src, tgt, max_correspondence_distance=0.5, init=drifted[None])
    np.testing.assert_array_equal(out[0].transformation, r.transformation)
    with pytest.raises(ValueError, match="rotation"):
        icp(src, tgt, max_correspondence_distance=0.5, init=drifted @ np.diag([-1, 1, 1, 1]))
    far = TRUTH.copy()
    far[0, 3] = 1e39
    with pytest.raises(ValueError, match="transform: translation overflows float32"):
        icp(src, tgt, max_correspondence_distance=0.5, init=far)


def test_bad_input_raises(pair: tuple[raum.PointCloud, raum.PointCloud]) -> None:
    """Unknown names, bad shapes and missing features raise ValueError."""
    src, tgt = pair
    bare = raum.PointCloud(bumpy(100, 1))
    cases = [
        {"method": "ndt"},
        {"optimizer": "adam"},
        {"kernel": "l1"},
        {"voxel_neighbors": 6},
        {"init": np.eye(3)},
        {"method": "point_to_plane", "optimizer": "closed_form"},
    ]
    for kwargs in cases:
        with pytest.raises(ValueError):  # noqa: PT011 - each case has its own message
            icp(src, tgt, max_correspondence_distance=0.5, **kwargs)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="normals"):
        icp(src, bare, max_correspondence_distance=0.5, method="point_to_plane")
    with pytest.raises(ValueError, match="max_iterations must not be negative"):
        icp(src, tgt, max_correspondence_distance=0.5, max_iterations=-1)
    with pytest.raises(ValueError, match="max_correspondence_distance overflows float32"):
        evaluate_registration(src, tgt, 1e40)
    with pytest.raises(TypeError, match="bool"):
        icp(src, tgt, max_correspondence_distance=True)
    with pytest.raises(TypeError, match="bool"):
        preprocess_points(src, 0.1, knn=True)


def test_preprocess_points() -> None:
    """A PointCloud and its positions give the same downsampled cloud with features."""
    pts = bumpy(3000, 2)
    a = preprocess_points(pts, 0.1, knn=8)
    b = preprocess_points(raum.PointCloud(pts), 0.1, knn=8)
    assert 0 < len(a) < len(pts)
    np.testing.assert_array_equal(a.positions, b.positions)
    assert a.normals is not None
    assert a.covariances is not None


def test_prepared_target_gives_the_results_of_its_cloud(
    pair: tuple[raum.PointCloud, raum.PointCloud],
) -> None:
    """An IcpTarget gives icp's exact results; one k-d tree serves every point method."""
    src, tgt = pair
    tree = IcpTarget(tgt)
    voxels = IcpTarget(tgt, method="vgicp", voxel_size=0.15, voxel_neighbors=7)
    ndt = IcpTarget(tgt, method="normal_distributions", voxel_size=0.3, voxel_neighbors=7)
    cases = [
        (tree, {"method": "point_to_point"}),
        (tree, {"method": "point_to_plane"}),
        (tree, {"method": "gicp", "optimizer": "levenberg_marquardt"}),
        (tree, {"method": "symmetric"}),
        (voxels, {"method": "vgicp", "voxel_size": 0.15, "voxel_neighbors": 7}),
        (ndt, {"method": "normal_distributions", "voxel_size": 0.3, "voxel_neighbors": 7}),
    ]
    for prepared, kwargs in cases:
        want = icp(src, tgt, max_correspondence_distance=0.5, **kwargs)  # ty: ignore[invalid-argument-type]
        got = icp(src, prepared, max_correspondence_distance=0.5, **kwargs)  # ty: ignore[invalid-argument-type]
        np.testing.assert_array_equal(got.transformation, want.transformation)
        assert (got.iterations, got.num_inliers, got.error) == (
            want.iterations,
            want.num_inliers,
            want.error,
        )
    # The target is copied: moving the cloud afterwards changes nothing.
    want = icp(src, tree, max_correspondence_distance=0.5).transformation
    moved = raum.PointCloud(tgt.positions)
    prepared = IcpTarget(moved)
    shift = np.eye(4)
    shift[:3, 3] = 0.05
    moved.transform(shift)
    np.testing.assert_array_equal(
        icp(src, prepared, max_correspondence_distance=0.5).transformation, want
    )
    assert not np.array_equal(icp(src, moved, max_correspondence_distance=0.5).transformation, want)


def test_prepared_target_batches(pair: tuple[raum.PointCloud, raum.PointCloud]) -> None:
    """icp_batch takes a prepared batch; icp refuses it."""
    src, tgt = pair
    srcs = raum.PointCloud.from_clouds([src, src])
    tgts = raum.PointCloud.from_clouds([tgt, tgt])
    init = np.stack([np.eye(4), TRUTH])
    want = icp_batch(srcs, tgts, max_correspondence_distance=0.5, method="gicp", init=init)
    got = icp_batch(
        srcs, IcpTarget(tgts), max_correspondence_distance=0.5, method="gicp", init=init
    )
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(g.transformation, w.transformation)
    with pytest.raises(ValueError, match="icp_batch"):
        icp(src, IcpTarget(tgts), max_correspondence_distance=0.5)


def test_prepared_target_bad_input_raises(pair: tuple[raum.PointCloud, raum.PointCloud]) -> None:
    """Mismatched settings and bad arguments raise the binding errors."""
    src, tgt = pair
    voxels = IcpTarget(tgt, method="vgicp", voxel_size=0.15)
    for kwargs in [
        {"method": "vgicp", "voxel_size": 0.2},
        {"method": "vgicp", "voxel_size": 0.15, "voxel_neighbors": 7},
        {"method": "point_to_point"},
    ]:
        with pytest.raises(ValueError, match="prepared"):
            icp(src, voxels, max_correspondence_distance=0.5, **kwargs)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="normals"):
        IcpTarget(raum.PointCloud(bumpy(100, 1)), method="point_to_plane")
    with pytest.raises(ValueError, match="unknown method"):
        IcpTarget(tgt, method="ndt")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="voxel_neighbors"):
        IcpTarget(tgt, method="vgicp", voxel_neighbors=-1)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="voxel_size overflows float32"):
        IcpTarget(tgt, method="vgicp", voxel_size=1e39)
    with pytest.raises(ValueError, match="voxel"):
        IcpTarget(tgt, method="vgicp", voxel_size=-1.0)
    with pytest.raises(TypeError, match="bool"):
        IcpTarget(tgt, voxel_size=True)
    with pytest.raises(TypeError):
        icp(src, tgt.positions, max_correspondence_distance=0.5)  # ty: ignore[invalid-argument-type]
