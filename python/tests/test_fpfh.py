"""Tests of raum.features: FPFH, Faster-PFH and matching, with Open3D and KISS-Matcher parity."""

from typing import Any

import numpy as np
import pytest

import raum

BINS = 33
# Open3D accumulates in float64, raum in float64 and rounds to float32: bins of up to 200 agree to
# a few float32 ulps.
OPEN3D_ATOL = 1e-4
# KISS-Matcher's matching runs threads that race on shared state, so its correspondences vary a
# little from run to run; on clouds where every neighbor has a normal raum finds the same pairs.
KISS_OVERLAP = 0.95
# KISS-Matcher's matching: Lowe ratio 0.9 on squared distances, squared feature distance <= 900.
KISS_RATIO = float(np.sqrt(0.9))
KISS_MAX_DIST2 = 900.0
KISS_MIN_PAIRS = 100
LINE_POINTS = 10
SELF_MATCHES = 0.9


def surface(n: int = 40, spacing: float = 0.05, seed: int = 0) -> np.ndarray:
    """Return a wavy n x n patch with a little noise, about spacing apart."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(n) * spacing, np.arange(n) * spacing)
    z = 0.3 * np.sin(2 * x) * np.cos(3 * y) + 0.002 * rng.standard_normal(x.shape)
    xy = np.column_stack([x.ravel(), y.ravel()]) + 0.004 * rng.standard_normal((n * n, 2))
    return np.column_stack([xy, z.ravel()]).astype(np.float32)


def rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    """Return the rotation about x, then y, then z by the angles in radians."""
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rot_z @ rot_y @ rot_x


def with_normals(pts: np.ndarray) -> raum.PointCloud:
    """Return a cloud of pts with normals from 10 neighbors."""
    pc = raum.PointCloud(pts)
    pc.estimate_normals(knn=10)
    return pc


def test_fpfh_shape_sums_and_plane() -> None:
    """Each 11-bin block sums to 200; on an oriented plane all mass sits in the middle bins."""
    f = raum.features.compute_fpfh_feature(with_normals(surface()), knn=20, radius=0.15)
    assert f.dtype == np.float32
    assert f.shape == (1600, BINS)
    np.testing.assert_allclose(f.reshape(-1, 3, 11).sum(axis=2), 200.0, rtol=1e-5)
    x, y = np.meshgrid(np.arange(10) * 0.1, np.arange(10) * 0.1)
    pc = with_normals(np.column_stack([x.ravel(), y.ravel(), np.ones(100)]))
    pc.orient_normals_to_align_with_direction([0.0, 0.0, 1.0])
    want = np.zeros(BINS)
    want[[5, 16, 27]] = 200.0
    np.testing.assert_allclose(
        raum.features.compute_fpfh_feature(pc, knn=8), np.tile(want, (100, 1)), atol=1e-3
    )


def test_fpfh_edge_cases_and_errors() -> None:
    """Lone and NaN points get zeros; missing or invalid inputs raise."""
    pc = raum.PointCloud.batched([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]], [0, 1, 2])
    pc.normals = [[0.0, 0.0, 1.0]] * 2
    np.testing.assert_array_equal(raum.features.compute_fpfh_feature(pc, knn=4), 0.0)
    empty = raum.PointCloud(np.zeros((0, 3)))
    empty.normals = np.zeros((0, 3))
    assert raum.features.compute_fpfh_feature(empty, radius=1.0).shape == (0, BINS)
    with pytest.raises(ValueError, match="no normals"):
        raum.features.compute_fpfh_feature(raum.PointCloud(surface()), knn=10)
    pc = with_normals(surface(n=5))
    with pytest.raises(ValueError, match="set knn, radius or both"):
        raum.features.compute_fpfh_feature(pc)
    with pytest.raises(TypeError, match="bool"):
        raum.features.compute_fpfh_feature(pc, knn=True)
    with pytest.raises(ValueError, match="knn must not be negative"):
        raum.features.compute_fpfh_feature(pc, knn=-1)
    with pytest.raises(ValueError, match="overflow float32"):
        raum.features.compute_fpfh_feature(pc, radius=1e39)
    pc.normals = np.full((25, 3), np.nan)
    with pytest.raises(ValueError, match="normals must be finite"):
        raum.features.compute_fpfh_feature(pc, knn=10)


@pytest.mark.parametrize(
    ("knn", "radius"), [(30, None), (None, 0.15), (40, 0.15)], ids=["knn", "radius", "hybrid"]
)
def test_fpfh_matches_open3d(knn: int | None, radius: float | None) -> None:
    """With raum's normals, raum's FPFH equals Open3D's compute_fpfh_feature to float32 rounding."""
    o3d: Any = pytest.importorskip("open3d")
    pc = with_normals(surface())
    assert pc.normals is not None
    ref = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc.positions.astype(np.float64)))
    ref.normals = o3d.utility.Vector3dVector(pc.normals.astype(np.float64))
    if knn is None:
        param = o3d.geometry.KDTreeSearchParamRadius(radius)
    elif radius is None:
        param = o3d.geometry.KDTreeSearchParamKNN(knn)
    else:
        param = o3d.geometry.KDTreeSearchParamHybrid(radius, knn)
    want = np.asarray(o3d.pipelines.registration.compute_fpfh_feature(ref, param).data).T
    got = raum.features.compute_fpfh_feature(pc, knn=knn, radius=radius)
    np.testing.assert_allclose(got, want, rtol=0, atol=OPEN3D_ATOL)


def test_faster_pfh_outputs_and_errors() -> None:
    """Keypoints come ascending with blocks summing to 100; isolated points are left out."""
    pts = np.vstack([surface(), [[9.0, 9.0, 9.0], [9.01, 9.0, 9.0]]])
    pc = raum.PointCloud(pts)
    idx, f = raum.features.compute_faster_pfh_feature(pc, normal_radius=0.15, fpfh_radius=0.25)
    assert idx.dtype == np.int64
    assert f.dtype == np.float32
    np.testing.assert_array_equal(idx, np.arange(1600))
    np.testing.assert_allclose(f.reshape(-1, 3, 11).sum(axis=2), 100.0, rtol=1e-5)
    # Linearity is at most 1, and collinear points have exactly 1.
    line = raum.PointCloud(np.column_stack([np.arange(10) * 0.05, np.zeros(10), np.zeros(10)]))
    kw = {"normal_radius": 0.15, "fpfh_radius": 0.25}
    assert len(raum.features.compute_faster_pfh_feature(line, **kw)[0]) == LINE_POINTS
    assert len(raum.features.compute_faster_pfh_feature(line, **kw, max_linearity=0.9)[0]) == 0
    empty = raum.features.compute_faster_pfh_feature(raum.PointCloud(np.zeros((0, 3))), **kw)
    assert empty[0].shape == (0,)
    assert empty[1].shape == (0, BINS)
    for bad in [
        {"normal_radius": 0.3, "fpfh_radius": 0.25},
        {"normal_radius": -0.1, "fpfh_radius": 0.25},
        {"normal_radius": 0.1, "fpfh_radius": np.inf},
        {**kw, "max_linearity": np.nan},
    ]:
        with pytest.raises(ValueError, match=r"radius|linearity"):
            raum.features.compute_faster_pfh_feature(pc, **bad)
    with pytest.raises(TypeError, match="bool"):
        raum.features.compute_faster_pfh_feature(pc, normal_radius=True, fpfh_radius=0.25)


def test_match_features() -> None:
    """Nearest neighbors with mutual and ratio filters, on hand-made features."""
    s = np.zeros((4, BINS), np.float32)
    t = np.zeros((3, BINS), np.float32)
    s[:, 0] = [0.0, 1.0, 3.0, 1.1]
    s[2, 1] = 3.0
    t[:, 0] = [0.1, 1.05, 9.0]
    t[2, 1] = 9.0
    pairs = raum.features.match_features(s, t, mutual=False)
    assert pairs.dtype == np.int64
    np.testing.assert_array_equal(pairs, [[0, 0], [1, 1], [2, 1], [3, 1]])
    np.testing.assert_array_equal(raum.features.match_features(s, t), [[0, 0], [1, 1]])
    np.testing.assert_array_equal(
        raum.features.match_features(s, t, mutual=False, max_ratio=0.5), [[0, 0], [1, 1], [3, 1]]
    )
    assert raum.features.match_features(s, t[:0]).shape == (0, 2)
    with pytest.raises(ValueError, match="shape"):
        raum.features.match_features(s[:, :32], t)
    bad = s.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        raum.features.match_features(bad, t)
    with pytest.raises(ValueError, match="max_ratio"):
        raum.features.match_features(s, t, max_ratio=1.5)


def test_features_find_the_motion() -> None:
    """FPFH of a moved copy matches most points to themselves."""
    pts = surface()
    moved = pts @ rotation(0.3, -0.2, 0.8).T.astype(np.float32) + np.float32(2.0)
    a, b = with_normals(pts), with_normals(moved)
    for pc in (a, b):
        pc.orient_normals_consistent_tangent_plane(10)
    fa = raum.features.compute_fpfh_feature(a, knn=40, radius=0.2)
    fb = raum.features.compute_fpfh_feature(b, knn=40, radius=0.2)
    pairs = raum.features.match_features(fa, fb, max_ratio=0.9)
    assert (pairs[:, 0] == pairs[:, 1]).mean() > SELF_MATCHES


def scene(seed: int) -> np.ndarray:
    """Return a patch plus scattered points, some too isolated to get a normal."""
    rng = np.random.default_rng(seed)
    pts = surface(n=50, spacing=0.05, seed=seed) * 4.0
    sparse = rng.uniform([0.0, 0.0, 2.0], [10.0, 10.0, 4.0], (150, 3)).astype(np.float32)
    return np.vstack([pts, sparse])


def test_faster_pfh_matches_kiss_matcher() -> None:
    """Keypoints equal KISS-Matcher's exactly; its correspondences are found again.

    The scattered points of the scene have no normal; KISS-Matcher still bins them, so the
    correspondences are compared only on the patch, away from them.
    """
    km: Any = pytest.importorskip("kiss_matcher")
    voxel = 0.2
    src = scene(0)
    tgt = scene(1) @ rotation(0.1, 0.2, -0.3).T.astype(np.float32)
    tgt = tgt.astype(np.float32)
    matcher = km.KISSMatcher(km.KISSMatcherConfig(voxel_size=voxel, use_voxel_sampling=False))
    matcher.match(src.astype(np.float64).T, tgt.astype(np.float64).T)
    kiss_src, kiss_tgt = (
        np.asarray(k, np.float32) for k in matcher.get_keypoints_from_faster_pfh()
    )
    ours = []
    for pts, kiss in ((src, kiss_src), (tgt, kiss_tgt)):
        idx, f = raum.features.compute_faster_pfh_feature(
            raum.PointCloud(pts), normal_radius=3 * voxel, fpfh_radius=5 * voxel
        )
        assert {tuple(p) for p in pts[idx]} == {tuple(p) for p in kiss}
        assert len(idx) < len(pts)
        ours.append((idx, f))
    (si, sf), (ti, tf) = ours
    # KISS-Matcher queries from the smaller cloud (the target on a tie).
    from_src = len(sf) < len(tf)
    q, r = (sf, tf) if from_src else (tf, sf)
    pairs = raum.features.match_features(q, r, max_ratio=KISS_RATIO)
    pairs = pairs[((q[pairs[:, 0]] - r[pairs[:, 1]]) ** 2).sum(axis=1) <= KISS_MAX_DIST2]
    if not from_src:
        pairs = pairs[:, ::-1]
    on_patch = 2500
    got = {(si[a], ti[b]) for a, b in pairs if si[a] < on_patch and ti[b] < on_patch}
    lookup_s = {tuple(p): i for i, p in enumerate(src)}
    lookup_t = {tuple(p): i for i, p in enumerate(tgt)}
    want = set()
    for a, b in np.asarray(matcher.get_initial_correspondences()):
        i, j = lookup_s[tuple(kiss_src[a])], lookup_t[tuple(kiss_tgt[b])]
        if i < on_patch and j < on_patch:
            want.add((i, j))
    assert len(want) > KISS_MIN_PAIRS
    assert len(got & want) >= KISS_OVERLAP * max(len(got), len(want))
