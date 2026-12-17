"""Tests of raum.features: ISS and Harris 3D keypoints and SHOT signatures, with Open3D parity."""

from typing import Any

import numpy as np
import pytest

import raum

SHOT_BINS = 352
FPFH_BINS = 33
SELF_MATCHES = 0.8
HARRIS_PEAK = 3


def surface(n: int = 40, spacing: float = 0.05, seed: int = 0) -> np.ndarray:
    """Return a wavy n x n patch with a little noise, about spacing apart."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(n) * spacing, np.arange(n) * spacing)
    z = 0.3 * np.sin(2 * x) * np.cos(3 * y) + 0.002 * rng.standard_normal(x.shape)
    xy = np.column_stack([x.ravel(), y.ravel()]) + 0.004 * rng.standard_normal((n * n, 2))
    return np.column_stack([xy, z.ravel()]).astype(np.float32)


def bumps(seed: int = 0) -> np.ndarray:
    """Return a noisy cloud with corners and bumps, where ISS finds many keypoints."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(-1.0, 1.0, (6000, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    p *= 1.0 + 0.15 * np.sin(5 * p[:, :1]) * np.cos(4 * p[:, 1:2]) * np.sin(3 * p[:, 2:])
    return (p + 0.003 * rng.standard_normal(p.shape)).astype(np.float32)


def rigid(seed: int = 0) -> np.ndarray:
    """Return a random 4x4 rigid transformation."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = q, rng.uniform(-1.0, 1.0, 3)
    return t


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"salient_radius": 0.12, "non_max_radius": 0.08}, {"gamma_21": 0.9, "min_neighbors": 8}],
)
def test_iss_matches_open3d(kwargs: dict[str, Any]) -> None:
    """The keypoints are Open3D's, up to ties between points with the same neighbors.

    Two points with the same neighbors have the same saliency, so both are maxima; raum keeps
    both, Open3D sums their covariances in distance order and its rounding may drop one.
    """
    o3d: Any = pytest.importorskip("open3d")
    spatial: Any = pytest.importorskip("scipy.spatial")
    pts = bumps()
    got = raum.features.compute_iss_keypoints(raum.PointCloud(pts), **kwargs)
    assert got.dtype == np.int64
    assert np.all(np.diff(got) > 0)
    p = pts.astype(np.float64)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
    o3d_kwargs = {"salient_radius": 0.0, "non_max_radius": 0.0, **kwargs}
    want = np.asarray(o3d.geometry.keypoint.compute_iss_keypoints(pcd, **o3d_kwargs).points)
    index = {tuple(q): i for i, q in enumerate(p.tolist())}
    want_idx = {index[tuple(q)] for q in want.tolist()}
    assert len(want_idx) > 0
    assert want_idx <= set(got.tolist())
    tree = spatial.cKDTree(p)
    resolution = tree.query(p, 2)[0][:, 1].mean()
    salient = kwargs.get("salient_radius", 6 * resolution)
    non_max = kwargs.get("non_max_radius", 4 * resolution)
    for i in set(got.tolist()) - want_idx:
        own = set(tree.query_ball_point(p[i], salient))
        twins = [
            j
            for j in tree.query_ball_point(p[i], non_max)
            if j != i and set(tree.query_ball_point(p[j], salient)) == own
        ]
        assert any(j in want_idx for j in twins), i


def test_iss_edge_cases_and_errors() -> None:
    """Empty clouds give no keypoints; invalid parameters raise."""
    empty = raum.features.compute_iss_keypoints(raum.PointCloud(np.zeros((0, 3))))
    assert empty.shape == (0,)
    assert empty.dtype == np.int64
    pc = raum.PointCloud(surface(n=8))
    with pytest.raises(ValueError, match="negative"):
        raum.features.compute_iss_keypoints(pc, min_neighbors=-1)
    with pytest.raises(TypeError, match="bool"):
        raum.features.compute_iss_keypoints(pc, salient_radius=True)
    with pytest.raises(ValueError, match="float32"):
        raum.features.compute_iss_keypoints(pc, non_max_radius=1e300)
    with pytest.raises(ValueError, match="NaN"):
        raum.features.compute_iss_keypoints(pc, gamma_21=float("nan"))
    with pytest.raises(ValueError, match="radius"):
        raum.features.compute_iss_keypoints(pc, salient_radius=-1.0)


def line(normals: list[list[float]]) -> raum.PointCloud:
    """Return points on a line 0.1 m apart with the given normals."""
    pc = raum.PointCloud([[0.1 * i, 0.0, 0.0] for i in range(len(normals))])
    pc.normals = normals
    return pc


@pytest.mark.parametrize("response", ["harris", "noble", "lowe", "tomasi"])
def test_harris_peaks_where_normals_vary_most(response: Any) -> None:  # noqa: ANN401 -- a response name
    """Point 3 sees three orthogonal normals: the only response above the threshold's peak."""
    h = float(np.sqrt(0.5))
    ex, ey, ez = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    pc = line([ez, ez, ez, ex, ey, [0.0, h, h], ez, [0.0, 0.0, 0.0]])
    got = raum.features.compute_harris_keypoints(pc, radius=0.15, threshold=1e-3, response=response)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, [HARRIS_PEAK])


def test_harris_curvature_and_errors() -> None:
    """The curvature response reads the curvature attribute; invalid inputs raise."""
    pc = line([[0.0, 0.0, 1.0]] * 7)
    with pytest.raises(ValueError, match="curvature"):
        raum.features.compute_harris_keypoints(pc, radius=0.15, response="curvature")
    pc.set_attribute("curvature", np.array([0.0, 0.2, 0.5, 0.3, 0.4, 0.1, 0.0], np.float32))
    got = raum.features.compute_harris_keypoints(
        pc, radius=0.15, threshold=0.1, response="curvature"
    )
    np.testing.assert_array_equal(got, [2, 4])
    unknown: Any = "moravec"
    with pytest.raises(ValueError, match="response must be"):
        raum.features.compute_harris_keypoints(pc, radius=0.15, response=unknown)
    with pytest.raises(TypeError, match="bool"):
        raum.features.compute_harris_keypoints(pc, radius=False)
    with pytest.raises(ValueError, match="float32"):
        raum.features.compute_harris_keypoints(pc, radius=0.1, threshold=-1e300)
    with pytest.raises(ValueError, match="no normals"):
        raum.features.compute_harris_keypoints(raum.PointCloud(surface(n=4)), radius=0.1)


def test_shot_rows_subsets_and_invalid_points() -> None:
    """Rows have unit norm or are all NaN; a subset gives the same rows."""
    pc = raum.PointCloud(surface())
    pc.estimate_normals(knn=12)
    f = raum.features.compute_shot_feature(pc, radius=0.2, lrf_radius=0.15)
    assert f.dtype == np.float32
    assert f.shape == (1600, SHOT_BINS)
    valid = np.isfinite(f).all(axis=1)
    assert valid.sum() > 0.9 * len(f)
    assert np.isnan(f[~valid]).all()
    np.testing.assert_allclose(np.linalg.norm(f[valid], axis=1), 1.0, rtol=1e-5)
    idx = np.array([1599, 7, 800, 7])
    sub = raum.features.compute_shot_feature(pc, radius=0.2, lrf_radius=0.15, indices=idx)
    np.testing.assert_array_equal(sub, f[idx])
    tiny = raum.features.compute_shot_feature(pc, radius=1e-3, indices=[0])
    assert np.isnan(tiny).all()
    with pytest.raises(ValueError, match="out of bounds"):
        raum.features.compute_shot_feature(pc, radius=0.2, indices=[1600])
    with pytest.raises(ValueError, match="out of bounds"):
        raum.features.compute_shot_feature(pc, radius=0.2, indices=[-1])
    with pytest.raises(ValueError, match="radius"):
        raum.features.compute_shot_feature(pc, radius=0.0)
    with pytest.raises(TypeError, match="bool"):
        raum.features.compute_shot_feature(pc, radius=True)
    with pytest.raises(TypeError):
        raum.features.compute_shot_feature(pc, radius=0.2, indices=np.array([0.5]))
    with pytest.raises(ValueError, match="no normals"):
        raum.features.compute_shot_feature(raum.PointCloud(surface(n=4)), radius=0.2)


def test_shot_matches_itself_under_motion() -> None:
    """SHOT signatures of a moved copy match back to the same points, through match_features."""
    pts = surface()
    t = rigid()
    moved = pts @ t[:3, :3].T.astype(np.float32) + t[:3, 3].astype(np.float32)
    a, b = raum.PointCloud(pts), raum.PointCloud(moved)
    a.estimate_normals(knn=12)
    assert a.normals is not None
    b.normals = a.normals @ t[:3, :3].T.astype(np.float32)
    fa = raum.features.compute_shot_feature(a, radius=0.25)
    fb = raum.features.compute_shot_feature(b, radius=0.25)
    keep = np.flatnonzero(np.isfinite(fa).all(axis=1) & np.isfinite(fb).all(axis=1))
    pairs = raum.features.match_features(fa[keep], fb[keep], mutual=True)
    assert len(pairs) > SELF_MATCHES * len(keep)
    assert np.mean(pairs[:, 0] == pairs[:, 1]) > SELF_MATCHES
    fa[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        raum.features.match_features(fa, fb)
    with pytest.raises(ValueError, match="columns"):
        raum.features.match_features(fa[keep], fb[keep, :FPFH_BINS])
    with pytest.raises(ValueError, match="columns"):
        raum.features.match_features(np.zeros((2, 5)), np.zeros((2, 5)))
