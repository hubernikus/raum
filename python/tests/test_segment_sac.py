"""Tests of raum.segment's RANSAC fitting, on the primitive scenes of the benchmarks."""

import numpy as np
import pytest

import raum
from benchmarks.data import PRIMITIVES, inlier_f1, primitive_errors, primitive_scene
from raum import segment

# The largest parameter error of each primitive on its 2 mm noise, 25 % outlier scene.
TOLERANCE = {"plane": 2e-3, "sphere": 3e-3, "cylinder": 4e-3, "cone": 5e-3, "torus": 5e-3}


@pytest.mark.parametrize("kind", PRIMITIVES)
def test_every_primitive_on_noisy_points_with_outliers(kind: str) -> None:
    """Parameters within a few noise sigmas of the truth, inliers with F1 above 0.98."""
    scene = primitive_scene(kind, 3000)
    cloud = raum.PointCloud(scene.points)
    if kind not in {"plane", "sphere"}:
        cloud.estimate_normals(knn=15)
    params, inliers = segment.fit_primitive(cloud, kind, 0.01)  # ty: ignore[invalid-argument-type]
    assert params.dtype == np.float64
    assert inliers.dtype == np.int64
    assert params.shape == (len(PRIMITIVES[kind]),)
    errors = primitive_errors(scene, params)
    for name, err in errors.items():
        limit = np.degrees(TOLERANCE[kind]) if name.endswith("_deg") else TOLERANCE[kind]
        assert err < limit, (name, err)
    assert inlier_f1(scene, inliers) > 0.98  # noqa: PLR2004 -- 2 % of wrong or missed points
    assert np.all(np.diff(inliers) > 0)


def test_exact_plane() -> None:
    """Four coplanar points and one 0.01 above their center are inliers; the far one is not."""
    pts = [[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1], [0.5, 0.5, 1.01], [0.5, 0.5, 3]]
    params, inliers = segment.fit_primitive(raum.PointCloud(pts), "plane", 0.01)
    np.testing.assert_array_equal(inliers, [0, 1, 2, 3, 4])
    np.testing.assert_allclose(params, [0, 0, 1, -1.002], atol=1e-6)


def test_no_fit_gives_nan_and_no_inliers() -> None:
    """Fewer points than a sample, or only collinear ones, give NaN parameters."""
    for pts in ([[0, 0, 0], [1, 0, 0]], [[i, 0, 0] for i in range(10)]):
        params, inliers = segment.fit_primitive(raum.PointCloud(pts), "plane", 0.01)
        assert params.shape == (4,)
        assert np.isnan(params).all()
        assert inliers.shape == (0,)
    empty = raum.PointCloud(np.empty((0, 3)), normals=np.empty((0, 3)))
    params, _ = segment.fit_primitive(empty, "torus", 0.01)
    assert params.shape == (8,)


def test_seed_and_iterations() -> None:
    """The same seed gives the same fit; another seed a fit as good."""
    cloud = raum.PointCloud(primitive_scene("sphere", 2000).points)
    a = segment.fit_primitive(cloud, "sphere", 0.01, seed=3)
    b = segment.fit_primitive(cloud, "sphere", 0.01, seed=3)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    c, _ = segment.fit_primitive(cloud, "sphere", 0.01, seed=4, max_iterations=200)
    np.testing.assert_allclose(c, PRIMITIVES["sphere"], atol=3e-3)


def test_extract_primitives() -> None:
    """A plane and a sphere apart come out largest first, then nothing below min_inliers."""
    plane = primitive_scene("plane", 3000, outliers=0.0).points + np.array([0, 0, 3], np.float32)
    sphere = primitive_scene("sphere", 2000, outliers=0.0).points + np.array([4, 0, 0], np.float32)
    cloud = raum.PointCloud(np.vstack([plane, sphere]))
    fits = segment.extract_primitives(cloud, ["plane", "sphere"], 0.01, min_inliers=500)
    assert [f[0] for f in fits] == ["plane", "sphere"]
    np.testing.assert_allclose(fits[1][1], [4.5, -0.2, 1.0, 0.7], atol=2e-3)
    assert len(fits[0][2]) > 2950  # noqa: PLR2004 -- nearly all 3000 plane points
    assert fits[1][2].min() >= 3000  # noqa: PLR2004 -- only sphere points
    one = segment.extract_primitives(
        cloud, ["plane", "sphere"], 0.01, min_inliers=500, max_models=1
    )
    assert len(one) == 1


def test_invalid_arguments() -> None:
    """Missing normals, batches and bad numbers raise as everywhere in raum."""
    cloud = raum.PointCloud(primitive_scene("plane", 100).points)
    with pytest.raises(ValueError, match="normals"):
        segment.fit_primitive(cloud, "cylinder", 0.01)
    with pytest.raises(ValueError, match="normals"):
        segment.fit_primitive(cloud, "plane", 0.01, max_normal_angle_deg=10)
    with pytest.raises(ValueError, match="unknown primitive"):
        segment.fit_primitive(cloud, "cube", 0.01)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="batch"):
        segment.fit_primitive(raum.PointCloud.from_clouds([cloud, cloud]), "plane", 0.01)
    with pytest.raises(TypeError):
        segment.fit_primitive(cloud, "plane", True)  # noqa: FBT003 -- the bool is the point
    with pytest.raises(ValueError, match="overflows float32"):
        segment.fit_primitive(cloud, "plane", 1e300)
    for kwargs in ({"seed": -1}, {"max_iterations": -1}, {"probability": 0.0}):
        with pytest.raises(ValueError, match=r"negative|probability"):
            segment.fit_primitive(cloud, "plane", 0.01, **kwargs)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="min_inliers"):
        segment.extract_primitives(cloud, ["plane"], 0.01, min_inliers=0)


def test_plane_matches_open3d() -> None:
    """Same plane as Open3D's segment_plane to 0.05 degrees and inlier counts within 1 %."""
    o3d = pytest.importorskip("open3d", reason="Open3D is in the bench image only")
    scene = primitive_scene("plane", 20000)
    ref = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scene.points.astype(np.float64)))
    o3d.utility.random.seed(0)
    model, ref_inliers = ref.segment_plane(0.01, 3, 1000)
    params, inliers = segment.fit_primitive(raum.PointCloud(scene.points), "plane", 0.01)
    cos = abs(np.dot(params[:3], np.asarray(model)[:3]))
    assert np.degrees(np.arccos(min(cos, 1.0))) < 0.05  # noqa: PLR2004 -- 0.05 degrees
    assert abs(len(inliers) - len(ref_inliers)) < 0.01 * len(ref_inliers)
    assert inlier_f1(scene, inliers) >= inlier_f1(scene, np.asarray(ref_inliers)) - 1e-3
