"""Tests of the feature methods: normals, curvature, covariances and orientation."""

import numpy as np
import pytest

import raum

RADIAL = 0.99  # |cos| between estimated and true sphere normals
NEARLY_FLAT = 1e-2  # curvature of a 10-point patch of the unit sphere


def plane(z: float = 0.0, n: int = 10) -> np.ndarray:
    """Return an n x n grid with 0.1 m spacing at height z."""
    x, y = np.meshgrid(np.arange(n) * 0.1, np.arange(n) * 0.1)
    return np.column_stack([x.ravel(), y.ravel(), np.full(n * n, z)])


def sphere(n: int = 2000) -> np.ndarray:
    """Return n points spread evenly over the unit sphere (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    phi = np.pi * (1.0 + np.sqrt(5.0)) * i
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def normals_of(pc: raum.PointCloud) -> np.ndarray:
    """Return the normals, which must be set."""
    assert pc.normals is not None
    return pc.normals


@pytest.mark.parametrize(("knn", "radius"), [(8, None), (None, 0.25), (8, 0.25)])
def test_plane_normals_and_curvature(knn: int | None, radius: float | None) -> None:
    """A plane gets unit normals along z and zero curvature with every search."""
    pc = raum.PointCloud(plane(z=0.5))
    pc.estimate_normals(knn=knn, radius=radius)
    np.testing.assert_allclose(
        np.abs(normals_of(pc)), np.tile([0.0, 0.0, 1.0], (100, 1)), atol=1e-6
    )
    curvature = pc.attribute("curvature")
    assert curvature.dtype == np.float32
    assert curvature.shape == (100,)
    np.testing.assert_allclose(curvature, 0.0, atol=1e-6)


def test_sphere_normals_and_orientation() -> None:
    """Sphere normals are radial; orientation makes them outward, inward or along z."""
    pts = sphere()
    pc = raum.PointCloud(pts)
    pc.estimate_normals(knn=10)
    assert (np.abs((normals_of(pc) * pts).sum(axis=1)) > RADIAL).all()
    curvature = pc.attribute("curvature")
    assert ((curvature > 0) & (curvature < NEARLY_FLAT)).all()
    pc.orient_normals_consistent_tangent_plane(10)
    assert ((normals_of(pc) * pts).sum(axis=1) > RADIAL).all()
    pc.orient_normals_towards_camera_location([0.0, 0.0, 0.0])
    assert ((normals_of(pc) * pts).sum(axis=1) < -RADIAL).all()
    pc.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 2.0]))
    assert (normals_of(pc)[:, 2] >= 0.0).all()


def test_batches_use_their_own_segment_and_location() -> None:
    """Each cloud of a batch finds neighbours only in itself and faces its own camera."""
    pc = raum.PointCloud.batched(np.vstack([plane(0.0), plane(0.05)]), [0, 100, 200])
    pc.estimate_normals(knn=8)
    np.testing.assert_allclose(np.abs(normals_of(pc)[:, 2]), 1.0, atol=1e-6)
    pc.orient_normals_towards_camera_location([[0.0, 0.0, 10.0], [0.0, 0.0, -10.0]])
    np.testing.assert_allclose(normals_of(pc)[:, 2], np.repeat([1.0, -1.0], 100), atol=1e-6)
    pc.orient_normals_towards_camera_location([0.0, 0.0, 10.0])
    np.testing.assert_allclose(normals_of(pc)[:, 2], 1.0, atol=1e-6)
    for bad in [np.zeros((3, 3)), np.zeros((1, 3)), np.zeros(2)]:
        with pytest.raises(ValueError, match=r"shape|viewpoints"):
            pc.orient_normals_towards_camera_location(bad)


def test_covariances() -> None:
    """Plain covariances are flat on a plane; the plane regularisation sets (eps, 1, 1)."""
    pc = raum.PointCloud(plane())
    pc.estimate_covariances(knn=8)
    assert pc.covariances is not None
    assert pc.covariances.shape == (100, 3, 3)
    np.testing.assert_allclose(pc.covariances[:, 2, :], 0.0, atol=1e-7)
    pc.estimate_covariances(knn=8, plane_epsilon=1e-3)
    assert pc.covariances is not None
    eig = np.linalg.eigvalsh(pc.covariances)
    np.testing.assert_allclose(eig, np.tile([1e-3, 1.0, 1.0], (100, 1)), atol=1e-5)
    np.testing.assert_allclose(pc.covariances[:, 2, 2], 1e-3, atol=1e-5)


def test_invalid_points() -> None:
    """Too few neighbours or a NaN coordinate give normal 0, curvature NaN, identity covariance."""
    pts = np.vstack([plane(n=3), [[0.0, 0.0, np.nan], [5.0, 5.0, 5.0], [5.0, 5.0, 5.1]]])
    pc = raum.PointCloud.batched(pts, [0, 9, 10, 12])
    pc.estimate_normals(knn=4)
    pc.estimate_covariances(knn=4, plane_epsilon=1e-3)
    normals, curvature = normals_of(pc), pc.attribute("curvature")
    assert pc.covariances is not None
    np.testing.assert_allclose(np.abs(normals[:9, 2]), 1.0, atol=1e-6)
    assert not np.isnan(curvature[:9]).any()
    np.testing.assert_array_equal(normals[9:], 0.0)
    assert np.isnan(curvature[9:]).all()
    np.testing.assert_array_equal(pc.covariances[9:], np.tile(np.eye(3), (3, 1, 1)))
    pc.orient_normals_to_align_with_direction([0.0, 0.0, -1.0])
    pc.orient_normals_towards_camera_location(np.zeros((3, 3)))
    pc.orient_normals_consistent_tangent_plane(4)
    np.testing.assert_array_equal(normals_of(pc)[9:], 0.0)


def test_feature_errors() -> None:
    """Missing or invalid search parameters and orientation inputs raise ValueError."""
    pc = raum.PointCloud(plane())
    for call in [
        pc.estimate_normals,
        lambda: pc.estimate_normals(knn=0),
        lambda: pc.estimate_normals(radius=-1.0),
        pc.estimate_covariances,
        lambda: pc.estimate_covariances(knn=8, plane_epsilon=0.0),
        lambda: pc.orient_normals_to_align_with_direction([0.0, 0.0, 1.0]),
        lambda: pc.orient_normals_towards_camera_location([0.0, 0.0, 1.0]),
        lambda: pc.orient_normals_consistent_tangent_plane(4),
    ]:
        with pytest.raises(ValueError):  # noqa: PT011 - the messages come from several layers
            call()
    pc.estimate_normals(knn=8)
    for direction in [[0.0, 0.0, 0.0], [0.0, 0.0, np.nan]]:
        with pytest.raises(ValueError, match="direction"):
            pc.orient_normals_to_align_with_direction(direction)
    with pytest.raises(ValueError, match="shape"):
        pc.orient_normals_to_align_with_direction([0.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        pc.orient_normals_towards_camera_location([np.inf, 0.0, 0.0])
    with pytest.raises(ValueError, match="k must be positive"):
        pc.orient_normals_consistent_tangent_plane(0)


def test_curvature_attribute_is_float() -> None:
    """A curvature set by hand is stored as float32 like the estimated one."""
    pc = raum.PointCloud(np.zeros((2, 3)))
    pc.set_attribute("curvature", [1, 2])
    assert pc.attribute("curvature").dtype == np.float32


def test_scalar_arguments_follow_the_array_rules() -> None:
    """Bools raise TypeError; floats that overflow float32 and negative counts raise ValueError."""
    pc = raum.PointCloud(plane())
    flag = True  # not a literal: ruff flags positional bool literals, and a bool is the point
    for call in [
        lambda: pc.estimate_normals(knn=True),
        lambda: pc.estimate_normals(radius=True),
        lambda: pc.estimate_covariances(knn=8, plane_epsilon=False),
        lambda: pc.orient_normals_consistent_tangent_plane(flag),
    ]:
        with pytest.raises(TypeError, match="bool"):
            call()
    with pytest.raises(ValueError, match="radius has finite values that overflow float32"):
        pc.estimate_normals(radius=1e39)
    with pytest.raises(ValueError, match="plane_epsilon has finite values that overflow"):
        pc.estimate_covariances(knn=8, plane_epsilon=-1e39)
    with pytest.raises(ValueError, match="knn must not be negative"):
        pc.estimate_normals(knn=-1)
    pc.estimate_normals(radius=float(np.float32(3.4e38)))
