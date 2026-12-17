"""raum.collision shapes: validation, and mass properties and hulls against coal 3.0.3.

Inputs are float32-representable, so coal (float64) and raum's float64 kernel see the same
values; raum rounds its results to float32 once, hence the float32 relative tolerance.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from raum.collision import Shape

F32_RTOL = 2e-7
F32_ATOL = 1e-12


def reference() -> Any:  # noqa: ANN401 -- coal is untyped
    """Coal from its prebuilt wheel, in the bench image."""
    return pytest.importorskip("coal")


# name -> (raum shape, coal shape from the coal module), with sizes exact in float32.
SHAPES: dict[str, tuple[Callable[[], Shape], Callable[[Any], Any]]] = {
    "sphere": (lambda: Shape.sphere(0.375), lambda c: c.Sphere(0.375)),
    "box": (lambda: Shape.box([0.625, 0.25, 0.75]), lambda c: c.Box(0.625, 0.25, 0.75)),
    "ellipsoid": (
        lambda: Shape.ellipsoid([0.25, 0.5, 0.125]),
        lambda c: c.Ellipsoid(0.25, 0.5, 0.125),
    ),
    "capsule": (lambda: Shape.capsule(0.25, 0.75), lambda c: c.Capsule(0.25, 0.75)),
    "cone": (lambda: Shape.cone(0.375, 0.625), lambda c: c.Cone(0.375, 0.625)),
    "cylinder": (lambda: Shape.cylinder(0.3125, 0.5), lambda c: c.Cylinder(0.3125, 0.5)),
}


def coal_points(coal: Any, points: np.ndarray) -> object:  # noqa: ANN401 -- coal is untyped
    """Points as coal's std::vector of Vec3s."""
    out = coal.StdVec_Vec3s()
    for p in points:
        out.append(np.asarray(p, dtype=np.float64))
    return out


def close(got: object, want: object) -> None:
    """Equal to float32 rounding of a float64 result, NaN matching NaN."""
    np.testing.assert_allclose(
        np.asarray(got, dtype=np.float64),
        np.asarray(want, dtype=np.float64),
        rtol=F32_RTOL,
        atol=F32_ATOL,
    )


@pytest.mark.parametrize("name", SHAPES)
def test_mass_properties_match_coal(name: str) -> None:
    """Volume, center of mass and both inertias of the primitives."""
    coal = reference()
    make, make_ref = SHAPES[name]
    got, ref = make(), make_ref(coal)
    close(got.volume, ref.computeVolume())
    close(got.center_of_mass, ref.computeCOM())
    close(got.inertia, ref.computeMomentofInertia())
    close(got.central_inertia, ref.computeMomentofInertiaRelatedToCOM())
    assert got.kind == name
    assert got.center_of_mass.dtype == np.float32
    assert got.inertia.shape == (3, 3)


def clouds() -> dict[str, np.ndarray]:
    """Float32 point sets: random, on a sphere, and a cube with face, edge and inner points."""
    rng = np.random.default_rng(11)
    sphere = rng.normal(size=(60, 3))
    cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    return {
        "cloud": rng.uniform(-0.5, 0.5, size=(50, 3)).astype(np.float32),
        "sphere": (sphere / np.linalg.norm(sphere, axis=1, keepdims=True)).astype(np.float32),
        "cube": np.vstack([cube, [[0, 0, 1], [1, 0, 1], [0, 0, 0]]]).astype(np.float32),
    }


@pytest.mark.parametrize("name", ["cloud", "sphere", "cube"])
@pytest.mark.parametrize("keep_triangles", [False, True])
def test_convex_hull_matches_coal(name: str, *, keep_triangles: bool) -> None:
    """Hull vertices are the same input points; volume and inertia match with triangles."""
    coal = reference()
    points = clouds()[name]
    got = Shape.convex_hull(points, keep_triangles=keep_triangles)
    ref = coal.ConvexBase.convexHull(coal_points(coal, points), keep_triangles, None)
    vertices = got.vertices
    assert vertices is not None
    want = np.asarray(ref.points())
    # Vertices are input points, exact in float32; the order may differ from Qhull's.
    assert sorted(map(tuple, vertices.tolist())) == sorted(map(tuple, want.tolist()))
    if keep_triangles:
        triangles = got.triangles
        assert triangles is not None
        assert triangles.dtype == np.int64
        assert len(triangles) == ref.num_polygons
        close(got.volume, ref.computeVolume())
        close(got.center_of_mass, ref.computeCOM())
        close(got.inertia, ref.computeMomentofInertia())
    else:
        assert got.triangles is None
        assert got.volume == 0.0


def test_convex_from_triangles_matches_coal() -> None:
    """A tetrahedron given by its vertices and triangles."""
    coal = reference()
    points = np.array(
        [[0.125, 0, 0], [1.25, 0.125, 0], [0, 0.875, 0.25], [0.25, 0.125, 1.125]],
        dtype=np.float32,
    )
    tris = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    got = Shape.convex(points, tris)
    triangles = coal.StdVec_Triangle()
    for t in tris:
        triangles.append(coal.Triangle(*map(int, t)))
    ref = coal.Convex(coal_points(coal, points), triangles)
    close(got.volume, ref.computeVolume())
    close(got.center_of_mass, ref.computeCOM())
    close(got.inertia, ref.computeMomentofInertia())
    np.testing.assert_array_equal(got.triangles, tris)


def test_shapes_without_volume() -> None:
    """Triangles, planes and half-spaces have zero volume and NaN inertia, as in coal."""
    for s in (
        Shape.triangle(np.eye(3)),
        Shape.plane([0, 0, 2], 1),
        Shape.halfspace([0, 3, 4], -1),
    ):
        assert s.volume == 0.0
        assert np.all(s.center_of_mass == 0)
        assert np.all(np.isnan(s.inertia))
        assert np.all(np.isnan(s.central_inertia))
        assert s.vertices is None
        assert s.triangles is None
    assert repr(Shape.halfspace([0, 3, 4], -1)) == "Shape.halfspace(...)"


@pytest.mark.parametrize(
    "make",
    [
        lambda: Shape.sphere(-1.0),
        lambda: Shape.sphere(float("nan")),
        lambda: Shape.box([1, -1, 1]),
        lambda: Shape.capsule(0.1, float("inf")),
        lambda: Shape.plane([0, 0, 0], 1),
        lambda: Shape.triangle([[0, 0, 0], [1, 0, 0], [float("nan"), 0, 0]]),
        lambda: Shape.convex_hull(np.zeros((3, 3))),
        lambda: Shape.convex_hull(np.zeros((5, 3))),
        lambda: Shape.convex_hull(np.full((5, 3), np.nan)),
        lambda: Shape.convex(np.eye(3), [[0, 1, 3]]),
        lambda: Shape.convex(np.eye(3), [[0, 1, -1]]),
        lambda: Shape.sphere(1e39),
        lambda: Shape.box([1, 1]),
    ],
)
def test_invalid_shapes_raise_value_error(make: Callable[[], Shape]) -> None:
    """Negative or non-finite sizes, zero normals, degenerate hulls, bad indices and shapes."""
    with pytest.raises(ValueError, match=r"."):
        make()


def test_bool_arguments_raise_type_error() -> None:
    """A bool is not a number."""
    with pytest.raises(TypeError, match="bool"):
        Shape.sphere(True)  # noqa: FBT003
