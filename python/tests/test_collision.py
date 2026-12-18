"""raum.collision: validation, and mass properties, hulls and queries against coal 3.0.3.

Inputs are float32-representable, so coal (float64) and raum's float64 kernel see the same
values; raum rounds its results to float32 once, hence the float32 relative tolerance.
"""

import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from raum.collision import Shape, collide, distance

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


def hull_points() -> np.ndarray:
    """40 float32 points on a sphere: a hull above coal's 32-vertex hill-climbing threshold."""
    rng = np.random.default_rng(5)
    p = rng.normal(size=(40, 3))
    return (0.375 * p / np.linalg.norm(p, axis=1, keepdims=True)).astype(np.float32)


def query_shapes(coal: Any) -> dict[str, tuple[Shape, Any]]:  # noqa: ANN401 -- coal is untyped
    """Build the primitives and a large convex from the same vertices and triangles in both."""
    shapes = {name: (make(), make_ref(coal)) for name, (make, make_ref) in SHAPES.items()}
    hull = Shape.convex_hull(hull_points(), keep_triangles=True)
    vertices, triangles = hull.vertices, hull.triangles
    assert vertices is not None
    assert triangles is not None
    tris = coal.StdVec_Triangle()
    for t in triangles:
        tris.append(coal.Triangle(*map(int, t)))
    shapes["convex"] = (
        Shape.convex(vertices, triangles),
        coal.Convex(coal_points(coal, vertices), tris),
    )
    return shapes


def random_poses(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    """`n` float32 `[4, 4]` poses with random rotations and translations within `scale`."""
    rotation: Any = pytest.importorskip("scipy.spatial.transform").Rotation
    m = np.tile(np.eye(4), (n, 1, 1))
    m[:, :3, :3] = rotation.random(n, random_state=rng).as_matrix()
    m[:, :3, 3] = rng.uniform(-scale, scale, size=(n, 3))
    return m.astype(np.float32)


def coal_pose(coal: Any, m: np.ndarray) -> Any:  # noqa: ANN401 -- coal is untyped
    """Build the coal pose raum uses for the float32 matrix `m`.

    raum keeps rotations as float32 unit quaternions renormalized in float64, so coal gets
    that rotation rather than the one of `m`.
    """
    rotation: Any = pytest.importorskip("scipy.spatial.transform").Rotation
    q = rotation.from_matrix(m[:3, :3].astype(np.float64)).as_quat()
    q = q.astype(np.float32).astype(np.float64)
    r = rotation.from_quat(q / np.linalg.norm(q)).as_matrix()
    return coal.Transform3s(r, m[:3, 3].astype(np.float64))


QUERY_SHAPES = [*SHAPES, "convex"]
# Shapes with flat faces: against each other the nearest points can slide along a nearly
# parallel face or edge, so rounding-level input differences move them by up to the square
# root of the 1e-6 m GJK tolerance, as rucoal's own reference test allows, and the distance
# by up to that tolerance.
FLAT = {"box", "cone", "cylinder", "convex"}
GJK_TOLERANCE = 1e-6
FLAT_POINT_ATOL = 1e-3
SPHERE_CYLINDER_SCENES = 500
MIN_OVERLAPPING = 100
# coal's closed form for a sphere inside a cylinder near a cap takes the radial depth, not the
# smaller axial one (0.23 m too deep in this test's scenes); raum leaves through the nearest
# of side and discs, which test_sphere_cylinder_distance_is_exact checks against the exact
# distance instead.
PAIRS = [
    p
    for p in itertools.combinations_with_replacement(QUERY_SHAPES, 2)
    if p != ("sphere", "cylinder")
]


@pytest.mark.parametrize(("a", "b"), PAIRS)
def test_distance_matches_coal(a: str, b: str) -> None:
    """Signed distance, nearest points and normal of separated and overlapping pairs."""
    coal = reference()
    shapes = query_shapes(coal)
    rng = np.random.default_rng(3)
    n = 100
    pose_a, pose_b = random_poses(rng, n, 0.0), random_poses(rng, n, 1.0)
    d, points, normal = distance(shapes[a][0], pose_a, shapes[b][0], pose_b)
    assert (d.shape, points.shape, normal.shape) == ((n,), (n, 2, 3), (n, 3))
    assert d.dtype == points.dtype == normal.dtype == np.float32
    assert 0 < np.sum(d < 0) < n
    for i in range(n):
        res = coal.DistanceResult()
        want = coal.distance(
            shapes[a][1],
            coal_pose(coal, pose_a[i]),
            shapes[b][1],
            coal_pose(coal, pose_b[i]),
            coal.DistanceRequest(),
            res,
        )
        want_points = [res.getNearestPoint1(), res.getNearestPoint2()]
        if {a, b} <= FLAT:
            np.testing.assert_allclose(d[i], want, rtol=0, atol=GJK_TOLERANCE)
            np.testing.assert_allclose(points[i], want_points, rtol=0, atol=FLAT_POINT_ATOL)
        else:
            close(d[i], want)
            close(points[i], want_points)
            close(normal[i], res.normal)


def test_sphere_cylinder_distance_is_exact() -> None:
    """Against the exact signed distance, to 2e-6 m."""
    radius, length, sphere_radius = 0.3125, 0.5, 0.375
    rng = np.random.default_rng(3)
    poses = random_poses(rng, SPHERE_CYLINDER_SCENES, 0.6)
    d, _, _ = distance(
        Shape.sphere(sphere_radius), np.eye(4), Shape.cylinder(radius, length), poses
    )
    center = np.linalg.inv(poses.astype(np.float64))[:, :3, 3]
    q = np.stack(
        [np.hypot(center[:, 0], center[:, 1]) - radius, np.abs(center[:, 2]) - length / 2],
        axis=1,
    )
    outside = np.linalg.norm(np.maximum(q, 0), axis=1)
    inside = np.minimum(q.max(axis=1), 0)
    want = outside + inside - sphere_radius
    assert np.sum(want < 0) > MIN_OVERLAPPING
    np.testing.assert_allclose(d, want, rtol=0, atol=2 * GJK_TOLERANCE)


# name -> (raum shape, coal shape); a unit normal leaves nothing to normalize, and the random
# poses turn it in every direction.
UNBOUNDED: dict[str, tuple[Callable[[], Shape], Callable[[Any], Any]]] = {
    "plane": (
        lambda: Shape.plane([0, 0, 1], 0.125),
        lambda c: c.Plane(np.array([0.0, 0, 1]), 0.125),
    ),
    "halfspace": (
        lambda: Shape.halfspace([0, 0, 1], 0.125),
        lambda c: c.Halfspace(np.array([0.0, 0, 1]), 0.125),
    ),
}


@pytest.mark.parametrize(("a", "b"), list(itertools.product(UNBOUNDED, QUERY_SHAPES)))
def test_unbounded_distance_matches_coal(a: str, b: str) -> None:
    """Planes and half-spaces against every bounded shape, in both orders."""
    coal = reference()
    shapes = query_shapes(coal) | {k: (make(), ref(coal)) for k, (make, ref) in UNBOUNDED.items()}
    rng = np.random.default_rng(13)
    n = 100
    pose_a, pose_b = random_poses(rng, n, 0.0), random_poses(rng, n, 0.75)
    for x, y, pose_x, pose_y in [(a, b, pose_a, pose_b), (b, a, pose_b, pose_a)]:
        d, points, normal = distance(shapes[x][0], pose_x, shapes[y][0], pose_y)
        assert 0 < np.sum(d < 0) < n
        for i in range(n):
            res = coal.DistanceResult()
            want = coal.distance(
                shapes[x][1],
                coal_pose(coal, pose_x[i]),
                shapes[y][1],
                coal_pose(coal, pose_y[i]),
                coal.DistanceRequest(),
                res,
            )
            close(d[i], want)
            close(points[i], [res.getNearestPoint1(), res.getNearestPoint2()])
            close(normal[i], res.normal)


@pytest.mark.parametrize("margin", [0.0, 0.0625, -0.0625])
def test_unbounded_collide_matches_coal(margin: float) -> None:
    """Planes and half-spaces against every shape, crossing ones included."""
    coal = reference()
    shapes = query_shapes(coal) | {k: (make(), ref(coal)) for k, (make, ref) in UNBOUNDED.items()}
    rng = np.random.default_rng(17)
    n = 60
    request = coal.CollisionRequest()
    request.security_margin = margin
    request.distance_upper_bound = margin
    for a, b in itertools.product(UNBOUNDED, [*QUERY_SHAPES, *UNBOUNDED]):
        pose_a, pose_b = random_poses(rng, n, 0.0), random_poses(rng, n, 0.75)
        got = collide(shapes[a][0], pose_a, shapes[b][0], pose_b, security_margin=margin)
        want = [
            coal.collide(
                shapes[a][1],
                coal_pose(coal, pose_a[i]),
                shapes[b][1],
                coal_pose(coal, pose_b[i]),
                request,
                coal.CollisionResult(),
            )
            for i in range(n)
        ]
        np.testing.assert_array_equal(got, want, err_msg=f"{a} {b}")


def test_degenerate_contacts_have_a_unit_normal() -> None:
    """Concentric spheres and crossing capsules: the closed-form depth and a unit normal."""
    s, c = Shape.sphere(0.5), Shape.capsule(0.25, 2)
    d, points, normal = distance(s, np.eye(4), s, np.eye(4))
    assert d == -1
    np.testing.assert_array_equal(normal, [1, 0, 0])
    np.testing.assert_array_equal(points, [[0.5, 0, 0], [-0.5, 0, 0]])
    along_x = np.eye(4)
    along_x[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    d, _, normal = distance(c, np.eye(4), c, along_x)
    np.testing.assert_allclose(d, -0.5, rtol=0, atol=GJK_TOLERANCE)
    np.testing.assert_allclose(np.abs(normal), [0, 1, 0], rtol=0, atol=GJK_TOLERANCE)


@pytest.mark.parametrize("margin", [0.0, 0.0625, -0.0625])
def test_collide_matches_coal(margin: float) -> None:
    """Collision with a security margin, as coal with the margin as distance upper bound."""
    coal = reference()
    shapes = query_shapes(coal)
    rng = np.random.default_rng(7)
    n = 60
    for a, b in PAIRS:
        pose_a, pose_b = random_poses(rng, n, 0.0), random_poses(rng, n, 1.0)
        got = collide(shapes[a][0], pose_a, shapes[b][0], pose_b, security_margin=margin)
        assert got.dtype == np.bool_
        assert got.shape == (n,)
        request = coal.CollisionRequest()
        request.security_margin = margin
        request.distance_upper_bound = margin
        want = [
            coal.collide(
                shapes[a][1],
                coal_pose(coal, pose_a[i]),
                shapes[b][1],
                coal_pose(coal, pose_b[i]),
                request,
                coal.CollisionResult(),
            )
            for i in range(n)
        ]
        np.testing.assert_array_equal(got, want, err_msg=f"{a} {b}")


def test_query_poses_pair_up() -> None:
    """One pose pairs with many; unbatched poses give unbatched results."""
    s = Shape.sphere(0.5)
    far = np.eye(4)
    far[0, 3] = 3
    d, points, normal = distance(s, np.eye(4), s, far)
    assert (d.shape, points.shape, normal.shape) == ((), (2, 3), (3,))
    assert d == far[0, 3] - 1
    np.testing.assert_array_equal(points, [[0.5, 0, 0], [2.5, 0, 0]])
    np.testing.assert_array_equal(normal, [1, 0, 0])
    near = np.eye(4)
    near[0, 3] = 0.5
    many = np.stack([far, near, far])
    np.testing.assert_array_equal(distance(s, many, s, np.eye(4))[0], [2, -0.5, 2])
    np.testing.assert_array_equal(collide(s, np.eye(4), s, many), [False, True, False])
    assert collide(s, np.eye(4), s, far, security_margin=2).shape == ()
    assert bool(collide(s, np.eye(4), s, far, security_margin=2))


@pytest.mark.parametrize(
    "query",
    [
        lambda _: distance(
            Shape.plane([0, 0, 1], 0), np.eye(4), Shape.plane([1, 0, 0], 0), np.eye(4)
        ),
        lambda s: distance(s, np.stack([np.eye(4)] * 2), s, np.stack([np.eye(4)] * 3)),
        lambda s: distance(s, np.eye(3), s, np.eye(4)),
        lambda s: distance(s, 2 * np.eye(4), s, np.eye(4)),
        lambda s: collide(s, np.eye(4), s, np.eye(4), security_margin=float("nan")),
        lambda s: collide(s, np.eye(4), s, np.eye(4), security_margin=1e39),
    ],
)
def test_invalid_queries_raise_value_error(query: Callable[[Shape], object]) -> None:
    """Crossing planes, unpaired or malformed poses, and a bad security margin."""
    with pytest.raises(ValueError, match=r"."):
        query(Shape.sphere(0.5))


def test_bool_security_margin_raises_type_error() -> None:
    """A bool is not a number."""
    s = Shape.sphere(0.5)
    with pytest.raises(TypeError, match="bool"):
        collide(s, np.eye(4), s, np.eye(4), security_margin=True)
