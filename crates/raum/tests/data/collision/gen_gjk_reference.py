# Derived from rucoal 0.1.2 (BSD-3-Clause),
# https://github.com/hubernikus/rucoal crates/rucoal/tests/data/gen_gjk_reference.py.
# Copyright (c) 2026, the rucoal authors.
"""Generate gjk_reference.rs: GJK/EPA distances of shape pairs computed by coal.

The GJK reference test in crates/raum/src/collision/kernel.rs reads it.

Run in the bench container from the repository root:
    ./dev.sh python crates/raum/tests/data/collision/gen_gjk_reference.py
Every pair here goes through coal's GJK and EPA (no analytic specialisation), so
coal.distance returns what its GJKSolver::shapeDistance returns.
"""
# ruff: noqa: INP001  # a standalone script, not part of a package

import itertools
import math
from pathlib import Path

import coal  # ty: ignore[import-not-found] -- cmeel installs coal via a .pth path ty does not follow
import numpy as np

OUT = Path(__file__).with_name("gjk_reference.rs")
VARIANTS = ["DefaultGJK", "PolyakAcceleration", "NesterovAcceleration"]
CRITERIA = [
    ("Default", "Relative"),
    ("DualityGap", "Absolute"),
    ("DualityGap", "Relative"),
    ("Hybrid", "Absolute"),
    ("Hybrid", "Relative"),
]
# Gaps in metres: separated, near-touching both ways, and deep penetration.
PLACEMENTS = [("separated", 0.3), ("touching", 1e-9), ("grazing", -1e-9), ("deep", -0.15)]
# A larger distance means EPA failed and returned -max.
MAX_PLACEMENT_DISTANCE_M = 1e3


def fibonacci_sphere(n: int, radii: tuple[float, float, float]) -> np.ndarray:
    """N points on an ellipsoid, all of them hull vertices."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5**0.5) * i
    pts = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    return pts * np.array(radii)


def hull(points: np.ndarray) -> object:
    """Convex hull of points, with neighbours."""
    v = coal.StdVec_Vec3s()
    for p in points:
        v.append(np.asarray(p, dtype=float))
    return coal.ConvexBase.convexHull(v, False, None)  # noqa: FBT003  # coal takes it positionally


CONVEXES = [
    hull(fibonacci_sphere(48, (0.3, 0.25, 0.2))),  # hill-climbing support
    hull(fibonacci_sphere(12, (0.2, 0.3, 0.25))),  # linear support
]

SHAPES = {
    "Box": ("Box([0.4, 0.3, 0.5])", lambda: coal.Box(0.4, 0.3, 0.5)),
    "Ellipsoid": ("Ellipsoid([0.2, 0.3, 0.15])", lambda: coal.Ellipsoid(0.2, 0.3, 0.15)),
    "Capsule": ("Capsule(0.1, 0.4)", lambda: coal.Capsule(0.1, 0.4)),
    "Cone": ("Cone(0.2, 0.5)", lambda: coal.Cone(0.2, 0.5)),
    "Cylinder": ("Cylinder(0.15, 0.4)", lambda: coal.Cylinder(0.15, 0.4)),
    "Sphere": ("Sphere(0.2)", lambda: coal.Sphere(0.2)),
    "ConvexLarge": ("Convex(0)", lambda: CONVEXES[0]),
    "ConvexSmall": ("Convex(1)", lambda: CONVEXES[1]),
}
PAIRS = [
    ("Box", "Box"),
    ("Box", "Ellipsoid"),
    ("Box", "Cone"),
    ("Box", "Cylinder"),
    ("Capsule", "Box"),
    ("Ellipsoid", "Ellipsoid"),
    ("Sphere", "Ellipsoid"),
    ("Sphere", "Cone"),
    ("Capsule", "Cone"),
    ("Cylinder", "Cylinder"),
    ("Cone", "Cylinder"),
    ("ConvexLarge", "Box"),
    ("ConvexLarge", "ConvexSmall"),
    ("ConvexSmall", "Capsule"),
    ("ConvexLarge", "ConvexLarge"),
]


def random_tf(rng: np.random.Generator, t: np.ndarray) -> coal.Transform3s:
    """Transform with a random rotation and translation t."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    rot = coal.Quaternion(*q).toRotationMatrix()
    return coal.Transform3s(rot, np.asarray(t, dtype=float))


def request(variant: str, criterion: tuple[str, str], tol: float = 1e-6) -> coal.DistanceRequest:
    """Distance request with signed distance and the given GJK settings."""
    req = coal.DistanceRequest()
    req.enable_signed_distance = True
    req.gjk_variant = getattr(coal.GJKVariant, variant)
    req.gjk_convergence_criterion = getattr(coal.GJKConvergenceCriterion, criterion[0])
    req.gjk_convergence_criterion_type = getattr(coal.GJKConvergenceCriterionType, criterion[1])
    req.gjk_tolerance = tol
    req.epa_tolerance = tol
    return req


def distance(s1: object, tf1: object, s2: object, tf2: object, req: object) -> object:
    """coal.distance result."""
    res = coal.DistanceResult()
    coal.distance(s1, tf1, s2, tf2, req, res)
    return res


def f(x: float) -> str:
    """Rust literal of a float that round-trips."""
    if math.isnan(x):
        return "f64::NAN"
    r = repr(float(x))
    return r if any(c in r for c in ".eE") else r + ".0"


def v3(v: object) -> str:
    """Rust literal of a 3-vector."""
    return "[" + ", ".join(f(x) for x in np.asarray(v).ravel()) + "]"


def tf_lit(tf: object) -> str:
    """Rust literal of a transform as (rotation rows, translation)."""
    rot = np.asarray(tf.getRotation())
    return "([" + ", ".join(v3(r) for r in rot) + "], " + v3(tf.getTranslation()) + ")"


def main() -> None:
    """Write the reference cases."""
    # Box supports fix their edge-case inflation on the first call; make it the
    # default-guess direction, which has zero components, as GJK's first call does.
    distance(
        coal.Box(1, 1, 1),
        coal.Transform3s(),
        coal.Box(1, 1, 1),
        coal.Transform3s(),
        request("DefaultGJK", CRITERIA[0]),
    )
    rng = np.random.default_rng(7)
    cases = []
    combos = itertools.cycle(itertools.product(VARIANTS, CRITERIA))
    for (n1, n2), (place, gap) in itertools.product(PAIRS, PLACEMENTS):
        s1, s2 = SHAPES[n1][1](), SHAPES[n2][1]()
        swept = (0.0, 0.0)
        if place == "separated" and n1 == "Box":
            swept = (0.05, 0.02)
        tf1 = random_tf(rng, rng.normal(size=3) * 0.1)
        tf2 = random_tf(rng, tf1.getTranslation() + rng.normal(size=3))
        # Move shape 2 along the normal so the gap is exact; the normal is a property
        # of the pair, so a tight-tolerance run gives it accurately. EPA can fail at the
        # tightest tolerance and return -max with a NaN normal; loosen it then.
        for tol in (1e-12, 1e-10, 1e-8):
            precise = distance(s1, tf1, s2, tf2, request("DefaultGJK", CRITERIA[0], tol))
            n = np.asarray(precise.normal)
            if abs(precise.min_distance) < MAX_PLACEMENT_DISTANCE_M and np.isfinite(n).all():
                break
        else:
            msg = f"{n1}-{n2} {place}: no usable placement"
            raise RuntimeError(msg)
        tf2.setTranslation(tf2.getTranslation() - (precise.min_distance - gap) * n)
        for i, s in enumerate((s1, s2)):
            s.setSweptSphereRadius(swept[i])
        for variant, criterion in [next(combos) for _ in range(len(VARIANTS))]:
            req = request(variant, criterion)
            res = distance(s1, tf1, s2, tf2, req)
            cases.append(
                f'    Case {{ name: "{n1}-{n2} {place} {variant} {criterion[0]}/{criterion[1]}", '
                f"s1: Spec::{SHAPES[n1][0]}, s2: Spec::{SHAPES[n2][0]}, "
                f"swept: ({f(swept[0])}, {f(swept[1])}), "
                f"tf1: {tf_lit(tf1)}, tf2: {tf_lit(tf2)}, "
                f"variant: GjkVariant::{variant}, "
                f"criterion: GjkConvergenceCriterion::{criterion[0]}, "
                f"criterion_type: GjkConvergenceCriterionType::{criterion[1]}, "
                f"distance: {f(res.min_distance)}, p1: {v3(res.getNearestPoint1())}, "
                f"p2: {v3(res.getNearestPoint2())}, normal: {v3(res.normal)}, "
                f"cached_guess: {v3(res.cached_gjk_guess)}, "
                f"cached_hint: {list(map(int, res.cached_support_func_guess))} }},"
            )
        for s in (s1, s2):
            s.setSweptSphereRadius(0.0)
    convexes = []
    for c in CONVEXES:
        pts = ", ".join(v3(c.point(i)) for i in range(c.num_points))
        nn = ", ".join(
            "&[" + ", ".join(str(j) for j in c.neighbors(i)) + "]" for i in range(c.num_points)
        )
        convexes.append(f"    (&[{pts}], &[{nn}]),")
    OUT.write_text(
        "// @generated by gen_gjk_reference.py from coal "
        + coal.__version__
        + "; do not edit.\n\n"
        + "pub(super) const CONVEXES: &[ConvexData] = &[\n"
        + "\n".join(convexes)
        + "\n];\n\npub(super) const CASES: &[Case] = &[\n"
        + "\n".join(cases)
        + "\n];\n"
    )


if __name__ == "__main__":
    main()
