# Derived from rucoal 0.1.2 (BSD-3-Clause),
# https://github.com/hubernikus/rucoal crates/rucoal/tests/data/gen_analytic_pairs.py.
# Copyright (c) 2026, the rucoal authors.
"""Generate reference values for the analytic shape pairs with coal 3.0.3.

The analytic pairs test in crates/raum/src/collision/kernel.rs reads them.

Run in the bench container from the repository root:
    ./dev.sh python crates/raum/tests/data/collision/gen_analytic_pairs.py

coal's Python API has no distance for TriangleP, so every pair goes through
`coal.collide` with a large security margin: its contact then carries the raw
result of the pair's distance function (signed distance, witness points, normal).

Pairs of two different shapes are written in one order only; the generator checks
that the reversed order is the swapped result, so the test runs both from one line.

The pairs of a half-space or plane with a convex shape, which take the shape's support
point, and the triangle pair, which runs GJK, go to a second file.

Each output line holds whitespace-separated fields:
    pair case shape1 shape2 R1 t1 R2 t2 distance p1 p2 normal
with rotations row-major. Shape parameters are the coal constructor arguments
(sphere: radius; capsule, cone, cylinder: radius lz; box: x y z; ellipsoid: rx ry rz;
triangle: a b c; halfspace, plane: n d; convex: the number of vertices, then the
vertices, all of them on the hull; hull: as convex, which the test builds with its
neighbors) followed by the swept-sphere radius.
"""
# ruff: noqa: INP001  # a standalone script, not part of a package

import sys
from pathlib import Path

import coal  # ty: ignore[import-not-found] -- installed by cmeel
import numpy as np

OUT = Path(__file__).with_name("analytic_pairs.txt")
OUT_2 = Path(__file__).with_name("analytic_pairs_2.txt")
SECURITY_MARGIN_M = 1e3
RANDOM_POSES = 6

UNBOUNDED = {"halfspace", "plane"}

rng = np.random.default_rng(20261215)


def make(kind: str, params: list[float]) -> object:
    """Build a coal shape from flat parameters; the last one is the swept-sphere radius."""
    *args, ssr = params
    v = np.asarray
    if kind in {"sphere", "capsule", "cylinder", "cone", "ellipsoid", "box"}:
        s = getattr(coal, kind.capitalize())(*args)
    elif kind in {"convex", "hull"}:
        pts = coal.StdVec_Vec3s()
        for p in np.reshape(args[1:], (-1, 3)):
            pts.append(p)
        s = coal.ConvexBase.convexHull(pts, False, None)  # noqa: FBT003  # coal takes it positionally
    elif kind == "triangle":
        s = coal.TriangleP(v(args[0:3]), v(args[3:6]), v(args[6:9]))
    elif kind == "halfspace":
        s = coal.Halfspace(v(args[0:3]), args[3])
    else:
        s = coal.Plane(v(args[0:3]), args[3])
    s.setSweptSphereRadius(ssr)
    return s


def rotation(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a quaternion (w, x, y, z), normalised first."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose(t: list[float], r: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation; identity rotation by default."""
    return (np.eye(3) if r is None else r), np.asarray(t, dtype=float)


def random_pose() -> tuple[np.ndarray, np.ndarray]:
    """Random rotation and a translation within 1 m of the origin."""
    return rotation(rng.normal(size=4)), rng.uniform(-1, 1, size=3)


def ssr() -> float:
    """Swept-sphere radius: zero half the time."""
    return float(rng.uniform(0, 0.1)) if rng.integers(2) else 0.0


def convex(n: int, radii: list[float]) -> list[float]:
    """Convex parameters: n points on an ellipsoid, all of them hull vertices."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5**0.5) * i
    pts = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    return [n, *(pts * np.asarray(radii)).ravel()]


def random_params(kind: str) -> list[float]:
    """Random shape parameters of `kind`."""
    u = rng.uniform
    if kind == "sphere":
        p = [u(0.1, 0.6)]
    elif kind in {"capsule", "cylinder", "cone"}:
        p = [u(0.1, 0.5), u(0.0, 1.0)]
    elif kind in {"box", "ellipsoid"}:
        p = list(u(0.1, 1.0, size=3))
    elif kind == "convex":
        # Above 32 vertices the support search climbs over neighbors.
        p = convex(int(rng.choice([12, 40])), list(u(0.1, 0.6, size=3)))
    elif kind == "hull":
        p = convex(40, list(u(0.1, 0.6, size=3)))
    elif kind == "triangle":
        p = list(u(-0.6, 0.6, size=9))
    else:
        p = [*rng.normal(size=3), u(-0.5, 0.5)]
    return [float(x) for x in p] + [ssr()]


def reference(kinds: tuple[str, str], params: tuple, poses: tuple) -> list[float]:
    """Signed distance, witness points and normal coal computes for the pair."""
    s1, s2 = (make(k, p) for k, p in zip(kinds, params, strict=True))
    tf1, tf2 = (coal.Transform3s(r, t) for r, t in poses)
    req = coal.CollisionRequest()
    req.security_margin = SECURITY_MARGIN_M
    req.enable_contact = True
    res = coal.CollisionResult()
    coal.collide(s1, tf1, s2, tf2, req, res)
    c = res.getContact(0)
    return [
        c.penetration_depth,
        *c.getNearestPoint1(),
        *c.getNearestPoint2(),
        *c.normal,
    ]


Z = [0.0, 0.0, 1.0]
NZ = [0.0, 0.0, -1.0]
TRI = [0.0, 0, 0, 1, 0, 0, 0, 1, 0]
TILT = rotation(np.array([0.9, 0.3, -0.2, 0.1]))
# Named cases per pair: (shape1 params, shape2 params, pose1, pose2).
FIXED = {
    ("sphere", "sphere"): {
        "separated": ([0.5, 0], [0.3, 0], pose([0, 0, 0]), pose([1.3, 0, 0])),
        "touching": ([0.5, 0], [0.3, 0], pose([0, 0, 0]), pose([0.8, 0, 0])),
        "penetrating": ([0.5, 0], [0.3, 0], pose([0, 0, 0]), pose([0.6, 0, 0])),
        "concentric": ([0.5, 0], [0.3, 0.05], pose([0.1, 0.2, 0]), pose([0.1, 0.2, 0])),
    },
    ("sphere", "capsule"): {
        "separated": ([0.5, 0], [0.3, 1, 0], pose([1.3, 0, 0.2]), pose([0, 0, 0])),
        "touching": ([0.5, 0], [0.3, 1, 0], pose([0.8, 0, 0.2]), pose([0, 0, 0])),
        "penetrating": ([0.5, 0], [0.3, 1, 0], pose([0.6, 0, 0.2]), pose([0, 0, 0])),
        "end": ([0.5, 0], [0.3, 1, 0], pose([0, 0, 1.5]), pose([0, 0, 0])),
        "on_axis": ([0.5, 0.02], [0.3, 1, 0.01], pose([0, 0, 0.1]), pose([0, 0, 0])),
    },
    ("sphere", "cylinder"): {
        "separated": ([0.5, 0], [0.3, 1, 0], pose([1.3, 0, 0.2]), pose([0, 0, 0])),
        "touching": ([0.5, 0], [0.3, 1, 0], pose([0.8, 0, 0.2]), pose([0, 0, 0])),
        "penetrating": ([0.5, 0], [0.3, 1, 0], pose([0.6, 0, 0.2]), pose([0, 0, 0])),
        "top_disc": ([0.5, 0], [0.3, 1, 0], pose([0.1, 0, 1.2]), pose([0, 0, 0])),
        "bottom_disc": ([0.5, 0], [0.3, 1, 0], pose([0.1, 0, -0.9]), pose([0, 0, 0])),
        "top_rim": ([0.5, 0], [0.3, 1, 0], pose([0.8, 0, 1.0]), pose([0, 0, 0])),
        "bottom_rim": ([0.5, 0.03], [0.3, 1, 0.02], pose([0.8, 0, -1.0]), pose([0, 0, 0])),
        "on_rim": ([0.5, 0], [0.3, 1, 0], pose([0.3, 0, 0.5]), pose([0, 0, 0])),
        "centre_on_top_rim": (
            [0.5, 0],
            [0.3, 1, 0.02],
            pose([0.300000001, 0, 0.500000001]),
            pose([0, 0, 0]),
        ),
        "centre_on_bottom_rim": (
            [0.5, 0.01],
            [0.3, 1, 0],
            pose([0.300000001, 0, -0.500000001]),
            pose([0, 0, 0]),
        ),
        "on_axis": ([0.5, 0], [0.3, 1, 0], pose([0, 0, 0.1]), pose([0, 0, 0])),
    },
    ("box", "sphere"): {
        "separated": ([1, 2, 3, 0], [0.5, 0], pose([0, 0, 0]), pose([1.5, 0.2, 0.1])),
        "touching": ([1, 2, 3, 0], [0.5, 0], pose([0, 0, 0]), pose([1.0, 0.2, 0.1])),
        "penetrating": ([1, 2, 3, 0], [0.5, 0], pose([0, 0, 0]), pose([0.8, 0.2, 0.1])),
        "corner": ([1, 2, 3, 0], [0.5, 0], pose([0, 0, 0]), pose([0.8, 1.2, 1.7])),
        "inside": ([1, 2, 3, 0.02], [0.5, 0.01], pose([0, 0, 0]), pose([0.1, -0.7, 0.2])),
    },
    ("capsule", "capsule"): {
        "separated": ([0.3, 1, 0], [0.3, 1, 0], pose([0, 0, 0]), pose([1.0, 0, 0.2])),
        "touching": ([0.3, 1, 0], [0.3, 1, 0], pose([0, 0, 0]), pose([0.6, 0, 0.2])),
        "penetrating": ([0.3, 1, 0], [0.3, 1, 0], pose([0, 0, 0]), pose([0.4, 0, 0.2])),
        "crossing": ([0.3, 1, 0], [0.2, 2, 0.01], pose([0, 0, 0]), pose([0.3, 0.1, 0.4], TILT)),
        "end_to_end": ([0.3, 1, 0], [0.2, 1, 0], pose([0, 0, 0]), pose([0, 0.1, 1.8])),
        "end_to_end_below": ([0.3, 1, 0], [0.2, 1, 0], pose([0, 0, 0]), pose([0, 0.1, -1.8])),
        "parallel_offset": ([0.3, 1, 0], [0.2, 1, 0], pose([0, 0, 0]), pose([0.6, 0, -0.3])),
        "point_first": ([0.3, 0, 0], [0.2, 1, 0], pose([0, 0, 0]), pose([0.5, 0, 0.1], TILT)),
        "point_second": ([0.3, 1, 0], [0.2, 0, 0], pose([0, 0, 0], TILT), pose([0.5, 0, 0.1])),
        "points": ([0.3, 0, 0], [0.2, 0, 0], pose([0, 0, 0]), pose([0.5, 0.1, 0])),
    },
    ("sphere", "triangle"): {
        "separated": ([0.5, 0], [*TRI, 0], pose([0.2, 0.2, 1.0]), pose([0, 0, 0])),
        "touching": ([0.5, 0], [*TRI, 0], pose([0.2, 0.2, 0.5]), pose([0, 0, 0])),
        "penetrating": ([0.5, 0], [*TRI, 0], pose([0.2, 0.2, -0.3]), pose([0, 0, 0])),
        "edge": ([0.5, 0], [*TRI, 0.02], pose([-0.8, 0.3, 0.1]), pose([0, 0, 0])),
        "vertex": ([0.5, 0.01], [*TRI, 0], pose([1.4, -0.3, 0.2]), pose([0, 0, 0])),
    },
    ("halfspace", "halfspace"): {
        "separated": ([*Z, 0, 0], [*NZ, -1, 0], pose([0, 0, 0]), pose([0, 0, 0])),
        "touching": ([*Z, 0, 0], [*NZ, 0, 0], pose([0, 0, 0]), pose([0, 0, 0])),
        "penetrating": ([*Z, 0, 0.1], [*NZ, 0.5, 0.05], pose([0, 0, 0]), pose([0, 0, 0])),
        "same_normal": ([*Z, 0, 0], [*Z, 1, 0], pose([0, 0, 0]), pose([0, 0, 0])),
        "same_normal_inner": ([*Z, 1, 0], [*Z, 0, 0], pose([0, 0, 0]), pose([0, 0, 0])),
        "crossing": ([*Z, 0.2, 0], [1, 0, 0, 0.3, 0], pose([0, 0, 0]), pose([0, 0, 0], TILT)),
    },
    ("halfspace", "plane"): {
        "separated": ([*Z, 0, 0], [*Z, 1, 0], pose([0, 0, 0]), pose([0, 0, 0])),
        "touching": ([*Z, 0, 0], [*NZ, 0, 0], pose([0, 0, 0]), pose([0, 0, 0])),
        "penetrating": ([*Z, 0, 0.1], [*NZ, 0.5, 0.05], pose([0, 0, 0]), pose([0, 0, 0])),
        "crossing": ([*Z, 0.2, 0], [1, 0, 0, 0.3, 0], pose([0, 0, 0]), pose([0, 0, 0], TILT)),
    },
    ("plane", "plane"): {
        "separated": ([*Z, 0, 0], [*Z, 1, 0], pose([0, 0, 0]), pose([0, 0, 0])),
        "touching": ([*Z, 0, 0], [*NZ, 0, 0], pose([0, 0, 0]), pose([0, 0, 0])),
        "penetrating": ([*Z, 0, 0.3], [*NZ, -0.5, 0.4], pose([0, 0, 0]), pose([0, 0, 0])),
        "crossing": ([*Z, 0.2, 0], [1, 0, 0, 0.3, 0], pose([0, 0, 0]), pose([0, 0, 0], TILT)),
    },
}


CONVEX = convex(12, [0.2, 0.3, 0.25])
# Above 32 vertices a hull with neighbors takes the hill-climbing support.
HULL = convex(40, [0.3, 0.25, 0.2])
# Lowest point (local z) of each shape of the support pairs, for the touching cases.
SUPPORT_SHAPES = {
    "box": ([1, 2, 3], 1.5),
    "capsule": ([0.3, 1], 0.8),
    "cone": ([0.3, 1], 0.5),
    "convex": (CONVEX, -min(CONVEX[3::3])),
    "hull": (HULL, -min(HULL[3::3])),
    "cylinder": ([0.3, 1], 0.5),
    "ellipsoid": ([0.3, 0.4, 0.5], 0.5),
    "sphere": ([0.5], 0.5),
    "triangle": (TRI, 0.0),
}


def support_cases(unbounded: str, kind: str) -> dict:
    """Named cases of a half-space or plane `n = z, d = 0` against a shape above it."""
    args, low = SUPPORT_SHAPES[kind]
    u = [*Z, 0]
    cases = {
        "separated": ([*u, 0], [*args, 0], pose([0, 0, 0]), pose([0.1, 0.2, low + 0.3])),
        "touching": ([*u, 0], [*args, 0], pose([0, 0, 0]), pose([0.1, 0.2, low])),
        "penetrating": ([*u, 0], [*args, 0], pose([0, 0, 0]), pose([0.1, 0.2, low - 0.2])),
        "tilted": ([*u, 0.02], [*args, 0.05], pose([0.3, 0, 0.1], TILT), pose([0.1, 0.2, 0.4])),
    }
    if unbounded == "plane":
        cases["below"] = ([*u, 0], [*args, 0.03], pose([0, 0, 0]), pose([0, 0, -low - 0.3]))
        cases["straddling"] = ([*u, 0.01], [*args, 0], pose([0, 0, 0]), pose([0, 0, 0.05]))
    return cases


# The hull pairs come last so that adding them left the earlier random draws unchanged.
SUPPORT = {
    (u, k): support_cases(u, k)
    for u in ("halfspace", "plane")
    for k in SUPPORT_SHAPES
    if k != "hull"
}
HULLS = {(u, "hull"): support_cases(u, "hull") for u in ("halfspace", "plane")}
TRIANGLES = {
    ("triangle", "triangle"): {
        "separated": ([*TRI, 0], [*TRI, 0], pose([0, 0, 0]), pose([0.1, 0.1, 0.5], TILT)),
        "touching": ([*TRI, 0], [*TRI, 0], pose([0, 0, 0]), pose([0.1, 0.1, 0.0])),
        "penetrating": ([*TRI, 0], [*TRI, 0], pose([0, 0, 0]), pose([0.1, 0.1, -0.2], TILT)),
        "vertex_above": (
            [*TRI, 0],
            [0, 0, 0, 0, 0, 1, 1, 1, 0, 0],
            pose([0, 0, 0]),
            pose([0.4, 0.4, 0.1]),
        ),
        "swept": ([*TRI, 0.1], [*TRI, 0.2], pose([0, 0, 0]), pose([0.1, 0.1, 0.5], TILT)),
    },
}


def fmt(xs: list[float]) -> str:
    """Floats as shortest round-trip strings."""
    return " ".join(repr(float(x)) for x in xs)


def line(kinds: tuple[str, str], case: str, params: tuple, poses: tuple) -> str:
    """One data line for the pair `kinds` in the given configuration.

    For two different shapes, the reversed order must give the same distance with the
    witness points swapped and the normal negated, bit for bit; the line then stands
    for both orders.
    """
    ref = reference(kinds, params, poses)
    if kinds[0] != kinds[1]:
        d, p1, p2, n = ref[0], ref[1:4], ref[4:7], ref[7:10]
        swapped = [d, *p2, *p1, *(-x for x in n)]
        if reference(kinds[::-1], params[::-1], poses[::-1]) != swapped:
            msg = f"{kinds} {case}: reversed order is not the swapped result"
            raise AssertionError(msg)
    fields = [f"{kinds[0]}_{kinds[1]}", case, fmt(params[0]), fmt(params[1])]
    fields += [fmt([*r.ravel(), *t]) for r, t in poses]
    fields.append(fmt(ref))
    return " ".join(fields)


def write(out: Path, fixed: dict) -> None:
    """Write the reference lines of `fixed` and random poses, one per case."""
    lines = []
    for kinds, cases in fixed.items():
        for case, (p1, p2, a, b) in cases.items():
            lines.append(line(kinds, case, (p1, p2), (a, b)))
        for i in range(RANDOM_POSES):
            params = tuple(random_params(k) for k in kinds)
            poses = (random_pose(), random_pose())
            if set(kinds) <= UNBOUNDED and i % 2:
                # Parallel normals: random poses would almost never hit this branch.
                sign = 1.0 if i % 4 == 1 else -1.0
                params = (params[0], [sign * x for x in params[0][:3]] + params[1][3:])
                poses = (poses[0], poses[0])
            lines.append(line(kinds, f"random{i}", params, poses))
    out.write_text("\n".join(lines) + "\n")
    sys.stdout.write(f"{len(lines)} cases -> {out}\n")


def main() -> None:
    """Write both reference files; the second draws its random cases after the first."""
    write(OUT, FIXED)
    write(OUT_2, SUPPORT | TRIANGLES | HULLS)


if __name__ == "__main__":
    main()
