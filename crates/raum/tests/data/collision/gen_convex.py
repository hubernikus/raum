# Derived from rucoal 0.1.2 (BSD-3-Clause),
# https://github.com/hubernikus/rucoal crates/rucoal/tests/data/gen_convex.py.
# Copyright (c) 2026, the rucoal authors.
"""Generate convex_ref.rs: coal's convex hulls and mass properties.

The convex reference tests in crates/raum/src/collision/kernel.rs read it.

Run in the bench container from the repository root:
    ./dev.sh python crates/raum/tests/data/collision/gen_convex.py
"""
# ruff: noqa: INP001  # a standalone script, not part of a package

import itertools
from pathlib import Path

import coal  # ty: ignore[import-not-found] -- cmeel installs coal via a .pth path ty does not follow
import numpy as np

OUT = Path(__file__).with_name("convex_ref.rs")


def cube() -> np.ndarray:
    """Corners of the cube [-1, 1]^3."""
    return np.array(list(itertools.product([-1.0, 1.0], repeat=3)))


def clouds() -> dict[str, np.ndarray]:
    """Seeded inputs: degenerate (coplanar, collinear, duplicate points) and random."""
    rng = np.random.default_rng(7)
    sphere = rng.normal(size=(40, 3))
    octahedron = np.array(
        [[0.3, 0, 0], [-0.3, 0, 0], [0, 0.25, 0], [0, -0.25, 0], [0, 0, 0.4], [0, 0, -0.35]]
    )
    return {
        # Face centre, mid-edge and interior points are no hull vertices.
        "cube_extra": np.vstack([cube(), [[0, 0, 1], [1, 0, 1], [0, 0, 0], [0.5, -1, 0.25]]]),
        "octahedron_dup": np.vstack([octahedron, octahedron[:3], [[0.01, 0.02, 0.03]]]),
        "sphere40": sphere / np.linalg.norm(sphere, axis=1, keepdims=True),
        "cloud30": rng.uniform(-0.5, 0.5, size=(30, 3)),
        "box_grid": np.array(
            list(itertools.product([0.0, 0.1, 0.2], [0.0, 0.3], [0.0, 0.25, 0.5]))
        ),
    }


def lit(x: object) -> str:
    """Rust literal of a float, a sequence or a nested sequence."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return "[" + ", ".join(lit(v) for v in x) + "]"
    return repr(float(x))


def vec3s(points: np.ndarray) -> object:
    """Collect points into the reference's std::vector."""
    v = coal.StdVec_Vec3s()
    for p in points:
        v.append(np.asarray(p, dtype=float))
    return v


def hull(points: np.ndarray, *, keep: bool) -> object:
    """Hull of points built by the reference."""
    return coal.ConvexBase.convexHull(vec3s(points), keep, None)


def case(name: str, points: np.ndarray, *, keep: bool, consts: dict[str, str]) -> str:
    """One HullCase literal; its arrays go to consts, shared between equal hulls."""
    h = hull(points, keep=keep)
    neighbors = [h.neighbors(i) for i in range(h.num_points)]
    fields = {
        "vertices": ("[[f64; 3]]", lit(np.asarray(h.points()))),
        "neighbors": (
            "[&[u32]]",
            "[" + ", ".join("&[" + ", ".join(str(n) for n in ns) + "]" for ns in neighbors) + "]",
        ),
        "planes": ("[[f64; 4]]", lit(np.c_[np.asarray(h.normals()), np.asarray(h.offsets())])),
    }
    refs = {}
    for field, (ty, value) in fields.items():
        const = f"{name.upper()}_{field.upper()}"
        if consts.get(const, (None, value))[1] != value:
            const += "_TRI"
        consts[const] = (ty, value)
        refs[field] = const
    mass = "None"
    if keep:
        mass = (
            f"Some(({lit(h.computeVolume())}, {lit(h.computeCOM())}, "
            f"{lit(h.computeMomentofInertia())}))"
        )
    return (
        f"    HullCase {{\n        name: {name!r},\n        keep_triangles: {str(keep).lower()},\n"
        f"        points: &{name.upper()},\n        vertices: {refs['vertices']},\n"
        f"        neighbors: {refs['neighbors']},\n        planes: {refs['planes']},\n"
        f"        mass: {mass},\n    }},\n"
    ).replace("'", '"')


def polygons_case() -> str:
    """Mass properties and neighbours of a Convex built from points and triangles."""
    points = np.array([[0.1, 0, 0], [1.2, 0.1, 0], [0, 0.9, 0.2], [0.3, 0.2, 1.1]])
    tris = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    triangles = coal.StdVec_Triangle()
    for t in tris:
        triangles.append(coal.Triangle(*t))
    c = coal.Convex(vec3s(points), triangles)
    neighbor_lits = ", ".join(
        "&[" + ", ".join(str(n) for n in c.neighbors(i)) + "]" for i in range(4)
    )
    return (
        f"pub(crate) const TETRA_POINTS: [[f64; 3]; 4] = {lit(points)};\n"
        f"pub(crate) const TETRA_TRIS: [[usize; 3]; 4] = {tris};\n"
        f"pub(crate) const TETRA_NEIGHBORS: &[&[u32]] = &[{neighbor_lits}];\n"
        f"pub(crate) const TETRA_VOLUME: f64 = {lit(c.computeVolume())};\n"
        f"pub(crate) const TETRA_COM: [f64; 3] = {lit(c.computeCOM())};\n"
        f"pub(crate) const TETRA_INERTIA: [[f64; 3]; 3] = {lit(c.computeMomentofInertia())};\n"
    )


def main() -> None:
    """Write convex_ref.rs."""
    consts = "".join(
        f"const {name.upper()}: [[f64; 3]; {len(points)}] = {lit(points)};\n"
        for name, points in clouds().items()
    )
    hull_consts: dict[str, tuple[str, str]] = {}
    cases = "".join(
        case(name, points, keep=keep, consts=hull_consts)
        for name, points in clouds().items()
        for keep in (False, True)
    )
    consts += "".join(f"const {c}: &{ty} = &{v};\n" for c, (ty, v) in hull_consts.items())
    OUT.write_text(
        "// Generated by gen_convex.py from coal 3.0.3; do not edit.\n\n" + consts + "\n"
        "pub(crate) const HULL_CASES: &[HullCase] = &[\n" + cases + "];\n\n" + polygons_case()
    )


if __name__ == "__main__":
    main()
