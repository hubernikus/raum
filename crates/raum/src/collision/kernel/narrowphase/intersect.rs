// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/narrowphase/intersect.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal include/coal/internal/intersect.h and src/intersect.cpp.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! Triangle plane and point projection onto simplices.

use crate::collision::kernel::math::{Vec3s, triple};

/// Unit normal `n` and offset `t = n . v1` of the plane through `v1`, `v2`, `v3`.
///
/// `None` when the triangle has zero area.
#[must_use]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "used by the carried-over rucoal tests; no public query needs it yet"
    )
)]
pub(crate) fn build_triangle_plane(v1: &Vec3s, v2: &Vec3s, v3: &Vec3s) -> Option<(Vec3s, f64)> {
    let n = (v2 - v1).cross(&(v3 - v1));
    let norm2 = n.norm_squared();
    if norm2 > 0.0 {
        let n = n / norm2.sqrt();
        let t = n.dot(v1);
        return Some((n, t));
    }
    None
}

/// Projection of a point onto a segment, triangle or tetrahedron.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ProjectResult {
    /// Barycentric coordinates of the projection on the simplex vertices (first 2, 3 or 4 used).
    pub(crate) parameterization: [f64; 4],
    /// Squared distance from the point to the simplex, -1 for a degenerate simplex.
    pub(crate) sqr_distance: f64,
    /// Bit `i` set when vertex `i` has a nonzero weight in the projection.
    pub(crate) encode: u32,
}

impl Default for ProjectResult {
    fn default() -> Self {
        Self {
            parameterization: [0.0; 4],
            sqr_distance: -1.0,
            encode: 0,
        }
    }
}

const NEXTI: [usize; 3] = [1, 2, 0];

/// Projects `p` onto the segment `a`-`b`.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "used by the carried-over rucoal tests; no public query needs it yet"
    )
)]
pub(crate) fn project_line(a: &Vec3s, b: &Vec3s, p: &Vec3s) -> ProjectResult {
    let mut res = ProjectResult::default();

    let d = b - a;
    let l = d.norm_squared();

    if l > 0.0 {
        let t = (p - a).dot(&d);
        res.parameterization[1] = if t >= l {
            1.0
        } else if t <= 0.0 {
            0.0
        } else {
            t / l
        };
        res.parameterization[0] = 1.0 - res.parameterization[1];
        if t >= l {
            res.sqr_distance = (p - b).norm_squared();
            res.encode = 2;
        } else if t <= 0.0 {
            res.sqr_distance = (p - a).norm_squared();
            res.encode = 1;
        } else {
            res.sqr_distance = (a + d * res.parameterization[1] - p).norm_squared();
            res.encode = 3;
        }
    }

    res
}

/// Projects `p` onto the triangle `a`-`b`-`c`.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "used by the carried-over rucoal tests; no public query needs it yet"
    )
)]
pub(crate) fn project_triangle(a: &Vec3s, b: &Vec3s, c: &Vec3s, p: &Vec3s) -> ProjectResult {
    let mut res = ProjectResult::default();

    let vt = [a, b, c];
    let dl = [a - b, b - c, c - a];
    let n = dl[0].cross(&dl[1]);
    let l = n.norm_squared();

    if l > 0.0 {
        let mut mindist = -1.0;
        for i in 0..3 {
            // p is outside this edge, so the projection can only lie on the edge.
            if (vt[i] - p).dot(&dl[i].cross(&n)) > 0.0 {
                let j = NEXTI[i];
                let res_line = project_line(vt[i], vt[j], p);

                if mindist < 0.0 || res_line.sqr_distance < mindist {
                    mindist = res_line.sqr_distance;
                    res.encode = encode_edge(res_line.encode, i, j);
                    res.parameterization[i] = res_line.parameterization[0];
                    res.parameterization[j] = res_line.parameterization[1];
                    res.parameterization[NEXTI[j]] = 0.0;
                }
            }
        }

        if mindist < 0.0 {
            let d = (a - p).dot(&n);
            let s = l.sqrt();
            let p_to_project = n * (d / l);
            mindist = p_to_project.norm_squared();
            res.encode = 7;
            res.parameterization[0] = dl[1].cross(&(b - p - p_to_project)).norm() / s;
            res.parameterization[1] = dl[2].cross(&(c - p - p_to_project)).norm() / s;
            res.parameterization[2] = 1.0 - res.parameterization[0] - res.parameterization[1];
        }

        res.sqr_distance = mindist;
    }

    res
}

/// Projects `p` onto the tetrahedron `a`-`b`-`c`-`d`.
///
/// `d` is the vertex added last: if `p` lies beyond face `abc`, away from `d`, only that face
/// is considered. A flat tetrahedron returns the default result.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "used by the carried-over rucoal tests; no public query needs it yet"
    )
)]
pub(crate) fn project_tetrahedra(
    a: &Vec3s,
    b: &Vec3s,
    c: &Vec3s,
    d: &Vec3s,
    p: &Vec3s,
) -> ProjectResult {
    let mut res = ProjectResult::default();

    let vt = [a, b, c, d];
    let dl = [a - d, b - d, c - d];
    let vl = triple(&dl[0], &dl[1], &dl[2]);
    let ng = (vl * (a - p).dot(&(b - c).cross(&(a - b)))) <= 0.0;
    if ng && vl.abs() > 0.0 {
        let mut mindist = -1.0;

        for i in 0..3 {
            let j = NEXTI[i];
            let s = vl * (d - p).dot(&dl[i].cross(&dl[j]));
            // p is outside this face, so the projection can only lie on the face.
            if s > 0.0 {
                let res_triangle = project_triangle(vt[i], vt[j], d, p);
                if mindist < 0.0 || res_triangle.sqr_distance < mindist {
                    mindist = res_triangle.sqr_distance;
                    res.encode = encode_face(res_triangle.encode, i, j);
                    res.parameterization[i] = res_triangle.parameterization[0];
                    res.parameterization[j] = res_triangle.parameterization[1];
                    res.parameterization[NEXTI[j]] = 0.0;
                    res.parameterization[3] = res_triangle.parameterization[2];
                }
            }
        }

        if mindist < 0.0 {
            mindist = 0.0;
            res.encode = 15;
            res.parameterization[0] = triple(&(c - p), &(b - p), &(d - p)) / vl;
            res.parameterization[1] = triple(&(a - p), &(c - p), &(d - p)) / vl;
            res.parameterization[2] = triple(&(b - p), &(a - p), &(d - p)) / vl;
            res.parameterization[3] =
                1.0 - (res.parameterization[0] + res.parameterization[1] + res.parameterization[2]);
        }

        res.sqr_distance = mindist;
    } else if !ng {
        res = project_triangle(a, b, c, p);
        res.parameterization[3] = 0.0;
    }
    res
}

/// Projects the origin onto the segment `a`-`b`.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
pub(crate) fn project_line_origin(a: &Vec3s, b: &Vec3s) -> ProjectResult {
    let mut res = ProjectResult::default();

    let d = b - a;
    let l = d.norm_squared();

    if l > 0.0 {
        let t = -a.dot(&d);
        res.parameterization[1] = if t >= l {
            1.0
        } else if t <= 0.0 {
            0.0
        } else {
            t / l
        };
        res.parameterization[0] = 1.0 - res.parameterization[1];
        if t >= l {
            res.sqr_distance = b.norm_squared();
            res.encode = 2;
        } else if t <= 0.0 {
            res.sqr_distance = a.norm_squared();
            res.encode = 1;
        } else {
            res.sqr_distance = (a + d * res.parameterization[1]).norm_squared();
            res.encode = 3;
        }
    }

    res
}

/// Projects the origin onto the triangle `a`-`b`-`c`.
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
pub(crate) fn project_triangle_origin(a: &Vec3s, b: &Vec3s, c: &Vec3s) -> ProjectResult {
    let mut res = ProjectResult::default();

    let vt = [a, b, c];
    let dl = [a - b, b - c, c - a];
    let n = dl[0].cross(&dl[1]);
    let l = n.norm_squared();

    if l > 0.0 {
        let mut mindist = -1.0;
        for i in 0..3 {
            // The origin is outside this edge, so the projection can only lie on the edge.
            if vt[i].dot(&dl[i].cross(&n)) > 0.0 {
                let j = NEXTI[i];
                let res_line = project_line_origin(vt[i], vt[j]);

                if mindist < 0.0 || res_line.sqr_distance < mindist {
                    mindist = res_line.sqr_distance;
                    res.encode = encode_edge(res_line.encode, i, j);
                    res.parameterization[i] = res_line.parameterization[0];
                    res.parameterization[j] = res_line.parameterization[1];
                    res.parameterization[NEXTI[j]] = 0.0;
                }
            }
        }

        if mindist < 0.0 {
            let d = a.dot(&n);
            let s = l.sqrt();
            let o_to_project = n * (d / l);
            mindist = o_to_project.norm_squared();
            res.encode = 7;
            res.parameterization[0] = dl[1].cross(&(b - o_to_project)).norm() / s;
            res.parameterization[1] = dl[2].cross(&(c - o_to_project)).norm() / s;
            res.parameterization[2] = 1.0 - res.parameterization[0] - res.parameterization[1];
        }

        res.sqr_distance = mindist;
    }

    res
}

/// Projects the origin onto the tetrahedron `a`-`b`-`c`-`d`, like [`project_tetrahedra`].
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "vertex and point names of the geometry"
)]
pub(crate) fn project_tetrahedra_origin(
    a: &Vec3s,
    b: &Vec3s,
    c: &Vec3s,
    d: &Vec3s,
) -> ProjectResult {
    let mut res = ProjectResult::default();

    let vt = [a, b, c, d];
    let dl = [a - d, b - d, c - d];
    let vl = triple(&dl[0], &dl[1], &dl[2]);
    let ng = (vl * a.dot(&(b - c).cross(&(a - b)))) <= 0.0;
    if ng && vl.abs() > 0.0 {
        let mut mindist = -1.0;

        for i in 0..3 {
            let j = NEXTI[i];
            let s = vl * d.dot(&dl[i].cross(&dl[j]));
            if s > 0.0 {
                let res_triangle = project_triangle_origin(vt[i], vt[j], d);
                if mindist < 0.0 || res_triangle.sqr_distance < mindist {
                    mindist = res_triangle.sqr_distance;
                    res.encode = encode_face(res_triangle.encode, i, j);
                    res.parameterization[i] = res_triangle.parameterization[0];
                    res.parameterization[j] = res_triangle.parameterization[1];
                    res.parameterization[NEXTI[j]] = 0.0;
                    res.parameterization[3] = res_triangle.parameterization[2];
                }
            }
        }

        if mindist < 0.0 {
            mindist = 0.0;
            res.encode = 15;
            res.parameterization[0] = triple(c, b, d) / vl;
            res.parameterization[1] = triple(a, c, d) / vl;
            res.parameterization[2] = triple(b, a, d) / vl;
            res.parameterization[3] =
                1.0 - (res.parameterization[0] + res.parameterization[1] + res.parameterization[2]);
        }

        res.sqr_distance = mindist;
    } else if !ng {
        res = project_triangle_origin(a, b, c);
        res.parameterization[3] = 0.0;
    }
    res
}

/// Maps the vertex bits of edge `(i, j)` to the bits of the triangle.
const fn encode_edge(edge: u32, i: usize, j: usize) -> u32 {
    (if edge & 1 != 0 { 1 << i } else { 0 }) + (if edge & 2 != 0 { 1 << j } else { 0 })
}

/// Maps the vertex bits of face `(i, j, d)` to the bits of the tetrahedron `(a, b, c, d)`.
const fn encode_face(face: u32, i: usize, j: usize) -> u32 {
    encode_edge(face, i, j) + (if face & 4 != 0 { 8 } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Vec3s {
        Vec3s::new(x, y, z)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    fn check(res: &ProjectResult, encode: u32, sqr_distance: f64, param: &[f64]) {
        assert_eq!(res.encode, encode, "{res:?}");
        assert!(close(res.sqr_distance, sqr_distance), "{res:?}");
        for (k, w) in param.iter().enumerate() {
            assert!(close(res.parameterization[k], *w), "{res:?}");
        }
    }

    #[test]
    fn triangle_plane() {
        let (n, t) =
            build_triangle_plane(&v(0.0, 0.0, 2.0), &v(1.0, 0.0, 2.0), &v(0.0, 1.0, 2.0)).unwrap();
        assert_eq!(n, v(0.0, 0.0, 1.0));
        assert!(close(t, 2.0));
        let p = v(1.0, 2.0, 3.0);
        assert!(build_triangle_plane(&p, &p, &v(2.0, 4.0, 6.0)).is_none());
    }

    // Cases and expected values from the reference library's own unit tests.
    #[test]
    fn line() {
        let (a, b) = (v(0.0, 0.0, 0.0), v(2.0, 0.0, 0.0));
        for (p, encode, d, param) in [
            (v(1.0, 0.0, 0.0), 3, 0.0, [0.5, 0.5]),
            (v(-1.0, 0.0, 0.0), 1, 1.0, [1.0, 0.0]),
            (v(3.0, 0.0, 0.0), 2, 1.0, [0.0, 1.0]),
        ] {
            check(&project_line(&a, &b, &p), encode, d, &param);
            check(&project_line_origin(&(a - p), &(b - p)), encode, d, &param);
        }
        assert_eq!(project_line(&a, &a, &b), ProjectResult::default());
        assert_eq!(project_line_origin(&b, &b), ProjectResult::default());
    }

    #[test]
    fn triangle() {
        let (a, b, c) = (v(0.0, 0.0, 1.0), v(0.0, 1.0, 0.0), v(1.0, 0.0, 0.0));
        let third = 1.0 / 3.0;
        for (p, encode, d, param) in [
            (v(1.0, 1.0, 1.0), 7, 4.0 / 3.0, [third, third, third]),
            (v(0.0, 0.0, 1.5), 1, 0.25, [1.0, 0.0, 0.0]),
            (v(1.5, 0.0, 0.0), 4, 0.25, [0.0, 0.0, 1.0]),
            (v(0.0, 1.5, 0.0), 2, 0.25, [0.0, 1.0, 0.0]),
            (v(1.0, 1.0, 0.0), 6, 0.5, [0.0, 0.5, 0.5]),
            (v(1.0, 0.0, 1.0), 5, 0.5, [0.5, 0.0, 0.5]),
            (v(0.0, 1.0, 1.0), 3, 0.5, [0.5, 0.5, 0.0]),
        ] {
            check(&project_triangle(&a, &b, &c, &p), encode, d, &param);
            check(
                &project_triangle_origin(&(a - p), &(b - p), &(c - p)),
                encode,
                d,
                &param,
            );
        }
        let collinear = b * 2.0 - a;
        assert_eq!(
            project_triangle(&a, &b, &collinear, &c),
            ProjectResult::default()
        );
        assert_eq!(
            project_triangle_origin(&a, &b, &collinear),
            ProjectResult::default()
        );
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "vertex and point names of the geometry"
    )]
    fn tetrahedron() {
        let (a, b, c, d) = (
            v(0.0, 0.0, 1.0),
            v(0.0, 1.0, 0.0),
            v(1.0, 0.0, 0.0),
            v(1.0, 1.0, 1.0),
        );
        let t = 1.0 / 3.0;
        for (p, encode, dist, param) in [
            (v(0.5, 0.5, 0.5), 15, 0.0, [0.25, 0.25, 0.25, 0.25]),
            (v(0.0, 0.0, 0.0), 7, t, [t, t, t, 0.0]),
            (v(0.0, 1.0, 1.0), 11, t, [t, t, 0.0, t]),
            (v(1.0, 1.0, 0.0), 14, t, [0.0, t, t, t]),
            (v(1.0, 0.0, 1.0), 13, t, [t, 0.0, t, t]),
            (v(1.5, 1.5, 1.5), 8, 0.75, [0.0, 0.0, 0.0, 1.0]),
            (v(1.5, -0.5, -0.5), 4, 0.75, [0.0, 0.0, 1.0, 0.0]),
            (v(-0.5, -0.5, 1.5), 1, 0.75, [1.0, 0.0, 0.0, 0.0]),
            (v(-0.5, 1.5, -0.5), 2, 0.75, [0.0, 1.0, 0.0, 0.0]),
            (v(0.5, -0.5, 0.5), 5, 0.25, [0.5, 0.0, 0.5, 0.0]),
            (v(0.5, 1.5, 0.5), 10, 0.25, [0.0, 0.5, 0.0, 0.5]),
            (v(1.5, 0.5, 0.5), 12, 0.25, [0.0, 0.0, 0.5, 0.5]),
            (v(-0.5, 0.5, 0.5), 3, 0.25, [0.5, 0.5, 0.0, 0.0]),
            (v(0.5, 0.5, 1.5), 9, 0.25, [0.5, 0.0, 0.0, 0.5]),
            (v(0.5, 0.5, -0.5), 6, 0.25, [0.0, 0.5, 0.5, 0.0]),
        ] {
            check(
                &project_tetrahedra(&a, &b, &c, &d, &p),
                encode,
                dist,
                &param,
            );
            let o = project_tetrahedra_origin(&(a - p), &(b - p), &(c - p), &(d - p));
            check(&o, encode, dist, &param);
        }
        // A flat tetrahedron projects nothing.
        let flat = a + b - c;
        let p = v(1.0, 1.0, 1.0);
        assert_eq!(
            project_tetrahedra(&a, &b, &c, &flat, &p),
            ProjectResult::default()
        );
        let o = project_tetrahedra_origin(&(a - p), &(b - p), &(c - p), &(flat - p));
        assert_eq!(o, ProjectResult::default());
        // p beyond face abc, away from d: only abc is considered.
        let p = v(0.5, 0.5, 0.5);
        let res = project_tetrahedra(&a, &b, &c, &(p * 2.0 - d), &d);
        check(&res, 7, 4.0 / 3.0, &[t, t, t, 0.0]);
    }
}
