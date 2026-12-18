// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/narrowphase/distance/*.rs
// and crates/rucoal/src/traversal/shape_shape_func.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal src/distance/*.cpp, src/narrowphase/details.h
// and include/coal/internal/shape_shape_func.h.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! Analytic distance between shape pairs, one module per pair as rucoal's files, and the
//! dispatch between them and GJK.

use crate::collision::kernel::convex::ConvexBase;
use crate::collision::kernel::math::{Transform3s, Vec3s};
use crate::collision::kernel::narrowphase::gjk_solver::{GjkSolver, ShapeDistance};
use crate::collision::kernel::narrowphase::support_functions::{
    ShapeRef, SupportOptions, get_support,
};
use crate::collision::kernel::shape::{
    Box, Capsule, Cone, Cylinder, Ellipsoid, Halfspace, Plane, Sphere, TriangleP,
};
use crate::core::Error;

/// Signed distance between a half-space and a convex shape, returned as
/// `(distance, p1, p2, normal)` with `p1` on the half-space boundary, `p2` the deepest
/// point of the shape and the half-space normal.
///
/// When a face or edge of the shape is parallel to the boundary, `p2` is one point of it.
fn halfspace_distance(
    h: &Halfspace,
    tf1: &Transform3s,
    s: ShapeRef<'_>,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let new_h = h.transform(tf1);
    let n_2 = tf2.rotation().transpose() * new_h.n;
    let mut hint = 0;
    let p2 = tf2.transform(&get_support(
        s,
        &-n_2,
        &mut hint,
        SupportOptions::WithSweptSphere,
    ));
    let dist = new_h.signed_distance(&p2);
    let p1 = p2 - dist * new_h.n;
    (dist, p1, p2, new_h.n)
}

/// Signed distance between a plane and a convex shape, returned as
/// `(distance, p1, p2, normal)` with `p1` on the plane, `p2` on the shape and the normal
/// of the plane side the shape is on.
///
/// The plane is taken as its two half-spaces; the one with the larger distance wins.
fn plane_distance(
    plane: &Plane,
    tf1: &Transform3s,
    s: ShapeRef<'_>,
    tf2: &Transform3s,
) -> (f64, Vec3s, Vec3s, Vec3s) {
    let new_h = plane.transform_to_halfspaces(tf1);
    let rt = tf2.rotation().transpose();
    let [d1, d2] = new_h.each_ref().map(|h| {
        let mut hint = 0;
        let p = tf2.transform(&get_support(
            s,
            &-(rt * h.n),
            &mut hint,
            SupportOptions::WithSweptSphere,
        ));
        (h.signed_distance(&p), p)
    });
    let (i, (dist, p2)) = if d1.0 >= d2.0 { (0, d1) } else { (1, d2) };
    let normal = new_h[i].n;
    (dist, p2 - dist * normal, p2, normal)
}

/// Both argument orders of the distance between a half-space or plane and a convex
/// shape; the reversed order swaps the witness points and negates the normal.
macro_rules! support_pair {
    ($doc:literal, $unbounded:ident, $shape:ident, $distance:ident, $fwd:ident, $rev:ident) => {
        use crate::collision::kernel::math::{Transform3s, Vec3s};
        use super::{$shape, $unbounded};

        #[doc = concat!(
            "Signed distance between ", $doc, ", returned as `(distance, p1, p2, normal)` ",
            "with `p1` on `s1`, `p2` on `s2` and the normal from `s1` to `s2`."
        )]
        #[must_use]
        pub(crate) fn $fwd(
            s1: &$unbounded,
            tf1: &Transform3s,
            s2: &$shape,
            tf2: &Transform3s,
        ) -> (f64, Vec3s, Vec3s, Vec3s) {
            super::$distance(s1, tf1, s2.into(), tf2)
        }

        #[doc = concat!(
            "[`", stringify!($fwd), "`] with the shapes swapped: `p1` on `s1`, `p2` on `s2` ",
            "and the normal from `s1` to `s2`."
        )]
        #[must_use]
        pub(crate) fn $rev(
            s1: &$shape,
            tf1: &Transform3s,
            s2: &$unbounded,
            tf2: &Transform3s,
        ) -> (f64, Vec3s, Vec3s, Vec3s) {
            let (distance, p2, p1, normal) = super::$distance(s2, tf2, s1.into(), tf1);
            (distance, p1, p2, -normal)
        }
    };
}
pub(crate) use support_pair;

/// The unit vector orthogonal to `u` nearest to `x`, or `x` for a zero `u`.
///
/// Normal of the closed forms where the nearest features meet and any direction across
/// them is valid; coal takes `x` or a zero vector there, and `x` is kept where it is valid.
fn any_orthogonal(u: &Vec3s) -> Vec3s {
    let Some(u) = u.try_normalize(0.0) else {
        return Vec3s::x();
    };
    let across = |e: Vec3s| (e - e.dot(&u) * u).try_normalize(1e-6);
    across(Vec3s::x())
        .or_else(|| across(Vec3s::y()))
        .unwrap_or_else(Vec3s::z)
}

pub(crate) mod box_halfspace {
    //! Distance between a box and a half-space.

    super::support_pair!(
        "a half-space and a box",
        Halfspace,
        Box,
        halfspace_distance,
        halfspace_box_distance,
        box_halfspace_distance
    );
}

pub(crate) mod box_plane {
    //! Distance between a box and a plane.

    super::support_pair!(
        "a plane and a box",
        Plane,
        Box,
        plane_distance,
        plane_box_distance,
        box_plane_distance
    );
}

pub(crate) mod box_sphere {
    //! Distance between a box and a sphere.

    use crate::collision::kernel::math::{Transform3s, Vec3s};
    use crate::collision::kernel::shape::{Box, Sphere};

    /// Signed distance between a box and a sphere, returned as `(distance, pb, ps, normal)`
    /// with `pb` on the box, `ps` on the sphere and the unit normal from box to sphere.
    ///
    /// Follows "Real-Time Collision Detection" (Ericson): clamp the sphere center to the box;
    /// a center inside the box leaves through the nearest face.
    #[must_use]
    pub(crate) fn box_sphere_distance(
        b: &Box,
        tfb: &Transform3s,
        s: &Sphere,
        tfs: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let os = tfs.translation();
        let ob = tfb.translation();
        let rb = tfb.rotation();

        let mut pb = *ob;

        let mut outside = false;
        let os_in_b_frame = rb.transpose() * (os - ob);
        let mut axis = 0;
        let mut min_d = f64::MAX;
        for i in 0..3 {
            if os_in_b_frame[i] < -b.half_side[i] {
                pb -= b.half_side[i] * rb.column(i);
                outside = true;
            } else if os_in_b_frame[i] > b.half_side[i] {
                pb += b.half_side[i] * rb.column(i);
                outside = true;
            } else {
                pb += os_in_b_frame[i] * rb.column(i);
                if !outside {
                    let facedist = b.half_side[i] - os_in_b_frame[i].abs();
                    if facedist < min_d {
                        axis = i;
                        min_d = facedist;
                    }
                }
            }
        }
        let mut normal = pb - os;
        let pdist = normal.norm();
        let mut dist;
        if outside {
            dist = pdist - s.radius;
            normal /= -pdist;
        } else {
            normal = if os_in_b_frame[axis] >= 0.0 {
                rb.column(axis).into_owned()
            } else {
                -rb.column(axis)
            };
            dist = -min_d - s.radius;
        }
        let mut ps = os - s.radius * normal;
        if !outside || dist <= 0.0 {
            // Project pb onto the box surface.
            pb = ps - dist * normal;
        }

        let ssr_box = b.base.swept_sphere_radius();
        let ssr_sphere = s.base.swept_sphere_radius();
        if ssr_box > 0.0 || ssr_sphere > 0.0 {
            pb += ssr_box * normal;
            ps -= ssr_sphere * normal;
            dist -= ssr_box + ssr_sphere;
        }

        (dist, pb, ps, normal)
    }

    /// [`box_sphere_distance`] with the shapes swapped: `p1` on the sphere, `p2` on the box,
    /// normal from sphere to box.
    #[must_use]
    pub(crate) fn sphere_box_distance(
        s1: &Sphere,
        tf1: &Transform3s,
        s2: &Box,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let (dist, p2, p1, normal) = box_sphere_distance(s2, tf2, s1, tf1);
        (dist, p1, p2, -normal)
    }
}

pub(crate) mod capsule_capsule {
    //! Distance between two capsules.

    use crate::collision::kernel::math::{Transform3s, Vec3s};
    use crate::collision::kernel::shape::Capsule;

    /// `num / denom` clamped to `[0, 1]`, for `denom >= 0`.
    fn clamp(num: f64, denom: f64) -> f64 {
        debug_assert!(denom >= 0.0);
        if num <= 0.0 {
            0.0
        } else if num >= denom {
            1.0
        } else {
            num / denom
        }
    }

    /// `a + s d` with `s = s_n / s_d` clamped to `[0, 1]`, for `s_d >= 0`.
    fn clamped_linear(a: &Vec3s, s_n: f64, s_d: f64, d: &Vec3s) -> Vec3s {
        debug_assert!(s_d >= 0.0);
        if s_n <= 0.0 {
            *a
        } else if s_n >= s_d {
            a + d
        } else {
            a + s_n / s_d * d
        }
    }

    /// Signed distance between two capsules, returned as `(distance, p1, p2, normal)` with
    /// `p1` on `capsule1`, `p2` on `capsule2` and the unit normal from `capsule1` to `capsule2`.
    ///
    /// The closest points of the two axis segments follow "Real-Time Collision Detection"
    /// (Ericson), closest point of two line segments; the radii are then subtracted.
    #[must_use]
    #[expect(
        clippy::many_single_char_names,
        reason = "names of the segment-segment derivation"
    )]
    #[expect(
        clippy::suspicious_operation_groupings,
        reason = "a e - b b is the determinant of the segment-segment system"
    )]
    pub(crate) fn capsule_capsule_distance(
        capsule1: &Capsule,
        tf1: &Transform3s,
        capsule2: &Capsule,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let epsilon = f64::EPSILON * 100.0;

        let c1 = tf1.translation();
        let c2 = tf2.translation();
        let half_length1 = capsule1.half_length;
        let half_length2 = capsule2.half_length;
        let radius1 = capsule1.radius + capsule1.base.swept_sphere_radius();
        let radius2 = capsule2.radius + capsule2.base.swept_sphere_radius();
        // Segment directions, of length 2 * half length.
        let d1 = 2.0 * half_length1 * tf1.rotation().column(2);
        let d2 = 2.0 * half_length2 * tf2.rotation().column(2);

        // Segment i runs from pi to pi + di.
        let p1 = c1 - d1 / 2.0;
        let p2 = c2 - d2 / 2.0;
        let r = p1 - p2;
        let a = d1.dot(&d1);
        let b = d1.dot(&d2);
        let c = d1.dot(&r);
        let e = d2.dot(&d2);
        let f = d2.dot(&r);

        let w1;
        let w2;
        if a <= epsilon {
            w1 = p1;
            if e <= epsilon {
                // Both segments are points.
                w2 = p2;
            } else {
                w2 = clamped_linear(&p2, f, e, &d2);
            }
        } else if e <= epsilon {
            w1 = clamped_linear(&p1, -c, a, &d1);
            w2 = p2;
        } else {
            // Zero when the segments are parallel.
            let denom = (a * e - b * b).max(0.0);

            let s;
            let t;
            if denom > epsilon {
                s = clamp(b * f - c * e, denom);
                t = b * s + f;
            } else {
                s = 0.0;
                t = f;
            }

            if t <= 0.0 {
                w2 = p2;
                w1 = clamped_linear(&p1, -c, a, &d1);
            } else if t >= e {
                w1 = clamped_linear(&p1, b - c, a, &d1);
                w2 = p2 + d2;
            } else {
                w1 = p1 + s * d1;
                w2 = p2 + t / e * d2;
            }
        }

        let mut distance = (w1 - w2).norm();
        distance -= radius1 + radius2;
        // Segments that meet are pushed apart across both, by the sum of the radii.
        let normal = (w2 - w1).try_normalize(0.0).unwrap_or_else(|| {
            d1.cross(&d2)
                .try_normalize(0.0)
                .unwrap_or_else(|| super::any_orthogonal(if a > epsilon { &d1 } else { &d2 }))
        });
        (
            distance,
            w1 + radius1 * normal,
            w2 - radius2 * normal,
            normal,
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn clamp_to_unit_interval() {
            assert_eq!(clamp(-1.0, 2.0), 0.0);
            assert_eq!(clamp(3.0, 2.0), 1.0);
            assert_eq!(clamp(1.0, 4.0), 0.25);
        }

        #[test]
        fn clamped_linear_stays_on_segment() {
            let a = Vec3s::x();
            let d = Vec3s::new(0.0, 2.0, 0.0);
            assert_eq!(clamped_linear(&a, -1.0, 2.0, &d), a);
            assert_eq!(clamped_linear(&a, 5.0, 2.0, &d), a + d);
            assert_eq!(clamped_linear(&a, 1.0, 2.0, &d), Vec3s::new(1.0, 1.0, 0.0));
        }
    }
}

pub(crate) mod capsule_halfspace {
    //! Distance between a capsule and a half-space.

    super::support_pair!(
        "a half-space and a capsule",
        Halfspace,
        Capsule,
        halfspace_distance,
        halfspace_capsule_distance,
        capsule_halfspace_distance
    );
}

pub(crate) mod capsule_plane {
    //! Distance between a capsule and a plane.

    super::support_pair!(
        "a plane and a capsule",
        Plane,
        Capsule,
        plane_distance,
        plane_capsule_distance,
        capsule_plane_distance
    );
}

pub(crate) mod cone_halfspace {
    //! Distance between a cone and a half-space.

    super::support_pair!(
        "a half-space and a cone",
        Halfspace,
        Cone,
        halfspace_distance,
        halfspace_cone_distance,
        cone_halfspace_distance
    );
}

pub(crate) mod cone_plane {
    //! Distance between a cone and a plane.

    super::support_pair!(
        "a plane and a cone",
        Plane,
        Cone,
        plane_distance,
        plane_cone_distance,
        cone_plane_distance
    );
}

pub(crate) mod convex_halfspace {
    //! Distance between a convex polytope and a half-space.

    super::support_pair!(
        "a half-space and a convex polytope",
        Halfspace,
        ConvexBase,
        halfspace_distance,
        halfspace_convex_distance,
        convex_halfspace_distance
    );
}

pub(crate) mod convex_plane {
    //! Distance between a convex polytope and a plane.

    super::support_pair!(
        "a plane and a convex polytope",
        Plane,
        ConvexBase,
        plane_distance,
        plane_convex_distance,
        convex_plane_distance
    );
}

pub(crate) mod cylinder_halfspace {
    //! Distance between a cylinder and a half-space.

    super::support_pair!(
        "a half-space and a cylinder",
        Halfspace,
        Cylinder,
        halfspace_distance,
        halfspace_cylinder_distance,
        cylinder_halfspace_distance
    );
}

pub(crate) mod cylinder_plane {
    //! Distance between a cylinder and a plane.

    super::support_pair!(
        "a plane and a cylinder",
        Plane,
        Cylinder,
        plane_distance,
        plane_cylinder_distance,
        cylinder_plane_distance
    );
}

pub(crate) mod ellipsoid_halfspace {
    //! Distance between an ellipsoid and a half-space.

    super::support_pair!(
        "a half-space and an ellipsoid",
        Halfspace,
        Ellipsoid,
        halfspace_distance,
        halfspace_ellipsoid_distance,
        ellipsoid_halfspace_distance
    );
}

pub(crate) mod ellipsoid_plane {
    //! Distance between an ellipsoid and a plane.

    super::support_pair!(
        "a plane and an ellipsoid",
        Plane,
        Ellipsoid,
        plane_distance,
        plane_ellipsoid_distance,
        ellipsoid_plane_distance
    );
}

pub(crate) mod halfspace_halfspace {
    //! Distance between two half-spaces.

    use crate::collision::kernel::math::{Transform3s, Vec3s};
    use crate::collision::kernel::shape::Halfspace;

    /// Signed distance between two half-spaces, returned as `(distance, p1, p2, normal)` with
    /// `p1` on `s1`, `p2` on `s2` and the normal from `s1` to `s2`.
    ///
    /// Half-spaces that are not parallel, or parallel with the same normal, cannot be separated
    /// by a translation: their distance is `-f64::MAX`.
    /// When not parallel, `p1 = p2` is a point of the intersection line and the normal its
    /// (unnormalized) direction.
    #[must_use]
    pub(crate) fn halfspace_halfspace_distance(
        s1: &Halfspace,
        tf1: &Transform3s,
        s2: &Halfspace,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let new_s1 = s1.transform(tf1);
        let new_s2 = s2.transform(tf2);

        let mut distance;
        let mut p1;
        let mut p2;
        let normal;
        let dir = new_s1.n.cross(&new_s2.n);
        let dir_sq_norm = dir.norm_squared();

        if dir_sq_norm < f64::EPSILON {
            if new_s1.n.dot(&new_s2.n) > 0.0 {
                // One contains the other: infinite penetration depth.
                distance = -f64::MAX;
                if new_s1.d <= new_s2.d {
                    normal = new_s1.n;
                    p1 = normal * distance;
                    p2 = new_s2.n * new_s2.d;
                } else {
                    normal = -new_s1.n;
                    p1 = new_s1.n * new_s1.d;
                    p2 = -(normal * distance);
                }
            } else {
                distance = -(new_s1.d + new_s2.d);
                normal = new_s1.n;
                p1 = new_s1.n * new_s1.d;
                p2 = new_s2.n * new_s2.d;
            }
        } else {
            distance = -f64::MAX;
            normal = dir;
            p1 = (new_s2.n * new_s1.d - new_s1.n * new_s2.d).cross(&dir) / dir_sq_norm;
            p2 = p1;
        }

        let ssr1 = s1.base.swept_sphere_radius();
        let ssr2 = s2.base.swept_sphere_radius();
        if ssr1 > 0.0 || ssr2 > 0.0 {
            p1 += ssr1 * normal;
            p2 -= ssr2 * normal;
            distance -= ssr1 + ssr2;
        }

        (distance, p1, p2, normal)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn transform_moves_offset_and_keeps_swept_sphere() {
            let mut h = Halfspace::new(Vec3s::z(), 1.0);
            h.base.set_swept_sphere_radius(0.1).unwrap();
            let tf = Transform3s::from_translation(Vec3s::new(0.0, 0.0, 2.0));
            let moved = h.transform(&tf);
            assert_eq!((moved.n, moved.d), (Vec3s::z(), 3.0));
            assert_eq!(moved.base.swept_sphere_radius(), 0.1);
        }
    }
}

pub(crate) mod halfspace_plane {
    //! Distance between a half-space and a plane.

    use crate::collision::kernel::math::{Transform3s, Vec3s};
    use crate::collision::kernel::shape::{Halfspace, Plane};

    /// Signed distance between a half-space and a plane, returned as `(distance, p1, p2, normal)`
    /// with `p1` on the half-space, `p2` on the plane and the normal from half-space to plane.
    ///
    /// A plane not parallel to the half-space cannot be separated from it by a translation:
    /// the distance is `-f64::MAX`, `p1 = p2` is a point of the intersection line and the
    /// normal its (unnormalized) direction.
    #[must_use]
    pub(crate) fn halfspace_plane_distance(
        s1: &Halfspace,
        tf1: &Transform3s,
        s2: &Plane,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let new_s1 = s1.transform(tf1);
        let new_s2 = s2.transform(tf2);

        let mut distance;
        let mut p1;
        let mut p2;
        let normal;
        let dir = new_s1.n.cross(&new_s2.n);
        let dir_sq_norm = dir.norm_squared();

        if dir_sq_norm < f64::EPSILON {
            normal = new_s1.n;
            distance = if new_s1.n.dot(&new_s2.n) > 0.0 {
                new_s2.d - new_s1.d
            } else {
                -(new_s1.d + new_s2.d)
            };
            p1 = new_s1.n * new_s1.d;
            p2 = new_s2.n * new_s2.d;
        } else {
            distance = -f64::MAX;
            normal = dir;
            p1 = (new_s2.n * new_s1.d - new_s1.n * new_s2.d).cross(&dir) / dir_sq_norm;
            p2 = p1;
        }

        let ssr1 = s1.base.swept_sphere_radius();
        let ssr2 = s2.base.swept_sphere_radius();
        if ssr1 > 0.0 || ssr2 > 0.0 {
            p1 += ssr1 * normal;
            p2 -= ssr2 * normal;
            distance -= ssr1 + ssr2;
        }

        (distance, p1, p2, normal)
    }

    /// [`halfspace_plane_distance`] with the shapes swapped: `p1` on the plane, `p2` on the
    /// half-space, normal from plane to half-space.
    #[must_use]
    pub(crate) fn plane_halfspace_distance(
        s1: &Plane,
        tf1: &Transform3s,
        s2: &Halfspace,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let (dist, p2, p1, normal) = halfspace_plane_distance(s2, tf2, s1, tf1);
        (dist, p1, p2, -normal)
    }
}

pub(crate) mod plane_plane {
    //! Distance between two planes.

    use crate::collision::kernel::math::{DUMMY_PRECISION, Transform3s, Vec3s};
    use crate::collision::kernel::shape::Plane;

    /// Signed distance between two planes, returned as `(distance, p1, p2, normal)` with
    /// `p1` on `s1`, `p2` on `s2` and the normal from `s1` to `s2`.
    ///
    /// Planes that are not parallel cannot be separated by a translation: their distance is
    /// `-f64::MAX`, `p1 = p2` is a point of the intersection line and the normal its
    /// (unnormalized) direction.
    #[must_use]
    pub(crate) fn plane_plane_distance(
        s1: &Plane,
        tf1: &Transform3s,
        s2: &Plane,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let new_s1 = s1.transform(tf1);
        let new_s2 = s2.transform(tf2);

        let mut distance;
        let mut p1;
        let mut p2;
        let normal;
        let dir = new_s1.n.cross(&new_s2.n);
        let dir_sq_norm = dir.norm_squared();

        if dir_sq_norm < f64::EPSILON {
            p1 = new_s1.n * new_s1.d;
            p2 = new_s2.n * new_s2.d;
            distance = (p1 - p2).norm();

            normal = if distance > DUMMY_PRECISION {
                (p2 - p1).try_normalize(0.0).unwrap_or(p2 - p1)
            } else {
                new_s1.n
            };
        } else {
            distance = -f64::MAX;
            normal = dir;
            p1 = (new_s2.n * new_s1.d - new_s1.n * new_s2.d).cross(&dir) / dir_sq_norm;
            p2 = p1;
        }

        let ssr1 = s1.base.swept_sphere_radius();
        let ssr2 = s2.base.swept_sphere_radius();
        if ssr1 > 0.0 || ssr2 > 0.0 {
            p1 += ssr1 * normal;
            p2 -= ssr2 * normal;
            distance -= ssr1 + ssr2;
        }

        (distance, p1, p2, normal)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn transform_moves_offset_and_keeps_swept_sphere() {
            let mut p = Plane::new(Vec3s::z(), 1.0);
            p.base.set_swept_sphere_radius(0.1).unwrap();
            let tf = Transform3s::from_translation(Vec3s::new(0.0, 0.0, -2.0));
            let moved = p.transform(&tf);
            assert_eq!((moved.n, moved.d), (Vec3s::z(), -1.0));
            assert_eq!(moved.base.swept_sphere_radius(), 0.1);
        }
    }
}

pub(crate) mod sphere_capsule {
    //! Distance between a sphere and a capsule.

    use crate::collision::kernel::math::{Transform3s, Vec3s};
    use crate::collision::kernel::shape::{Capsule, Sphere};

    /// Point of the segment `[s1, s2]` closest to `p`.
    fn line_segment_point_closest_to_point(p: &Vec3s, s1: &Vec3s, s2: &Vec3s) -> Vec3s {
        let v = s2 - s1;
        let w = p - s1;

        let c1 = w.dot(&v);
        let c2 = v.dot(&v);

        if c1 <= 0.0 {
            *s1
        } else if c2 <= c1 {
            *s2
        } else {
            let b = c1 / c2;
            s1 + v * b
        }
    }

    /// Signed distance between a sphere and a capsule, returned as `(distance, p1, p2, normal)`
    /// with `p1` on the sphere, `p2` on the capsule and the unit normal from sphere to capsule.
    ///
    /// A sphere center on the capsule axis gets the normal `x`.
    #[must_use]
    pub(crate) fn sphere_capsule_distance(
        s1: &Sphere,
        tf1: &Transform3s,
        s2: &Capsule,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let pos1 = tf2.transform(&Vec3s::new(0.0, 0.0, s2.half_length));
        let pos2 = tf2.transform(&Vec3s::new(0.0, 0.0, -s2.half_length));
        let s_c = tf1.translation();

        let segment_point = line_segment_point_closest_to_point(s_c, &pos1, &pos2);
        let mut normal = segment_point - s_c;
        let norm = normal.norm();
        let r1 = s1.radius + s1.base.swept_sphere_radius();
        let r2 = s2.radius + s2.base.swept_sphere_radius();
        let dist = norm - r1 - r2;

        if norm > f64::EPSILON {
            normal = normal.try_normalize(0.0).unwrap_or(normal);
        } else {
            // Across the axis: along it, the penetration is deeper than the sum of the radii.
            normal = super::any_orthogonal(&(pos1 - pos2));
        }
        let p1 = s_c + normal * r1;
        let p2 = segment_point - normal * r2;
        (dist, p1, p2, normal)
    }

    /// [`sphere_capsule_distance`] with the shapes swapped: `p1` on the capsule, `p2` on the
    /// sphere, normal from capsule to sphere.
    #[must_use]
    pub(crate) fn capsule_sphere_distance(
        s1: &Capsule,
        tf1: &Transform3s,
        s2: &Sphere,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let (dist, p2, p1, normal) = sphere_capsule_distance(s2, tf2, s1, tf1);
        (dist, p1, p2, -normal)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn closest_point_clamps_to_segment() {
            let a = Vec3s::zeros();
            let b = Vec3s::new(2.0, 0.0, 0.0);
            let f = |x: f64| line_segment_point_closest_to_point(&Vec3s::new(x, 1.0, 0.0), &a, &b);
            assert_eq!(f(-1.0), a);
            assert_eq!(f(3.0), b);
            assert_eq!(f(0.5), Vec3s::new(0.5, 0.0, 0.0));
        }
    }
}

pub(crate) mod sphere_cylinder {
    //! Distance between a sphere and a cylinder.

    use crate::collision::kernel::math::{Transform3s, Vec3s};
    use crate::collision::kernel::shape::{Cylinder, Sphere};

    /// Signed distance between a sphere and a cylinder, returned as `(distance, p1, p2, normal)`
    /// with `p1` on the sphere, `p2` on the cylinder and the unit normal from sphere to cylinder.
    ///
    /// The closest cylinder feature is the side, a disc or a rim circle, chosen from the
    /// abscissa of the sphere center on the cylinder axis and its distance to the axis.
    #[must_use]
    #[expect(
        clippy::many_single_char_names,
        reason = "names of the points in the geometric derivation"
    )]
    pub(crate) fn sphere_cylinder_distance(
        s1: &Sphere,
        tf1: &Transform3s,
        s2: &Cylinder,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let eps = f64::EPSILON.sqrt();
        let r1 = s1.radius;
        let r2 = s2.radius;
        let lz2 = s2.half_length;
        // Ends of the cylinder axis.
        let a = tf2.transform(&Vec3s::new(0.0, 0.0, -lz2));
        let b = tf2.transform(&Vec3s::new(0.0, 0.0, lz2));
        let s_c = tf1.translation();
        let u = tf2.rotation().column(2).into_owned();
        let a_s = s_c - a;
        // Abscissa of the sphere center on the axis, from a.
        let s = u.dot(&a_s);
        let p = a + s * u;
        let ps = s_c - p;
        let d_ps = ps.norm();
        // Unit vector normal to the axis towards the sphere center, zero on the axis.
        let mut v = Vec3s::zeros();
        if d_ps > eps {
            v = (1.0 / d_ps) * ps;
        }
        let mut dist;
        let mut p1;
        let mut p2;
        let mut normal;
        if s <= 0.0 {
            if d_ps <= r2 {
                // Closest point on the bottom disc.
                dist = -s - r1;
                p1 = s_c + r1 * u;
                p2 = a + d_ps * v;
                normal = u;
            } else {
                // Closest point on the bottom rim.
                p2 = a + r2 * v;
                let sp2 = p2 - s_c;
                let d_sp2 = sp2.norm();
                if d_sp2 > eps {
                    normal = (1.0 / d_sp2) * sp2;
                    p1 = s_c + r1 * normal;
                    dist = d_sp2 - r1;
                } else {
                    // Sphere center on the rim.
                    normal = p2 - 0.5 * (a + b);
                    normal = normal.try_normalize(0.0).unwrap_or(normal);
                    dist = -r1;
                    p1 = s_c + r1 * normal;
                }
            }
        } else if s <= s2.half_length * 2.0 {
            // coal always leaves through the side, which overstates the penetration of a
            // center nearer to a disc; raum leaves through the nearest of the three.
            let to_top = s2.half_length * 2.0 - s;
            if d_ps < r2 && s < r2 - d_ps && s <= to_top {
                dist = -s - r1;
                p1 = s_c + r1 * u;
                p2 = a + ps;
                normal = u;
            } else if d_ps < r2 && to_top < r2 - d_ps && to_top < s {
                dist = -to_top - r1;
                p1 = s_c - r1 * u;
                p2 = b + ps;
                normal = -u;
            } else {
                if d_ps <= eps {
                    v = super::any_orthogonal(&u);
                }
                normal = -v;
                dist = d_ps - r1 - r2;
                p2 = p + r2 * v;
                p1 = s_c - r1 * v;
            }
        } else if d_ps <= r2 {
            // Closest point on the top disc.
            dist = s - s2.half_length * 2.0 - r1;
            p1 = s_c - r1 * u;
            p2 = b + d_ps * v;
            normal = -u;
        } else {
            // Closest point on the top rim.
            p2 = b + r2 * v;
            let sp2 = p2 - s_c;
            let d_sp2 = sp2.norm();
            if d_sp2 > eps {
                normal = (1.0 / d_sp2) * sp2;
                p1 = s_c + r1 * normal;
                dist = d_sp2 - r1;
            } else {
                // Sphere center on the rim.
                normal = p2 - 0.5 * (a + b);
                normal = normal.try_normalize(0.0).unwrap_or(normal);
                p1 = s_c + r1 * normal;
                dist = -r1;
            }
        }

        let ssr1 = s1.base.swept_sphere_radius();
        let ssr2 = s2.base.swept_sphere_radius();
        if ssr1 > 0.0 || ssr2 > 0.0 {
            p1 += ssr1 * normal;
            p2 -= ssr2 * normal;
            dist -= ssr1 + ssr2;
        }

        (dist, p1, p2, normal)
    }

    /// [`sphere_cylinder_distance`] with the shapes swapped: `p1` on the cylinder, `p2` on the
    /// sphere, normal from cylinder to sphere.
    #[must_use]
    pub(crate) fn cylinder_sphere_distance(
        s1: &Cylinder,
        tf1: &Transform3s,
        s2: &Sphere,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let (dist, p2, p1, normal) = sphere_cylinder_distance(s2, tf2, s1, tf1);
        (dist, p1, p2, -normal)
    }
}

pub(crate) mod sphere_halfspace {
    //! Distance between a sphere and a half-space.

    super::support_pair!(
        "a half-space and a sphere",
        Halfspace,
        Sphere,
        halfspace_distance,
        halfspace_sphere_distance,
        sphere_halfspace_distance
    );
}

pub(crate) mod sphere_plane {
    //! Distance between a sphere and a plane.

    super::support_pair!(
        "a plane and a sphere",
        Plane,
        Sphere,
        plane_distance,
        plane_sphere_distance,
        sphere_plane_distance
    );
}

pub(crate) mod sphere_sphere {
    //! Distance between two spheres.

    use crate::collision::kernel::math::{Transform3s, Vec3s};
    use crate::collision::kernel::shape::Sphere;

    /// Signed distance between two spheres, with witness points `p1` on `s1` and `p2` on `s2`
    /// and the unit normal from `s1` to `s2`, returned as `(distance, p1, p2, normal)`.
    ///
    /// The distance is negative when the spheres overlap.
    /// Concentric spheres get the normal `x`.
    #[must_use]
    pub(crate) fn sphere_sphere_distance(
        s1: &Sphere,
        tf1: &Transform3s,
        s2: &Sphere,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let center1 = tf1.translation();
        let center2 = tf2.translation();
        let r1 = s1.radius + s1.base.swept_sphere_radius();
        let r2 = s2.radius + s2.base.swept_sphere_radius();

        let c1c2 = center2 - center1;
        let cdist = c1c2.norm();
        let mut unit = Vec3s::x();
        if cdist > f64::EPSILON {
            unit = c1c2 / cdist;
        }
        let dist = cdist - r1 - r2;
        (dist, center1 + r1 * unit, center2 - r2 * unit, unit)
    }
}

pub(crate) mod triangle_halfspace {
    //! Distance between a triangle and a half-space.

    super::support_pair!(
        "a half-space and a triangle",
        Halfspace,
        TriangleP,
        halfspace_distance,
        halfspace_triangle_distance,
        triangle_halfspace_distance
    );
}

pub(crate) mod triangle_plane {
    //! Distance between a triangle and a plane.

    super::support_pair!(
        "a plane and a triangle",
        Plane,
        TriangleP,
        plane_distance,
        plane_triangle_distance,
        triangle_plane_distance
    );
}

pub(crate) mod triangle_sphere {
    //! Distance between a triangle and a sphere.

    use crate::collision::kernel::math::{Transform3s, Vec3s};
    use crate::collision::kernel::shape::{Sphere, TriangleP};

    /// Squared distance from `p` to the segment `[from, to]` and the closest point of the
    /// segment, returned as `(squared distance, nearest)`.
    fn segment_sqr_distance(from: &Vec3s, to: &Vec3s, p: &Vec3s) -> (f64, Vec3s) {
        let mut diff = p - from;
        let v = to - from;
        let mut t = v.dot(&diff);

        if t > 0.0 {
            let dot_vv = v.norm_squared();
            if t < dot_vv {
                t /= dot_vv;
                diff -= v * t;
            } else {
                t = 1.0;
                diff -= v;
            }
        } else {
            t = 0.0;
        }

        (diff.norm_squared(), from + v * t)
    }

    /// Whether the projection of `p` along `normal` lies inside the triangle `(p1, p2, p3)`.
    fn project_in_triangle(p1: &Vec3s, p2: &Vec3s, p3: &Vec3s, normal: &Vec3s, p: &Vec3s) -> bool {
        let edge1 = p2 - p1;
        let edge2 = p3 - p2;
        let edge3 = p1 - p3;

        let p1_to_p = p - p1;
        let p2_to_p = p - p2;
        let p3_to_p = p - p3;

        let edge1_normal = edge1.cross(normal);
        let edge2_normal = edge2.cross(normal);
        let edge3_normal = edge3.cross(normal);

        let r1 = edge1_normal.dot(&p1_to_p);
        let r2 = edge2_normal.dot(&p2_to_p);
        let r3 = edge3_normal.dot(&p3_to_p);
        (r1 > 0.0 && r2 > 0.0 && r3 > 0.0) || (r1 <= 0.0 && r2 <= 0.0 && r3 <= 0.0)
    }

    /// Signed distance between a sphere and a triangle, returned as `(distance, p1, p2, normal)`
    /// with `p1` on the sphere, `p2` on the triangle and the unit normal from sphere to triangle.
    ///
    /// The closest triangle point is the projection of the sphere center if it falls inside
    /// the triangle, else the closest point of the nearest edge.
    #[must_use]
    pub(crate) fn sphere_triangle_distance(
        s: &Sphere,
        tf1: &Transform3s,
        tri: &TriangleP,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let p1_w = tf2.transform(&tri.a);
        let p2_w = tf2.transform(&tri.b);
        let p3_w = tf2.transform(&tri.c);

        let mut tri_normal = (p2_w - p1_w).cross(&(p3_w - p1_w));
        tri_normal = tri_normal.try_normalize(0.0).unwrap_or(tri_normal);
        let center = tf1.translation();
        // Both swept-sphere radii inflate the sphere alone; the distance is the same.
        let radius = s.radius + s.base.swept_sphere_radius() + tri.base.swept_sphere_radius();
        let p1_to_center = center - p1_w;
        let mut distance_from_plane = p1_to_center.dot(&tri_normal);
        let mut closest_point;
        let mut min_distance_sqr;

        if distance_from_plane < 0.0 {
            distance_from_plane *= -1.0;
            tri_normal *= -1.0;
        }

        if project_in_triangle(&p1_w, &p2_w, &p3_w, &tri_normal, center) {
            closest_point = center - tri_normal * distance_from_plane;
            min_distance_sqr = distance_from_plane * distance_from_plane;
        } else {
            (min_distance_sqr, closest_point) = segment_sqr_distance(&p1_w, &p2_w, center);

            let (distance_sqr, nearest_on_edge) = segment_sqr_distance(&p2_w, &p3_w, center);
            if distance_sqr < min_distance_sqr {
                min_distance_sqr = distance_sqr;
                closest_point = nearest_on_edge;
            }
            let (distance_sqr, nearest_on_edge) = segment_sqr_distance(&p3_w, &p1_w, center);
            if distance_sqr < min_distance_sqr {
                min_distance_sqr = distance_sqr;
                closest_point = nearest_on_edge;
            }
        }

        // A center on the triangle leaves along its normal.
        let normal = (closest_point - center)
            .try_normalize(0.0)
            .unwrap_or(-tri_normal);
        let p1 = center + normal * (s.radius + s.base.swept_sphere_radius());
        let p2 = closest_point - normal * tri.base.swept_sphere_radius();
        let distance = min_distance_sqr.sqrt() - radius;
        (distance, p1, p2, normal)
    }

    /// [`sphere_triangle_distance`] with the shapes swapped: `p1` on the triangle, `p2` on the
    /// sphere, normal from triangle to sphere.
    #[must_use]
    pub(crate) fn triangle_sphere_distance(
        s1: &TriangleP,
        tf1: &Transform3s,
        s2: &Sphere,
        tf2: &Transform3s,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let (dist, p2, p1, normal) = sphere_triangle_distance(s2, tf2, s1, tf1);
        (dist, p1, p2, -normal)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn segment_distance_clamps() {
            let a = Vec3s::zeros();
            let b = Vec3s::new(2.0, 0.0, 0.0);
            assert_eq!(
                segment_sqr_distance(&a, &b, &Vec3s::new(-1.0, 1.0, 0.0)),
                (2.0, a)
            );
            assert_eq!(
                segment_sqr_distance(&a, &b, &Vec3s::new(3.0, 0.0, 0.0)),
                (1.0, b)
            );
            let (d, n) = segment_sqr_distance(&a, &b, &Vec3s::new(1.0, 2.0, 0.0));
            assert_eq!((d, n), (4.0, Vec3s::new(1.0, 0.0, 0.0)));
        }

        #[test]
        fn projection_inside_triangle() {
            let (a, b, c) = (Vec3s::zeros(), Vec3s::x(), Vec3s::y());
            let z = Vec3s::z();
            assert!(project_in_triangle(
                &a,
                &b,
                &c,
                &z,
                &Vec3s::new(0.2, 0.2, 5.0)
            ));
            assert!(!project_in_triangle(
                &a,
                &b,
                &c,
                &z,
                &Vec3s::new(0.8, 0.8, 5.0)
            ));
        }
    }
}

pub(crate) mod triangle_triangle {
    //! Distance between two triangles.

    use crate::collision::kernel::math::{GjkInitialGuess, SupportFuncGuess, Transform3s, Vec3s};
    use crate::collision::kernel::narrowphase::gjk::{EpaStatus, GjkStatus};
    use crate::collision::kernel::narrowphase::gjk_solver::GjkSolver;
    use crate::collision::kernel::narrowphase::minkowski_difference::MinkowskiDiff;
    use crate::collision::kernel::narrowphase::support_functions::SupportOptions;
    use crate::collision::kernel::shape::TriangleP;

    /// Signed distance between two triangles with GJK, returned as `(distance, p1, p2, normal)`
    /// with `p1` on `s1`, `p2` on `s2` and the normal from `s1` to `s2`.
    ///
    /// On collision the distance is minus [`compute_penetration`], and the normal that of `s1`.
    /// Swept-sphere radii are ignored. The run updates the cached guesses of `solver`; EPA
    /// does not run.
    #[must_use]
    pub(crate) fn triangle_triangle_distance(
        s1: &TriangleP,
        tf1: &Transform3s,
        s2: &TriangleP,
        tf2: &Transform3s,
        solver: &mut GjkSolver,
    ) -> (f64, Vec3s, Vec3s, Vec3s) {
        let t1 = TriangleP::new(
            tf1.transform(&s1.a),
            tf1.transform(&s1.b),
            tf1.transform(&s1.c),
        );
        let t2 = TriangleP::new(
            tf2.transform(&s2.a),
            tf2.transform(&s2.b),
            tf2.transform(&s2.c),
        );

        let mut md =
            MinkowskiDiff::new_identity((&t1).into(), (&t2).into(), SupportOptions::NoSweptSphere);
        solver
            .gjk
            .reset(solver.gjk_max_iterations, solver.gjk_tolerance);

        let guess = if solver.gjk_initial_guess == GjkInitialGuess::CachedGuess
            || solver.enable_cached_guess
        {
            solver.cached_guess
        } else {
            (t1.a + t1.b + t1.c - t2.a - t2.b - t2.c) / 3.0
        };
        solver.epa.status = EpaStatus::DidNotRun;

        let gjk_status = solver
            .gjk
            .evaluate(&mut md, &guess, &SupportFuncGuess::zeros());

        solver.cached_guess = solver.gjk.get_guess_from_simplex();
        solver.support_func_cached_guess = solver.gjk.support_hint;

        let (p1, p2, mut normal) = solver.gjk.get_witness_points_and_normal(&md);
        let mut distance = solver.gjk.distance;
        if gjk_status == GjkStatus::Collision {
            let (depth, n) = compute_penetration(&t1.a, &t1.b, &t1.c, &t2.a, &t2.b, &t2.c);
            distance = -depth;
            normal = n;
        }
        (distance, p1, p2, normal)
    }

    /// Upper bound of the penetration depth of triangle `(q1, q2, q3)` into triangle
    /// `(p1, p2, p3)`, both in the world frame, returned as `(depth, normal)`.
    ///
    /// The normal is the unit normal of the first triangle; the depth is how far the second
    /// triangle must move along it to be collision free.
    #[must_use]
    pub(crate) fn compute_penetration(
        p1: &Vec3s,
        p2: &Vec3s,
        p3: &Vec3s,
        q1: &Vec3s,
        q2: &Vec3s,
        q3: &Vec3s,
    ) -> (f64, Vec3s) {
        let u = (p2 - p1).cross(&(p3 - p1));
        let normal = u.try_normalize(0.0).unwrap_or(u);
        let depth1 = (p1 - q1).dot(&normal);
        let depth2 = (p1 - q2).dot(&normal);
        let depth3 = (p1 - q3).dot(&normal);
        (depth1.max(depth2.max(depth3)), normal)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn separated_triangles_are_apart_along_z() {
            let t = TriangleP::new(Vec3s::zeros(), Vec3s::x(), Vec3s::y());
            let up = Transform3s::from_translation(Vec3s::new(0.1, 0.1, 0.5));
            let (d, p1, p2, n) = triangle_triangle_distance(
                &t,
                &Transform3s::identity(),
                &t,
                &up,
                &mut GjkSolver::default(),
            );
            assert!((d - 0.5).abs() < 1e-12);
            assert!((p2 - p1 - 0.5 * Vec3s::z()).norm() < 1e-12);
            assert!((n - Vec3s::z()).norm() < 1e-12);
        }

        #[test]
        fn penetration_is_deepest_vertex_along_first_normal() {
            let (p1, p2, p3) = (Vec3s::zeros(), Vec3s::x(), Vec3s::y());
            let q1 = Vec3s::new(0.2, 0.2, -0.3);
            let q2 = Vec3s::new(0.2, 0.2, 0.5);
            let q3 = Vec3s::new(0.1, 0.3, -0.1);
            let (depth, normal) = compute_penetration(&p1, &p2, &p3, &q1, &q2, &q3);
            assert_eq!(normal, Vec3s::z());
            assert!((depth - 0.3).abs() < 1e-15);
        }
    }
}

/// Reference to any shape that is not a BVH, height field or octree.
#[derive(Clone, Copy, Debug)]
pub(crate) enum AnyShapeRef<'a> {
    /// Triangle.
    Triangle(&'a TriangleP),
    /// Box.
    Box(&'a Box),
    /// Sphere.
    Sphere(&'a Sphere),
    /// Ellipsoid.
    Ellipsoid(&'a Ellipsoid),
    /// Capsule.
    Capsule(&'a Capsule),
    /// Cone.
    Cone(&'a Cone),
    /// Cylinder.
    Cylinder(&'a Cylinder),
    /// Convex polytope.
    Convex(&'a ConvexBase),
    /// Half-space.
    Halfspace(&'a Halfspace),
    /// Plane.
    Plane(&'a Plane),
}

macro_rules! any_shape_ref_from {
    ($($shape:ident => $variant:ident),* $(,)?) => {$(
        impl<'a> From<&'a $shape> for AnyShapeRef<'a> {
            fn from(s: &'a $shape) -> Self {
                Self::$variant(s)
            }
        }
    )*};
}

any_shape_ref_from!(
    TriangleP => Triangle,
    Box => Box,
    Sphere => Sphere,
    Ellipsoid => Ellipsoid,
    Capsule => Capsule,
    Cone => Cone,
    Cylinder => Cylinder,
    ConvexBase => Convex,
    Halfspace => Halfspace,
    Plane => Plane,
);

impl<'a> AnyShapeRef<'a> {
    /// The shape as a bounded convex shape GJK can use; `None` for half-spaces and planes.
    #[must_use]
    pub(crate) const fn as_convex(self) -> Option<ShapeRef<'a>> {
        Some(match self {
            Self::Triangle(s) => ShapeRef::Triangle(s),
            Self::Box(s) => ShapeRef::Box(s),
            Self::Sphere(s) => ShapeRef::Sphere(s),
            Self::Ellipsoid(s) => ShapeRef::Ellipsoid(s),
            Self::Capsule(s) => ShapeRef::Capsule(s),
            Self::Cone(s) => ShapeRef::Cone(s),
            Self::Cylinder(s) => ShapeRef::Cylinder(s),
            Self::Convex(s) => ShapeRef::Convex(s),
            Self::Halfspace(_) | Self::Plane(_) => return None,
        })
    }
}

type Witness = (f64, Vec3s, Vec3s, Vec3s);

/// The closed-form distance of the pair, or `None` if the pair has none and GJK runs.
fn analytic_distance(
    s1: AnyShapeRef<'_>,
    tf1: &Transform3s,
    s2: AnyShapeRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
) -> Option<Witness> {
    use AnyShapeRef as S;
    Some(match (s1, s2) {
        (S::Box(a), S::Halfspace(b)) => box_halfspace::box_halfspace_distance(a, tf1, b, tf2),
        (S::Halfspace(a), S::Box(b)) => box_halfspace::halfspace_box_distance(a, tf1, b, tf2),
        (S::Box(a), S::Plane(b)) => box_plane::box_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Box(b)) => box_plane::plane_box_distance(a, tf1, b, tf2),
        (S::Box(a), S::Sphere(b)) => box_sphere::box_sphere_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Box(b)) => box_sphere::sphere_box_distance(a, tf1, b, tf2),
        (S::Capsule(a), S::Capsule(b)) => capsule_capsule::capsule_capsule_distance(a, tf1, b, tf2),
        (S::Capsule(a), S::Halfspace(b)) => {
            capsule_halfspace::capsule_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Capsule(b)) => {
            capsule_halfspace::halfspace_capsule_distance(a, tf1, b, tf2)
        }
        (S::Capsule(a), S::Plane(b)) => capsule_plane::capsule_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Capsule(b)) => capsule_plane::plane_capsule_distance(a, tf1, b, tf2),
        (S::Cone(a), S::Halfspace(b)) => cone_halfspace::cone_halfspace_distance(a, tf1, b, tf2),
        (S::Halfspace(a), S::Cone(b)) => cone_halfspace::halfspace_cone_distance(a, tf1, b, tf2),
        (S::Cone(a), S::Plane(b)) => cone_plane::cone_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Cone(b)) => cone_plane::plane_cone_distance(a, tf1, b, tf2),
        (S::Cylinder(a), S::Halfspace(b)) => {
            cylinder_halfspace::cylinder_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Cylinder(b)) => {
            cylinder_halfspace::halfspace_cylinder_distance(a, tf1, b, tf2)
        }
        (S::Cylinder(a), S::Plane(b)) => cylinder_plane::cylinder_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Cylinder(b)) => cylinder_plane::plane_cylinder_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Halfspace(b)) => {
            sphere_halfspace::sphere_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Sphere(b)) => {
            sphere_halfspace::halfspace_sphere_distance(a, tf1, b, tf2)
        }
        (S::Sphere(a), S::Plane(b)) => sphere_plane::sphere_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Sphere(b)) => sphere_plane::plane_sphere_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Sphere(b)) => sphere_sphere::sphere_sphere_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Cylinder(b)) => sphere_cylinder::sphere_cylinder_distance(a, tf1, b, tf2),
        (S::Cylinder(a), S::Sphere(b)) => sphere_cylinder::cylinder_sphere_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Capsule(b)) => sphere_capsule::sphere_capsule_distance(a, tf1, b, tf2),
        (S::Capsule(a), S::Sphere(b)) => sphere_capsule::capsule_sphere_distance(a, tf1, b, tf2),
        (S::Ellipsoid(a), S::Halfspace(b)) => {
            ellipsoid_halfspace::ellipsoid_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Ellipsoid(b)) => {
            ellipsoid_halfspace::halfspace_ellipsoid_distance(a, tf1, b, tf2)
        }
        (S::Ellipsoid(a), S::Plane(b)) => ellipsoid_plane::ellipsoid_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Ellipsoid(b)) => ellipsoid_plane::plane_ellipsoid_distance(a, tf1, b, tf2),
        (S::Convex(a), S::Halfspace(b)) => {
            convex_halfspace::convex_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Convex(b)) => {
            convex_halfspace::halfspace_convex_distance(a, tf1, b, tf2)
        }
        (S::Convex(a), S::Plane(b)) => convex_plane::convex_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Convex(b)) => convex_plane::plane_convex_distance(a, tf1, b, tf2),
        (S::Triangle(a), S::Halfspace(b)) => {
            triangle_halfspace::triangle_halfspace_distance(a, tf1, b, tf2)
        }
        (S::Halfspace(a), S::Triangle(b)) => {
            triangle_halfspace::halfspace_triangle_distance(a, tf1, b, tf2)
        }
        (S::Triangle(a), S::Plane(b)) => triangle_plane::triangle_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Triangle(b)) => triangle_plane::plane_triangle_distance(a, tf1, b, tf2),
        (S::Triangle(a), S::Triangle(b)) => {
            triangle_triangle::triangle_triangle_distance(a, tf1, b, tf2, solver)
        }
        (S::Triangle(a), S::Sphere(b)) => triangle_sphere::triangle_sphere_distance(a, tf1, b, tf2),
        (S::Sphere(a), S::Triangle(b)) => triangle_sphere::sphere_triangle_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Halfspace(b)) => halfspace_plane::plane_halfspace_distance(a, tf1, b, tf2),
        (S::Halfspace(a), S::Plane(b)) => halfspace_plane::halfspace_plane_distance(a, tf1, b, tf2),
        (S::Plane(a), S::Plane(b)) => plane_plane::plane_plane_distance(a, tf1, b, tf2),
        (S::Halfspace(a), S::Halfspace(b)) => {
            halfspace_halfspace::halfspace_halfspace_distance(a, tf1, b, tf2)
        }
        _ => return None,
    })
}

/// Distance between `s1` at `tf1` and `s2` at `tf2`, with witness points and the normal
/// from `s1` to `s2` in the world frame.
///
/// Pairs with a closed form use it; the others run [`GjkSolver::shape_distance`], which
/// computes the penetration only if `compute_signed_distance`.
///
/// # Errors
/// The errors of [`GjkSolver::shape_distance`]; [`Error::Value`] for a half-space or plane
/// pair without a closed form, which cannot happen.
pub(crate) fn shape_shape_distance(
    s1: AnyShapeRef<'_>,
    tf1: &Transform3s,
    s2: AnyShapeRef<'_>,
    tf2: &Transform3s,
    solver: &mut GjkSolver,
    compute_signed_distance: bool,
) -> Result<ShapeDistance, Error> {
    if let Some((distance, p1, p2, normal)) = analytic_distance(s1, tf1, s2, tf2, solver) {
        return Ok(ShapeDistance {
            distance,
            p1,
            p2,
            normal,
        });
    }
    // Every pair with a half-space or a plane has a closed form.
    let (Some(c1), Some(c2)) = (s1.as_convex(), s2.as_convex()) else {
        return Err(Error::Value(
            "half-space and plane pairs are analytic".into(),
        ));
    };
    solver.shape_distance(c1, tf1, c2, tf2, compute_signed_distance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_pairs_skip_gjk() {
        let mut solver = GjkSolver::default();
        let s = Sphere::new(0.5);
        let h = Halfspace::new(Vec3s::z(), 0.0);
        let tf = Transform3s::from_translation(Vec3s::new(0.0, 0.0, 2.0));
        let d = shape_shape_distance(
            (&s).into(),
            &tf,
            (&h).into(),
            &Transform3s::identity(),
            &mut solver,
            true,
        )
        .unwrap();
        assert!((d.distance - 1.5).abs() < 1e-15);
        assert_eq!(
            solver.gjk.status,
            crate::collision::kernel::narrowphase::gjk::GjkStatus::DidNotRun
        );
    }

    #[test]
    fn gjk_pairs() {
        let mut solver = GjkSolver::default();
        let b = Box::new(1.0, 1.0, 1.0);
        let c = Cylinder::new(0.5, 1.0);
        let tf = Transform3s::from_translation(Vec3s::new(2.0, 0.0, 0.0));
        let d = shape_shape_distance(
            (&b).into(),
            &Transform3s::identity(),
            (&c).into(),
            &tf,
            &mut solver,
            true,
        )
        .unwrap();
        assert!((d.distance - 1.0).abs() < 1e-6);
    }
}
