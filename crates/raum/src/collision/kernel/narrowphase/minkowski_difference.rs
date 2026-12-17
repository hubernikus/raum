// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/narrowphase/minkowski_difference.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal include/coal/narrowphase/minkowski_difference.h and src/narrowphase/minkowski_difference.cpp.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! Minkowski difference of two shapes, expressed in the frame of the first shape.

use crate::collision::kernel::convex::ConvexBase;
use crate::collision::kernel::math::{
    DUMMY_PRECISION, Matrix3s, SupportFuncGuess, Transform3s, Vec3s, mat3_mul_vec,
};
use crate::collision::kernel::narrowphase::support_functions::{
    ShapeRef, ShapeSupportData, SupportOptions, convex_support_linear, convex_support_log,
    get_shape_support,
};

/// Minkowski difference `shape0 - shape1`, in the frame of `shape0`.
#[derive(Clone, Debug)]
pub(crate) struct MinkowskiDiff<'a> {
    /// The two shapes.
    pub(crate) shapes: [ShapeRef<'a>; 2],
    /// Temporary data of the support computation of each shape.
    pub(crate) data: [ShapeSupportData; 2],
    /// Rotation from shape1 to shape0: `p_in_0 = or1 * p_in_1 + ot1`.
    pub(crate) or1: Matrix3s,
    /// Translation from shape1 to shape0.
    pub(crate) ot1: Vec3s,
    /// Radii of the spheres swept around shape 0 and shape 1, which GJK and EPA add
    /// to their solution once converged. A sphere counts as a swept point and a
    /// capsule as a swept segment.
    pub(crate) swept_sphere_radius: [f64; 2],
    /// Whether the Nesterov acceleration of GJK normalises the support direction.
    pub(crate) normalize_support_direction: bool,
    identity: bool,
    options: SupportOptions,
    large_convex: [bool; 2],
}

/// Whether the Nesterov acceleration needs its normalisation heuristic for `shape`:
/// only convex polytopes do.
const fn need_nesterov_normalize_heuristic(shape: ShapeRef<'_>) -> bool {
    matches!(shape, ShapeRef::Convex(_))
}

/// Swept-sphere radius GJK and EPA account for after convergence, and whether the
/// shape is a convex using hill climbing. Resets the last direction of large convexes.
fn shape_setup(
    shape: ShapeRef<'_>,
    options: SupportOptions,
    data: &mut ShapeSupportData,
) -> (f64, bool) {
    let mut radius = match options {
        SupportOptions::WithSweptSphere => 0.0,
        SupportOptions::NoSweptSphere => shape.swept_sphere_radius(),
    };
    let mut large = false;
    match shape {
        ShapeRef::Sphere(s) if options == SupportOptions::NoSweptSphere => radius += s.radius,
        ShapeRef::Capsule(s) if options == SupportOptions::NoSweptSphere => radius += s.radius,
        ShapeRef::Convex(c)
            if c.num_points as usize > ConvexBase::NUM_VERTICES_LARGE_CONVEX_THRESHOLD =>
        {
            // Every hill-climbing call resets `visited` itself.
            data.last_dir = Vec3s::zeros();
            large = true;
        }
        _ => {}
    }
    (radius, large)
}

impl<'a> MinkowskiDiff<'a> {
    /// Minkowski difference of `shape0` and `shape1` placed at `tf0` and `tf1`.
    /// Support points are in the frame of `shape0`.
    #[must_use]
    pub(crate) fn new(
        shape0: ShapeRef<'a>,
        shape1: ShapeRef<'a>,
        tf0: &Transform3s,
        tf1: &Transform3s,
        options: SupportOptions,
    ) -> Self {
        let r0t = tf0.rotation().transpose();
        let or1 = r0t * tf1.rotation();
        let ot1 = r0t * (tf1.translation() - tf0.translation());
        let identity = Transform3s::new(or1, ot1).is_identity(DUMMY_PRECISION);
        Self::with_relative(shape0, shape1, or1, ot1, identity, options)
    }

    /// Minkowski difference of `shape0` and `shape1` in the same frame.
    #[must_use]
    pub(crate) fn new_identity(
        shape0: ShapeRef<'a>,
        shape1: ShapeRef<'a>,
        options: SupportOptions,
    ) -> Self {
        Self::with_relative(
            shape0,
            shape1,
            Matrix3s::identity(),
            Vec3s::zeros(),
            true,
            options,
        )
    }

    fn with_relative(
        shape0: ShapeRef<'a>,
        shape1: ShapeRef<'a>,
        or1: Matrix3s,
        ot1: Vec3s,
        identity: bool,
        options: SupportOptions,
    ) -> Self {
        let mut data = [ShapeSupportData::default(), ShapeSupportData::default()];
        let (r0, large0) = shape_setup(shape0, options, &mut data[0]);
        let (r1, large1) = shape_setup(shape1, options, &mut data[1]);
        Self {
            shapes: [shape0, shape1],
            data,
            or1,
            ot1,
            swept_sphere_radius: [r0, r1],
            normalize_support_direction: need_nesterov_normalize_heuristic(shape0)
                && need_nesterov_normalize_heuristic(shape1),
            identity,
            options,
            large_convex: [large0, large1],
        }
    }

    /// Support of shape0 along `dir`, in the frame of shape0.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) fn support0(&self, dir: &Vec3s, hint: &mut i32, options: SupportOptions) -> Vec3s {
        super::support_functions::get_support(self.shapes[0], dir, hint, options)
    }

    /// Support of shape1 along `dir`, in the frame of shape0.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) fn support1(&self, dir: &Vec3s, hint: &mut i32, options: SupportOptions) -> Vec3s {
        let s = super::support_functions::get_support(
            self.shapes[1],
            &(self.or1.transpose() * dir),
            hint,
            options,
        );
        mat3_mul_vec(&self.or1, &s) + self.ot1
    }

    /// Supports of shape0 along `dir` and of shape1 along `-dir`, both in the frame
    /// of shape0, with the options chosen at construction.
    pub(crate) fn support(&mut self, dir: &Vec3s, hint: &mut SupportFuncGuess) -> (Vec3s, Vec3s) {
        debug_assert!(dir.norm() > f64::EPSILON);
        let [d0, d1] = &mut self.data;
        let support =
            |i: usize, dir: &Vec3s, hint: &mut i32, data: &mut ShapeSupportData| match self.shapes
                [i]
            {
                ShapeRef::Convex(c) if self.large_convex[i] => {
                    convex_support_log(c, dir, hint, data, self.options)
                }
                ShapeRef::Convex(c) => convex_support_linear(c, dir, hint, data, self.options),
                shape => get_shape_support(shape, dir, hint, data, self.options),
            };
        let s0 = support(0, dir, &mut hint[0], d0);
        let s1 = if self.identity {
            support(1, &-dir, &mut hint[1], d1)
        } else {
            let s = support(1, &(-self.or1.transpose() * dir), &mut hint[1], d1);
            mat3_mul_vec(&self.or1, &s) + self.ot1
        };
        (s0, s1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::kernel::narrowphase::support_functions::tests::bipyramid;
    use crate::collision::kernel::shape::{Box, Capsule, Sphere};

    #[test]
    fn support_in_frame_of_shape0() {
        let b = Box::new(2.0, 2.0, 2.0);
        let s = Sphere::new(0.5);
        let tf1 = Transform3s::from_translation(Vec3s::new(3.0, 0.0, 0.0));
        let mut md = MinkowskiDiff::new(
            ShapeRef::Box(&b),
            ShapeRef::Sphere(&s),
            &Transform3s::identity(),
            &tf1,
            SupportOptions::NoSweptSphere,
        );
        assert_eq!(md.swept_sphere_radius, [0.0, 0.5]);
        assert!(!md.normalize_support_direction);
        let mut hint = SupportFuncGuess::zeros();
        let (s0, s1) = md.support(&Vec3s::new(1.0, 1.0, -1.0), &mut hint);
        assert_eq!(s0, Vec3s::new(1.0, 1.0, -(1.0 + 1e-10)));
        assert_eq!(s1, Vec3s::new(3.0, 0.0, 0.0));
        let mut h = 0;
        let with = SupportOptions::WithSweptSphere;
        assert_eq!(
            md.support1(&-Vec3s::x(), &mut h, with),
            Vec3s::new(2.5, 0.0, 0.0)
        );
        assert_eq!(
            md.support0(&Vec3s::x(), &mut h, with),
            Vec3s::new(1.0, 0.0, 0.0)
        );
    }

    #[test]
    fn swept_radii_and_convex_flags() {
        let c = Capsule::new(0.25, 1.0);
        let cv = bipyramid(40);
        let md = MinkowskiDiff::new_identity(
            ShapeRef::Capsule(&c),
            ShapeRef::Convex(&cv),
            SupportOptions::NoSweptSphere,
        );
        assert_eq!(md.swept_sphere_radius, [0.25, 0.0]);
        assert_eq!(md.large_convex, [false, true]);
        let md = MinkowskiDiff::new_identity(
            ShapeRef::Convex(&cv),
            ShapeRef::Convex(&cv),
            SupportOptions::WithSweptSphere,
        );
        assert!(md.normalize_support_direction);
        assert_eq!(md.swept_sphere_radius, [0.0, 0.0]);
    }
}
