// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/math/{data_types,tools,transform}.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal include/coal/{data_types,math/transform}.h.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! f64 vectors, mesh index triples, GJK options and the rigid transform of the collision
//! kernel.

use std::ops::{Index, Mul};

use nalgebra::{Matrix3, Vector2, Vector3};

use crate::core::Transform;

/// 3D vector.
pub(crate) type Vec3s = Vector3<f64>;
/// 3x3 matrix.
pub(crate) type Matrix3s = Matrix3<f64>;
/// Support function warm-start indices of both shapes.
pub(crate) type SupportFuncGuess = Vector2<i32>;

/// Eigen's `NumTraits<double>::dummy_precision()`, the default fuzzy tolerance.
pub(crate) const DUMMY_PRECISION: f64 = 1e-12;

/// Scalar triple product `x . (y x z)`.
pub(crate) fn triple(x: &Vec3s, y: &Vec3s, z: &Vec3s) -> f64 {
    x.dot(&y.cross(z))
}

/// `m * v` rounded as coal's fixed-size product: rows 0 and 1 add their terms in order, row 2
/// adds its last two terms first.
///
/// This holds for a stored `m`. A transposed factor, as in `m.transpose() * v`, adds every row
/// in order, as plain `*` does, so it must not go through this function.
pub(crate) fn mat3_mul_vec(m: &Matrix3s, v: &Vec3s) -> Vec3s {
    let term = |i: usize, k: usize| m[(i, k)] * v[k];
    Vec3s::new(
        term(0, 0) + term(0, 1) + term(0, 2),
        term(1, 0) + term(1, 1) + term(1, 2),
        term(2, 0) + (term(2, 1) + term(2, 2)),
    )
}

/// `a * b` rounded as [`mat3_mul_vec`], column by column.
pub(crate) fn mat3_mul(a: &Matrix3s, b: &Matrix3s) -> Matrix3s {
    let mut out = Matrix3s::zeros();
    for j in 0..3 {
        out.set_column(j, &mat3_mul_vec(a, &b.column(j).into_owned()));
    }
    out
}

/// Initial guess of GJK.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[expect(clippy::enum_variant_names, reason = "coal's names")]
pub(crate) enum GjkInitialGuess {
    /// Start from the fixed direction (1, 0, 0).
    #[default]
    DefaultGuess,
    /// Start from the guess cached in the request.
    CachedGuess,
    /// Start from the bounding volumes.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    BoundingVolumeGuess,
}

/// GJK variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum GjkVariant {
    /// Plain GJK.
    #[default]
    DefaultGJK,
    /// Polyak acceleration.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    PolyakAcceleration,
    /// Nesterov acceleration.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    NesterovAcceleration,
}

/// GJK convergence criterion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum GjkConvergenceCriterion {
    /// Van den Bergen's criterion.
    #[default]
    Default,
    /// Duality gap.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    DualityGap,
    /// Hybrid of both.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    Hybrid,
}

/// Whether the GJK convergence criterion is relative or absolute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum GjkConvergenceCriterionType {
    /// Relative to the current distance.
    #[default]
    Relative,
    /// Absolute.
    Absolute,
}

/// Vertex indices of a mesh triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Triangle {
    vids: [usize; 3],
}

impl Triangle {
    /// Triangle with vertex indices `p1`, `p2`, `p3`.
    pub(crate) const fn new(p1: usize, p2: usize, p3: usize) -> Self {
        Self { vids: [p1, p2, p3] }
    }

    /// Sets the vertex indices.
    pub(crate) const fn set(&mut self, p1: usize, p2: usize, p3: usize) {
        self.vids = [p1, p2, p3];
    }
}

impl Index<usize> for Triangle {
    type Output = usize;
    fn index(&self, i: usize) -> &usize {
        &self.vids[i]
    }
}

/// Rigid transform `x -> R x + T`, kept as a rotation matrix so that products round as coal's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Transform3s {
    r: Matrix3s,
    t: Vec3s,
}

impl Transform3s {
    /// Identity transform.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) fn identity() -> Self {
        Self {
            r: Matrix3s::identity(),
            t: Vec3s::zeros(),
        }
    }

    /// Pure translation.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) fn from_translation(t: Vec3s) -> Self {
        Self::new(Matrix3s::identity(), t)
    }

    /// Transform from rotation matrix `r` and translation `t`.
    pub(crate) const fn new(r: Matrix3s, t: Vec3s) -> Self {
        Self { r, t }
    }

    /// The f64 form of a raum pose: the f32 quaternion is widened and renormalized before it
    /// becomes a matrix, so the rotation is orthonormal to f64 precision.
    pub(crate) fn from_pose(pose: &Transform) -> Self {
        let q = nalgebra::UnitQuaternion::new_normalize(pose.rotation.into_inner().cast::<f64>());
        Self::new(
            *q.to_rotation_matrix().matrix(),
            pose.translation.vector.cast::<f64>(),
        )
    }

    /// Translation part.
    pub(crate) const fn translation(&self) -> &Vec3s {
        &self.t
    }

    /// Rotation part.
    pub(crate) const fn rotation(&self) -> &Matrix3s {
        &self.r
    }

    /// True if within `prec` of the identity, with Eigen's fuzzy comparisons;
    /// pass [`DUMMY_PRECISION`] for the default tolerance.
    pub(crate) fn is_identity(&self, prec: f64) -> bool {
        let rotation_is_identity = (0..3).all(|j| {
            (0..3).all(|i| {
                let x = self.r[(i, j)];
                if i == j {
                    (x - 1.0).abs() <= x.abs().min(1.0) * prec
                } else {
                    x.abs() <= prec
                }
            })
        });
        rotation_is_identity && self.t.iter().all(|x| x.abs() <= prec)
    }

    /// Applies the transform to point `v`.
    pub(crate) fn transform(&self, v: &Vec3s) -> Vec3s {
        mat3_mul_vec(&self.r, v) + self.t
    }

    /// Applies the inverse transform to point `v`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) fn inverse_transform(&self, v: &Vec3s) -> Vec3s {
        self.r.transpose() * (v - self.t)
    }

    /// Inverse transform.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) fn inverse(&self) -> Self {
        let rt = self.r.transpose();
        Self::new(rt, -(rt * self.t))
    }

    /// `self.inverse() * other`, without forming the inverse.
    pub(crate) fn inverse_times(&self, other: &Self) -> Self {
        let rt = self.r.transpose();
        Self::new(rt * other.r, rt * (other.t - self.t))
    }
}

impl Mul for Transform3s {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self::new(mat3_mul(&self.r, &other.r), self.transform(&other.t))
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Isometry3, Translation3, UnitQuaternion};

    use super::*;

    const TOL: f64 = 1e-12;

    fn sample() -> Transform3s {
        let q = UnitQuaternion::from_euler_angles(0.3, -1.1, 2.0);
        Transform3s::new(*q.to_rotation_matrix().matrix(), Vec3s::new(1.0, -2.0, 0.5))
    }

    fn is_identity(tf: &Transform3s, tol: f64) -> bool {
        (tf.r - Matrix3s::identity()).amax() <= tol && tf.t.amax() <= tol
    }

    #[test]
    fn row_two_adds_its_last_terms_first() {
        // (1 + 1e16) - 1e16 rounds to 0; 1 + (1e16 - 1e16) is 1.
        let m = Matrix3s::repeat(1.0);
        let v = Vec3s::new(1.0, 1e16, -1e16);
        assert_eq!(mat3_mul_vec(&m, &v), Vec3s::new(0.0, 0.0, 1.0));
        let b = Matrix3s::from_columns(&[v, v, v]);
        let want = Matrix3s::from_fn(|i, _| if i == 2 { 1.0 } else { 0.0 });
        assert_eq!(mat3_mul(&m, &b), want);
    }

    #[test]
    fn triangle_indices() {
        let mut t = Triangle::new(0, 1, 2);
        t.set(3, 4, 5);
        assert_eq!((t[0], t[1], t[2]), (3, 4, 5));
    }

    #[test]
    fn inverse_undoes_transform() {
        let tf = sample();
        let p = Vec3s::new(0.2, 0.4, -0.7);
        assert!((tf.inverse_transform(&tf.transform(&p)) - p).norm() < TOL);
        assert!(is_identity(&(tf * tf.inverse()), TOL));
    }

    #[test]
    fn inverse_times_matches_product() {
        let a = sample();
        let b = Transform3s::new(*a.rotation() * *a.rotation(), Vec3s::new(0.1, 0.2, 0.3));
        let expected = a.inverse() * b;
        let actual = a.inverse_times(&b);
        assert!((actual.rotation() - expected.rotation()).norm() < TOL);
        assert!((actual.translation() - expected.translation()).norm() < TOL);
    }

    #[test]
    fn from_pose_widens_and_renormalizes() {
        let q = UnitQuaternion::from_euler_angles(0.4_f32, -0.2, 1.3);
        let pose = Isometry3::from_parts(Translation3::new(1.5_f32, -0.25, 2.0), q);
        let tf = Transform3s::from_pose(&pose);
        // Orthonormal to f64 precision although the quaternion was f32.
        assert!((tf.r.transpose() * tf.r - Matrix3s::identity()).amax() < 1e-15);
        assert!((tf.r.determinant() - 1.0).abs() < 1e-15);
        assert_eq!(*tf.translation(), Vec3s::new(1.5, -0.25, 2.0));
        let p = nalgebra::Point3::new(0.3_f32, -0.7, 0.9);
        let want = (pose * p).coords.cast::<f64>();
        assert!((tf.transform(&p.coords.cast()) - want).amax() < 1e-6);
        assert!(is_identity(
            &Transform3s::from_pose(&Isometry3::identity()),
            0.0
        ));
    }
}
