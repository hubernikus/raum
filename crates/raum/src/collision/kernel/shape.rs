// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/shape/{geometric_shapes,geometric_shapes_utility}.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal include/coal/shape/geometric_shapes.h and src/shape/geometric_shapes{,_utility}.cpp.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! Primitive shapes in f64 and their volume, center of mass and inertia.

use std::f64::consts::PI;

use super::math::{Matrix3s, Transform3s, Vec3s, mat3_mul_vec};
use crate::core::Error;

/// Data every shape has: the radius of a sphere swept around it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ShapeBase {
    swept_sphere_radius: f64,
}

impl ShapeBase {
    /// Radius of the sphere swept around the shape, in meters.
    pub(crate) const fn swept_sphere_radius(self) -> f64 {
        self.swept_sphere_radius
    }

    /// Sets the swept-sphere radius.
    ///
    /// # Errors
    /// [`Error::Value`] if `radius` is negative.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "raum's public shapes have no swept sphere yet")
    )]
    pub(crate) fn set_swept_sphere_radius(&mut self, radius: f64) -> Result<(), Error> {
        if radius < 0.0 {
            return Err(Error::Value("Swept-sphere radius must be positive.".into()));
        }
        self.swept_sphere_radius = radius;
        Ok(())
    }
}

/// Volume, center of mass and inertia for unit density.
///
/// The defaults hold for shapes without a finite volume: zero volume and center of mass,
/// NaN inertia.
pub(crate) trait MassProperties {
    /// Center of mass.
    fn compute_com(&self) -> Vec3s {
        Vec3s::zeros()
    }

    /// Inertia matrix about the origin.
    fn compute_moment_of_inertia(&self) -> Matrix3s {
        Matrix3s::repeat(f64::NAN)
    }

    /// Volume in cubic meters.
    fn compute_volume(&self) -> f64 {
        0.0
    }

    /// Inertia matrix about the center of mass (parallel axis theorem).
    fn compute_moment_of_inertia_related_to_com(&self) -> Matrix3s {
        let c = self.compute_moment_of_inertia();
        let com = self.compute_com();
        let v = self.compute_volume();
        Matrix3s::new(
            c[(0, 0)] - v * (com[1] * com[1] + com[2] * com[2]),
            c[(0, 1)] + v * com[0] * com[1],
            c[(0, 2)] + v * com[0] * com[2],
            c[(1, 0)] + v * com[1] * com[0],
            c[(1, 1)] - v * (com[0] * com[0] + com[2] * com[2]),
            c[(1, 2)] + v * com[1] * com[2],
            c[(2, 0)] + v * com[2] * com[0],
            c[(2, 1)] + v * com[2] * com[1],
            c[(2, 2)] - v * (com[0] * com[0] + com[1] * com[1]),
        )
    }
}

/// Triangle given by its vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct TriangleP {
    /// Shape data.
    pub(crate) base: ShapeBase,
    /// First vertex.
    pub(crate) a: Vec3s,
    /// Second vertex.
    pub(crate) b: Vec3s,
    /// Third vertex.
    pub(crate) c: Vec3s,
}

impl TriangleP {
    /// Triangle with vertices `a`, `b`, `c`.
    pub(crate) fn new(a: Vec3s, b: Vec3s, c: Vec3s) -> Self {
        Self {
            base: ShapeBase::default(),
            a,
            b,
            c,
        }
    }
}

/// Box centered at the origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Box {
    /// Shape data.
    pub(crate) base: ShapeBase,
    /// Half side lengths in meters.
    pub(crate) half_side: Vec3s,
}

impl Box {
    /// Box with side lengths `x`, `y`, `z`.
    pub(crate) fn new(x: f64, y: f64, z: f64) -> Self {
        Self {
            base: ShapeBase::default(),
            half_side: Vec3s::new(x / 2.0, y / 2.0, z / 2.0),
        }
    }
}

/// Sphere centered at the origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Sphere {
    /// Shape data.
    pub(crate) base: ShapeBase,
    /// Radius in meters.
    pub(crate) radius: f64,
}

impl Sphere {
    /// Sphere of radius `radius`.
    pub(crate) fn new(radius: f64) -> Self {
        Self {
            base: ShapeBase::default(),
            radius,
        }
    }
}

/// Axis-aligned ellipsoid centered at the origin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Ellipsoid {
    /// Shape data.
    pub(crate) base: ShapeBase,
    /// Radii along x, y, z in meters.
    pub(crate) radii: Vec3s,
}

impl Ellipsoid {
    /// Ellipsoid with radii `rx`, `ry`, `rz`.
    pub(crate) fn new(rx: f64, ry: f64, rz: f64) -> Self {
        Self {
            base: ShapeBase::default(),
            radii: Vec3s::new(rx, ry, rz),
        }
    }
}

/// A shape along z centered at the origin, given by its radius and length: capsule, cone,
/// cylinder.
macro_rules! round_shape {
    ($($(#[$doc:meta])* $name:ident),*) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        pub(crate) struct $name {
            /// Shape data.
            pub(crate) base: ShapeBase,
            /// Radius in meters.
            pub(crate) radius: f64,
            /// Half length in meters.
            pub(crate) half_length: f64,
        }

        impl $name {
            /// Shape of `radius` and length `lz`.
            pub(crate) fn new(radius: f64, lz: f64) -> Self {
                Self { base: ShapeBase::default(), radius, half_length: lz / 2.0 }
            }
        }
    )*};
}

round_shape!(
    /// Capsule along z centered at the origin; the length is that of its segment.
    Capsule,
    /// Cone along z centered at the origin, apex at `+half_length`.
    Cone,
    /// Cylinder along z centered at the origin.
    Cylinder
);

/// Normalizes `(n, d)`, or falls back to `x = 0` for a zero normal.
fn unit_normal(n: Vec3s, d: f64) -> (Vec3s, f64) {
    let l = n.norm();
    if l > 0.0 {
        let inv_l = 1.0 / l;
        (n * inv_l, d * inv_l)
    } else {
        (Vec3s::x(), 0.0)
    }
}

/// Normal and offset of the plane `n . x = d` moved by `tf`: `n' = R n`, `d' = d + n' . T`.
fn transform_plane(n: &Vec3s, d: f64, tf: &Transform3s) -> (Vec3s, f64) {
    let n = mat3_mul_vec(tf.rotation(), n);
    let d = d + n.dot(tf.translation());
    (n, d)
}

/// Half-space `n . x <= d`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Halfspace {
    /// Common shape data.
    pub(crate) base: ShapeBase,
    /// Unit normal, pointing out of the half-space.
    pub(crate) n: Vec3s,
    /// Offset in meters.
    pub(crate) d: f64,
}

impl Default for Halfspace {
    fn default() -> Self {
        Self::from_unit_normal((Vec3s::x(), 0.0))
    }
}

impl Halfspace {
    /// Half-space `n . x <= d`, normalized.
    pub(crate) fn new(n: Vec3s, d: f64) -> Self {
        Self::from_unit_normal(unit_normal(n, d))
    }

    fn from_unit_normal((n, d): (Vec3s, f64)) -> Self {
        Self {
            base: ShapeBase::default(),
            n,
            d,
        }
    }

    /// Signed distance of `p` to the boundary moved out by the swept-sphere radius;
    /// negative inside.
    pub(crate) fn signed_distance(&self, p: &Vec3s) -> f64 {
        self.n.dot(p) - (self.d + self.base.swept_sphere_radius())
    }

    /// Absolute value of [`Self::signed_distance`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) fn distance(&self, p: &Vec3s) -> f64 {
        self.signed_distance(p).abs()
    }

    /// The half-space moved by `tf`, keeping the swept-sphere radius.
    pub(crate) fn transform(&self, tf: &Transform3s) -> Self {
        let (n, d) = transform_plane(&self.n, self.d, tf);
        Self {
            base: self.base,
            ..Self::new(n, d)
        }
    }
}

/// Plane `n . x = d`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Plane {
    /// Common shape data.
    pub(crate) base: ShapeBase,
    /// Unit normal.
    pub(crate) n: Vec3s,
    /// Offset in meters.
    pub(crate) d: f64,
}

impl Default for Plane {
    fn default() -> Self {
        Self::from_unit_normal((Vec3s::x(), 0.0))
    }
}

impl Plane {
    /// Plane `n . x = d`, normalized.
    pub(crate) fn new(n: Vec3s, d: f64) -> Self {
        Self::from_unit_normal(unit_normal(n, d))
    }

    fn from_unit_normal((n, d): (Vec3s, f64)) -> Self {
        Self {
            base: ShapeBase::default(),
            n,
            d,
        }
    }

    /// Signed distance of `p` to the plane thickened by the swept-sphere radius;
    /// negative inside that slab.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) fn signed_distance(&self, p: &Vec3s) -> f64 {
        let dist = self.n.dot(p) - self.d;
        let signed_dist = (self.n.dot(p) - self.d).abs() - self.base.swept_sphere_radius();
        if dist >= 0.0 {
            return signed_dist;
        }
        if signed_dist >= 0.0 {
            return -signed_dist;
        }
        signed_dist
    }

    /// Distance of `p` to the surface of the plane thickened by the swept-sphere radius.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) fn distance(&self, p: &Vec3s) -> f64 {
        ((self.n.dot(p) - self.d).abs() - self.base.swept_sphere_radius()).abs()
    }

    /// The plane moved by `tf`, keeping the swept-sphere radius.
    pub(crate) fn transform(&self, tf: &Transform3s) -> Self {
        let (n, d) = transform_plane(&self.n, self.d, tf);
        Self {
            base: self.base,
            ..Self::new(n, d)
        }
    }

    /// The plane moved by `tf`, as the half-spaces `n . x <= d` and `-n . x <= -d`,
    /// both keeping the swept-sphere radius.
    pub(crate) fn transform_to_halfspaces(&self, tf: &Transform3s) -> [Halfspace; 2] {
        let (n, d) = transform_plane(&self.n, self.d, tf);
        [Halfspace::new(n, d), Halfspace::new(-n, -d)].map(|h| Halfspace {
            base: self.base,
            ..h
        })
    }
}

/// A triangle has no volume: the defaults apply.
impl MassProperties for TriangleP {}
/// A half-space is unbounded: the defaults apply.
impl MassProperties for Halfspace {}
/// A plane has no volume: the defaults apply.
impl MassProperties for Plane {}

impl MassProperties for Box {
    fn compute_volume(&self) -> f64 {
        8.0 * self.half_side.product()
    }

    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let v = self.compute_volume();
        let s = self.half_side.component_mul(&self.half_side) * v;
        Matrix3s::from_diagonal(&(Vec3s::new(s[1] + s[2], s[0] + s[2], s[0] + s[1]) / 3.0))
    }
}

impl MassProperties for Sphere {
    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let i = 0.4 * self.radius * self.radius * self.compute_volume();
        Matrix3s::identity() * i
    }

    fn compute_volume(&self) -> f64 {
        4.0 * PI * self.radius * self.radius * self.radius / 3.0
    }
}

impl MassProperties for Ellipsoid {
    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let v = self.compute_volume();
        let a2 = v * self.radii[0] * self.radii[0];
        let b2 = v * self.radii[1] * self.radii[1];
        let c2 = v * self.radii[2] * self.radii[2];
        Matrix3s::from_diagonal(&Vec3s::new(
            0.2 * (b2 + c2),
            0.2 * (a2 + c2),
            0.2 * (a2 + b2),
        ))
    }

    fn compute_volume(&self) -> f64 {
        4.0 * PI * self.radii[0] * self.radii[1] * self.radii[2] / 3.0
    }
}

impl MassProperties for Capsule {
    fn compute_volume(&self) -> f64 {
        PI * self.radius * self.radius * ((self.half_length * 2.0) + self.radius * 4.0 / 3.0)
    }

    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let (r, hl) = (self.radius, self.half_length);
        let v_cyl = r * r * (hl * 2.0) * PI;
        let v_sph = r * r * r * PI * 4.0 / 3.0;
        let h2 = hl * hl;
        let r2 = r * r;
        let ix = v_cyl * (h2 / 3. + r2 / 4.) + v_sph * (0.4 * r2 + h2 + 0.75 * r * hl);
        let iz = (0.5 * v_cyl + 0.4 * v_sph) * r * r;
        Matrix3s::from_diagonal(&Vec3s::new(ix, ix, iz))
    }
}

impl MassProperties for Cone {
    fn compute_volume(&self) -> f64 {
        PI * self.radius * self.radius * (self.half_length * 2.0) / 3.0
    }

    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let (r, hl) = (self.radius, self.half_length);
        let v = self.compute_volume();
        let ix = v * (0.4 * hl * hl + 3.0 * r * r / 20.0);
        let iz = 0.3 * v * r * r;
        Matrix3s::from_diagonal(&Vec3s::new(ix, ix, iz))
    }

    fn compute_com(&self) -> Vec3s {
        Vec3s::new(0.0, 0.0, -0.5 * self.half_length)
    }
}

impl MassProperties for Cylinder {
    fn compute_volume(&self) -> f64 {
        PI * self.radius * self.radius * (self.half_length * 2.0)
    }

    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let (r, hl) = (self.radius, self.half_length);
        let v = self.compute_volume();
        let ix = v * (r * r / 4.0 + hl * hl / 3.0);
        let iz = v * r * r / 2.0;
        Matrix3s::from_diagonal(&Vec3s::new(ix, ix, iz))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-15;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= TOL
    }

    fn pose() -> Transform3s {
        let r = Matrix3s::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        Transform3s::new(r, Vec3s::new(1.0, 2.0, 3.0))
    }

    #[test]
    fn halfspace_signed_distance_includes_swept_sphere() {
        let mut h = Halfspace::new(Vec3s::z(), 1.0);
        h.base.set_swept_sphere_radius(0.25).unwrap();
        assert!(close(h.signed_distance(&Vec3s::new(5.0, 0.0, 2.0)), 0.75));
        assert!(close(h.signed_distance(&Vec3s::new(0.0, 0.0, 0.0)), -1.25));
        assert!(close(h.distance(&Vec3s::zeros()), 1.25));
    }

    #[test]
    fn plane_signed_distance_sign_follows_the_normal_side() {
        let mut p = Plane::new(Vec3s::z(), 1.0);
        p.base.set_swept_sphere_radius(0.25).unwrap();
        for (z, want) in [(2.0, 0.75), (0.0, -0.75), (1.1, -0.15), (0.9, -0.15)] {
            let q = Vec3s::new(0.0, 0.0, z);
            assert!(close(p.signed_distance(&q), want), "z {z}");
            assert!(close(p.distance(&q), want.abs()), "z {z}");
        }
    }

    #[test]
    fn transformed_halfspace_and_plane() {
        let tf = pose();
        let mut h = Halfspace::new(Vec3s::x(), 0.5);
        h.base.set_swept_sphere_radius(0.1).unwrap();
        let ht = h.transform(&tf);
        assert_eq!(ht.n, Vec3s::y());
        assert!(close(ht.d, 2.5));
        assert_eq!(ht.base, h.base);

        let mut p = Plane::new(Vec3s::x(), 0.5);
        p.base.set_swept_sphere_radius(0.1).unwrap();
        let pt = p.transform(&tf);
        assert_eq!((pt.n, pt.d, pt.base), (ht.n, ht.d, p.base));
        let [h0, h1] = p.transform_to_halfspaces(&tf);
        assert_eq!((h0.n, h0.d, h0.base), (ht.n, ht.d, p.base));
        assert_eq!((h1.n, h1.d, h1.base), (-ht.n, -ht.d, p.base));
    }

    #[test]
    fn constructors_store_half_lengths() {
        assert_eq!(Box::new(1.0, 2.0, 3.0).half_side, Vec3s::new(0.5, 1.0, 1.5));
        assert_eq!(Capsule::new(0.1, 2.0).half_length, 1.0);
        assert_eq!(Cone::new(0.1, 3.0).half_length, 1.5);
        assert_eq!(
            Cylinder::new(0.4, 1.0),
            Cylinder {
                base: ShapeBase::default(),
                radius: 0.4,
                half_length: 0.5
            }
        );
        assert_eq!(
            Ellipsoid::new(1.0, 2.0, 3.0).radii,
            Vec3s::new(1.0, 2.0, 3.0)
        );
        assert_eq!(Sphere::new(0.3).radius, 0.3);
    }
}
