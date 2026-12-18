//! Collision shapes, their mass properties, and distance and collision queries between two
//! posed shapes, ported from rucoal, a Rust port of coal.
//!
//! Shapes and poses store f32 like the rest of raum; every computation widens them to f64 and
//! runs rucoal's f64 kernel (closed forms, else GJK and EPA, for the queries), then rounds the
//! result to f32 once.
//! Lengths are in meters, mass properties assume unit density.

mod kernel;

use std::sync::Arc;

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

use crate::core::{Error, Result, Transform};
use kernel::collision_data::{CollisionRequest, DistanceRequest};
use kernel::math::{Transform3s, Triangle, Vec3s};
use kernel::narrowphase::distance::{AnyShapeRef, shape_shape_distance};
use kernel::narrowphase::gjk_solver::{GjkSolver, ShapeDistance};
use kernel::shape::{self as k, MassProperties};

/// A collision shape in its own frame.
///
/// Build shapes with the checked constructors ([`Shape::sphere`], ...), which reject negative
/// or non-finite sizes. Round shapes (capsule, cone, cylinder) lie along z, centered at the
/// origin; the cone's apex is at `+length / 2`.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    /// A sphere centered at the origin.
    Sphere {
        /// The radius in meters.
        radius: f32,
    },
    /// An axis-aligned box centered at the origin.
    Box {
        /// The side lengths along x, y and z in meters.
        size: Vector3<f32>,
    },
    /// An axis-aligned ellipsoid centered at the origin.
    Ellipsoid {
        /// The radii along x, y and z in meters.
        radii: Vector3<f32>,
    },
    /// A capsule: the points within `radius` of the segment of `length` along z.
    Capsule {
        /// The radius in meters.
        radius: f32,
        /// The length of the segment in meters (without the caps).
        length: f32,
    },
    /// A cone along z with its base at `-length / 2` and its apex at `+length / 2`.
    Cone {
        /// The base radius in meters.
        radius: f32,
        /// The height in meters.
        length: f32,
    },
    /// A cylinder along z.
    Cylinder {
        /// The radius in meters.
        radius: f32,
        /// The height in meters.
        length: f32,
    },
    /// A triangle; it has no volume.
    Triangle {
        /// The vertices in meters.
        vertices: [Vector3<f32>; 3],
    },
    /// The plane `normal . x = offset`; it has no volume.
    Plane {
        /// The unit normal.
        normal: Vector3<f32>,
        /// The offset along the normal in meters.
        offset: f32,
    },
    /// The half-space `normal . x <= offset`; it is unbounded and has no finite volume.
    Halfspace {
        /// The unit normal, pointing out of the half-space.
        normal: Vector3<f32>,
        /// The offset along the normal in meters.
        offset: f32,
    },
    /// A convex polytope, shared between clones.
    Convex(Arc<Convex>),
}

/// `values` as an error unless all are finite and at least zero.
fn sizes(what: &str, values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite() && *v >= 0.0) {
        Ok(())
    } else {
        Err(Error::Value(format!(
            "{what} must be finite and non-negative, got {values:?}"
        )))
    }
}

/// `points` as an error unless every coordinate is finite.
fn finite(what: &str, points: &[Vector3<f32>]) -> Result<()> {
    if points.iter().flatten().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::Value(format!("{what} must be finite")))
    }
}

/// The unit normal and the offset scaled with it, computed in f64 as coal does.
fn unit_plane(normal: Vector3<f32>, offset: f32) -> Result<(Vector3<f32>, f32)> {
    finite("the normal and offset", &[normal, Vector3::repeat(offset)])?;
    let n = normal.cast::<f64>();
    let l = n.norm();
    if l <= 0.0 {
        return Err(Error::Value("the normal must not be zero".into()));
    }
    Ok((to_f32(&(n / l)), narrow(f64::from(offset) / l)))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "results round to f32 storage once"
)]
fn narrow(v: f64) -> f32 {
    v as f32
}

fn to_f32(v: &Vec3s) -> Vector3<f32> {
    v.map(narrow)
}

fn widen(v: &Vector3<f32>) -> Vec3s {
    v.cast::<f64>()
}

impl Shape {
    /// A sphere of `radius`.
    ///
    /// # Errors
    /// [`Error::Value`] if `radius` is negative or not finite.
    pub fn sphere(radius: f32) -> Result<Self> {
        sizes("radius", &[radius])?;
        Ok(Self::Sphere { radius })
    }

    /// A box with side lengths `size`.
    ///
    /// # Errors
    /// [`Error::Value`] if a side is negative or not finite.
    pub fn cuboid(size: Vector3<f32>) -> Result<Self> {
        sizes("size", size.as_slice())?;
        Ok(Self::Box { size })
    }

    /// An ellipsoid with `radii`.
    ///
    /// # Errors
    /// [`Error::Value`] if a radius is negative or not finite.
    pub fn ellipsoid(radii: Vector3<f32>) -> Result<Self> {
        sizes("radii", radii.as_slice())?;
        Ok(Self::Ellipsoid { radii })
    }

    /// A capsule of `radius` around a segment of `length`.
    ///
    /// # Errors
    /// [`Error::Value`] if `radius` or `length` is negative or not finite.
    pub fn capsule(radius: f32, length: f32) -> Result<Self> {
        sizes("radius and length", &[radius, length])?;
        Ok(Self::Capsule { radius, length })
    }

    /// A cone of base `radius` and height `length`.
    ///
    /// # Errors
    /// [`Error::Value`] if `radius` or `length` is negative or not finite.
    pub fn cone(radius: f32, length: f32) -> Result<Self> {
        sizes("radius and length", &[radius, length])?;
        Ok(Self::Cone { radius, length })
    }

    /// A cylinder of `radius` and height `length`.
    ///
    /// # Errors
    /// [`Error::Value`] if `radius` or `length` is negative or not finite.
    pub fn cylinder(radius: f32, length: f32) -> Result<Self> {
        sizes("radius and length", &[radius, length])?;
        Ok(Self::Cylinder { radius, length })
    }

    /// A triangle with `vertices`.
    ///
    /// # Errors
    /// [`Error::Value`] if a coordinate is not finite.
    pub fn triangle(vertices: [Vector3<f32>; 3]) -> Result<Self> {
        finite("the vertices", &vertices)?;
        Ok(Self::Triangle { vertices })
    }

    /// The plane `normal . x = offset`, normalized.
    ///
    /// # Errors
    /// [`Error::Value`] if the normal is zero or a value is not finite (coal falls back to the
    /// x axis for a zero normal).
    pub fn plane(normal: Vector3<f32>, offset: f32) -> Result<Self> {
        let (normal, offset) = unit_plane(normal, offset)?;
        Ok(Self::Plane { normal, offset })
    }

    /// The half-space `normal . x <= offset`, normalized.
    ///
    /// # Errors
    /// As [`Shape::plane`].
    pub fn halfspace(normal: Vector3<f32>, offset: f32) -> Result<Self> {
        let (normal, offset) = unit_plane(normal, offset)?;
        Ok(Self::Halfspace { normal, offset })
    }

    /// Runs `f` on the f64 kernel shape, as mass properties and as the shape the queries
    /// work on.
    fn kernel<T>(&self, f: impl FnOnce(&dyn MassProperties, AnyShapeRef<'_>) -> T) -> T {
        macro_rules! bounded {
            ($shape:expr) => {{
                let s = $shape;
                f(&s, (&s).into())
            }};
        }
        let w = f64::from;
        match self {
            Self::Sphere { radius } => bounded!(k::Sphere::new(w(*radius))),
            Self::Box { size } => bounded!(k::Box::new(w(size.x), w(size.y), w(size.z))),
            Self::Ellipsoid { radii } => {
                bounded!(k::Ellipsoid::new(w(radii.x), w(radii.y), w(radii.z)))
            }
            Self::Capsule { radius, length } => bounded!(k::Capsule::new(w(*radius), w(*length))),
            Self::Cone { radius, length } => bounded!(k::Cone::new(w(*radius), w(*length))),
            Self::Cylinder { radius, length } => {
                bounded!(k::Cylinder::new(w(*radius), w(*length)))
            }
            Self::Triangle { vertices } => {
                let [v0, v1, v2] = vertices.map(|v| widen(&v));
                bounded!(k::TriangleP::new(v0, v1, v2))
            }
            Self::Plane { normal, offset } => bounded!(k::Plane::new(widen(normal), w(*offset))),
            Self::Halfspace { normal, offset } => {
                bounded!(k::Halfspace::new(widen(normal), w(*offset)))
            }
            Self::Convex(c) => f(&c.0, (&c.0.base).into()),
        }
    }

    /// Runs `f` on the f64 kernel shape.
    fn mass<T>(&self, f: impl FnOnce(&dyn MassProperties) -> T) -> T {
        self.kernel(|m, _| f(m))
    }

    /// The volume in cubic meters: 0 for triangles, planes, half-spaces and hulls built
    /// without triangles.
    #[must_use]
    pub fn volume(&self) -> f32 {
        narrow(self.mass(|m| m.compute_volume()))
    }

    /// The center of mass for unit density, zero for shapes without volume.
    #[must_use]
    pub fn center_of_mass(&self) -> Vector3<f32> {
        to_f32(&self.mass(|m| m.compute_com()))
    }

    /// The inertia matrix about the origin for unit density; NaN for triangles, planes and
    /// half-spaces, zero for hulls built without triangles, as coal.
    #[must_use]
    pub fn inertia(&self) -> Matrix3<f32> {
        self.mass(|m| m.compute_moment_of_inertia()).map(narrow)
    }

    /// The inertia matrix about the center of mass for unit density, NaN and zero as
    /// [`Shape::inertia`].
    #[must_use]
    pub fn central_inertia(&self) -> Matrix3<f32> {
        self.mass(|m| m.compute_moment_of_inertia_related_to_com())
            .map(narrow)
    }
}

/// A convex polytope with its face planes and the neighbors of each vertex.
#[derive(Debug, Clone, PartialEq)]
pub struct Convex(kernel::convex::Convex);

impl Convex {
    /// The convex hull of `points`, as coal's `ConvexBase::convexHull`.
    ///
    /// Only the corners of the hull become vertices; coplanar faces merge as in Qhull. With
    /// `keep_triangles` the hull keeps its triangulated faces and has a volume and inertia;
    /// without, it only has its vertices and face planes, as in coal, and reports zero volume.
    ///
    /// # Errors
    /// [`Error::Value`] for a non-finite point, fewer than 4 points, points that span no
    /// volume, and a vertex with 255 or more neighbors.
    pub fn hull(points: &[Vector3<f32>], keep_triangles: bool) -> Result<Self> {
        finite("the points", points)?;
        let points: Vec<Vec3s> = points.iter().map(widen).collect();
        kernel::convex::ConvexBase::convex_hull(&points, keep_triangles, None).map(Self)
    }

    /// The polytope with `vertices` and the triangles `triangles`, each listing its vertex
    /// indices counter-clockwise seen from outside, as coal's `Convex`. The faces are not
    /// checked for convexity.
    ///
    /// # Errors
    /// [`Error::Value`] for a non-finite vertex, a triangle index past the vertices, and a
    /// vertex with 255 or more neighbors.
    pub fn from_triangles(vertices: &[Vector3<f32>], triangles: &[[u32; 3]]) -> Result<Self> {
        finite("the vertices", vertices)?;
        let vertices = Arc::new(vertices.iter().map(widen).collect());
        let triangles = Arc::new(
            triangles
                .iter()
                .map(|t| Triangle::new(t[0] as usize, t[1] as usize, t[2] as usize))
                .collect(),
        );
        kernel::convex::Convex::new(vertices, triangles).map(Self)
    }

    /// The vertices in meters.
    #[must_use]
    pub fn vertices(&self) -> Vec<Vector3<f32>> {
        self.0
            .base
            .points
            .as_deref()
            .map_or_else(Vec::new, |p| p.iter().map(to_f32).collect())
    }

    /// The triangles as vertex indices, counter-clockwise seen from outside; `None` for a hull
    /// built without `keep_triangles`.
    #[must_use]
    pub fn triangles(&self) -> Option<Vec<[u32; 3]>> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "vertex counts are checked to fit u32 when the polytope is built"
        )]
        let index = |t: &Triangle| [t[0] as u32, t[1] as u32, t[2] as u32];
        self.0
            .polygons
            .as_deref()
            .map(|t| t.iter().map(index).collect())
    }

    /// The outward unit normals and offsets of the face planes, `normal . x + offset = 0`.
    #[must_use]
    pub fn planes(&self) -> (Vec<Vector3<f32>>, Vec<f32>) {
        let base = &self.0.base;
        let normals = base.normals.as_deref().map_or(&[][..], Vec::as_slice);
        let offsets = base.offsets.as_deref().map_or(&[][..], Vec::as_slice);
        (
            normals.iter().map(to_f32).collect(),
            offsets.iter().copied().map(narrow).collect(),
        )
    }
}

impl From<Convex> for Shape {
    fn from(c: Convex) -> Self {
        Self::Convex(Arc::new(c))
    }
}

/// The distance between two posed shapes, in the world frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Distance {
    /// The signed distance in meters: negative when the shapes overlap, then minus the
    /// penetration depth.
    pub distance: f32,
    /// The nearest points on the first and the second shape; when the shapes overlap, the
    /// points of deepest penetration.
    pub points: [Vector3<f32>; 2],
    /// The unit normal pointing from the first to the second shape.
    pub normal: Vector3<f32>,
}

/// The number of pose pairs: `poses_a[i]` pairs with `poses_b[i]`, and a single pose pairs
/// with every pose on the other side.
fn pairs(n_a: usize, n_b: usize) -> Result<usize> {
    match (n_a, n_b) {
        (1, n) | (n, 1) => Ok(n),
        (a, b) if a == b => Ok(a),
        (a, b) => Err(Error::Shape(format!(
            "{a} and {b} poses do not pair up; pass as many of each, or one on either side"
        ))),
    }
}

/// Runs `query` on every pose pair of the kernel forms of `a` and `b` in parallel, with one
/// solver per worker.
fn pose_pairs<T: Send>(
    a: &Shape,
    poses_a: &[Transform],
    b: &Shape,
    poses_b: &[Transform],
    solver: impl Fn() -> GjkSolver + Sync,
    query: impl Fn(
        &mut GjkSolver,
        AnyShapeRef<'_>,
        &Transform3s,
        AnyShapeRef<'_>,
        &Transform3s,
    ) -> Result<T>
    + Sync,
) -> Result<Vec<T>> {
    let n = pairs(poses_a.len(), poses_b.len())?;
    let pose = |poses: &[Transform], i: usize| {
        Transform3s::from_pose(&poses[if poses.len() == 1 { 0 } else { i }])
    };
    a.kernel(|_, ka| {
        b.kernel(|_, kb| {
            (0..n)
                .into_par_iter()
                .map_init(&solver, |s, i| {
                    query(s, ka, &pose(poses_a, i), kb, &pose(poses_b, i))
                })
                .collect()
        })
    })
}

/// Whether EPA found no penetration depth, which happens when the Minkowski difference of the
/// pair is flat, as for a capsule lying across a triangle in its plane.
fn epa_failed(d: &ShapeDistance) -> bool {
    d.distance <= -f64::MAX && d.normal.iter().any(|v| v.is_nan())
}

/// The signed distance between shape `a` at each of `poses_a` and shape `b` at each of
/// `poses_b`, with the nearest points and the normal, as coal's `distance` with a default
/// `DistanceRequest`: in closed form for the pairs coal has one for (spheres, capsules, planes
/// and half-spaces with anything, sphere with box, cylinder or triangle), else GJK, then EPA
/// for the penetration depth of overlapping shapes, precise to 1e-6 m. Poses pair up as in
/// [`collide`].
///
/// raum departs from coal where coal's answer is wrong or empty: a sphere whose center is
/// inside a cylinder leaves through the nearest of the side and the discs (coal always takes
/// the side), and concentric spheres, a sphere center on a capsule axis or a triangle, and
/// capsules whose segments meet get a unit normal across the contact (coal's is zero or
/// arbitrary). Two triangles get coal's upper bound of their penetration depth.
///
/// # Errors
/// [`Error::Shape`] if the pose counts do not pair up. [`Error::Value`] if a pair overlaps
/// without a finite penetration depth, as two crossing planes or half-spaces do, or EPA finds
/// none, as for a capsule lying across a triangle in its plane.
pub fn distance(
    a: &Shape,
    poses_a: &[Transform],
    b: &Shape,
    poses_b: &[Transform],
) -> Result<Vec<Distance>> {
    let request = DistanceRequest::default();
    pose_pairs(
        a,
        poses_a,
        b,
        poses_b,
        || GjkSolver::from_distance_request(&request),
        |solver, ka, tfa, kb, tfb| {
            let d = shape_shape_distance(ka, tfa, kb, tfb, solver, request.enable_signed_distance)?;
            let out = Distance {
                distance: narrow(d.distance),
                points: [to_f32(&d.p1), to_f32(&d.p2)],
                normal: to_f32(&d.normal),
            };
            let finite = out
                .points
                .iter()
                .chain([&out.normal])
                .flatten()
                .all(|v| v.is_finite());
            if out.distance.is_finite() && finite {
                Ok(out)
            } else {
                Err(Error::Value(
                    "the shapes overlap without a finite penetration depth (crossing planes or \
                     half-spaces) or one EPA can compute (a flat Minkowski difference)"
                        .into(),
                ))
            }
        },
    )
}

/// Whether shape `a` at each of `poses_a` collides with shape `b` at each of `poses_b`, as
/// coal's `collide` with `security_margin` and `distance_upper_bound` set to
/// `security_margin`: the shapes collide when their distance is at most `security_margin`
/// meters (negative to require that much penetration). The closed forms of [`distance`] apply;
/// otherwise GJK stops as soon as it separates the shapes by more than the margin and EPA runs
/// only for a negative margin, so this is faster than [`distance`].
///
/// `poses_a[i]` pairs with `poses_b[i]`; a single pose on either side pairs with every pose on
/// the other.
///
/// # Errors
/// [`Error::Shape`] if the pose counts do not pair up. [`Error::Value`] for a non-finite
/// `security_margin`, or a negative one where EPA finds no penetration depth (see
/// [`distance`]).
pub fn collide(
    a: &Shape,
    poses_a: &[Transform],
    b: &Shape,
    poses_b: &[Transform],
    security_margin: f32,
) -> Result<Vec<bool>> {
    if !security_margin.is_finite() {
        return Err(Error::Value(format!(
            "the security margin must be finite, got {security_margin}"
        )));
    }
    let request = CollisionRequest {
        security_margin: f64::from(security_margin),
        distance_upper_bound: f64::from(security_margin),
        ..CollisionRequest::default()
    };
    // As coal's shape-shape collision without contacts: EPA runs only to check a negative
    // margin against the penetration depth.
    let penetration = request.security_margin < 0.0;
    pose_pairs(
        a,
        poses_a,
        b,
        poses_b,
        || GjkSolver::from_collision_request(&request),
        |solver, ka, tfa, kb, tfb| {
            let d = shape_shape_distance(ka, tfa, kb, tfb, solver, penetration)?;
            if penetration && epa_failed(&d) {
                return Err(Error::Value(
                    "EPA found no penetration depth to check the negative security margin \
                     against (a flat Minkowski difference)"
                        .into(),
                ));
            }
            Ok(d.distance - request.security_margin <= request.query.collision_distance_threshold)
        },
    )
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector3;

    use super::*;

    #[test]
    fn checked_constructors_reject_bad_sizes() {
        assert!(Shape::sphere(-0.1).is_err());
        assert!(Shape::sphere(f32::NAN).is_err());
        assert!(Shape::capsule(0.1, f32::INFINITY).is_err());
        assert!(Shape::cuboid(Vector3::new(1.0, -1.0, 1.0)).is_err());
        assert!(Shape::plane(Vector3::zeros(), 1.0).is_err());
        assert!(
            Shape::triangle([
                Vector3::zeros(),
                Vector3::x(),
                Vector3::new(f32::NAN, 0.0, 0.0)
            ])
            .is_err()
        );
        assert_eq!(Shape::sphere(0.0).unwrap().volume(), 0.0);
    }

    #[test]
    fn plane_is_normalized_in_f64() {
        let Shape::Plane { normal, offset } =
            Shape::plane(Vector3::new(0.0, 3.0, 4.0), 10.0).unwrap()
        else {
            unreachable!()
        };
        assert_eq!(normal, Vector3::new(0.0, 0.6, 0.8));
        assert_eq!(offset, 2.0);
    }

    #[test]
    fn mass_properties_round_the_f64_kernel_once() {
        // 0.375 and 0.625 are exact in f32, so the f64 kernel sees the same values as coal.
        let s = Shape::cone(0.375, 0.625).unwrap();
        let kernel = k::Cone::new(0.375, 0.625);
        assert_eq!(s.volume(), narrow(kernel.compute_volume()));
        assert_eq!(s.center_of_mass(), to_f32(&kernel.compute_com()));
        let want = kernel.compute_moment_of_inertia_related_to_com();
        assert_eq!(s.central_inertia(), want.map(narrow));
        assert!(
            Shape::halfspace(Vector3::z(), 0.0)
                .unwrap()
                .inertia()
                .iter()
                .all(|v| v.is_nan())
        );
    }

    #[test]
    fn convex_hull_and_triangles() {
        let cube: Vec<Vector3<f32>> = (0..8_u8)
            .map(|i| Vector3::new(f32::from(i & 1), f32::from((i >> 1) & 1), f32::from(i >> 2)))
            .chain([Vector3::new(0.5, 0.5, 0.5)])
            .collect();
        let hull = Convex::hull(&cube, true).unwrap();
        assert_eq!(hull.vertices().len(), 8);
        assert_eq!(hull.triangles().map(|t| t.len()), Some(12));
        assert_eq!(hull.planes().0.len(), 12);
        let shape = Shape::from(hull.clone());
        assert!((shape.volume() - 1.0).abs() < 1e-6);
        assert!((shape.center_of_mass() - Vector3::repeat(0.5)).amax() < 1e-6);

        let bare = Convex::hull(&cube, false).unwrap();
        assert_eq!(bare.triangles(), None);
        assert_eq!(bare.planes().0.len(), 6);
        assert_eq!(Shape::from(bare).volume(), 0.0);

        let rebuilt = Convex::from_triangles(&hull.vertices(), &hull.triangles().unwrap()).unwrap();
        assert_eq!(Shape::from(rebuilt).volume(), shape.volume());

        assert!(Convex::hull(&cube[..3], true).is_err());
        assert!(Convex::hull(&[Vector3::zeros(); 5], true).is_err());
        assert!(Convex::hull(&[Vector3::new(f32::NAN, 0.0, 0.0); 5], true).is_err());
        assert!(Convex::from_triangles(&cube, &[[0, 1, 9]]).is_err());
    }

    fn at(x: f32) -> Transform {
        Transform::translation(x, 0.0, 0.0)
    }

    #[test]
    fn sphere_distance_is_exact() {
        let s = Shape::sphere(0.5).unwrap();
        let d = distance(&s, &[at(0.0)], &s, &[at(3.0)]).unwrap();
        assert_eq!(
            d,
            [Distance {
                distance: 2.0,
                points: [Vector3::new(0.5, 0.0, 0.0), Vector3::new(2.5, 0.0, 0.0)],
                normal: Vector3::x(),
            }]
        );
    }

    fn assert_close(got: &Distance, want: &Distance) {
        let diff = (got.distance - want.distance)
            .abs()
            .max((got.points[0] - want.points[0]).amax())
            .max((got.points[1] - want.points[1]).amax())
            .max((got.normal - want.normal).amax());
        assert!(diff <= 1e-6, "got {got:?}, want {want:?}");
    }

    #[test]
    fn concentric_spheres_and_meeting_capsules_have_a_normal() {
        let s = Shape::sphere(0.5).unwrap();
        let d = distance(&s, &[at(1.0)], &s, &[at(1.0)]).unwrap()[0];
        assert_close(
            &d,
            &Distance {
                distance: -1.0,
                points: [Vector3::new(1.5, 0.0, 0.0), Vector3::new(0.5, 0.0, 0.0)],
                normal: Vector3::x(),
            },
        );
        assert_eq!(
            collide(&s, &[at(1.0)], &s, &[at(1.0)], -0.75).unwrap(),
            [true]
        );

        // Crossing segments separate across both: along x cross y.
        let c = Shape::capsule(0.25, 2.0).unwrap();
        let along_x = Transform::from_parts(
            nalgebra::Translation3::identity(),
            nalgebra::UnitQuaternion::from_axis_angle(
                &Vector3::y_axis(),
                std::f32::consts::FRAC_PI_2,
            ),
        );
        let along_y = Transform::from_parts(
            nalgebra::Translation3::identity(),
            nalgebra::UnitQuaternion::from_axis_angle(
                &Vector3::x_axis(),
                std::f32::consts::FRAC_PI_2,
            ),
        );
        let d = distance(&c, &[along_x], &c, &[along_y]).unwrap()[0];
        assert!((d.distance + 0.5).abs() <= 1e-6, "{d:?}");
        assert!((d.normal.z.abs() - 1.0).abs() <= 1e-6, "{d:?}");
        assert!(((d.points[1] - d.points[0]).dot(&d.normal) - d.distance).abs() <= 1e-6);

        // Collinear overlapping segments: any normal across the axis.
        let d = distance(
            &c,
            &[Transform::identity()],
            &c,
            &[Transform::translation(0.0, 0.0, 0.5)],
        )
        .unwrap()[0];
        assert!((d.distance + 0.5).abs() <= 1e-6, "{d:?}");
        assert!(
            d.normal.z.abs() <= 1e-6 && (d.normal.norm() - 1.0).abs() <= 1e-6,
            "{d:?}"
        );
    }

    #[test]
    fn flat_minkowski_differences_raise() {
        // A capsule lying across a triangle in its plane: EPA has no volume to expand.
        let t = Shape::triangle([
            Vector3::new(-1.0, -1.0, 0.0),
            Vector3::new(1.0, -1.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
        ])
        .unwrap();
        let c = Shape::capsule(0.1, 1.0).unwrap();
        let id = [Transform::identity()];
        let along_x = [Transform::from_parts(
            nalgebra::Translation3::identity(),
            nalgebra::UnitQuaternion::from_axis_angle(
                &Vector3::y_axis(),
                std::f32::consts::FRAC_PI_2,
            ),
        )];
        assert!(matches!(
            distance(&t, &id, &c, &along_x),
            Err(Error::Value(_))
        ));
        assert!(matches!(
            collide(&t, &id, &c, &along_x, -0.01),
            Err(Error::Value(_))
        ));
        assert_eq!(collide(&t, &id, &c, &along_x, 0.0).unwrap(), [true]);
    }

    #[test]
    fn sphere_inside_a_cylinder_leaves_through_the_nearest_disc() {
        // Center 0.1 below the top disc and 0.4 from the side: coal answers -0.5 - 0.4.
        let s = Shape::sphere(0.5).unwrap();
        let cyl = Shape::cylinder(0.4, 2.0).unwrap();
        let center = Transform::translation(0.0, 0.0, 0.9);
        let d = distance(&s, &[center], &cyl, &[Transform::identity()]).unwrap()[0];
        assert_close(
            &d,
            &Distance {
                distance: -0.6,
                points: [Vector3::new(0.0, 0.0, 0.4), Vector3::new(0.0, 0.0, 1.0)],
                normal: -Vector3::z(),
            },
        );
        let d = distance(&cyl, &[Transform::identity()], &s, &[center]).unwrap()[0];
        assert!((d.distance + 0.6).abs() <= 1e-6 && (d.normal - Vector3::z()).amax() <= 1e-6);
    }

    #[test]
    fn planes_and_halfspaces() {
        let b = Shape::cuboid(Vector3::repeat(1.0)).unwrap();
        let floor = Shape::halfspace(Vector3::z(), 0.0).unwrap();
        let plane = Shape::plane(Vector3::z(), 0.0).unwrap();
        let up = |z: f32| Transform::translation(0.0, 0.0, z);
        let id = [Transform::identity()];
        let got = |s: &Shape, z: f32| distance(s, &id, &b, &[up(z)]).unwrap()[0].distance;
        assert!((got(&floor, 2.0) - 1.5).abs() <= 1e-6);
        assert!((got(&floor, -2.0) + 2.5).abs() <= 1e-6);
        assert!((got(&plane, -2.0) - 1.5).abs() <= 1e-6);
        // The plane leaves the box through the nearer face.
        assert!((got(&plane, 0.25) + 0.25).abs() <= 1e-6);
        assert_eq!(
            collide(&floor, &id, &b, &[up(0.25), up(-0.25)], -0.5).unwrap(),
            [false, true]
        );
        assert_eq!(
            collide(&b, &[up(0.75), up(0.25)], &plane, &id, 0.0).unwrap(),
            [false, true]
        );

        // Parallel planes have a distance; crossing ones only collide.
        let wall = Shape::plane(Vector3::x(), 0.0).unwrap();
        assert!(
            (distance(&plane, &id, &plane, &[up(3.0)]).unwrap()[0].distance - 3.0).abs() <= 1e-6
        );
        assert!(matches!(
            distance(&plane, &id, &wall, &id),
            Err(Error::Value(_))
        ));
        assert!(matches!(
            distance(&floor, &id, &floor, &[up(1.0)]),
            Err(Error::Value(_))
        ));
        assert_eq!(collide(&plane, &id, &wall, &id, 0.0).unwrap(), [true]);
        assert_eq!(
            collide(&floor, &id, &floor, &[up(1.0)], -1.0).unwrap(),
            [true]
        );
    }

    #[test]
    fn triangle_distance() {
        let t = Shape::triangle([Vector3::zeros(), Vector3::x(), Vector3::y()]).unwrap();
        let s = Shape::sphere(0.5).unwrap();
        let above = Transform::translation(0.25, 0.25, 1.0);
        for (d, sign) in [
            distance(&t, &[Transform::identity()], &s, &[above]).unwrap()[0],
            distance(&s, &[above], &t, &[Transform::identity()]).unwrap()[0],
        ]
        .into_iter()
        .zip([1.0_f32, -1.0])
        {
            assert!((d.distance - 0.5).abs() <= 1e-6, "{d:?}");
            assert!((d.normal - sign * Vector3::z()).amax() <= 1e-6, "{d:?}");
        }
    }

    #[test]
    fn box_penetration_and_pose_pairs() {
        let b = Shape::cuboid(Vector3::repeat(1.0)).unwrap();
        let d = distance(&b, &[at(0.0)], &b, &[at(0.75), at(2.0), at(-3.0)]).unwrap();
        let got: Vec<f32> = d.iter().map(|d| d.distance).collect();
        for (g, want) in got.iter().zip([-0.25, 1.0, 2.0]) {
            assert!((g - want).abs() <= 1e-6, "{got:?}");
        }
        assert!((d[0].normal - Vector3::x()).amax() <= 1e-6);
        assert!((d[2].normal + Vector3::x()).amax() <= 1e-6);
        let swapped = distance(&b, &[at(0.75), at(2.0), at(-3.0)], &b, &[at(0.0)]).unwrap();
        assert!((swapped[1].distance - 1.0).abs() <= 1e-6);
        assert!(matches!(
            distance(&b, &[at(0.0); 2], &b, &[at(1.0); 3]),
            Err(Error::Shape(_))
        ));
        assert_eq!(distance(&b, &[], &b, &[at(1.0)]).unwrap(), []);
    }

    #[test]
    fn collide_honors_the_security_margin() {
        let b = Shape::cuboid(Vector3::repeat(1.0)).unwrap();
        let gap = [at(0.0)];
        let poses = [at(1.125), at(0.75)];
        assert_eq!(collide(&b, &gap, &b, &poses, 0.0).unwrap(), [false, true]);
        assert_eq!(collide(&b, &gap, &b, &poses, 0.25).unwrap(), [true, true]);
        assert_eq!(
            collide(&b, &gap, &b, &poses, -0.125).unwrap(),
            [false, true]
        );
        assert_eq!(
            collide(&b, &gap, &b, &poses, -0.375).unwrap(),
            [false, false]
        );
        assert!(collide(&b, &gap, &b, &poses, f32::NAN).is_err());
    }
}
