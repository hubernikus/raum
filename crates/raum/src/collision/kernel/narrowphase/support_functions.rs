// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/narrowphase/support_functions.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal include/coal/narrowphase/support_functions.h and src/narrowphase/support_functions.cpp.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! Support functions of shapes for GJK and EPA.
//!
//! A support function returns a point of a shape that is furthest along a direction,
//! expressed in the local frame of the shape.

use std::sync::OnceLock;

use crate::collision::kernel::convex::ConvexBase;
use crate::collision::kernel::math::{DUMMY_PRECISION, Vec3s};
use crate::collision::kernel::shape::{Box, Capsule, Cone, Cylinder, Ellipsoid, Sphere, TriangleP};

/// Whether support points include the swept-sphere radius of the shapes.
///
/// GJK and EPA use [`SupportOptions::NoSweptSphere`] and correct their solution with the
/// radii once they have converged: the radius makes corners look strictly convex,
/// which slows their convergence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SupportOptions {
    /// Ignore the swept-sphere radius.
    #[default]
    NoSweptSphere,
    /// Add the swept-sphere radius along the direction.
    WithSweptSphere,
}

/// Temporary data of the support computation of one shape.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ShapeSupportData {
    /// Vertices of a convex already visited by the hill climbing.
    pub(crate) visited: Vec<bool>,
    /// Last support direction, used to warm-start the convex support function.
    pub(crate) last_dir: Vec3s,
}

/// A shape GJK and EPA can work on, borrowed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ShapeRef<'a> {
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
}

macro_rules! shape_ref_from {
    ($($shape:ident => $variant:ident),* $(,)?) => {$(
        impl<'a> From<&'a $shape> for ShapeRef<'a> {
            fn from(s: &'a $shape) -> Self {
                Self::$variant(s)
            }
        }
    )*};
}

shape_ref_from!(
    TriangleP => Triangle,
    Box => Box,
    Sphere => Sphere,
    Ellipsoid => Ellipsoid,
    Capsule => Capsule,
    Cone => Cone,
    Cylinder => Cylinder,
    ConvexBase => Convex,
);

impl ShapeRef<'_> {
    /// Swept-sphere radius of the shape.
    #[must_use]
    pub(crate) const fn swept_sphere_radius(&self) -> f64 {
        match self {
            Self::Triangle(s) => s.base.swept_sphere_radius(),
            Self::Box(s) => s.base.swept_sphere_radius(),
            Self::Sphere(s) => s.base.swept_sphere_radius(),
            Self::Ellipsoid(s) => s.base.swept_sphere_radius(),
            Self::Capsule(s) => s.base.swept_sphere_radius(),
            Self::Cone(s) => s.base.swept_sphere_radius(),
            Self::Cylinder(s) => s.base.swept_sphere_radius(),
            Self::Convex(s) => s.base.swept_sphere_radius(),
        }
    }
}

/// `v` normalised, or `v` itself if its norm is zero, as Eigen's `normalized`.
pub(crate) fn normalized(v: &Vec3s) -> Vec3s {
    let n = v.norm_squared();
    if n > 0.0 { v / n.sqrt() } else { *v }
}

/// True if every coefficient is within the default fuzzy precision of zero,
/// as Eigen's `isZero()`.
pub(crate) fn is_zero(v: &Vec3s) -> bool {
    v.iter().all(|x| x.abs() <= DUMMY_PRECISION)
}

/// Adds the swept-sphere radius along `dir` if `options` asks for it.
fn add_swept_sphere(options: SupportOptions, radius: f64, dir: &Vec3s, support: &mut Vec3s) {
    if options == SupportOptions::WithSweptSphere {
        *support += radius * normalized(dir);
    }
}

/// Support point of `shape` along `dir`, in the local frame of the shape.
///
/// `hint` warm-starts the search on convex polytopes and returns the vertex index found.
#[must_use]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "used by the carried-over rucoal tests; no public query needs it yet"
    )
)]
pub(crate) fn get_support(
    shape: ShapeRef<'_>,
    dir: &Vec3s,
    hint: &mut i32,
    options: SupportOptions,
) -> Vec3s {
    let mut data = ShapeSupportData::default();
    match shape {
        ShapeRef::Convex(c) => get_convex_support(c, dir, hint, &mut data, options),
        _ => get_shape_support(shape, dir, hint, &mut data, options),
    }
}

/// Support point of `shape` along `dir`; a convex polytope uses the linear search.
pub(crate) fn get_shape_support(
    shape: ShapeRef<'_>,
    dir: &Vec3s,
    hint: &mut i32,
    data: &mut ShapeSupportData,
    options: SupportOptions,
) -> Vec3s {
    match shape {
        ShapeRef::Triangle(s) => triangle_support(s, dir, options),
        ShapeRef::Box(s) => box_support(s, dir, options),
        ShapeRef::Sphere(s) => sphere_support(s, dir, options),
        ShapeRef::Ellipsoid(s) => ellipsoid_support(s, dir, options),
        ShapeRef::Capsule(s) => capsule_support(s, dir, options),
        ShapeRef::Cone(s) => cone_support(s, dir, options),
        ShapeRef::Cylinder(s) => cylinder_support(s, dir, options),
        ShapeRef::Convex(s) => convex_support_linear(s, dir, hint, data, options),
    }
}

/// Triangle support: the vertex with the largest projection on `dir`.
#[must_use]
pub(crate) fn triangle_support(
    triangle: &TriangleP,
    dir: &Vec3s,
    options: SupportOptions,
) -> Vec3s {
    let [da, db, dc] = [triangle.a, triangle.b, triangle.c].map(|v| dir.dot(&v));
    let mut support = if da > db {
        if dc > da { triangle.c } else { triangle.a }
    } else if dc > db {
        triangle.c
    } else {
        triangle.b
    };
    add_swept_sphere(
        options,
        triangle.base.swept_sphere_radius(),
        dir,
        &mut support,
    );
    support
}

/// Box support: the corner in the octant of `dir`, 0 along near-zero components.
#[must_use]
pub(crate) fn box_support(b: &Box, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    // Gives the box a preferred side in edge cases. The factor is fixed once per process
    // and option, by whether the first direction has a zero component. Without the swept
    // sphere, that direction nearly always is GJK's default guess, the x axis, hence the
    // constant; with it, it is the first half-space or plane normal, which can be any.
    // The first call on any thread wins, so tests must not depend on the swept factor.
    const INFLATE: f64 = 1.0 + 1e-10;
    static SWEPT_INFLATE: OnceLock<f64> = OnceLock::new();
    let inflate = match options {
        SupportOptions::NoSweptSphere => INFLATE,
        SupportOptions::WithSweptSphere => *SWEPT_INFLATE.get_or_init(|| {
            if dir.iter().any(|&x| x == 0.0) {
                INFLATE
            } else {
                1.0
            }
        }),
    };
    let mut support = Vec3s::zeros();
    for i in 0..3 {
        let s1 = if dir[i] > DUMMY_PRECISION {
            b.half_side[i]
        } else {
            0.0
        };
        let s2 = if dir[i] < -DUMMY_PRECISION {
            -inflate * b.half_side[i]
        } else {
            0.0
        };
        support[i] = s1 + s2;
    }
    add_swept_sphere(options, b.base.swept_sphere_radius(), dir, &mut support);
    support
}

/// Sphere support: the centre, since GJK treats a sphere as a swept point;
/// with the swept sphere, the surface point along `dir`.
#[must_use]
pub(crate) fn sphere_support(sphere: &Sphere, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    if options == SupportOptions::WithSweptSphere {
        (sphere.radius + sphere.base.swept_sphere_radius()) * normalized(dir)
    } else {
        Vec3s::zeros()
    }
}

/// Ellipsoid support: the surface point whose normal is `dir`.
#[must_use]
pub(crate) fn ellipsoid_support(
    ellipsoid: &Ellipsoid,
    dir: &Vec3s,
    options: SupportOptions,
) -> Vec3s {
    let a2 = ellipsoid.radii[0] * ellipsoid.radii[0];
    let b2 = ellipsoid.radii[1] * ellipsoid.radii[1];
    let c2 = ellipsoid.radii[2] * ellipsoid.radii[2];
    let v = Vec3s::new(a2 * dir[0], b2 * dir[1], c2 * dir[2]);
    let d = v.dot(dir).sqrt();
    let mut support = v / d;
    add_swept_sphere(
        options,
        ellipsoid.base.swept_sphere_radius(),
        dir,
        &mut support,
    );
    support
}

/// Capsule support: the end of the segment along `dir`, since GJK treats a capsule as
/// a swept segment; with the swept sphere, the surface point.
#[must_use]
pub(crate) fn capsule_support(capsule: &Capsule, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    let mut support = Vec3s::zeros();
    if dir[2] > DUMMY_PRECISION {
        support[2] = capsule.half_length;
    } else if dir[2] < -DUMMY_PRECISION {
        support[2] = -capsule.half_length;
    }
    if options == SupportOptions::WithSweptSphere {
        support += (capsule.radius + capsule.base.swept_sphere_radius()) * normalized(dir);
    }
    support
}

/// Cone support: the apex or a point of the base circle.
#[must_use]
pub(crate) fn cone_support(cone: &Cone, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    // Gives the cone a preferred side in edge cases.
    const INFLATE: f64 = 1.0 + 1e-10;
    let h = cone.half_length;
    let r = cone.radius;
    let mut support = Vec3s::zeros();
    if dir[0].abs() <= DUMMY_PRECISION && dir[1].abs() <= DUMMY_PRECISION {
        support[2] = if dir[2] > DUMMY_PRECISION {
            h
        } else {
            -INFLATE * h
        };
    } else {
        let mut zdist = dir[0] * dir[0] + dir[1] * dir[1];
        let len = zdist + dir[2] * dir[2];
        zdist = zdist.sqrt();
        let rad = r / zdist;
        let base = Vec3s::new(rad * dir[0], rad * dir[1], -h);
        support = if dir[2] <= 0.0 {
            base
        } else {
            let sin_a = r / (r * r + 4.0 * h * h).sqrt();
            if dir[2] > len.sqrt() * sin_a {
                Vec3s::new(0.0, 0.0, h)
            } else {
                base
            }
        };
    }
    add_swept_sphere(options, cone.base.swept_sphere_radius(), dir, &mut support);
    support
}

/// Cylinder support: a point of the rim of a cap, or of the side along `dir`.
#[must_use]
pub(crate) fn cylinder_support(cylinder: &Cylinder, dir: &Vec3s, options: SupportOptions) -> Vec3s {
    // Gives the cylinder a preferred side in edge cases.
    const INFLATE: f64 = 1.0 + 1e-10;
    let mut half_h = cylinder.half_length;
    let mut r = cylinder.radius;
    let mut support = Vec3s::zeros();
    let dir_is_aligned_with_z = dir[0].abs() <= DUMMY_PRECISION && dir[1].abs() <= DUMMY_PRECISION;
    if dir_is_aligned_with_z {
        half_h *= INFLATE;
    }
    if dir[2] > DUMMY_PRECISION {
        support[2] = half_h;
    } else if dir[2] < -DUMMY_PRECISION {
        support[2] = -half_h;
    } else {
        r *= INFLATE;
    }
    if !dir_is_aligned_with_z {
        let head = normalized(&Vec3s::new(dir[0], dir[1], 0.0)) * r;
        support[0] = head[0];
        support[1] = head[1];
    }
    add_swept_sphere(
        options,
        cylinder.base.swept_sphere_radius(),
        dir,
        &mut support,
    );
    support
}

/// Vertices of a convex, or none if it has no vertex storage.
fn convex_points(convex: &ConvexBase) -> &[Vec3s] {
    convex.points.as_deref().map_or(&[], Vec::as_slice)
}

/// Vertex index as a support hint.
fn hint_of(i: usize) -> i32 {
    i32::try_from(i).unwrap_or(i32::MAX)
}

/// Convex support with hill climbing over the vertex neighbours.
///
/// When the direction turned by more than about 25 degrees since the last call, the
/// search restarts from the best support warm start. Falls back to the linear search
/// if the convex has no neighbours.
pub(crate) fn convex_support_log(
    convex: &ConvexBase,
    dir: &Vec3s,
    hint: &mut i32,
    data: &mut ShapeSupportData,
    options: SupportOptions,
) -> Vec3s {
    const USE_WARM_START_THRESHOLD: f64 = 0.9;
    let Some(nn) = convex.neighbors.as_deref() else {
        return convex_support_linear(convex, dir, hint, data, options);
    };
    let dir_normalized = normalized(dir);
    let warm = &convex.support_warm_starts;
    if !is_zero(&data.last_dir)
        && !warm.points.is_empty()
        && data.last_dir.dot(&dir_normalized) < USE_WARM_START_THRESHOLD
    {
        let mut maxdot = warm.points[0].dot(dir);
        *hint = warm.indices[0];
        for (p, &i) in warm.points.iter().zip(&warm.indices).skip(1) {
            let dot = p.dot(dir);
            if dot > maxdot {
                maxdot = dot;
                *hint = i;
            }
        }
    }
    data.last_dir = dir_normalized;

    let pts = convex_points(convex);
    let num_points = convex.num_points as usize;
    let mut h = usize::try_from(*hint)
        .ok()
        .filter(|&h| h < num_points)
        .unwrap_or(0);
    let mut maxdot = pts[h].dot(dir);
    data.visited.clear();
    data.visited.resize(num_points, false);
    data.visited[h] = true;
    // When the first face is orthogonal to dir, all the dot products are equal,
    // yet the neighbours must be visited.
    let mut found = true;
    let mut loose_check = true;
    while found {
        found = false;
        for &ip in &nn[h] {
            let ip = ip as usize;
            if data.visited[ip] {
                continue;
            }
            data.visited[ip] = true;
            let dot = pts[ip].dot(dir);
            let mut better = false;
            if dot > maxdot {
                better = true;
                loose_check = false;
            } else if loose_check && {
                #[expect(
                    clippy::float_cmp,
                    reason = "exact ties keep the climb moving on flat faces"
                )]
                let tie = dot == maxdot;
                tie
            } {
                better = true;
            }
            if better {
                maxdot = dot;
                h = ip;
                found = true;
            }
        }
    }
    *hint = hint_of(h);
    let mut support = pts[h];
    add_swept_sphere(
        options,
        convex.base.swept_sphere_radius(),
        dir,
        &mut support,
    );
    support
}

/// Convex support by checking every vertex.
pub(crate) fn convex_support_linear(
    convex: &ConvexBase,
    dir: &Vec3s,
    hint: &mut i32,
    _data: &mut ShapeSupportData,
    options: SupportOptions,
) -> Vec3s {
    let pts = convex_points(convex);
    let mut h = 0;
    let mut maxdot = pts[0].dot(dir);
    for (i, p) in pts
        .iter()
        .enumerate()
        .take(convex.num_points as usize)
        .skip(1)
    {
        let dot = p.dot(dir);
        if dot > maxdot {
            maxdot = dot;
            h = i;
        }
    }
    *hint = hint_of(h);
    let mut support = pts[h];
    add_swept_sphere(
        options,
        convex.base.swept_sphere_radius(),
        dir,
        &mut support,
    );
    support
}

/// Convex support: hill climbing for large convexes with neighbours, else linear.
pub(crate) fn get_convex_support(
    convex: &ConvexBase,
    dir: &Vec3s,
    hint: &mut i32,
    data: &mut ShapeSupportData,
    options: SupportOptions,
) -> Vec3s {
    if convex.num_points as usize > ConvexBase::NUM_VERTICES_LARGE_CONVEX_THRESHOLD
        && convex.neighbors.is_some()
    {
        convex_support_log(convex, dir, hint, data, options)
    } else {
        convex_support_linear(convex, dir, hint, data, options)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::collision::kernel::convex::Neighbors;

    const NO: SupportOptions = SupportOptions::NoSweptSphere;
    const WITH: SupportOptions = SupportOptions::WithSweptSphere;

    #[test]
    #[expect(clippy::many_single_char_names, reason = "one letter per shape")]
    fn primitive_supports() {
        let d = Vec3s::new(1.0, -2.0, 0.5);
        let b = Box::new(1.0, 2.0, 3.0);
        assert_eq!(
            box_support(&b, &d, NO),
            Vec3s::new(0.5, -(1.0 + 1e-10), 1.5)
        );
        assert_eq!(sphere_support(&Sphere::new(2.0), &d, NO), Vec3s::zeros());
        let s = sphere_support(&Sphere::new(2.0), &d, WITH);
        assert!((s.norm() - 2.0).abs() < 1e-15 && s.dot(&d) > 0.0);
        let c = capsule_support(&Capsule::new(0.5, 2.0), &d, NO);
        assert_eq!(c, Vec3s::new(0.0, 0.0, 1.0));
        let e = ellipsoid_support(&Ellipsoid::new(1.0, 2.0, 3.0), &Vec3s::x(), NO);
        assert_eq!(e, Vec3s::x());
        let t = TriangleP::new(Vec3s::x(), Vec3s::y(), Vec3s::z());
        assert_eq!(triangle_support(&t, &d, NO), Vec3s::x());
        let cone = Cone::new(1.0, 2.0);
        assert_eq!(cone_support(&cone, &Vec3s::z(), NO), Vec3s::z());
        assert_eq!(
            cone_support(&cone, &-Vec3s::x(), NO),
            Vec3s::new(-1.0, 0.0, -1.0)
        );
        let cyl = Cylinder::new(1.0, 2.0);
        assert_eq!(
            cylinder_support(&cyl, &Vec3s::new(0.0, 2.0, 1.0), NO),
            Vec3s::new(0.0, 1.0, 1.0)
        );
        assert_eq!(
            cylinder_support(&cyl, &Vec3s::x(), NO),
            Vec3s::new(1.0 + 1e-10, 0.0, 0.0)
        );
    }

    #[test]
    fn swept_sphere_adds_radius() {
        let mut b = Box::new(2.0, 2.0, 2.0);
        b.base.set_swept_sphere_radius(0.5).unwrap();
        assert_eq!(
            box_support(&b, &Vec3s::x(), WITH),
            Vec3s::new(1.5, 0.0, 0.0)
        );
        let mut hint = 0;
        assert_eq!(
            get_support(ShapeRef::Box(&b), &Vec3s::x(), &mut hint, NO),
            Vec3s::new(1.0, 0.0, 0.0)
        );
        assert_eq!(ShapeRef::from(&b).swept_sphere_radius(), 0.5);
    }

    /// Bipyramid over a regular `n`-gon, with its vertex neighbours.
    pub(crate) fn bipyramid(n: u32) -> ConvexBase {
        let mut pts = Vec::new();
        let mut nn = Neighbors {
            offsets: vec![0],
            indices: Vec::new(),
        };
        let mut push = |list: &[u32]| {
            nn.indices.extend_from_slice(list);
            nn.offsets.push(u32::try_from(nn.indices.len()).unwrap());
        };
        for i in 0..n {
            let a = f64::from(i) * std::f64::consts::TAU / f64::from(n);
            pts.push(Vec3s::new(a.cos(), a.sin(), 0.0));
            push(&[(i + 1) % n, (i + n - 1) % n, n, n + 1]);
        }
        pts.push(Vec3s::z());
        pts.push(-Vec3s::z());
        let ring: Vec<u32> = (0..n).collect();
        push(&ring);
        push(&ring);
        ConvexBase {
            num_points: n + 2,
            points: Some(Arc::new(pts)),
            neighbors: Some(Arc::new(nn)),
            ..ConvexBase::default()
        }
    }

    #[test]
    fn convex_log_matches_linear() {
        let mut c = bipyramid(40);
        c.build_support_warm_start();
        assert_eq!(
            c.support_warm_starts.points.len(),
            ConvexBase::NUM_SUPPORT_WARM_STARTS
        );
        let mut data = ShapeSupportData::default();
        let mut hint_log = 0;
        for k in 0..50 {
            let a = f64::from(k) * 0.7;
            let d = Vec3s::new(a.cos(), a.sin(), (0.3 * a).sin() * 0.2);
            let mut hint_lin = 0;
            let lin = convex_support_linear(&c, &d, &mut hint_lin, &mut data, NO);
            let log = convex_support_log(&c, &d, &mut hint_log, &mut data, NO);
            assert_eq!(lin.dot(&d), log.dot(&d));
        }
        let mut hint = 0;
        let s = get_support(ShapeRef::Convex(&c), &-Vec3s::z(), &mut hint, NO);
        assert_eq!((s, hint), (-Vec3s::z(), 41));
    }

    #[test]
    fn helpers_follow_eigen() {
        assert_eq!(normalized(&Vec3s::zeros()), Vec3s::zeros());
        assert!(is_zero(&Vec3s::new(1e-13, 0.0, -1e-12)));
        assert!(!is_zero(&Vec3s::new(2e-12, 0.0, 0.0)));
    }
}
