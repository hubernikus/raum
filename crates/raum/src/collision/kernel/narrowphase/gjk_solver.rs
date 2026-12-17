// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/narrowphase/gjk_solver.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal include/coal/narrowphase/narrowphase.h and src/narrowphase/narrowphase.cpp.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! Distance and penetration between two convex shapes with GJK and EPA.

use crate::collision::kernel::collision_data::{CollisionRequest, DistanceRequest, QueryRequest};
use crate::collision::kernel::math::{
    GjkConvergenceCriterion, GjkConvergenceCriterionType, GjkInitialGuess, GjkVariant,
    SupportFuncGuess, Transform3s, Vec3s, mat3_mul_vec,
};
use crate::collision::kernel::narrowphase::gjk::{Epa, EpaStatus, Gjk, GjkStatus};
use crate::collision::kernel::narrowphase::minkowski_difference::MinkowskiDiff;
use crate::collision::kernel::narrowphase::support_functions::{
    ShapeRef, ShapeSupportData, SupportOptions,
};
use crate::collision::kernel::narrowphase::{
    EPA_DEFAULT_MAX_ITERATIONS, EPA_DEFAULT_TOLERANCE, GJK_DEFAULT_MAX_ITERATIONS,
    GJK_DEFAULT_TOLERANCE,
};
use crate::collision::kernel::shape::TriangleP;
use crate::core::Error;

/// Distance between two shapes, with witness points and normal in the world frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShapeDistance {
    /// Distance, negative when penetrating.
    pub(crate) distance: f64,
    /// Witness point on the first shape.
    pub(crate) p1: Vec3s,
    /// Witness point on the second shape.
    pub(crate) p2: Vec3s,
    /// Normal pointing from the first to the second shape.
    pub(crate) normal: Vec3s,
}

impl ShapeDistance {
    fn nan(distance: f64) -> Self {
        let nan = Vec3s::repeat(f64::NAN);
        Self {
            distance,
            p1: nan,
            p2: nan,
            normal: nan,
        }
    }
}

/// Collision and distance solver running GJK, then EPA on penetration.
#[derive(Clone, Debug)]
pub(crate) struct GjkSolver {
    /// GJK algorithm.
    pub(crate) gjk: Gjk,
    /// Maximum number of GJK iterations.
    pub(crate) gjk_max_iterations: usize,
    /// GJK tolerance.
    pub(crate) gjk_tolerance: f64,
    /// Warm start of GJK.
    pub(crate) gjk_initial_guess: GjkInitialGuess,
    /// Deprecated: use `gjk_initial_guess`.
    pub(crate) enable_cached_guess: bool,
    /// Cached GJK guess, updated by each run.
    pub(crate) cached_guess: Vec3s,
    /// Cached support function hints, updated by each run.
    pub(crate) support_func_cached_guess: SupportFuncGuess,
    /// GJK stops early once it proves the distance is above this bound.
    pub(crate) distance_upper_bound: f64,
    /// GJK variant.
    pub(crate) gjk_variant: GjkVariant,
    /// GJK convergence criterion.
    pub(crate) gjk_convergence_criterion: GjkConvergenceCriterion,
    /// Whether the GJK convergence criterion is relative or absolute.
    pub(crate) gjk_convergence_criterion_type: GjkConvergenceCriterionType,
    /// EPA algorithm.
    pub(crate) epa: Epa,
    /// Maximum number of EPA iterations.
    pub(crate) epa_max_iterations: usize,
    /// EPA tolerance.
    pub(crate) epa_tolerance: f64,
    /// Centres of the local AABBs of the two shapes, which
    /// [`GjkInitialGuess::BoundingVolumeGuess`] needs. Shapes do not store their
    /// AABB, so the owner of the AABBs sets them before each call.
    pub(crate) aabb_local_centers: Option<[Vec3s; 2]>,
    /// Support search buffers, kept between calls so large convexes do not reallocate.
    support_data: [ShapeSupportData; 2],
}

impl Default for GjkSolver {
    /// Solver with default parameters. EPA gets no storage until a run needs it.
    #[inline]
    fn default() -> Self {
        Self {
            gjk: Gjk::new(GJK_DEFAULT_MAX_ITERATIONS, GJK_DEFAULT_TOLERANCE),
            gjk_max_iterations: GJK_DEFAULT_MAX_ITERATIONS,
            gjk_tolerance: GJK_DEFAULT_TOLERANCE,
            gjk_initial_guess: GjkInitialGuess::DefaultGuess,
            enable_cached_guess: false,
            cached_guess: Vec3s::x(),
            support_func_cached_guess: SupportFuncGuess::zeros(),
            distance_upper_bound: f64::MAX,
            gjk_variant: GjkVariant::DefaultGJK,
            gjk_convergence_criterion: GjkConvergenceCriterion::Default,
            gjk_convergence_criterion_type: GjkConvergenceCriterionType::Absolute,
            epa: Epa::new(0, EPA_DEFAULT_TOLERANCE),
            epa_max_iterations: EPA_DEFAULT_MAX_ITERATIONS,
            epa_tolerance: EPA_DEFAULT_TOLERANCE,
            aabb_local_centers: None,
            support_data: Default::default(),
        }
    }
}

/// Equal when the parameters and cached guesses are equal; the algorithm states are
/// not compared.
impl PartialEq for GjkSolver {
    fn eq(&self, other: &Self) -> bool {
        self.enable_cached_guess == other.enable_cached_guess
            && self.cached_guess == other.cached_guess
            && self.support_func_cached_guess == other.support_func_cached_guess
            && self.gjk_max_iterations == other.gjk_max_iterations
            && self.gjk_tolerance == other.gjk_tolerance
            && self.distance_upper_bound == other.distance_upper_bound
            && self.gjk_variant == other.gjk_variant
            && self.gjk_convergence_criterion == other.gjk_convergence_criterion
            && self.gjk_convergence_criterion_type == other.gjk_convergence_criterion_type
            && self.gjk_initial_guess == other.gjk_initial_guess
            && self.epa_max_iterations == other.epa_max_iterations
            && self.epa_tolerance == other.epa_tolerance
    }
}

impl GjkSolver {
    #[inline]
    fn from_query(query: &QueryRequest) -> Self {
        // Reset in place: building new GJK and EPA states would copy the whole solver.
        let mut solver = Self::default();
        solver
            .gjk
            .reset(query.gjk_max_iterations, query.gjk_tolerance);
        solver.epa.reset(0, query.epa_tolerance);
        solver
    }

    /// Solver with the options of a distance request.
    #[inline]
    #[must_use]
    pub(crate) fn from_distance_request(request: &DistanceRequest) -> Self {
        let mut solver = Self::from_query(&request.query);
        solver.set_distance_request(request);
        solver
    }

    /// Solver with the options of a collision request.
    #[inline]
    #[must_use]
    pub(crate) fn from_collision_request(request: &CollisionRequest) -> Self {
        let mut solver = Self::from_query(&request.query);
        solver.set_collision_request(request);
        solver
    }

    fn set_query(&mut self, query: &QueryRequest, distance_upper_bound: f64) {
        self.gjk_initial_guess = query.gjk_initial_guess;
        self.enable_cached_guess = query.enable_cached_gjk_guess;
        if self.gjk_initial_guess == GjkInitialGuess::CachedGuess || self.enable_cached_guess {
            self.cached_guess = query.cached_gjk_guess;
            self.support_func_cached_guess = query.cached_support_func_guess;
        }
        self.gjk_max_iterations = query.gjk_max_iterations;
        self.gjk_tolerance = query.gjk_tolerance;
        self.distance_upper_bound = distance_upper_bound;
        self.gjk_variant = query.gjk_variant;
        self.gjk_convergence_criterion = query.gjk_convergence_criterion;
        self.gjk_convergence_criterion_type = query.gjk_convergence_criterion_type;
        self.epa_max_iterations = query.epa_max_iterations;
        self.epa_tolerance = query.epa_tolerance;
        self.epa.status = EpaStatus::DidNotRun;
        self.gjk.status = GjkStatus::DidNotRun;
    }

    /// Takes the options of a distance request; GJK never stops early for a distance.
    pub(crate) fn set_distance_request(&mut self, request: &DistanceRequest) {
        self.set_query(&request.query, f64::MAX);
    }

    /// Takes the options of a collision request. GJK may stop early above the larger
    /// of the distance upper bound and the security margin, so no collision is missed.
    pub(crate) fn set_collision_request(&mut self, request: &CollisionRequest) {
        let bound = 0.0_f64.max(request.distance_upper_bound.max(request.security_margin));
        self.set_query(&request.query, bound);
    }

    /// Precision of the distance estimate.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) const fn get_distance_precision(&self, compute_penetration: bool) -> f64 {
        if compute_penetration {
            self.gjk_tolerance.max(self.epa_tolerance)
        } else {
            self.gjk_tolerance
        }
    }

    /// Distance between `s1` at `tf1` and `s2` at `tf2`, with witness points and the
    /// normal from `s1` to `s2`, precise to [`Self::get_distance_precision`].
    ///
    /// On collision, EPA computes the penetration only if `compute_penetration`;
    /// otherwise the points and normal are NaN. After an early stop (distance above
    /// `distance_upper_bound`) the distance is a lower bound and the points are NaN.
    /// The statuses of `self.gjk` and `self.epa` tell what happened.
    ///
    /// # Errors
    /// [`Error::Value`] for [`GjkInitialGuess::BoundingVolumeGuess`] without
    /// [`Self::aabb_local_centers`], or with a triangle (moved into the frame of the
    /// other shape, it has no local AABB).
    pub(crate) fn shape_distance(
        &mut self,
        s1: ShapeRef<'_>,
        tf1: &Transform3s,
        s2: ShapeRef<'_>,
        tf2: &Transform3s,
        compute_penetration: bool,
    ) -> Result<ShapeDistance, Error> {
        match (s1, s2) {
            (_, ShapeRef::Triangle(t2)) => {
                // GJK is faster on a triangle already in the frame of the other shape.
                // Like the reference, the moved triangle has no swept-sphere radius.
                let tf_1m2 = tf1.inverse_times(tf2);
                let tri = TriangleP::new(
                    tf_1m2.transform(&t2.a),
                    tf_1m2.transform(&t2.b),
                    tf_1m2.transform(&t2.c),
                );
                self.run_gjk_and_epa(
                    s1,
                    tf1,
                    ShapeRef::Triangle(&tri),
                    &tf_1m2,
                    compute_penetration,
                    true,
                )
            }
            (ShapeRef::Triangle(_), _) => {
                let r = self.shape_distance(s2, tf2, s1, tf1, compute_penetration)?;
                Ok(ShapeDistance {
                    distance: r.distance,
                    p1: r.p2,
                    p2: r.p1,
                    normal: -r.normal,
                })
            }
            _ => self.run_gjk_and_epa(s1, tf1, s2, tf2, compute_penetration, false),
        }
    }

    /// Initial guess and support hints of GJK.
    fn get_gjk_initial_guess(
        &self,
        md: &MinkowskiDiff<'_>,
        relative_transformation_already_computed: bool,
    ) -> Result<(Vec3s, SupportFuncGuess), Error> {
        let support_hint = self.support_func_cached_guess;
        let mut guess = match self.gjk_initial_guess {
            GjkInitialGuess::DefaultGuess => Vec3s::x(),
            GjkInitialGuess::CachedGuess => self.cached_guess,
            GjkInitialGuess::BoundingVolumeGuess => match self.aabb_local_centers {
                Some([c1, c2]) if !relative_transformation_already_computed => {
                    c1 - (mat3_mul_vec(&md.or1, &c2) + md.ot1)
                }
                _ => {
                    return Err(Error::Value(
                        "computeLocalAABB must have been called on the shapes before using \
                         GJKInitialGuess::BoundingVolumeGuess."
                            .into(),
                    ));
                }
            },
        };
        if self.enable_cached_guess {
            guess = self.cached_guess;
        }
        Ok((guess, support_hint))
    }

    fn run_gjk_and_epa(
        &mut self,
        s1: ShapeRef<'_>,
        tf1: &Transform3s,
        s2: ShapeRef<'_>,
        tf2: &Transform3s,
        compute_penetration: bool,
        relative_transformation_already_computed: bool,
    ) -> Result<ShapeDistance, Error> {
        let options = SupportOptions::NoSweptSphere;
        let mut md = if relative_transformation_already_computed {
            MinkowskiDiff::new_identity(s1, s2, options)
        } else {
            MinkowskiDiff::new(s1, s2, tf1, tf2, options)
        };
        for (d, kept) in md.data.iter_mut().zip(&mut self.support_data) {
            std::mem::swap(&mut d.visited, &mut kept.visited);
        }
        let result = self.run_on(
            &mut md,
            tf1,
            compute_penetration,
            relative_transformation_already_computed,
        );
        for (d, kept) in md.data.iter_mut().zip(&mut self.support_data) {
            std::mem::swap(&mut d.visited, &mut kept.visited);
        }
        result
    }

    fn run_on(
        &mut self,
        md: &mut MinkowskiDiff<'_>,
        tf1: &Transform3s,
        compute_penetration: bool,
        relative_transformation_already_computed: bool,
    ) -> Result<ShapeDistance, Error> {
        self.gjk.reset(self.gjk_max_iterations, self.gjk_tolerance);
        self.gjk.set_distance_early_break(self.distance_upper_bound);
        self.gjk.gjk_variant = self.gjk_variant;
        self.gjk.convergence_criterion = self.gjk_convergence_criterion;
        self.gjk.convergence_criterion_type = self.gjk_convergence_criterion_type;
        self.epa.status = EpaStatus::DidNotRun;

        let (guess, support_hint) =
            self.get_gjk_initial_guess(md, relative_transformation_already_computed)?;
        self.gjk.evaluate(md, &guess, &support_hint);

        Ok(match self.gjk.status {
            GjkStatus::DidNotRun => {
                self.cached_guess = Vec3s::x();
                self.support_func_cached_guess = SupportFuncGuess::zeros();
                ShapeDistance::nan(-f64::MAX)
            }
            GjkStatus::NoCollisionEarlyStopped => {
                self.cached_guess = self.gjk.ray;
                self.support_func_cached_guess = self.gjk.support_hint;
                ShapeDistance::nan(self.gjk.distance)
            }
            GjkStatus::Failed
            | GjkStatus::NoCollision
            | GjkStatus::CollisionWithPenetrationInformation => {
                self.cached_guess = self.gjk.ray;
                self.support_func_cached_guess = self.gjk.support_hint;
                let (p1, p2, normal) = self.gjk.get_witness_points_and_normal(md);
                to_world(tf1, self.gjk.distance, p1, p2, normal)
            }
            GjkStatus::Collision if !compute_penetration => {
                // The ray is zero, so only the support hints are cached.
                self.support_func_cached_guess = self.gjk.support_hint;
                ShapeDistance::nan(self.gjk.distance)
            }
            GjkStatus::Collision => {
                self.epa.reset(self.epa_max_iterations, self.epa_tolerance);
                self.epa.evaluate(&mut self.gjk, md, &-guess);
                match self.epa.status {
                    EpaStatus::DidNotRun | EpaStatus::FallBack => {
                        self.cached_guess = Vec3s::x();
                        self.support_func_cached_guess = SupportFuncGuess::zeros();
                        ShapeDistance::nan(-f64::MAX)
                    }
                    // Out of iterations, faces or vertices, or degenerated: the result
                    // is still usable, only less precise.
                    _ => {
                        self.cached_guess = -(self.epa.depth * self.epa.normal);
                        self.support_func_cached_guess = self.epa.support_hint;
                        let distance = 0.0_f64.min(-self.epa.depth);
                        let (p1, p2, normal) = self.epa.get_witness_points_and_normal(md);
                        to_world(tf1, distance, p1, p2, normal)
                    }
                }
            }
        })
    }
}

/// Moves witness points and normal from the frame of shape 1 to the world frame.
///
/// The points are rebuilt from their midpoint, the distance and the normal: on curved
/// shapes EPA converges to the normal well before the points, so `p1 - p2` is not
/// exactly colinear to the normal.
fn to_world(
    tf1: &Transform3s,
    distance: f64,
    p1: Vec3s,
    p2: Vec3s,
    normal: Vec3s,
) -> ShapeDistance {
    let p = tf1.transform(&(0.5 * (p1 + p2)));
    let normal = mat3_mul_vec(tf1.rotation(), &normal);
    ShapeDistance {
        distance,
        p1: p - 0.5 * distance * normal,
        p2: p + 0.5 * distance * normal,
        normal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::kernel::shape::{Box, Sphere};

    #[test]
    fn defaults_and_requests() {
        let s = GjkSolver::default();
        assert_eq!(
            s.gjk_convergence_criterion_type,
            GjkConvergenceCriterionType::Absolute
        );
        assert_eq!(s.epa.get_num_max_faces(), 4);
        let req = CollisionRequest {
            security_margin: 0.3,
            distance_upper_bound: 0.1,
            ..CollisionRequest::default()
        };
        let c = GjkSolver::from_collision_request(&req);
        assert_eq!(c.distance_upper_bound, 0.3);
        let d = GjkSolver::from_distance_request(&DistanceRequest::default());
        assert_eq!(d.distance_upper_bound, f64::MAX);
        assert_eq!(d.get_distance_precision(true), 1e-6);
        assert_ne!(c, d);
    }

    #[test]
    fn triangle_first_swaps_points() {
        let t = TriangleP::new(Vec3s::zeros(), Vec3s::x(), Vec3s::y());
        let b = Box::new(1.0, 1.0, 1.0);
        let tf2 = Transform3s::from_translation(Vec3s::new(0.2, 0.2, 1.0));
        let mut solver = GjkSolver::default();
        let r = solver
            .shape_distance(
                (&t).into(),
                &Transform3s::identity(),
                (&b).into(),
                &tf2,
                true,
            )
            .unwrap();
        assert!((r.distance - 0.5).abs() < 1e-9);
        assert!((r.normal - Vec3s::z()).norm() < 1e-9);
        assert!(r.p1[2].abs() < 1e-9 && (r.p2[2] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn support_buffers_are_reused() {
        let c = crate::collision::kernel::narrowphase::support_functions::tests::bipyramid(40);
        let b = Box::new(1.0, 1.0, 1.0);
        let tf2 = Transform3s::from_translation(Vec3s::new(0.2, 0.3, 2.0));
        let id = Transform3s::identity();
        let mut solver = GjkSolver::default();
        let run = |solver: &mut GjkSolver| {
            let r = solver
                .shape_distance((&c).into(), &id, (&b).into(), &tf2, true)
                .unwrap();
            assert!((r.distance - 0.5).abs() < 1e-6);
            solver.support_data[0].visited.as_ptr()
        };
        let first = run(&mut solver);
        assert_eq!(solver.support_data[0].visited.len(), 42);
        assert_eq!(run(&mut solver), first);
    }

    #[test]
    fn bounding_volume_guess_needs_centres() {
        let s = Sphere::new(0.5);
        let mut solver = GjkSolver {
            gjk_initial_guess: GjkInitialGuess::BoundingVolumeGuess,
            ..GjkSolver::default()
        };
        let tf2 = Transform3s::from_translation(Vec3s::new(0.0, 2.0, 0.0));
        let id = Transform3s::identity();
        assert!(
            solver
                .shape_distance((&s).into(), &id, (&s).into(), &tf2, true)
                .is_err()
        );
        solver.aabb_local_centers = Some([Vec3s::zeros(), Vec3s::zeros()]);
        let r = solver
            .shape_distance((&s).into(), &id, (&s).into(), &tf2, true)
            .unwrap();
        assert!((r.distance - 1.0).abs() < 1e-9);
        assert_eq!(solver.cached_guess, Vec3s::new(0.0, -2.0, 0.0));
    }
}
