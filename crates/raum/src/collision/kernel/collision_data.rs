// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/collision/collision_data.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal include/coal/collision_data.h and src/collision_data.cpp.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! Requests and results of collision and distance queries, with the fields the narrowphase
//! reads; contacts, primitive bookkeeping and timings join with the traversal.

use crate::collision::kernel::math::{
    DUMMY_PRECISION, GjkConvergenceCriterion, GjkConvergenceCriterionType, GjkInitialGuess,
    GjkVariant, SupportFuncGuess, Vec3s,
};
use crate::collision::kernel::narrowphase::{
    EPA_DEFAULT_MAX_ITERATIONS, EPA_DEFAULT_TOLERANCE, GJK_DEFAULT_MAX_ITERATIONS,
    GJK_DEFAULT_TOLERANCE,
};

/// Options shared by collision and distance requests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct QueryRequest {
    /// Initial guess of GJK.
    pub(crate) gjk_initial_guess: GjkInitialGuess,
    /// Deprecated: use `gjk_initial_guess` instead.
    pub(crate) enable_cached_gjk_guess: bool,
    /// Cached GJK direction.
    pub(crate) cached_gjk_guess: Vec3s,
    /// Cached support function warm starts.
    pub(crate) cached_support_func_guess: SupportFuncGuess,
    /// Maximum GJK iterations.
    pub(crate) gjk_max_iterations: usize,
    /// GJK tolerance.
    pub(crate) gjk_tolerance: f64,
    /// GJK variant.
    pub(crate) gjk_variant: GjkVariant,
    /// GJK convergence criterion.
    pub(crate) gjk_convergence_criterion: GjkConvergenceCriterion,
    /// Whether the convergence criterion is relative or absolute.
    pub(crate) gjk_convergence_criterion_type: GjkConvergenceCriterionType,
    /// Maximum EPA iterations.
    pub(crate) epa_max_iterations: usize,
    /// EPA tolerance.
    pub(crate) epa_tolerance: f64,
    /// Distance below which shapes count as colliding.
    pub(crate) collision_distance_threshold: f64,
}

impl Default for QueryRequest {
    fn default() -> Self {
        Self {
            gjk_initial_guess: GjkInitialGuess::DefaultGuess,
            enable_cached_gjk_guess: false,
            cached_gjk_guess: Vec3s::x(),
            cached_support_func_guess: SupportFuncGuess::zeros(),
            gjk_max_iterations: GJK_DEFAULT_MAX_ITERATIONS,
            gjk_tolerance: GJK_DEFAULT_TOLERANCE,
            gjk_variant: GjkVariant::DefaultGJK,
            gjk_convergence_criterion: GjkConvergenceCriterion::Default,
            gjk_convergence_criterion_type: GjkConvergenceCriterionType::Relative,
            epa_max_iterations: EPA_DEFAULT_MAX_ITERATIONS,
            epa_tolerance: EPA_DEFAULT_TOLERANCE,
            collision_distance_threshold: DUMMY_PRECISION,
        }
    }
}

/// Collision query options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CollisionRequest {
    /// Options shared with distance requests.
    pub(crate) query: QueryRequest,
    /// Distance below which objects count as colliding, in meters.
    pub(crate) security_margin: f64,
    /// Distance above which the distance lower bound is not computed precisely, in meters.
    pub(crate) distance_upper_bound: f64,
}

impl Default for CollisionRequest {
    fn default() -> Self {
        Self {
            query: QueryRequest::default(),
            security_margin: 0.0,
            distance_upper_bound: f64::MAX,
        }
    }
}

/// Distance query options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DistanceRequest {
    /// Options shared with collision requests.
    pub(crate) query: QueryRequest,
    /// Compute the signed distance (penetration depth) when colliding.
    pub(crate) enable_signed_distance: bool,
}

impl Default for DistanceRequest {
    fn default() -> Self {
        Self {
            query: QueryRequest::default(),
            enable_signed_distance: true,
        }
    }
}

/// Distance query output.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the distance traversal of step 5 is its first user"
    )
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct DistanceResult {
    /// Minimum distance in meters; negative when penetrating.
    pub(crate) min_distance: f64,
    /// Normal from the first to the second nearest point.
    pub(crate) normal: Vec3s,
    /// Nearest points on the first and second object.
    pub(crate) nearest_points: [Vec3s; 2],
    /// Primitive index in the first object, or -1.
    pub(crate) b1: i32,
    /// Primitive index in the second object, or -1.
    pub(crate) b2: i32,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the distance traversal of step 5 is its first user"
    )
)]
impl DistanceResult {
    /// Result with `min_distance` and nothing else set.
    pub(crate) fn new(min_distance: f64) -> Self {
        Self {
            min_distance,
            normal: Vec3s::repeat(f64::NAN),
            nearest_points: [Vec3s::repeat(f64::NAN); 2],
            b1: -1,
            b2: -1,
        }
    }

    /// Takes `distance`, the primitive indices, nearest points and normal if `distance` is smaller.
    pub(crate) fn update_with_points(
        &mut self,
        distance: f64,
        b1: i32,
        b2: i32,
        p1: Vec3s,
        p2: Vec3s,
        normal: Vec3s,
    ) {
        if self.min_distance > distance {
            self.min_distance = distance;
            self.b1 = b1;
            self.b2 = b2;
            self.nearest_points = [p1, p2];
            self.normal = normal;
        }
    }
}
