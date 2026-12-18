// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/narrowphase/gjk.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal include/coal/narrowphase/gjk.h and src/narrowphase/gjk.cpp.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! GJK distance and EPA penetration algorithms on a Minkowski difference.
//!
//! GJK finds the point of the Minkowski difference closest to the origin, with the
//! Polyak and Nesterov accelerations and several convergence criteria. When GJK
//! finds the shapes in collision, EPA expands its simplex into a polytope to find
//! the penetration depth and normal. All computations are in the frame of shape0.

use std::cell::Cell;

use crate::collision::kernel::math::triple;
use crate::collision::kernel::math::{
    GjkConvergenceCriterion, GjkConvergenceCriterionType, GjkVariant, SupportFuncGuess, Vec3s,
};
use crate::collision::kernel::narrowphase::intersect::{
    project_tetrahedra_origin, project_triangle_origin,
};
use crate::collision::kernel::narrowphase::minkowski_difference::MinkowskiDiff;
use crate::collision::kernel::narrowphase::support_functions::{is_zero, normalized};

/// Vertex of a simplex: a support of the Minkowski difference and its two parts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SimplexV {
    /// Support of shape0.
    pub(crate) w0: Vec3s,
    /// Support of shape1.
    pub(crate) w1: Vec3s,
    /// Support of the Minkowski difference, `w0 - w1`.
    pub(crate) w: Vec3s,
}

/// A simplex of up to 4 vertices, as indices into the vertex storage of its owner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Simplex {
    /// Vertex indices.
    pub(crate) vertex: [usize; 4],
    /// Number of vertices.
    pub(crate) rank: usize,
}

/// Status of GJK.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum GjkStatus {
    /// GJK has not run.
    #[default]
    DidNotRun,
    /// GJK exceeded its maximum number of iterations.
    Failed,
    /// GJK found a separating plane farther than the distance upper bound and stopped.
    NoCollisionEarlyStopped,
    /// GJK converged; the shapes do not collide.
    NoCollision,
    /// GJK converged with the shapes in collision, closer than the tolerance, and the
    /// penetration is known without EPA.
    CollisionWithPenetrationInformation,
    /// The shapes collide; EPA is needed for the penetration.
    Collision,
}

/// GJK algorithm.
#[derive(Clone, Debug)]
#[expect(clippy::struct_field_names, reason = "rucoal's field names")]
pub(crate) struct Gjk {
    /// GJK stops early once it proves the distance is above this bound.
    pub(crate) distance_upper_bound: f64,
    /// Status of the last run.
    pub(crate) status: GjkStatus,
    /// Variant (plain, Polyak or Nesterov acceleration).
    pub(crate) gjk_variant: GjkVariant,
    /// Convergence criterion.
    pub(crate) convergence_criterion: GjkConvergenceCriterion,
    /// Whether the convergence criterion is relative or absolute.
    pub(crate) convergence_criterion_type: GjkConvergenceCriterionType,
    /// Current point of the Minkowski difference closest to the origin.
    pub(crate) ray: Vec3s,
    /// Support function hints of both shapes.
    pub(crate) support_hint: SupportFuncGuess,
    /// Distance between the shapes found by the last run.
    pub(crate) distance: f64,
    /// Index into `simplices` of the result of the last run.
    simplex: Option<usize>,
    max_iterations: usize,
    tolerance: f64,
    store_v: [SimplexV; 4],
    free_v: [usize; 4],
    nfree: usize,
    current: usize,
    simplices: [Simplex; 2],
    iterations: usize,
    iterations_momentum_stop: usize,
}

/// Witness points on shape0 and shape1 of the final simplex `vs`.
///
/// The origin is a convex combination of the simplex vertices; the same weights
/// applied to the supports of each shape give the witness points.
fn get_closest_points(vs: &[SimplexV]) -> (Vec3s, Vec3s) {
    let projection = match vs.len() {
        1 => return (vs[0].w0, vs[0].w1),
        2 => {
            let (a, b) = (&vs[0], &vs[1]);
            let n = b.w - a.w;
            let la = n.dot(&-a.w);
            if la <= 0.0 {
                return (a.w0, a.w1);
            }
            let lb = n.norm_squared();
            if la > lb {
                return (b.w0, b.w1);
            }
            let lb = la / lb;
            let la = 1.0 - lb;
            return (la * a.w0 + lb * b.w0, la * a.w1 + lb * b.w1);
        }
        3 => project_triangle_origin(&vs[0].w, &vs[1].w, &vs[2].w),
        4 => project_tetrahedra_origin(&vs[0].w, &vs[1].w, &vs[2].w, &vs[3].w),
        _ => return (Vec3s::zeros(), Vec3s::zeros()),
    };
    let mut w0 = Vec3s::zeros();
    let mut w1 = Vec3s::zeros();
    for (v, p) in vs.iter().zip(projection.parameterization) {
        w0 += p * v.w0;
        w1 += p * v.w1;
    }
    (w0, w1)
}

/// Moves the witness points out along `normal` (from shape0 to shape1) by the
/// swept-sphere radii.
fn inflate(shape: &MinkowskiDiff<'_>, normal: &Vec3s, w0: &mut Vec3s, w1: &mut Vec3s) {
    let i = shape.swept_sphere_radius;
    if i[0] > 0.0 {
        *w0 += i[0] * normal;
    }
    if i[1] > 0.0 {
        *w1 -= i[1] * normal;
    }
}

/// Sets `next` to the single vertex `a` of `current`, the closest to the origin.
fn origin_to_point(current: &Simplex, a: usize, p: &Vec3s, next: &mut Simplex, ray: &mut Vec3s) {
    *ray = *p;
    next.vertex[0] = current.vertex[a];
    next.rank = 1;
}

/// Sets `next` to the segment `a b` of `current`, with the origin projecting inside.
#[expect(clippy::too_many_arguments, reason = "mirrors the reference helper")]
fn origin_to_segment(
    current: &Simplex,
    a: usize,
    b: usize,
    pa: &Vec3s,
    pb: &Vec3s,
    ab: &Vec3s,
    ab_dot_ao: f64,
    next: &mut Simplex,
    ray: &mut Vec3s,
) {
    // ray = - ( AB ^ AO ) ^ AB = (AB.B) A + (-AB.A) B
    *ray = ab.dot(pb) * pa + ab_dot_ao * pb;
    next.vertex[0] = current.vertex[b];
    next.vertex[1] = current.vertex[a];
    next.rank = 2;
    *ray /= ab.norm_squared();
}

/// Sets `next` to the triangle `a b c` of `current`, oriented towards the origin.
/// Returns true if the origin lies on the triangle.
#[expect(clippy::too_many_arguments, reason = "mirrors the reference helper")]
fn origin_to_triangle(
    current: &Simplex,
    a: usize,
    b: usize,
    c: usize,
    abc: &Vec3s,
    abc_dot_ao: f64,
    next: &mut Simplex,
    ray: &mut Vec3s,
) -> bool {
    next.rank = 3;
    next.vertex[2] = current.vertex[a];
    if abc_dot_ao == 0.0 {
        next.vertex[0] = current.vertex[c];
        next.vertex[1] = current.vertex[b];
        *ray = Vec3s::zeros();
        return true;
    }
    if abc_dot_ao > 0.0 {
        next.vertex[0] = current.vertex[c];
        next.vertex[1] = current.vertex[b];
    } else {
        next.vertex[0] = current.vertex[b];
        next.vertex[1] = current.vertex[c];
    }
    *ray = -abc_dot_ao / abc.norm_squared() * abc;
    false
}

impl Gjk {
    /// GJK with at most `max_iterations` iterations and precision `tolerance` (> 0).
    #[must_use]
    #[inline]
    pub(crate) fn new(max_iterations: usize, tolerance: f64) -> Self {
        let mut gjk = Self {
            distance_upper_bound: f64::MAX,
            status: GjkStatus::DidNotRun,
            gjk_variant: GjkVariant::DefaultGJK,
            convergence_criterion: GjkConvergenceCriterion::Default,
            convergence_criterion_type: GjkConvergenceCriterionType::Relative,
            ray: Vec3s::zeros(),
            support_hint: SupportFuncGuess::zeros(),
            distance: 0.0,
            simplex: None,
            max_iterations,
            tolerance,
            store_v: [SimplexV::default(); 4],
            free_v: [0; 4],
            nfree: 0,
            current: 0,
            simplices: [Simplex::default(); 2],
            iterations: 0,
            iterations_momentum_stop: 0,
        };
        gjk.reset(max_iterations, tolerance);
        gjk
    }

    /// Prepares a new run; keeps every parameter but the iteration limit and tolerance.
    pub(crate) fn reset(&mut self, max_iterations: usize, tolerance: f64) {
        debug_assert!(tolerance > 0.0, "Tolerance must be positive.");
        self.max_iterations = max_iterations;
        self.tolerance = tolerance;
        self.status = GjkStatus::DidNotRun;
        self.nfree = 0;
        self.simplex = None;
        self.iterations = 0;
        self.iterations_momentum_stop = 0;
    }

    /// Simplex of the last run, if any.
    #[must_use]
    pub(crate) fn simplex(&self) -> Option<&Simplex> {
        self.simplex.map(|i| &self.simplices[i])
    }

    /// Vertices of the simplex of the last run, and their number.
    #[must_use]
    pub(crate) fn simplex_vertices(&self) -> ([SimplexV; 4], usize) {
        let mut vs = [SimplexV::default(); 4];
        let Some(s) = self.simplex() else {
            return (vs, 0);
        };
        for (v, &i) in vs.iter_mut().zip(&s.vertex[..s.rank]) {
            *v = self.store_v[i];
        }
        (vs, s.rank)
    }

    /// Guess for a next run: the current ray.
    #[must_use]
    pub(crate) const fn get_guess_from_simplex(&self) -> Vec3s {
        self.ray
    }

    /// Sets the distance above which GJK stops early; the closest points are then wrong.
    pub(crate) const fn set_distance_early_break(&mut self, dup: f64) {
        self.distance_upper_bound = dup;
    }

    /// Support of the Minkowski difference along `d`.
    pub(crate) fn get_support(
        shape: &mut MinkowskiDiff<'_>,
        d: &Vec3s,
        hint: &mut SupportFuncGuess,
    ) -> SimplexV {
        let (w0, w1) = shape.support(d, hint);
        SimplexV { w0, w1, w: w0 - w1 }
    }

    /// Witness points on shape0 and shape1 and the normal of the separating plane,
    /// pointing from shape0 to shape1.
    #[must_use]
    pub(crate) fn get_witness_points_and_normal(
        &self,
        shape: &MinkowskiDiff<'_>,
    ) -> (Vec3s, Vec3s, Vec3s) {
        let (vs, rank) = self.simplex_vertices();
        let (mut w0, mut w1) = get_closest_points(&vs[..rank]);
        let normal = if (w1 - w0).norm() > crate::collision::kernel::math::DUMMY_PRECISION {
            normalized(&(w1 - w0))
        } else {
            -normalized(&self.ray)
        };
        inflate(shape, &normal, &mut w0, &mut w1);
        (w0, w1, normal)
    }

    fn remove_vertex(&mut self, s: usize) {
        self.simplices[s].rank -= 1;
        self.free_v[self.nfree] = self.simplices[s].vertex[self.simplices[s].rank];
        self.nfree += 1;
    }

    fn append_vertex(
        &mut self,
        shape: &mut MinkowskiDiff<'_>,
        s: usize,
        v: &Vec3s,
        hint: &mut SupportFuncGuess,
    ) {
        self.nfree -= 1;
        let slot = self.free_v[self.nfree];
        let rank = self.simplices[s].rank;
        self.simplices[s].vertex[rank] = slot;
        self.simplices[s].rank += 1;
        self.store_v[slot] = Self::get_support(shape, v, hint);
    }

    fn free(&mut self, vertex: usize) {
        self.free_v[self.nfree] = vertex;
        self.nfree += 1;
    }

    /// Runs GJK from `guess` and `support_hint`.
    #[expect(
        clippy::too_many_lines,
        reason = "one iteration loop whose steps share state"
    )]
    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "kept as in rucoal, where the public signature exempts it"
    )]
    pub(crate) fn evaluate(
        &mut self,
        shape: &mut MinkowskiDiff<'_>,
        guess: &Vec3s,
        support_hint: &SupportFuncGuess,
    ) -> GjkStatus {
        let mut alpha = 0.0;
        self.iterations = 0;
        let swept_sphere_radius = shape.swept_sphere_radius[0] + shape.swept_sphere_radius[1];
        let upper_bound = self.distance_upper_bound + swept_sphere_radius;

        self.free_v = [0, 1, 2, 3];
        self.nfree = 4;
        self.status = GjkStatus::NoCollision;
        self.distance = 0.0;
        self.current = 0;
        self.simplices[self.current].rank = 0;
        self.support_hint = *support_hint;

        let mut rl = guess.norm();
        if rl < self.tolerance {
            self.ray = Vec3s::new(-1.0, 0.0, 0.0);
            rl = 1.0;
        } else {
            self.ray = *guess;
        }

        let mut current_gjk_variant = self.gjk_variant;
        let mut w = self.ray;
        let mut dir = self.ray;
        let normalize_support_direction = shape.normalize_support_direction;
        loop {
            let next = 1 - self.current;
            let curr = self.current;

            // Check A: the origin is near the simplex; EPA must recover the penetration.
            if rl < self.tolerance {
                self.status = GjkStatus::Collision;
                self.distance = rl;
                break;
            }

            #[expect(clippy::cast_precision_loss, reason = "iteration counts are small")]
            let it = self.iterations as f64;
            match current_gjk_variant {
                GjkVariant::DefaultGJK => dir = self.ray,
                GjkVariant::NesterovAcceleration => {
                    // Normalise heuristic for pairs of convex but not strictly convex shapes.
                    if normalize_support_direction {
                        let momentum = (it + 2.0) / (it + 3.0);
                        let y = momentum * self.ray + (1.0 - momentum) * w;
                        let y_norm = y.norm();
                        dir = momentum * dir / dir.norm() + (1.0 - momentum) * y / y_norm;
                    } else {
                        let momentum = (it + 1.0) / (it + 3.0);
                        let y = momentum * self.ray + (1.0 - momentum) * w;
                        dir = momentum * dir + (1.0 - momentum) * y;
                    }
                }
                GjkVariant::PolyakAcceleration => {
                    let momentum = 1.0 / (it + 1.0);
                    dir = momentum * dir + (1.0 - momentum) * self.ray;
                }
            }

            // The ray points away from the origin.
            let mut hint = self.support_hint;
            self.append_vertex(shape, curr, &-dir, &mut hint);
            self.support_hint = hint;

            let cs = self.simplices[curr];
            w = self.store_v[cs.vertex[cs.rank - 1]].w;

            // Check B: no collision if omega > 0.
            let omega = dir.dot(&w) / dir.norm();
            if omega > upper_bound {
                self.distance = omega - swept_sphere_radius;
                self.status = GjkStatus::NoCollisionEarlyStopped;
                break;
            }

            if current_gjk_variant != GjkVariant::DefaultGJK {
                let frank_wolfe_duality_gap = 2.0 * self.ray.dot(&(self.ray - w));
                if frank_wolfe_duality_gap - self.tolerance <= 0.0 {
                    self.remove_vertex(curr);
                    current_gjk_variant = GjkVariant::DefaultGJK;
                    self.iterations_momentum_stop = self.iterations;
                    continue;
                }
            }

            // Check C: the new support is close to the sub-simplex of the ray.
            let cv_check_passed = self.check_convergence(&w, rl, &mut alpha, omega);
            if self.iterations > 0 && cv_check_passed {
                self.remove_vertex(curr);
                if current_gjk_variant != GjkVariant::DefaultGJK {
                    current_gjk_variant = GjkVariant::DefaultGJK;
                    self.iterations_momentum_stop = self.iterations;
                    continue;
                }
                // Converged with rl > tolerance: the penetration is known without EPA.
                self.distance = rl - swept_sphere_radius;
                self.status = if self.distance < self.tolerance {
                    GjkStatus::CollisionWithPenetrationInformation
                } else {
                    GjkStatus::NoCollision
                };
                break;
            }

            let inside = match self.simplices[curr].rank {
                1 => {
                    self.ray = w;
                    self.simplices[next].rank = 1;
                    self.simplices[next].vertex[0] = self.simplices[curr].vertex[0];
                    false
                }
                2 => self.project_line_origin(curr, next),
                3 => self.project_triangle_origin(curr, next),
                _ => self.project_tetrahedra_origin(curr, next),
            };
            debug_assert_eq!(self.nfree + self.simplices[next].rank, 4);
            self.current = next;
            rl = self.ray.norm();
            if inside || rl == 0.0 {
                self.status = GjkStatus::Collision;
                self.distance = rl;
                break;
            }

            self.iterations += 1;
            if self.iterations >= self.max_iterations {
                self.status = GjkStatus::Failed;
            }
            if self.status != GjkStatus::NoCollision {
                break;
            }
        }

        self.simplex = Some(self.current);
        self.status
    }

    /// Convergence check used when the shapes do not collide.
    #[must_use]
    pub(crate) fn check_convergence(
        &self,
        w: &Vec3s,
        rl: f64,
        alpha: &mut f64,
        omega: f64,
    ) -> bool {
        let tol = self.tolerance;
        match self.convergence_criterion {
            GjkConvergenceCriterion::Default => {
                // alpha is the distance to the best separating plane found so far.
                *alpha = alpha.max(omega);
                let diff = rl - *alpha;
                (diff - (tol + tol * rl)) <= 0.0
            }
            GjkConvergenceCriterion::DualityGap => {
                let diff = 2.0 * self.ray.dot(&(self.ray - w));
                match self.convergence_criterion_type {
                    GjkConvergenceCriterionType::Absolute => (diff - tol) <= 0.0,
                    GjkConvergenceCriterionType::Relative => ((diff / tol * rl) - tol * rl) <= 0.0,
                }
            }
            GjkConvergenceCriterion::Hybrid => {
                *alpha = alpha.max(omega);
                let diff = rl * rl - *alpha * *alpha;
                match self.convergence_criterion_type {
                    GjkConvergenceCriterionType::Absolute => (diff - tol) <= 0.0,
                    GjkConvergenceCriterionType::Relative => ((diff / tol * rl) - tol * rl) <= 0.0,
                }
            }
        }
    }

    /// Grows the simplex of the last run into a tetrahedron that encloses the origin,
    /// if possible.
    #[expect(clippy::many_single_char_names, reason = "vertex names of the simplex")]
    pub(crate) fn enclose_origin(&mut self, shape: &mut MinkowskiDiff<'_>) -> bool {
        let Some(s) = self.simplex else {
            return false;
        };
        let mut axis = Vec3s::zeros();
        let mut hint = SupportFuncGuess::zeros();
        let w = |g: &Self, k: usize| g.store_v[g.simplices[s].vertex[k]].w;
        match self.simplices[s].rank {
            1 => {
                for i in 0..3 {
                    axis[i] = 1.0;
                    self.append_vertex(shape, s, &axis, &mut hint);
                    if self.enclose_origin(shape) {
                        return true;
                    }
                    self.remove_vertex(s);
                    axis[i] = -1.0;
                    self.append_vertex(shape, s, &-axis, &mut hint);
                    if self.enclose_origin(shape) {
                        return true;
                    }
                    self.remove_vertex(s);
                    axis[i] = 0.0;
                }
            }
            2 => {
                let d = w(self, 1) - w(self, 0);
                for i in 0..3 {
                    axis[i] = 1.0;
                    let p = d.cross(&axis);
                    if !is_zero(&p) {
                        self.append_vertex(shape, s, &p, &mut hint);
                        if self.enclose_origin(shape) {
                            return true;
                        }
                        self.remove_vertex(s);
                        self.append_vertex(shape, s, &-p, &mut hint);
                        if self.enclose_origin(shape) {
                            return true;
                        }
                        self.remove_vertex(s);
                    }
                    axis[i] = 0.0;
                }
            }
            3 => {
                axis = (w(self, 1) - w(self, 0)).cross(&(w(self, 2) - w(self, 0)));
                if !is_zero(&axis) {
                    self.append_vertex(shape, s, &axis, &mut hint);
                    if self.enclose_origin(shape) {
                        return true;
                    }
                    self.remove_vertex(s);
                    self.append_vertex(shape, s, &-axis, &mut hint);
                    if self.enclose_origin(shape) {
                        return true;
                    }
                    self.remove_vertex(s);
                }
            }
            4 => {
                let (a, b, c, d) = (w(self, 0), w(self, 1), w(self, 2), w(self, 3));
                if triple(&(a - d), &(b - d), &(c - d)).abs() > 0.0 {
                    return true;
                }
            }
            _ => {}
        }
        false
    }

    /// Projects the origin onto segment A B, A being the last vertex added.
    fn project_line_origin(&mut self, curr: usize, next: usize) -> bool {
        let (a, b) = (1, 0);
        let current = self.simplices[curr];
        let pa = self.store_v[current.vertex[a]].w;
        let pb = self.store_v[current.vertex[b]].w;
        let ab = pb - pa;
        let d = ab.dot(&-pa);
        let mut nx = self.simplices[next];
        let mut ray = self.ray;
        let mut inside = false;
        if d == 0.0 {
            // A is the closest to the origin, or the origin itself.
            origin_to_point(&current, a, &pa, &mut nx, &mut ray);
            self.free(current.vertex[b]);
            inside = is_zero(&pa);
        } else if d < 0.0 {
            origin_to_point(&current, a, &pa, &mut nx, &mut ray);
            self.free(current.vertex[b]);
        } else {
            origin_to_segment(&current, a, b, &pa, &pb, &ab, d, &mut nx, &mut ray);
        }
        self.simplices[next] = nx;
        self.ray = ray;
        inside
    }

    /// Projects the origin onto triangle A B C, A being the last vertex added.
    #[expect(clippy::similar_names, reason = "edge names of the triangle")]
    fn project_triangle_origin(&mut self, curr: usize, next: usize) -> bool {
        let (a, b, c) = (2, 1, 0);
        let current = self.simplices[curr];
        let pa = self.store_v[current.vertex[a]].w;
        let pb = self.store_v[current.vertex[b]].w;
        let pc = self.store_v[current.vertex[c]].w;
        let ab = pb - pa;
        let ac = pc - pa;
        let abc = ab.cross(&ac);
        let mut nx = self.simplices[next];
        let mut ray = self.ray;
        let mut inside = false;

        let region_4_or_5 = |g: &mut Self, nx: &mut Simplex, ray: &mut Vec3s| {
            let towards_b = ab.dot(&-pa);
            if towards_b < 0.0 {
                origin_to_point(&current, a, &pa, nx, ray);
                g.free(current.vertex[b]);
            } else {
                origin_to_segment(&current, a, b, &pa, &pb, &ab, towards_b, nx, ray);
            }
            g.free(current.vertex[c]);
        };

        let edge_ac2o = abc.cross(&ac).dot(&-pa);
        if edge_ac2o >= 0.0 {
            let towards_c = ac.dot(&-pa);
            if towards_c >= 0.0 {
                origin_to_segment(&current, a, c, &pa, &pc, &ac, towards_c, &mut nx, &mut ray);
                self.free(current.vertex[b]);
            } else {
                region_4_or_5(self, &mut nx, &mut ray);
            }
        } else {
            let edge_ab2o = ab.cross(&abc).dot(&-pa);
            if edge_ab2o >= 0.0 {
                region_4_or_5(self, &mut nx, &mut ray);
            } else {
                inside =
                    origin_to_triangle(&current, a, b, c, &abc, abc.dot(&-pa), &mut nx, &mut ray);
            }
        }
        self.simplices[next] = nx;
        self.ray = ray;
        inside
    }

    /// Projects the origin onto tetrahedron A B C D, A being the last vertex added.
    ///
    /// The branches were generated from the Voronoi regions of the tetrahedron.
    #[expect(clippy::too_many_lines, reason = "generated decision tree kept as is")]
    #[expect(
        clippy::similar_names,
        reason = "pairwise dot products named by vertex"
    )]
    #[expect(clippy::many_single_char_names, reason = "vertex names")]
    fn project_tetrahedra_origin(&mut self, curr: usize, next: usize) -> bool {
        let (a, b, c, d) = (3, 2, 1, 0);
        let current = self.simplices[curr];
        let pa = self.store_v[current.vertex[a]].w;
        let pb = self.store_v[current.vertex[b]].w;
        let pc = self.store_v[current.vertex[c]].w;
        let pd = self.store_v[current.vertex[d]].w;
        let aa = pa.norm_squared();
        let da = pd.dot(&pa);
        let db = pd.dot(&pb);
        let dc = pd.dot(&pc);
        let dd = pd.dot(&pd);
        let da_aa = da - aa;
        let ca = pc.dot(&pa);
        let cb = pc.dot(&pb);
        let cc = pc.dot(&pc);
        let cd = dc;
        let ca_aa = ca - aa;
        let ba = pb.dot(&pa);
        let bb = pb.dot(&pb);
        let bc = cb;
        let bd = db;
        let ba_aa = ba - aa;
        let ba_ca = ba - ca;
        let ca_da = ca - da;
        let da_ba = da - ba;
        let a_cross_b = pa.cross(&pb);
        let a_cross_c = pa.cross(&pc);

        let mut nx = self.simplices[next];
        let mut ray = self.ray;

        // Regions: the feature of the tetrahedron the origin projects on.
        let region_abc = |g: &mut Self, nx: &mut Simplex, ray: &mut Vec3s| {
            origin_to_triangle(
                &current,
                a,
                b,
                c,
                &(pb - pa).cross(&(pc - pa)),
                -pc.dot(&a_cross_b),
                nx,
                ray,
            );
            g.free(current.vertex[d]);
        };
        let region_acd = |g: &mut Self, nx: &mut Simplex, ray: &mut Vec3s| {
            origin_to_triangle(
                &current,
                a,
                c,
                d,
                &(pc - pa).cross(&(pd - pa)),
                -pd.dot(&a_cross_c),
                nx,
                ray,
            );
            g.free(current.vertex[b]);
        };
        let region_adb = |g: &mut Self, nx: &mut Simplex, ray: &mut Vec3s| {
            origin_to_triangle(
                &current,
                a,
                d,
                b,
                &(pd - pa).cross(&(pb - pa)),
                pd.dot(&a_cross_b),
                nx,
                ray,
            );
            g.free(current.vertex[c]);
        };
        let region_ab = |g: &mut Self, nx: &mut Simplex, ray: &mut Vec3s| {
            origin_to_segment(&current, a, b, &pa, &pb, &(pb - pa), -ba_aa, nx, ray);
            g.free(current.vertex[c]);
            g.free(current.vertex[d]);
        };
        let region_ac = |g: &mut Self, nx: &mut Simplex, ray: &mut Vec3s| {
            origin_to_segment(&current, a, c, &pa, &pc, &(pc - pa), -ca_aa, nx, ray);
            g.free(current.vertex[b]);
            g.free(current.vertex[d]);
        };
        let region_ad = |g: &mut Self, nx: &mut Simplex, ray: &mut Vec3s| {
            origin_to_segment(&current, a, d, &pa, &pd, &(pd - pa), -da_aa, nx, ray);
            g.free(current.vertex[b]);
            g.free(current.vertex[c]);
        };

        // Edge and face tests, named as in the generated tree.
        let a4 = || ba * ba_ca + bb * ca_aa - bc * ba_aa <= 0.0; // (ABC ^ AB).AO >= 0
        let a5 = || ca * ba_ca + cb * ca_aa - cc * ba_aa <= 0.0; // (ABC ^ AC).AO >= 0
        let a6 = || ca * ca_da + cc * da_aa - cd * ca_aa <= 0.0; // (ACD ^ AC).AO >= 0
        let a7 = || da * ca_da + dc * da_aa - dd * ca_aa <= 0.0; // (ACD ^ AD).AO >= 0
        let a8 = || da * da_ba + dd * ba_aa - db * da_aa <= 0.0; // (ADB ^ AD).AO >= 0
        let a9 = || ba * da_ba + bd * ba_aa - bb * da_aa <= 0.0; // (ADB ^ AB).AO >= 0
        let a1 = || pc.dot(&a_cross_b) <= 0.0; // ABC.AO >= 0
        let a2 = || pd.dot(&a_cross_c) <= 0.0; // ACD.AO >= 0
        let a3 = || -pd.dot(&a_cross_b) <= 0.0; // ADB.AO >= 0

        let g = &mut *self;
        let (nx_, ray_) = (&mut nx, &mut ray);
        let mut inside = false;
        if ba_aa <= 0.0 {
            // AB.AO >= 0
            if a3() {
                if a9() {
                    if da_aa <= 0.0 {
                        if a4() {
                            region_abc(g, nx_, ray_);
                        } else {
                            region_ab(g, nx_, ray_);
                        }
                    } else if a4() {
                        if a5() {
                            if a6() {
                                region_acd(g, nx_, ray_);
                            } else {
                                region_ac(g, nx_, ray_);
                            }
                        } else {
                            region_abc(g, nx_, ray_);
                        }
                    } else {
                        region_ab(g, nx_, ray_);
                    }
                } else if a8() {
                    region_adb(g, nx_, ray_);
                } else if a6() {
                    if a7() {
                        region_ad(g, nx_, ray_);
                    } else {
                        region_acd(g, nx_, ray_);
                    }
                } else if a7() {
                    region_ad(g, nx_, ray_);
                } else {
                    region_ac(g, nx_, ray_);
                }
            } else if a1() {
                if a4() {
                    if a5() {
                        if a6() {
                            region_acd(g, nx_, ray_);
                        } else {
                            region_ac(g, nx_, ray_);
                        }
                    } else {
                        region_abc(g, nx_, ray_);
                    }
                } else {
                    region_ab(g, nx_, ray_);
                }
            } else if a2() {
                if a6() {
                    if a7() {
                        region_ad(g, nx_, ray_);
                    } else {
                        region_acd(g, nx_, ray_);
                    }
                } else if ca_aa <= 0.0 {
                    region_ac(g, nx_, ray_);
                } else {
                    region_ad(g, nx_, ray_);
                }
            } else {
                inside = true;
            }
        } else if ca_aa <= 0.0 {
            // AC.AO >= 0
            if a2() {
                if da_aa <= 0.0 {
                    if a6() {
                        if a7() {
                            if a8() {
                                region_adb(g, nx_, ray_);
                            } else {
                                region_ad(g, nx_, ray_);
                            }
                        } else {
                            region_acd(g, nx_, ray_);
                        }
                    } else if a5() {
                        region_ac(g, nx_, ray_);
                    } else {
                        region_abc(g, nx_, ray_);
                    }
                } else if a5() {
                    if a6() {
                        region_acd(g, nx_, ray_);
                    } else {
                        region_ac(g, nx_, ray_);
                    }
                } else if a1() {
                    region_abc(g, nx_, ray_);
                } else {
                    region_acd(g, nx_, ray_);
                }
            } else if a1() {
                if a5() {
                    region_ac(g, nx_, ray_);
                } else {
                    region_abc(g, nx_, ray_);
                }
            } else if a3() {
                if a8() {
                    region_adb(g, nx_, ray_);
                } else {
                    region_ad(g, nx_, ray_);
                }
            } else {
                inside = true;
            }
        } else if da_aa <= 0.0 {
            // AD.AO >= 0
            if a3() {
                if a7() {
                    if a8() {
                        region_adb(g, nx_, ray_);
                    } else {
                        region_ad(g, nx_, ray_);
                    }
                } else if a2() {
                    region_acd(g, nx_, ray_);
                } else {
                    region_adb(g, nx_, ray_);
                }
            } else if a2() {
                if a7() {
                    region_ad(g, nx_, ray_);
                } else {
                    region_acd(g, nx_, ray_);
                }
            } else {
                inside = true;
            }
        } else {
            origin_to_point(&current, a, &pa, nx_, ray_);
            g.free(current.vertex[b]);
            g.free(current.vertex[c]);
            g.free(current.vertex[d]);
        }

        if inside {
            ray = Vec3s::zeros();
            nx.vertex = [
                current.vertex[d],
                current.vertex[c],
                current.vertex[b],
                current.vertex[a],
            ];
            nx.rank = 4;
        }
        self.simplices[next] = nx;
        self.ray = ray;
        inside
    }
}

/// Status of EPA; the low bit tells valid from failed results.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub(crate) enum EpaStatus {
    /// EPA has not run.
    #[default]
    DidNotRun = -1,
    /// EPA ran out of iterations.
    Failed = 0,
    /// Valid result.
    Valid = 1,
    /// Converged to the tolerance.
    AccuracyReached = 1 << 1 | 1,
    /// A face of the polytope degenerated.
    Degenerated = 1 << 1,
    /// A face of the polytope lay on the wrong side of the origin.
    NonConvex = 2 << 1,
    /// The polytope became invalid.
    InvalidHull = 3 << 1,
    /// No face storage left.
    OutOfFaces = 4 << 1,
    /// No vertex storage left.
    OutOfVertices = 5 << 1,
    /// The GJK simplex was a single point: the shapes touch.
    FallBack = 6 << 1,
}

/// Face of the EPA polytope; faces form linked lists by index.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SimplexFace {
    /// Unit outward normal.
    pub(crate) n: Vec3s,
    /// Distance of the face plane to the origin.
    pub(crate) d: f64,
    /// True if the origin does not project inside the face.
    pub(crate) ignore: bool,
    /// Vertex indices into the vertex storage.
    pub(crate) vertex_id: [usize; 3],
    /// The three adjacent faces.
    pub(crate) adjacent_faces: [usize; 3],
    /// Previous face in the list.
    pub(crate) prev_face: Option<usize>,
    /// Next face in the list.
    pub(crate) next_face: Option<usize>,
    /// The `i`-th adjacent face is bound along its `adjacent_edge[i]`-th edge.
    pub(crate) adjacent_edge: [usize; 3],
    /// Expansion pass that last visited the face.
    pub(crate) pass: usize,
}

/// Linked list of faces, by index into the face storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SimplexFaceList {
    root: Option<usize>,
    count: usize,
}

impl SimplexFaceList {
    fn append(&mut self, fc: &mut [SimplexFace], face: usize) {
        fc[face].prev_face = None;
        fc[face].next_face = self.root;
        if let Some(r) = self.root {
            fc[r].prev_face = Some(face);
        }
        self.root = Some(face);
        self.count += 1;
    }

    fn remove(&mut self, fc: &mut [SimplexFace], face: usize) {
        let (prev, next) = (fc[face].prev_face, fc[face].next_face);
        if let Some(n) = next {
            fc[n].prev_face = prev;
        }
        if let Some(p) = prev {
            fc[p].next_face = next;
        }
        if self.root == Some(face) {
            self.root = next;
        }
        self.count -= 1;
    }
}

/// Faces added around the new support point while expanding the polytope.
#[derive(Clone, Copy, Debug, Default)]
struct SimplexHorizon {
    current_face: Option<usize>,
    first_face: Option<usize>,
    num_faces: usize,
}

/// Binds face `fa` along its edge `ea` to face `fb` along its edge `eb`.
fn bind(fc: &mut [SimplexFace], fa: usize, ea: usize, fb: usize, eb: usize) {
    fc[fa].adjacent_edge[ea] = eb;
    fc[fa].adjacent_faces[ea] = fb;
    fc[fb].adjacent_edge[eb] = ea;
    fc[fb].adjacent_faces[eb] = fa;
}

/// Vertex and face storage of an EPA no longer used.
type Storage = (Vec<SimplexV>, Vec<SimplexFace>);

/// Largest face storage kept for reuse, that of 1024 iterations (about 0.4 MB with its
/// vertices), so a single query with a huge iteration limit does not pin its storage to
/// the thread.
const SPARE_STORAGE_MAX_FACES: usize = 2 * 1024 + 4;

thread_local! {
    /// Storage of the last EPA dropped on this thread. Every query builds its own solver,
    /// and filling fresh storage cost about as much as a short EPA run. A run overwrites
    /// every entry it reads, so leftover contents do not change results.
    static SPARE_STORAGE: Cell<Storage> = const { Cell::new((Vec::new(), Vec::new())) };
}

/// EPA algorithm.
#[derive(Clone, Debug)]
pub(crate) struct Epa {
    /// Status of the last run.
    pub(crate) status: EpaStatus,
    /// Vertices of the face closest to the origin (1 in the fall-back case).
    pub(crate) result: Vec<SimplexV>,
    /// Normal of the closest face, pointing from shape0 to shape1.
    pub(crate) normal: Vec3s,
    /// Support function hints of both shapes.
    pub(crate) support_hint: SupportFuncGuess,
    /// Penetration depth, including the swept-sphere radii.
    pub(crate) depth: f64,
    closest_face: Option<usize>,
    max_iterations: usize,
    tolerance: f64,
    sv_store: Vec<SimplexV>,
    fc_store: Vec<SimplexFace>,
    hull: SimplexFaceList,
    /// Faces returned by the hull, reused first, newest first.
    stock: SimplexFaceList,
    /// Faces from this index on were never used since the last reset; together with
    /// `stock` they form the free faces, without linking them all up front.
    fresh_face: usize,
    num_vertices: usize,
    iterations: usize,
    /// Whether the storage is sized for the last reset; deferred
    /// to the first run, as most solvers never need EPA.
    storage_ready: bool,
}

impl Drop for Epa {
    fn drop(&mut self) {
        if self.fc_store.capacity() == 0 || self.fc_store.capacity() > SPARE_STORAGE_MAX_FACES {
            return;
        }
        let storage = (
            std::mem::take(&mut self.sv_store),
            std::mem::take(&mut self.fc_store),
        );
        // Fails only while the thread exits, when the storage is freed instead.
        let _ = SPARE_STORAGE.try_with(|spare| spare.set(storage));
    }
}

impl Epa {
    /// EPA with at most `max_iterations` iterations and precision `tolerance`.
    #[must_use]
    #[inline]
    pub(crate) fn new(max_iterations: usize, tolerance: f64) -> Self {
        let mut epa = Self {
            status: EpaStatus::DidNotRun,
            result: Vec::new(),
            normal: Vec3s::zeros(),
            support_hint: SupportFuncGuess::zeros(),
            depth: 0.0,
            closest_face: None,
            max_iterations,
            tolerance,
            sv_store: Vec::new(),
            fc_store: Vec::new(),
            hull: SimplexFaceList::default(),
            stock: SimplexFaceList::default(),
            fresh_face: 0,
            num_vertices: 0,
            iterations: 0,
            storage_ready: false,
        };
        epa.reset(max_iterations, tolerance);
        epa
    }

    /// Size of the vertex storage for the current iteration limit: each iteration adds
    /// 1 vertex and 2 faces to the initial tetrahedron.
    #[must_use]
    pub(crate) const fn get_num_max_vertices(&self) -> usize {
        self.max_iterations + 4
    }

    /// Size of the face storage for the current iteration limit.
    #[must_use]
    pub(crate) const fn get_num_max_faces(&self) -> usize {
        2 * self.max_iterations + 4
    }

    /// Number of vertices of the polytope of the last run.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) const fn get_num_vertices(&self) -> usize {
        self.num_vertices
    }

    /// Number of faces of the polytope of the last run.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by the carried-over rucoal tests; no public query needs it yet"
        )
    )]
    pub(crate) const fn get_num_faces(&self) -> usize {
        self.hull.count
    }

    /// Prepares a new run with storage for `max_iterations`.
    pub(crate) fn reset(&mut self, max_iterations: usize, tolerance: f64) {
        self.max_iterations = max_iterations;
        self.tolerance = tolerance;
        self.status = EpaStatus::DidNotRun;
        self.normal = Vec3s::zeros();
        self.support_hint = SupportFuncGuess::zeros();
        self.depth = 0.0;
        self.closest_face = None;
        self.result.clear();
        self.hull = SimplexFaceList::default();
        self.num_vertices = 0;
        self.stock = SimplexFaceList::default();
        self.fresh_face = 0;
        self.iterations = 0;
        self.storage_ready = false;
    }

    /// Sizes the storage, once per reset; storage never sized before is taken from the
    /// last EPA dropped on this thread.
    fn prepare_storage(&mut self) {
        if self.storage_ready {
            return;
        }
        self.storage_ready = true;
        if self.fc_store.capacity() == 0 && self.sv_store.capacity() == 0 {
            // Fails only while the thread exits, when fresh storage is allocated instead.
            (self.sv_store, self.fc_store) = SPARE_STORAGE.try_with(Cell::take).unwrap_or_default();
        }
        self.sv_store
            .resize(self.get_num_max_vertices(), SimplexV::default());
        self.fc_store
            .resize(self.get_num_max_faces(), SimplexFace::default());
    }

    /// Takes a free face: the last one returned, else the lowest never used.
    fn take_face(&mut self) -> Option<usize> {
        if let Some(face) = self.stock.root {
            self.stock.remove(&mut self.fc_store, face);
            return Some(face);
        }
        let face = self.fresh_face;
        if face < self.fc_store.len() {
            self.fresh_face += 1;
            return Some(face);
        }
        None
    }

    /// Adds face `a b c` to the polytope; flags it ignored if the origin does not
    /// project inside it.
    fn new_face(&mut self, id_a: usize, id_b: usize, id_c: usize, force: bool) -> Option<usize> {
        let Some(face) = self.take_face() else {
            self.status = EpaStatus::OutOfFaces;
            return None;
        };
        self.hull.append(&mut self.fc_store, face);
        let (a, b, c) = (
            self.sv_store[id_a].w,
            self.sv_store[id_b].w,
            self.sv_store[id_c].w,
        );
        let tol = self.tolerance;
        let f = &mut self.fc_store[face];
        f.pass = 0;
        f.vertex_id = [id_a, id_b, id_c];
        f.n = (b - a).cross(&(c - a));
        if f.n.norm() > f64::EPSILON {
            f.n = normalized(&f.n);
            let a_dot_nab = a.dot(&(b - a).cross(&f.n));
            let b_dot_nbc = b.dot(&(c - b).cross(&f.n));
            let c_dot_nca = c.dot(&(a - c).cross(&f.n));
            if a_dot_nab >= -tol && b_dot_nbc >= -tol && c_dot_nca >= -tol {
                f.d = a.dot(&f.n);
                f.ignore = false;
            } else {
                f.d = f64::MAX;
                f.ignore = true;
            }
            // The initial tetrahedron is forced: GJK may stop near the origin without
            // enclosing it, and EPA still projects correctly.
            if f.d >= -tol || force {
                return Some(face);
            }
            self.status = EpaStatus::NonConvex;
        } else {
            self.status = EpaStatus::Degenerated;
        }
        self.hull.remove(&mut self.fc_store, face);
        self.stock.append(&mut self.fc_store, face);
        None
    }

    /// Face of the hull closest to the origin, among faces not ignored.
    fn find_closest_face(&self) -> Option<usize> {
        let mut min_face = self.hull.root;
        let mut min_sqd = f64::MAX;
        let mut f = self.hull.root;
        while let Some(i) = f {
            let face = &self.fc_store[i];
            if !face.ignore {
                let sqd = face.d * face.d;
                if sqd < min_sqd {
                    min_face = Some(i);
                    min_sqd = sqd;
                }
            }
            f = face.next_face;
        }
        min_face
    }

    /// Runs EPA from the final simplex of `gjk`, which must have run on `shape`.
    pub(crate) fn evaluate(
        &mut self,
        gjk: &mut Gjk,
        shape: &mut MinkowskiDiff<'_>,
        guess: &Vec3s,
    ) -> EpaStatus {
        self.prepare_storage();
        self.support_hint = gjk.support_hint;
        let enclosed_origin = gjk.enclose_origin(shape);
        let sidx = gjk.simplex.unwrap_or(gjk.current);
        if gjk.simplices[sidx].rank > 1 && enclosed_origin {
            while let Some(f) = self.hull.root {
                self.hull.remove(&mut self.fc_store, f);
                self.stock.append(&mut self.fc_store, f);
            }
            self.status = EpaStatus::Valid;
            self.num_vertices = 0;

            // Normals of the tetrahedron must point outwards.
            let wv = |k: usize| gjk.store_v[gjk.simplices[sidx].vertex[k]].w;
            if (wv(0) - wv(3)).dot(&(wv(1) - wv(3)).cross(&(wv(2) - wv(3)))) < 0.0 {
                gjk.simplices[sidx].vertex.swap(0, 1);
            }
            for i in 0..4 {
                self.sv_store[self.num_vertices] = gjk.store_v[gjk.simplices[sidx].vertex[i]];
                self.num_vertices += 1;
            }

            let tetrahedron = [
                self.new_face(0, 1, 2, true),
                self.new_face(1, 0, 3, true),
                self.new_face(2, 1, 3, true),
                self.new_face(0, 2, 3, true),
            ];
            if let [Some(t0), Some(t1), Some(t2), Some(t3)] = tetrahedron
                && self.hull.count == 4
            {
                return self.expand_polytope(shape, [t0, t1, t2, t3]);
            }
        }

        // Fall back when the GJK simplex is a single point: that point is the origin.
        self.status = EpaStatus::FallBack;
        let mut normal = -guess;
        let nl = normal.norm();
        if nl > 0.0 {
            normal /= nl;
        } else {
            normal = Vec3s::new(1.0, 0.0, 0.0);
        }
        self.normal = normal;
        self.depth = 0.0;
        self.result.clear();
        self.result.push(gjk.store_v[gjk.simplices[sidx].vertex[0]]);
        self.status
    }

    /// Main loop of EPA, from the initial tetrahedron `t`.
    fn expand_polytope(&mut self, shape: &mut MinkowskiDiff<'_>, t: [usize; 4]) -> EpaStatus {
        let fc = &mut self.fc_store;
        bind(fc, t[0], 0, t[1], 0);
        bind(fc, t[0], 1, t[2], 0);
        bind(fc, t[0], 2, t[3], 0);
        bind(fc, t[1], 1, t[3], 2);
        bind(fc, t[1], 2, t[2], 1);
        bind(fc, t[2], 2, t[3], 1);

        let mut closest = self.find_closest_face().unwrap_or(t[0]);
        self.closest_face = Some(closest);
        let mut outer = self.fc_store[closest];

        self.status = EpaStatus::Valid;
        self.iterations = 0;
        let mut pass = 0;
        let tol = self.tolerance;
        while self.iterations < self.max_iterations {
            if self.num_vertices >= self.sv_store.len() {
                self.status = EpaStatus::OutOfVertices;
                break;
            }

            // Step 1: support point along the normal of the closest face.
            let mut horizon = SimplexHorizon::default();
            let id_w = self.num_vertices;
            self.num_vertices += 1;
            let mut valid = true;
            pass += 1;
            self.fc_store[closest].pass = pass;
            let mut hint = self.support_hint;
            let w = Gjk::get_support(shape, &self.fc_store[closest].n, &mut hint);
            self.support_hint = hint;
            self.sv_store[id_w] = w;

            // Step 2: convergence. `fdist` bounds the depth still to gain from `w`.
            let cf = self.fc_store[closest];
            let vf1 = self.sv_store[cf.vertex_id[0]].w;
            let vf2 = self.sv_store[cf.vertex_id[1]].w;
            let vf3 = self.sv_store[cf.vertex_id[2]].w;
            let fdist = cf.n.dot(&(w.w - vf1));
            let wnorm = w.w.norm();
            if fdist <= tol + tol * wnorm {
                self.status = EpaStatus::AccuracyReached;
                break;
            }
            // Expanding assumes `w` is not a vertex of the face.
            if (w.w - vf1).norm() <= tol + tol * wnorm
                || (w.w - vf2).norm() <= tol + tol * wnorm
                || (w.w - vf3).norm() <= tol + tol * wnorm
            {
                self.status = EpaStatus::AccuracyReached;
                break;
            }

            // Step 3: expand the polytope.
            for j in 0..3 {
                if !valid {
                    break;
                }
                let cf = self.fc_store[closest];
                valid &= self.expand(
                    pass,
                    &w,
                    cf.adjacent_faces[j],
                    cf.adjacent_edge[j],
                    &mut horizon,
                );
            }
            let (Some(first), Some(cur)) = (horizon.first_face, horizon.current_face) else {
                break;
            };
            if !valid || horizon.num_faces < 3 {
                break;
            }
            bind(&mut self.fc_store, first, 2, cur, 1);
            self.hull.remove(&mut self.fc_store, closest);
            self.stock.append(&mut self.fc_store, closest);
            closest = self.find_closest_face().unwrap_or(closest);
            self.closest_face = Some(closest);
            outer = self.fc_store[closest];
            self.iterations += 1;
        }

        if self.iterations >= self.max_iterations {
            self.status = EpaStatus::Failed;
        }
        self.normal = outer.n;
        self.depth = outer.d + shape.swept_sphere_radius[0] + shape.swept_sphere_radius[1];
        self.result.clear();
        self.result
            .extend(outer.vertex_id.iter().map(|&i| self.sv_store[i]));
        self.status
    }

    /// Connects the new support `w` to edge `e` of face `f`, removing `f` if `w` is
    /// above it.
    fn expand(
        &mut self,
        pass: usize,
        w: &SimplexV,
        f: usize,
        e: usize,
        horizon: &mut SimplexHorizon,
    ) -> bool {
        const NEXTI: [usize; 3] = [1, 2, 0];
        const PREVI: [usize; 3] = [2, 0, 1];
        let id_w = self.num_vertices - 1;

        if self.fc_store[f].pass == pass {
            self.status = EpaStatus::InvalidHull;
            return false;
        }

        let e1 = NEXTI[e];
        // Going through the first case is safer under rounding: expanding can loop
        // forever on a very flat Minkowski difference.
        let dummy_precision = 3.0 * f64::EPSILON.sqrt();
        let face = self.fc_store[f];
        let vf = self.sv_store[face.vertex_id[e]].w;
        if face.n.dot(&(w.w - vf)) < dummy_precision {
            // Case 1: `w` is below `f`; `f` stays and a new face joins its edge `e`.
            let Some(new_face) = self.new_face(face.vertex_id[e1], face.vertex_id[e], id_w, false)
            else {
                return false;
            };
            bind(&mut self.fc_store, new_face, 0, f, e);
            if let Some(cur) = horizon.current_face {
                bind(&mut self.fc_store, new_face, 2, cur, 1);
            } else {
                horizon.first_face = Some(new_face);
            }
            horizon.current_face = Some(new_face);
            horizon.num_faces += 1;
            return true;
        }

        // Case 2: `w` is above `f`; `f` goes and its two other edges are expanded.
        let e2 = PREVI[e];
        self.fc_store[f].pass = pass;
        if self.expand(
            pass,
            w,
            face.adjacent_faces[e1],
            face.adjacent_edge[e1],
            horizon,
        ) && self.expand(
            pass,
            w,
            face.adjacent_faces[e2],
            face.adjacent_edge[e2],
            horizon,
        ) {
            self.hull.remove(&mut self.fc_store, f);
            self.stock.append(&mut self.fc_store, f);
            return true;
        }
        false
    }

    /// Witness points on shape0 and shape1 and the normal, pointing from shape0 to
    /// shape1, corrected for the swept-sphere radii.
    #[must_use]
    pub(crate) fn get_witness_points_and_normal(
        &self,
        shape: &MinkowskiDiff<'_>,
    ) -> (Vec3s, Vec3s, Vec3s) {
        let (mut w0, mut w1) = get_closest_points(&self.result);
        let normal = if (w0 - w1).norm() > crate::collision::kernel::math::DUMMY_PRECISION {
            if self.depth >= 0.0 {
                normalized(&(w0 - w1))
            } else {
                normalized(&(w1 - w0))
            }
        } else {
            self.normal
        };
        inflate(shape, &normal, &mut w0, &mut w1);
        (w0, w1, normal)
    }
}

/// Distance of two shapes by GJK alone, for tests.
#[cfg(test)]
pub(crate) fn gjk_distance(
    s0: crate::collision::kernel::narrowphase::support_functions::ShapeRef<'_>,
    s1: crate::collision::kernel::narrowphase::support_functions::ShapeRef<'_>,
    tf1: &crate::collision::kernel::math::Transform3s,
) -> f64 {
    let mut md = MinkowskiDiff::new(
        s0,
        s1,
        &crate::collision::kernel::math::Transform3s::identity(),
        tf1,
        crate::collision::kernel::narrowphase::support_functions::SupportOptions::NoSweptSphere,
    );
    let mut gjk = Gjk::new(128, 1e-6);
    gjk.evaluate(&mut md, &Vec3s::x(), &SupportFuncGuess::zeros());
    gjk.distance
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::kernel::math::Transform3s;
    use crate::collision::kernel::narrowphase::support_functions::{ShapeRef, SupportOptions};
    use crate::collision::kernel::shape::{Box, Ellipsoid, Sphere};

    #[test]
    fn separated_boxes() {
        let b = Box::new(1.0, 1.0, 1.0);
        let tf = Transform3s::from_translation(Vec3s::new(3.0, 0.2, 0.0));
        let d = gjk_distance(ShapeRef::Box(&b), ShapeRef::Box(&b), &tf);
        assert!((d - 2.0).abs() < 1e-6);
    }

    #[test]
    fn every_variant_and_criterion_converges() {
        let e = Ellipsoid::new(0.5, 0.3, 0.4);
        let s = Sphere::new(0.2);
        let tf = Transform3s::from_translation(Vec3s::new(1.0, 0.5, -0.3));
        for variant in [
            GjkVariant::DefaultGJK,
            GjkVariant::PolyakAcceleration,
            GjkVariant::NesterovAcceleration,
        ] {
            for (crit, ty) in [
                (
                    GjkConvergenceCriterion::Default,
                    GjkConvergenceCriterionType::Relative,
                ),
                (
                    GjkConvergenceCriterion::DualityGap,
                    GjkConvergenceCriterionType::Absolute,
                ),
                (
                    GjkConvergenceCriterion::DualityGap,
                    GjkConvergenceCriterionType::Relative,
                ),
                (
                    GjkConvergenceCriterion::Hybrid,
                    GjkConvergenceCriterionType::Absolute,
                ),
                (
                    GjkConvergenceCriterion::Hybrid,
                    GjkConvergenceCriterionType::Relative,
                ),
            ] {
                let mut md = MinkowskiDiff::new(
                    ShapeRef::Ellipsoid(&e),
                    ShapeRef::Sphere(&s),
                    &Transform3s::identity(),
                    &tf,
                    SupportOptions::NoSweptSphere,
                );
                let mut gjk = Gjk::new(128, 1e-8);
                gjk.gjk_variant = variant;
                gjk.convergence_criterion = crit;
                gjk.convergence_criterion_type = ty;
                let st = gjk.evaluate(&mut md, &Vec3s::x(), &SupportFuncGuess::zeros());
                assert_eq!(st, GjkStatus::NoCollision, "{variant:?} {crit:?} {ty:?}");
                let (w0, w1, n) = gjk.get_witness_points_and_normal(&md);
                assert!(((w1 - w0).norm() - gjk.distance).abs() < 1e-4);
                assert!((n.norm() - 1.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn epa_finds_box_penetration() {
        let b = Box::new(1.0, 1.0, 1.0);
        let tf = Transform3s::from_translation(Vec3s::new(0.8, 0.1, 0.05));
        let mut md = MinkowskiDiff::new(
            ShapeRef::Box(&b),
            ShapeRef::Box(&b),
            &Transform3s::identity(),
            &tf,
            SupportOptions::NoSweptSphere,
        );
        let mut gjk = Gjk::new(128, 1e-6);
        let guess = Vec3s::x();
        assert_eq!(
            gjk.evaluate(&mut md, &guess, &SupportFuncGuess::zeros()),
            GjkStatus::Collision
        );
        let mut epa = Epa::new(64, 1e-6);
        let st = epa.evaluate(&mut gjk, &mut md, &-guess);
        assert_eq!(st, EpaStatus::AccuracyReached);
        assert!((epa.depth - 0.2).abs() < 1e-6);
        assert!((epa.normal - Vec3s::x()).norm() < 1e-6);
        assert!(epa.get_num_faces() >= 4 && epa.get_num_vertices() >= 4);
    }

    #[test]
    fn epa_reuses_storage_of_dropped_epa() {
        let b = Box::new(1.0, 1.0, 1.0);
        let tf = Transform3s::from_translation(Vec3s::new(0.8, 0.1, 0.05));
        let mut md = MinkowskiDiff::new(
            ShapeRef::Box(&b),
            ShapeRef::Box(&b),
            &Transform3s::identity(),
            &tf,
            SupportOptions::NoSweptSphere,
        );
        let guess = Vec3s::x();
        let mut run = |max_iterations: usize| {
            let mut gjk = Gjk::new(128, 1e-6);
            gjk.evaluate(&mut md, &guess, &SupportFuncGuess::zeros());
            let mut epa = Epa::new(max_iterations, 1e-6);
            epa.evaluate(&mut gjk, &mut md, &-guess);
            let storage = epa.fc_store.as_ptr();
            (
                (epa.status, epa.depth, epa.normal, epa.result.clone()),
                storage,
            )
        };
        let (first, storage) = run(64);
        let (second, reused) = run(64);
        assert_eq!(first, second);
        assert_eq!(storage, reused);
        let (fewer, _) = run(1);
        let (again, _) = run(64);
        assert_eq!(first, again);
        assert_ne!(first.0, fewer.0);
    }

    #[test]
    fn take_face_reuses_returned_faces_first() {
        let mut epa = Epa::new(1, 1e-6);
        epa.prepare_storage();
        let take = |n: usize, epa: &mut Epa| (0..n).map(|_| epa.take_face()).collect::<Vec<_>>();
        assert_eq!(take(3, &mut epa), [Some(0), Some(1), Some(2)]);
        epa.stock.append(&mut epa.fc_store, 1);
        epa.stock.append(&mut epa.fc_store, 0);
        let rest = [Some(0), Some(1), Some(3), Some(4), Some(5), None];
        assert_eq!(take(6, &mut epa), rest);
        epa.reset(1, 1e-6);
        epa.prepare_storage();
        assert_eq!(epa.take_face(), Some(0));
    }

    #[test]
    fn epa_storage_deferred_to_run() {
        let b = Box::new(1.0, 1.0, 1.0);
        let tf = Transform3s::from_translation(Vec3s::new(0.8, 0.1, 0.05));
        let mut md = MinkowskiDiff::new(
            ShapeRef::Box(&b),
            ShapeRef::Box(&b),
            &Transform3s::identity(),
            &tf,
            SupportOptions::NoSweptSphere,
        );
        let guess = Vec3s::x();
        let mut epa = Epa::new(64, 1e-6);
        assert!(epa.sv_store.is_empty() && epa.fc_store.is_empty());
        assert_eq!(
            (epa.get_num_max_vertices(), epa.get_num_max_faces()),
            (68, 132)
        );
        let mut runs = Vec::new();
        for max_iterations in [64, 64, 8, 64] {
            let mut gjk = Gjk::new(128, 1e-6);
            gjk.evaluate(&mut md, &guess, &SupportFuncGuess::zeros());
            epa.reset(max_iterations, 1e-6);
            epa.evaluate(&mut gjk, &mut md, &-guess);
            assert_eq!(epa.sv_store.len(), max_iterations + 4);
            assert_eq!(epa.fc_store.len(), 2 * max_iterations + 4);
            runs.push((epa.status, epa.depth, epa.normal, epa.get_num_faces()));
        }
        assert_eq!(runs[0], runs[1]);
        assert_eq!(runs[0], runs[3]);
    }

    /// Depth of two penetrating boxes found by a fresh solver with `max_iterations`.
    fn box_penetration_depth(max_iterations: usize) -> f64 {
        let b = Box::new(1.0, 1.0, 1.0);
        let tf = Transform3s::from_translation(Vec3s::new(0.8, 0.1, 0.05));
        let mut md = MinkowskiDiff::new(
            ShapeRef::Box(&b),
            ShapeRef::Box(&b),
            &Transform3s::identity(),
            &tf,
            SupportOptions::NoSweptSphere,
        );
        let mut gjk = Gjk::new(128, 1e-6);
        gjk.evaluate(&mut md, &Vec3s::x(), &SupportFuncGuess::zeros());
        let mut epa = Epa::new(max_iterations, 1e-6);
        epa.evaluate(&mut gjk, &mut md, &-Vec3s::x());
        epa.depth
    }

    #[test]
    fn epa_runs_while_thread_storage_is_destroyed() {
        struct QueryOnExit;
        impl Drop for QueryOnExit {
            fn drop(&mut self) {
                assert!((box_penetration_depth(64) - 0.2).abs() < 1e-6);
            }
        }
        thread_local! {
            static QUERY_ON_EXIT: QueryOnExit = const { QueryOnExit };
        }
        // Registered before the spare storage, so destroyed after it on this platform.
        let thread = std::thread::spawn(|| {
            QUERY_ON_EXIT.with(|_| ());
            box_penetration_depth(64);
        });
        assert!(thread.join().is_ok());
    }

    #[test]
    fn epa_keeps_only_bounded_storage_for_reuse() {
        let spare_faces = || {
            SPARE_STORAGE.with(|spare| {
                let storage = spare.take();
                let faces = storage.1.capacity();
                spare.set(storage);
                faces
            })
        };
        let depth = box_penetration_depth(64);
        assert_eq!(spare_faces(), 2 * 64 + 4);
        assert_eq!(box_penetration_depth(100_000), depth);
        assert_eq!(spare_faces(), 0);
        let largest = (SPARE_STORAGE_MAX_FACES - 4) / 2;
        assert_eq!(box_penetration_depth(largest), depth);
        assert_eq!(spare_faces(), SPARE_STORAGE_MAX_FACES);
        assert_eq!(box_penetration_depth(largest + 1), depth);
        assert_eq!(spare_faces(), 0);
        assert_eq!(box_penetration_depth(64), depth);
        assert_eq!(spare_faces(), 2 * 64 + 4);
    }

    #[test]
    fn take_face_matches_prefilled_stock_in_any_sequence() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            usize::try_from(seed % u64::try_from(n).unwrap_or(1)).unwrap_or(0)
        };
        for max_iterations in [0, 1, 5, 20] {
            let mut epa = Epa::new(max_iterations, 1e-6);
            for _ in 0..3 {
                epa.reset(max_iterations, 1e-6);
                epa.prepare_storage();
                // Every face linked up front, lowest on top, returned faces pushed on top.
                let mut stock: Vec<usize> = (0..epa.get_num_max_faces()).rev().collect();
                let mut taken = Vec::new();
                for _ in 0..200 {
                    if taken.is_empty() || next(3) > 0 {
                        let face = epa.take_face();
                        assert_eq!(face, stock.pop());
                        taken.extend(face);
                    } else {
                        let face = taken.swap_remove(next(taken.len()));
                        epa.stock.append(&mut epa.fc_store, face);
                        stock.push(face);
                    }
                }
            }
        }
    }
}
