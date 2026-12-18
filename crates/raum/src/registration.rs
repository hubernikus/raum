// Derived from small_gicp 1.0.1 (MIT), https://github.com/koide3/small_gicp include/small_gicp/{registration,factors,ann/gaussian_voxelmap.hpp,util/lie.hpp}.
// Copyright (c) 2024 Kenji Koide.
// Derived from Open3D 0.20.0 (MIT), https://github.com/isl-org/Open3D cpp/open3d/pipelines/registration.
// Copyright (c) 2018-2026 www.open3d.org.

//! Local rigid registration: point-to-point ICP, point-to-plane ICP, generalized ICP (GICP),
//! voxelized GICP (VGICP), symmetric ICP, colored ICP and the normal distributions transform
//! (NDT), with robust kernels and degeneracy handling.
//!
//! [`icp`] finds the transform `T` that maps the source onto the target (`T * source ≈
//! target`, `small_gicp`'s `T_target_source`, `Open3D`'s `transformation`), starting from an
//! initial guess. Every method runs the same loop: find correspondences at the current pose,
//! linearise the error of each, then take one step of the optimizer, until a convergence
//! criterion holds or [`Settings::max_iterations`] steps were taken. [`IcpTarget`] builds the
//! search structure of a target once for many registrations with [`icp_to`].
//!
//! # Methods
//! Each correspondence of source point `p` to target `q` has the residual
//! `d = q - T p` and an information matrix `Ω`; its squared error is `m = dᵀ Ω d`.
//! - [`Method::PointToPoint`]: `Ω = I`.
//! - [`Method::PointToPlane`]: `Ω = n nᵀ` with the target normal `n`, so `m = (n · d)²`, as
//!   `Open3D`. `small_gicp`'s `PLANE_ICP` minimises `Σ_k (n_k d_k)²` instead (an element-wise
//!   product), whose optimum differs slightly from the point-to-plane distance on noisy data.
//! - [`Method::Gicp`]: `Ω = (C_q + R C_p Rᵀ)⁻¹` with the source and target covariances, as
//!   `small_gicp`'s `GICPFactor`. Estimate them with
//!   [`estimate_covariances`] and [`Regularization::Plane`], or with [`preprocess`].
//! - [`Method::Vgicp`]: GICP against a voxel map of the target, one Gaussian per voxel with the
//!   mean of its points and the mean of their covariances, as `small_gicp`'s
//!   `GaussianVoxelMap`. A source point corresponds to the voxel among those searched whose
//!   mean is nearest.
//! - [`Method::Symmetric`]: Rusinkiewicz 2019's symmetric objective, `m = (n · d)²` with the
//!   sum of the target normal and the rotated source normal (their difference when opposed,
//!   unnormalized), as `Open3D`'s `TransformationEstimationSymmetric`. The rotation of each
//!   linearization acts about the midpoint of each pair (the paper's half rotation of both
//!   sides), so steps vanish at `Open3D`'s optimum; the steps themselves are this loop's.
//! - [`Method::Colored`]: Park et al. 2017, as `Open3D`'s `registration_colored_icp`: two
//!   residuals per correspondence, `sqrt(λ) n · d` and `sqrt(1 - λ)` times the intensity
//!   difference to the target's linear intensity model in its tangent plane. Intensity is the
//!   mean of the color channels; each target point's intensity gradient is fitted to its at
//!   most 30 neighbors within twice the correspondence distance. The kernel weighs each
//!   residual on its own, as `Open3D`.
//! - [`Method::Ndt`]: Magnusson 2009's point-to-distribution distance, `Ω = Σ⁻¹` with the
//!   sample covariance `Σ` of the target points in a voxel of at least 6 points, its
//!   eigenvalues raised to 1e-3 of the largest (`Open3D`'s `registration_ndt` defaults). A
//!   source point corresponds to the voxel with the smallest Mahalanobis distance among those
//!   searched whose mean lies within the correspondence distance; `Open3D` instead sums every
//!   searched voxel within a squared Mahalanobis distance of 9, rounds instead of floors the
//!   voxel coordinates and takes plain least squares. Magnusson's Gaussian score is
//!   [`Kernel::Welsch`] on the Mahalanobis distance, with `k² = 2 / d₂`. Plain least squares
//!   lets outliers pull by their whole Mahalanobis distance; [`Kernel::Cauchy`] with scale 2
//!   kept the widest convergence basin on the benchmark pairs, ahead of Welsch, Tukey and a
//!   hard gate at 9 (`python/benchmarks`).
//!
//! Correspondences are the nearest target point (or voxel mean) within
//! [`Settings::max_correspondence_distance`], inclusive (`dist² <= max²`, as every raum search;
//! `Open3D` excludes points at exactly the distance). Non-finite source points have none.
//!
//! # Linearisation and steps
//! The pose is perturbed on the right, `T exp(δ)` with `δ = [ω, v]` (rotation first) in the
//! source frame, as `small_gicp`, but about the source centroid instead of the source origin:
//! then the rotation and translation steps are decoupled for clouds far from the origin, and
//! the rotation criterion bounds the motion of the points, not of the far-away origin. The
//! normal equations `H = Σ w JᵀΩJ`, `b = Σ w JᵀΩd` are accumulated in f64, and so is the pose.
//! - [`Optimizer::GaussNewton`]: `δ = -(H + λI)⁻¹ b`, `small_gicp`'s `GaussNewtonOptimizer`
//!   (`λ = 1e-6`), which is also `Open3D`'s single linearised step for point-to-plane and GICP.
//! - [`Optimizer::LevenbergMarquardt`]: `small_gicp`'s `LevenbergMarquardtOptimizer`, the
//!   default of its `align`: a step is accepted when the error with the same correspondences
//!   does not grow, then `λ` shrinks; otherwise `λ` grows and the step is retried.
//! - [`Optimizer::ClosedForm`]: point-to-point only, the weighted Kabsch/Umeyama solution of
//!   the current correspondences via SVD, as `Open3D`'s `TransformationEstimationPointToPoint`.
//!
//! `(H + λI) δ = -b` is solved by Cholesky; when that fails (`λ = 0` and degenerate geometry),
//! by the eigendecomposition with the near-zero eigenvalues dropped, which does not move along
//! unconstrained directions.
//!
//! # Degeneracy
//! With [`Settings::degeneracy_threshold`] `t > 0`, `H` is scaled so that a rotation counts as
//! the motion of the points at their RMS distance to the centroid, which makes its
//! eigenvalues comparable across rotation and translation. Eigen-directions with an
//! eigenvalue of at most `t` times the largest are degenerate (Zhang, Kaess and Singh 2016):
//! every step is projected onto the others (their solution remapping), so the pose does not
//! drift along directions the geometry does not constrain, such as along a corridor or within
//! a plane. [`Registration::degenerate_directions`] counts them at the final pose.
//!
//! # Convergence
//! After each step the correspondences are searched again at the new pose; the loop stops when
//! - the step is small, `|ω| <= rotation_eps` and `|v| <= translation_eps` (`small_gicp`'s
//!   `TerminationCriteria`, defaults 0.1° and 1 mm; for [`Optimizer::ClosedForm`] the angle and
//!   translation of the step), or
//! - fitness and inlier RMSE changed by less than `relative_fitness` and `relative_rmse`
//!   (`Open3D`'s `ICPConvergenceCriteria`, strict `<`, defaults 1e-6), or
//! - `max_iterations` steps were taken (not converged).
//!
//! A zero threshold turns off the whole criterion it belongs to, so `rotation_eps = 0` also
//! ignores `translation_eps`. That follows from `Open3D`'s strict `<` and holds for the step
//! criterion too, even for a step of exactly zero, which `small_gicp`'s `<=` would accept.
//! With the defaults, the loop stops at the first criterion that holds. [`Registration::iterations`] counts the steps taken, which is
//! `Open3D`'s number of iterations and one more than `small_gicp`'s `iterations` (the index of
//! its last iteration). Every reported quantity belongs to the returned transform: the loop
//! always ends with a correspondence search at the final pose, one more than `small_gicp` runs.
//!
//! # Robust kernels
//! A [`Kernel`] weights each correspondence by `w(sqrt(m))` (iteratively reweighted least
//! squares): the point distance for point-to-point, the plane distance for point-to-plane (as
//! `Open3D`) and the Mahalanobis distance for GICP and VGICP. The scale is in the units of that
//! distance. Levenberg-Marquardt accepts a step when the loss `Σ ρ(sqrt(m))` does not grow,
//! where `ρ' = w r` ([`Kernel::loss`]), so that `b` is its gradient; without a kernel this is
//! `Σ m / 2`, `small_gicp`'s error. `small_gicp`'s `RobustFactor` compares `Σ w m / 2`
//! instead, which redescending kernels lower by pushing inliers out of their scale.
//!
//! # Determinism
//! Correspondences and normal equations are computed in parallel over fixed chunks of
//! [`CHUNK`] source points; the per-chunk sums are added in chunk order, so results do not
//! depend on the number of threads.

use nalgebra::{
    Isometry3, Matrix3, Matrix6, Point3, SymmetricEigen, Translation3, UnitQuaternion, Vector3,
    Vector6,
};
use rayon::prelude::*;

use crate::core::{Attribute, Error, PointCloud, Result, Transform};
#[cfg(doc)]
use crate::features::estimate_covariances;
use crate::features::{self, Regularization, Search};
use crate::filter::voxel_downsample;
use crate::spatial::{KdTree, Neighbor, VoxelHash, dist2};

mod colored;
mod ndt;

/// Source points per parallel task of the correspondence search; their sums are added in this
/// fixed order.
pub const CHUNK: usize = 128;
const NONE: u32 = u32::MAX;

/// The error minimised per correspondence; see the [module](self) documentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Method {
    /// Point-to-point distance.
    PointToPoint,
    /// Distance to the plane of the target normal; needs target normals.
    PointToPlane,
    /// Generalized ICP; needs source and target covariances.
    Gicp,
    /// Voxelized GICP; needs source and target covariances.
    Vgicp {
        /// The voxel side in metres (`small_gicp`'s `voxel_resolution`).
        voxel_size: f32,
        /// The voxels searched for the nearest mean.
        neighbors: VoxelNeighbors,
    },
    /// Symmetric point-to-plane ICP; needs source and target normals.
    Symmetric,
    /// Colored ICP; needs target normals and the colors of both clouds.
    Colored {
        /// The weight of the geometric term in `[0, 1]`; the photometric term gets the rest
        /// (`Open3D`'s `lambda_geometric`, default 0.968).
        lambda_geometric: f64,
    },
    /// Normal distributions transform: point-to-distribution against the Gaussians of the
    /// target points in each voxel; needs no attributes.
    Ndt {
        /// The voxel side in meters.
        voxel_size: f32,
        /// The voxels searched for the best Gaussian.
        neighbors: VoxelNeighbors,
    },
}

impl Method {
    /// Colored ICP with `Open3D`'s default weight.
    pub const COLORED: Self = Self::Colored {
        lambda_geometric: 0.968,
    };
}

/// The voxels a VGICP correspondence is searched in, `small_gicp`'s search offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoxelNeighbors {
    /// The voxel containing the point (1, `small_gicp`'s default).
    Center,
    /// It and the 6 voxels sharing a face (7).
    Faces,
    /// All 27 voxels of the 3x3x3 block.
    Cube,
}

/// Offsets in `small_gicp`'s order; ties go to the first.
const FACES: [[i32; 3]; 7] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [-1, 0, 0],
    [0, -1, 0],
    [0, 0, -1],
];

/// The 3x3x3 block, x slowest.
const CUBE: [[i32; 3]; 27] = {
    let mut out = [[0; 3]; 27];
    let (mut i, mut k) = (0, 0_i32);
    while i < 27 {
        out[i] = [k / 9 - 1, (k / 3).rem_euclid(3) - 1, k.rem_euclid(3) - 1];
        i += 1;
        k += 1;
    }
    out
};

impl VoxelNeighbors {
    fn offsets(self) -> &'static [[i32; 3]] {
        match self {
            Self::Center => &[[0; 3]],
            Self::Faces => &FACES,
            Self::Cube => &CUBE,
        }
    }
}

/// How each step is computed; see the [module](self) documentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Optimizer {
    /// Gauss-Newton with a constant damping `λ`.
    GaussNewton {
        /// Added to the diagonal of `H`.
        lambda: f64,
    },
    /// Levenberg-Marquardt.
    LevenbergMarquardt {
        /// The damping of the first step.
        initial_lambda: f64,
        /// Divides `λ` after an accepted step, multiplies it after a rejected one.
        lambda_factor: f64,
        /// Rejected tries per step before the optimization stops unconverged.
        max_inner_iterations: usize,
    },
    /// Closed-form point-to-point solution (Kabsch/Umeyama).
    ClosedForm,
}

impl Optimizer {
    /// `small_gicp`'s Gauss-Newton settings.
    pub const GAUSS_NEWTON: Self = Self::GaussNewton { lambda: 1e-6 };
    /// `small_gicp`'s Levenberg-Marquardt settings.
    pub const LEVENBERG_MARQUARDT: Self = Self::LevenbergMarquardt {
        initial_lambda: 1e-3,
        lambda_factor: 10.0,
        max_inner_iterations: 10,
    };
}

/// A robust kernel: the weight `w(r)` of a correspondence with distance `r >= 0`, given its
/// scale `k > 0` in the units of `r`.
///
/// Huber, Cauchy and Tukey are `Open3D`'s `HuberLoss`, `CauchyLoss` and `TukeyLoss`.
/// Geman-McClure is `Open3D`'s `GMLoss` with `k²` in place of its parameter, up to a constant
/// factor that does not change the solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kernel {
    /// `k / max(r, k)`.
    Huber(f64),
    /// `1 / (1 + (r / k)²)`.
    Cauchy(f64),
    /// `1 / (1 + (r / k)²)²`.
    GemanMcClure(f64),
    /// `(1 - min(1, r / k)²)²`: zero beyond `k`.
    Tukey(f64),
    /// `exp(-(r / k)²)`.
    Welsch(f64),
}

impl Kernel {
    /// The weight of a correspondence at distance `r`.
    #[must_use]
    pub fn weight(self, r: f64) -> f64 {
        let r = r.abs();
        match self {
            Self::Huber(k) => k / r.max(k),
            Self::Cauchy(k) => 1.0 / (1.0 + (r / k).powi(2)),
            Self::GemanMcClure(k) => (1.0 + (r / k).powi(2)).powi(-2),
            Self::Tukey(k) => (1.0 - (r / k).min(1.0).powi(2)).powi(2),
            Self::Welsch(k) => (-(r / k).powi(2)).exp(),
        }
    }

    /// The loss `ρ(r)` with `ρ(0) = 0` and `ρ'(r) = r w(r)`, the error a step must not raise.
    #[must_use]
    pub fn loss(self, r: f64) -> f64 {
        let r = r.abs();
        match self {
            Self::Huber(k) if r <= k => 0.5 * r * r,
            Self::Huber(k) => k * (r - 0.5 * k),
            Self::Cauchy(k) => 0.5 * k * k * (r / k).powi(2).ln_1p(),
            Self::GemanMcClure(k) => 0.5 * r * r / (1.0 + (r / k).powi(2)),
            Self::Tukey(k) => k * k / 6.0 * (1.0 - (1.0 - (r / k).min(1.0).powi(2)).powi(3)),
            Self::Welsch(k) => -0.5 * k * k * (-(r / k).powi(2)).exp_m1(),
        }
    }

    fn scale(self) -> f64 {
        match self {
            Self::Huber(k)
            | Self::Cauchy(k)
            | Self::GemanMcClure(k)
            | Self::Tukey(k)
            | Self::Welsch(k) => k,
        }
    }
}

/// The settings of [`icp`]. Tolerances, dampings and kernel scales are f64 because they are
/// compared with the f64 quantities of the solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The error per correspondence.
    pub method: Method,
    /// How each step is computed.
    pub optimizer: Optimizer,
    /// The robust kernel, `None` for plain least squares.
    pub kernel: Option<Kernel>,
    /// The largest distance in metres of a correspondence, inclusive; may be infinite.
    pub max_correspondence_distance: f32,
    /// The largest number of steps.
    pub max_iterations: usize,
    /// Converged when a step rotates by at most this many radians and ...
    pub rotation_eps: f64,
    /// ... translates by at most this many metres (`small_gicp`).
    pub translation_eps: f64,
    /// Converged when the fitness changed by less than this and ...
    pub relative_fitness: f64,
    /// ... the inlier RMSE by less than this many metres (`Open3D`).
    pub relative_rmse: f64,
    /// Directions of the information matrix whose eigenvalue is at most this fraction of the
    /// largest are degenerate: steps do not move along them, and
    /// [`Registration::degenerate_directions`] counts them. In `[0, 1)`; 0 turns it off.
    pub degeneracy_threshold: f64,
}

impl Default for Settings {
    /// Point-to-point Gauss-Newton with `small_gicp`'s and `Open3D`'s convergence criteria,
    /// 1 m correspondences and `Open3D`'s 30 iterations.
    fn default() -> Self {
        Self {
            method: Method::PointToPoint,
            optimizer: Optimizer::GAUSS_NEWTON,
            kernel: None,
            max_correspondence_distance: 1.0,
            max_iterations: 30,
            rotation_eps: 0.1_f64.to_radians(),
            translation_eps: 1e-3,
            relative_fitness: 1e-6,
            relative_rmse: 1e-6,
            degeneracy_threshold: 0.0,
        }
    }
}

impl Settings {
    fn validate(&self) -> Result<()> {
        let bad = |what: &str, v: f64| Error::Value(format!("{what} must be valid, not {v}"));
        let d = self.max_correspondence_distance;
        if d.is_nan() || d <= 0.0 {
            return Err(Error::Value(format!(
                "max_correspondence_distance must be positive, not {d}"
            )));
        }
        for (what, v) in [
            ("rotation_eps", self.rotation_eps),
            ("translation_eps", self.translation_eps),
            ("relative_fitness", self.relative_fitness),
            ("relative_rmse", self.relative_rmse),
        ] {
            if v.is_nan() || v < 0.0 {
                return Err(bad(what, v));
            }
        }
        if let Some(k) = self.kernel
            && !(k.scale().is_finite() && k.scale() > 0.0)
        {
            return Err(bad("the kernel scale (positive, finite)", k.scale()));
        }
        if !(0.0..1.0).contains(&self.degeneracy_threshold) {
            return Err(bad(
                "degeneracy_threshold (in [0, 1))",
                self.degeneracy_threshold,
            ));
        }
        if let Method::Colored { lambda_geometric } = self.method
            && !(0.0..=1.0).contains(&lambda_geometric)
        {
            return Err(bad("lambda_geometric (in [0, 1])", lambda_geometric));
        }
        if self.degeneracy_threshold > 0.0 && self.optimizer == Optimizer::ClosedForm {
            return Err(Error::Value(
                "the closed-form optimizer cannot constrain degenerate directions".into(),
            ));
        }
        match self.optimizer {
            Optimizer::GaussNewton { lambda } if !(lambda.is_finite() && lambda >= 0.0) => {
                Err(bad("lambda (non-negative, finite)", lambda))
            }
            Optimizer::LevenbergMarquardt {
                initial_lambda,
                lambda_factor,
                max_inner_iterations,
            } if !(initial_lambda.is_finite()
                && initial_lambda > 0.0
                && lambda_factor.is_finite()
                && lambda_factor > 1.0
                && max_inner_iterations > 0) =>
            {
                Err(Error::Value(
                    "Levenberg-Marquardt needs a positive initial lambda, a factor above 1 and \
                     at least one inner iteration"
                        .into(),
                ))
            }
            Optimizer::ClosedForm if self.method != Method::PointToPoint => Err(Error::Value(
                "the closed-form optimizer solves point-to-point only".into(),
            )),
            _ => Ok(()),
        }
    }
}

/// The result of registering one source cloud to one target cloud.
#[derive(Debug, Clone, PartialEq)]
pub struct Registration {
    /// The transform mapping the source onto the target.
    pub transform: Transform,
    /// [`Registration::transform`] in f64, as accumulated.
    pub pose: Isometry3<f64>,
    /// Whether a convergence criterion held before the iteration limit.
    pub converged: bool,
    /// The number of steps taken.
    pub iterations: usize,
    /// The number of source points with a correspondence at the final pose.
    pub inliers: usize,
    /// `inliers` divided by the number of source points, as `Open3D`.
    pub fitness: f64,
    /// The root mean square distance of the correspondences in metres, as `Open3D`; 0 without
    /// correspondences. For VGICP and NDT the distance to the voxel mean.
    pub inlier_rmse: f64,
    /// The loss `Σ ρ(sqrt(m))` at the final pose ([`Kernel::loss`]); without a kernel
    /// `Σ m / 2`, `small_gicp`'s `error`.
    pub error: f64,
    /// The information matrix `H` (Gauss-Newton Hessian) at the final pose, rotation first, for
    /// a perturbation about the source origin, as `small_gicp`'s `H`.
    pub information: Matrix6<f64>,
    /// The eigenvalues of the rotation information with the translation left free (the
    /// Schur complement `H_rr - H_rt H_tt⁺ H_tr`), ascending. Unlike the rotation block of `H`
    /// it does not depend on the centre of rotation. A value near zero relative to the others
    /// means a rotation the geometry does not constrain, such as any rotation of a sphere about
    /// its centre or a plane about its normal.
    pub rotation_eigenvalues: Vector3<f64>,
    /// The eigenvalues of the translation block `H_tt`, ascending; near zero means a direction
    /// of free sliding, such as along a plane or a corridor.
    pub translation_eigenvalues: Vector3<f64>,
    /// The number of degenerate directions of `H` at the final pose under
    /// [`Settings::degeneracy_threshold`]; 0 when that is 0.
    pub degenerate_directions: usize,
}

/// The fit of a transform, as `Open3D`'s `EvaluateRegistration`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evaluation {
    /// The number of source points with a target point within the distance.
    pub inliers: usize,
    /// `inliers` divided by the number of source points.
    pub fitness: f64,
    /// The root mean square distance of the correspondences in metres, 0 without any.
    pub inlier_rmse: f64,
}

/// Registers each source cloud of the batch to the target cloud of the same batch segment, in
/// parallel, starting from `init[b]` (or `init[0]` for every segment); one result per segment.
///
/// Reads [`PointCloud::NORMALS`] of the target for point-to-plane and colored ICP and of both
/// clouds for symmetric ICP, [`PointCloud::COVARIANCES`] of both clouds for GICP and VGICP, and
/// [`PointCloud::COLORS`] of both clouds for colored ICP. A segment without
/// correspondences at the initial pose returns it unchanged and unconverged.
///
/// # Errors
/// [`Error::Offsets`] when the clouds have different numbers of segments, [`Error::Shape`]
/// when `init` has neither 1 nor one transform per segment, [`Error::Value`] when a setting is
/// out of range or an attribute the method needs is missing, and the errors of
/// [`KdTree::new`] and [`VoxelHash::new`].
pub fn icp(
    source: &PointCloud,
    target: &PointCloud,
    init: &[Transform],
    settings: &Settings,
) -> Result<Vec<Registration>> {
    register(source, target, None, init, settings)
}

/// A target cloud with the search structure of each segment (k-d tree, color gradients or
/// voxel map) built once, for registering many sources to it with [`icp_to`], as
/// `small_gicp`'s prebuilt `KdTree` and `GaussianVoxelMap`.
#[derive(Debug, Clone)]
pub struct IcpTarget {
    cloud: PointCloud,
    settings: Settings,
    indexes: Vec<Index>,
}

impl IcpTarget {
    /// Copies `target` and builds the search structure of each segment for `settings`. It
    /// serves every [`Settings`] with the same structure: one k-d tree serves point-to-point,
    /// point-to-plane, GICP and symmetric ICP; colored ICP needs the same
    /// `max_correspondence_distance`, VGICP and NDT the same [`Method`].
    ///
    /// # Errors
    /// As [`icp`].
    pub fn new(target: &PointCloud, settings: &Settings) -> Result<Self> {
        settings.validate()?;
        let view = target_view(target, settings.method)?;
        let indexes = target
            .offsets()
            .windows(2)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|w| Index::new(view.slice(w[0]..w[1]), settings))
            .collect::<Result<_>>()?;
        Ok(Self {
            cloud: target.clone(),
            settings: *settings,
            indexes,
        })
    }

    /// The target cloud.
    #[must_use]
    pub fn cloud(&self) -> &PointCloud {
        &self.cloud
    }
}

/// [`icp`] against a prepared target: the same results without rebuilding its search
/// structures.
///
/// # Errors
/// As [`icp`], and [`Error::Value`] when `target` was prepared for settings that need another
/// search structure (see [`IcpTarget::new`]).
pub fn icp_to(
    source: &PointCloud,
    target: &IcpTarget,
    init: &[Transform],
    settings: &Settings,
) -> Result<Vec<Registration>> {
    if index_kind(&target.settings) != index_kind(settings) {
        return Err(Error::Value(format!(
            "the target was prepared for {:?} with max_correspondence_distance {}, which needs \
             another search structure than {:?} with {}",
            target.settings.method,
            target.settings.max_correspondence_distance,
            settings.method,
            settings.max_correspondence_distance
        )));
    }
    register(source, &target.cloud, Some(&target.indexes), init, settings)
}

/// What the search structure of `s` depends on; settings of equal kinds share one.
fn index_kind(s: &Settings) -> (Method, f32) {
    match s.method {
        Method::Colored { .. } => (Method::COLORED, s.max_correspondence_distance),
        m @ (Method::Vgicp { .. } | Method::Ndt { .. }) => (m, 0.0),
        _ => (Method::PointToPoint, 0.0),
    }
}

fn target_view(target: &PointCloud, m: Method) -> Result<View<'_>> {
    let normals = matches!(
        m,
        Method::PointToPlane | Method::Symmetric | Method::Colored { .. }
    );
    let covs = matches!(m, Method::Gicp | Method::Vgicp { .. });
    let colors = matches!(m, Method::Colored { .. });
    View::of(target, normals, covs, colors, "target")
}

/// [`icp`] with the prebuilt search structure of each target segment, if any.
fn register(
    source: &PointCloud,
    target: &PointCloud,
    indexes: Option<&[Index]>,
    init: &[Transform],
    settings: &Settings,
) -> Result<Vec<Registration>> {
    settings.validate()?;
    let inits = per_segment(source, target, init)?;
    let m = settings.method;
    let covs = matches!(m, Method::Gicp | Method::Vgicp { .. });
    let colors = matches!(m, Method::Colored { .. });
    let src = View::of(source, m == Method::Symmetric, covs, colors, "source")?;
    let tgt = target_view(target, m)?;
    segments(source, target)
        .zip(inits)
        .enumerate()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(b, ((s, t), init))| {
            let tgt = tgt.slice(t);
            let built;
            let index = if let Some(indexes) = indexes {
                &indexes[b]
            } else {
                built = Index::new(tgt, settings)?;
                &built
            };
            let problem = Problem::new(src.slice(s), Target { view: tgt, index }, settings);
            Ok(problem.solve(init.cast()))
        })
        .collect()
}

/// The fitness and inlier RMSE of `transforms[b]` (or `transforms[0]`) applied to each source
/// segment against the target segment, with correspondences within
/// `max_correspondence_distance` metres, inclusive.
///
/// # Errors
/// As [`icp`].
pub fn evaluate(
    source: &PointCloud,
    target: &PointCloud,
    transforms: &[Transform],
    max_correspondence_distance: f32,
) -> Result<Vec<Evaluation>> {
    let settings = Settings {
        max_correspondence_distance,
        ..Settings::default()
    };
    settings.validate()?;
    let tfs = per_segment(source, target, transforms)?;
    let src = View::of(source, false, false, false, "source")?;
    let tgt = View::of(target, false, false, false, "target")?;
    segments(source, target)
        .zip(tfs)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|((s, t), tf)| {
            let tgt = tgt.slice(t);
            let index = Index::new(tgt, &settings)?;
            let target = Target {
                view: tgt,
                index: &index,
            };
            let problem = Problem::new(src.slice(s), target, &settings);
            let pose = tf.cast() * Translation3::from(problem.origin);
            let sums = problem.linearize(&pose, &mut vec![NONE; problem.src.points.len()]);
            let (fitness, inlier_rmse) = problem.stats(&sums);
            Ok(Evaluation {
                inliers: sums.inliers,
                fitness,
                inlier_rmse,
            })
        })
        .collect()
}

/// `small_gicp`'s `preprocess_points`: [`voxel_downsample`] with `voxel_size` metres, then
/// normals and plane-regularised covariances (`epsilon = 1e-3`) from the `k` nearest
/// neighbours, ready for every [`Method`]. `small_gicp` uses `k = 10`.
///
/// # Errors
/// As [`voxel_downsample`] and [`features::estimate_covariances`].
pub fn preprocess(cloud: &PointCloud, voxel_size: f32, k: usize) -> Result<PointCloud> {
    let (mut out, _) = voxel_downsample(cloud, voxel_size)?;
    features::estimate_normals_and_covariances(
        &mut out,
        Search::Knn(k),
        Some(Regularization::Plane { epsilon: 1e-3 }),
    )?;
    Ok(out)
}

fn per_segment(
    source: &PointCloud,
    target: &PointCloud,
    tfs: &[Transform],
) -> Result<Vec<Transform>> {
    let b = source.batch_size();
    if target.batch_size() != b {
        return Err(Error::Offsets(format!(
            "{b} source segments for {} target segments",
            target.batch_size()
        )));
    }
    match tfs {
        [tf] => Ok(vec![*tf; b]),
        _ if tfs.len() == b => Ok(tfs.to_vec()),
        _ => Err(Error::Shape(format!(
            "{} transforms for {b} segments; give 1 or {b}",
            tfs.len()
        ))),
    }
}

fn segments<'a>(
    source: &'a PointCloud,
    target: &'a PointCloud,
) -> impl Iterator<Item = (std::ops::Range<usize>, std::ops::Range<usize>)> + 'a {
    let range = |w: &[usize]| w[0]..w[1];
    source
        .offsets()
        .windows(2)
        .map(range)
        .zip(target.offsets().windows(2).map(range))
}

/// The arrays of one cloud or segment a registration reads.
#[derive(Debug, Clone, Copy)]
struct View<'a> {
    points: &'a [[f32; 3]],
    normals: Option<&'a [[f32; 3]]>,
    covs: Option<&'a [[f32; 9]]>,
    colors: Option<&'a [[f32; 3]]>,
}

impl<'a> View<'a> {
    fn of(
        cloud: &'a PointCloud,
        normals: bool,
        covs: bool,
        colors: bool,
        role: &str,
    ) -> Result<Self> {
        let f32s = |name: &str, needed: bool| -> Result<Option<&'a [f32]>> {
            match cloud.attribute(name) {
                Some(Attribute::F32(b)) if needed => Ok(Some(b.as_slice()?)),
                _ if needed => Err(Error::Value(format!(
                    "the {role} cloud has no {name}; estimate them first"
                ))),
                _ => Ok(None),
            }
        };
        Ok(Self {
            points: cloud.positions().as_slice()?.as_chunks().0,
            normals: f32s(PointCloud::NORMALS, normals)?.map(|s| s.as_chunks().0),
            covs: f32s(PointCloud::COVARIANCES, covs)?.map(|s| s.as_chunks().0),
            colors: f32s(PointCloud::COLORS, colors)?.map(|s| s.as_chunks().0),
        })
    }

    fn slice(&self, r: std::ops::Range<usize>) -> Self {
        Self {
            points: &self.points[r.clone()],
            normals: self.normals.map(|n| &n[r.clone()]),
            covs: self.covs.map(|c| &c[r.clone()]),
            colors: self.colors.map(|c| &c[r]),
        }
    }
}

/// Where correspondences are searched: a target segment and its search structure.
#[derive(Debug, Clone, Copy)]
struct Target<'a> {
    view: View<'a>,
    index: &'a Index,
}

/// The search structure of a target segment.
#[derive(Debug, Clone)]
enum Index {
    Points {
        tree: KdTree,
        /// The color gradient of each point for colored ICP, else empty.
        gradients: Vec<Vector3<f64>>,
    },
    Voxels {
        hash: VoxelHash,
        means: Vec<Vector3<f64>>,
        /// VGICP's mean covariance per voxel, else empty.
        covs: Vec<Matrix3<f64>>,
        /// NDT's inverse covariance per voxel, else empty.
        infos: Vec<Matrix3<f64>>,
        /// The searched voxels around each voxel, a row of `NONE` or voxel ids per voxel in
        /// the order of the offsets, so that a search in an occupied voxel takes one lookup;
        /// empty for [`VoxelNeighbors::Center`].
        near: Vec<u32>,
    },
}

impl Index {
    fn new(view: View<'_>, s: &Settings) -> Result<Self> {
        let (Method::Vgicp {
            voxel_size,
            neighbors,
        }
        | Method::Ndt {
            voxel_size,
            neighbors,
        }) = s.method
        else {
            let tree = KdTree::new(view.points)?;
            let gradients = match (s.method, view.normals, view.colors) {
                // Open3D's neighborhood: twice the correspondence distance, at most 30 points.
                (Method::Colored { .. }, Some(normals), Some(colors)) => colored::gradients(
                    view.points,
                    normals,
                    colors,
                    &tree,
                    2.0 * s.max_correspondence_distance,
                ),
                _ => Vec::new(),
            };
            return Ok(Self::Points { tree, gradients });
        };
        let hash = VoxelHash::new(view.points, voxel_size)?;
        let hash_ref = &hash;
        let offsets = match neighbors {
            VoxelNeighbors::Center => &[],
            _ => neighbors.offsets(),
        };
        let near = hash
            .iter()
            .flat_map(|(key, _)| {
                offsets.iter().map(move |o| {
                    let k = [0, 1, 2].map(|d| key[d].saturating_add(o[d]));
                    hash_ref.index(k).map_or(NONE, voxel_id)
                })
            })
            .collect();
        if let Method::Ndt { .. } = s.method {
            let (means, infos) = ndt::gaussians(view.points, &hash);
            return Ok(Self::Voxels {
                hash,
                means,
                covs: Vec::new(),
                infos,
                near,
            });
        }
        let covs = view.covs.unwrap_or_default();
        let (means, covs) = hash
            .iter()
            .map(|(_, idx)| idx)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|idx| {
                let n = f64::from(u32::try_from(idx.len()).unwrap_or(u32::MAX));
                let mean = idx
                    .iter()
                    .map(|&i| f64s(&view.points[i as usize]))
                    .sum::<Vector3<f64>>();
                let cov = idx
                    .iter()
                    .map(|&i| cov64(&covs[i as usize]))
                    .sum::<Matrix3<f64>>();
                (mean / n, cov / n)
            })
            .unzip();
        Ok(Self::Voxels {
            hash,
            means,
            covs,
            infos: Vec::new(),
            near,
        })
    }
}

impl Target<'_> {
    /// The index of the correspondence of `q`, the target point or voxel mean nearest to it
    /// within the distance. `prev`, the previous correspondence or `NONE`, bounds the search.
    fn nearest(
        &self,
        q: &Vector3<f64>,
        prev: u32,
        s: &Settings,
        buf: &mut Vec<Neighbor>,
    ) -> Option<u32> {
        match self.index {
            Index::Points { tree, .. } => {
                let q = f32s(q);
                let max = s.max_correspondence_distance;
                let bound = self
                    .view
                    .points
                    .get(prev as usize)
                    .map_or(max * max, |p| dist2(p, &q).min(max * max));
                tree.nearest_into(q, bound, buf);
                buf.first().map(|n| n.index)
            }
            Index::Voxels {
                hash,
                means,
                infos,
                near,
                ..
            } => {
                let (Method::Vgicp { neighbors, .. } | Method::Ndt { neighbors, .. }) = s.method
                else {
                    return None;
                };
                let offsets = neighbors.offsets();
                let key = hash.voxel_of(f32s(q))?;
                let max = f64::from(s.max_correspondence_distance);
                // NDT ranks the voxels within the distance by Mahalanobis distance.
                let mut best: Option<(f64, u32)> = None;
                let mut consider = |id: u32| {
                    let d = means[id as usize] - q;
                    let d2 = d.norm_squared();
                    // Also skips the NaN means of NDT voxels without a Gaussian.
                    if d2.is_nan() || d2 > max * max {
                        return;
                    }
                    let score = infos.get(id as usize).map_or(d2, |info| d.dot(&(info * d)));
                    if best.is_none_or(|(b, _)| score < b) {
                        best = Some((score, id));
                    }
                };
                let n = offsets.len();
                // Rows hold saturated keys at the edge of the key range, which is searched
                // offset by offset instead.
                let inner = || key.iter().all(|&k| k != i32::MIN && k != i32::MAX);
                if near.is_empty() {
                    if let Some(v) = hash.index(key) {
                        consider(voxel_id(v));
                    }
                } else if let Some(v) = hash.index(key).filter(|_| inner()) {
                    for &id in &near[v * n..(v + 1) * n] {
                        if id != NONE {
                            consider(id);
                        }
                    }
                } else {
                    for o in offsets {
                        let k = [
                            key[0].checked_add(o[0])?,
                            key[1].checked_add(o[1])?,
                            key[2].checked_add(o[2])?,
                        ];
                        if let Some(id) = hash.index(k) {
                            consider(voxel_id(id));
                        }
                    }
                }
                best.map(|(_, id)| id)
            }
        }
    }

    fn point(&self, j: u32) -> Vector3<f64> {
        match self.index {
            Index::Points { .. } => f64s(&self.view.points[j as usize]),
            Index::Voxels { means, .. } => means[j as usize],
        }
    }
}

/// The sums over the correspondences of one linearisation.
#[derive(Debug, Clone, Copy)]
struct Sums {
    h: Matrix6<f64>,
    b: Vector6<f64>,
    e: f64,
    inliers: usize,
    dist2: f64,
    /// Weighted moments for the closed-form step: total weight, source points, target points
    /// relative to the pose translation, and their cross products.
    w: f64,
    p: Vector3<f64>,
    q: Vector3<f64>,
    qp: Matrix3<f64>,
}

impl Sums {
    fn zero() -> Self {
        Self {
            h: Matrix6::zeros(),
            b: Vector6::zeros(),
            e: 0.0,
            inliers: 0,
            dist2: 0.0,
            w: 0.0,
            p: Vector3::zeros(),
            q: Vector3::zeros(),
            qp: Matrix3::zeros(),
        }
    }

    fn add(mut self, o: &Self) -> Self {
        self.h += o.h;
        self.b += o.b;
        self.e += o.e;
        self.inliers += o.inliers;
        self.dist2 += o.dist2;
        self.w += o.w;
        self.p += o.p;
        self.q += o.q;
        self.qp += o.qp;
        self
    }
}

/// One source segment registered to one target segment.
#[derive(Debug)]
struct Problem<'a> {
    src: View<'a>,
    tgt: Target<'a>,
    settings: &'a Settings,
    /// The source centroid, the centre of the rotation steps.
    origin: Vector3<f64>,
    /// The RMS distance of the source points to `origin` in meters (1 when unused or zero),
    /// which turns rotations into motions for the degeneracy test.
    radius: f64,
}

/// One scalar residual `r = aᵀ d + c` of a correspondence with the residual `d` in the source
/// frame, whose rotation acts about `lever` (relative to the centroid); `c` is folded into `r`.
#[derive(Debug, Clone, Copy)]
struct Row {
    lever: Vector3<f64>,
    a: Vector3<f64>,
    r: f64,
}

impl<'a> Problem<'a> {
    fn new(src: View<'a>, tgt: Target<'a>, settings: &'a Settings) -> Self {
        let finite = |p: &&[f32; 3]| p.iter().all(|v| v.is_finite());
        let parts: Vec<(Vector3<f64>, usize)> = src
            .points
            .par_chunks(CHUNK)
            .map(|c| {
                let pts = c.iter().filter(finite);
                (pts.clone().map(f64s).sum(), pts.count())
            })
            .collect();
        let (sum, n) = parts
            .iter()
            .fold((Vector3::zeros(), 0), |(s, n), (cs, cn)| (s + cs, n + cn));
        let origin = if n == 0 { sum } else { sum / count64(n) };
        let mut radius = 1.0;
        if settings.degeneracy_threshold > 0.0 && n > 0 {
            let parts: Vec<f64> = src
                .points
                .par_chunks(CHUNK)
                .map(|c| {
                    c.iter()
                        .filter(finite)
                        .map(|p| (f64s(p) - origin).norm_squared())
                        .sum()
                })
                .collect();
            let rms = (parts.iter().sum::<f64>() / count64(n)).sqrt();
            if rms > 0.0 {
                radius = rms;
            }
        }
        Self {
            src,
            tgt,
            settings,
            origin,
            radius,
        }
    }

    /// Source point `i` relative to the centroid, `None` when not finite.
    fn local(&self, i: usize) -> Option<Vector3<f64>> {
        let p = self.src.points[i];
        p.iter()
            .all(|v| v.is_finite())
            .then(|| f64s(&p) - self.origin)
    }

    /// The information matrix `Rᵀ Ω R` of the correspondence of source `i` to target `j`
    /// under the rotation `r`, in the source frame, `None` when the combined covariance is
    /// singular or an input not finite, so that one bad normal or covariance drops its
    /// correspondence instead of the whole step.
    ///
    /// In the source frame, GICP's `Rᵀ (C_q + R C_p Rᵀ)⁻¹ R = (Rᵀ C_q R + C_p)⁻¹` needs no
    /// rotation of the inverse, and the Jacobian's rotation drops out of the normal equations.
    fn omega(&self, i: usize, j: u32, r: &Matrix3<f64>) -> Option<Matrix3<f64>> {
        let unrotated = |c: &Matrix3<f64>| r.transpose() * c * r;
        let view = &self.tgt.view;
        let omega = match (self.tgt.index, self.settings.method) {
            (_, Method::PointToPoint) => return Some(Matrix3::identity()),
            (Index::Points { .. }, Method::PointToPlane) => {
                let n = r.transpose() * f64s(&view.normals?[j as usize]);
                n * n.transpose()
            }
            (Index::Points { .. }, _) => (unrotated(&cov64(&view.covs?[j as usize]))
                + cov64(&self.src.covs?[i]))
            .try_inverse()?,
            (Index::Voxels { infos, .. }, Method::Ndt { .. }) => {
                r.transpose() * infos[j as usize] * r
            }
            (Index::Voxels { covs, .. }, _) => {
                (unrotated(&covs[j as usize]) + cov64(&self.src.covs?[i])).try_inverse()?
            }
        };
        Some(omega).filter(|m| m.iter().all(|v| v.is_finite()))
    }

    /// Whether the method's residuals are [`Row`]s instead of `dᵀ Ω d`.
    fn rows_method(&self) -> bool {
        matches!(
            self.settings.method,
            Method::Symmetric | Method::Colored { .. }
        )
    }

    /// The residuals of source `i` (at `local`) matched to target `j` with the residual `res`
    /// in the source frame under the rotation `rot`; `None` for a non-finite input, so that it
    /// drops only its own residual.
    fn rows(
        &self,
        i: usize,
        j: u32,
        local: &Vector3<f64>,
        res: &Vector3<f64>,
        rot: &Matrix3<f64>,
    ) -> [Option<Row>; 2] {
        let none = [None, None];
        let Index::Points { gradients, .. } = self.tgt.index else {
            return none;
        };
        let view = &self.tgt.view;
        let j = j as usize;
        let Some(nq) = view.normals.map(|n| rot.transpose() * f64s(&n[j])) else {
            return none;
        };
        let finite =
            |row: Row| Some(row).filter(|w| w.r.is_finite() && w.a.iter().all(|v| v.is_finite()));
        match self.settings.method {
            Method::Symmetric => {
                let Some(np) = self.src.normals.map(|n| f64s(&n[i])) else {
                    return none;
                };
                // Open3D's sign flip keeps the sum of opposed normals from cancelling. The
                // rotation acts about the midpoint of the pair, Rusinkiewicz's half rotation of
                // each side, so the optimum is Open3D's.
                let n = if np.dot(&nq) < 0.0 { nq - np } else { nq + np };
                [
                    finite(Row {
                        lever: local + res * 0.5,
                        a: n,
                        r: n.dot(res),
                    }),
                    None,
                ]
            }
            Method::Colored { lambda_geometric } => {
                let (Some(cs), Some(ct)) = (self.src.colors, view.colors) else {
                    return none;
                };
                let photometric = colored::intensity(&ct[j]) - colored::intensity(&cs[i]);
                let g = rot.transpose() * gradients[j];
                colored::rows(local, res, &nq, &g, photometric, lambda_geometric).map(finite)
            }
            _ => none,
        }
    }

    fn weight(&self, m: f64) -> f64 {
        self.settings.kernel.map_or(1.0, |k| k.weight(m.sqrt()))
    }

    fn loss(&self, m: f64) -> f64 {
        self.settings.kernel.map_or(0.5 * m, |k| k.loss(m.sqrt()))
    }

    /// Correspondences (written to `corr`, `NONE` where there is none) and normal equations
    /// at the local pose `pose`.
    fn linearize(&self, pose: &Isometry3<f64>, corr: &mut [u32]) -> Sums {
        let rot = pose.rotation.to_rotation_matrix().into_inner();
        let rot_t = rot.transpose();
        let shift = pose.translation.vector;
        let closed = self.settings.optimizer == Optimizer::ClosedForm;
        let rows = self.rows_method();
        let parts: Vec<Sums> = corr
            .par_chunks_mut(CHUNK)
            .enumerate()
            .map(|(chunk, slots)| {
                let mut acc = Sums::zero();
                let mut buf = Vec::with_capacity(1);
                for (k, slot) in slots.iter_mut().enumerate() {
                    let i = chunk * CHUNK + k;
                    let last = std::mem::replace(slot, NONE);
                    let Some(local) = self.local(i) else { continue };
                    let pred = rot * local + shift;
                    let Some(j) = self.tgt.nearest(&pred, last, self.settings, &mut buf) else {
                        continue;
                    };
                    *slot = j;
                    let found = self.tgt.point(j);
                    let res = found - pred;
                    acc.inliers += 1;
                    acc.dist2 += res.norm_squared();
                    if rows {
                        let res_src = rot_t * res;
                        for row in self
                            .rows(i, j, &local, &res_src, &rot)
                            .into_iter()
                            .flatten()
                        {
                            let sq = row.r * row.r;
                            let weight = self.weight(sq);
                            let mut jac = Vector6::zeros();
                            jac.fixed_rows_mut::<3>(0)
                                .copy_from(&row.a.cross(&row.lever));
                            jac.fixed_rows_mut::<3>(3).copy_from(&(-row.a));
                            acc.h += jac * jac.transpose() * weight;
                            acc.b += jac * (row.r * weight);
                            acc.e += self.loss(sq);
                        }
                        continue;
                    }
                    let Some(omega) = self.omega(i, j, &rot) else {
                        continue;
                    };
                    // With J = [R [p]×, -R] and Ω = R M Rᵀ: JᵀΩJ and JᵀΩd in blocks of M.
                    let res_src = rot_t * res;
                    let o_res = omega * res_src;
                    let sq = res_src.dot(&o_res);
                    let weight = self.weight(sq);
                    let st_o = skew(&local).transpose() * omega;
                    let mut h = Matrix6::zeros();
                    h.fixed_view_mut::<3, 3>(0, 0)
                        .copy_from(&(st_o * skew(&local)));
                    h.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-st_o));
                    h.fixed_view_mut::<3, 3>(3, 0)
                        .copy_from(&(-st_o.transpose()));
                    h.fixed_view_mut::<3, 3>(3, 3).copy_from(&omega);
                    let mut b = Vector6::zeros();
                    b.fixed_rows_mut::<3>(0).copy_from(&(st_o * res_src));
                    b.fixed_rows_mut::<3>(3).copy_from(&(-o_res));
                    acc.h += h * weight;
                    acc.b += b * weight;
                    acc.e += self.loss(sq);
                    if closed {
                        let rel = found - shift;
                        acc.w += weight;
                        acc.p += local * weight;
                        acc.q += rel * weight;
                        acc.qp += rel * local.transpose() * weight;
                    }
                }
                acc
            })
            .collect();
        parts.iter().fold(Sums::zero(), Sums::add)
    }

    /// The loss at `pose` with the correspondences `corr`, for Levenberg-Marquardt.
    fn error(&self, pose: &Isometry3<f64>, corr: &[u32]) -> f64 {
        let rot = pose.rotation.to_rotation_matrix().into_inner();
        let rows = self.rows_method();
        let parts: Vec<f64> = corr
            .par_chunks(CHUNK)
            .enumerate()
            .map(|(chunk, slots)| {
                let mut sum = 0.0;
                for (k, &j) in slots.iter().enumerate() {
                    let i = chunk * CHUNK + k;
                    if j == NONE {
                        continue;
                    }
                    let Some(local) = self.local(i) else { continue };
                    let res =
                        rot.transpose() * (self.tgt.point(j) - (pose * Point3::from(local)).coords);
                    if rows {
                        for row in self.rows(i, j, &local, &res, &rot).into_iter().flatten() {
                            sum += self.loss(row.r * row.r);
                        }
                        continue;
                    }
                    let Some(omega) = self.omega(i, j, &rot) else {
                        continue;
                    };
                    let sq = res.dot(&(omega * res));
                    sum += self.loss(sq);
                }
                sum
            })
            .collect();
        parts.iter().sum()
    }

    /// Fitness and inlier RMSE.
    fn stats(&self, s: &Sums) -> (f64, f64) {
        if s.inliers == 0 {
            return (0.0, 0.0);
        }
        let n = count64(s.inliers);
        (n / count64(self.src.points.len()), (s.dist2 / n).sqrt())
    }

    /// The next local pose with the rotation angle and translation of the step, `None` when no
    /// step can be taken.
    fn step(
        &self,
        pose: &Isometry3<f64>,
        s: &Sums,
        corr: &[u32],
        lambda: &mut f64,
    ) -> Option<(Isometry3<f64>, f64, f64)> {
        let increment = |delta: &Vector6<f64>| {
            let delta = self.constrain(&s.h, delta);
            let rot = delta.fixed_rows::<3>(0).norm();
            let trans = delta.fixed_rows::<3>(3).norm();
            (pose * se3_exp(&delta), rot, trans)
        };
        match self.settings.optimizer {
            Optimizer::GaussNewton { lambda } => Some(increment(&solve(&s.h, &s.b, lambda)?)),
            Optimizer::LevenbergMarquardt {
                lambda_factor,
                max_inner_iterations,
                ..
            } => {
                for _ in 0..max_inner_iterations {
                    let Some(delta) = solve(&s.h, &s.b, *lambda) else {
                        *lambda *= lambda_factor;
                        continue;
                    };
                    let next = increment(&delta);
                    if self.error(&next.0, corr) <= s.e {
                        *lambda /= lambda_factor;
                        return Some(next);
                    }
                    *lambda *= lambda_factor;
                }
                None
            }
            Optimizer::ClosedForm => {
                let next = kabsch(pose, s);
                let d = pose.inverse() * next;
                Some((next, d.rotation.angle(), d.translation.vector.norm()))
            }
        }
    }

    /// The eigendecomposition of `H` with rotations scaled to the motion of the points at
    /// [`Problem::radius`], `D H D` with `D = diag(I / radius, I)`, so that rotation and
    /// translation eigenvalues compare; with `D` and the largest degenerate eigenvalue.
    fn scaled_eigen(
        &self,
        h: &Matrix6<f64>,
    ) -> (Vector6<f64>, SymmetricEigen<f64, nalgebra::U6>, f64) {
        let inv = 1.0 / self.radius;
        let d = Vector6::new(inv, inv, inv, 1.0, 1.0, 1.0);
        let dm = Matrix6::from_diagonal(&d);
        let eig = SymmetricEigen::new(dm * h * dm);
        let tol = eig.eigenvalues.max() * self.settings.degeneracy_threshold;
        (d, eig, tol)
    }

    /// `delta` without its components along degenerate directions, Zhang et al. 2016's
    /// solution remapping: the projection onto the eigenvectors of the scaled `H` above the
    /// threshold.
    fn constrain(&self, h: &Matrix6<f64>, delta: &Vector6<f64>) -> Vector6<f64> {
        if self.settings.degeneracy_threshold == 0.0 {
            return *delta;
        }
        let (d, eig, tol) = self.scaled_eigen(h);
        let scaled = delta.component_div(&d);
        let mut out = Vector6::zeros();
        for (k, &value) in eig.eigenvalues.iter().enumerate() {
            if value > tol {
                let v = eig.eigenvectors.column(k);
                out += v * v.dot(&scaled);
            }
        }
        out.component_mul(&d)
    }

    fn degenerate_directions(&self, h: &Matrix6<f64>) -> usize {
        if self.settings.degeneracy_threshold == 0.0 {
            return 0;
        }
        let (_, eig, tol) = self.scaled_eigen(h);
        eig.eigenvalues
            .iter()
            .filter(|&&v| v <= tol || v.is_nan())
            .count()
    }

    fn solve(&self, init: Isometry3<f64>) -> Registration {
        let st = self.settings;
        let mut pose = init * Translation3::from(self.origin);
        let mut corr = vec![NONE; self.src.points.len()];
        let mut sums = self.linearize(&pose, &mut corr);
        let mut lambda = match st.optimizer {
            Optimizer::LevenbergMarquardt { initial_lambda, .. } => initial_lambda,
            _ => 0.0,
        };
        let (mut iterations, mut converged) = (0, false);
        while iterations < st.max_iterations && sums.inliers > 0 {
            let Some((next, rot, trans)) = self.step(&pose, &sums, &corr, &mut lambda) else {
                break;
            };
            pose = next;
            iterations += 1;
            let new = self.linearize(&pose, &mut corr);
            let (f0, r0) = self.stats(&sums);
            let (f1, r1) = self.stats(&new);
            // `<=` alone would let a zero threshold accept an exactly zero step.
            let step_on = st.rotation_eps > 0.0 && st.translation_eps > 0.0;
            converged = (step_on && rot <= st.rotation_eps && trans <= st.translation_eps)
                || ((f1 - f0).abs() < st.relative_fitness && (r1 - r0).abs() < st.relative_rmse);
            sums = new;
            if converged {
                break;
            }
        }
        converged &= sums.inliers > 0;
        let mut pose64 = pose * Translation3::from(-self.origin);
        pose64.rotation.renormalize();
        let (fitness, inlier_rmse) = self.stats(&sums);
        let (rotation_eigenvalues, translation_eigenvalues) = degeneracy(&sums.h);
        let mut a_inv = Matrix6::identity();
        a_inv
            .fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&(-skew(&self.origin)));
        Registration {
            transform: pose64.cast(),
            pose: pose64,
            converged,
            iterations,
            inliers: sums.inliers,
            fitness,
            inlier_rmse,
            error: sums.e,
            // δ_origin = A δ_centroid with A⁻¹ = [[I, 0], [-[o]×, I]], so H_origin = A⁻ᵀ H A⁻¹.
            information: a_inv.transpose() * sums.h * a_inv,
            rotation_eigenvalues,
            translation_eigenvalues,
            degenerate_directions: self.degenerate_directions(&sums.h),
        }
    }
}

/// The ascending eigenvalues of the rotation Schur complement and the translation block of `h`.
fn degeneracy(h: &Matrix6<f64>) -> (Vector3<f64>, Vector3<f64>) {
    let sorted = |m: Matrix3<f64>| {
        let mut ev = SymmetricEigen::new(m).eigenvalues;
        ev.as_mut_slice().sort_by(f64::total_cmp);
        ev
    };
    let tt = h.fixed_view::<3, 3>(3, 3).into_owned();
    let rt = h.fixed_view::<3, 3>(0, 3).into_owned();
    // The pseudo-inverse keeps the complement defined when translation is degenerate too: for
    // a positive semidefinite H, H_tr lies in the range of H_tt.
    let eig = SymmetricEigen::new(tt);
    let tol = eig.eigenvalues.amax() * 1e-12;
    let inv = eig.eigenvalues.map(|v| if v > tol { 1.0 / v } else { 0.0 });
    let pinv = eig.eigenvectors * Matrix3::from_diagonal(&inv) * eig.eigenvectors.transpose();
    let schur = h.fixed_view::<3, 3>(0, 0) - rt * pinv * rt.transpose();
    (sorted(schur), sorted(tt))
}

/// `(H + λI) δ = -b` by Cholesky, else by the eigendecomposition without near-zero
/// eigenvalues; `None` when not finite.
fn solve(h: &Matrix6<f64>, b: &Vector6<f64>, lambda: f64) -> Option<Vector6<f64>> {
    if !h.iter().chain(b.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let damped = h + Matrix6::identity() * lambda;
    let finite = |x: &Vector6<f64>| x.iter().all(|v| v.is_finite());
    if let Some(x) = damped.cholesky().map(|c| c.solve(&-b)).filter(finite) {
        return Some(x);
    }
    let eig = SymmetricEigen::new(damped);
    let tol = eig.eigenvalues.amax() * 1e-12;
    let mut x = Vector6::zeros();
    for (k, &value) in eig.eigenvalues.iter().enumerate() {
        if value > tol {
            let vec = eig.eigenvectors.column(k);
            x -= vec * (vec.dot(b) / value);
        }
    }
    Some(x).filter(finite)
}

/// The local pose minimising the weighted point-to-point error of the moments in `s` (Umeyama
/// 1991, without scale); `pose` itself without weight.
fn kabsch(pose: &Isometry3<f64>, s: &Sums) -> Isometry3<f64> {
    if s.w <= 0.0 {
        return *pose;
    }
    let (mp, mq) = (s.p / s.w, s.q / s.w);
    let cross = s.qp / s.w - mq * mp.transpose();
    let svd = cross.svd(true, true);
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return *pose;
    };
    let mut flip = Matrix3::identity();
    if (u * v_t).determinant() < 0.0 {
        let k = svd.singular_values.imin();
        flip[(k, k)] = -1.0;
    }
    let rotation = UnitQuaternion::from_matrix(&(u * flip * v_t));
    let shift = mq - rotation * mp + pose.translation.vector;
    Isometry3::from_parts(Translation3::from(shift), rotation)
}

/// The exponential map of SE(3) for `[ω, v]`, rotation first.
fn se3_exp(delta: &Vector6<f64>) -> Isometry3<f64> {
    let omega = delta.fixed_rows::<3>(0).into_owned();
    let v = delta.fixed_rows::<3>(3).into_owned();
    let theta2 = omega.norm_squared();
    let theta = theta2.sqrt();
    // Taylor series below 1e-3 rad, where 1 - cos and θ - sin cancel.
    let (c1, c2) = if theta < 1e-3 {
        (0.5 - theta2 / 24.0, 1.0 / 6.0 - theta2 / 120.0)
    } else {
        (
            (1.0 - theta.cos()) / theta2,
            (theta - theta.sin()) / (theta2 * theta),
        )
    };
    let k = skew(&omega);
    let jl = Matrix3::identity() + k * c1 + k * k * c2;
    Isometry3::from_parts(
        Translation3::from(jl * v),
        UnitQuaternion::from_scaled_axis(omega),
    )
}

fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

fn f64s(p: &[f32; 3]) -> Vector3<f64> {
    Vector3::from(*p).cast()
}

fn cov64(c: &[f32; 9]) -> Matrix3<f64> {
    Matrix3::from_row_slice(c).cast()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "f32 is the storage type of the search"
)]
fn f32s(p: &Vector3<f64>) -> [f32; 3] {
    [p.x as f32, p.y as f32, p.z as f32]
}

/// A voxel id as a correspondence; [`VoxelHash`] holds at most `u32::MAX` points.
fn voxel_id(id: usize) -> u32 {
    u32::try_from(id).unwrap_or(NONE)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "point counts stay far below 2^53"
)]
fn count64(n: usize) -> f64 {
    n as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn se3_exp_matches_the_closed_form_and_its_series() {
        let d = Vector6::new(0.1, -0.2, 0.3, 1.0, 2.0, -0.5);
        let t = se3_exp(&d);
        // exp of a twist applied to a point equals integrating its motion: check against the
        // rotation and the translation of a screw with axis w.
        let w = Vector3::new(0.1, -0.2, 0.3);
        assert!((t.rotation.scaled_axis() - w).norm() < 1e-12);
        let small = se3_exp(&(d * 1e-4));
        let tiny = Vector6::new(1e-4, -2e-4, 3e-4, 1.0, 2.0, -0.5);
        let big = se3_exp(&(tiny * (1.0 + 1e-9)));
        assert!((se3_exp(&tiny).translation.vector - big.translation.vector).norm() < 1e-8);
        assert!((small.translation.vector - Vector3::new(1e-4, 2e-4, -0.5e-4)).norm() < 1e-7);
        assert_eq!(se3_exp(&Vector6::zeros()), Isometry3::identity());
    }

    #[test]
    fn kernels_weigh_inliers_one_and_outliers_less() {
        for k in [
            Kernel::Huber(1.0),
            Kernel::Cauchy(1.0),
            Kernel::GemanMcClure(1.0),
            Kernel::Tukey(1.0),
            Kernel::Welsch(1.0),
        ] {
            assert!((k.weight(0.0) - 1.0).abs() < 1e-12, "{k:?}");
            assert!(k.weight(3.0) < k.weight(0.5), "{k:?}");
            assert!((k.weight(-2.0) - k.weight(2.0)).abs() < 1e-12, "{k:?}");
        }
        assert!((Kernel::Huber(1.0).weight(4.0) - 0.25).abs() < 1e-12);
        assert!((Kernel::Cauchy(2.0).weight(2.0) - 0.5).abs() < 1e-12);
        assert!((Kernel::GemanMcClure(2.0).weight(2.0) - 0.25).abs() < 1e-12);
        assert!(Kernel::Tukey(1.0).weight(1.5).abs() < 1e-12);
        assert!((Kernel::Welsch(1.0).weight(1.0) - (-1.0_f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn kernel_losses_have_the_weights_as_derivative() {
        for k in [
            Kernel::Huber(0.7),
            Kernel::Cauchy(0.7),
            Kernel::GemanMcClure(0.7),
            Kernel::Tukey(0.7),
            Kernel::Welsch(0.7),
        ] {
            assert_eq!(k.loss(0.0), 0.0, "{k:?}");
            for r in [0.1, 0.5, 0.69, 0.71, 1.3, 4.0] {
                let h = 1e-6;
                let slope = (k.loss(r + h) - k.loss(r - h)) / (2.0 * h);
                assert!((slope - r * k.weight(r)).abs() < 1e-8, "{k:?} at {r}");
                assert!(k.loss(r) <= 0.5 * r * r + 1e-15, "{k:?} at {r}");
            }
        }
        assert!((Kernel::Huber(1.0).loss(3.0) - 2.5).abs() < 1e-15);
        assert!((Kernel::Tukey(1.0).loss(2.0) - 1.0 / 6.0).abs() < 1e-15);
        assert!((Kernel::Welsch(2.0).loss(1e9) - 2.0).abs() < 1e-15);
    }

    #[test]
    fn degeneracy_does_not_depend_on_the_rotation_centre() {
        // A sphere seen point-to-plane: the rows nᵀ [p×n... ] about its centre have no rotation
        // part; shifted by o they gain one that the translation absorbs.
        let mut h = Matrix6::zeros();
        let o = Vector3::new(0.3, -0.2, 0.1);
        for k in 0..50 {
            let t = f64::from(k);
            let n = Vector3::new(
                (t * 0.7).sin() * (t * 1.3).cos(),
                (t * 0.7).sin() * (t * 1.3).sin(),
                (t * 0.7).cos(),
            );
            let mut row = Vector6::zeros();
            row.fixed_rows_mut::<3>(0).copy_from(&(n - o).cross(&n));
            row.fixed_rows_mut::<3>(3).copy_from(&n);
            h += row * row.transpose();
        }
        let (rot, trans) = degeneracy(&h);
        assert!(rot.amax() < 1e-9 * trans[0], "{rot} {trans}");
        assert!(h.fixed_view::<3, 3>(0, 0).amax() > 1.0);
        let (rot, trans) = degeneracy(&Matrix6::zeros());
        assert_eq!((rot, trans), (Vector3::zeros(), Vector3::zeros()));
    }

    #[test]
    fn solve_falls_back_on_singular_systems() {
        let mut h = Matrix6::zeros();
        h[(3, 3)] = 2.0;
        let b = Vector6::new(1.0, 0.0, 0.0, 4.0, 0.0, 0.0);
        // λ = 0: Cholesky fails, the pseudo-inverse moves only along the constrained axis.
        let x = solve(&h, &b, 0.0).unwrap();
        assert!((x - Vector6::new(0.0, 0.0, 0.0, -2.0, 0.0, 0.0)).norm() < 1e-12);
        let damped = solve(&h, &b, 1.0).unwrap();
        assert!((damped[3] + 4.0 / 3.0).abs() < 1e-12);
        let mut nan = h;
        nan[(0, 0)] = f64::NAN;
        assert!(solve(&nan, &b, 0.0).is_none());
    }

    #[test]
    fn kabsch_recovers_a_rotation_without_reflection() {
        let truth = Isometry3::new(Vector3::new(0.3, -0.1, 0.2), Vector3::new(0.2, 0.1, -0.4));
        let pts = [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
            [1.0, 1.0, 1.0],
        ];
        let mut s = Sums::zero();
        for p in pts {
            let p = Vector3::from(p);
            let q = (truth * Point3::from(p)).coords;
            s.w += 1.0;
            s.p += p;
            s.q += q;
            s.qp += q * p.transpose();
        }
        let got = kabsch(&Isometry3::identity(), &s);
        assert!((got.to_homogeneous() - truth.to_homogeneous()).amax() < 1e-12);
        assert_eq!(kabsch(&truth, &Sums::zero()), truth);
    }

    /// The cached rows of neighboring voxels find what a lookup per offset finds, ties to the
    /// first offset included.
    #[test]
    #[expect(clippy::cast_precision_loss, reason = "small test indices")]
    fn cached_voxel_neighbors_match_a_lookup_per_offset() {
        let pts: Vec<[f32; 3]> = (0..3000)
            .map(|i| {
                let t = i as f32 * 0.37;
                [2.0 * t.sin(), 2.0 * (1.3 * t).cos(), (0.7 * t).sin()]
            })
            .collect();
        let covs = vec![[1e-3, 0.0, 0.0, 0.0, 1e-3, 0.0, 0.0, 0.0, 1e-3]; pts.len()];
        let view = View {
            points: &pts,
            normals: None,
            covs: Some(&covs),
            colors: None,
        };
        for neighbors in [
            VoxelNeighbors::Center,
            VoxelNeighbors::Faces,
            VoxelNeighbors::Cube,
        ] {
            for method in [
                Method::Vgicp {
                    voxel_size: 0.3,
                    neighbors,
                },
                Method::Ndt {
                    voxel_size: 0.3,
                    neighbors,
                },
            ] {
                let s = Settings {
                    method,
                    max_correspondence_distance: 0.4,
                    ..Settings::default()
                };
                let index = Index::new(view, &s).unwrap();
                let Index::Voxels {
                    hash, means, infos, ..
                } = &index
                else {
                    panic!("{method:?} builds voxels");
                };
                let target = Target {
                    view,
                    index: &index,
                };
                let mut found = 0;
                for i in 0..1000 {
                    let p = pts[(7 * i) % pts.len()];
                    let shift = 0.05 * (i % 9) as f32 - 0.2;
                    let q = f64s(&[p[0] + shift, p[1] - 0.5 * shift, p[2] + 0.1]);
                    let key = hash.voxel_of(f32s(&q)).unwrap();
                    let mut want: Option<(f64, u32)> = None;
                    for o in neighbors.offsets() {
                        let Some(id) = hash.index([0, 1, 2].map(|d| key[d] + o[d])) else {
                            continue;
                        };
                        let d = means[id] - q;
                        let max = f64::from(s.max_correspondence_distance);
                        if d.norm_squared().is_nan() || d.norm_squared() > max * max {
                            continue;
                        }
                        let score = infos.get(id).map_or(d.norm_squared(), |m| d.dot(&(m * d)));
                        if want.is_none_or(|(b, _)| score < b) {
                            want = Some((score, voxel_id(id)));
                        }
                    }
                    let got = target.nearest(&q, NONE, &s, &mut Vec::new());
                    assert_eq!(got, want.map(|(_, id)| id), "{method:?} {q}");
                    found += usize::from(got.is_some());
                }
                assert!(found > 300, "{method:?} {found}");
            }
        }
    }

    #[test]
    fn voxel_offsets_follow_small_gicp() {
        assert_eq!(VoxelNeighbors::Center.offsets(), [[0; 3]]);
        assert_eq!(VoxelNeighbors::Faces.offsets().len(), 7);
        let cube = VoxelNeighbors::Cube.offsets();
        assert_eq!(
            (cube.len(), cube[0], cube[1]),
            (27, [-1, -1, -1], [-1, -1, 0])
        );
    }

    #[test]
    fn settings_are_validated() {
        let ok = Settings::default();
        assert!(ok.validate().is_ok());
        let bad = [
            Settings {
                max_correspondence_distance: 0.0,
                ..ok
            },
            Settings {
                max_correspondence_distance: f32::NAN,
                ..ok
            },
            Settings {
                translation_eps: -1.0,
                ..ok
            },
            Settings {
                kernel: Some(Kernel::Huber(0.0)),
                ..ok
            },
            Settings {
                optimizer: Optimizer::GaussNewton { lambda: -1.0 },
                ..ok
            },
            Settings {
                optimizer: Optimizer::LevenbergMarquardt {
                    initial_lambda: 1e-3,
                    lambda_factor: 1.0,
                    max_inner_iterations: 10,
                },
                ..ok
            },
            Settings {
                method: Method::Gicp,
                optimizer: Optimizer::ClosedForm,
                ..ok
            },
        ];
        for s in bad {
            assert!(matches!(s.validate(), Err(Error::Value(_))), "{s:?}");
        }
        let unbounded = Settings {
            max_correspondence_distance: f32::INFINITY,
            ..ok
        };
        assert!(unbounded.validate().is_ok());
    }
}
