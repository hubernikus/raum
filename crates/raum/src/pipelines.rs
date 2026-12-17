// Derived from Open3D 0.20.0 (MIT), https://github.com/isl-org/Open3D
// cpp/open3d/pipelines/registration/{PoseGraph,GlobalOptimization,Registration}.cpp and
// examples/python/pipelines/multiway_registration.py.
// Copyright (c) 2018-2026 www.open3d.org.

//! Pose graphs and multi-scan registration.
//!
//! A [`PoseGraph`] holds one pose per scan (node), mapping the scan into a common world frame,
//! and edges between pairs of scans: the relative transform a pairwise registration measured,
//! its 6x6 information matrix and whether the edge is an uncertain loop closure.
//! [`global_optimization`] moves the nodes to agree with the edges, as `Open3D`'s
//! `global_optimization` with `GlobalOptimizationLevenbergMarquardt`, and drops the loop
//! closures that disagree. [`multiway_registration`] builds such a graph from a sequence of
//! scans with [`registration::icp`] (Choi, Zhou and Koltun, "Robust Reconstruction of Indoor
//! Scenes", CVPR 2015, as `Open3D`'s multiway registration tutorial) and optimizes it.
//!
//! # Conventions
//! Node `i` is the pose `P_i` mapping scan `i` into the world. An edge from `source` to
//! `target` carries `X ≈ P_target⁻¹ P_source`, which maps the source scan onto the target
//! scan: the transform of [`registration::icp`] with the source scan as source.
//! Edges are `Open3D`'s `PoseGraphEdge(source_node_id, target_node_id, transformation, ...)`.
//!
//! # Optimization
//! The misalignment of an edge is `e = v(X⁻¹ P_target⁻¹ P_source)`, where `v(M)` takes the
//! skew part of the rotation block, `(M₂₁ - M₁₂) / 2` and so on, and the translation (rotation
//! first). The objective with the line process of Choi et al. is
//! `Σ l eᵀ Λ e + μ (√l - 1)²` over the edges, with the information `Λ` and the confidence `l`,
//! fixed at 1 for certain edges. For an uncertain edge the optimal confidence is
//! `l = (μ / (μ + eᵀ Λ e))²`, recomputed after every accepted step.
//! `μ = preference_loop_closure · max_correspondence_distance² · max(1, mean Λ₅₅)`, Choi et
//! al.'s `μ = τ²` per correspondence: for [`information_matrix`] `Λ₅₅` counts the
//! correspondences.
//! Each step perturbs every pose on the left, `P ← exp(δ) P`, with the rotation of `δ` as
//! Z-Y-X Euler angles, and solves the damped normal equations `(H + λI) δ = b` by Cholesky,
//! with `Open3D`'s Levenberg-Marquardt schedule for `λ`.
//! [`global_optimization`] runs this twice, as `Open3D`: once on the whole graph, then again
//! without the uncertain edges whose confidence fell to [`OptimizationSettings::edge_prune_threshold`]
//! or below. It then moves all poses rigidly so that the reference node keeps its input pose.
//!
//! The normal equations are dense, `6n × 6n` for `n` nodes, which suits graphs of up to a
//! few hundred scans.
//!
//! # Determinism
//! Edges are linearized in parallel and summed in edge order, so results do not depend on the
//! number of threads.

use std::collections::VecDeque;

use nalgebra::{
    DMatrix, DVector, Isometry3, Matrix3, Matrix4, Matrix6, Point3, Translation3, UnitQuaternion,
    Vector6,
};
use rayon::prelude::*;

use crate::core::{Error, PointCloud, Result, Transform};
use crate::registration::{self, CHUNK, Method, Settings};
use crate::spatial::KdTree;

/// An edge of a [`PoseGraph`]: what a pairwise registration measured between two nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseGraphEdge {
    /// The index of the source node.
    pub source: usize,
    /// The index of the target node.
    pub target: usize,
    /// The transform mapping the source scan onto the target scan.
    pub transform: Isometry3<f64>,
    /// The information matrix of the misalignment, rotation first, such as
    /// [`information_matrix`].
    pub information: Matrix6<f64>,
    /// Whether the edge is a loop closure that may be an outlier; only uncertain edges get a
    /// confidence below 1 and are pruned.
    pub uncertain: bool,
    /// The line-process weight `l` in `[0, 1]`, as [`global_optimization`] left it.
    pub confidence: f64,
}

impl PoseGraphEdge {
    /// An edge with confidence 1.
    #[must_use]
    pub fn new(
        source: usize,
        target: usize,
        transform: Isometry3<f64>,
        information: Matrix6<f64>,
        uncertain: bool,
    ) -> Self {
        Self {
            source,
            target,
            transform,
            information,
            uncertain,
            confidence: 1.0,
        }
    }
}

/// Node poses mapping each scan into the world, and edges between them, as `Open3D`'s
/// `PoseGraph`. Poses are f64 because long chains of them drift in f32.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PoseGraph {
    /// The pose of each node.
    pub nodes: Vec<Isometry3<f64>>,
    /// The edges between nodes.
    pub edges: Vec<PoseGraphEdge>,
}

impl PoseGraph {
    fn validate(&self) -> Result<()> {
        let n = self.nodes.len();
        let finite = |p: &Isometry3<f64>| {
            p.translation.vector.iter().all(|v| v.is_finite())
                && p.rotation.coords.iter().all(|v| v.is_finite())
        };
        if !self.nodes.iter().all(finite) {
            return Err(Error::Value("a node pose is not finite".into()));
        }
        for (k, e) in self.edges.iter().enumerate() {
            if e.source >= n || e.target >= n {
                return Err(Error::Value(format!(
                    "edge {k} joins nodes {} and {}, but the graph has {n} nodes",
                    e.source, e.target
                )));
            }
            if !finite(&e.transform) || e.information.iter().any(|v| !v.is_finite()) {
                return Err(Error::Value(format!(
                    "edge {k} has a non-finite transform or information"
                )));
            }
            if !(0.0..=1.0).contains(&e.confidence) {
                return Err(Error::Value(format!(
                    "edge {k} has the confidence {}, outside [0, 1]",
                    e.confidence
                )));
            }
        }
        if n > 0 && self.reachable() < n {
            return Err(Error::Value(
                "the pose graph is not connected; optimize each part on its own".into(),
            ));
        }
        Ok(())
    }

    /// The number of nodes reachable from node 0 along edges in either direction.
    fn reachable(&self) -> usize {
        let mut adjacent = vec![Vec::new(); self.nodes.len()];
        for e in &self.edges {
            adjacent[e.source].push(e.target);
            adjacent[e.target].push(e.source);
        }
        let mut seen = vec![false; self.nodes.len()];
        seen[0] = true;
        let mut queue = VecDeque::from([0]);
        let mut count = 1;
        while let Some(i) = queue.pop_front() {
            for &j in &adjacent[i] {
                if !seen[j] {
                    seen[j] = true;
                    count += 1;
                    queue.push_back(j);
                }
            }
        }
        count
    }
}

/// The settings of [`global_optimization`]: `Open3D`'s `GlobalOptimizationOption` and
/// `GlobalOptimizationConvergenceCriteria`, with their defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptimizationSettings {
    /// The correspondence distance in meters the information matrices were computed with;
    /// sets the line-process weight `μ`.
    pub max_correspondence_distance: f64,
    /// Uncertain edges with a confidence at or below this are pruned before the second run.
    pub edge_prune_threshold: f64,
    /// Scales `μ`: larger values keep more loop closures.
    pub preference_loop_closure: f64,
    /// The node whose input pose the output keeps, `None` to leave the gauge where the
    /// optimization ends. Ignored for a graph without nodes.
    pub reference_node: Option<usize>,
    /// The largest number of accepted steps per run.
    pub max_iterations: usize,
    /// The largest number of tries per step; reaching it ends the run (as `Open3D`).
    pub max_iterations_lm: usize,
    /// Stops when `|δ| < min_relative_increment · (|x| + min_relative_increment)` for the
    /// stacked Euler-angle-and-translation vector `x` of the poses.
    pub min_relative_increment: f64,
    /// Stops when an accepted step lowers the objective by less than this fraction.
    pub min_relative_residual_increment: f64,
    /// Stops when every entry of `b` is below this in magnitude.
    pub min_right_term: f64,
    /// Stops when the objective is below this.
    pub min_residual: f64,
    /// Bounds the factor that shrinks `λ` after an accepted step from above ...
    pub upper_scale_factor: f64,
    /// ... and from below.
    pub lower_scale_factor: f64,
}

impl Default for OptimizationSettings {
    fn default() -> Self {
        Self {
            max_correspondence_distance: 0.075,
            edge_prune_threshold: 0.25,
            preference_loop_closure: 1.0,
            reference_node: None,
            max_iterations: 100,
            max_iterations_lm: 20,
            min_relative_increment: 1e-6,
            min_relative_residual_increment: 1e-6,
            min_right_term: 1e-6,
            min_residual: 1e-6,
            upper_scale_factor: 2.0 / 3.0,
            lower_scale_factor: 1.0 / 3.0,
        }
    }
}

impl OptimizationSettings {
    fn validate(&self, nodes: usize) -> Result<()> {
        let nonneg = |v: f64| v.is_finite() && v >= 0.0;
        let checks = [
            (
                "max_correspondence_distance",
                self.max_correspondence_distance,
            ),
            ("preference_loop_closure", self.preference_loop_closure),
            ("min_relative_increment", self.min_relative_increment),
            (
                "min_relative_residual_increment",
                self.min_relative_residual_increment,
            ),
            ("min_right_term", self.min_right_term),
            ("min_residual", self.min_residual),
        ];
        for (what, v) in checks {
            if !nonneg(v) {
                return Err(Error::Value(format!(
                    "{what} must be non-negative and finite, not {v}"
                )));
            }
        }
        if !(0.0..=1.0).contains(&self.edge_prune_threshold) {
            return Err(Error::Value(format!(
                "edge_prune_threshold must be in [0, 1], not {}",
                self.edge_prune_threshold
            )));
        }
        let (lo, hi) = (self.lower_scale_factor, self.upper_scale_factor);
        if !(lo > 0.0 && lo <= hi && hi < 1.0) {
            return Err(Error::Value(format!(
                "the scale factors must satisfy 0 < lower <= upper < 1, not {lo} and {hi}"
            )));
        }
        if let Some(r) = self.reference_node
            && r >= nodes
            && nodes > 0
        {
            return Err(Error::Value(format!(
                "reference_node {r} is not one of the {nodes} nodes"
            )));
        }
        Ok(())
    }
}

/// The optimized copy of `graph`: new node poses, and the edges that survived pruning, in
/// order, with their final confidences; see the [module](self) documentation.
///
/// # Errors
/// [`Error::Value`] when a setting is out of range, an edge names a missing node, a pose,
/// transform or information is not finite, a confidence lies outside `[0, 1]`, or the graph
/// is not connected.
pub fn global_optimization(
    graph: &PoseGraph,
    settings: &OptimizationSettings,
) -> Result<PoseGraph> {
    settings.validate(graph.nodes.len())?;
    graph.validate()?;
    let mut out = graph.clone();
    optimize(&mut out.nodes, &mut out.edges, settings);
    out.edges
        .retain(|e| !e.uncertain || e.confidence > settings.edge_prune_threshold);
    optimize(&mut out.nodes, &mut out.edges, settings);
    if let Some(r) = settings.reference_node.filter(|&r| r < graph.nodes.len()) {
        let fix = graph.nodes[r] * out.nodes[r].inverse();
        for p in &mut out.nodes {
            *p = fix * *p;
            p.rotation.renormalize();
        }
        out.nodes[r] = graph.nodes[r];
    }
    Ok(out)
}

/// One Levenberg-Marquardt run of `Open3D`'s `GlobalOptimizationLevenbergMarquardt`.
fn optimize(nodes: &mut [Isometry3<f64>], edges: &mut [PoseGraphEdge], s: &OptimizationSettings) {
    if nodes.is_empty() {
        return;
    }
    let mu = line_process_weight(edges, s);
    let mut zeta = misalignments(nodes, edges);
    let mut current = objective(edges, &zeta, mu);
    update_confidence(edges, &zeta, mu);
    let mut x = pose_vector(nodes);
    let (mut h, mut b) = normal_equations(nodes, edges, &zeta);
    let mut lambda = 1e-5 * h.diagonal().max();
    let mut nu = 2.0;
    let mut rho = 0.0;
    let mut stop = b.amax() < s.min_right_term || s.max_iterations == 0;
    let mut iterations = 0;
    while !stop {
        let mut tries = 0;
        loop {
            let Some(delta) = solve(&h, lambda, &b) else {
                return;
            };
            stop = delta.norm() < s.min_relative_increment * (x.norm() + s.min_relative_increment);
            if !stop {
                let moved = updated(nodes, &delta);
                let zeta_new = misalignments(&moved, edges);
                let new = objective(edges, &zeta_new, mu);
                rho = (current - new) / (delta.dot(&(&delta * lambda + &b)) + 1e-3);
                if rho > 0.0 {
                    if current - new < s.min_relative_residual_increment * current {
                        stop = true;
                        break;
                    }
                    let alpha = (1.0 - (2.0 * rho - 1.0).powi(3)).min(s.upper_scale_factor);
                    lambda *= alpha.max(s.lower_scale_factor);
                    nu = 2.0;
                    current = new;
                    zeta = zeta_new;
                    nodes.copy_from_slice(&moved);
                    x = pose_vector(nodes);
                    update_confidence(edges, &zeta, mu);
                    (h, b) = normal_equations(nodes, edges, &zeta);
                    if b.amax() < s.min_right_term {
                        stop = true;
                        break;
                    }
                } else {
                    lambda *= nu;
                    nu *= 2.0;
                }
            }
            tries += 1;
            stop = stop || tries >= s.max_iterations_lm;
            if rho > 0.0 || stop {
                break;
            }
        }
        iterations += 1;
        stop = stop || current < s.min_residual || iterations >= s.max_iterations;
    }
}

fn line_process_weight(edges: &[PoseGraphEdge], s: &OptimizationSettings) -> f64 {
    if edges.is_empty() {
        return 0.0;
    }
    let mean = edges.iter().map(|e| e.information[(5, 5)]).sum::<f64>()
        / f64::from(u32::try_from(edges.len()).unwrap_or(u32::MAX));
    s.preference_loop_closure * s.max_correspondence_distance.powi(2) * mean.max(1.0)
}

/// `v(M)`: the skew part of the rotation block and the translation of `M`.
fn linearized(m: &Matrix4<f64>) -> Vector6<f64> {
    Vector6::new(
        (m[(2, 1)] - m[(1, 2)]) / 2.0,
        (m[(0, 2)] - m[(2, 0)]) / 2.0,
        (m[(1, 0)] - m[(0, 1)]) / 2.0,
        m[(0, 3)],
        m[(1, 3)],
        m[(2, 3)],
    )
}

/// `X⁻¹ P_target⁻¹` and `P_source` of an edge, as matrices.
fn edge_frames(nodes: &[Isometry3<f64>], e: &PoseGraphEdge) -> (Matrix4<f64>, Matrix4<f64>) {
    (
        (e.transform.inverse() * nodes[e.target].inverse()).to_homogeneous(),
        nodes[e.source].to_homogeneous(),
    )
}

fn misalignments(nodes: &[Isometry3<f64>], edges: &[PoseGraphEdge]) -> Vec<Vector6<f64>> {
    edges
        .par_iter()
        .map(|e| {
            let (a, p) = edge_frames(nodes, e);
            linearized(&(a * p))
        })
        .collect()
}

fn objective(edges: &[PoseGraphEdge], zeta: &[Vector6<f64>], mu: f64) -> f64 {
    edges
        .iter()
        .zip(zeta)
        .map(|(e, z)| {
            e.confidence * z.dot(&(e.information * z)) + mu * (e.confidence.sqrt() - 1.0).powi(2)
        })
        .sum()
}

fn update_confidence(edges: &mut [PoseGraphEdge], zeta: &[Vector6<f64>], mu: f64) {
    for (e, z) in edges.iter_mut().zip(zeta) {
        if e.uncertain {
            let l = mu / (mu + z.dot(&(e.information * z)));
            e.confidence = l * l;
        }
    }
}

/// The generators of the left perturbation, rotation about x, y, z, then translation.
fn generators() -> [Matrix4<f64>; 6] {
    let mut g = [Matrix4::zeros(); 6];
    for (k, (i, j)) in [(2, 1), (0, 2), (1, 0)].into_iter().enumerate() {
        g[k][(i, j)] = 1.0;
        g[k][(j, i)] = -1.0;
        g[k + 3][(k, 3)] = 1.0;
    }
    g
}

/// `H` and `b = -Jᵀ L Λ e` over the edges, for the source Jacobian `J_s` (the target's is
/// `-J_s`, since `v` is linear).
fn normal_equations(
    nodes: &[Isometry3<f64>],
    edges: &[PoseGraphEdge],
    zeta: &[Vector6<f64>],
) -> (DMatrix<f64>, DVector<f64>) {
    let gens = generators();
    let blocks: Vec<(Matrix6<f64>, Vector6<f64>)> = edges
        .par_iter()
        .zip(zeta)
        .map(|(e, z)| {
            let (a, p) = edge_frames(nodes, e);
            let mut js = Matrix6::zeros();
            for (k, gk) in gens.iter().enumerate() {
                js.set_column(k, &linearized(&(a * gk * p)));
            }
            let jt_info = js.transpose() * e.information * e.confidence;
            (jt_info * js, jt_info * z)
        })
        .collect();
    let dim = nodes.len() * 6;
    let mut h = DMatrix::zeros(dim, dim);
    let mut b = DVector::zeros(dim);
    for (e, (e_h, e_b)) in edges.iter().zip(&blocks) {
        let (src, tgt) = (e.source * 6, e.target * 6);
        for (row, col, sign) in [
            (src, src, 1.0),
            (src, tgt, -1.0),
            (tgt, src, -1.0),
            (tgt, tgt, 1.0),
        ] {
            let mut view = h.fixed_view_mut::<6, 6>(row, col);
            view += e_h * sign;
        }
        let mut b_src = b.fixed_rows_mut::<6>(src);
        b_src -= e_b;
        let mut b_tgt = b.fixed_rows_mut::<6>(tgt);
        b_tgt += e_b;
    }
    (h, b)
}

fn solve(h: &DMatrix<f64>, lambda: f64, b: &DVector<f64>) -> Option<DVector<f64>> {
    let damped = h + DMatrix::identity(h.nrows(), h.ncols()) * lambda;
    let delta = damped.cholesky()?.solve(b);
    delta.iter().all(|v| v.is_finite()).then_some(delta)
}

fn updated(nodes: &[Isometry3<f64>], delta: &DVector<f64>) -> Vec<Isometry3<f64>> {
    nodes
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let d = delta.fixed_rows::<6>(i * 6);
            let step = Isometry3::from_parts(
                Translation3::new(d[3], d[4], d[5]),
                UnitQuaternion::from_euler_angles(d[0], d[1], d[2]),
            );
            let mut q = step * p;
            q.rotation.renormalize();
            q
        })
        .collect()
}

/// The stacked Z-Y-X Euler angles and translations of the poses, `Open3D`'s
/// `TransformMatrix4dToVector6d`, for the relative increment criterion.
fn pose_vector(nodes: &[Isometry3<f64>]) -> DVector<f64> {
    DVector::from_iterator(
        nodes.len() * 6,
        nodes.iter().flat_map(|p| {
            let r = p.rotation.to_rotation_matrix().into_inner();
            let sy = r[(0, 0)].hypot(r[(1, 0)]);
            let angles = if sy < 1e-6 {
                [(-r[(1, 2)]).atan2(r[(1, 1)]), (-r[(2, 0)]).atan2(sy), 0.0]
            } else {
                [
                    r[(2, 1)].atan2(r[(2, 2)]),
                    (-r[(2, 0)]).atan2(sy),
                    r[(1, 0)].atan2(r[(0, 0)]),
                ]
            };
            let t = p.translation.vector;
            [angles[0], angles[1], angles[2], t.x, t.y, t.z]
        }),
    )
}

/// The information matrix of the correspondences of each source segment under
/// `transforms[b]` (or `transforms[0]`) to the target segment, as `Open3D`'s
/// `GetInformationMatrixFromPointClouds`: `Σ JᵀJ` with `J = [-[q]×, I]` over the target points
/// `q` matched by the nearest-point search of [`registration::icp`] within
/// `max_correspondence_distance` meters, inclusive. Entry `(5, 5)` is the number of
/// correspondences.
///
/// # Errors
/// [`Error::Value`] when the distance is not positive, and the errors of
/// [`registration::evaluate`].
pub fn information_matrix(
    source: &PointCloud,
    target: &PointCloud,
    transforms: &[Transform],
    max_correspondence_distance: f32,
) -> Result<Vec<Matrix6<f64>>> {
    let d = max_correspondence_distance;
    if d.is_nan() || d <= 0.0 {
        return Err(Error::Value(format!(
            "max_correspondence_distance must be positive, not {d}"
        )));
    }
    let tfs = registration::per_segment(source, target, transforms)?;
    let src: &[[f32; 3]] = source.positions().as_slice()?.as_chunks().0;
    let tgt: &[[f32; 3]] = target.positions().as_slice()?.as_chunks().0;
    registration::segments(source, target)
        .zip(tfs)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|((s, t), tf)| {
            let tgt = &tgt[t];
            let tree = KdTree::new(tgt)?;
            let tf = tf.cast::<f64>();
            let parts: Vec<Matrix6<f64>> = src[s]
                .par_chunks(CHUNK)
                .map(|chunk| {
                    let mut acc = Matrix6::zeros();
                    let mut buf = Vec::with_capacity(1);
                    for p in chunk.iter().filter(|p| p.iter().all(|v| v.is_finite())) {
                        let q = tf * Point3::from(p.map(f64::from));
                        #[expect(clippy::cast_possible_truncation, reason = "queries are f32")]
                        let q = [q.x as f32, q.y as f32, q.z as f32];
                        tree.nearest_into(q, d * d, &mut buf);
                        if let Some(nb) = buf.first() {
                            let q = tgt[nb.index as usize].map(f64::from);
                            let mut j = nalgebra::Matrix3x6::zeros();
                            j.fixed_view_mut::<3, 3>(0, 0).copy_from(&-Matrix3::new(
                                0.0, -q[2], q[1], q[2], 0.0, -q[0], -q[1], q[0], 0.0,
                            ));
                            j.fixed_view_mut::<3, 3>(0, 3)
                                .copy_from(&Matrix3::identity());
                            acc += j.transpose() * j;
                        }
                    }
                    acc
                })
                .collect();
            Ok(parts.iter().sum())
        })
        .collect()
}

/// The settings of [`multiway_registration`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiwaySettings {
    /// The registration of each pair; its `max_correspondence_distance` is the fine distance,
    /// also used for the information matrices and the line process.
    pub icp: Settings,
    /// The correspondence distance in meters of a first, coarse ICP of each pair, `None` to
    /// run only the fine one. `Open3D`'s tutorial uses 10 times the fine distance.
    pub coarse_distance: Option<f32>,
    /// The optimization; its `max_correspondence_distance` is replaced by the fine distance.
    pub optimization: OptimizationSettings,
}

impl Default for MultiwaySettings {
    /// Point-to-plane ICP (the target scans need normals), and the first scan as the
    /// reference, as `Open3D`'s tutorial.
    fn default() -> Self {
        Self {
            icp: Settings {
                method: Method::PointToPlane,
                ..Settings::default()
            },
            coarse_distance: None,
            optimization: OptimizationSettings {
                reference_node: Some(0),
                ..OptimizationSettings::default()
            },
        }
    }
}

/// Registers a sequence of scans into one frame: the optimized [`PoseGraph`] with one node per
/// scan, mapping it into the frame of the first initial pose.
///
/// As `Open3D`'s multiway registration tutorial: every pair `i < j` is registered with
/// [`registration::icp`] (coarse, then fine), consecutive scans as certain odometry edges and
/// all others as uncertain loop closures, each with its [`information_matrix`] at the fine
/// distance; then [`global_optimization`] prunes the wrong loop closures. Odometry starts from
/// the relative initial poses `init` (identity for every scan when empty); loop closures from
/// the poses chained along the odometry. Loop closures without any correspondence are left
/// out.
///
/// # Errors
/// [`Error::Shape`] when `init` is neither empty nor one pose per scan, [`Error::Offsets`]
/// when a scan is a batch, [`Error::Value`] when the coarse distance is not positive, and the
/// errors of [`registration::icp`] and [`global_optimization`].
pub fn multiway_registration(
    scans: &[&PointCloud],
    init: &[Isometry3<f64>],
    settings: &MultiwaySettings,
) -> Result<PoseGraph> {
    let n = scans.len();
    if !init.is_empty() && init.len() != n {
        return Err(Error::Shape(format!(
            "{} initial poses for {n} scans; give none or {n}",
            init.len()
        )));
    }
    if let Some(k) = scans.iter().position(|s| s.batch_size() != 1) {
        return Err(Error::Offsets(format!(
            "scan {k} is a batch of {} clouds",
            scans[k].batch_size()
        )));
    }
    if let Some(d) = settings.coarse_distance
        && (d.is_nan() || d <= 0.0)
    {
        return Err(Error::Value(format!(
            "coarse_distance must be positive, not {d}"
        )));
    }
    let start = |i: usize| init.get(i).copied().unwrap_or_else(Isometry3::identity);
    let pair = |i: usize, j: usize, guess: Isometry3<f64>| -> Result<PoseGraphEdge> {
        let (src, tgt) = (scans[i], scans[j]);
        let mut pose = guess;
        if let Some(d) = settings.coarse_distance {
            let coarse = Settings {
                max_correspondence_distance: d,
                ..settings.icp
            };
            pose = registration::icp(src, tgt, &[pose.cast()], &coarse)?[0].pose;
        }
        let fine = registration::icp(src, tgt, &[pose.cast()], &settings.icp)?.remove(0);
        let info = information_matrix(
            src,
            tgt,
            &[fine.transform],
            settings.icp.max_correspondence_distance,
        )?[0];
        Ok(PoseGraphEdge::new(i, j, fine.pose, info, j > i + 1))
    };
    let odometry = (1..n)
        .into_par_iter()
        .map(|j| pair(j - 1, j, start(j).inverse() * start(j - 1)))
        .collect::<Result<Vec<_>>>()?;
    let mut nodes = Vec::with_capacity(n);
    if n > 0 {
        nodes.push(start(0));
    }
    for e in &odometry {
        let next = nodes[e.source] * e.transform.inverse();
        nodes.push(next);
    }
    let loops = (0..n)
        .flat_map(|i| (i + 2..n).map(move |j| (i, j)))
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(i, j)| pair(i, j, nodes[j].inverse() * nodes[i]))
        .collect::<Result<Vec<_>>>()?;
    let mut edges = Vec::with_capacity(odometry.len() + loops.len());
    let mut loops = loops.into_iter().peekable();
    for odo in odometry {
        edges.push(odo);
        while let Some(e) = loops.next_if(|e| e.source == odo.source) {
            if e.information[(5, 5)] > 0.0 {
                edges.push(e);
            }
        }
    }
    let optimization = OptimizationSettings {
        max_correspondence_distance: f64::from(settings.icp.max_correspondence_distance),
        ..settings.optimization
    };
    global_optimization(&PoseGraph { nodes, edges }, &optimization)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generators_are_the_derivative_of_the_euler_step() {
        let g = generators();
        let eps = 1e-7;
        for k in 0..6 {
            let mut d = DVector::zeros(6);
            d[k] = eps;
            let step = updated(&[Isometry3::identity()], &d)[0].to_homogeneous();
            let numeric = (step - Matrix4::identity()) / eps;
            assert!((numeric - g[k]).amax() < 1e-6, "generator {k}");
        }
    }

    #[test]
    fn pose_vector_inverts_the_euler_step() {
        let mut d = DVector::from_vec(vec![0.3, -0.2, 1.1, 1.0, 2.0, 3.0]);
        let p = updated(&[Isometry3::identity()], &d)[0];
        let x = pose_vector(&[p]);
        d -= x;
        assert!(d.amax() < 1e-12);
    }
}
