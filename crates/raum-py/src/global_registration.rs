//! Python bindings of `raum::registration::{ransac, robust}`, re-exported by
//! `raum.registration` as `ransac` and `robust`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raum::nalgebra::Isometry3;
use raum::registration::{self, Pruning, Ransac, RansacSettings, Robust, RobustSettings};

use crate::registration::{Num, f32_arg};
use crate::{PointCloud, array, py_err};

/// The result of `ransac`: the transform, the inlier correspondences and `Open3D`'s
/// statistics.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct RansacResult(Ransac);

/// The result of `robust`: the transform, the inlier and pruned correspondences.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct RobustResult(Robust);

fn matrix<'py>(py: Python<'py>, pose: &Isometry3<f64>) -> PyResult<Bound<'py, PyAny>> {
    array::copy_out(py, pose.to_homogeneous().transpose().as_slice(), &[4, 4])
}

fn indices<'py>(py: Python<'py>, v: &[u32]) -> PyResult<Bound<'py, PyAny>> {
    let v: Vec<i64> = v.iter().copied().map(i64::from).collect();
    array::copy_out(py, &v, &[v.len()])
}

fn bool_str(b: bool) -> &'static str {
    if b { "True" } else { "False" }
}

#[pymethods]
impl RansacResult {
    /// The float64 `[4, 4]` homogeneous transform mapping the source onto the target;
    /// identity when not `valid`.
    #[getter]
    fn transformation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        matrix(py, &self.0.pose)
    }

    /// Whether a hypothesis had at least one inlier.
    #[getter]
    fn valid(&self) -> bool {
        self.0.valid
    }

    /// The int64 ascending indices of the correspondences within
    /// `max_correspondence_distance` under the transform.
    #[getter]
    fn inliers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        indices(py, &self.0.inliers)
    }

    /// The share of source points with a target point within `max_correspondence_distance`,
    /// as `Open3D`.
    #[getter]
    fn fitness(&self) -> f64 {
        self.0.fitness
    }

    /// The root mean square distance in metres of those points, as `Open3D`.
    #[getter]
    fn inlier_rmse(&self) -> f64 {
        self.0.inlier_rmse
    }

    /// The number of hypotheses drawn.
    #[getter]
    fn iterations(&self) -> usize {
        self.0.iterations
    }

    /// The number of hypotheses that passed the checkers and were validated.
    #[getter]
    fn validations(&self) -> usize {
        self.0.validations
    }

    fn __repr__(&self) -> String {
        format!(
            "RansacResult(valid={}, inliers={}, fitness={}, inlier_rmse={}, iterations={})",
            bool_str(self.0.valid),
            self.0.inliers.len(),
            self.0.fitness,
            self.0.inlier_rmse,
            self.0.iterations
        )
    }
}

#[pymethods]
impl RobustResult {
    /// The float64 `[4, 4]` homogeneous transform mapping the source onto the target;
    /// identity when fewer than two correspondences survive the pruning or the rotation is
    /// undetermined.
    #[getter]
    fn transformation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        matrix(py, &self.0.pose)
    }

    /// Whether the solution is determined (see `robust`).
    #[getter]
    fn valid(&self) -> bool {
        self.0.valid
    }

    /// The int64 ascending indices of the correspondences the translation solver kept.
    #[getter]
    fn inliers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        indices(py, &self.0.inliers)
    }

    /// The int64 ascending indices of the correspondences that survived the pruning.
    #[getter]
    fn pruned<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        indices(py, &self.0.pruned)
    }

    /// The number of inlier measurements of the rotation solver.
    #[getter]
    fn rotation_inliers(&self) -> usize {
        self.0.rotation_inliers
    }

    fn __repr__(&self) -> String {
        format!(
            "RobustResult(valid={}, inliers={}, pruned={}, rotation_inliers={})",
            bool_str(self.0.valid),
            self.0.inliers.len(),
            self.0.pruned.len(),
            self.0.rotation_inliers
        )
    }
}

/// The `[M, 2]` integer correspondences as u32 index pairs.
fn pairs(obj: &Bound<'_, PyAny>) -> PyResult<Vec<[u32; 2]>> {
    let data = array::read::<i64>(obj, "correspondences", &[None, Some(2)])?;
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|&[s, t]| match (u32::try_from(s), u32::try_from(t)) {
            (Ok(s), Ok(t)) => Ok([s, t]),
            _ => Err(PyValueError::new_err(format!(
                "correspondence [{s}, {t}] is not a pair of non-negative point indices"
            ))),
        })
        .collect()
}

fn seed(Num(v): Num<i64>) -> PyResult<u64> {
    u64::try_from(v).map_err(|_| PyValueError::new_err("seed must not be negative"))
}

/// Global registration by RANSAC on `correspondences`, an `[M, 2]` integer array of source
/// and target point indices of which any share may be wrong, as `Open3D`'s
/// `registration_ransac_based_on_correspondence` with point-to-point estimation.
///
/// Each iteration fits `ransac_n` distinct random correspondences, skips the sample when an
/// edge between two of its source points and that between their target points differ by a
/// ratio below `edge_length_threshold` or a correspondence lies farther than
/// `distance_threshold` metres apart under its transform (`Open3D`'s edge-length and distance
/// checkers; off when `None`), and otherwise counts the source points with a target point
/// within `max_correspondence_distance` metres, inclusive. The best count, then the lowest
/// RMSE, wins; `confidence` caps the iterations as in `Open3D`, `max_iterations` bounds them.
/// Unlike `Open3D`, the winner is refitted on all its inlier correspondences.
/// Samples come from `seed`; the result is the same for every thread count. Nearly collinear
/// samples and correspondences with non-finite points are skipped. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (
    source, target, correspondences, *, max_correspondence_distance, ransac_n = Num(3),
    edge_length_threshold = None, distance_threshold = None, max_iterations = Num(100_000),
    confidence = Num(0.999), seed = Num(0)
))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword arguments, one per setting"
)]
fn ransac_registration(
    py: Python<'_>,
    source: &PointCloud,
    target: &PointCloud,
    correspondences: &Bound<'_, PyAny>,
    max_correspondence_distance: Num<f64>,
    ransac_n: Num<i64>,
    edge_length_threshold: Option<Num<f64>>,
    distance_threshold: Option<Num<f64>>,
    max_iterations: Num<i64>,
    confidence: Num<f64>,
    seed: Num<i64>,
) -> PyResult<RansacResult> {
    let settings = RansacSettings {
        max_correspondence_distance: f32_arg(
            max_correspondence_distance,
            "max_correspondence_distance",
        )?,
        ransac_n: array::to_count(ransac_n.0, "ransac_n")?,
        edge_length_threshold: edge_length_threshold.map(|n| n.0),
        distance_threshold: distance_threshold.map(|n| n.0),
        max_iterations: array::to_count(max_iterations.0, "max_iterations")?,
        confidence: confidence.0,
        seed: self::seed(seed)?,
    };
    let corr = pairs(correspondences)?;
    let (source, target) = (&source.0, &target.0);
    py.detach(|| registration::ransac(source, target, &corr, &settings))
        .map(RansacResult)
        .map_err(|e| py_err(&e))
}

/// Global registration from `correspondences`, an `[M, 2]` integer array of source and target
/// point indices of which most may be wrong, as `KISS-Matcher`'s `prune_and_solve`.
///
/// Two correspondences are consistent when their source and their target points lie equally
/// far apart within `noise_bound` metres; `pruning` keeps the `max_core` (default) or
/// `max_clique` of this graph, or everything (`none`). GNC-TLS then estimates the rotation
/// and truncated least squares the translation, with inliers within `solver_noise_bound`
/// metres (default 0.75 `noise_bound`, `KISS-Matcher`'s ratio); `max_iterations`,
/// `gnc_factor` and `cost_threshold` (square metres) control GNC. Correspondences with
/// non-finite points are dropped; the result is the same for every thread count. Runs
/// without the GIL.
#[pyfunction]
#[pyo3(signature = (
    source, target, correspondences, *, noise_bound, solver_noise_bound = None,
    pruning = "max_core", max_iterations = Num(100), gnc_factor = Num(1.4),
    cost_threshold = Num(1e-6)
))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword arguments, one per setting"
)]
fn robust_registration(
    py: Python<'_>,
    source: &PointCloud,
    target: &PointCloud,
    correspondences: &Bound<'_, PyAny>,
    noise_bound: Num<f64>,
    solver_noise_bound: Option<Num<f64>>,
    pruning: &str,
    max_iterations: Num<i64>,
    gnc_factor: Num<f64>,
    cost_threshold: Num<f64>,
) -> PyResult<RobustResult> {
    let solver_noise_bound = solver_noise_bound.unwrap_or(Num(0.75 * noise_bound.0));
    let pruning = match pruning {
        "max_core" => Pruning::MaxCore,
        "max_clique" => Pruning::MaxClique,
        "none" => Pruning::None,
        p => {
            return Err(PyValueError::new_err(format!(
                "unknown pruning {p:?}; use max_core, max_clique or none"
            )));
        }
    };
    let settings = RobustSettings {
        noise_bound: f32_arg(noise_bound, "noise_bound")?,
        solver_noise_bound: f32_arg(solver_noise_bound, "solver_noise_bound")?,
        pruning,
        gnc_factor: gnc_factor.0,
        max_iterations: array::to_count(max_iterations.0, "max_iterations")?,
        cost_threshold: cost_threshold.0,
    };
    let corr = pairs(correspondences)?;
    let (source, target) = (&source.0, &target.0);
    py.detach(|| registration::robust(source, target, &corr, &settings))
        .map(RobustResult)
        .map_err(|e| py_err(&e))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RansacResult>()?;
    m.add_class::<RobustResult>()?;
    m.add_function(wrap_pyfunction!(ransac_registration, m)?)?;
    m.add_function(wrap_pyfunction!(robust_registration, m)?)
}
