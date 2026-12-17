//! Python bindings of `raum::cluster`, re-exported by `raum.cluster`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raum::cluster::{
    self, Extraction, HdbscanSettings, KMeansInit, MeanShiftSettings, MixtureInit, OpticsSettings,
    Selection,
};

use crate::array::{self, copy_out, count, scalar};
use crate::{PointCloud, py_err};

/// Runs `f` without the GIL on a `PointCloud`, or on an `[N, 3]` array as one cloud.
fn with_points<T: Send>(
    points: &Bound<'_, PyAny>,
    f: impl FnOnce(&raum::PointCloud) -> raum::Result<T> + Send,
) -> PyResult<T> {
    let py = points.py();
    if let Ok(cloud) = points.cast::<PointCloud>() {
        let cloud = &cloud.try_borrow()?.0;
        return py.detach(|| f(cloud)).map_err(|e| py_err(&e));
    }
    let data = array::read::<f32>(points, "points", &[None, Some(3)])?;
    let cloud = raum::PointCloud::new(data).map_err(|e| py_err(&e))?;
    py.detach(|| f(&cloud)).map_err(|e| py_err(&e))
}

fn labels_out<'py>(py: Python<'py>, labels: &[i32]) -> PyResult<Bound<'py, PyAny>> {
    copy_out(py, labels, &[labels.len()])
}

/// DBSCAN: the int32 cluster label of every point, -1 for noise, numbered per cloud of a
/// batch. Labels equal scikit-learn's `DBSCAN(eps, min_samples=min_samples).labels_`.
#[pyfunction]
#[pyo3(signature = (points, eps, min_samples = None))]
fn dbscan<'py>(
    points: &Bound<'py, PyAny>,
    eps: &Bound<'_, PyAny>,
    min_samples: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let eps = scalar::<f32>(eps, "eps")?;
    let min_samples = min_samples.map_or(Ok(5), |m| count(m, "min_samples"))?;
    let labels = with_points(points, |c| cluster::dbscan(c, eps, min_samples))?;
    labels_out(points.py(), &labels)
}

/// HDBSCAN: the int32 cluster label of every point, -1 for noise, numbered per cloud of a
/// batch, as scikit-learn's `HDBSCAN` with the same arguments.
#[pyfunction]
#[pyo3(signature = (
    points, min_cluster_size = None, *, min_samples = None, cluster_selection_epsilon = None,
    cluster_selection_method = "eom", allow_single_cluster = false
))]
fn hdbscan<'py>(
    points: &Bound<'py, PyAny>,
    min_cluster_size: Option<&Bound<'_, PyAny>>,
    min_samples: Option<&Bound<'_, PyAny>>,
    cluster_selection_epsilon: Option<&Bound<'_, PyAny>>,
    cluster_selection_method: &str,
    allow_single_cluster: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let defaults = HdbscanSettings::default();
    let settings = HdbscanSettings {
        min_cluster_size: min_cluster_size.map_or(Ok(defaults.min_cluster_size), |m| {
            count(m, "min_cluster_size")
        })?,
        min_samples: min_samples.map(|m| count(m, "min_samples")).transpose()?,
        cluster_selection_epsilon: cluster_selection_epsilon
            .map_or(Ok(0.0), |e| scalar::<f32>(e, "cluster_selection_epsilon"))?,
        cluster_selection_method: match cluster_selection_method {
            "eom" => Selection::Eom,
            "leaf" => Selection::Leaf,
            other => {
                return Err(PyValueError::new_err(format!(
                    "cluster_selection_method must be 'eom' or 'leaf', not {other:?}"
                )));
            }
        },
        allow_single_cluster,
    };
    let labels = with_points(points, |c| cluster::hdbscan(c, &settings))?;
    labels_out(points.py(), &labels)
}

/// The result of `kmeans`; per-cloud values are in batch order.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct KMeansResult(cluster::KMeans);

#[pymethods]
impl KMeansResult {
    /// The int32 `[N]` index of each point's center within its cloud, -1 for non-finite points.
    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        labels_out(py, &self.0.labels)
    }

    /// The float32 `[B * n_clusters, 3]` centers in meters, `n_clusters` rows per cloud.
    #[getter]
    fn centers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let c = &self.0.centers;
        copy_out(py, c.as_flattened(), &[c.len(), 3])
    }

    /// The float64 `[B]` sum of squared distances to the centers per cloud, in square meters.
    #[getter]
    fn inertia<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        copy_out(py, &self.0.inertia, &[self.0.inertia.len()])
    }

    /// The int64 `[B]` number of Lloyd iterations per cloud.
    #[getter]
    fn iterations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        i64_out(py, &self.0.iterations)
    }
}

/// k-means by Lloyd's algorithm, as scikit-learn's `KMeans(n_clusters, n_init=1)`.
#[pyfunction]
#[pyo3(signature = (points, n_clusters, *, init = None, seed = None, max_iter = None, tol = None))]
fn kmeans(
    points: &Bound<'_, PyAny>,
    n_clusters: &Bound<'_, PyAny>,
    init: Option<&Bound<'_, PyAny>>,
    seed: Option<&Bound<'_, PyAny>>,
    max_iter: Option<&Bound<'_, PyAny>>,
    tol: Option<&Bound<'_, PyAny>>,
) -> PyResult<KMeansResult> {
    let k = count(n_clusters, "n_clusters")?;
    let max_iter = max_iter.map_or(Ok(300), |m| count(m, "max_iter"))?;
    let tol = tol.map_or(Ok(1e-4), |t| scalar::<f64>(t, "tol"))?;
    let init = match (init, seed) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err("set init or seed, not both"));
        }
        (Some(c), None) => {
            let data = array::read::<f32>(c, "init", &[None, Some(3)])?;
            KMeansInit::Centers(data.as_chunks().0.to_vec())
        }
        (None, s) => KMeansInit::PlusPlus { seed: seed_of(s)? },
    };
    with_points(points, |c| cluster::kmeans(c, k, &init, max_iter, tol)).map(KMeansResult)
}

fn seed_of(seed: Option<&Bound<'_, PyAny>>) -> PyResult<u64> {
    seed.map_or(Ok(0), |s| {
        u64::try_from(scalar::<i64>(s, "seed")?)
            .map_err(|_| PyValueError::new_err("seed must not be negative"))
    })
}

fn i64_out<'py>(py: Python<'py>, values: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    let v: Vec<i64> = values
        .iter()
        .map(|&i| i64::try_from(i).unwrap_or(i64::MAX))
        .collect();
    copy_out(py, &v, &[v.len()])
}

/// The result of `optics`.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct OpticsResult(cluster::Optics);

#[pymethods]
impl OpticsResult {
    /// The int32 `[N]` cluster labels, -1 for noise, numbered per cloud of a batch.
    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        labels_out(py, &self.0.labels)
    }

    /// The int64 `[N]` visiting order, scikit-learn's `ordering_`: per cloud, its point
    /// indices into the input, non-finite points last.
    #[getter]
    fn ordering<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        i64_out(py, &self.0.ordering)
    }

    /// The float64 `[N]` reachability distances in meters, scikit-learn's `reachability_`.
    #[getter]
    fn reachability<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        copy_out(py, &self.0.reachability, &[self.0.reachability.len()])
    }
}

/// OPTICS, as scikit-learn's `OPTICS` with the same arguments.
#[pyfunction]
#[pyo3(signature = (
    points, min_samples = None, *, max_eps = None, cluster_method = "xi", eps = None, xi = None,
    min_cluster_size = None, predecessor_correction = true
))]
#[expect(
    clippy::too_many_arguments,
    reason = "scikit-learn's keyword arguments"
)]
fn optics(
    points: &Bound<'_, PyAny>,
    min_samples: Option<&Bound<'_, PyAny>>,
    max_eps: Option<&Bound<'_, PyAny>>,
    cluster_method: &str,
    eps: Option<&Bound<'_, PyAny>>,
    xi: Option<&Bound<'_, PyAny>>,
    min_cluster_size: Option<&Bound<'_, PyAny>>,
    predecessor_correction: bool,
) -> PyResult<OpticsResult> {
    let max_eps = max_eps.map_or(Ok(f32::INFINITY), |e| scalar::<f32>(e, "max_eps"))?;
    let extraction = match cluster_method {
        "xi" => Extraction::Xi {
            xi: xi.map_or(Ok(0.05), |x| scalar::<f64>(x, "xi"))?,
            min_cluster_size: min_cluster_size
                .map(|m| count(m, "min_cluster_size"))
                .transpose()?,
            predecessor_correction,
        },
        "dbscan" => Extraction::Dbscan {
            eps: eps.map_or(Ok(max_eps), |e| scalar::<f32>(e, "eps"))?,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "cluster_method must be 'xi' or 'dbscan', not {other:?}"
            )));
        }
    };
    let settings = OpticsSettings {
        min_samples: min_samples.map_or(Ok(5), |m| count(m, "min_samples"))?,
        max_eps,
        extraction,
    };
    with_points(points, |c| cluster::optics(c, &settings)).map(OpticsResult)
}

/// The result of `mean_shift`.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct MeanShiftResult(cluster::MeanShift);

#[pymethods]
impl MeanShiftResult {
    /// The int32 `[N]` index of each point's mode within its cloud, -1 for noise.
    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        labels_out(py, &self.0.labels)
    }

    /// The float32 `[M, 3]` modes in meters, per cloud by decreasing number of points within
    /// the bandwidth.
    #[getter]
    fn centers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let c = &self.0.centers;
        copy_out(py, c.as_flattened(), &[c.len(), 3])
    }

    /// The int64 `[B + 1]` offsets: the modes of cloud `b` are rows `offsets[b]:offsets[b + 1]`.
    #[getter]
    fn offsets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        i64_out(py, &self.0.offsets)
    }
}

/// Mean shift with a flat kernel of `bandwidth` meters, as scikit-learn's `MeanShift`.
#[pyfunction]
#[pyo3(signature = (
    points, bandwidth, *, bin_seeding = false, min_bin_freq = None, cluster_all = true,
    max_iter = None
))]
fn mean_shift(
    points: &Bound<'_, PyAny>,
    bandwidth: &Bound<'_, PyAny>,
    bin_seeding: bool,
    min_bin_freq: Option<&Bound<'_, PyAny>>,
    cluster_all: bool,
    max_iter: Option<&Bound<'_, PyAny>>,
) -> PyResult<MeanShiftResult> {
    let bandwidth = scalar::<f32>(bandwidth, "bandwidth")?;
    let settings = MeanShiftSettings {
        bin_seeding,
        min_bin_freq: min_bin_freq.map_or(Ok(1), |m| count(m, "min_bin_freq"))?,
        cluster_all,
        max_iterations: max_iter.map_or(Ok(300), |m| count(m, "max_iter"))?,
    };
    with_points(points, |c| cluster::mean_shift(c, bandwidth, &settings)).map(MeanShiftResult)
}

/// The result of `gaussian_mixture`; `n_components` components per cloud, in batch order.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct GaussianMixtureResult(cluster::GaussianMixture);

#[pymethods]
impl GaussianMixtureResult {
    /// The int32 `[N]` most likely component of each point within its cloud, -1 for
    /// non-finite points.
    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        labels_out(py, &self.0.labels)
    }

    /// The float32 `[B * n_components]` component weights.
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        copy_out(py, &self.0.weights, &[self.0.weights.len()])
    }

    /// The float32 `[B * n_components, 3]` means in meters.
    #[getter]
    fn means<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let m = &self.0.means;
        copy_out(py, m.as_flattened(), &[m.len(), 3])
    }

    /// The float32 `[B * n_components, 3, 3]` covariances in square meters.
    #[getter]
    fn covariances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let c = &self.0.covariances;
        copy_out(py, c.as_flattened().as_flattened(), &[c.len(), 3, 3])
    }

    /// The float64 `[B]` mean log-likelihood per cloud at the last iteration, scikit-learn's
    /// `lower_bound_`.
    #[getter]
    fn lower_bound<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        copy_out(py, &self.0.lower_bound, &[self.0.lower_bound.len()])
    }

    /// The int64 `[B]` number of EM iterations per cloud; below `max_iter` means converged.
    #[getter]
    fn iterations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        i64_out(py, &self.0.iterations)
    }
}

/// A Gaussian mixture with full covariances, as scikit-learn's
/// `GaussianMixture(n_components)`. Initial `weights`, `means` and `covariances` go together
/// (scikit-learn takes their inverses as `precisions_init`); otherwise k-means with `seed`
/// starts.
#[pyfunction]
#[pyo3(signature = (
    points, n_components, *, weights = None, means = None, covariances = None, seed = None,
    max_iter = None, tol = None, reg_covar = None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "scikit-learn's keyword arguments"
)]
fn gaussian_mixture(
    points: &Bound<'_, PyAny>,
    n_components: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    means: Option<&Bound<'_, PyAny>>,
    covariances: Option<&Bound<'_, PyAny>>,
    seed: Option<&Bound<'_, PyAny>>,
    max_iter: Option<&Bound<'_, PyAny>>,
    tol: Option<&Bound<'_, PyAny>>,
    reg_covar: Option<&Bound<'_, PyAny>>,
) -> PyResult<GaussianMixtureResult> {
    let k = count(n_components, "n_components")?;
    let max_iter = max_iter.map_or(Ok(100), |m| count(m, "max_iter"))?;
    let tol = tol.map_or(Ok(1e-3), |t| scalar::<f64>(t, "tol"))?;
    let reg_covar = reg_covar.map_or(Ok(1e-6), |r| scalar::<f64>(r, "reg_covar"))?;
    let init = match (weights, means, covariances) {
        (None, None, None) => MixtureInit::KMeans {
            seed: seed_of(seed)?,
        },
        (Some(w), Some(m), Some(c)) if seed.is_none() => MixtureInit::Given {
            weights: array::read::<f32>(w, "weights", &[None])?,
            means: array::read::<f32>(m, "means", &[None, Some(3)])?
                .as_chunks()
                .0
                .to_vec(),
            covariances: array::read::<f32>(c, "covariances", &[None, Some(3), Some(3)])?
                .as_chunks::<3>()
                .0
                .as_chunks::<3>()
                .0
                .to_vec(),
        },
        _ => {
            return Err(PyValueError::new_err(
                "set weights, means and covariances together, or seed",
            ));
        }
    };
    with_points(points, |c| {
        cluster::gaussian_mixture(c, k, &init, max_iter, tol, reg_covar)
    })
    .map(GaussianMixtureResult)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<KMeansResult>()?;
    m.add_class::<OpticsResult>()?;
    m.add_class::<MeanShiftResult>()?;
    m.add_class::<GaussianMixtureResult>()?;
    m.add_function(wrap_pyfunction!(dbscan, m)?)?;
    m.add_function(wrap_pyfunction!(hdbscan, m)?)?;
    m.add_function(wrap_pyfunction!(kmeans, m)?)?;
    m.add_function(wrap_pyfunction!(optics, m)?)?;
    m.add_function(wrap_pyfunction!(mean_shift, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_mixture, m)?)
}
