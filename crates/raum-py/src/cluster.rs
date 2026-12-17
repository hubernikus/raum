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

type KMeansOut<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

/// k-means by Lloyd's algorithm, as scikit-learn's `KMeans(n_clusters, n_init=1)`. Returns
/// int32 labels `[N]`, float32 centers `[B * n_clusters, 3]`, float64 inertia `[B]` and int64
/// iteration counts `[B]`, one per cloud of a batch.
#[pyfunction]
#[pyo3(signature = (points, n_clusters, *, init = None, seed = None, max_iter = None, tol = None))]
fn kmeans<'py>(
    points: &Bound<'py, PyAny>,
    n_clusters: &Bound<'_, PyAny>,
    init: Option<&Bound<'_, PyAny>>,
    seed: Option<&Bound<'_, PyAny>>,
    max_iter: Option<&Bound<'_, PyAny>>,
    tol: Option<&Bound<'_, PyAny>>,
) -> PyResult<KMeansOut<'py>> {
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
    let r = with_points(points, |c| cluster::kmeans(c, k, &init, max_iter, tol))?;
    let py = points.py();
    Ok((
        labels_out(py, &r.labels)?,
        copy_out(py, r.centers.as_flattened(), &[r.centers.len(), 3])?,
        copy_out(py, &r.inertia, &[r.inertia.len()])?,
        i64_out(py, &r.iterations)?,
    ))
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

/// OPTICS, as scikit-learn's `OPTICS` with the same arguments. Returns int32 labels `[N]`
/// (-1 for noise, numbered per cloud of a batch), the int64 visiting order `[N]` (per cloud,
/// its point indices) and float64 reachability distances `[N]`.
#[pyfunction]
#[pyo3(signature = (
    points, min_samples = None, *, max_eps = None, cluster_method = "xi", eps = None, xi = None,
    min_cluster_size = None, predecessor_correction = true
))]
#[expect(
    clippy::too_many_arguments,
    reason = "scikit-learn's keyword arguments"
)]
fn optics<'py>(
    points: &Bound<'py, PyAny>,
    min_samples: Option<&Bound<'_, PyAny>>,
    max_eps: Option<&Bound<'_, PyAny>>,
    cluster_method: &str,
    eps: Option<&Bound<'_, PyAny>>,
    xi: Option<&Bound<'_, PyAny>>,
    min_cluster_size: Option<&Bound<'_, PyAny>>,
    predecessor_correction: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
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
    let r = with_points(points, |c| cluster::optics(c, &settings))?;
    let py = points.py();
    Ok((
        labels_out(py, &r.labels)?,
        i64_out(py, &r.ordering)?,
        copy_out(py, &r.reachability, &[r.reachability.len()])?,
    ))
}

/// Mean shift with a flat kernel of `bandwidth` meters, as scikit-learn's `MeanShift`. Returns
/// int32 labels `[N]` (-1 for noise, numbered per cloud of a batch), the float32 modes
/// `[M, 3]` and int64 offsets `[B + 1]`: the modes of cloud `b` are rows
/// `offsets[b]:offsets[b + 1]`.
#[pyfunction]
#[pyo3(signature = (
    points, bandwidth, *, bin_seeding = false, min_bin_freq = None, cluster_all = true,
    max_iter = None
))]
fn mean_shift<'py>(
    points: &Bound<'py, PyAny>,
    bandwidth: &Bound<'_, PyAny>,
    bin_seeding: bool,
    min_bin_freq: Option<&Bound<'_, PyAny>>,
    cluster_all: bool,
    max_iter: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let bandwidth = scalar::<f32>(bandwidth, "bandwidth")?;
    let settings = MeanShiftSettings {
        bin_seeding,
        min_bin_freq: min_bin_freq.map_or(Ok(1), |m| count(m, "min_bin_freq"))?,
        cluster_all,
        max_iterations: max_iter.map_or(Ok(300), |m| count(m, "max_iter"))?,
    };
    let r = with_points(points, |c| cluster::mean_shift(c, bandwidth, &settings))?;
    let py = points.py();
    Ok((
        labels_out(py, &r.labels)?,
        copy_out(py, r.centers.as_flattened(), &[r.centers.len(), 3])?,
        i64_out(py, &r.offsets)?,
    ))
}

type MixtureOut<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

/// A Gaussian mixture with full covariances, as scikit-learn's
/// `GaussianMixture(n_components)`. Initial `weights`, `means` and `covariances` go together
/// (scikit-learn takes their inverses as `precisions_init`); otherwise k-means with `seed`
/// starts. Returns int32 labels `[N]`, float32 weights `[B * k]`, means `[B * k, 3]` and
/// covariances `[B * k, 3, 3]`, float64 mean log-likelihoods `[B]` and int64 iteration counts
/// `[B]`, one per cloud of a batch.
#[pyfunction]
#[pyo3(signature = (
    points, n_components, *, weights = None, means = None, covariances = None, seed = None,
    max_iter = None, tol = None, reg_covar = None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "scikit-learn's keyword arguments"
)]
fn gaussian_mixture<'py>(
    points: &Bound<'py, PyAny>,
    n_components: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    means: Option<&Bound<'_, PyAny>>,
    covariances: Option<&Bound<'_, PyAny>>,
    seed: Option<&Bound<'_, PyAny>>,
    max_iter: Option<&Bound<'_, PyAny>>,
    tol: Option<&Bound<'_, PyAny>>,
    reg_covar: Option<&Bound<'_, PyAny>>,
) -> PyResult<MixtureOut<'py>> {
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
    let r = with_points(points, |c| {
        cluster::gaussian_mixture(c, k, &init, max_iter, tol, reg_covar)
    })?;
    let py = points.py();
    let n = r.weights.len();
    Ok((
        labels_out(py, &r.labels)?,
        copy_out(py, &r.weights, &[n])?,
        copy_out(py, r.means.as_flattened(), &[n, 3])?,
        copy_out(py, r.covariances.as_flattened().as_flattened(), &[n, 3, 3])?,
        copy_out(py, &r.lower_bound, &[r.lower_bound.len()])?,
        i64_out(py, &r.iterations)?,
    ))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dbscan, m)?)?;
    m.add_function(wrap_pyfunction!(hdbscan, m)?)?;
    m.add_function(wrap_pyfunction!(kmeans, m)?)?;
    m.add_function(wrap_pyfunction!(optics, m)?)?;
    m.add_function(wrap_pyfunction!(mean_shift, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_mixture, m)?)
}
