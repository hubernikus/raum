//! Python bindings of `raum::cluster`, re-exported by `raum.cluster`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raum::cluster::{self, HdbscanSettings, KMeansInit, Selection};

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
        (None, s) => KMeansInit::PlusPlus {
            seed: s.map_or(Ok(0), |s| {
                u64::try_from(scalar::<i64>(s, "seed")?)
                    .map_err(|_| PyValueError::new_err("seed must not be negative"))
            })?,
        },
    };
    let r = with_points(points, |c| cluster::kmeans(c, k, &init, max_iter, tol))?;
    let py = points.py();
    let iterations: Vec<i64> = r
        .iterations
        .iter()
        .map(|&i| i64::try_from(i).unwrap_or(i64::MAX))
        .collect();
    Ok((
        labels_out(py, &r.labels)?,
        copy_out(py, r.centers.as_flattened(), &[r.centers.len(), 3])?,
        copy_out(py, &r.inertia, &[r.inertia.len()])?,
        copy_out(py, &iterations, &[iterations.len()])?,
    ))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dbscan, m)?)?;
    m.add_function(wrap_pyfunction!(hdbscan, m)?)?;
    m.add_function(wrap_pyfunction!(kmeans, m)?)
}
