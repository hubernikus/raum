//! Python bindings of the FPFH functions of `raum::features`, re-exported by `raum.features`.

use pyo3::prelude::*;
use raum::features::{FPFH_BINS, FasterPfh};

use crate::array::{copy_out, scalar};
use crate::{PointCloud, array, py_err, search};

/// A float32 `[N, 33]` numpy copy of the signatures.
fn features_array<'py>(py: Python<'py>, f: &[[f32; FPFH_BINS]]) -> PyResult<Bound<'py, PyAny>> {
    copy_out(py, f.as_flattened(), &[f.len(), FPFH_BINS])
}

/// The int64 numpy copy of `indices` of `shape`.
fn indices_array<'py>(
    py: Python<'py>,
    indices: &[u32],
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let v: Vec<i64> = indices.iter().map(|&i| i64::from(i)).collect();
    copy_out(py, &v, shape)
}

/// The float32 `[N, 33]` FPFH signatures of the cloud, as `Open3D`'s `compute_fpfh_feature` with
/// the same normals and search; the cloud needs finite normals.
///
/// The neighborhood is the `knn` nearest points, all points within `radius` meters, or with
/// both the at most `knn` nearest within `radius` (`Open3D`'s hybrid search), within each
/// cloud of a batch. Points at exactly `radius` count (`Open3D` leaves them out). Bins 0 to 10,
/// 11 to 21 and 22 to 32 each sum to 200, or all are 0 for a point without other neighbors.
/// Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (cloud, *, knn = None, radius = None))]
fn compute_fpfh_feature<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    knn: Option<&Bound<'_, PyAny>>,
    radius: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let search = search(knn, radius)?;
    let cloud = &cloud.0;
    let f = py
        .detach(|| raum::features::fpfh(cloud, search))
        .map_err(|e| py_err(&e))?;
    features_array(py, &f)
}

/// KISS-Matcher's Faster-PFH: normals from the neighbors within `normal_radius` meters,
/// facing the origin, and signatures from those strictly within `fpfh_radius` meters, for the
/// points with a reliable normal. Returns their int64 `[M]` indices, ascending, and float32
/// `[M, 33]` signatures, whose three 11-bin blocks each sum to 100.
///
/// A point gets a normal with at least 3 neighbors within `normal_radius`, itself included,
/// not all coincident, and a linearity `(λ₂ - λ₁) / λ₂` of at most `max_linearity` (1 keeps
/// all, KISS-Matcher's default); it is described when at least 3 of its neighbors, itself
/// included, have a normal. KISS-Matcher uses `normal_radius = 3 voxel` and
/// `fpfh_radius = 5 voxel`. Neighbors without a normal are left out of the histograms, which
/// KISS-Matcher 1.0.2 means to do but does not. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (cloud, *, normal_radius, fpfh_radius, max_linearity = None))]
fn compute_faster_pfh_feature<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    normal_radius: &Bound<'_, PyAny>,
    fpfh_radius: &Bound<'_, PyAny>,
    max_linearity: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let params = FasterPfh {
        normal_radius: scalar::<f32>(normal_radius, "normal_radius")?,
        fpfh_radius: scalar::<f32>(fpfh_radius, "fpfh_radius")?,
        max_linearity: max_linearity
            .map(|m| scalar::<f32>(m, "max_linearity"))
            .transpose()?
            .unwrap_or(1.0),
    };
    let cloud = &cloud.0;
    let k = py
        .detach(|| raum::features::faster_pfh(cloud, params))
        .map_err(|e| py_err(&e))?;
    Ok((
        indices_array(py, &k.indices, &[k.indices.len()])?,
        features_array(py, &k.features)?,
    ))
}

/// The int64 `[K, 2]` correspondences `(source, target)` between `[N, 33]` and `[M, 33]`
/// features, ordered by source: each source feature's nearest target feature in Euclidean
/// distance, ties to the lowest index.
///
/// With `mutual`, a pair is kept only when the source feature is also the nearest of the target
/// feature among the sources. With `max_ratio`, Lowe's ratio test keeps a pair only when the
/// nearest distance is at most `max_ratio` (in `(0, 1]`) times the second nearest.
/// KISS-Matcher queries from the smaller cloud with both tests, `max_ratio = sqrt(0.9)` and
/// a squared feature distance of at most 900.
/// The search is exact and its result does not depend on the number of threads. Runs without
/// the GIL.
#[pyfunction]
#[pyo3(signature = (source, target, *, mutual = true, max_ratio = None))]
fn match_features<'py>(
    py: Python<'py>,
    source: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    mutual: bool,
    max_ratio: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = [None, Some(FPFH_BINS)];
    let s = array::read::<f32>(source, "source", &shape)?;
    let t = array::read::<f32>(target, "target", &shape)?;
    let max_ratio = max_ratio
        .map(|r| scalar::<f32>(r, "max_ratio"))
        .transpose()?;
    let pairs = py
        .detach(|| {
            raum::features::match_features(
                s.as_chunks::<FPFH_BINS>().0,
                t.as_chunks::<FPFH_BINS>().0,
                mutual,
                max_ratio,
            )
        })
        .map_err(|e| py_err(&e))?;
    indices_array(py, pairs.as_flattened(), &[pairs.len(), 2])
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compute_fpfh_feature, m)?)?;
    m.add_function(wrap_pyfunction!(compute_faster_pfh_feature, m)?)?;
    m.add_function(wrap_pyfunction!(match_features, m)?)
}
