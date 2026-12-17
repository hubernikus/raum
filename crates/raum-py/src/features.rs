//! Python bindings of the keypoint and descriptor functions of `raum::features`, re-exported
//! by `raum.features`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raum::features::{FPFH_BINS, FasterPfh, Harris, HarrisResponse, Iss, SHOT_BINS, Shot};

use crate::array::{copy_out, count, scalar};
use crate::{PointCloud, array, py_err, search};

/// A float32 `[N, D]` numpy copy of the signatures.
fn features_array<'py, const D: usize>(
    py: Python<'py>,
    f: &[[f32; D]],
) -> PyResult<Bound<'py, PyAny>> {
    copy_out(py, f.as_flattened(), &[f.len(), D])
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

/// The int64 `[K, 2]` correspondences `(source, target)` between `[N, D]` and `[M, D]`
/// features (FPFH, `D = 33`, or SHOT, `D = 352`), ordered by source: each source feature's nearest target feature in Euclidean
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
    let s = array::read::<f32>(source, "source", &[None, None])?;
    let t = array::read::<f32>(target, "target", &[None, None])?;
    let max_ratio = max_ratio
        .map(|r| scalar::<f32>(r, "max_ratio"))
        .transpose()?;
    let width = |a: &Bound<'_, PyAny>| -> PyResult<usize> {
        let shape: Vec<usize> = array::ndarray(a)?.getattr("shape")?.extract()?;
        Ok(shape[1])
    };
    let (ds, dt) = (width(source)?, width(target)?);
    let wrong_shape = || {
        PyValueError::new_err(format!(
            "expected source and target of shape (N, {FPFH_BINS}) (FPFH) or (N, {SHOT_BINS}) \
             (SHOT), got {ds} and {dt} columns"
        ))
    };
    if ds != dt {
        return Err(wrong_shape());
    }
    let pairs = match ds {
        FPFH_BINS => py.detach(|| {
            raum::features::match_features(
                s.as_chunks::<FPFH_BINS>().0,
                t.as_chunks::<FPFH_BINS>().0,
                mutual,
                max_ratio,
            )
        }),
        SHOT_BINS => py.detach(|| {
            raum::features::match_features(
                s.as_chunks::<SHOT_BINS>().0,
                t.as_chunks::<SHOT_BINS>().0,
                mutual,
                max_ratio,
            )
        }),
        _ => return Err(wrong_shape()),
    }
    .map_err(|e| py_err(&e))?;
    indices_array(py, pairs.as_flattened(), &[pairs.len(), 2])
}

/// The int64 `[M]` indices, ascending, of the intrinsic shape signature keypoints, as
/// `Open3D`'s `compute_iss_keypoints` (which returns their points).
///
/// A point with at least `min_neighbors` points within `salient_radius` meters, itself
/// included, is salient when the eigenvalues `λ₁ ≥ λ₂ ≥ λ₃` of their covariance satisfy
/// `λ₂ / λ₁ < gamma_21` and `λ₃ / λ₂ < gamma_32`; it is a keypoint when at least
/// `min_neighbors` points lie within `non_max_radius` meters and none has a larger `λ₃`. A
/// radius of `None` is 6 (salient) or 4 (non-max) times the mean nearest-neighbor distance.
/// Points at exactly a radius count (`Open3D` leaves them out). Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (cloud, *, salient_radius = None, non_max_radius = None, gamma_21 = None, gamma_32 = None, min_neighbors = None))]
fn compute_iss_keypoints<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    salient_radius: Option<&Bound<'_, PyAny>>,
    non_max_radius: Option<&Bound<'_, PyAny>>,
    gamma_21: Option<&Bound<'_, PyAny>>,
    gamma_32: Option<&Bound<'_, PyAny>>,
    min_neighbors: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let opt =
        |v: Option<&Bound<'_, PyAny>>, name: &str| v.map(|v| scalar::<f32>(v, name)).transpose();
    let params = Iss {
        salient_radius: opt(salient_radius, "salient_radius")?,
        non_max_radius: opt(non_max_radius, "non_max_radius")?,
        gamma_21: opt(gamma_21, "gamma_21")?.unwrap_or(0.975),
        gamma_32: opt(gamma_32, "gamma_32")?.unwrap_or(0.975),
        min_neighbors: min_neighbors
            .map(|m| count(m, "min_neighbors"))
            .transpose()?
            .unwrap_or(5),
    };
    let cloud = &cloud.0;
    let k = py
        .detach(|| raum::features::iss_keypoints(cloud, params))
        .map_err(|e| py_err(&e))?;
    indices_array(py, &k, &[k.len()])
}

/// The int64 `[M]` indices, ascending, of the Harris 3D keypoints of PCL's
/// `HarrisKeypoint3D`; the cloud needs normals (and curvature for `"curvature"`).
///
/// The response of a point comes from the mean `C` of `n nᵀ` over the valid normals within
/// `radius` meters: `"harris"` is `0.04 + det C - 0.04 (tr C)²` (PCL's formula), `"noble"`
/// `det C / tr C`, `"lowe"` `det C / (tr C)²`, `"tomasi"` the smallest eigenvalue of `C` and
/// `"curvature"` the point's curvature. A point whose response is at least `threshold` is a
/// keypoint when no point within `radius` has a larger one; flat regions tie, so a positive
/// threshold keeps them out. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (cloud, *, radius, threshold = None, response = "harris"))]
fn compute_harris_keypoints<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    radius: &Bound<'_, PyAny>,
    threshold: Option<&Bound<'_, PyAny>>,
    response: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let response = match response {
        "harris" => HarrisResponse::Harris,
        "noble" => HarrisResponse::Noble,
        "lowe" => HarrisResponse::Lowe,
        "tomasi" => HarrisResponse::Tomasi,
        "curvature" => HarrisResponse::Curvature,
        _ => {
            return Err(PyValueError::new_err(format!(
                "response must be 'harris', 'noble', 'lowe', 'tomasi' or 'curvature', not {response:?}"
            )));
        }
    };
    let params = Harris {
        radius: scalar::<f32>(radius, "radius")?,
        threshold: threshold
            .map(|t| scalar::<f32>(t, "threshold"))
            .transpose()?
            .unwrap_or(0.0),
        response,
    };
    let cloud = &cloud.0;
    let k = py
        .detach(|| raum::features::harris_keypoints(cloud, params))
        .map_err(|e| py_err(&e))?;
    indices_array(py, &k, &[k.len()])
}

/// The float32 `[M, 352]` SHOT signatures of the points `indices` (all points for `None`), in
/// their order, as PCL's `SHOTEstimation`; the cloud needs normals.
///
/// The local reference frame uses the neighbors within `lrf_radius` meters (`radius` for
/// `None`), the signature those within `radius` meters; each row has unit L2 norm. A row is
/// all NaN, as in PCL, for a point with fewer than 5 points within `radius`, fewer than 5
/// other points within `lrf_radius` or no valid normal nearby; drop such rows before
/// `match_features`. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (cloud, *, radius, lrf_radius = None, indices = None))]
fn compute_shot_feature<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    radius: &Bound<'_, PyAny>,
    lrf_radius: Option<&Bound<'_, PyAny>>,
    indices: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let radius = scalar::<f32>(radius, "radius")?;
    let params = Shot {
        radius,
        lrf_radius: lrf_radius
            .map(|r| scalar::<f32>(r, "lrf_radius"))
            .transpose()?
            .unwrap_or(radius),
    };
    let indices = indices
        .map(|i| {
            array::read::<i64>(i, "indices", &[None])?
                .into_iter()
                .map(|v| {
                    u32::try_from(v)
                        .map_err(|_| PyValueError::new_err(format!("index {v} out of bounds")))
                })
                .collect::<PyResult<Vec<u32>>>()
        })
        .transpose()?;
    let cloud = &cloud.0;
    let f = py
        .detach(|| raum::features::shot(cloud, params, indices.as_deref()))
        .map_err(|e| py_err(&e))?;
    features_array(py, &f)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compute_fpfh_feature, m)?)?;
    m.add_function(wrap_pyfunction!(compute_faster_pfh_feature, m)?)?;
    m.add_function(wrap_pyfunction!(match_features, m)?)?;
    m.add_function(wrap_pyfunction!(compute_iss_keypoints, m)?)?;
    m.add_function(wrap_pyfunction!(compute_harris_keypoints, m)?)?;
    m.add_function(wrap_pyfunction!(compute_shot_feature, m)?)
}
