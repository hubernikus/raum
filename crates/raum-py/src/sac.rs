//! Python bindings of `raum::segment::sac`, re-exported by `raum.segment`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raum::segment::sac::{self, Fit, Primitive, Settings};

use crate::array::{copy_out, to_count};
use crate::registration::{Num, f32_arg};
use crate::{PointCloud, py_err};

type Arrays<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);
type Named<'py> = (&'static str, Bound<'py, PyAny>, Bound<'py, PyAny>);

// The defaults of `Settings::new`.
const DEFAULT_MAX_ITERATIONS: i64 = 1000;
const DEFAULT_PROBABILITY: f64 = 0.999_999_99;

fn settings(
    distance_threshold: Num<f64>,
    Num(max_iterations): Num<i64>,
    Num(probability): Num<f64>,
    Num(seed): Num<i64>,
    max_normal_angle_deg: Option<Num<f64>>,
) -> PyResult<Settings> {
    Ok(Settings {
        distance_threshold: f32_arg(distance_threshold, "distance_threshold")?,
        max_normal_angle_deg: max_normal_angle_deg
            .map(|a| f32_arg(a, "max_normal_angle_deg"))
            .transpose()?,
        max_iterations: to_count(max_iterations, "max_iterations")?,
        probability,
        seed: u64::try_from(seed)
            .map_err(|_| PyValueError::new_err("seed must not be negative"))?,
    })
}

fn primitive(name: &str) -> PyResult<Primitive> {
    name.parse().map_err(|e| py_err(&e))
}

fn single(cloud: &PointCloud) -> PyResult<&raum::PointCloud> {
    if cloud.0.batch_size() != 1 {
        return Err(PyValueError::new_err(format!(
            "cloud is a batch of {} clouds; fit each cloud on its own",
            cloud.0.batch_size()
        )));
    }
    Ok(&cloud.0)
}

/// The float64 parameters and int64 inlier indices of `fit`, NaN and empty without a fit.
fn arrays<'py>(py: Python<'py>, primitive: Primitive, fit: Option<&Fit>) -> PyResult<Arrays<'py>> {
    let params = fit.map_or_else(
        || vec![f64::NAN; primitive.param_count()],
        |f| f.model.params(),
    );
    let inliers: Vec<i64> = fit.map_or_else(Vec::new, |f| {
        f.inliers.iter().map(|&i| i64::from(i)).collect()
    });
    Ok((
        copy_out(py, &params, &[params.len()])?,
        copy_out(py, &inliers, &[inliers.len()])?,
    ))
}

/// The best `primitive` (`plane`, `sphere`, `cylinder`, `cone` or `torus`) of `cloud` by
/// RANSAC, refined by least squares on its inliers. Returns the float64 parameters and the
/// increasing int64 indices of the inliers: the points within `distance_threshold` meters of
/// the surface, inclusive, and with `max_normal_angle_deg` set, whose normal is within that
/// angle of the surface normal, sign ignored.
///
/// Parameters: plane `[nx, ny, nz, d]` with `n · x + d = 0` (`Open3D`'s plane model), sphere
/// `[cx, cy, cz, r]`, cylinder `[px, py, pz, ax, ay, az, r]` (axis point nearest the inliers'
/// centroid), cone `[apex, axis, half_angle]` (axis from the apex into the cone, radians),
/// torus `[cx, cy, cz, ax, ay, az, major_radius, minor_radius]`. Unit axes and plane normals
/// have a positive largest component. Without a fit (fewer valid points than a minimal sample,
/// or only degenerate samples) the parameters are NaN and the inliers empty.
///
/// Cylinders, cones and tori need normals (`estimate_normals`), as does the angle test.
/// At most `max_iterations` hypotheses; it stops early once the best model was found with
/// `probability`, as `Open3D`'s `segment_plane`. Hypothesis `i` samples from a generator seeded
/// by `seed` and `i`, so results do not depend on the number of threads. `Open3D`'s
/// `segment_plane(t, 3, n)` is `fit_primitive(cloud, "plane", t, max_iterations=n)`, except
/// that `Open3D` returns the inliers of the unrefined plane and takes distances below the
/// threshold only. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (
    cloud, primitive, distance_threshold, *, max_iterations = Num(DEFAULT_MAX_ITERATIONS),
    probability = Num(DEFAULT_PROBABILITY), seed = Num(0), max_normal_angle_deg = None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword arguments, one per setting"
)]
fn fit_primitive<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    primitive: &str,
    distance_threshold: Num<f64>,
    max_iterations: Num<i64>,
    probability: Num<f64>,
    seed: Num<i64>,
    max_normal_angle_deg: Option<Num<f64>>,
) -> PyResult<Arrays<'py>> {
    let prim = self::primitive(primitive)?;
    let s = settings(
        distance_threshold,
        max_iterations,
        probability,
        seed,
        max_normal_angle_deg,
    )?;
    let cloud = single(cloud)?;
    let fit = py
        .detach(|| sac::fit(cloud, prim, &s))
        .map_err(|e| py_err(&e))?;
    arrays(py, prim, fit[0].as_ref())
}

/// Primitives found one after another in `cloud`: each round fits every primitive of
/// `primitives` to the points no earlier round took, keeps the one with the most inliers (ties
/// to the earlier) and removes its inliers. Stops after `max_models` fits or when the best has
/// fewer than `min_inliers` inliers. Returns `(primitive, params, inliers)` per fit, as
/// `fit_primitive` describes them; the settings are `fit_primitive`'s. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (
    cloud, primitives, distance_threshold, *, min_inliers, max_models = None,
    max_iterations = Num(DEFAULT_MAX_ITERATIONS), probability = Num(DEFAULT_PROBABILITY),
    seed = Num(0), max_normal_angle_deg = None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword arguments, one per setting"
)]
fn extract_primitives<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    primitives: Vec<String>,
    distance_threshold: Num<f64>,
    min_inliers: Num<i64>,
    max_models: Option<Num<i64>>,
    max_iterations: Num<i64>,
    probability: Num<f64>,
    seed: Num<i64>,
    max_normal_angle_deg: Option<Num<f64>>,
) -> PyResult<Vec<Named<'py>>> {
    let prims = primitives
        .into_iter()
        .map(|p| primitive(&p))
        .collect::<PyResult<Vec<_>>>()?;
    let s = settings(
        distance_threshold,
        max_iterations,
        probability,
        seed,
        max_normal_angle_deg,
    )?;
    let min_inliers = to_count(min_inliers.0, "min_inliers")?;
    let max_models = max_models
        .map(|Num(m)| to_count(m, "max_models"))
        .transpose()?
        .unwrap_or(usize::MAX);
    let cloud = single(cloud)?;
    let fits = py
        .detach(|| sac::extract(cloud, &prims, &s, min_inliers, max_models))
        .map_err(|e| py_err(&e))?;
    fits[0]
        .iter()
        .map(|f| {
            let prim = f.model.primitive();
            let (params, inliers) = arrays(py, prim, Some(f))?;
            Ok((prim.name(), params, inliers))
        })
        .collect()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit_primitive, m)?)?;
    m.add_function(wrap_pyfunction!(extract_primitives, m)?)
}
