//! Python binding of `raum::filter::mls`, re-exported by `raum.filter`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raum::filter::mls::{self, Mls, Projection, Upsampling};

use crate::registration::Num;
use crate::{Filtered, PointCloud, array, filtered};

/// The upsampling of `method` from the arguments it takes, raising `ValueError` for a missing
/// argument or one the method does not use.
fn upsampling(
    method: &str,
    radius: Option<Num<f32>>,
    step: Option<Num<f32>>,
    points_in_radius: Option<Num<i64>>,
    seed: Num<i64>,
) -> PyResult<Upsampling> {
    let given = |used: [bool; 3]| {
        let names = ["upsampling_radius", "upsampling_step", "points_in_radius"];
        let set = [radius.is_some(), step.is_some(), points_in_radius.is_some()];
        match (0..3).find(|&i| set[i] != used[i]) {
            Some(i) if set[i] => Err(PyValueError::new_err(format!(
                "{} is not used by upsampling {method:?}",
                names[i]
            ))),
            Some(i) => Err(PyValueError::new_err(format!(
                "upsampling {method:?} needs {}",
                names[i]
            ))),
            None => Ok(()),
        }
    };
    let seed =
        u64::try_from(seed.0).map_err(|_| PyValueError::new_err("seed must not be negative"))?;
    match method {
        "none" => given([false; 3]).map(|()| Upsampling::None),
        "sample_local_plane" => {
            given([true, true, false])?;
            Ok(Upsampling::SampleLocalPlane {
                radius: radius.map_or(0.0, |r| r.0),
                step: step.map_or(0.0, |s| s.0),
            })
        }
        "random_uniform_density" => {
            given([false, false, true])?;
            let n = points_in_radius.map_or(0, |n| n.0);
            Ok(Upsampling::RandomUniformDensity {
                points_in_radius: array::to_count(n, "points_in_radius")?,
                seed,
            })
        }
        _ => Err(PyValueError::new_err(format!(
            "upsampling must be \"none\", \"sample_local_plane\" or \"random_uniform_density\", not {method:?}"
        ))),
    }
}

/// Smooths, and optionally upsamples, each cloud of the batch by moving least squares, as
/// PCL's `MovingLeastSquares` with `setComputeNormals(true)`. Returns the output cloud and the
/// int64 index of the input point each output point comes from.
///
/// Each point is projected onto a surface fitted to the points within `radius` meters of it:
/// the least-squares plane, and for `order >= 2` a polynomial height field over it weighted by
/// `exp(-d² / radius²)`. `projection` is `"simple"` (along the plane normal), `"orthogonal"`
/// (to the closest point of the polynomial) or `"plane"` (ignore the polynomial).
///
/// `upsampling`:
/// - `"none"`: one point per input point;
/// - `"sample_local_plane"`: a grid of spacing `upsampling_step` within the disc of
///   `upsampling_radius` around each point, lifted to the polynomial;
/// - `"random_uniform_density"`: `points_in_radius / 2 / n` random samples within half the
///   radius around each point with `n` neighbors, drawn from `seed` and the point index.
///
/// Output points copy their input point's attributes, with `normals` set to the fitted
/// surface's normal (signed like the input normal when there is one) and `curvature` to the
/// neighborhood's surface variation. Points with fewer than 3 neighbors, coincident neighbors
/// or non-finite coordinates are dropped. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (
    cloud, radius, *, order = Num(2), projection = "simple", upsampling = "none",
    upsampling_radius = None, upsampling_step = None, points_in_radius = None, seed = Num(0)
))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword arguments of one Python function"
)]
fn moving_least_squares<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    radius: Num<f32>,
    order: Num<i64>,
    projection: &str,
    upsampling: &str,
    upsampling_radius: Option<Num<f32>>,
    upsampling_step: Option<Num<f32>>,
    points_in_radius: Option<Num<i64>>,
    seed: Num<i64>,
) -> PyResult<Filtered<'py>> {
    let projection = match projection {
        "plane" => Projection::Plane,
        "simple" => Projection::Simple,
        "orthogonal" => Projection::Orthogonal,
        _ => {
            return Err(PyValueError::new_err(format!(
                "projection must be \"plane\", \"simple\" or \"orthogonal\", not {projection:?}"
            )));
        }
    };
    let settings = Mls {
        radius: radius.0,
        order: array::to_count(order.0, "order")?,
        projection,
        upsampling: self::upsampling(
            upsampling,
            upsampling_radius,
            upsampling_step,
            points_in_radius,
            seed,
        )?,
    };
    filtered(py, cloud, |c| mls::moving_least_squares(c, &settings))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(moving_least_squares, m)?)
}
