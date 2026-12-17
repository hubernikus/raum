//! Python bindings of `raum::segment::region`, re-exported by `raum.segment`.

use pyo3::prelude::*;
use raum::segment::region::{self, RegionGrowing};

use crate::registration::Num;
use crate::{PointCloud, array, py_err};

/// The `[N]` int32 labels `f` computes for `cloud` without the GIL.
fn labels<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    f: impl FnOnce(&raum::PointCloud) -> raum::Result<Vec<i32>> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let cloud = &cloud.0;
    let labels = py.detach(|| f(cloud)).map_err(|e| py_err(&e))?;
    array::copy_out(py, &labels, &[labels.len()])
}

/// The size limits; `None` leaves the largest size open.
fn sizes(Num(min_size): Num<i64>, max_size: Option<Num<i64>>) -> PyResult<(usize, usize)> {
    let min_size = array::to_count(min_size, "min_size")?;
    let max_size = max_size
        .map(|Num(m)| array::to_count(m, "max_size"))
        .transpose()?
        .unwrap_or(usize::MAX);
    Ok((min_size, max_size))
}

/// Labels the clusters of points joined by distances of at most `tolerance` metres, as PCL's
/// `EuclideanClusterExtraction`, keeping those of `min_size` to `max_size` points. Returns
/// `[N]` int32 labels, -1 for points in no kept cluster and for non-finite points.
///
/// Each cloud of a batch is clustered on its own, numbering its clusters from 0 by decreasing
/// size, ties by smallest point index. The distance is inclusive (PCL: exclusive). Runs
/// without the GIL.
#[pyfunction]
#[pyo3(signature = (cloud, tolerance, *, min_size = Num(1), max_size = None))]
fn euclidean_clusters<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    tolerance: Num<f32>,
    min_size: Num<i64>,
    max_size: Option<Num<i64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (min_size, max_size) = sizes(min_size, max_size)?;
    labels(py, cloud, |c| {
        region::euclidean_clusters(c, tolerance.0, min_size, max_size)
    })
}

/// Labels the regions of smoothly varying normals, as PCL's `RegionGrowing` with its
/// defaults. Needs `normals`, and the `curvature` attribute unless `curvature_threshold` is
/// `None`; `estimate_normals` sets both. Returns `[N]` int32 labels, -1 for points in no kept
/// region.
///
/// Regions start from the unassigned point of lowest curvature (lowest index on ties or
/// without curvature) and grow breadth first through the `k` nearest points whose normal is
/// within `angle_deg` of the growing point's (of the region's first point's when
/// `smooth_mode` is false). A point with curvature above `curvature_threshold`, or farther
/// than `residual_threshold` metres from the growing point's tangent plane, joins but grows no
/// further. Regions are numbered in the order they start; those with fewer than `min_size` or
/// more than `max_size` points are dropped. Points with a non-finite coordinate or a zero or
/// non-finite normal are never assigned. Each cloud of a batch is segmented on its own,
/// numbering from 0. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (
    cloud,
    *,
    k = Num(30),
    angle_deg = Num(30.0),
    curvature_threshold = Some(Num(0.05)),
    residual_threshold = None,
    smooth_mode = true,
    min_size = Num(1),
    max_size = None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword arguments, one per setting"
)]
fn region_growing<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    k: Num<i64>,
    angle_deg: Num<f32>,
    curvature_threshold: Option<Num<f32>>,
    residual_threshold: Option<Num<f32>>,
    smooth_mode: bool,
    min_size: Num<i64>,
    max_size: Option<Num<i64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (min_size, max_size) = sizes(min_size, max_size)?;
    let settings = RegionGrowing {
        k: array::to_count(k.0, "k")?,
        angle_deg: angle_deg.0,
        curvature_threshold: curvature_threshold.map(|t| t.0),
        residual_threshold: residual_threshold.map(|t| t.0),
        smooth_mode,
        min_size,
        max_size,
    };
    labels(py, cloud, |c| region::region_growing(c, &settings))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(euclidean_clusters, m)?)?;
    m.add_function(wrap_pyfunction!(region_growing, m)?)
}
