//! Python bindings of `raum::segment::supervoxel`, re-exported by `raum.segment`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raum::segment::supervoxel::{self, Supervoxels};

use crate::registration::Num;
use crate::{PointCloud, array, py_err};

/// The result of `supervoxels`: the supervoxel of each point and the supervoxel graph.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct SupervoxelGraph(supervoxel::SupervoxelGraph);

fn int64(v: &[usize]) -> PyResult<Vec<i64>> {
    v.iter()
        .map(|&o| i64::try_from(o))
        .collect::<Result<_, _>>()
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymethods]
impl SupervoxelGraph {
    /// The int32 `[N]` supervoxel of each point, numbered from 0 per cloud of the batch, -1
    /// for points in no supervoxel.
    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        array::copy_out(py, &self.0.labels, &[self.0.labels.len()])
    }

    /// The int64 `[B + 1]` offsets: cloud `b` has the supervoxels `offsets[b]:offsets[b + 1]`,
    /// so label `l` of a point in cloud `b` is supervoxel `offsets[b] + l`.
    #[getter]
    fn offsets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let o = int64(&self.0.offsets)?;
        array::copy_out(py, &o, &[o.len()])
    }

    /// The float32 `[S, 3]` centroids in meters, the mean of each supervoxel's voxel
    /// centroids.
    #[getter]
    fn centroids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let c = &self.0.centroids;
        array::copy_out(py, c.as_flattened(), &[c.len(), 3])
    }

    /// The float32 `[S, 3]` unit normals, `[0, 0, 0]` where the voxel normals cancel.
    #[getter]
    fn normals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let n = &self.0.normals;
        array::copy_out(py, n.as_flattened(), &[n.len(), 3])
    }

    /// The int64 `[E, 2]` pairs of adjacent supervoxels, smaller index first, sorted.
    #[getter]
    fn edges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let e: Vec<i64> = self
            .0
            .edges
            .as_flattened()
            .iter()
            .map(|&v| i64::from(v))
            .collect();
        array::copy_out(py, &e, &[self.0.edges.len(), 2])
    }

    fn __len__(&self) -> usize {
        self.0.centroids.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "SupervoxelGraph(supervoxels={}, edges={}, points={})",
            self.0.centroids.len(),
            self.0.edges.len(),
            self.0.labels.len()
        )
    }
}

/// Supervoxels of each cloud of the batch, VCCS (Papon et al. 2013) as PCL's
/// `SupervoxelClustering::extract`: voxels of side `voxel_size` meters grow from seeds on a
/// grid of side `seed_size` meters, claiming adjacent voxels by the distance
/// `spatial_importance |Δx| / seed_size + normal_importance (1 - |n·n'|) +
/// color_importance |Δc|`.
///
/// Voxel normals are the normalized sums of the cloud's `normals` when set, else the plane
/// normals of the voxel centroids within two voxels, turned towards the origin as in PCL.
/// Colors, compared when the cloud has them, are taken in [0, 1]. Each supervoxel starts at
/// its seed voxel (PCL starts the first round from a zero centroid). Points with a non-finite
/// coordinate get -1. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (
    cloud,
    voxel_size,
    seed_size,
    *,
    spatial_importance = Num(0.4),
    normal_importance = Num(1.0),
    color_importance = Num(0.1),
))]
fn supervoxels(
    py: Python<'_>,
    cloud: &PointCloud,
    voxel_size: Num<f32>,
    seed_size: Num<f32>,
    spatial_importance: Num<f32>,
    normal_importance: Num<f32>,
    color_importance: Num<f32>,
) -> PyResult<SupervoxelGraph> {
    let settings = Supervoxels {
        voxel_size: voxel_size.0,
        seed_size: seed_size.0,
        spatial_importance: spatial_importance.0,
        normal_importance: normal_importance.0,
        color_importance: color_importance.0,
    };
    let cloud = &cloud.0;
    py.detach(|| supervoxel::supervoxels(cloud, &settings))
        .map(SupervoxelGraph)
        .map_err(|e| py_err(&e))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SupervoxelGraph>()?;
    m.add_function(wrap_pyfunction!(supervoxels, m)?)
}
