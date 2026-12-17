//! Python bindings of `raum::pipelines`, re-exported by `raum.pipelines`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raum::nalgebra::{Isometry3, Matrix4, Matrix6};
use raum::pipelines::{self, MultiwaySettings, OptimizationSettings, PoseGraphEdge};
use raum::registration::{Method, Settings};

use crate::registration::{Num, f32_arg};
use crate::{PointCloud, array, py_err};

/// Node poses mapping each scan into the world, and edges between pairs of nodes, as
/// `Open3D`'s `PoseGraph`. Immutable: `global_optimization` returns a new graph.
///
/// `nodes` is `[N, 4, 4]` float64 poses. Edge `k` goes from node `edges[k, 0]` (source) to
/// `edges[k, 1]` (target) and carries the `[4, 4]` `transformations[k]` that maps the source
/// scan onto the target scan (the `transformation` of `registration.icp` with the source scan
/// as source), its `[6, 6]` `information[k]` (rotation first, as `get_information_matrix`),
/// whether it is an `uncertain` loop closure that may be pruned, and its line-process
/// `confidence` in `[0, 1]` (1 by default).
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
pub(crate) struct PoseGraph(pipelines::PoseGraph);

fn isometries(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Isometry3<f64>>> {
    array::read::<f64>(obj, name, &[None, Some(4), Some(4)])?
        .as_chunks::<16>()
        .0
        .iter()
        .map(|m| raum::isometry_from_matrix(&Matrix4::from_row_slice(m)).map_err(|e| py_err(&e)))
        .collect()
}

fn matrices<'py>(py: Python<'py>, poses: &[Isometry3<f64>]) -> PyResult<Bound<'py, PyAny>> {
    let data: Vec<f64> = poses
        .iter()
        .flat_map(|p| p.to_homogeneous().transpose().as_slice().to_vec())
        .collect();
    array::copy_out(py, &data, &[poses.len(), 4, 4])
}

fn edge_count(found: usize, want: usize, name: &str) -> PyResult<()> {
    if found == want {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{name} has {found} entries for {want} edges"
    )))
}

#[pymethods]
impl PoseGraph {
    #[new]
    #[pyo3(signature = (
        nodes, edges = None, transformations = None, information = None, uncertain = None,
        confidence = None
    ))]
    fn new(
        nodes: &Bound<'_, PyAny>,
        edges: Option<&Bound<'_, PyAny>>,
        transformations: Option<&Bound<'_, PyAny>>,
        information: Option<&Bound<'_, PyAny>>,
        uncertain: Option<Vec<bool>>,
        confidence: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let nodes = isometries(nodes, "nodes")?;
        let Some(edges) = edges else {
            if transformations.is_some()
                || information.is_some()
                || uncertain.is_some()
                || confidence.is_some()
            {
                return Err(PyValueError::new_err("edge data without edges"));
            }
            return Ok(Self(pipelines::PoseGraph {
                nodes,
                edges: vec![],
            }));
        };
        let ids = array::read::<i64>(edges, "edges", &[None, Some(2)])?
            .into_iter()
            .map(|v| array::to_count(v, "edges"))
            .collect::<PyResult<Vec<_>>>()?;
        let n = ids.len() / 2;
        let (Some(transformations), Some(information)) = (transformations, information) else {
            return Err(PyValueError::new_err(
                "edges need transformations and information",
            ));
        };
        let tfs = isometries(transformations, "transformations")?;
        edge_count(tfs.len(), n, "transformations")?;
        let infos = array::read::<f64>(information, "information", &[None, Some(6), Some(6)])?;
        edge_count(infos.len() / 36, n, "information")?;
        let uncertain = uncertain.unwrap_or_else(|| vec![false; n]);
        edge_count(uncertain.len(), n, "uncertain")?;
        let confidence = match confidence {
            Some(c) => array::read::<f64>(c, "confidence", &[None])?,
            None => vec![1.0; n],
        };
        edge_count(confidence.len(), n, "confidence")?;
        let edges = (0..n)
            .map(|k| PoseGraphEdge {
                confidence: confidence[k],
                ..PoseGraphEdge::new(
                    ids[2 * k],
                    ids[2 * k + 1],
                    tfs[k],
                    Matrix6::from_row_slice(&infos[36 * k..36 * (k + 1)]),
                    uncertain[k],
                )
            })
            .collect();
        Ok(Self(pipelines::PoseGraph { nodes, edges }))
    }

    fn __repr__(&self) -> String {
        format!(
            "PoseGraph(nodes={}, edges={})",
            self.0.nodes.len(),
            self.0.edges.len()
        )
    }

    /// The float64 `[N, 4, 4]` node poses.
    #[getter]
    fn nodes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        matrices(py, &self.0.nodes)
    }

    /// The int64 `[E, 2]` source and target node of each edge.
    #[getter]
    fn edges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ids = self
            .0
            .edges
            .iter()
            .flat_map(|e| [e.source, e.target])
            .map(i64::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        array::copy_out(py, &ids, &[self.0.edges.len(), 2])
    }

    /// The float64 `[E, 4, 4]` edge transformations.
    #[getter]
    fn transformations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let tfs: Vec<_> = self.0.edges.iter().map(|e| e.transform).collect();
        matrices(py, &tfs)
    }

    /// The float64 `[E, 6, 6]` edge information matrices.
    #[getter]
    fn information<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let data: Vec<f64> = self
            .0
            .edges
            .iter()
            .flat_map(|e| e.information.transpose().as_slice().to_vec())
            .collect();
        array::copy_out(py, &data, &[self.0.edges.len(), 6, 6])
    }

    /// The bool `[E]` uncertain flags.
    #[getter]
    fn uncertain<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let flags: Vec<bool> = self.0.edges.iter().map(|e| e.uncertain).collect();
        py.import("numpy")?.call_method1("array", (flags, "bool"))
    }

    /// The float64 `[E]` line-process confidences.
    #[getter]
    fn confidence<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let c: Vec<f64> = self.0.edges.iter().map(|e| e.confidence).collect();
        array::copy_out(py, &c, &[c.len()])
    }
}

fn count_arg(Num(v): Num<i64>, name: &str) -> PyResult<usize> {
    array::to_count(v, name)
}

/// The optimized copy of `pose_graph`, as `Open3D`'s `global_optimization` with
/// `GlobalOptimizationLevenbergMarquardt`: Levenberg-Marquardt with the line process of Choi
/// et al. 2015 on the uncertain edges, run once, then again without the uncertain edges whose
/// confidence fell to `edge_prune_threshold` or below. The result has the optimized poses and
/// the surviving edges with their confidences.
///
/// `max_correspondence_distance` (meters) is the distance the information matrices were
/// computed with; with `preference_loop_closure` it sets the line-process weight. With
/// `reference_node`, all poses move rigidly so that this node keeps its input pose. Each run
/// takes at most `max_iterations` steps of at most `max_iterations_lm` tries. Raises
/// `ValueError` when an edge names a missing node, an input is not finite or the graph is not
/// connected. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (
    pose_graph, *, max_correspondence_distance = Num(0.075), edge_prune_threshold = Num(0.25),
    preference_loop_closure = Num(1.0), reference_node = None, max_iterations = Num(100),
    max_iterations_lm = Num(20)
))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword arguments, one per setting"
)]
fn global_optimization(
    py: Python<'_>,
    pose_graph: &PoseGraph,
    max_correspondence_distance: Num<f64>,
    edge_prune_threshold: Num<f64>,
    preference_loop_closure: Num<f64>,
    reference_node: Option<Num<i64>>,
    max_iterations: Num<i64>,
    max_iterations_lm: Num<i64>,
) -> PyResult<PoseGraph> {
    let settings = OptimizationSettings {
        max_correspondence_distance: max_correspondence_distance.0,
        edge_prune_threshold: edge_prune_threshold.0,
        preference_loop_closure: preference_loop_closure.0,
        reference_node: reference_node
            .map(|r| count_arg(r, "reference_node"))
            .transpose()?,
        max_iterations: count_arg(max_iterations, "max_iterations")?,
        max_iterations_lm: count_arg(max_iterations_lm, "max_iterations_lm")?,
        ..OptimizationSettings::default()
    };
    let graph = &pose_graph.0;
    py.detach(|| pipelines::global_optimization(graph, &settings))
        .map(PoseGraph)
        .map_err(|e| py_err(&e))
}

fn single(cloud: &PointCloud, name: &str) -> PyResult<()> {
    if cloud.0.batch_size() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} is a batch of {} clouds",
            cloud.0.batch_size()
        )));
    }
    Ok(())
}

/// The float64 `[6, 6]` information matrix of the correspondences of `source` under the
/// `[4, 4]` `transformation` (identity by default) to `target`, within
/// `max_correspondence_distance` meters, inclusive, as `Open3D`'s
/// `get_information_matrix_from_point_clouds`: the sum of `JᵀJ` with `J = [-[q]×, I]` over the
/// matched target points `q`, rotation first; entry `[5, 5]` counts the correspondences. Runs
/// without the GIL.
#[pyfunction]
#[pyo3(signature = (source, target, max_correspondence_distance, transformation = None))]
fn get_information_matrix<'py>(
    py: Python<'py>,
    source: &PointCloud,
    target: &PointCloud,
    max_correspondence_distance: Num<f64>,
    transformation: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let max_dist = f32_arg(max_correspondence_distance, "max_correspondence_distance")?;
    single(source, "source")?;
    single(target, "target")?;
    let tf = match transformation {
        Some(t) => {
            let m = array::read::<f64>(t, "transformation", &[Some(4), Some(4)])?;
            raum::transform_from_matrix(&Matrix4::from_row_slice(&m)).map_err(|e| py_err(&e))?
        }
        None => raum::Transform::identity(),
    };
    let (source, target) = (&source.0, &target.0);
    let info = py
        .detach(|| pipelines::information_matrix(source, target, &[tf], max_dist))
        .map_err(|e| py_err(&e))?;
    array::copy_out(py, info[0].transpose().as_slice(), &[6, 6])
}

/// Registers a sequence of scans into one frame and returns the optimized `PoseGraph`, one
/// node per scan, as `Open3D`'s multiway registration tutorial.
///
/// Every pair of scans is registered with `registration.icp` using `method`
/// (`point_to_plane`, which needs normals, `point_to_point` or `gicp`, which needs
/// covariances), first within `coarse_distance` meters if given, then within
/// `max_correspondence_distance` meters, at most `max_iterations` steps each. Consecutive
/// scans give certain odometry edges, all other pairs uncertain loop closures; each edge gets
/// its `get_information_matrix`. Odometry starts from the relative `[N, 4, 4]` initial poses
/// `init` (identity by default), loop closures from the poses chained along the odometry;
/// loop closures without correspondences are left out. `global_optimization` with
/// `edge_prune_threshold`, `preference_loop_closure` and `reference_node` (the first scan by
/// default, `None` for none) then prunes the wrong loop closures. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (
    scans, *, max_correspondence_distance, coarse_distance = None,
    method = "point_to_plane", init = None, max_iterations = Num(30),
    edge_prune_threshold = Num(0.25), preference_loop_closure = Num(1.0),
    reference_node = Some(Num(0))
))]
#[expect(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "keyword arguments, one per setting; pyo3 cannot extract a slice of borrowed clouds"
)]
fn multiway_registration(
    py: Python<'_>,
    scans: Vec<PyRef<'_, PointCloud>>,
    max_correspondence_distance: Num<f64>,
    coarse_distance: Option<Num<f64>>,
    method: &str,
    init: Option<&Bound<'_, PyAny>>,
    max_iterations: Num<i64>,
    edge_prune_threshold: Num<f64>,
    preference_loop_closure: Num<f64>,
    reference_node: Option<Num<i64>>,
) -> PyResult<PoseGraph> {
    let method = match method {
        "point_to_point" => Method::PointToPoint,
        "point_to_plane" => Method::PointToPlane,
        "gicp" => Method::Gicp,
        m => {
            return Err(PyValueError::new_err(format!(
                "unknown method {m:?}; use point_to_plane, point_to_point or gicp"
            )));
        }
    };
    let defaults = MultiwaySettings::default();
    let settings = MultiwaySettings {
        icp: Settings {
            method,
            max_correspondence_distance: f32_arg(
                max_correspondence_distance,
                "max_correspondence_distance",
            )?,
            max_iterations: count_arg(max_iterations, "max_iterations")?,
            ..defaults.icp
        },
        coarse_distance: coarse_distance
            .map(|d| f32_arg(d, "coarse_distance"))
            .transpose()?,
        optimization: OptimizationSettings {
            edge_prune_threshold: edge_prune_threshold.0,
            preference_loop_closure: preference_loop_closure.0,
            reference_node: reference_node
                .map(|r| count_arg(r, "reference_node"))
                .transpose()?,
            ..defaults.optimization
        },
    };
    let init = init
        .map(|i| isometries(i, "init"))
        .transpose()?
        .unwrap_or_default();
    let scans: Vec<&raum::PointCloud> = scans.iter().map(|c| &c.0).collect();
    py.detach(|| pipelines::multiway_registration(&scans, &init, &settings))
        .map(PoseGraph)
        .map_err(|e| py_err(&e))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PoseGraph>()?;
    m.add_function(wrap_pyfunction!(global_optimization, m)?)?;
    m.add_function(wrap_pyfunction!(get_information_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(multiway_registration, m)?)
}
