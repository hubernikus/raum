//! Python bindings of `raum::spatial::Octree`, exposed as `raum.spatial.Octree`.

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

use crate::array::{self, copy_out, count, scalar, to_count};
use crate::registration::Num;
use crate::{Arrays, KdTree, PointCloud, py_err};

type Flat<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

/// An octree over the points of a cloud: exact neighbor search as `KdTree`, box and ray
/// queries, and its cells.
///
/// Each cloud of a batch gets a root cube, the bounding cube of its finite points. A node
/// splits into its non-empty octants while it holds more than `leaf_size` points and is
/// shallower than `max_depth` (at most 21). Nodes are numbered breadth first per cloud, and
/// node ids index `leaves`, `points`, `cells` and the hits of `ray`.
///
/// Every neighbor search returns int64 indices into the points and float32 squared
/// distances in square meters, ordered by distance, ties by index: exactly what `KdTree`
/// returns.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct Octree(raum::spatial::Octree);

impl Octree {
    /// The node id `node`, `IndexError` when there is no such node.
    fn node(&self, node: i64) -> PyResult<usize> {
        usize::try_from(node)
            .ok()
            .filter(|&n| n < self.0.nodes().len())
            .ok_or_else(|| PyIndexError::new_err(format!("no node {node}")))
    }
}

fn vec3(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[f32; 3]> {
    let v = array::read::<f32>(obj, name, &[Some(3)])?;
    Ok([v[0], v[1], v[2]])
}

fn indices<'py>(py: Python<'py>, idx: &[u32]) -> PyResult<Bound<'py, PyAny>> {
    let idx: Vec<i64> = idx.iter().map(|&i| i64::from(i)).collect();
    copy_out(py, &idx, &[idx.len()])
}

#[pymethods]
impl Octree {
    /// An octree over a `PointCloud`, one root per cloud of a batch, or over an `[N, 3]`
    /// array of positions; points with a NaN or infinite coordinate are never found.
    #[new]
    #[pyo3(signature = (points, *, leaf_size = Num(32), max_depth = Num(16)))]
    fn new(points: &Bound<'_, PyAny>, leaf_size: Num<i64>, max_depth: Num<i64>) -> PyResult<Self> {
        let py = points.py();
        let leaf_size = to_count(leaf_size.0, "leaf_size")?;
        let max_depth = u8::try_from(to_count(max_depth.0, "max_depth")?).map_err(|_| {
            PyValueError::new_err(format!("max_depth must be at most 21, not {}", max_depth.0))
        })?;
        let tree = if let Ok(cloud) = points.cast::<PointCloud>() {
            let cloud = &cloud.try_borrow()?.0;
            py.detach(|| raum::spatial::Octree::from_cloud(cloud, leaf_size, max_depth))
        } else {
            let data = array::read::<f32>(points, "points", &[None, Some(3)])?;
            py.detach(|| raum::spatial::Octree::new(data.as_chunks().0, leaf_size, max_depth))
        };
        tree.map(Self).map_err(|e| py_err(&e))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The largest number of points a node holds without splitting, below `max_depth`.
    #[getter]
    fn leaf_size(&self) -> usize {
        self.0.leaf_size()
    }

    /// The deepest level a node may have.
    #[getter]
    fn max_depth(&self) -> u8 {
        self.0.max_depth()
    }

    /// The number of nodes.
    #[getter]
    fn num_nodes(&self) -> usize {
        self.0.nodes().len()
    }

    /// The int64 node ids of the leaves, cloud by cloud, each in Morton order.
    #[getter]
    fn leaves<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let leaves: Vec<i64> = self
            .0
            .leaves()
            .map(|n| i64::try_from(n).unwrap_or(i64::MAX))
            .collect();
        copy_out(py, &leaves, &[leaves.len()])
    }

    /// The int64 indices of the points in node `node`, in Morton order.
    fn points<'py>(&self, py: Python<'py>, node: &Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let node = self.node(scalar::<i64>(node, "node")?)?;
        indices(py, self.0.points(node))
    }

    /// The cells of the `[M]` node ids `nodes`: float32 `[M, 3]` smallest corners, `[M]`
    /// sides and int32 `[M]` depths.
    fn cells<'py>(&self, py: Python<'py>, nodes: &Bound<'_, PyAny>) -> PyResult<Flat<'py>> {
        let ids = array::read::<i64>(nodes, "nodes", &[None])?;
        let ids = ids
            .into_iter()
            .map(|n| self.node(n))
            .collect::<PyResult<Vec<_>>>()?;
        let (mut lo, mut side, mut depth) = (Vec::new(), Vec::new(), Vec::new());
        for &n in &ids {
            let (l, s) = self.0.cell(n);
            lo.extend(l);
            side.push(s);
            depth.push(i32::from(self.0.nodes()[n].depth));
        }
        let m = ids.len();
        Ok((
            copy_out(py, &lo, &[m, 3])?,
            copy_out(py, &side, &[m])?,
            copy_out(py, &depth, &[m])?,
        ))
    }

    /// The `k` nearest points of each `[Q, 3]` query, as `[Q, k]` indices and squared
    /// distances, padded with -1 and inf where fewer than `k` points exist. Queries given as a
    /// `PointCloud` search cloud `b` of the batch only within cloud `b` of the tree.
    fn knn<'py>(&self, queries: &Bound<'py, PyAny>, k: &Bound<'_, PyAny>) -> PyResult<Arrays<'py>> {
        let k = count(k, "k")?;
        KdTree::padded(queries, k, |qs| self.0.knn_batch(qs, k))
    }

    /// All points within radius `r` of each `[Q, 3]` query, as flat indices and squared
    /// distances plus `[Q + 1]` offsets: query `i` found `indices[offsets[i]:offsets[i + 1]]`.
    /// Points at exactly `r` are included (`d2 <= r * r`, with `r` as float32), as in scipy.
    fn radius<'py>(
        &self,
        queries: &Bound<'py, PyAny>,
        r: &Bound<'_, PyAny>,
    ) -> PyResult<Flat<'py>> {
        let r = scalar::<f32>(r, "r")?;
        KdTree::flat(queries, |qs| self.0.radius_batch(qs, r))
    }

    /// The at most `k` nearest points within radius `r` of each `[Q, 3]` query, padded like
    /// `knn`. Points at exactly `r` are included, as in `radius`.
    fn hybrid<'py>(
        &self,
        queries: &Bound<'py, PyAny>,
        r: &Bound<'_, PyAny>,
        k: &Bound<'_, PyAny>,
    ) -> PyResult<Arrays<'py>> {
        let (r, k) = (scalar::<f32>(r, "r")?, count(k, "k")?);
        KdTree::padded(queries, k, |qs| self.0.hybrid_batch(qs, r, k))
    }

    /// The int64 indices, in increasing order, of the points of all clouds in the box from
    /// the corner `lo` to the corner `hi` (each `[3]`, meters); points on its faces are
    /// inside.
    fn in_box<'py>(
        &self,
        py: Python<'py>,
        lo: &Bound<'_, PyAny>,
        hi: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (lo, hi) = (vec3(lo, "lo")?, vec3(hi, "hi")?);
        let found = py
            .detach(|| self.0.in_box(lo, hi))
            .map_err(|e| py_err(&e))?;
        indices(py, &found)
    }

    /// The leaf cells, of all clouds, that the ray from `origin` along `direction` (each
    /// `[3]`; the direction need not be unit) crosses within `max_distance` meters, in the
    /// order the ray enters them, ties by node id. Returns int64 node ids and float32
    /// distances in meters at which the ray enters and leaves each cell. Cells are closed.
    #[pyo3(signature = (origin, direction, max_distance = None))]
    fn ray<'py>(
        &self,
        py: Python<'py>,
        origin: &Bound<'_, PyAny>,
        direction: &Bound<'_, PyAny>,
        max_distance: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Flat<'py>> {
        let (o, d) = (vec3(origin, "origin")?, vec3(direction, "direction")?);
        let t = max_distance.map_or(Ok(f32::INFINITY), |t| scalar::<f32>(t, "max_distance"))?;
        let hits = py.detach(|| self.0.ray(o, d, t)).map_err(|e| py_err(&e))?;
        let nodes: Vec<i64> = hits.iter().map(|h| i64::from(h.node)).collect();
        let enter: Vec<f32> = hits.iter().map(|h| h.t_enter).collect();
        let exit: Vec<f32> = hits.iter().map(|h| h.t_exit).collect();
        let n = hits.len();
        Ok((
            copy_out(py, &nodes, &[n])?,
            copy_out(py, &enter, &[n])?,
            copy_out(py, &exit, &[n])?,
        ))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Octree>()
}
