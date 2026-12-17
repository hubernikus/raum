//! Python bindings of `raum::TriangleMesh` and its file io.

use std::path::PathBuf;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use raum::nalgebra::Matrix4;

use crate::{PointCloud, array, attribute_array, py_err, read_attribute};

/// A triangle mesh or a batch of them: vertex positions `[V, 3]` in meters and triangles
/// `[F, 3]` indexing them, counterclockwise seen from outside, plus named vertex and face
/// attributes stored as float32 and int32.
///
/// The meshes of a batch are concatenated: mesh `b` holds the vertices
/// `vertex_offsets[b]:vertex_offsets[b + 1]` and the triangles
/// `face_offsets[b]:face_offsets[b + 1]`, whose indices point into all vertices and stay
/// inside the mesh's own. Every getter returns an independent numpy copy.
#[pyclass(module = "raum")]
#[derive(Debug)]
pub(crate) struct TriangleMesh(pub(crate) raum::TriangleMesh);

/// The `[F, 3]` integer triangles argument as u32 indices.
fn triangles(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    array::read::<i64>(obj, "triangles", &[None, Some(3)])?
        .into_iter()
        .map(u32::try_from)
        .collect::<Result<_, _>>()
        .map_err(|_| {
            PyValueError::new_err("triangles must hold vertex indices from 0 to 2**32 - 1")
        })
}

fn int64(
    py: Python<'_>,
    values: impl ExactSizeIterator<Item = usize>,
) -> PyResult<Bound<'_, PyAny>> {
    let n = values.len();
    let data = values
        .map(i64::try_from)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    array::copy_out(py, &data, &[n])
}

impl TriangleMesh {
    fn vertex(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .vertices()
            .attribute(name)
            .map(|a| attribute_array(py, a).map(Bound::unbind))
            .transpose()
    }

    fn face(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .face_attribute(name)
            .map(|a| attribute_array(py, a).map(Bound::unbind))
            .transpose()
    }

    fn set_vertex(&mut self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let attr = read_attribute(name, value)?;
        self.0
            .set_vertex_attribute(name, attr)
            .map_err(|e| py_err(&e))
    }

    fn set_face(&mut self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let attr = read_attribute(name, value)?;
        self.0
            .set_face_attribute(name, attr)
            .map_err(|e| py_err(&e))
    }
}

#[pymethods]
impl TriangleMesh {
    /// One mesh from `[V, 3]` positions and `[F, 3]` integer triangles, plus optional
    /// `[V, 3]` vertex normals and colors and `[F, 3]` face normals.
    #[new]
    #[pyo3(signature = (positions, triangles, *, vertex_normals = None, vertex_colors = None, face_normals = None))]
    fn new(
        positions: &Bound<'_, PyAny>,
        triangles: &Bound<'_, PyAny>,
        vertex_normals: Option<&Bound<'_, PyAny>>,
        vertex_colors: Option<&Bound<'_, PyAny>>,
        face_normals: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let data = array::read::<f32>(positions, "positions", &[None, Some(3)])?;
        let vertices = raum::PointCloud::new(data).map_err(|e| py_err(&e))?;
        let mesh = raum::TriangleMesh::new(vertices, self::triangles(triangles)?);
        let mut mesh = Self(mesh.map_err(|e| py_err(&e))?);
        for (name, value) in [
            (raum::PointCloud::NORMALS, vertex_normals),
            (raum::PointCloud::COLORS, vertex_colors),
        ] {
            if let Some(value) = value {
                mesh.set_vertex(name, value)?;
            }
        }
        if let Some(value) = face_normals {
            mesh.set_face(raum::PointCloud::NORMALS, value)?;
        }
        Ok(mesh)
    }

    /// A mesh, or a batch with `[B + 1]` integer `face_offsets`, from the vertices as a
    /// point cloud (its batch gives the vertex offsets, its attributes the vertex attributes)
    /// and `[F, 3]` integer triangles indexing all its points.
    #[staticmethod]
    #[pyo3(signature = (vertices, triangles, face_offsets = None))]
    fn from_vertices(
        vertices: &PointCloud,
        triangles: &Bound<'_, PyAny>,
        face_offsets: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let tris = self::triangles(triangles)?;
        let offsets = match face_offsets {
            Some(o) => array::read::<i64>(o, "face_offsets", &[None])?
                .into_iter()
                .map(|v| array::to_count(v, "face_offsets"))
                .collect::<PyResult<_>>()?,
            None => vec![0, tris.len() / 3],
        };
        raum::TriangleMesh::batched(vertices.0.clone(), tris, offsets)
            .map(Self)
            .map_err(|e| py_err(&e))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let names = |it: Vec<&str>| PyList::new(py, it).and_then(|l| Ok(l.repr()?.to_string()));
        Ok(format!(
            "TriangleMesh(vertices={}, faces={}, batch_size={}, vertex_attributes={}, \
             face_attributes={})",
            self.0.vertices().len(),
            self.0.num_faces(),
            self.0.batch_size(),
            names(self.0.vertices().attributes().map(|(k, _)| k).collect())?,
            names(self.0.face_attributes().map(|(k, _)| k).collect())?,
        ))
    }

    /// The number of meshes in the batch.
    #[getter]
    fn batch_size(&self) -> usize {
        self.0.batch_size()
    }

    /// The int64 vertex offsets `[B + 1]`.
    #[getter]
    fn vertex_offsets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        int64(py, self.0.vertices().offsets().iter().copied())
    }

    /// The int64 face offsets `[B + 1]`.
    #[getter]
    fn face_offsets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        int64(py, self.0.face_offsets().iter().copied())
    }

    /// A copy of the vertices as a point cloud, with the vertex attributes and offsets.
    #[getter]
    fn vertices(&self) -> PointCloud {
        PointCloud(self.0.vertices().clone())
    }

    /// A float32 `[V, 3]` copy of the vertex positions.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let data = self
            .0
            .vertices()
            .positions()
            .as_slice()
            .map_err(|e| py_err(&e))?;
        array::copy_out(py, data, &[self.0.vertices().len(), 3])
    }

    /// An int64 `[F, 3]` copy of the triangles.
    #[getter]
    fn triangles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let data = self.0.triangles().as_slice().map_err(|e| py_err(&e))?;
        let data: Vec<i64> = data.iter().map(|&i| i64::from(i)).collect();
        array::copy_out(py, &data, &[self.0.num_faces(), 3])
    }

    /// A float32 `[V, 3]` copy of the vertex normals, `None` when unset.
    #[getter]
    fn vertex_normals(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.vertex(py, raum::PointCloud::NORMALS)
    }

    #[setter]
    fn set_vertex_normals(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_vertex(raum::PointCloud::NORMALS, value)
    }

    /// A float32 `[V, 3]` copy of the vertex colors, `None` when unset.
    #[getter]
    fn vertex_colors(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.vertex(py, raum::PointCloud::COLORS)
    }

    #[setter]
    fn set_vertex_colors(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_vertex(raum::PointCloud::COLORS, value)
    }

    /// A float32 `[F, 3]` copy of the face normals, `None` when unset.
    #[getter]
    fn face_normals(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.face(py, raum::PointCloud::NORMALS)
    }

    #[setter]
    fn set_face_normals(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_face(raum::PointCloud::NORMALS, value)
    }

    /// A copy of the vertex attribute `name`; raises `KeyError` when it is not set.
    fn vertex_attribute(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.vertex(py, name)?
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }

    /// Sets the vertex attribute `name` to a copy of `array`, one row per vertex, converted
    /// as `PointCloud.set_attribute` does.
    fn set_vertex_attribute(&mut self, name: &str, array: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_vertex(name, array)
    }

    /// Copies of the named vertex attributes.
    #[getter]
    fn vertex_attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, attr) in self.0.vertices().attributes() {
            out.set_item(name, attribute_array(py, attr)?)?;
        }
        Ok(out)
    }

    /// A copy of the face attribute `name`; raises `KeyError` when it is not set.
    fn face_attribute(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.face(py, name)?
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }

    /// Sets the face attribute `name` to a copy of `array`, one row per triangle, converted
    /// as `PointCloud.set_attribute` does.
    fn set_face_attribute(&mut self, name: &str, array: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_face(name, array)
    }

    /// Copies of the named face attributes.
    #[getter]
    fn face_attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, attr) in self.0.face_attributes() {
            out.set_item(name, attribute_array(py, attr)?)?;
        }
        Ok(out)
    }

    /// Applies the rigid transform given as a homogeneous 4x4 matrix to the vertices, and
    /// rotates the vertex and face normals, in place. Runs without the GIL, holding the mesh
    /// exclusively meanwhile.
    fn transform(&mut self, py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<()> {
        let m = array::read::<f64>(matrix, "matrix", &[Some(4), Some(4)])?;
        let tf =
            raum::transform_from_matrix(&Matrix4::from_row_slice(&m)).map_err(|e| py_err(&e))?;
        let mesh = &mut self.0;
        py.detach(|| mesh.transform(&tf));
        Ok(())
    }

    /// Sets `face_normals` to the unit normal of every triangle, computed in float64;
    /// degenerate triangles get `[0, 0, 0]` (`Open3D`: `[0, 0, 1]`). Runs without the GIL.
    fn compute_face_normals(&mut self, py: Python<'_>) {
        let mesh = &mut self.0;
        py.detach(|| mesh.compute_face_normals());
    }

    /// Sets `vertex_normals` to the area-weighted mean normal of the triangles around each
    /// vertex, as `Open3D`, in float64. Vertices without a triangle or whose normals cancel get
    /// `[0, 0, 0]` (`Open3D`: `[0, 0, 1]`). Runs without the GIL.
    fn compute_vertex_normals(&mut self, py: Python<'_>) {
        let mesh = &mut self.0;
        py.detach(|| mesh.compute_vertex_normals());
    }

    /// The float32 `[B, 3]` minimum and maximum corners of the vertices of every mesh,
    /// unreferenced ones included; NaN coordinates are skipped, and a mesh without vertices
    /// gives `+inf` and `-inf`.
    fn bounding_box<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let boxes = self.0.bounding_box();
        let (lo, hi): (Vec<[f32; 3]>, Vec<[f32; 3]>) = boxes.into_iter().unzip();
        let shape = [lo.len(), 3];
        Ok((
            array::copy_out(py, lo.as_flattened(), &shape)?,
            array::copy_out(py, hi.as_flattened(), &shape)?,
        ))
    }

    /// The float64 `[B]` surface area of every mesh in square meters.
    fn surface_area<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mesh = &self.0;
        let area = py.detach(|| mesh.surface_area());
        array::copy_out(py, &area, &[area.len()])
    }

    /// The float64 `[B]` signed volume of every mesh in cubic meters, positive when the
    /// triangles face outward (as trimesh; `Open3D` returns the absolute value). Raises
    /// `ValueError` unless every mesh `is_watertight`.
    fn volume<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mesh = &self.0;
        let volume = py.detach(|| mesh.volume()).map_err(|e| py_err(&e))?;
        array::copy_out(py, &volume, &[volume.len()])
    }

    /// Whether every edge of each mesh borders at most two triangles, and with
    /// `allow_boundary` false exactly two, as `Open3D`'s `is_edge_manifold`; one bool per mesh.
    #[pyo3(signature = (allow_boundary = true))]
    fn is_edge_manifold(&self, py: Python<'_>, allow_boundary: bool) -> Vec<bool> {
        let mesh = &self.0;
        py.detach(|| mesh.is_edge_manifold(allow_boundary))
    }

    /// Whether each mesh is closed and consistently oriented: every edge borders exactly two
    /// triangles that traverse it in opposite directions; one bool per mesh. trimesh calls
    /// this `is_watertight and is_winding_consistent`; `Open3D`'s `is_watertight` also asks for
    /// vertex-manifoldness and no self-intersections.
    fn is_watertight(&self, py: Python<'_>) -> Vec<bool> {
        let mesh = &self.0;
        py.detach(|| mesh.is_watertight())
    }

    /// A copy without vertices that repeat an earlier vertex of the same mesh at exactly the
    /// same position, triangles using the first one, as `Open3D`; `-0.0` equals `0.0`, NaN
    /// never merges. Runs without the GIL.
    fn remove_duplicated_vertices(&self, py: Python<'_>) -> Self {
        let mesh = &self.0;
        Self(py.detach(|| mesh.remove_duplicated_vertices()))
    }

    /// A copy without vertices that no triangle uses, in the same order. Runs without the
    /// GIL.
    fn remove_unreferenced_vertices(&self, py: Python<'_>) -> Self {
        let mesh = &self.0;
        Self(py.detach(|| mesh.remove_unreferenced_vertices()))
    }

    /// A copy without triangles that repeat a vertex index, as `Open3D`; zero-area triangles
    /// with three distinct vertices stay. Runs without the GIL.
    fn remove_degenerate_faces(&self, py: Python<'_>) -> Self {
        let mesh = &self.0;
        Self(py.detach(|| mesh.remove_degenerate_faces()))
    }
}

/// Reads a `.ply`, `.stl` or `.obj` triangle mesh; polygons become triangle fans.
#[pyfunction]
fn read_mesh(py: Python<'_>, path: PathBuf) -> PyResult<TriangleMesh> {
    py.detach(|| raum::io::read_mesh(path))
        .map(TriangleMesh)
        .map_err(|e| py_err(&e))
}

/// Writes a triangle mesh as `.ply`, `.stl` or `.obj`, binary unless `ascii` is true (OBJ is
/// always text).
#[pyfunction]
#[pyo3(signature = (path, mesh, *, ascii = false))]
fn write_mesh(py: Python<'_>, path: PathBuf, mesh: &TriangleMesh, ascii: bool) -> PyResult<()> {
    let mesh = &mesh.0;
    py.detach(|| {
        if ascii {
            raum::io::write_mesh_ascii(path, mesh)
        } else {
            raum::io::write_mesh(path, mesh)
        }
    })
    .map_err(|e| py_err(&e))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TriangleMesh>()?;
    m.add_function(wrap_pyfunction!(read_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(write_mesh, m)?)
}
