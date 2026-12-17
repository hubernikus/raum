//! Python bindings of `raum::collision`, re-exported by `raum.collision`.

use pyo3::prelude::*;
use raum::collision::{self, Convex};
use raum::nalgebra::{Matrix3, Vector3};

use crate::registration::Num;
use crate::{array, py_err};

/// The `[3]` float32 vector argument `name`.
fn vec3(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vector3<f32>> {
    let v = array::read::<f32>(obj, name, &[Some(3)])?;
    Ok(Vector3::from_column_slice(&v))
}

/// The `[N, 3]` float32 point argument `name`.
fn points(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vector3<f32>>> {
    let v = array::read::<f32>(obj, name, &[None, Some(3)])?;
    Ok(v.as_chunks::<3>()
        .0
        .iter()
        .map(|p| Vector3::from(*p))
        .collect())
}

fn vec_out<'py>(py: Python<'py>, v: &Vector3<f32>) -> PyResult<Bound<'py, PyAny>> {
    array::copy_out(py, v.as_slice(), &[3])
}

fn mat_out<'py>(py: Python<'py>, m: &Matrix3<f32>) -> PyResult<Bound<'py, PyAny>> {
    array::copy_out(py, m.transpose().as_slice(), &[3, 3])
}

/// A collision shape in its own frame, built by the static methods, as coal's shapes. Sizes
/// are float32 meters; mass properties are computed in float64 from them and assume unit
/// density. Round shapes (capsule, cone, cylinder) lie along z, centered at the origin.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct Shape(collision::Shape);

fn shape(s: raum::Result<collision::Shape>) -> PyResult<Shape> {
    s.map(Shape).map_err(|e| py_err(&e))
}

#[pymethods]
impl Shape {
    /// A sphere of `radius`.
    #[staticmethod]
    fn sphere(radius: Num<f32>) -> PyResult<Self> {
        shape(collision::Shape::sphere(radius.0))
    }

    /// An axis-aligned box with the `[3]` side lengths `size`.
    #[staticmethod]
    #[pyo3(name = "box")]
    fn cuboid(size: &Bound<'_, PyAny>) -> PyResult<Self> {
        shape(collision::Shape::cuboid(vec3(size, "size")?))
    }

    /// An axis-aligned ellipsoid with the `[3]` `radii`.
    #[staticmethod]
    fn ellipsoid(radii: &Bound<'_, PyAny>) -> PyResult<Self> {
        shape(collision::Shape::ellipsoid(vec3(radii, "radii")?))
    }

    /// A capsule: the points within `radius` of a segment of `length` along z.
    #[staticmethod]
    fn capsule(radius: Num<f32>, length: Num<f32>) -> PyResult<Self> {
        shape(collision::Shape::capsule(radius.0, length.0))
    }

    /// A cone of base `radius` and height `length` along z, apex at `+length / 2`.
    #[staticmethod]
    fn cone(radius: Num<f32>, length: Num<f32>) -> PyResult<Self> {
        shape(collision::Shape::cone(radius.0, length.0))
    }

    /// A cylinder of `radius` and height `length` along z.
    #[staticmethod]
    fn cylinder(radius: Num<f32>, length: Num<f32>) -> PyResult<Self> {
        shape(collision::Shape::cylinder(radius.0, length.0))
    }

    /// A triangle with the `[3, 3]` `vertices`.
    #[staticmethod]
    fn triangle(vertices: &Bound<'_, PyAny>) -> PyResult<Self> {
        let v = array::read::<f32>(vertices, "vertices", &[Some(3), Some(3)])?;
        let [a, b, c] = [0, 3, 6].map(|i| Vector3::from_column_slice(&v[i..i + 3]));
        shape(collision::Shape::triangle([a, b, c]))
    }

    /// The plane `normal . x = offset`, normalized; a zero normal raises `ValueError`.
    #[staticmethod]
    fn plane(normal: &Bound<'_, PyAny>, offset: Num<f32>) -> PyResult<Self> {
        shape(collision::Shape::plane(vec3(normal, "normal")?, offset.0))
    }

    /// The half-space `normal . x <= offset`, normalized; a zero normal raises `ValueError`.
    #[staticmethod]
    fn halfspace(normal: &Bound<'_, PyAny>, offset: Num<f32>) -> PyResult<Self> {
        shape(collision::Shape::halfspace(
            vec3(normal, "normal")?,
            offset.0,
        ))
    }

    /// The convex hull of the `[N, 3]` `points`, as coal's `ConvexBase.convexHull`: only hull
    /// corners become vertices and coplanar faces merge as in Qhull. With `keep_triangles` the
    /// hull keeps its triangles and has a volume; without, as in coal, its volume is 0. Fewer
    /// than 4 points or points spanning no volume raise `ValueError`. Runs without the GIL.
    #[staticmethod]
    #[pyo3(signature = (points, *, keep_triangles = false))]
    fn convex_hull(
        py: Python<'_>,
        points: &Bound<'_, PyAny>,
        keep_triangles: bool,
    ) -> PyResult<Self> {
        let pts = self::points(points, "points")?;
        let hull = py.detach(|| Convex::hull(&pts, keep_triangles));
        shape(hull.map(Into::into))
    }

    /// The convex polytope with the `[N, 3]` `vertices` and `[F, 3]` `triangles`, vertex
    /// indices counter-clockwise seen from outside, as coal's `Convex`; convexity is not
    /// checked.
    #[staticmethod]
    fn convex(vertices: &Bound<'_, PyAny>, triangles: &Bound<'_, PyAny>) -> PyResult<Self> {
        let v = points(vertices, "vertices")?;
        let t = array::read::<i64>(triangles, "triangles", &[None, Some(3)])?;
        let t: Vec<[u32; 3]> = t
            .as_chunks::<3>()
            .0
            .iter()
            // A negative index becomes one past every vertex, which the polytope rejects.
            .map(|t| t.map(|i| u32::try_from(i).unwrap_or(u32::MAX)))
            .collect();
        shape(Convex::from_triangles(&v, &t).map(Into::into))
    }

    /// The kind: "sphere", "box", "ellipsoid", "capsule", "cone", "cylinder", "triangle",
    /// "plane", "halfspace" or "convex".
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            collision::Shape::Sphere { .. } => "sphere",
            collision::Shape::Box { .. } => "box",
            collision::Shape::Ellipsoid { .. } => "ellipsoid",
            collision::Shape::Capsule { .. } => "capsule",
            collision::Shape::Cone { .. } => "cone",
            collision::Shape::Cylinder { .. } => "cylinder",
            collision::Shape::Triangle { .. } => "triangle",
            collision::Shape::Plane { .. } => "plane",
            collision::Shape::Halfspace { .. } => "halfspace",
            collision::Shape::Convex(_) => "convex",
        }
    }

    fn __repr__(&self) -> String {
        format!("Shape.{}(...)", self.kind())
    }

    /// The volume in cubic meters; 0 for triangles, planes, half-spaces and hulls built
    /// without `keep_triangles`.
    #[getter]
    fn volume(&self) -> f32 {
        self.0.volume()
    }

    /// The float32 `[3]` center of mass, zero for shapes without volume.
    #[getter]
    fn center_of_mass<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        vec_out(py, &self.0.center_of_mass())
    }

    /// The float32 `[3, 3]` inertia matrix about the origin for unit density; NaN for
    /// triangles, planes and half-spaces, zero for hulls built without `keep_triangles`.
    #[getter]
    fn inertia<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        mat_out(py, &self.0.inertia())
    }

    /// The float32 `[3, 3]` inertia matrix about the center of mass, NaN and zero as
    /// `inertia`.
    #[getter]
    fn central_inertia<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        mat_out(py, &self.0.central_inertia())
    }

    /// The float32 `[N, 3]` vertices of a convex shape, `None` for other kinds.
    #[getter]
    fn vertices<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let collision::Shape::Convex(c) = &self.0 else {
            return Ok(None);
        };
        let v: Vec<f32> = c.vertices().iter().flat_map(|p| [p.x, p.y, p.z]).collect();
        array::copy_out(py, &v, &[v.len() / 3, 3]).map(Some)
    }

    /// The int64 `[F, 3]` triangles of a convex shape, counter-clockwise seen from outside;
    /// `None` for other kinds and for hulls built without `keep_triangles`.
    #[getter]
    fn triangles<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let collision::Shape::Convex(c) = &self.0 else {
            return Ok(None);
        };
        let Some(t) = c.triangles() else {
            return Ok(None);
        };
        let t: Vec<i64> = t.iter().flatten().map(|&i| i64::from(i)).collect();
        array::copy_out(py, &t, &[t.len() / 3, 3]).map(Some)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Shape>()
}
