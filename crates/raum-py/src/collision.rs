//! Python bindings of `raum::collision`, re-exported by `raum.collision`.

use pyo3::prelude::*;
use raum::Transform;
use raum::collision::{self, Convex};
use raum::nalgebra::{Matrix3, Vector3};

use crate::registration::{Num, transforms};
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

/// The `[4, 4]` or `[N, 4, 4]` poses argument `name`, and whether it has the batch axis.
fn poses(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<(Vec<Transform>, bool)> {
    let batched = array::ndarray(obj)?.getattr("ndim")?.extract::<usize>()? == 3;
    Ok((transforms(Some(obj), name, true)?, batched))
}

/// The poses of both shapes and the leading output axes: `[N]` if either has a batch axis.
fn pose_pairs(
    pose_a: &Bound<'_, PyAny>,
    pose_b: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Transform>, Vec<Transform>, bool)> {
    let (a, batched_a) = poses(pose_a, "pose_a")?;
    let (b, batched_b) = poses(pose_b, "pose_b")?;
    Ok((a, b, batched_a || batched_b))
}

/// `(distance, points, normal)` between `shape_a` at `pose_a` and `shape_b` at `pose_b`, as
/// coal's `distance`: the signed distance in meters (negative when the shapes overlap, then
/// minus the penetration depth), the `[2, 3]` nearest points on `shape_a` and `shape_b`, and
/// the `[3]` unit normal from `shape_a` to `shape_b`, all float32 in the world frame and
/// precise to 1e-6 m. The poses are `[4, 4]` or `[N, 4, 4]` rigid transforms; `N` poses pair
/// with `N` poses or with one, and the results then gain a leading `N` axis. Pairs coal has a
/// closed form for use it, the others GJK and EPA. Overlaps without a finite penetration
/// depth (crossing planes or half-spaces) or one EPA can compute (a flat Minkowski difference,
/// as for a capsule across a triangle in its plane) raise `ValueError`. Runs in parallel
/// without the GIL.
#[pyfunction]
fn distance<'py>(
    py: Python<'py>,
    shape_a: &Shape,
    pose_a: &Bound<'py, PyAny>,
    shape_b: &Shape,
    pose_b: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (a, b, batched) = pose_pairs(pose_a, pose_b)?;
    let d = py
        .detach(|| collision::distance(&shape_a.0, &a, &shape_b.0, &b))
        .map_err(|e| py_err(&e))?;
    let n: &[usize] = if batched { &[d.len()] } else { &[] };
    let values: Vec<f32> = d.iter().map(|d| d.distance).collect();
    let points: Vec<f32> = d
        .iter()
        .flat_map(|d| d.points.iter().flat_map(|p| p.iter().copied()))
        .collect();
    let normals: Vec<f32> = d.iter().flat_map(|d| d.normal.iter().copied()).collect();
    Ok((
        array::copy_out(py, &values, n)?,
        array::copy_out(py, &points, &[n, &[2, 3]].concat())?,
        array::copy_out(py, &normals, &[n, &[3]].concat())?,
    ))
}

/// Whether `shape_a` at `pose_a` collides with `shape_b` at `pose_b`, as coal's `collide`: the
/// shapes collide when their distance is at most `security_margin` meters (negative to
/// require that much penetration). Poses pair as in `distance`; the result is a bool array of
/// shape `[]` or `[N]`. A negative margin where EPA finds no penetration depth raises
/// `ValueError`. Runs in parallel without the GIL.
#[pyfunction]
#[pyo3(signature = (shape_a, pose_a, shape_b, pose_b, *, security_margin = Num(0.0)))]
fn collide<'py>(
    py: Python<'py>,
    shape_a: &Shape,
    pose_a: &Bound<'py, PyAny>,
    shape_b: &Shape,
    pose_b: &Bound<'py, PyAny>,
    security_margin: Num<f32>,
) -> PyResult<Bound<'py, PyAny>> {
    let (a, b, batched) = pose_pairs(pose_a, pose_b)?;
    let hits = py
        .detach(|| collision::collide(&shape_a.0, &a, &shape_b.0, &b, security_margin.0))
        .map_err(|e| py_err(&e))?;
    let n: &[usize] = if batched { &[hits.len()] } else { &[] };
    // pyo3 buffers have no bool element; numpy bools are bytes holding 0 or 1.
    let bytes: Vec<u8> = hits.into_iter().map(u8::from).collect();
    array::copy_out(py, &bytes, n)?.call_method1("view", ("bool",))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Shape>()?;
    m.add_function(wrap_pyfunction!(distance, m)?)?;
    m.add_function(wrap_pyfunction!(collide, m)?)
}
