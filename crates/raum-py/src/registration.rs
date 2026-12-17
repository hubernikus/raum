//! Python bindings of `raum::registration`, re-exported by `raum.registration`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raum::nalgebra::Matrix4;
use raum::registration::{self, Kernel, Method, Optimizer, Registration, Settings, VoxelNeighbors};
use raum::{Transform, transform_from_matrix};

use crate::{PointCloud, array, py_err};

/// The result of `icp`: the transform mapping the source onto the target, with the statistics
/// of `small_gicp` and `Open3D`, all at the final transform.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct RegistrationResult(Registration);

/// A number argument under the rules of [`array::scalar`], as every binding takes numbers: a
/// bool raises `TypeError`, which pyo3 prefixes with the argument name.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Num<T>(pub(crate) T);

impl<'py, T: array::Dtype> FromPyObject<'_, 'py> for Num<T> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        array::scalar(&obj, "the number").map(Self)
    }
}

/// `v` as f32, raising `ValueError` when a finite `v` overflows float32.
#[expect(
    clippy::cast_possible_truncation,
    reason = "overflow is checked; the rest rounds as float32 storage does"
)]
pub(crate) fn f32_arg(Num(v): Num<f64>, name: &str) -> PyResult<f32> {
    let out = v as f32;
    if v.is_finite() && !out.is_finite() {
        return Err(PyValueError::new_err(format!("{name} overflows float32")));
    }
    Ok(out)
}

#[pymethods]
impl RegistrationResult {
    /// The float64 `[4, 4]` homogeneous transform, accumulated in float64.
    #[getter]
    fn transformation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let m = self.0.pose.to_homogeneous().transpose();
        array::copy_out(py, m.as_slice(), &[4, 4])
    }

    /// Whether a convergence criterion held before `max_iterations`.
    #[getter]
    fn converged(&self) -> bool {
        self.0.converged
    }

    /// The number of steps taken (`small_gicp`'s `iterations` plus one).
    #[getter]
    fn iterations(&self) -> usize {
        self.0.iterations
    }

    /// The number of source points with a correspondence.
    #[getter]
    fn num_inliers(&self) -> usize {
        self.0.inliers
    }

    /// `num_inliers` divided by the number of source points, as `Open3D`.
    #[getter]
    fn fitness(&self) -> f64 {
        self.0.fitness
    }

    /// The root mean square correspondence distance in metres, as `Open3D`.
    #[getter]
    fn inlier_rmse(&self) -> f64 {
        self.0.inlier_rmse
    }

    /// The robust loss at the final transform; without a kernel `small_gicp`'s `error`.
    #[getter]
    fn error(&self) -> f64 {
        self.0.error
    }

    /// The float64 `[6, 6]` information matrix `H`, rotation first, about the source origin,
    /// as `small_gicp`'s `H`.
    #[getter]
    fn information<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        array::copy_out(py, self.0.information.transpose().as_slice(), &[6, 6])
    }

    /// The ascending float64 eigenvalues of the rotation information with the translation
    /// free; one near zero relative to the others marks an unconstrained rotation.
    #[getter]
    fn rotation_eigenvalues<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        array::copy_out(py, self.0.rotation_eigenvalues.as_slice(), &[3])
    }

    /// The ascending float64 eigenvalues of the translation block of `H`; one near zero
    /// relative to the others marks a direction of free sliding.
    #[getter]
    fn translation_eigenvalues<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        array::copy_out(py, self.0.translation_eigenvalues.as_slice(), &[3])
    }

    /// The number of degenerate directions at the final transform under
    /// `degeneracy_threshold`; 0 when that is 0.
    #[getter]
    fn degenerate_directions(&self) -> usize {
        self.0.degenerate_directions
    }

    fn __repr__(&self) -> String {
        format!(
            "RegistrationResult(converged={}, iterations={}, fitness={}, inlier_rmse={})",
            if self.0.converged { "True" } else { "False" },
            self.0.iterations,
            self.0.fitness,
            self.0.inlier_rmse
        )
    }
}

/// The transforms of `init`: identity when `None`, else a `[4, 4]` matrix, or `[B, 4, 4]` when
/// `batched`.
fn transforms(init: Option<&Bound<'_, PyAny>>, batched: bool) -> PyResult<Vec<Transform>> {
    let Some(init) = init else {
        return Ok(vec![Transform::identity()]);
    };
    let (data, shape) = array::copy::<f64>(&array::cast::<f64>(&array::ndarray(init)?, "init")?)?;
    let ok = match shape[..] {
        [4, 4] => true,
        [_, 4, 4] => batched,
        _ => false,
    };
    if !ok {
        let want = if batched {
            "(4, 4) or (B, 4, 4)"
        } else {
            "(4, 4)"
        };
        return Err(PyValueError::new_err(format!(
            "expected init of shape {want}, got {shape:?}"
        )));
    }
    data.as_chunks::<16>()
        .0
        .iter()
        .map(|m| transform_from_matrix(&Matrix4::from_row_slice(m)).map_err(|e| py_err(&e)))
        .collect()
}

#[expect(
    clippy::too_many_arguments,
    reason = "the keyword arguments of icp, one per setting"
)]
fn settings(
    method: &str,
    max_correspondence_distance: Num<f64>,
    Num(max_iterations): Num<i64>,
    optimizer: &str,
    kernel: Option<&str>,
    Num(kernel_scale): Num<f64>,
    Num(rotation_epsilon): Num<f64>,
    Num(translation_epsilon): Num<f64>,
    Num(relative_fitness): Num<f64>,
    Num(relative_rmse): Num<f64>,
    voxel_size: Num<f64>,
    Num(voxel_neighbors): Num<i64>,
    Num(lambda_geometric): Num<f64>,
    Num(degeneracy_threshold): Num<f64>,
) -> PyResult<Settings> {
    let max_correspondence_distance =
        f32_arg(max_correspondence_distance, "max_correspondence_distance")?;
    let max_iterations = array::to_count(max_iterations, "max_iterations")?;
    let voxel_size = f32_arg(voxel_size, "voxel_size")?;
    let neighbors = match voxel_neighbors {
        1 => VoxelNeighbors::Center,
        7 => VoxelNeighbors::Faces,
        27 => VoxelNeighbors::Cube,
        n => {
            return Err(PyValueError::new_err(format!(
                "voxel_neighbors must be 1, 7 or 27, not {n}"
            )));
        }
    };
    let method = match method {
        "point_to_point" => Method::PointToPoint,
        "point_to_plane" => Method::PointToPlane,
        "gicp" => Method::Gicp,
        "vgicp" => Method::Vgicp {
            voxel_size,
            neighbors,
        },
        "symmetric" => Method::Symmetric,
        "colored" => Method::Colored { lambda_geometric },
        "normal_distributions" => Method::Ndt {
            voxel_size,
            neighbors,
        },
        m => {
            return Err(PyValueError::new_err(format!(
                "unknown method {m:?}; use point_to_point, point_to_plane, gicp, vgicp, \
                 symmetric, colored or normal_distributions"
            )));
        }
    };
    let optimizer = match optimizer {
        "gauss_newton" => Optimizer::GAUSS_NEWTON,
        "levenberg_marquardt" => Optimizer::LEVENBERG_MARQUARDT,
        "closed_form" => Optimizer::ClosedForm,
        o => {
            return Err(PyValueError::new_err(format!(
                "unknown optimizer {o:?}; use gauss_newton, levenberg_marquardt or closed_form"
            )));
        }
    };
    let kernel = match kernel {
        None => None,
        Some("huber") => Some(Kernel::Huber(kernel_scale)),
        Some("cauchy") => Some(Kernel::Cauchy(kernel_scale)),
        Some("geman_mcclure") => Some(Kernel::GemanMcClure(kernel_scale)),
        Some("tukey") => Some(Kernel::Tukey(kernel_scale)),
        Some("welsch") => Some(Kernel::Welsch(kernel_scale)),
        Some(k) => {
            return Err(PyValueError::new_err(format!(
                "unknown kernel {k:?}; use huber, cauchy, geman_mcclure, tukey or welsch"
            )));
        }
    };
    Ok(Settings {
        method,
        optimizer,
        kernel,
        max_correspondence_distance,
        max_iterations,
        rotation_eps: rotation_epsilon,
        translation_eps: translation_epsilon,
        relative_fitness,
        relative_rmse,
        degeneracy_threshold,
    })
}

/// A target cloud with the search structure of each of its clouds (k-d tree, color gradients
/// or voxel map) built once, for registering many sources to it with `icp` or `icp_batch`, as
/// `small_gicp`'s prebuilt `KdTree` and `GaussianVoxelMap`. Copies `target`. Settings that
/// need the same structure share it: one serves `point_to_point`, `point_to_plane`, `gicp`
/// and `symmetric`; `colored` needs the same `max_correspondence_distance`, `vgicp` and
/// `normal_distributions` the same method, `voxel_size` and `voxel_neighbors`; `icp` raises
/// `ValueError` for others. Builds without the GIL.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct IcpTarget(registration::IcpTarget);

#[pymethods]
impl IcpTarget {
    #[new]
    #[pyo3(signature = (
        target, *, method = "point_to_point", max_correspondence_distance = Num(1.0),
        voxel_size = Num(1.0), voxel_neighbors = Num(1)
    ))]
    fn new(
        py: Python<'_>,
        target: &PointCloud,
        method: &str,
        max_correspondence_distance: Num<f64>,
        voxel_size: Num<f64>,
        voxel_neighbors: Num<i64>,
    ) -> PyResult<Self> {
        let s = settings(
            method,
            max_correspondence_distance,
            Num(0),
            "gauss_newton",
            None,
            Num(1.0),
            Num(0.0),
            Num(0.0),
            Num(0.0),
            Num(0.0),
            voxel_size,
            voxel_neighbors,
            Num(0.968),
            Num(0.0),
        )?;
        let target = &target.0;
        py.detach(|| registration::IcpTarget::new(target, &s))
            .map(Self)
            .map_err(|e| py_err(&e))
    }
}

/// The target argument of `icp` and `icp_batch`.
#[derive(FromPyObject)]
enum Target<'py> {
    #[pyo3(annotation = "PointCloud")]
    Cloud(PyRef<'py, PointCloud>),
    #[pyo3(annotation = "IcpTarget")]
    Prepared(PyRef<'py, IcpTarget>),
}

impl Target<'_> {
    fn cloud(&self) -> &raum::PointCloud {
        match self {
            Self::Cloud(c) => &c.0,
            Self::Prepared(t) => t.0.cloud(),
        }
    }
}

fn run(
    py: Python<'_>,
    source: &PointCloud,
    target: Target<'_>,
    init: &[Transform],
    settings: &Settings,
) -> PyResult<Vec<Registration>> {
    let source = &source.0;
    match target {
        Target::Cloud(t) => {
            let t = &t.0;
            py.detach(|| registration::icp(source, t, init, settings))
        }
        Target::Prepared(t) => {
            let t = &t.0;
            py.detach(|| registration::icp_to(source, t, init, settings))
        }
    }
    .map_err(|e| py_err(&e))
}

fn single(cloud: &raum::PointCloud, name: &str) -> PyResult<()> {
    if cloud.batch_size() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} is a batch of {} clouds; use icp_batch",
            cloud.batch_size()
        )));
    }
    Ok(())
}

/// Registers `source` to `target`: the result's `transformation` maps the source onto the
/// target, starting from the `[4, 4]` `init` (identity by default). `target` is a cloud or an
/// `IcpTarget` prepared from one, which skips rebuilding its search structure.
///
/// `method` is `point_to_point`, `point_to_plane` (needs target normals), `gicp` or `vgicp`
/// (need covariances of both clouds, e.g. from `preprocess_points` or
/// `estimate_covariances(knn=..., plane_epsilon=1e-3)`), `symmetric` (Rusinkiewicz's symmetric
/// ICP, needs normals of both clouds), `colored` (Park et al.'s colored ICP as `Open3D`, needs
/// target normals and colors of both clouds; the geometric term weighs `lambda_geometric`, the
/// photometric one the rest) or `normal_distributions` (NDT, the normal distributions
/// transform against the Gaussians of the target points per voxel); `vgicp` and
/// `normal_distributions` search the voxel map of side `voxel_size` meters in the 1, 7 or 27
/// `voxel_neighbors`. Correspondences lie within
/// `max_correspondence_distance` metres, inclusive. `optimizer` is `gauss_newton`,
/// `levenberg_marquardt` (`small_gicp`'s default) or `closed_form` (point-to-point only, as
/// `Open3D`). `kernel` is `huber`, `cauchy`, `geman_mcclure`, `tukey` or `welsch` with scale
/// `kernel_scale` in the units of the residual distance. The loop stops after
/// `max_iterations` steps, when a step rotates by at most `rotation_epsilon` radians and
/// translates by at most `translation_epsilon` metres (`small_gicp`), or when fitness and
/// RMSE change by less than `relative_fitness` and `relative_rmse` (`Open3D`); 0 in either
/// threshold of a criterion turns that criterion off. With `degeneracy_threshold` in (0, 1),
/// directions of the information matrix (rotations scaled to point motions) whose eigenvalue is
/// at most that fraction of the largest are degenerate: steps do not move along them and the
/// result's `degenerate_directions` counts them. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (
    source, target, *, max_correspondence_distance, method = "point_to_point", init = None,
    max_iterations = Num(30), optimizer = "gauss_newton", kernel = None,
    kernel_scale = Num(1.0), rotation_epsilon = Num(0.1_f64.to_radians()),
    translation_epsilon = Num(1e-3), relative_fitness = Num(1e-6), relative_rmse = Num(1e-6),
    voxel_size = Num(1.0), voxel_neighbors = Num(1), lambda_geometric = Num(0.968),
    degeneracy_threshold = Num(0.0)
))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword arguments, one per setting"
)]
fn icp(
    py: Python<'_>,
    source: &PointCloud,
    target: Target<'_>,
    max_correspondence_distance: Num<f64>,
    method: &str,
    init: Option<&Bound<'_, PyAny>>,
    max_iterations: Num<i64>,
    optimizer: &str,
    kernel: Option<&str>,
    kernel_scale: Num<f64>,
    rotation_epsilon: Num<f64>,
    translation_epsilon: Num<f64>,
    relative_fitness: Num<f64>,
    relative_rmse: Num<f64>,
    voxel_size: Num<f64>,
    voxel_neighbors: Num<i64>,
    lambda_geometric: Num<f64>,
    degeneracy_threshold: Num<f64>,
) -> PyResult<RegistrationResult> {
    single(&source.0, "source")?;
    single(target.cloud(), "target")?;
    let s = settings(
        method,
        max_correspondence_distance,
        max_iterations,
        optimizer,
        kernel,
        kernel_scale,
        rotation_epsilon,
        translation_epsilon,
        relative_fitness,
        relative_rmse,
        voxel_size,
        voxel_neighbors,
        lambda_geometric,
        degeneracy_threshold,
    )?;
    let init = transforms(init, false)?;
    let mut out = run(py, source, target, &init, &s)?;
    Ok(RegistrationResult(out.remove(0)))
}

/// `icp` for batches: cloud `b` of `source` registers to cloud `b` of `target`, in parallel,
/// starting from `init[b]` of a `[B, 4, 4]` init or from one `[4, 4]` init for all; one
/// result per cloud. Raises `ValueError` when the batch sizes differ.
#[pyfunction]
#[pyo3(signature = (
    source, target, *, max_correspondence_distance, method = "point_to_point", init = None,
    max_iterations = Num(30), optimizer = "gauss_newton", kernel = None,
    kernel_scale = Num(1.0), rotation_epsilon = Num(0.1_f64.to_radians()),
    translation_epsilon = Num(1e-3), relative_fitness = Num(1e-6), relative_rmse = Num(1e-6),
    voxel_size = Num(1.0), voxel_neighbors = Num(1), lambda_geometric = Num(0.968),
    degeneracy_threshold = Num(0.0)
))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword arguments, one per setting"
)]
fn icp_batch(
    py: Python<'_>,
    source: &PointCloud,
    target: Target<'_>,
    max_correspondence_distance: Num<f64>,
    method: &str,
    init: Option<&Bound<'_, PyAny>>,
    max_iterations: Num<i64>,
    optimizer: &str,
    kernel: Option<&str>,
    kernel_scale: Num<f64>,
    rotation_epsilon: Num<f64>,
    translation_epsilon: Num<f64>,
    relative_fitness: Num<f64>,
    relative_rmse: Num<f64>,
    voxel_size: Num<f64>,
    voxel_neighbors: Num<i64>,
    lambda_geometric: Num<f64>,
    degeneracy_threshold: Num<f64>,
) -> PyResult<Vec<RegistrationResult>> {
    let s = settings(
        method,
        max_correspondence_distance,
        max_iterations,
        optimizer,
        kernel,
        kernel_scale,
        rotation_epsilon,
        translation_epsilon,
        relative_fitness,
        relative_rmse,
        voxel_size,
        voxel_neighbors,
        lambda_geometric,
        degeneracy_threshold,
    )?;
    let init = transforms(init, true)?;
    Ok(run(py, source, target, &init, &s)?
        .into_iter()
        .map(RegistrationResult)
        .collect())
}

/// `(fitness, inlier_rmse)` of the `[4, 4]` `transformation` (identity by default) applied to
/// `source`, with correspondences within `max_correspondence_distance` metres, inclusive, as
/// `Open3D`'s `evaluate_registration`. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (source, target, max_correspondence_distance, transformation = None))]
fn evaluate_registration(
    py: Python<'_>,
    source: &PointCloud,
    target: &PointCloud,
    max_correspondence_distance: Num<f64>,
    transformation: Option<&Bound<'_, PyAny>>,
) -> PyResult<(f64, f64)> {
    let max_dist = f32_arg(max_correspondence_distance, "max_correspondence_distance")?;
    single(&source.0, "source")?;
    single(&target.0, "target")?;
    let tf = transforms(transformation, false)?;
    let (source, target) = (&source.0, &target.0);
    let e = py
        .detach(|| registration::evaluate(source, target, &tf, max_dist))
        .map_err(|e| py_err(&e))?;
    Ok((e[0].fitness, e[0].inlier_rmse))
}

/// `small_gicp`'s `preprocess_points`: a new cloud downsampled to one point per voxel of side
/// `voxel_size` metres, with normals and plane-regularised covariances (epsilon 1e-3) from the
/// `knn` nearest neighbours, ready for every `icp` method. Takes a `PointCloud` or `[N, 3]`
/// positions. Runs without the GIL.
#[pyfunction]
#[pyo3(signature = (cloud, voxel_size, *, knn = Num(10)))]
fn preprocess_points(
    py: Python<'_>,
    cloud: &Bound<'_, PyAny>,
    voxel_size: Num<f64>,
    knn: Num<i64>,
) -> PyResult<PointCloud> {
    let (voxel_size, knn) = (
        f32_arg(voxel_size, "voxel_size")?,
        array::to_count(knn.0, "knn")?,
    );
    let out = if let Ok(c) = cloud.cast::<PointCloud>() {
        let c = &c.try_borrow()?.0;
        py.detach(|| registration::preprocess(c, voxel_size, knn))
    } else {
        let data = array::read::<f32>(cloud, "cloud", &[None, Some(3)])?;
        let c = raum::PointCloud::new(data).map_err(|e| py_err(&e))?;
        py.detach(|| registration::preprocess(&c, voxel_size, knn))
    };
    out.map(PointCloud).map_err(|e| py_err(&e))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RegistrationResult>()?;
    m.add_class::<IcpTarget>()?;
    m.add_function(wrap_pyfunction!(icp, m)?)?;
    m.add_function(wrap_pyfunction!(icp_batch, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_registration, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess_points, m)?)
}
