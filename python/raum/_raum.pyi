# Type stubs of the native module built from crates/raum-py.

from collections.abc import Sequence
from os import PathLike
from typing import Literal, Protocol, final, type_check_only

import numpy as np
from numpy.typing import ArrayLike, NDArray

# A tensor exported through DLPack, such as a torch or jax CPU tensor.
@type_check_only
class _SupportsDLPack(Protocol):
    def __dlpack__(self, *, stream: None = None) -> object: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...

# Every array argument is copied; see the raum module docstring.
type _Array = ArrayLike | _SupportsDLPack

@final
class PointCloud:
    def __init__(
        self,
        positions: _Array,
        *,
        normals: _Array | None = None,
        colors: _Array | None = None,
        covariances: _Array | None = None,
        labels: _Array | None = None,
    ) -> None: ...
    @staticmethod
    def batched(positions: _Array, offsets: _Array) -> PointCloud: ...
    @staticmethod
    def from_clouds(clouds: Sequence[PointCloud]) -> PointCloud: ...
    def __len__(self) -> int: ...
    @property
    def batch_size(self) -> int: ...
    @property
    def offsets(self) -> NDArray[np.int64]: ...
    @property
    def positions(self) -> NDArray[np.float32]: ...
    @property
    def normals(self) -> NDArray[np.float32] | None: ...
    @normals.setter
    def normals(self, value: _Array) -> None: ...
    @property
    def colors(self) -> NDArray[np.float32] | None: ...
    @colors.setter
    def colors(self, value: _Array) -> None: ...
    @property
    def covariances(self) -> NDArray[np.float32] | None: ...
    @covariances.setter
    def covariances(self, value: _Array) -> None: ...
    @property
    def labels(self) -> NDArray[np.int32] | None: ...
    @labels.setter
    def labels(self, value: _Array) -> None: ...
    def attribute(self, name: str) -> NDArray[np.float32] | NDArray[np.int32]: ...
    def set_attribute(self, name: str, array: _Array) -> None: ...
    @property
    def attributes(self) -> dict[str, NDArray[np.float32] | NDArray[np.int32]]: ...
    def transform(self, matrix: _Array) -> None: ...
    # The feature methods change the cloud in place, as Open3D does.
    def estimate_normals(self, *, knn: int | None = None, radius: float | None = None) -> None: ...
    def estimate_covariances(
        self,
        *,
        knn: int | None = None,
        radius: float | None = None,
        plane_epsilon: float | None = None,
    ) -> None: ...
    def orient_normals_towards_camera_location(self, location: _Array) -> None: ...
    def orient_normals_to_align_with_direction(self, direction: _Array) -> None: ...
    # Semantics differ from Open3D's; see the method docstring.
    def orient_normals_consistent_tangent_plane(self, k: int) -> None: ...

@final
class KdTree:
    def __init__(self, points: PointCloud | _Array) -> None: ...
    def __len__(self) -> int: ...
    def knn(
        self, queries: PointCloud | _Array, k: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]: ...
    def radius(
        self, queries: PointCloud | _Array, r: float
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]: ...
    def hybrid(
        self, queries: PointCloud | _Array, r: float, k: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]: ...

@final
class RegistrationResult:
    @property
    def transformation(self) -> NDArray[np.float64]: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def num_inliers(self) -> int: ...
    @property
    def fitness(self) -> float: ...
    @property
    def inlier_rmse(self) -> float: ...
    @property
    def error(self) -> float: ...
    @property
    def information(self) -> NDArray[np.float64]: ...
    @property
    def rotation_eigenvalues(self) -> NDArray[np.float64]: ...
    @property
    def translation_eigenvalues(self) -> NDArray[np.float64]: ...
    @property
    def degenerate_directions(self) -> int: ...

type _Method = Literal[
    "point_to_point",
    "point_to_plane",
    "gicp",
    "vgicp",
    "symmetric",
    "colored",
    "normal_distributions",
]
type _Optimizer = Literal["gauss_newton", "levenberg_marquardt", "closed_form"]
type _Kernel = Literal["huber", "cauchy", "geman_mcclure", "tukey", "welsch"]

def icp(
    source: PointCloud,
    target: PointCloud,
    *,
    max_correspondence_distance: float,
    method: _Method = "point_to_point",
    init: _Array | None = None,
    max_iterations: int = 30,
    optimizer: _Optimizer = "gauss_newton",
    kernel: _Kernel | None = None,
    kernel_scale: float = 1.0,
    rotation_epsilon: float = ...,
    translation_epsilon: float = 1e-3,
    relative_fitness: float = 1e-6,
    relative_rmse: float = 1e-6,
    voxel_size: float = 1.0,
    voxel_neighbors: Literal[1, 7, 27] = 1,
    lambda_geometric: float = 0.968,
    degeneracy_threshold: float = 0.0,
) -> RegistrationResult: ...
def icp_batch(
    source: PointCloud,
    target: PointCloud,
    *,
    max_correspondence_distance: float,
    method: _Method = "point_to_point",
    init: _Array | None = None,
    max_iterations: int = 30,
    optimizer: _Optimizer = "gauss_newton",
    kernel: _Kernel | None = None,
    kernel_scale: float = 1.0,
    rotation_epsilon: float = ...,
    translation_epsilon: float = 1e-3,
    relative_fitness: float = 1e-6,
    relative_rmse: float = 1e-6,
    voxel_size: float = 1.0,
    voxel_neighbors: Literal[1, 7, 27] = 1,
    lambda_geometric: float = 0.968,
    degeneracy_threshold: float = 0.0,
) -> list[RegistrationResult]: ...
def evaluate_registration(
    source: PointCloud,
    target: PointCloud,
    max_correspondence_distance: float,
    transformation: _Array | None = None,
) -> tuple[float, float]: ...
def preprocess_points(
    cloud: PointCloud | _Array, voxel_size: float, *, knn: int = 10
) -> PointCloud: ...
def read(path: str | PathLike[str], *, origin: _Array | None = None) -> PointCloud: ...

# Keyword-only, so shadowing the builtin is harmless; the name matches the docs.
def write(
    path: str | PathLike[str],
    cloud: PointCloud,
    *,
    ascii: bool = False,  # noqa: A002
    origin: _Array | None = None,
) -> None: ...

# Filters, exposed as raum.filter; each returns the new cloud and int64 source indices.
def voxel_downsample(
    cloud: PointCloud, voxel_size: float
) -> tuple[PointCloud, NDArray[np.int64], NDArray[np.int64]]: ...
def remove_statistical_outliers(
    cloud: PointCloud, k: int, std_ratio: float
) -> tuple[PointCloud, NDArray[np.int64]]: ...
def remove_radius_outliers(
    cloud: PointCloud, min_points: int, radius: float
) -> tuple[PointCloud, NDArray[np.int64]]: ...
def crop_box(
    cloud: PointCloud, min_bound: _Array, max_bound: _Array
) -> tuple[PointCloud, NDArray[np.int64]]: ...
def crop_oriented_box(
    cloud: PointCloud, pose: _Array, extents: _Array
) -> tuple[PointCloud, NDArray[np.int64]]: ...

# FPFH, exposed as raum.features.
def compute_fpfh_feature(
    cloud: PointCloud, *, knn: int | None = None, radius: float | None = None
) -> NDArray[np.float32]: ...
def compute_faster_pfh_feature(
    cloud: PointCloud, *, normal_radius: float, fpfh_radius: float, max_linearity: float = 1.0
) -> tuple[NDArray[np.int64], NDArray[np.float32]]: ...
def match_features(
    source: _Array, target: _Array, *, mutual: bool = True, max_ratio: float | None = None
) -> NDArray[np.int64]: ...
def compute_iss_keypoints(
    cloud: PointCloud,
    *,
    salient_radius: float | None = None,
    non_max_radius: float | None = None,
    gamma_21: float = 0.975,
    gamma_32: float = 0.975,
    min_neighbors: int = 5,
) -> NDArray[np.int64]: ...
def compute_harris_keypoints(
    cloud: PointCloud,
    *,
    radius: float,
    threshold: float = 0.0,
    response: Literal["harris", "noble", "lowe", "tomasi", "curvature"] = "harris",
) -> NDArray[np.int64]: ...
def compute_shot_feature(
    cloud: PointCloud,
    *,
    radius: float,
    lrf_radius: float | None = None,
    indices: _Array | None = None,
) -> NDArray[np.float32]: ...

# Region segmentation, exposed as raum.segment; each returns [N] int32 labels, -1 unassigned.
def euclidean_clusters(
    cloud: PointCloud, tolerance: float, *, min_size: int = 1, max_size: int | None = None
) -> NDArray[np.int32]: ...
def region_growing(
    cloud: PointCloud,
    *,
    k: int = 30,
    angle_deg: float = 30.0,
    curvature_threshold: float | None = 0.05,
    residual_threshold: float | None = None,
    smooth_mode: bool = True,
    min_size: int = 1,
    max_size: int | None = None,
) -> NDArray[np.int32]: ...

# Pose graphs and multi-scan registration, exposed as raum.pipelines.
@final
class PoseGraph:
    def __init__(
        self,
        nodes: _Array,
        edges: _Array | None = None,
        transformations: _Array | None = None,
        information: _Array | None = None,
        uncertain: Sequence[bool] | None = None,
        confidence: _Array | None = None,
    ) -> None: ...
    @property
    def nodes(self) -> NDArray[np.float64]: ...
    @property
    def edges(self) -> NDArray[np.int64]: ...
    @property
    def transformations(self) -> NDArray[np.float64]: ...
    @property
    def information(self) -> NDArray[np.float64]: ...
    @property
    def uncertain(self) -> NDArray[np.bool_]: ...
    @property
    def confidence(self) -> NDArray[np.float64]: ...

def global_optimization(
    pose_graph: PoseGraph,
    *,
    max_correspondence_distance: float = 0.075,
    edge_prune_threshold: float = 0.25,
    preference_loop_closure: float = 1.0,
    reference_node: int | None = None,
    max_iterations: int = 100,
    max_iterations_lm: int = 20,
) -> PoseGraph: ...
def get_information_matrix(
    source: PointCloud,
    target: PointCloud,
    max_correspondence_distance: float,
    transformation: _Array | None = None,
) -> NDArray[np.float64]: ...
def multiway_registration(
    scans: Sequence[PointCloud],
    *,
    max_correspondence_distance: float,
    coarse_distance: float | None = None,
    method: Literal["point_to_plane", "point_to_point", "gicp"] = "point_to_plane",
    init: _Array | None = None,
    max_iterations: int = 30,
    edge_prune_threshold: float = 0.25,
    preference_loop_closure: float = 1.0,
    reference_node: int | None = 0,
) -> PoseGraph: ...

# Supervoxels, exposed as raum.segment.
class SupervoxelGraph:
    def __len__(self) -> int: ...
    @property
    def labels(self) -> NDArray[np.int32]: ...
    @property
    def offsets(self) -> NDArray[np.int64]: ...
    @property
    def centroids(self) -> NDArray[np.float32]: ...
    @property
    def normals(self) -> NDArray[np.float32]: ...
    @property
    def edges(self) -> NDArray[np.int64]: ...

def supervoxels(
    cloud: PointCloud,
    voxel_size: float,
    seed_size: float,
    *,
    spatial_importance: float = 0.4,
    normal_importance: float = 1.0,
    color_importance: float = 0.1,
) -> SupervoxelGraph: ...
