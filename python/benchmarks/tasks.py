"""The benchmark tasks: raum against the reference libraries, one decorated setup per library.

Each setup runs untimed and returns the call to time. Inputs are converted to each library's
own types during setup, so only the operation itself is timed.
"""

import functools
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from benchmarks.data import Data, voxel_centroids
from benchmarks.harness import Solve, Timed, need, registration, task

KNN_FEATURES = 20
OUTLIER_STD = 2.0
# Smallest eigenvalue of generalized ICP's plane model (eigenvalues epsilon, 1, 1); the default
# of small_gicp and Open3D.
GICP_EPSILON = 1e-3


def raum_module() -> Any:  # noqa: ANN401 -- matches need()
    """Import raum."""
    return need("raum")


def o3d_cloud(points: NDArray[np.float32]) -> Any:  # noqa: ANN401 -- Open3D is untyped
    """Make a legacy Open3D cloud of `points`."""
    o3d = need("open3d")
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))


def radius_m(d: Data) -> float:
    """Return the median distance to the 30th nearest neighbour of 1000 sampled points."""
    spatial = need("scipy.spatial")
    sample = np.random.default_rng(0).choice(len(d.points), min(1000, len(d.points)), replace=False)
    dist, _ = spatial.cKDTree(d.points).query(d.points[sample], 30)
    return float(np.median(dist[:, -1]))


kdtree_build = task("kdtree_build")


@kdtree_build.impl("raum")
def _build_raum(d: Data, _threads: int) -> Timed:
    raum = raum_module()
    return Timed(lambda: raum.KdTree(d.points))


@kdtree_build.impl("scipy")
def _build_scipy(d: Data, _threads: int) -> Timed:
    spatial = need("scipy.spatial")
    return Timed(lambda: spatial.cKDTree(d.points))


@kdtree_build.impl("open3d")
def _build_o3d(d: Data, _threads: int) -> Timed:
    o3d = need("open3d")
    pts = o3d.core.Tensor(d.points)
    return Timed(lambda: o3d.core.nns.NearestNeighborSearch(pts).knn_index())


@kdtree_build.impl("small_gicp")
def _build_small_gicp(d: Data, threads: int) -> Timed:
    sg = need("small_gicp")
    pc = sg.PointCloud(d.points.astype(np.float64))
    return Timed(lambda: sg.KdTree(pc, num_threads=threads))


def knn_task(k: int) -> None:
    """Register the k-nearest-neighbour search of every point of the cloud."""
    t = task(f"knn{k}")

    @t.impl("raum")
    def _(d: Data, _threads: int) -> Timed:
        tree = raum_module().KdTree(d.points)
        return Timed(lambda: tree.knn(d.points, k))

    @t.impl("scipy")
    def _(d: Data, threads: int) -> Timed:
        tree = need("scipy.spatial").cKDTree(d.points)
        return Timed(lambda: tree.query(d.points, k, workers=threads))

    @t.impl("open3d")
    def _(d: Data, _threads: int) -> Timed:
        o3d = need("open3d")
        pts = o3d.core.Tensor(d.points)
        nns = o3d.core.nns.NearestNeighborSearch(pts)
        nns.knn_index()
        return Timed(lambda: nns.knn_search(pts, k))

    @t.impl("small_gicp")
    def _(d: Data, threads: int) -> Timed:
        sg = need("small_gicp")
        pts = d.points.astype(np.float64)
        tree = sg.KdTree(sg.PointCloud(pts), num_threads=threads)
        return Timed(lambda: tree.batch_knn_search(pts, k, num_threads=threads))


knn_task(1)
knn_task(10)


radius = task("radius")


@radius.impl("raum")
def _radius_raum(d: Data, _threads: int) -> Timed:
    r, tree = radius_m(d), raum_module().KdTree(d.points)
    return Timed(lambda: tree.radius(d.points, r))


@radius.impl("scipy")
def _radius_scipy(d: Data, threads: int) -> Timed:
    r, tree = radius_m(d), need("scipy.spatial").cKDTree(d.points)
    return Timed(lambda: tree.query_ball_point(d.points, r, workers=threads, return_sorted=True))


@radius.impl("open3d")
def _radius_o3d(d: Data, _threads: int) -> Timed:
    o3d, r = need("open3d"), radius_m(d)
    pts = o3d.core.Tensor(d.points)
    nns = o3d.core.nns.NearestNeighborSearch(pts)
    nns.fixed_radius_index(r)
    return Timed(lambda: nns.fixed_radius_search(pts, r, sort=True))


normals = task("normals")


@normals.impl("raum")
def _normals_raum(d: Data, _threads: int) -> Timed:
    cloud = raum_module().PointCloud(d.points)
    return Timed(lambda: cloud.estimate_normals(knn=KNN_FEATURES))


@normals.impl("open3d")
def _normals_o3d(d: Data, _threads: int) -> Timed:
    o3d = need("open3d")
    cloud = o3d_cloud(d.points)
    param = o3d.geometry.KDTreeSearchParamKNN(KNN_FEATURES)

    def reset() -> None:
        # With normals present, Open3D also orients the new ones towards them.
        cloud.normals = o3d.utility.Vector3dVector()

    return Timed(lambda: cloud.estimate_normals(param), reset)


@normals.impl("small_gicp")
def _normals_small_gicp(d: Data, threads: int) -> Timed:
    sg = need("small_gicp")
    pc = sg.PointCloud(d.points.astype(np.float64))

    # raum and Open3D search their own tree, so small_gicp's build is timed too.
    def run() -> None:
        tree = sg.KdTree(pc, num_threads=threads)
        sg.estimate_normals(pc, tree, num_neighbors=KNN_FEATURES, num_threads=threads)

    return Timed(run)


covariances = task("covariances")


@covariances.impl("raum")
def _cov_raum(d: Data, _threads: int) -> Timed:
    cloud = raum_module().PointCloud(d.points)
    return Timed(lambda: cloud.estimate_covariances(knn=KNN_FEATURES))


@covariances.impl("open3d")
def _cov_o3d(d: Data, _threads: int) -> Timed:
    o3d = need("open3d")
    cloud = o3d_cloud(d.points)
    param = o3d.geometry.KDTreeSearchParamKNN(KNN_FEATURES)
    return Timed(lambda: cloud.estimate_covariances(param))


# small_gicp regularises every covariance to the plane model.
covariances_gicp = task("covariances_gicp")


@covariances_gicp.impl("raum")
def _cov_gicp_raum(d: Data, _threads: int) -> Timed:
    cloud = raum_module().PointCloud(d.points)
    return Timed(lambda: cloud.estimate_covariances(knn=KNN_FEATURES, plane_epsilon=GICP_EPSILON))


@covariances_gicp.impl("small_gicp")
def _cov_gicp_small_gicp(d: Data, threads: int) -> Timed:
    sg = need("small_gicp")
    pc = sg.PointCloud(d.points.astype(np.float64))

    def run() -> None:
        tree = sg.KdTree(pc, num_threads=threads)
        sg.estimate_covariances(pc, tree, num_neighbors=KNN_FEATURES, num_threads=threads)

    return Timed(run)


def count(result: Any, _d: Data) -> dict[str, float]:  # noqa: ANN401 -- any library's cloud
    """Count the points a filter kept, to show that every library did the same work."""
    if isinstance(result, tuple):
        result = result[0]
    if callable(getattr(result, "size", None)):  # small_gicp
        n = result.size()
    elif hasattr(result, "points"):  # Open3D
        n = len(result.points)
    else:
        n = len(result)
    return {"points_out": float(n)}


voxel = task("voxel_downsample", metrics=count)


@voxel.impl("raum")
def _voxel_raum(d: Data, _threads: int) -> Timed:
    raum = raum_module()
    cloud = raum.PointCloud(d.points)
    return Timed(lambda: raum.filter.voxel_downsample(cloud, d.voxel_m))


@voxel.impl("open3d")
def _voxel_o3d(d: Data, _threads: int) -> Timed:
    cloud = o3d_cloud(d.points)
    return Timed(lambda: cloud.voxel_down_sample(d.voxel_m))


@voxel.impl("small_gicp")
def _voxel_small_gicp(d: Data, threads: int) -> Timed:
    sg = need("small_gicp")
    pc = sg.PointCloud(d.points.astype(np.float64))
    return Timed(lambda: sg.voxelgrid_sampling(pc, d.voxel_m, num_threads=threads))


outliers = task("statistical_outliers", metrics=count)


@outliers.impl("raum")
def _outliers_raum(d: Data, _threads: int) -> Timed:
    raum = raum_module()
    cloud = raum.PointCloud(d.points)
    return Timed(lambda: raum.filter.remove_statistical_outliers(cloud, KNN_FEATURES, OUTLIER_STD))


@outliers.impl("open3d")
def _outliers_o3d(d: Data, _threads: int) -> Timed:
    cloud = o3d_cloud(d.points)
    return Timed(lambda: cloud.remove_statistical_outlier(KNN_FEATURES, OUTLIER_STD))


@functools.cache
def _scratch() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="raum-bench-")


def scratch() -> Path:
    """Return a directory of this process, removed when it exits.

    Per process, so parallel runs (other worktrees, the tests) never share the files.
    """
    return Path(_scratch().name)


def io_tasks(ext: str) -> None:
    """Register reading and writing a cloud of positions in binary `ext` format.

    Both libraries read the same file, written by raum as float32. Each writes its own file,
    whose size is reported.
    """
    read, write = task(f"{ext}_read"), task(f"{ext}_write")

    def out() -> Path:
        return scratch() / f"cloud.{ext}"

    def source(d: Data) -> Path:
        raum = raum_module()
        path = scratch() / f"source.{ext}"
        raum.io.write(path, raum.PointCloud(d.points))
        return path

    @read.impl("raum")
    def _(d: Data, _threads: int) -> Timed:
        path, raum = source(d), raum_module()
        return Timed(lambda: raum.io.read(path))

    @read.impl("open3d")
    def _(d: Data, _threads: int) -> Timed:
        path, o3d = source(d), need("open3d")
        return Timed(lambda: o3d.io.read_point_cloud(path))

    # Libraries choose different field types, so the file size shows what was written.
    def written(_result: object, _d: Data) -> dict[str, float]:
        return {"file_mb": out().stat().st_size / 2**20}

    write.metrics = written

    @write.impl("raum")
    def _(d: Data, _threads: int) -> Timed:
        raum = raum_module()
        cloud, path = raum.PointCloud(d.points), out()
        return Timed(lambda: raum.io.write(path, cloud))

    @write.impl("open3d")
    def _(d: Data, _threads: int) -> Timed:
        o3d, cloud, path = need("open3d"), o3d_cloud(d.points), out()
        return Timed(lambda: o3d.io.write_point_cloud(path, cloud))


io_tasks("ply")
io_tasks("pcd")


# Registration. Every library gets the same voxel centroids of the pair (setup) and runs only
# the alignment from each initial guess (timed); trees, normals and covariances are built in
# setup, as the feature tasks time them. Convergence criteria are each library's defaults.
MAX_ITERATIONS = 30
CORRESPONDENCE_VOXELS = 4.0


def downsampled(d: Data) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Return the source and target voxel centroids and the correspondence distance."""
    if d.target is None:
        msg = f"{d.name} is not a registration pair"
        raise ValueError(msg)
    source, target = (
        voxel_centroids(p, d.voxel_m).astype(np.float64) for p in (d.points, d.target)
    )
    return source, target, CORRESPONDENCE_VOXELS * d.voxel_m


def small_gicp_solver(kind: str) -> Any:  # noqa: ANN401 -- returns a decorated-setup factory
    """Make a setup running small_gicp's `kind` registration."""

    def setup(d: Data, threads: int) -> Solve:
        sg = need("small_gicp")
        source, target, corr = downsampled(d)
        src, tgt = sg.PointCloud(source), sg.PointCloud(target)
        tree = sg.KdTree(tgt, num_threads=threads)
        for pc, t in ((src, sg.KdTree(src, num_threads=threads)), (tgt, tree)):
            sg.estimate_normals_covariances(pc, t, num_neighbors=KNN_FEATURES, num_threads=threads)
        if kind == "VGICP":
            voxels = sg.GaussianVoxelMap(corr)
            voxels.insert(tgt)
            target_args, options = (voxels, src), {}
        else:
            target_args, options = (tgt, src, tree), {"registration_type": kind}

        def solve(init: NDArray[np.float64]) -> NDArray[np.float64]:
            r = sg.align(
                *target_args,
                init_T_target_source=init,
                max_correspondence_distance=corr,
                num_threads=threads,
                max_iterations=MAX_ITERATIONS,
                **options,
            )
            return np.asarray(r.T_target_source)

        return solve

    return setup


def open3d_solver(kind: str) -> Any:  # noqa: ANN401 -- returns a decorated-setup factory
    """Make a setup running Open3D's `kind` registration (point, plane or gicp)."""

    def setup(d: Data, _threads: int) -> Solve:
        o3d = need("open3d")
        reg = o3d.pipelines.registration
        source, target, corr = downsampled(d)
        src, tgt = o3d_cloud(source.astype(np.float32)), o3d_cloud(target.astype(np.float32))
        param = o3d.geometry.KDTreeSearchParamKNN(KNN_FEATURES)
        criteria = reg.ICPConvergenceCriteria(max_iteration=MAX_ITERATIONS)
        if kind == "gicp":
            # Open3D uses given covariances as they are and builds the plane model only from
            # normals, inside the timed call; build it here, as small_gicp's setup does.
            for c in (src, tgt):
                c.estimate_normals(param)
                n = np.asarray(c.normals)
                nnt = n[:, :, None] * n[:, None, :]
                c.covariances = o3d.utility.Matrix3dVector(np.eye(3) - (1 - GICP_EPSILON) * nnt)
            estimation, run = (
                reg.TransformationEstimationForGeneralizedICP(),
                reg.registration_generalized_icp,
            )
        else:
            tgt.estimate_normals(param)
            estimation = (
                reg.TransformationEstimationPointToPlane()
                if kind == "plane"
                else reg.TransformationEstimationPointToPoint()
            )
            run = reg.registration_icp

        def solve(init: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(run(src, tgt, corr, init, estimation, criteria).transformation)

        return solve

    return setup


def raum_solver(method: str) -> Any:  # noqa: ANN401 -- returns a decorated-setup factory
    """Make a setup running raum's `method` registration with its default criteria.

    raum takes no prebuilt tree or voxel map, so the timed call builds them, as Open3D's does.
    """

    def setup(d: Data, _threads: int) -> Solve:
        raum = raum_module()
        source, target, corr = downsampled(d)
        src, tgt = raum.PointCloud(source), raum.PointCloud(target)
        for c in (src, tgt):
            c.estimate_normals(knn=KNN_FEATURES)
            c.estimate_covariances(knn=KNN_FEATURES, plane_epsilon=GICP_EPSILON)

        def solve(init: NDArray[np.float64]) -> NDArray[np.float64]:
            r = raum.registration.icp(
                src,
                tgt,
                max_correspondence_distance=corr,
                method=method,
                init=init,
                max_iterations=MAX_ITERATIONS,
                voxel_size=corr,
            )
            return r.transformation

        return solve

    return setup


icp_point = registration("icp_point")
icp_point.solver("raum")(raum_solver("point_to_point"))
icp_point.solver("open3d")(open3d_solver("point"))
icp_point.solver("small_gicp")(small_gicp_solver("ICP"))
icp_plane = registration("icp_plane")
icp_plane.solver("raum")(raum_solver("point_to_plane"))
icp_plane.solver("open3d")(open3d_solver("plane"))
icp_plane.solver("small_gicp")(small_gicp_solver("PLANE_ICP"))
gicp = registration("gicp")
gicp.solver("raum")(raum_solver("gicp"))
gicp.solver("open3d")(open3d_solver("gicp"))
gicp.solver("small_gicp")(small_gicp_solver("GICP"))
vgicp = registration("vgicp")
vgicp.solver("raum")(raum_solver("vgicp"))
vgicp.solver("small_gicp")(small_gicp_solver("VGICP"))


# Clustering, on datasets with ground-truth labels. Every library gets the same points and
# parameters; the metrics compare the labels with the ground truth and with scikit-learn's.
DBSCAN_EPS_M = 0.3
DBSCAN_MIN_SAMPLES = 10
HDBSCAN_MIN_CLUSTER_SIZE = 20
KMEANS_CLUSTERS = 8
OPTICS_MIN_SAMPLES = 10
MEAN_SHIFT_BANDWIDTH_M = 0.8
MIXTURE_COMPONENTS = 8
# The second result of tasks that return (labels, value).
CLUSTER_VALUE = {"kmeans": "inertia", "gaussian_mixture": "log_likelihood"}


def sklearn_labels(name: str, d: Data) -> NDArray[np.int64]:
    """Return scikit-learn's labels of the clustering task `name` on `d` (random seeds: 0)."""
    cl = need("sklearn.cluster")
    x = d.points.astype(np.float64)
    if name == "dbscan":
        return cl.DBSCAN(eps=DBSCAN_EPS_M, min_samples=DBSCAN_MIN_SAMPLES).fit(x).labels_
    if name == "hdbscan":
        return cl.HDBSCAN(min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE).fit(x).labels_
    if name == "optics":
        return cl.OPTICS(min_samples=OPTICS_MIN_SAMPLES).fit(x).labels_
    if name == "mean_shift":
        return cl.MeanShift(bandwidth=MEAN_SHIFT_BANDWIDTH_M, bin_seeding=True).fit(x).labels_
    if name == "gaussian_mixture":
        mixture = need("sklearn.mixture").GaussianMixture(MIXTURE_COMPONENTS, random_state=0)
        return mixture.fit_predict(x)
    return cl.KMeans(KMEANS_CLUSTERS, random_state=0).fit(x).labels_


def cluster_metrics(name: str) -> Any:  # noqa: ANN401 -- returns a Metrics function
    """Make the metrics of task `name`: ARI to the truth and to sklearn, clusters, noise."""

    def metrics(result: Any, d: Data) -> dict[str, float]:  # noqa: ANN401 -- labels or (labels, value)
        ari = need("sklearn.metrics").adjusted_rand_score
        out: dict[str, float] = {}
        if name in CLUSTER_VALUE:
            result, out[CLUSTER_VALUE[name]] = result[0], float(result[1])
        labels = np.asarray(result)
        assert d.labels is not None  # noqa: S101 -- labeled tasks run on labeled data only
        out["ari_truth"] = float(ari(d.labels, labels))
        out["ari_sklearn"] = float(ari(sklearn_labels(name, d), labels))
        out["clusters"] = float(len(set(labels.tolist()) - {-1}))
        out["noise"] = float(np.mean(labels == -1))
        return out

    return metrics


dbscan = task("dbscan", metrics=cluster_metrics("dbscan"), labeled=True)


@dbscan.impl("raum")
def _dbscan_raum(d: Data, _threads: int) -> Timed:
    cluster = raum_module().cluster
    return Timed(lambda: cluster.dbscan(d.points, DBSCAN_EPS_M, DBSCAN_MIN_SAMPLES))


@dbscan.impl("sklearn")
def _dbscan_sklearn(d: Data, threads: int) -> Timed:
    model = need("sklearn.cluster").DBSCAN(
        eps=DBSCAN_EPS_M, min_samples=DBSCAN_MIN_SAMPLES, n_jobs=threads
    )
    x = d.points.astype(np.float64)
    return Timed(lambda: model.fit(x).labels_)


hdbscan = task("hdbscan", metrics=cluster_metrics("hdbscan"), labeled=True)


@hdbscan.impl("raum")
def _hdbscan_raum(d: Data, _threads: int) -> Timed:
    cluster = raum_module().cluster
    return Timed(lambda: cluster.hdbscan(d.points, HDBSCAN_MIN_CLUSTER_SIZE))


@hdbscan.impl("sklearn")
def _hdbscan_sklearn(d: Data, threads: int) -> Timed:
    model = need("sklearn.cluster").HDBSCAN(
        min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE, n_jobs=threads
    )
    x = d.points.astype(np.float64)
    return Timed(lambda: model.fit(x).labels_)


kmeans = task("kmeans", metrics=cluster_metrics("kmeans"), labeled=True)


@kmeans.impl("raum")
def _kmeans_raum(d: Data, _threads: int) -> Timed:
    cluster = raum_module().cluster

    def run() -> tuple[NDArray[np.int32], float]:
        labels, _, inertia, _ = cluster.kmeans(d.points, KMEANS_CLUSTERS, seed=0)
        return labels, float(inertia[0])

    return Timed(run)


@kmeans.impl("sklearn")
def _kmeans_sklearn(d: Data, _threads: int) -> Timed:
    model = need("sklearn.cluster").KMeans(KMEANS_CLUSTERS, random_state=0)
    x = d.points.astype(np.float64)

    def run() -> tuple[NDArray[np.int32], float]:
        model.fit(x)
        return model.labels_, float(model.inertia_)

    return Timed(run)


optics = task("optics", metrics=cluster_metrics("optics"), labeled=True)


@optics.impl("raum")
def _optics_raum(d: Data, _threads: int) -> Timed:
    cluster = raum_module().cluster
    return Timed(lambda: cluster.optics(d.points, OPTICS_MIN_SAMPLES)[0])


@optics.impl("sklearn")
def _optics_sklearn(d: Data, threads: int) -> Timed:
    model = need("sklearn.cluster").OPTICS(min_samples=OPTICS_MIN_SAMPLES, n_jobs=threads)
    x = d.points.astype(np.float64)
    return Timed(lambda: model.fit(x).labels_)


mean_shift = task("mean_shift", metrics=cluster_metrics("mean_shift"), labeled=True)


@mean_shift.impl("raum")
def _mean_shift_raum(d: Data, _threads: int) -> Timed:
    cluster = raum_module().cluster
    return Timed(lambda: cluster.mean_shift(d.points, MEAN_SHIFT_BANDWIDTH_M, bin_seeding=True)[0])


@mean_shift.impl("sklearn")
def _mean_shift_sklearn(d: Data, threads: int) -> Timed:
    model = need("sklearn.cluster").MeanShift(
        bandwidth=MEAN_SHIFT_BANDWIDTH_M, bin_seeding=True, n_jobs=threads
    )
    x = d.points.astype(np.float64)
    return Timed(lambda: model.fit(x).labels_)


gaussian_mixture = task(
    "gaussian_mixture", metrics=cluster_metrics("gaussian_mixture"), labeled=True
)


@gaussian_mixture.impl("raum")
def _gaussian_mixture_raum(d: Data, _threads: int) -> Timed:
    cluster = raum_module().cluster

    def run() -> tuple[NDArray[np.int32], float]:
        r = cluster.gaussian_mixture(d.points, MIXTURE_COMPONENTS, seed=0)
        return r[0], float(r[4][0])

    return Timed(run)


@gaussian_mixture.impl("sklearn")
def _gaussian_mixture_sklearn(d: Data, _threads: int) -> Timed:
    model = need("sklearn.mixture").GaussianMixture(MIXTURE_COMPONENTS, random_state=0)
    x = d.points.astype(np.float64)

    def run() -> tuple[NDArray[np.int32], float]:
        labels = model.fit_predict(x)
        return labels, float(model.lower_bound_)

    return Timed(run)
