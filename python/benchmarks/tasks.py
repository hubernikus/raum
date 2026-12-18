"""The benchmark tasks: raum against the reference libraries, one decorated setup per library.

Each setup runs untimed and returns the call to time. Inputs are converted to each library's
own types during setup, so only the operation itself is timed.
"""

import functools
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from benchmarks.data import (
    Data,
    inlier_f1,
    primitive_errors,
    primitive_scene,
    voxel_centroids,
    voxel_means,
)
from benchmarks.harness import (
    TRIALS,
    Solve,
    Task,
    Timed,
    Unavailable,
    need,
    registration,
    registration_metrics,
    task,
)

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


def las_tasks(ext: str) -> None:
    """Register reading and writing a cloud of positions as `ext` (LAS or LAZ), against laspy.

    Both libraries read the same file, written by raum. Each writes positions only; raum
    chooses a power-of-two scale per axis, laspy gets 0.1 mm.
    """
    read, write = task(f"{ext}_read"), task(f"{ext}_write")

    def source(d: Data) -> Path:
        raum = raum_module()
        path = scratch() / f"source.{ext}"
        raum.io.write(path, raum.PointCloud(d.points))
        return path

    @read.impl("raum")
    def _(d: Data, _threads: int) -> Timed:
        path, raum = source(d), raum_module()
        return Timed(lambda: raum.io.read(path))

    @read.impl("laspy")
    def _(d: Data, _threads: int) -> Timed:
        path, laspy = source(d), need("laspy")
        return Timed(lambda: laspy.read(path))

    @write.impl("raum")
    def _(d: Data, _threads: int) -> Timed:
        raum = raum_module()
        cloud, path = raum.PointCloud(d.points), scratch() / f"cloud.{ext}"
        return Timed(lambda: raum.io.write(path, cloud))

    @write.impl("laspy")
    def _(d: Data, _threads: int) -> Timed:
        laspy = need("laspy")
        header = laspy.LasHeader(point_format=0, version="1.4")
        header.offsets = np.zeros(3)
        header.scales = np.full(3, 1e-4)
        las = laspy.LasData(header)
        las.xyz = d.points.astype(np.float64)
        path = scratch() / f"laspy.{ext}"
        return Timed(lambda: las.write(path))


las_tasks("las")
las_tasks("laz")
e57_read = task("e57_read")


def e57_source(d: Data) -> Path:
    """Write the positions as one E57 scan with pye57, as raum does not write E57."""
    path = scratch() / "source.e57"
    path.unlink(missing_ok=True)
    e57 = need("pye57").E57(str(path), mode="w")
    p = d.points.astype(np.float64)
    e57.write_scan_raw({"cartesianX": p[:, 0], "cartesianY": p[:, 1], "cartesianZ": p[:, 2]})
    e57.close()
    return path


@e57_read.impl("raum")
def _(d: Data, _threads: int) -> Timed:
    path, raum = e57_source(d), raum_module()
    return Timed(lambda: raum.io.read(path))


@e57_read.impl("pye57")
def _(d: Data, _threads: int) -> Timed:
    path, pye57 = e57_source(d), need("pye57")
    return Timed(lambda: pye57.E57(str(path)).read_scan(0, ignore_missing_fields=True))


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


def colors(d: Data) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return the source and target voxel means of the colors, as `downsampled` the points."""
    if d.colors is None or d.target_colors is None or d.target is None:
        msg = f"{d.name} has no colors"
        raise Unavailable(msg)
    return voxel_means(d.points, d.colors, d.voxel_m), voxel_means(
        d.target, d.target_colors, d.voxel_m
    )


def raum_solver(method: str, **options: Any) -> Any:  # noqa: ANN401 -- returns a decorated-setup factory
    """Make a setup running raum's `method` registration with its default criteria.

    raum takes no prebuilt tree or voxel map, so the timed call builds them, as Open3D's does.
    """

    def setup(d: Data, _threads: int) -> Solve:
        raum = raum_module()
        source, target, corr = downsampled(d)
        src, tgt = raum.PointCloud(source), raum.PointCloud(target)
        if method == "colored":
            src.colors, tgt.colors = colors(d)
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
                **options,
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


# Global registration from given correspondences. Each trial draws CORRESPONDENCES pairs of
# voxel centroids: the inliers are source centroids paired with the nearest target centroid
# under the ground truth (within one voxel), the outliers random pairs; every library gets the
# same pairs. The pose comes from the correspondences alone, without refinement.
CORRESPONDENCES = 1000
# Open3D's tutorial values: the edge checker at 0.9, inliers and the distance checker at 1.5
# voxels. KISS-Matcher's: pruning at one voxel, solver at 0.75 voxels.
RANSAC_VOXELS = 1.5
EDGE_LENGTH = 0.9
ROBIN_VOXELS = 1.0
SOLVER_VOXELS = 0.75


def correspondence_sets(
    d: Data, outliers: float
) -> tuple[NDArray[np.float32], NDArray[np.float32], list[NDArray[np.int64]]]:
    """Return the source and target centroids and TRIALS sets of correspondences."""
    if d.target is None or d.t_target_source is None:
        msg = f"{d.name} is not a registration pair"
        raise ValueError(msg)
    source, target = voxel_centroids(d.points, d.voxel_m), voxel_centroids(d.target, d.voxel_m)
    gt = d.t_target_source
    moved = source.astype(np.float64) @ gt[:3, :3].T + gt[:3, 3]
    dist, nearest = (
        need("scipy.spatial").cKDTree(target).query(moved, distance_upper_bound=d.voxel_m)
    )
    pairs = np.flatnonzero(np.isfinite(dist))
    rng = np.random.default_rng(2)
    n_out = round(outliers * CORRESPONDENCES)
    sets = []
    for _ in range(TRIALS):
        good = rng.choice(pairs, CORRESPONDENCES - n_out, replace=len(pairs) < CORRESPONDENCES)
        bad = np.stack(
            [rng.integers(len(source), size=n_out), rng.integers(len(target), size=n_out)], axis=1
        )
        c = np.concatenate([np.stack([good, nearest[good]], axis=1), bad])
        sets.append(c[rng.permutation(len(c))].astype(np.int64))
    return source, target, sets


def global_task(name: str) -> Task:
    """Create a global registration task; the trials give TRIALS timings, so one run is enough."""
    t = task(name, pair=True, calls=TRIALS, metrics=registration_metrics)
    t.runs = 1
    return t


def ransac_task(outliers_pct: int) -> None:
    """Register RANSAC on correspondences, raum against Open3D."""
    t = global_task(f"ransac_o{outliers_pct}")

    @t.impl("raum")
    def _(d: Data, _threads: int) -> Timed:
        raum = raum_module()
        source, target, sets = correspondence_sets(d, outliers_pct / 100)
        src, tgt = raum.PointCloud(source), raum.PointCloud(target)
        dist = RANSAC_VOXELS * d.voxel_m

        def run() -> list[NDArray[np.float64]]:
            return [
                raum.registration.ransac(
                    src,
                    tgt,
                    c,
                    max_correspondence_distance=dist,
                    edge_length_threshold=EDGE_LENGTH,
                    distance_threshold=dist,
                ).transformation
                for c in sets
            ]

        return Timed(run)

    @t.impl("open3d")
    def _(d: Data, _threads: int) -> Timed:
        o3d = need("open3d")
        reg = o3d.pipelines.registration
        source, target, sets = correspondence_sets(d, outliers_pct / 100)
        src, tgt = o3d_cloud(source), o3d_cloud(target)
        dist = RANSAC_VOXELS * d.voxel_m
        corr = [o3d.utility.Vector2iVector(c.astype(np.int32)) for c in sets]
        checkers = [
            reg.CorrespondenceCheckerBasedOnEdgeLength(EDGE_LENGTH),
            reg.CorrespondenceCheckerBasedOnDistance(dist),
        ]
        estimation = reg.TransformationEstimationPointToPoint(with_scaling=False)
        criteria = reg.RANSACConvergenceCriteria(100000, 0.999)
        o3d.utility.random.seed(0)

        def run() -> list[NDArray[np.float64]]:
            return [
                np.asarray(
                    reg.registration_ransac_based_on_correspondence(
                        src, tgt, c, dist, estimation, 3, checkers, criteria
                    ).transformation
                )
                for c in corr
            ]

        return Timed(run)


def robust_task(outliers_pct: int) -> None:
    """Register the robust pipeline on correspondences, raum against KISS-Matcher."""
    t = global_task(f"robust_o{outliers_pct}")

    @t.impl("raum")
    def _(d: Data, _threads: int) -> Timed:
        raum = raum_module()
        source, target, sets = correspondence_sets(d, outliers_pct / 100)
        src, tgt = raum.PointCloud(source), raum.PointCloud(target)

        def run() -> list[NDArray[np.float64]]:
            return [
                raum.registration.robust(
                    src,
                    tgt,
                    c,
                    noise_bound=ROBIN_VOXELS * d.voxel_m,
                    solver_noise_bound=SOLVER_VOXELS * d.voxel_m,
                ).transformation
                for c in sets
            ]

        return Timed(run)

    @t.impl("kiss_matcher")
    def _(d: Data, _threads: int) -> Timed:
        km = need("kiss_matcher")
        source, target, sets = correspondence_sets(d, outliers_pct / 100)
        config = km.KISSMatcherConfig(voxel_size=d.voxel_m)
        config.robin_noise_bound = ROBIN_VOXELS * d.voxel_m
        config.solver_noise_bound = SOLVER_VOXELS * d.voxel_m
        matcher = km.KISSMatcher(config)
        matched = [(list(source[c[:, 0]]), list(target[c[:, 1]])) for c in sets]

        def solve(s: list[Any], g: list[Any]) -> NDArray[np.float64]:
            sol = matcher.prune_and_solve(s, g)
            out = np.eye(4)
            out[:3, :3], out[:3, 3] = sol.rotation, sol.translation
            return out

        return Timed(lambda: [solve(s, g) for s, g in matched])


ransac_task(50)
ransac_task(90)
robust_task(50)
robust_task(90)
robust_task(99)


def open3d_variant_solver(kind: str) -> Any:  # noqa: ANN401 -- returns a decorated-setup factory
    """Make a setup running Open3D's symmetric, colored ICP or NDT with its defaults.

    Normals of both clouds are built in setup from `KNN_FEATURES` neighbors; NDT gets a voxel
    side of the correspondence distance, as raum.
    """

    def setup(d: Data, _threads: int) -> Solve:
        o3d = need("open3d")
        reg = o3d.pipelines.registration
        source, target, corr = downsampled(d)
        src, tgt = o3d_cloud(source.astype(np.float32)), o3d_cloud(target.astype(np.float32))
        if kind == "colored":
            for c, rgb in zip((src, tgt), colors(d), strict=True):
                c.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
        param = o3d.geometry.KDTreeSearchParamKNN(KNN_FEATURES)
        for c in (src, tgt):
            c.estimate_normals(param)
        criteria = reg.ICPConvergenceCriteria(max_iteration=MAX_ITERATIONS)
        option = reg.NormalDistributionsTransformOption(
            voxel_size=corr, max_iteration=MAX_ITERATIONS
        )

        def solve(init: NDArray[np.float64]) -> NDArray[np.float64]:
            if kind == "symmetric":
                r = reg.registration_symmetric_icp(src, tgt, corr, init, criteria=criteria)
            elif kind == "colored":
                est = reg.TransformationEstimationForColoredICP()
                r = reg.registration_colored_icp(src, tgt, corr, init, est, criteria)
            else:
                r = reg.registration_ndt(src, tgt, option, init)
            return np.asarray(r.transformation)

        return solve

    return setup


# Symmetric, colored ICP and NDT; Open3D is the only reference of each. NDT searches the 7
# voxels around the point, Open3D's default; raum's NDT gets the Cauchy kernel its docs advise,
# Open3D's has its Mahalanobis gate built in.
icp_symmetric = registration("icp_symmetric")
icp_symmetric.solver("raum")(raum_solver("symmetric"))
icp_symmetric.solver("open3d")(open3d_variant_solver("symmetric"))
icp_colored = registration("icp_colored")
icp_colored.solver("raum")(raum_solver("colored"))
icp_colored.solver("open3d")(open3d_variant_solver("colored"))
ndt = registration("ndt")
ndt.solver("raum")(
    raum_solver("normal_distributions", voxel_neighbors=7, kernel="cauchy", kernel_scale=2.0)
)
ndt.solver("open3d")(open3d_variant_solver("ndt"))
# FPFH. Every library gets the same voxel centroids and, for FPFH, the same normals (setup);
# the radii follow KISS-Matcher: normals within 3 voxels, histograms within 5.
FPFH_MAX_NN = 100
FPFH_RADIUS_VOXELS = 5.0
NORMAL_RADIUS_VOXELS = 3.0
# KISS-Matcher refuses voxels below 5 mm, so smaller datasets are scaled up for every library.
KISS_MIN_VOXEL_M = 5e-3


def fpfh_input(d: Data) -> tuple[Any, float]:
    """Return a raum cloud of the voxel centroids with normals and the FPFH radius."""
    cloud = raum_module().PointCloud(voxel_centroids(d.points, d.voxel_m))
    cloud.estimate_normals(knn=KNN_FEATURES)
    return cloud, FPFH_RADIUS_VOXELS * d.voxel_m


fpfh = task("fpfh", metrics=lambda r, _d: {"points_out": float(len(np.asarray(r)))})


@fpfh.impl("raum")
def _fpfh_raum(d: Data, _threads: int) -> Timed:
    features = raum_module().features
    cloud, r = fpfh_input(d)
    return Timed(lambda: features.compute_fpfh_feature(cloud, knn=FPFH_MAX_NN, radius=r))


@fpfh.impl("open3d")
def _fpfh_o3d(d: Data, _threads: int) -> Timed:
    o3d = need("open3d")
    cloud, r = fpfh_input(d)
    pc = o3d_cloud(cloud.positions)
    pc.normals = o3d.utility.Vector3dVector(cloud.normals.astype(np.float64))
    param = o3d.geometry.KDTreeSearchParamHybrid(r, FPFH_MAX_NN)
    return Timed(lambda: o3d.pipelines.registration.compute_fpfh_feature(pc, param).data.T)


def matching_input(d: Data) -> tuple[NDArray[np.float32], NDArray[np.float32], float, float]:
    """Return the source and target voxel centroids, the voxel and the scale applied to both."""
    if d.target is None:
        msg = f"{d.name} is not a registration pair"
        raise ValueError(msg)
    scale = 10.0 if d.voxel_m < KISS_MIN_VOXEL_M else 1.0
    source, target = (
        voxel_centroids(p, d.voxel_m) * np.float32(scale) for p in (d.points, d.target)
    )
    return source, target, d.voxel_m * scale, scale


def matching_metrics(result: Any, d: Data) -> dict[str, float]:  # noqa: ANN401 -- (source, target) points
    """Count the correspondences and the fraction within 2 voxels under the ground truth."""
    src, tgt = (np.asarray(p, np.float64).reshape(-1, 3) for p in result[:2])
    _, _, voxel, scale = matching_input(d)
    if d.t_target_source is None or len(src) == 0:
        return {"correspondences": float(len(src))}
    rot, trans = d.t_target_source[:3, :3], d.t_target_source[:3, 3] * scale
    err2 = ((src @ rot.T + trans - tgt) ** 2).sum(axis=1)
    return {
        "correspondences": float(len(src)),
        "inlier_ratio": float((err2 < (2 * voxel) ** 2).mean()),
    }


# Faster-PFH of both clouds plus mutual matching with KISS-Matcher's ratio test. KISS-Matcher has
# no call for only that: its `match` also prunes the matches (ROBIN), which is timed with it.
feature_matching = task("feature_matching", pair=True, metrics=matching_metrics)


@feature_matching.impl("raum")
def _matching_raum(d: Data, _threads: int) -> Timed:
    features = raum_module().features
    source, target, voxel, _ = matching_input(d)
    clouds = [raum_module().PointCloud(p) for p in (source, target)]
    radii = {
        "normal_radius": NORMAL_RADIUS_VOXELS * voxel,
        "fpfh_radius": FPFH_RADIUS_VOXELS * voxel,
    }

    def run() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        (si, sf), (ti, tf) = (features.compute_faster_pfh_feature(c, **radii) for c in clouds)
        # As KISS-Matcher: query from the smaller cloud, ratio 0.9 on squared distances.
        from_source = len(sf) < len(tf)
        q, r = (sf, tf) if from_source else (tf, sf)
        pairs = features.match_features(q, r, max_ratio=np.sqrt(0.9))
        pairs = pairs if from_source else pairs[:, ::-1]
        return source[si[pairs[:, 0]]], target[ti[pairs[:, 1]]]

    return Timed(run)


@feature_matching.impl("kiss_matcher")
def _matching_kiss(d: Data, _threads: int) -> Timed:
    km = need("kiss_matcher")
    source, target, voxel, _ = matching_input(d)
    matcher = km.KISSMatcher(km.KISSMatcherConfig(voxel_size=voxel, use_voxel_sampling=False))
    src, tgt = source.astype(np.float64).T, target.astype(np.float64).T

    def run() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        matcher.match(src, tgt)
        ks, kt = (np.asarray(k, np.float32) for k in matcher.get_keypoints_from_faster_pfh())
        corr = np.asarray(matcher.get_initial_correspondences(), np.int64).reshape(-1, 2)
        return ks[corr[:, 0]], kt[corr[:, 1]]

    return Timed(run)


# Keypoints and SHOT on voxel centroids. ISS gets explicit radii (6 and 4 voxels, Open3D's
# factors of the resolution), so both libraries search the same balls.
ISS_SALIENT_VOXELS = 6.0
ISS_NON_MAX_VOXELS = 4.0
HARRIS_RADIUS_VOXELS = 4.0
HARRIS_THRESHOLD = 1e-4
SHOT_RADIUS_VOXELS = 10.0


def keypoint_metrics(result: Any, _d: Data) -> dict[str, float]:  # noqa: ANN401 -- any library's keypoints
    """Count the keypoints."""
    return {"keypoints": float(len(np.asarray(result)))}


iss = task("iss_keypoints", metrics=keypoint_metrics)


@iss.impl("raum")
def _iss_raum(d: Data, _threads: int) -> Timed:
    features = raum_module().features
    cloud = raum_module().PointCloud(voxel_centroids(d.points, d.voxel_m))
    radii = {
        "salient_radius": ISS_SALIENT_VOXELS * d.voxel_m,
        "non_max_radius": ISS_NON_MAX_VOXELS * d.voxel_m,
    }
    return Timed(lambda: features.compute_iss_keypoints(cloud, **radii))


@iss.impl("open3d")
def _iss_o3d(d: Data, _threads: int) -> Timed:
    o3d = need("open3d")
    pc = o3d_cloud(voxel_centroids(d.points, d.voxel_m))
    salient, non_max = ISS_SALIENT_VOXELS * d.voxel_m, ISS_NON_MAX_VOXELS * d.voxel_m
    return Timed(
        lambda: np.asarray(o3d.geometry.keypoint.compute_iss_keypoints(pc, salient, non_max).points)
    )


# PCL's HarrisKeypoint3D has no Python package; raum alone, on normals built in setup.
harris = task("harris_keypoints", metrics=keypoint_metrics)


@harris.impl("raum")
def _harris_raum(d: Data, _threads: int) -> Timed:
    raum = raum_module()
    cloud = raum.PointCloud(voxel_centroids(d.points, d.voxel_m))
    cloud.estimate_normals(knn=KNN_FEATURES)
    return Timed(
        lambda: raum.features.compute_harris_keypoints(
            cloud, radius=HARRIS_RADIUS_VOXELS * d.voxel_m, threshold=HARRIS_THRESHOLD
        )
    )


# ISS keypoints and their SHOT signatures on both clouds, then mutual matching. PCL's SHOT has no
# Python package; raum alone, scored against the ground truth as feature_matching.
shot_matching = task("shot_matching", pair=True, metrics=matching_metrics)


@shot_matching.impl("raum")
def _shot_matching_raum(d: Data, _threads: int) -> Timed:
    raum = raum_module()
    source, target, voxel, _ = matching_input(d)
    clouds = [raum.PointCloud(p) for p in (source, target)]
    for c in clouds:
        c.estimate_normals(knn=KNN_FEATURES)
    radii = {
        "salient_radius": ISS_SALIENT_VOXELS * voxel,
        "non_max_radius": ISS_NON_MAX_VOXELS * voxel,
    }

    def describe(c: Any) -> tuple[NDArray[np.int64], NDArray[np.float32]]:  # noqa: ANN401 -- a raum cloud
        k = raum.features.compute_iss_keypoints(c, **radii)
        f = raum.features.compute_shot_feature(c, radius=SHOT_RADIUS_VOXELS * voxel, indices=k)
        valid = np.isfinite(f).all(axis=1)
        return k[valid], f[valid]

    def run() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        (si, sf), (ti, tf) = (describe(c) for c in clouds)
        pairs = raum.features.match_features(sf, tf)
        return source[si[pairs[:, 0]]], target[ti[pairs[:, 1]]]

    return Timed(run)


# Region segmentation. Euclidean clusters are the connected components of the radius graph, so
# scipy's components are the exact reference and Open3D's and scikit-learn's DBSCAN with one
# minimum point compute the same; region growing has no Python reference (PCL is C++ only) and
# is scored against the faces of the synthetic room.
REGION_MIN_SIZE = 100
# PCL's default 30 degrees grows across the room's 1 cm noisy corners (ARI 0.45, as PCL's own
# algorithm does on the same normals); 10 degrees separates the faces.
REGION_ANGLE_DEG = 10.0
BALL_CENTER_M = (5.0, 4.0, 1.0)
ROOM_M = (10.0, 8.0, 3.0)
ROOM_FACE_M = 0.05


def cluster_tolerance_m(d: Data) -> float:
    """Return half the median distance to the 30th neighbor: joins surfaces, not outliers."""
    return radius_m(d) / 2


def components(d: Data) -> tuple[int, NDArray[np.int32]]:
    """Return scipy's connected components of the radius graph of `d`, as (count, labels)."""
    spatial, csgraph = need("scipy.spatial"), need("scipy.sparse.csgraph")
    n = len(d.points)
    pairs = spatial.cKDTree(d.points).query_pairs(cluster_tolerance_m(d), output_type="ndarray")
    graph = need("scipy.sparse").coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    )
    return csgraph.connected_components(graph, directed=False)


def labels_of(result: Any) -> NDArray[np.int64]:  # noqa: ANN401 -- any library's labels
    """Return the labels of a raum, Open3D, scikit-learn or scipy result."""
    if hasattr(result, "labels_"):  # scikit-learn
        return result.labels_
    if isinstance(result, tuple):  # scipy's (count, labels)
        return result[1]
    return np.asarray(result)


def cluster_metrics(result: Any, d: Data) -> dict[str, float]:  # noqa: ANN401 -- any library's labels
    """Return the ARI against scipy's components and the number of clusters."""
    metrics = need("sklearn.metrics")
    labels = labels_of(result)
    reference = components(d)[1]
    return {
        "ari": float(metrics.adjusted_rand_score(reference, labels)),
        "clusters": float(len(np.unique(labels[labels >= 0]))),
    }


euclidean = task("euclidean_clusters", metrics=cluster_metrics)


@euclidean.impl("raum")
def _euclidean_raum(d: Data, _threads: int) -> Timed:
    raum, tol = raum_module(), cluster_tolerance_m(d)
    cloud = raum.PointCloud(d.points)
    return Timed(lambda: raum.segment.euclidean_clusters(cloud, tol))


@euclidean.impl("scipy")
def _euclidean_scipy(d: Data, _threads: int) -> Timed:
    need("scipy.sparse.csgraph")
    return Timed(lambda: components(d))


@euclidean.impl("open3d")
def _euclidean_o3d(d: Data, _threads: int) -> Timed:
    cloud, tol = o3d_cloud(d.points), cluster_tolerance_m(d)
    return Timed(lambda: cloud.cluster_dbscan(tol, 1))


@euclidean.impl("scikit-learn")
def _euclidean_sklearn(d: Data, threads: int) -> Timed:
    cluster, tol = need("sklearn.cluster"), cluster_tolerance_m(d)
    return Timed(lambda: cluster.DBSCAN(eps=tol, min_samples=1, n_jobs=threads).fit(d.points))


def room_faces(points: NDArray[np.float32]) -> NDArray[np.int64]:
    """Label each point of the synthetic room by its nearest wall or the ball, -1 beyond 5 cm."""
    p = points.astype(np.float64)
    dist = [np.abs(p[:, axis] - offset) for axis in range(3) for offset in (0.0, ROOM_M[axis])]
    dist.append(np.abs(np.linalg.norm(p - BALL_CENTER_M, axis=1) - 1.0))
    dist = np.column_stack(dist)
    return np.where(dist.min(axis=1) <= ROOM_FACE_M, dist.argmin(axis=1), -1)


def region_metrics(result: Any, d: Data) -> dict[str, float]:  # noqa: ANN401 -- raum's labels
    """Return the number of regions and, on the room, the ARI against its faces.

    The ARI is over the points near a face; unassigned points count as one more region.
    """
    labels = np.asarray(result)
    out = {"regions": float(labels.max() + 1), "unassigned": float(np.mean(labels < 0))}
    if d.name == "scan":
        truth = room_faces(d.points)
        near = truth >= 0
        out["ari"] = float(need("sklearn.metrics").adjusted_rand_score(truth[near], labels[near]))
    return out


region = task("region_growing", metrics=region_metrics)


@region.impl("raum")
def _region_raum(d: Data, _threads: int) -> Timed:
    raum = raum_module()
    cloud = raum.PointCloud(d.points)
    # PCL takes the normals as input too.
    cloud.estimate_normals(knn=KNN_FEATURES)
    return Timed(
        lambda: raum.segment.region_growing(
            cloud, angle_deg=REGION_ANGLE_DEG, min_size=REGION_MIN_SIZE
        )
    )


# Octree. Open3D's Octree splits every occupied cell down to its maximum depth and has no
# neighbor search, so it appears in the build only; the queries compare raum's octree with its
# kd-tree and scipy.
OPEN3D_OCTREE_DEPTH = 8

octree_build = task("octree_build")


@octree_build.impl("raum")
def _octree_build_raum(d: Data, _threads: int) -> Timed:
    spatial = raum_module().spatial
    return Timed(lambda: spatial.Octree(d.points))


@octree_build.impl("raum_kdtree")
def _octree_build_kdtree(d: Data, _threads: int) -> Timed:
    spatial = raum_module().spatial
    return Timed(lambda: spatial.KdTree(d.points))


@octree_build.impl("open3d")
def _octree_build_o3d(d: Data, _threads: int) -> Timed:
    o3d, cloud = need("open3d"), o3d_cloud(d.points)

    def build() -> object:
        tree = o3d.geometry.Octree(OPEN3D_OCTREE_DEPTH)
        tree.convert_from_point_cloud(cloud)
        return tree

    return Timed(build)


@octree_build.impl("scipy")
def _octree_build_scipy(d: Data, _threads: int) -> Timed:
    spatial = need("scipy.spatial")
    return Timed(lambda: spatial.cKDTree(d.points))


@functools.cache
def _scipy_knn10(points: bytes) -> NDArray[np.int64]:
    p = np.frombuffer(points, np.float32).reshape(-1, 3)
    return need("scipy.spatial").cKDTree(p).query(p, 10)[1]


def knn_agreement(result: Any, d: Data) -> dict[str, float]:  # noqa: ANN401 -- any library's pair
    """Return the fraction of queries whose 10 neighbors equal scipy's, in order."""
    idx = next(a for a in result if np.issubdtype(np.asarray(a).dtype, np.integer))
    reference = _scipy_knn10(d.points.tobytes())
    return {"same_as_scipy": float(np.mean((np.asarray(idx) == reference).all(axis=1)))}


octree_knn = task("octree_knn10", metrics=knn_agreement)


@octree_knn.impl("raum")
def _octree_knn_raum(d: Data, _threads: int) -> Timed:
    tree = raum_module().spatial.Octree(d.points)
    return Timed(lambda: tree.knn(d.points, 10))


@octree_knn.impl("raum_kdtree")
def _octree_knn_kdtree(d: Data, _threads: int) -> Timed:
    tree = raum_module().spatial.KdTree(d.points)
    return Timed(lambda: tree.knn(d.points, 10))


@octree_knn.impl("scipy")
def _octree_knn_scipy(d: Data, threads: int) -> Timed:
    tree = need("scipy.spatial").cKDTree(d.points)
    return Timed(lambda: tree.query(d.points, 10, workers=threads))


octree_radius = task("octree_radius")


@octree_radius.impl("raum")
def _octree_radius_raum(d: Data, _threads: int) -> Timed:
    r, tree = radius_m(d), raum_module().spatial.Octree(d.points)
    return Timed(lambda: tree.radius(d.points, r))


@octree_radius.impl("raum_kdtree")
def _octree_radius_kdtree(d: Data, _threads: int) -> Timed:
    r, tree = radius_m(d), raum_module().spatial.KdTree(d.points)
    return Timed(lambda: tree.radius(d.points, r))


@octree_radius.impl("scipy")
def _octree_radius_scipy(d: Data, threads: int) -> Timed:
    r, tree = radius_m(d), need("scipy.spatial").cKDTree(d.points)
    return Timed(lambda: tree.query_ball_point(d.points, r, workers=threads, return_sorted=True))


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
        r = cluster.kmeans(d.points, KMEANS_CLUSTERS, seed=0)
        return r.labels, float(r.inertia[0])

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
    return Timed(lambda: cluster.optics(d.points, OPTICS_MIN_SAMPLES).labels)


@optics.impl("sklearn")
def _optics_sklearn(d: Data, threads: int) -> Timed:
    model = need("sklearn.cluster").OPTICS(min_samples=OPTICS_MIN_SAMPLES, n_jobs=threads)
    x = d.points.astype(np.float64)
    return Timed(lambda: model.fit(x).labels_)


mean_shift = task("mean_shift", metrics=cluster_metrics("mean_shift"), labeled=True)


@mean_shift.impl("raum")
def _mean_shift_raum(d: Data, _threads: int) -> Timed:
    cluster = raum_module().cluster
    return Timed(
        lambda: cluster.mean_shift(d.points, MEAN_SHIFT_BANDWIDTH_M, bin_seeding=True).labels
    )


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
        return r.labels, float(r.lower_bound[0])

    return Timed(run)


@gaussian_mixture.impl("sklearn")
def _gaussian_mixture_sklearn(d: Data, _threads: int) -> Timed:
    model = need("sklearn.mixture").GaussianMixture(MIXTURE_COMPONENTS, random_state=0)
    x = d.points.astype(np.float64)

    def run() -> tuple[NDArray[np.int32], float]:
        labels = model.fit_predict(x)
        return labels, float(model.lower_bound_)

    return Timed(run)


# Supervoxels. PCL's SupervoxelClustering has no Python binding, so raum's runs alone; on the
# room, its boundaries are scored against the faces.
SUPERVOXEL_SEEDS_PER_VOXEL = 5


def undersegmentation_error(labels: NDArray[np.integer], truth: NDArray[np.integer]) -> float:
    """Return Neubert and Protzel's undersegmentation error of `labels` against `truth`.

    The sum over supervoxels S and the parts G they overlap of min(|S & G|, |S - G|), over the
    number of points; points labeled -1 by either are left out.
    """
    keep = (labels >= 0) & (truth >= 0)
    pairs, inside = np.unique(
        np.column_stack([labels[keep], truth[keep]]), axis=0, return_counts=True
    )
    size = np.bincount(pairs[:, 0], weights=inside)[pairs[:, 0]]
    return float(np.minimum(inside, size - inside).sum() / max(keep.sum(), 1))


def boundary_recall(
    points: NDArray[np.float32],
    labels: NDArray[np.integer],
    truth: NDArray[np.integer],
    radius: float,
) -> float:
    """Return the fraction of the part boundary points that lie on a supervoxel boundary.

    A point is on a boundary of a labeling when a point within `radius` has another label.
    """
    pairs = need("scipy.spatial").cKDTree(points).query_pairs(radius, output_type="ndarray")

    def on_boundary(lab: NDArray[np.integer]) -> NDArray[np.bool_]:
        cut = pairs[lab[pairs[:, 0]] != lab[pairs[:, 1]]]
        out = np.zeros(len(points), bool)
        out[cut.ravel()] = True
        return out

    edge = on_boundary(truth)
    return float(on_boundary(labels)[edge].mean()) if edge.any() else 1.0


def supervoxel_metrics(result: Any, d: Data) -> dict[str, float]:  # noqa: ANN401 -- raum's graph
    """Return the number of supervoxels and, on the room, the UE and BR against its faces."""
    labels = np.asarray(result.labels)
    out = {"supervoxels": float(len(result)), "unassigned": float(np.mean(labels < 0))}
    if d.name == "scan":
        truth = room_faces(d.points)
        out["ue"] = undersegmentation_error(labels, truth)
        near = truth >= 0
        out["br"] = boundary_recall(d.points[near], labels[near], truth[near], d.voxel_m)
    return out


supervoxel = task("supervoxels", metrics=supervoxel_metrics)


@supervoxel.impl("raum")
def _supervoxel_raum(d: Data, _threads: int) -> Timed:
    raum = raum_module()
    cloud = raum.PointCloud(d.points)
    seed = SUPERVOXEL_SEEDS_PER_VOXEL * d.voxel_m
    return Timed(lambda: raum.segment.supervoxels(cloud, d.voxel_m, seed))


# Primitive fitting. Every library gets the same synthetic primitive with ground truth (the
# dataset only sets the number of points, see data.primitive_scene), the same inlier distance
# and at most SAC_ITERATIONS hypotheses; normals for raum are estimated in setup.
SAC_DISTANCE_M = 0.01
SAC_ITERATIONS = 1000


def sac_task(kind: str) -> Task:
    """Register fitting the primitive `kind`; each library returns (params, inliers)."""

    def scene(d: Data) -> Any:  # noqa: ANN401 -- data.Scene
        return _scene(kind, len(d.points))

    def metrics(result: Any, d: Data) -> dict[str, float]:  # noqa: ANN401 -- (params, inliers)
        params, inliers = result
        s = scene(d)
        return primitive_errors(s, params) | {"f1": inlier_f1(s, inliers)}

    t = task(f"sac_{kind}", metrics=metrics)

    @t.impl("raum")
    def _(d: Data, _threads: int) -> Timed:
        raum = raum_module()
        cloud = raum.PointCloud(scene(d).points)
        if kind not in {"plane", "sphere"}:
            cloud.estimate_normals(knn=KNN_FEATURES)
        return Timed(
            lambda: raum.segment.fit_primitive(
                cloud, kind, SAC_DISTANCE_M, max_iterations=SAC_ITERATIONS
            )
        )

    return t


@functools.cache
def _scene(kind: str, n: int) -> Any:  # noqa: ANN401 -- data.Scene
    return primitive_scene(kind, n)


def pyransac3d_params(kind: str, result: Any) -> NDArray[np.float64]:  # noqa: ANN401 -- untyped
    """Convert a pyransac3d result to raum.segment's parameter layout."""
    if kind == "plane":
        eq = np.asarray(result[0], dtype=np.float64)
        return eq / np.linalg.norm(eq[:3])
    if kind == "sphere":
        return np.append(np.asarray(result[0], dtype=np.float64), result[1])
    return np.concatenate([result[0], result[1], [result[2]]]).astype(np.float64)


sac_plane, sac_sphere, sac_cylinder = (sac_task(k) for k in ("plane", "sphere", "cylinder"))
sac_task("cone")
sac_task("torus")


@sac_plane.impl("open3d")
def _sac_plane_o3d(d: Data, _threads: int) -> Timed:
    o3d = need("open3d")
    o3d.utility.random.seed(0)
    cloud = o3d_cloud(_scene("plane", len(d.points)).points)

    def run() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        model, inliers = cloud.segment_plane(SAC_DISTANCE_M, 3, SAC_ITERATIONS)
        return np.asarray(model), np.asarray(inliers)

    return Timed(run)


def _pyransac3d(t: Task, kind: str, shape: str) -> None:
    """Register pyransac3d's `shape` (pure Python and numpy, one thread) on `kind`."""

    @t.impl("pyransac3d")
    def _(d: Data, _threads: int) -> Timed:
        pyrsc = need("pyransac3d")
        # pyransac3d samples with the random module.
        random.seed(0)
        pts = _scene(kind, len(d.points)).points.astype(np.float64)

        def run() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
            result = getattr(pyrsc, shape)().fit(pts, SAC_DISTANCE_M, SAC_ITERATIONS)
            return pyransac3d_params(kind, result), np.asarray(result[-1])

        return Timed(run)


_pyransac3d(sac_plane, "plane", "Plane")
_pyransac3d(sac_sphere, "sphere", "Sphere")
_pyransac3d(sac_cylinder, "cylinder", "Cylinder")
