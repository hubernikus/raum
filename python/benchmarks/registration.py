"""Time raum.registration against small_gicp and Open3D, when those are installed.

Usage: python python/benchmarks/registration.py [threads]  (default: all cores).
Two independently sampled 1M-point scans of a ground plane with 40 boxes (1 cm noise), the
second moved by 2 degrees and 0.3 m, each library downsampling at 0.25 m and 0.1 m and
estimating normals and covariances from 10 neighbours as small_gicp's preprocess_points does.
Registration times include building the target kd-tree or voxel map and use at most 30
iterations from the identity; best of three runs. small_gicp's align uses Levenberg-Marquardt,
Open3D Gauss-Newton; raum runs both. The error columns are against the true motion.
"""  # noqa: INP001 -- a standalone script, not part of a package

import importlib
import os
import sys
import time
from collections.abc import Callable
from typing import Any

THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count() or 1
# Must be set before the libraries start their thread pools.
os.environ["RAYON_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = str(THREADS)

import numpy as np  # noqa: E402 -- after the thread settings

from raum import registration  # noqa: E402 -- after the thread settings

ITERATIONS = 30
MAX_DIST = 1.0
VGICP_VOXEL = 1.0


def optional(name: str) -> Any:  # noqa: ANN401 -- the reference libraries are untyped
    """Return the module `name`, or None when it is not installed."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def best_ms(f: Callable[[], object]) -> tuple[float, Any]:
    """Return the best of three runs of `f` in milliseconds, and its last result."""
    times, out = [], None
    for _ in range(3):
        t = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t)
    return min(times) * 1e3, out


def motion() -> np.ndarray:
    """Return the 4x4 motion from the source scan to the target scan."""
    a = np.deg2rad(2.0)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    m[:3, 3] = [0.3, -0.2, 0.05]
    return m


def scene(n: int, seed: int, tf: np.ndarray) -> np.ndarray:
    """Return `n` float32 points of the scene seen through `tf`, with uniform noise of 1 cm."""
    layout = np.random.default_rng(7)
    centres = np.c_[layout.uniform(-30, 30, (40, 2)), np.zeros(40)]
    half = layout.uniform([0.5, 0.5, 0.5], [3.5, 3.5, 4.5], (40, 3))
    centres[:, 2] = half[:, 2]
    rng = np.random.default_rng(seed)
    ground = np.c_[rng.uniform(-30, 30, (n // 2, 2)), np.zeros(n // 2)]
    m = n - n // 2
    box = rng.integers(0, 40, m)
    pts = centres[box] + rng.uniform(-1, 1, (m, 3)) * half[box]
    axis = rng.integers(0, 3, m)
    side = rng.choice([-1.0, 1.0], m)
    rows = np.arange(m)
    pts[rows, axis] = centres[box, axis] + side * half[box, axis]
    pts = np.vstack([ground, pts]) + rng.uniform(-0.01, 0.01, (n, 3))
    return (pts @ tf[:3, :3].T + tf[:3, 3]).astype(np.float32)


def errors(found: np.ndarray, truth: np.ndarray) -> str:
    """Return the rotation error in degrees and the translation error in millimetres."""
    d = np.linalg.inv(truth) @ found
    rot = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
    return f"{rot:7.4f} deg {np.linalg.norm(d[:3, 3]) * 1e3:7.2f} mm"


def run_raum(src: np.ndarray, tgt: np.ndarray, voxel: float) -> dict[str, Any]:
    """Return the preprocessing time and a registration closure per method."""
    ms, (s, t) = best_ms(
        lambda: (
            registration.preprocess_points(src, voxel),
            registration.preprocess_points(tgt, voxel),
        )
    )

    def icp(method: str, optimizer: str = "gauss_newton") -> Callable[[], np.ndarray]:
        def f() -> np.ndarray:
            r = registration.icp(
                s,
                t,
                max_correspondence_distance=MAX_DIST,
                method=method,  # ty: ignore[invalid-argument-type]
                optimizer=optimizer,  # ty: ignore[invalid-argument-type]
                max_iterations=ITERATIONS,
                voxel_size=VGICP_VOXEL,
            )
            return r.transformation

        return f

    return {
        "points": len(s),
        "preprocess": ms,
        "point_to_point": icp("point_to_point"),
        "point_to_plane": icp("point_to_plane"),
        "gicp": icp("gicp"),
        "gicp lm": icp("gicp", "levenberg_marquardt"),
        "vgicp": icp("vgicp"),
        "vgicp lm": icp("vgicp", "levenberg_marquardt"),
    }


def run_small_gicp(sg: Any, src: np.ndarray, tgt: np.ndarray, voxel: float) -> dict[str, Any]:  # noqa: ANN401
    """Return what run_raum does, for small_gicp."""
    ms, ((s, _), (t, _)) = best_ms(
        lambda: (
            sg.preprocess_points(src.astype(np.float64), voxel, num_threads=THREADS),
            sg.preprocess_points(tgt.astype(np.float64), voxel, num_threads=THREADS),
        )
    )

    def align(kind: str) -> Callable[[], np.ndarray]:
        def f() -> np.ndarray:
            r = sg.align(
                t,
                s,
                registration_type=kind,
                max_correspondence_distance=MAX_DIST,
                num_threads=THREADS,
                max_iterations=ITERATIONS,
            )
            return r.T_target_source

        return f

    def vgicp() -> np.ndarray:
        vmap = sg.GaussianVoxelMap(VGICP_VOXEL)
        vmap.insert(t)
        r = sg.align(
            vmap,
            s,
            max_correspondence_distance=MAX_DIST,
            num_threads=THREADS,
            max_iterations=ITERATIONS,
        )
        return r.T_target_source

    return {
        "points": s.size(),
        "preprocess": ms,
        "point_to_point": align("ICP"),
        "point_to_plane": align("PLANE_ICP"),
        "gicp lm": align("GICP"),
        "vgicp lm": vgicp,
    }


def run_open3d(o3d: Any, src: np.ndarray, tgt: np.ndarray, voxel: float) -> dict[str, Any]:  # noqa: ANN401
    """Return what run_raum does, for Open3D."""
    reg = o3d.pipelines.registration
    knn = o3d.geometry.KDTreeSearchParamKNN(10)

    def prep(p: np.ndarray) -> Any:  # noqa: ANN401
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p.astype(np.float64)))
        c = c.voxel_down_sample(voxel)
        c.estimate_normals(knn)
        c.estimate_covariances(knn)
        return c

    ms, (s, t) = best_ms(lambda: (prep(src), prep(tgt)))
    criteria = reg.ICPConvergenceCriteria(1e-6, 1e-6, ITERATIONS)

    def icp(estimation: Any) -> Callable[[], np.ndarray]:  # noqa: ANN401
        def f() -> np.ndarray:
            r = reg.registration_icp(s, t, MAX_DIST, np.eye(4), estimation, criteria)
            return np.asarray(r.transformation)

        return f

    def gicp() -> np.ndarray:
        r = reg.registration_generalized_icp(
            s, t, MAX_DIST, np.eye(4), reg.TransformationEstimationForGeneralizedICP(), criteria
        )
        return np.asarray(r.transformation)

    return {
        "points": len(s.points),
        "preprocess": ms,
        "point_to_point": icp(reg.TransformationEstimationPointToPoint()),
        "point_to_plane": icp(reg.TransformationEstimationPointToPlane()),
        "gicp": gicp,
    }


def main() -> None:
    """Print one line per voxel size, library and method."""
    truth = motion()
    src, tgt = scene(1_000_000, 1, np.eye(4)), scene(1_000_000, 2, truth)
    sg, o3d = optional("small_gicp"), optional("open3d")
    print(f"{THREADS} threads, ms (best of 3), errors against the true motion")  # noqa: T201
    for voxel in (0.25, 0.1):
        libs = {"raum": run_raum(src, tgt, voxel)}
        if sg is not None:
            libs["small_gicp"] = run_small_gicp(sg, src, tgt, voxel)
        if o3d is not None:
            libs["open3d"] = run_open3d(o3d, src, tgt, voxel)
        for lib, ops in libs.items():
            n, ms = ops.pop("points"), ops.pop("preprocess")
            print(f"voxel {voxel} {lib:<10} preprocess -> {n} points: {ms:8.1f}")  # noqa: T201
            for name, f in ops.items():
                ms, tf = best_ms(f)
                print(f"voxel {voxel} {lib:<10} {name:<15} {ms:8.1f}   {errors(tf, truth)}")  # noqa: T201


if __name__ == "__main__":
    main()
