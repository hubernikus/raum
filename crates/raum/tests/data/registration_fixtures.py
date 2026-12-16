"""Write the small_gicp and Open3D reference fixture for crates/raum/tests/registration.rs.

Run with open3d 0.20 and small_gicp 1.0.1 on one thread, e.g. in a python:3.12-slim container
with libegl1 libgl1 libgomp1 libusb-1.0-0 libidn2-0 installed:

    pip install open3d==0.20.0 small_gicp==1.0.1 numpy
    OMP_NUM_THREADS=1 python registration_fixtures.py

The inputs come from splitmix64 with plain float64 arithmetic, so the Rust test rebuilds them
bit for bit: two independently sampled scans of a bumpy floor and two walls, the second moved
by TRUTH. registration.bin holds little-endian f64: the coordinate sums of both clouds (6),
then per case of CASES the row-major transform (16), iterations, inliers, fitness, inlier
RMSE, error and the row-major H (36); NaN where a library does not report a value.
"""
# ruff: noqa: INP001  # a standalone script, not part of a package

import math
from pathlib import Path

import numpy as np
import open3d as o3d
import small_gicp

N = 500
KNN = 10
MAX_DIST = 0.5
ITERATIONS = 100
VOXEL = 0.25
CASES = ["sg_icp", "sg_plane", "sg_gicp", "sg_vgicp", "o3d_p2p", "o3d_plane", "o3d_gicp"]
MASK = (1 << 64) - 1
# The shares of the floor and the first wall among the points.
FLOOR, WALL = 0.4, 0.7


class Rng:
    """splitmix64, as the Rust test's Rng."""

    def __init__(self, seed: int) -> None:
        """Start the stream at `seed`."""
        self.state = seed

    def unit(self) -> float:
        """Return a float64 uniform in [0, 1) from the top 53 bits."""
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return ((z ^ (z >> 31)) >> 11) / float(1 << 53)


def scan(seed: int) -> list[list[float]]:
    """Return N points on a bumpy floor and two walls with 4 mm of uniform noise."""
    rng = Rng(seed)
    out = []
    for _ in range(N):
        s, u, v = rng.unit(), 2.0 * rng.unit() - 1.0, rng.unit()
        if s < FLOOR:
            y = 2.0 * v - 1.0
            p = [u, y, 0.1 * u * u - 0.05 * y + 0.08 * u * y]
        elif s < WALL:
            p = [u, 1.0 + 0.1 * u * v - 0.05 * v * v, v]
        else:
            p = [1.0 + 0.07 * u * u - 0.1 * v, u, v]
        out.append([c + 0.004 * (rng.unit() - 0.5) for c in p])
    return out


def truth() -> tuple[list[list[float]], list[float]]:
    """Return the rotation of the unit quaternion (1, 0.02, -0.03, 0.05) and a translation."""
    w, x, y, z = 1.0, 0.02, -0.03, 0.05
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    r = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
    return r, [0.1, -0.05, 0.08]


def inputs() -> tuple[np.ndarray, np.ndarray]:
    """Return the source and the moved target, rounded to float32 as raum stores them."""
    r, t = truth()
    moved = [
        [r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2] + t[i] for i in range(3)] for p in scan(2)
    ]
    return tuple(np.array(c, dtype=np.float32).astype(np.float64) for c in (scan(1), moved))


def record(tf: np.ndarray, iterations: float, inliers: float, stats: list[float]) -> np.ndarray:
    """Pack one case; `stats` is fitness, RMSE, error and the 36 entries of H."""
    return np.concatenate([np.asarray(tf).ravel(), [iterations, inliers], stats])


def small_gicp_cases(src: np.ndarray, tgt: np.ndarray) -> list[np.ndarray]:
    """Run every small_gicp method with its defaults, Levenberg-Marquardt included."""
    s, t = small_gicp.PointCloud(src), small_gicp.PointCloud(tgt)
    for c in (s, t):
        small_gicp.estimate_normals_covariances(c, num_neighbors=KNN, num_threads=1)
    tree = small_gicp.KdTree(t, num_threads=1)
    vmap = small_gicp.GaussianVoxelMap(VOXEL)
    vmap.insert(t)
    common = {"max_correspondence_distance": MAX_DIST, "num_threads": 1}
    results = [
        small_gicp.align(t, s, tree, registration_type=kind, max_iterations=ITERATIONS, **common)
        for kind in ("ICP", "PLANE_ICP", "GICP")
    ]
    results.append(small_gicp.align(vmap, s, max_iterations=ITERATIONS, **common))
    return [
        record(
            r.T_target_source,
            r.iterations,
            r.num_inliers,
            [r.num_inliers / N, np.nan, r.error, *np.asarray(r.H).ravel()],
        )
        for r in results
    ]


def open3d_cases(src: np.ndarray, tgt: np.ndarray) -> list[np.ndarray]:
    """Run Open3D's point-to-point, point-to-plane and GICP, finding each iteration count."""
    reg = o3d.pipelines.registration
    s, t = (o3d.geometry.PointCloud(o3d.utility.Vector3dVector(c)) for c in (src, tgt))
    for c in (s, t):
        c.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(KNN))
    out = []
    for estimation, run in [
        (reg.TransformationEstimationPointToPoint(), reg.registration_icp),
        (reg.TransformationEstimationPointToPlane(), reg.registration_icp),
        (reg.TransformationEstimationForGeneralizedICP(1e-3), reg.registration_generalized_icp),
    ]:

        def align(k: int, estimation: object = estimation, run: object = run) -> object:
            criteria = reg.ICPConvergenceCriteria(1e-6, 1e-6, k)
            return run(s, t, MAX_DIST, np.eye(4), estimation, criteria)  # ty: ignore[call-non-callable]

        final = align(ITERATIONS)
        tf = np.asarray(final.transformation)
        # Open3D reports no iteration count: the fewest steps that reach the same transform,
        # up to the last-bit noise its reductions add from run to run.
        steps = next(
            k
            for k in range(1, ITERATIONS + 1)
            if np.allclose(align(k).transformation, tf, rtol=0, atol=1e-12)
        )
        stats = [final.fitness, final.inlier_rmse, np.nan, *[np.nan] * 36]
        out.append(record(tf, steps, len(final.correspondence_set), stats))
    return out


def main() -> None:
    """Write registration.bin next to this script."""
    src, tgt = inputs()
    data = np.concatenate(
        [src.sum(axis=0), tgt.sum(axis=0), *small_gicp_cases(src, tgt), *open3d_cases(src, tgt)]
    )
    (Path(__file__).parent / "registration.bin").write_bytes(data.astype("<f8").tobytes())


if __name__ == "__main__":
    main()
