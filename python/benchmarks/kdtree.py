"""Time raum.KdTree against scipy's cKDTree and Open3D, when those are installed.

Usage: python python/benchmarks/kdtree.py [threads]  (default: all cores).
Uniform random points in a unit cube, 100k random queries, best of three runs.
Open3D's KDTreeFlann has no batch query, so it runs a Python loop over 10k queries and is
scaled to 100k; Open3D's tensor NearestNeighborSearch is batched.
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

import raum  # noqa: E402 -- after the thread settings


def optional(name: str) -> Any:  # noqa: ANN401 -- the reference libraries are untyped
    """Return the module `name`, or None when it is not installed."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def best_ms(f: Callable[[], object]) -> float:
    """Return the best of three runs of `f` in milliseconds."""
    times = []
    for _ in range(3):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times) * 1e3


def main() -> None:
    """Print one line per library and operation."""
    rng = np.random.default_rng(0)
    pts = rng.random((1_000_000, 3), dtype=np.float32)
    qs = rng.random((100_000, 3), dtype=np.float32)
    r = float((30 * 3 / (4 * np.pi * len(pts))) ** (1 / 3))
    rows: dict[str, dict[str, Callable[[], object]]] = {}

    tree = raum.KdTree(pts)
    rows["raum"] = {
        "build": lambda: raum.KdTree(pts),
        **{f"knn k={k}": lambda k=k: tree.knn(qs, k) for k in (1, 10, 30)},
        "radius": lambda: tree.radius(qs, r),
    }

    spatial = optional("scipy.spatial")
    if spatial is not None:
        ck = spatial.cKDTree(pts)
        rows["scipy cKDTree"] = {
            "build": lambda: spatial.cKDTree(pts),
            **{f"knn k={k}": lambda k=k: ck.query(qs, k, workers=THREADS) for k in (1, 10, 30)},
            "radius": lambda: ck.query_ball_point(qs, r, workers=THREADS, return_sorted=True),
        }

    o3d = optional("open3d")
    if o3d is not None:
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
        flann = o3d.geometry.KDTreeFlann(cloud)
        few = qs[:10_000].astype(np.float64)

        def loop(search: Callable[[np.ndarray], object]) -> Callable[[], object]:
            return lambda: [search(q) for q in few]

        scale = len(qs) / len(few)
        rows["open3d KDTreeFlann (x10 of 10k)"] = {
            "build": lambda: o3d.geometry.KDTreeFlann(cloud),
            **{
                f"knn k={k}": loop(lambda q, k=k: flann.search_knn_vector_3d(q, k))
                for k in (1, 10, 30)
            },
            "radius": loop(lambda q: flann.search_radius_vector_3d(q, r)),
        }
        tpts, tqs = o3d.core.Tensor(pts), o3d.core.Tensor(qs)
        nns = o3d.core.nns.NearestNeighborSearch(tpts)
        nns.knn_index()
        hybrid = o3d.core.nns.NearestNeighborSearch(tpts)
        hybrid.fixed_radius_index(r)

        def knn_index() -> None:
            o3d.core.nns.NearestNeighborSearch(tpts).knn_index()

        rows["open3d tensor NNS"] = {
            "build": knn_index,
            **{f"knn k={k}": lambda k=k: nns.knn_search(tqs, k) for k in (1, 10, 30)},
            "radius": lambda: hybrid.fixed_radius_search(tqs, r, sort=True),
        }
    else:
        scale = 1.0

    print(f"1M points, 100k queries, {THREADS} threads, ms (best of 3)")  # noqa: T201
    for lib, ops in rows.items():
        factor = scale if lib.startswith("open3d KDTreeFlann") else 1.0
        cells = [
            f"{name} {best_ms(f) * (1.0 if name == 'build' else factor):8.1f}"
            for name, f in ops.items()
        ]
        print(f"{lib:<32}", "  ".join(cells))  # noqa: T201


if __name__ == "__main__":
    main()
