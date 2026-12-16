"""Write the Open3D and small_gicp reference fixtures for crates/raum/tests/features.rs.

Run with open3d 0.20 and small_gicp 1.0.1, e.g. in a python:3.12-slim container with
libegl1 libgl1 libgomp1 libusb-1.0-0 libidn2-0 installed:

    pip install open3d==0.20.0 small_gicp==1.0.1 numpy
    python features_fixtures.py

Each file holds 200 records of 27 little-endian f32: position (3), Open3D normal (3),
Open3D covariance (9, row-major), Open3D oriented normal (3), small_gicp covariance (9).
"""
# ruff: noqa: INP001  # a standalone script, not part of a package

from pathlib import Path

import numpy as np
import open3d as o3d
import small_gicp

N = 200
SGICP_K = 15


def references(
    points: np.ndarray, search: o3d.geometry.KDTreeSearchParam, orient: str
) -> np.ndarray:
    """Compute the reference values for `points`, one record per point."""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.estimate_normals(search)
    normals = np.asarray(pcd.normals).copy()
    if orient == "consistent":
        pcd.orient_normals_consistent_tangent_plane(SGICP_K)
    else:
        pcd.orient_normals_towards_camera_location([0.0, 0.0, 5.0])
    cov = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cov.estimate_covariances(search)
    sg = small_gicp.PointCloud(points)
    small_gicp.estimate_covariances(sg, num_neighbors=SGICP_K)
    return np.hstack(
        [
            points,
            normals,
            np.asarray(cov.covariances).reshape(N, 9),
            np.asarray(pcd.normals),
            np.asarray(sg.covs())[:, :3, :3].reshape(N, 9),
        ]
    )


def main() -> None:
    """Write the fixtures next to this script."""
    rng = np.random.default_rng(7)
    sphere = rng.normal(size=(N, 3))
    sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
    sphere *= 1.0 + 0.005 * rng.normal(size=(N, 1))
    # Denser along x than along y.
    xy = rng.uniform(-1.0, 1.0, size=(N, 2)) * [0.5, 1.5]
    wave = np.column_stack([xy, 0.1 * np.sin(3.0 * xy[:, 0]) * np.cos(2.0 * xy[:, 1])])
    out = Path(__file__).parent
    for name, points, search, orient in [
        ("sphere", sphere, o3d.geometry.KDTreeSearchParamKNN(15), "consistent"),
        ("wave", wave, o3d.geometry.KDTreeSearchParamHybrid(0.3, 20), "camera"),
    ]:
        # raum stores f32, so the references see the same rounded points.
        exact = points.astype(np.float32).astype(np.float64)
        data = references(exact, search, orient).astype("<f4")
        (out / f"features_{name}.bin").write_bytes(data.tobytes())


if __name__ == "__main__":
    main()
