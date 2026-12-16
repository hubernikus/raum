"""Write the Open3D and small_gicp reference fixtures for crates/raum/tests/filter.rs.

Run with open3d 0.20 and small_gicp 1.0.1, e.g. in a python:3.12-slim container with
libegl1 libgl1 libgomp1 libusb-1.0-0 libidn2-0 installed:

    pip install open3d==0.20.0 small_gicp==1.0.1 numpy
    python filter_fixtures.py

The inputs come from splitmix64, which the Rust test reproduces bit for bit, so only the
outputs are stored, as little-endian files:
- filter_voxel.bin: per Open3D voxel 18 f32 (centroid, mean normal, mean colour, mean
  covariance row-major), then per small_gicp voxel 3 f32 (centroid), the same voxels.
- filter_masks.bin: 4 x N u8 keep masks: statistical outliers, radius outliers, axis-aligned
  crop, oriented crop.
"""
# ruff: noqa: INP001  # a standalone script, not part of a package

from pathlib import Path

import numpy as np
import open3d as o3d
import small_gicp

N = 200
MASK = (1 << 64) - 1
VOXEL = 0.5
SOR_K, SOR_STD = 10, 0.5
RADIUS_MIN, RADIUS = 4, 0.15
BOX_MIN, BOX_MAX = [0.2, 0.1, 0.3], [0.8, 0.9, 0.7]
OBB_CENTER, OBB_AXIS_ANGLE, OBB_EXTENT = [0.5, 0.5, 0.5], [0.3, -0.5, 0.8], [0.6, 0.4, 0.8]
# Inputs must stay this far from every decision boundary, where f32 and f64 rounding differ.
MARGIN, OBB_MARGIN = 1e-6, 1e-4


class Rng:
    """splitmix64, as the Rust test's `Rng`."""

    def __init__(self, seed: int) -> None:
        """Start at `seed`."""
        self.state = seed

    def unit(self) -> float:
        """Uniform in [0, 1) from the top 53 bits."""
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return ((z ^ (z >> 31)) >> 11) / float(1 << 53)

    def rows(self, n: int, width: int, lo: float, scale: float) -> np.ndarray:
        """`n` rows of `lo + scale * unit()` rounded to f32, row by row."""
        return np.array(
            [[lo + scale * self.unit() for _ in range(width)] for _ in range(n)], np.float32
        ).astype(np.float64)


def check_clear(gaps: np.ndarray, margin: float, what: str) -> None:
    """Fail when a gap to a decision boundary is within `margin`."""
    if np.abs(gaps).min() <= margin:
        msg = f"{what} lies within {margin} of its decision boundary"
        raise ValueError(msg)


def voxel_inputs() -> tuple[np.ndarray, ...]:
    """Points in [0.25, 1.25)^3 with the minimum at 0.25, so Open3D's grid starts at 0."""
    rng = Rng(11)
    points = rng.rows(N, 3, 0.25, 1.0)
    points[0] = 0.25
    normals = rng.rows(N, 3, -1.0, 2.0)
    colors = rng.rows(N, 3, 0.0, 1.0)
    upper = rng.rows(N, 6, -1.0, 2.0)
    i, j = np.triu_indices(3)
    covs = np.zeros((N, 3, 3))
    covs[:, i, j] = upper
    covs[:, j, i] = upper
    return points, normals, colors, covs


def outlier_inputs() -> np.ndarray:
    """190 points in the unit cube and 10 near one corner, in [1, 1.5)^3."""
    rng = Rng(23)
    return np.vstack([rng.rows(N - 10, 3, 0.0, 1.0), rng.rows(10, 3, 1.0, 0.5)])


def voxel_fixture() -> bytes:
    """Open3D's and small_gicp's downsampled voxels."""
    points, normals, colors, covs = voxel_inputs()
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.normals = o3d.utility.Vector3dVector(normals)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    pcd.covariances = o3d.utility.Matrix3dVector(covs)
    down = pcd.voxel_down_sample(VOXEL)
    m = len(down.points)
    o3d_rows = np.hstack(
        [
            np.asarray(down.points),
            np.asarray(down.normals),
            np.asarray(down.colors),
            np.asarray(down.covariances).reshape(m, 9),
        ]
    )
    sg = small_gicp.voxelgrid_sampling(points, VOXEL).points()[:, :3]
    if len(sg) != m:
        msg = f"Open3D has {m} voxels, small_gicp {len(sg)}"
        raise ValueError(msg)
    return o3d_rows.astype("<f4").tobytes() + sg.astype("<f4").tobytes()


def masks_fixture() -> bytes:
    """Keep masks of the outlier filters and the crops, checked to be clear of ties."""
    points = outlier_inputs()
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    dist = np.linalg.norm(points[:, None] - points[None], axis=2)
    check_clear(dist - RADIUS, MARGIN, "a distance")

    mean = np.sort(dist, axis=1)[:, :SOR_K].mean(axis=1)
    threshold = mean.mean() + SOR_STD * mean.std(ddof=1)
    check_clear(mean - threshold, MARGIN, "a mean distance")

    rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(OBB_AXIS_ANGLE)
    local = np.abs((points - OBB_CENTER) @ rotation) - np.array(OBB_EXTENT) / 2
    check_clear(local, OBB_MARGIN, "a point")
    check_clear(points - BOX_MIN, MARGIN, "a point")
    check_clear(points - BOX_MAX, MARGIN, "a point")

    aabb = o3d.geometry.AxisAlignedBoundingBox(BOX_MIN, BOX_MAX)
    obb = o3d.geometry.OrientedBoundingBox(OBB_CENTER, rotation, OBB_EXTENT)
    kept = [
        pcd.remove_statistical_outlier(SOR_K, SOR_STD)[1],
        pcd.remove_radius_outlier(RADIUS_MIN, RADIUS)[1],
        aabb.get_point_indices_within_bounding_box(pcd.points),
        obb.get_point_indices_within_bounding_box(pcd.points),
    ]
    masks = np.zeros((len(kept), N), np.uint8)
    for row, idx in zip(masks, kept, strict=True):
        row[idx] = 1
    return masks.tobytes()


def main() -> None:
    """Write the fixtures next to this script."""
    out = Path(__file__).parent
    (out / "filter_voxel.bin").write_bytes(voxel_fixture())
    (out / "filter_masks.bin").write_bytes(masks_fixture())


if __name__ == "__main__":
    main()
