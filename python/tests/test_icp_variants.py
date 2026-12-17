"""Symmetric ICP, colored ICP, NDT and degeneracy handling, with parity against Open3D."""

import numpy as np
import pytest

import raum
from raum.registration import icp

ANGLE = np.deg2rad(4.0)
TRUTH = np.array(
    [
        [np.cos(ANGLE), -np.sin(ANGLE), 0.0, 0.04],
        [np.sin(ANGLE), np.cos(ANGLE), 0.0, -0.03],
        [0.0, 0.0, 1.0, 0.02],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
MAX_DIST = 0.3
KNN = 10
# The shares of the floor and the first wall among the points.
FLOOR, WALL = 0.4, 0.7


def scene(n: int, seed: int) -> np.ndarray:
    """Return `n` points of a bumpy floor and two walls with 2 mm of noise, as float32."""
    rng = np.random.default_rng(seed)
    s, u, v = rng.random(n), rng.uniform(-1, 1, n), rng.random(n)
    y = 2 * v - 1
    floor = np.column_stack([u, y, 0.1 * u * u - 0.05 * y + 0.08 * u * y])
    wall = np.column_stack([u, 1.0 + 0.1 * u * v - 0.05 * v * v, v])
    side = np.column_stack([1.0 + 0.07 * u * u - 0.1 * v, u, v])
    on_floor, on_wall = (s < FLOOR)[:, None], (s < WALL)[:, None]
    p = np.where(on_floor, floor, np.where(on_wall, wall, side))
    return (p + rng.normal(0, 0.002, p.shape)).astype(np.float32)


def texture(p: np.ndarray) -> np.ndarray:
    """Return a smooth [N, 3] color fixed to the surface, in the frame of `p`."""
    p = p.astype(np.float64)
    r = 0.5 + 0.3 * np.sin(4 * p[:, 0]) * np.cos(3 * p[:, 1])
    g = 0.5 + 0.3 * np.cos(5 * p[:, 2] + p[:, 0])
    b = 0.5 + 0.2 * np.sin(3 * p[:, 1] - 2 * p[:, 2])
    return np.column_stack([r, g, b]).astype(np.float32)


def moved(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Return `p` mapped by the 4x4 `t`, as float32."""
    return (p.astype(np.float64) @ t[:3, :3].T + t[:3, 3]).astype(np.float32)


def make_cloud(p: np.ndarray, colors: np.ndarray) -> raum.PointCloud:
    """Return a cloud of `p` with `colors` and normals from KNN neighbors."""
    c = raum.PointCloud(p, colors=colors)
    c.estimate_normals(knn=KNN)
    return c


@pytest.fixture(scope="module")
def pair() -> tuple[raum.PointCloud, raum.PointCloud]:
    """Return independently sampled source and target scans, the target moved by TRUTH."""
    src, tgt = scene(3000, 1), scene(3000, 2)
    return make_cloud(src, texture(src)), make_cloud(moved(TRUTH, tgt), texture(tgt))


def errors(t: np.ndarray, want: np.ndarray) -> tuple[float, float]:
    """Return the rotation (degrees) and translation (meters) between two 4x4 transforms."""
    cos = (np.trace(t[:3, :3].T @ want[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1)))), float(
        np.linalg.norm(t[:3, 3] - want[:3, 3])
    )


@pytest.mark.parametrize("method", ["symmetric", "colored", "normal_distributions"])
@pytest.mark.parametrize("optimizer", ["gauss_newton", "levenberg_marquardt"])
def test_new_methods_register_the_scans(
    pair: tuple[raum.PointCloud, raum.PointCloud], method: str, optimizer: str
) -> None:
    """Every new method lands within the sampling noise of TRUTH."""
    src, tgt = pair
    r = icp(
        src,
        tgt,
        max_correspondence_distance=MAX_DIST,
        method=method,  # ty: ignore[invalid-argument-type]
        optimizer=optimizer,  # ty: ignore[invalid-argument-type]
        max_iterations=100,
        voxel_size=0.25,
        voxel_neighbors=7,
    )
    rot, trans = errors(r.transformation, TRUTH)
    tol = 0.5 if method == "normal_distributions" else 0.2
    assert r.converged
    assert rot < tol
    assert trans < tol / 50
    assert r.degenerate_directions == 0


def test_degeneracy_on_a_plane() -> None:
    """A plane leaves three directions free; the constrained steps never move along them."""
    rng = np.random.default_rng(3)
    p = np.column_stack([rng.uniform(-1, 1, (4000, 2)), np.zeros(4000)]).astype(np.float32)
    src, tgt = make_cloud(p, texture(p)), make_cloud(moved(TRUTH, p), texture(p))
    r = icp(
        src,
        tgt,
        max_correspondence_distance=MAX_DIST,
        method="point_to_plane",
        max_iterations=100,
        degeneracy_threshold=1e-3,
    )
    free = 3  # the two slides and the spin within the plane
    assert r.degenerate_directions == free
    assert r.transformation[:3, :3] == pytest.approx(np.eye(3), abs=1e-9)
    assert r.transformation[:3, 3] == pytest.approx([0, 0, 0.02], abs=1e-6)
    plain = icp(src, tgt, max_correspondence_distance=MAX_DIST, method="point_to_plane")
    assert plain.degenerate_directions == 0
    # The texture constrains what the geometry does not.
    colored = icp(src, tgt, max_correspondence_distance=MAX_DIST, method="colored")
    assert errors(colored.transformation, TRUTH) == pytest.approx((0, 0), abs=1e-5)


def test_bad_input_raises(pair: tuple[raum.PointCloud, raum.PointCloud]) -> None:
    """Out-of-range weights and thresholds and missing attributes raise."""
    src, tgt = pair
    with pytest.raises(ValueError, match="lambda_geometric"):
        icp(src, tgt, max_correspondence_distance=MAX_DIST, method="colored", lambda_geometric=1.5)
    with pytest.raises(ValueError, match="degeneracy_threshold"):
        icp(src, tgt, max_correspondence_distance=MAX_DIST, degeneracy_threshold=1.0)
    with pytest.raises(TypeError, match="degeneracy_threshold"):
        icp(src, tgt, max_correspondence_distance=MAX_DIST, degeneracy_threshold=True)
    with pytest.raises(ValueError, match="closed-form"):
        icp(
            src,
            tgt,
            max_correspondence_distance=MAX_DIST,
            optimizer="closed_form",
            degeneracy_threshold=0.1,
        )
    bare = raum.PointCloud(src.positions)
    with pytest.raises(ValueError, match="estimate them first"):
        icp(bare, tgt, max_correspondence_distance=MAX_DIST, method="symmetric")
    with pytest.raises(ValueError, match="estimate them first"):
        icp(bare, tgt, max_correspondence_distance=MAX_DIST, method="colored")
    with pytest.raises(ValueError, match="unknown method"):
        icp(src, tgt, max_correspondence_distance=MAX_DIST, method="pcl")  # ty: ignore[invalid-argument-type]
    # NDT needs no attributes.
    assert icp(
        bare, bare, max_correspondence_distance=MAX_DIST, method="normal_distributions"
    ).converged


def o3d_cloud(c: raum.PointCloud) -> object:
    """Return an Open3D cloud with the positions, normals and colors of `c`."""
    o3d = pytest.importorskip("open3d")
    out = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(c.positions.astype(np.float64)))
    normals, colors = c.normals, c.colors
    assert normals is not None
    assert colors is not None
    out.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
    out.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    return out


@pytest.mark.parametrize("method", ["symmetric", "colored"])
def test_parity_with_open3d(pair: tuple[raum.PointCloud, raum.PointCloud], method: str) -> None:
    """Raum reaches Open3D's optimum of symmetric and colored ICP on noisy scans.

    Both take the same normals and colors. Their steps differ, and at the default 1e-6 the
    RMSE criterion stops either up to 0.02 degrees short of the optimum, so both run to 1e-10.
    """
    o3d = pytest.importorskip("open3d")
    reg = o3d.pipelines.registration
    src, tgt = pair
    tight = 1e-10
    criteria = reg.ICPConvergenceCriteria(tight, tight, 100)
    s, t = o3d_cloud(src), o3d_cloud(tgt)
    if method == "symmetric":
        want = reg.registration_symmetric_icp(s, t, MAX_DIST, np.eye(4), criteria=criteria)
    else:
        est = reg.TransformationEstimationForColoredICP(0.968)
        want = reg.registration_colored_icp(s, t, MAX_DIST, np.eye(4), est, criteria)
    got = icp(
        src,
        tgt,
        max_correspondence_distance=MAX_DIST,
        method="symmetric" if method == "symmetric" else "colored",
        max_iterations=100,
        rotation_epsilon=0.0,
        translation_epsilon=0.0,
        relative_fitness=tight,
        relative_rmse=tight,
    )
    rot, trans = errors(got.transformation, np.asarray(want.transformation))
    assert (rot, trans) == pytest.approx((0, 0), abs=1e-9)
    assert got.num_inliers == len(want.correspondence_set)
    assert got.inlier_rmse == pytest.approx(want.inlier_rmse, rel=1e-6)


def test_ndt_matches_open3d_accuracy(pair: tuple[raum.PointCloud, raum.PointCloud]) -> None:
    """NDT lands as close to TRUTH as Open3D's, whose grid and sums differ (raum.registration)."""
    o3d = pytest.importorskip("open3d")
    reg = o3d.pipelines.registration
    src, tgt = pair
    voxel = 0.25
    option = reg.NormalDistributionsTransformOption(voxel_size=voxel, max_iteration=100)
    want = reg.registration_ndt(o3d_cloud(src), o3d_cloud(tgt), option, np.eye(4))
    got = icp(
        src,
        tgt,
        max_correspondence_distance=MAX_DIST,
        method="normal_distributions",
        voxel_size=voxel,
        voxel_neighbors=7,
        max_iterations=100,
    )
    raum_rot, raum_trans = errors(got.transformation, TRUTH)
    o3d_rot, o3d_trans = errors(np.asarray(want.transformation), TRUTH)
    assert raum_rot < max(2 * o3d_rot, 0.2)
    assert raum_trans < max(2 * o3d_trans, 0.004)
