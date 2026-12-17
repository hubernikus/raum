"""Benchmark datasets: synthetic generators and real scans downloaded on demand.

Real data is fetched into `RAUM_BENCH_CACHE` (default `~/.cache/raum-bench`), checked against a
pinned sha256 and converted once to a `.npz` there; nothing is stored in the repository.
"""

import hashlib
import importlib
import os
import shutil
import tarfile
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

CACHE = Path(os.environ.get("RAUM_BENCH_CACHE", Path.home() / ".cache" / "raum-bench"))
SEED = 0
# Per blocking socket operation, so a stalled server fails the run instead of hanging it.
TIMEOUT_S = 60


@dataclass(frozen=True)
class Data:
    """A cloud, or a registration pair whose source is `points`.

    `t_target_source` is the 4x4 ground truth that maps source points into the target frame.
    `voxel_m` is the dataset's downsampling resolution, used by the filter and registration tasks.
    `colors` and `target_colors` are `[N, 3]` colors in [0, 1] of a colored pair, else None.
    """

    name: str
    points: NDArray[np.float32]
    voxel_m: float
    target: NDArray[np.float32] | None = None
    t_target_source: NDArray[np.float64] | None = None
    colors: NDArray[np.float32] | None = None
    target_colors: NDArray[np.float32] | None = None
    # The ground-truth cluster of each point, -1 for noise; only clustering datasets have it.
    labels: NDArray[np.int64] | None = None

    @property
    def is_pair(self) -> bool:
        """Whether this is a registration pair."""
        return self.target is not None

    @property
    def diagonal_m(self) -> float:
        """The diagonal of the bounding box of `points`."""
        return float(np.linalg.norm(self.points.max(0) - self.points.min(0)))


def rotation(axis: NDArray[np.float64], angle_deg: float) -> NDArray[np.float64]:
    """Return the 3x3 rotation by `angle_deg` about `axis` (Rodrigues)."""
    k = axis / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(angle_deg)
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * kx @ kx


def transform(t: NDArray[np.float64], points: NDArray[np.float32]) -> NDArray[np.float32]:
    """`points` mapped by the 4x4 transform `t`, computed in float64."""
    return (points.astype(np.float64) @ t[:3, :3].T + t[:3, 3]).astype(np.float32)


def voxel_centroids(points: NDArray[np.float32], voxel_m: float) -> NDArray[np.float32]:
    """Return the centroid of each occupied voxel, the same input for every library."""
    return voxel_means(points, points, voxel_m)


def voxel_means(
    points: NDArray[np.float32], values: NDArray[np.float32], voxel_m: float
) -> NDArray[np.float32]:
    """Return the mean of the `[N, 3]` `values` of the points in each occupied voxel."""
    _, inverse, counts = np.unique(
        np.floor(points / voxel_m).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse.ravel(), values)
    return (sums / counts[:, None]).astype(np.float32)


def texture(points: NDArray[np.float32]) -> NDArray[np.float32]:
    """Return smooth colors in [0, 1] painted on the room, a function of the room position."""
    p = points.astype(np.float64)
    r = 0.5 + 0.4 * np.sin(1.3 * p[:, 0]) * np.cos(1.1 * p[:, 1])
    g = 0.5 + 0.4 * np.cos(1.7 * p[:, 2] + 0.5 * p[:, 0])
    b = 0.5 + 0.4 * np.sin(0.9 * p[:, 1] - 1.2 * p[:, 2])
    return np.column_stack([r, g, b]).astype(np.float32)


def sphere(n: int) -> Data:
    """`n` points on the unit sphere with 1 mm Gaussian noise."""
    rng = np.random.default_rng(SEED)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return Data("sphere", (v + rng.normal(0, 1e-3, v.shape)).astype(np.float32), 0.02)


def plane(n: int) -> Data:
    """`n` points on a 2 m square with 1 mm Gaussian noise across it."""
    rng = np.random.default_rng(SEED)
    p = np.column_stack([rng.uniform(-1, 1, (n, 2)), rng.normal(0, 1e-3, n)])
    return Data("plane", p.astype(np.float32), 0.02)


def room(n: int, rng: np.random.Generator) -> NDArray[np.float32]:
    """`n` points of a 10 x 8 x 3 m room with a 1 m ball, like a lidar scan of it.

    1 cm Gaussian noise on every point and 1 % uniform outliers in the room's volume.
    """
    size = np.array([10.0, 8.0, 3.0])
    # Each face as an origin and two edge vectors; the ball is the last entry.
    faces = [
        (np.eye(3)[axis] * offset, *(np.eye(3)[[(axis + 1) % 3, (axis + 2) % 3]] * size))
        for axis in range(3)
        for offset in (0.0, size[axis])
    ]
    areas = [np.linalg.norm(np.cross(u, v)) for _, u, v in faces] + [4 * np.pi]
    counts = rng.multinomial(n - n // 100, np.array(areas) / sum(areas))
    parts = [
        o + rng.random((c, 1)) * u + rng.random((c, 1)) * v
        for (o, u, v), c in zip(faces, counts[:-1], strict=True)
    ]
    ball = rng.normal(size=(counts[-1], 3))
    parts.append(ball / np.linalg.norm(ball, axis=1, keepdims=True) + [5.0, 4.0, 1.0])
    p = np.concatenate(parts)
    p += rng.normal(0, 0.01, p.shape)
    p = np.concatenate([p, rng.random((n // 100, 3)) * size])
    return rng.permutation(p).astype(np.float32)


def scan(n: int) -> Data:
    """`n` points of the synthetic room."""
    return Data("scan", room(n, np.random.default_rng(SEED)), 0.1)


def scan_pair(n: int) -> Data:
    """Two independent samplings of the room, overlapping in 4 of its 10 m, moved by 10 degrees.

    Both are colored by `texture`, which moves with the room.
    """
    rng = np.random.default_rng(SEED)
    target, source = room(n, rng), room(n, rng)
    target, source = target[target[:, 0] < 7], source[source[:, 0] > 3]  # noqa: PLR2004 -- the overlap
    t = np.eye(4)
    t[:3, :3] = rotation(np.array([0.2, 0.3, 1.0]), 10.0)
    t[:3, 3] = [0.5, -0.3, 0.1]
    moved = transform(np.linalg.inv(t), source)
    return Data("scan_pair", moved, 0.1, target, t, texture(source), texture(target))


# Primitive scenes of the segmentation tasks, with raum.segment's parameter layout.
PRIMITIVES: dict[str, list[float]] = {
    "plane": [0.0, 0.6, 0.8, -0.5],
    "sphere": [0.5, -0.2, 1.0, 0.7],
    "cylinder": [0.2, 0.1, 0.0, 0.0, 0.6, 0.8, 0.4],
    "cone": [0.1, 0.2, -0.5, 0.6, 0.0, 0.8, 0.5],
    "torus": [0.3, -0.1, 0.2, 0.0, 0.6, 0.8, 1.0, 0.25],
}


@dataclass(frozen=True)
class Scene:
    """Points of one primitive followed by outliers; the first `surface` points are its inliers."""

    kind: str
    params: NDArray[np.float64]
    points: NDArray[np.float32]
    surface: int


def _frame(axis: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return two unit vectors perpendicular to the unit `axis` and to each other."""
    e1 = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])  # noqa: PLR2004 -- any non-parallel helper
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(axis, e1)


def primitive_scene(kind: str, n: int, noise_m: float = 0.002, outliers: float = 0.25) -> Scene:
    """Return a scene of `n` points of the primitive `kind` of PRIMITIVES, then outliers.

    The points have Gaussian noise `noise_m` along the normal; `outliers * n` uniform points
    in the 4 m cube around the origin follow. Plane: a 2 m square; cylinder: 2 m long; cone:
    0.5 to 2 m from the apex; sphere and torus: whole.
    """
    rng = np.random.default_rng(SEED)
    q = np.array(PRIMITIVES[kind])
    u, v = rng.random(n)[:, None], rng.random(n)[:, None]
    turn = 2 * np.pi * u
    if kind == "plane":
        e1, e2 = _frame(q[:3])
        normal = np.broadcast_to(q[:3], (n, 3))
        pts = -q[3] * q[:3] + (2 * u - 1) * e1 + (2 * v - 1) * e2
    elif kind == "sphere":
        z = 2 * u - 1
        ring = np.sqrt(1 - z**2)
        normal = np.hstack([ring * np.cos(2 * np.pi * v), ring * np.sin(2 * np.pi * v), z])
        pts = q[:3] + q[3] * normal
    else:
        e1, e2 = _frame(q[3:6])
        radial = np.cos(turn) * e1 + np.sin(turn) * e2
        if kind == "cylinder":
            normal = radial
            pts = q[:3] + q[6] * radial + (2 * v - 1) * q[3:6]
        elif kind == "cone":
            s, c = np.sin(q[6]), np.cos(q[6])
            normal = c * radial - s * q[3:6]
            pts = q[:3] + (0.5 + 1.5 * v) * (c * q[3:6] + s * radial)
        else:
            tube = 2 * np.pi * v
            normal = np.cos(tube) * radial + np.sin(tube) * q[3:6]
            pts = q[:3] + q[6] * radial + q[7] * normal
    pts = pts + rng.normal(0, noise_m, (n, 1)) * normal
    noise = rng.uniform(-2, 2, (int(outliers * n), 3))
    return Scene(kind, q, np.vstack([pts, noise]).astype(np.float32), n)


def _angle_deg(a: NDArray[np.float64], b: NDArray[np.float64], *, signed: bool = False) -> float:
    cos = float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cos if signed else abs(cos), -1.0, 1.0))))


def _line_distance(p: NDArray[np.float64], q: NDArray[np.float64], d: NDArray[np.float64]) -> float:
    """Return the distance from `p` to the line through `q` along `d`."""
    return float(np.linalg.norm(np.cross(p - q, d)) / np.linalg.norm(d))


def primitive_errors(scene: Scene, params: NDArray[np.float64]) -> dict[str, float]:
    """Return the parameter errors of the estimate `params` of the scene's primitive.

    Angles between axes in degrees (a cone's axis signed, the others up to sign), distances and
    radii in meters: plane normal angle and offset; sphere center and radius; cylinder axis
    angle, axis distance from the true axis point and radius; cone apex, axis angle and
    half-angle; torus center, axis angle and both radii.
    """
    p, q = np.asarray(params, dtype=np.float64), scene.params
    if scene.kind == "plane":
        sign = 1.0 if np.dot(p[:3], q[:3]) >= 0 else -1.0
        return {"angle_deg": _angle_deg(p[:3], q[:3]), "offset_m": abs(sign * p[3] - q[3])}
    if scene.kind == "sphere":
        return {"center_m": float(np.linalg.norm(p[:3] - q[:3])), "radius_m": abs(p[3] - q[3])}
    out = {"angle_deg": _angle_deg(p[3:6], q[3:6], signed=scene.kind == "cone")}
    if scene.kind == "cylinder":
        out |= {"axis_m": _line_distance(q[:3], p[:3], p[3:6]), "radius_m": abs(p[6] - q[6])}
    elif scene.kind == "cone":
        out |= {
            "apex_m": float(np.linalg.norm(p[:3] - q[:3])),
            "half_angle_deg": float(np.degrees(abs(p[6] - q[6]))),
        }
    else:
        out |= {
            "center_m": float(np.linalg.norm(p[:3] - q[:3])),
            "major_m": abs(p[6] - q[6]),
            "minor_m": abs(p[7] - q[7]),
        }
    return out


def inlier_f1(scene: Scene, inliers: NDArray[np.int64]) -> float:
    """Return the F1 score of `inliers` against the scene's surface points."""
    hits = int(np.count_nonzero(np.asarray(inliers) < scene.surface))
    return 2 * hits / (len(inliers) + scene.surface) if len(inliers) else 0.0


# scikit-learn's HDBSCAN is quadratic in the points, so the clustering data stays small.
BLOBS_POINTS_MAX = 20_000


def blobs(n: int) -> Data:
    """At most BLOBS_POINTS_MAX points: 8 Gaussian blobs and 5 % uniform noise, with labels.

    The blobs have widths of 0.1 to 0.5 m and centers in a 10 m cube; the noise fills a 12 m one.
    """
    n = min(n, BLOBS_POINTS_MAX)
    rng = np.random.default_rng(SEED)
    centers, widths = rng.uniform(-5, 5, (8, 3)), rng.uniform(0.1, 0.5, 8)
    labels = rng.integers(0, 8, n)
    points = centers[labels] + rng.normal(size=(n, 3)) * widths[labels, None]
    noise = n // 20
    points[:noise] = rng.uniform(-6, 6, (noise, 3))
    labels[:noise] = -1
    return Data("blobs", points.astype(np.float32), 0.1, labels=labels)


@dataclass(frozen=True)
class Download:
    """A file to fetch and the sha256 it must have."""

    url: str
    sha256: str


STANFORD = "https://graphics.stanford.edu/pub/3Dscanrep"
BUNNY = Download(
    f"{STANFORD}/bunny.tar.gz", "a5720bd96d158df403d153381b8411a727a1d73cff2f33dc9b212d6f75455b84"
)
DRAGON = Download(
    f"{STANFORD}/dragon/dragon_recon.tar.gz",
    "74ac1d90989c9b1732edee82d57e9ce71452144cf4355f108d8c9c616d28d02f",
)
SMALL_GICP = "https://raw.githubusercontent.com/koide3/small_gicp/a8f2a42d4e022d5afd0b815ee2e2acb7dd479519/data"
LIDAR = [
    Download(f"{SMALL_GICP}/{name}", sha)
    for name, sha in [
        ("source.ply", "f94fd33a33121dcc24d47e61d8cdbe75e6ecdad8bff1df176735cc6872967b82"),
        ("target.ply", "e754d477ebaebba42a0e036e856f6bfdca964e8e092d3f823b5b45427bec3445"),
        ("T_target_source.txt", "2c053402ed7b40d6da353395e4ccb4e40ee5e7d44397ef06e4c61cd674204add"),
    ]
]
MATCH = "http://3dvision.princeton.edu/projects/2016/3DMatch/downloads/scene-fragments"
KITCHEN = Download(
    f"{MATCH}/7-scenes-redkitchen.zip",
    "7cb9a1c9236e6833e910692b1d3f572b970c3fc3493e7641c28f1a45841fa51c",
)
KITCHEN_GT = Download(
    f"{MATCH}/7-scenes-redkitchen-evaluation.zip",
    "ff3eaa243025a0cdf6dd1ca5364a726acf7c08b36444e49c685e1f014bc4f16e",
)


def sha256(path: Path) -> str:
    """Return the hex sha256 of the file at `path`."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(d: Download) -> Path:
    """Return the cached file of `d`, downloaded and checked first if needed.

    Raises ValueError when the file's sha256 is not the pinned one; the file is then renamed to
    `.bad` for inspection and never used.
    """
    path = CACHE / "downloads" / d.sha256[:16] / d.url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        if not d.url.startswith(("https://", "http://")):
            msg = f"refusing to fetch {d.url}"
            raise ValueError(msg)
        with (
            urllib.request.urlopen(d.url, timeout=TIMEOUT_S) as r,  # noqa: S310 -- scheme checked above
            part.open("wb") as f,
        ):
            shutil.copyfileobj(r, f)
        part.rename(path)
    if (got := sha256(path)) != d.sha256:
        bad = path.rename(path.with_suffix(".bad"))
        msg = f"{d.url}: sha256 {got} is not the pinned {d.sha256}; moved to {bad}"
        raise ValueError(msg)
    return path


def member(archive: Path, name: str) -> Path:
    """Extract the file `name` of a tar or zip `archive` next to it, under its base name."""
    out = archive.parent / Path(name).name
    if not out.exists():
        # Through a temporary name, so an interrupted extraction is never taken as the file.
        part = out.with_name(f"{out.name}.part")
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z, z.open(name) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        else:
            with tarfile.open(archive) as t:
                src = t.extractfile(name)
                if src is None:
                    msg = f"{name} is not a file in {archive}"
                    raise ValueError(msg)
                with src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        part.rename(out)
    return out


def ply(path: Path) -> NDArray[np.float32]:
    """Read the vertex positions of a PLY file with Open3D, so raum never loads its inputs."""
    # Imported here, as only real datasets need it, and by name, as only the bench image has it.
    o3d = importlib.import_module("open3d")
    return np.asarray(o3d.io.read_point_cloud(path).points, dtype=np.float32)


def pose(t_xyz: list[float], q_xyzw: list[float]) -> NDArray[np.float64]:
    """Return the 4x4 transform of a translation and a unit quaternion."""
    x, y, z, w = q_xyzw
    t = np.eye(4)
    t[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    t[:3, 3] = t_xyz
    return t


def bunny() -> Data:
    """Load the Stanford bunny reconstruction, 35947 points."""
    return Data("bunny", ply(member(fetch(BUNNY), "bunny/reconstruction/bun_zipper.ply")), 0.002)


def bunny_pair() -> Data:
    """Range scans bun045 (source) and bun000 (target) of the bunny, aligned by bun.conf."""
    tar = fetch(BUNNY)
    poses = {}
    for line in member(tar, "bunny/data/bun.conf").read_text().splitlines():
        if line.startswith("bmesh"):
            _, name, *fields = line.split()
            tx, ty, tz, qx, qy, qz, qw = map(float, fields)
            # The quaternion is the conjugate of (x, y, z, w): only that aligns the scans to
            # 0.3 mm, against 3 cm as written.
            poses[name] = pose([tx, ty, tz], [-qx, -qy, -qz, qw])
    source, target = (ply(member(tar, f"bunny/data/{n}")) for n in ("bun045.ply", "bun000.ply"))
    t = np.linalg.inv(poses["bun000.ply"]) @ poses["bun045.ply"]
    return Data("bunny_pair", source, 0.002, target, t)


def dragon() -> Data:
    """Load the Stanford dragon reconstruction, 437645 points."""
    tar = fetch(DRAGON)
    return Data("dragon", ply(member(tar, "dragon_recon/dragon_vrip.ply")), 0.002)


def lidar_pair() -> Data:
    """Load the outdoor lidar pair of small_gicp's tests with its ground truth T_target_source."""
    source, target, gt = (fetch(d) for d in LIDAR)
    t = np.loadtxt(gt).reshape(4, 4)
    return Data("lidar_pair", ply(source), 0.25, ply(target), t)


def kitchen_pair() -> Data:
    """3DMatch 7-scenes-redkitchen fragments 1 (source) and 0 (target) with their gt.log pose."""
    frags = fetch(KITCHEN)
    log = member(fetch(KITCHEN_GT), "7-scenes-redkitchen-evaluation/gt.log").read_text().split()
    # Entries of 3 header and 16 matrix numbers; the first is the pair (0, 1).
    if log[:2] != ["0", "1"]:
        msg = "gt.log does not start with the pair (0, 1)"
        raise ValueError(msg)
    t = np.array(log[3:19], dtype=np.float64).reshape(4, 4)
    source, target = (ply(member(frags, f"7-scenes-redkitchen/cloud_bin_{i}.ply")) for i in (1, 0))
    return Data("kitchen_pair", source, 0.025, target, t)


SYNTHETIC: dict[str, Callable[[int], Data]] = {
    "sphere": sphere,
    "plane": plane,
    "scan": scan,
    "scan_pair": scan_pair,
    "blobs": blobs,
}
REAL: dict[str, Callable[[], Data]] = {
    "bunny": bunny,
    "bunny_pair": bunny_pair,
    "dragon": dragon,
    "lidar_pair": lidar_pair,
    "kitchen_pair": kitchen_pair,
}


def load(name: str, n: int) -> Data:
    """Load the dataset `name`, with `n` points if synthetic; real data is cached as a `.npz`."""
    if name in SYNTHETIC:
        return SYNTHETIC[name](n)
    path = CACHE / f"{name}.npz"
    if not path.exists():
        d = REAL[name]()
        # A cloud stores an empty target and ground truth.
        tmp = path.with_suffix(".part.npz")
        np.savez(
            tmp,
            points=d.points,
            voxel_m=np.float64(d.voxel_m),
            target=np.empty((0, 3), np.float32) if d.target is None else d.target,
            t_target_source=np.empty(0) if d.t_target_source is None else d.t_target_source,
        )
        tmp.rename(path)
    with np.load(path) as z:
        pair = len(z["target"]) > 0
        return Data(
            name,
            z["points"],
            float(z["voxel_m"]),
            z["target"] if pair else None,
            rigid(z["t_target_source"]) if pair else None,
        )


def rigid(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return `t` with its rotation block projected onto the nearest rotation.

    3DMatch's gt.log rotations are orthonormal only to 1.3e-5, which raum rejects as a pose and
    which biases the rotation error of a good estimate by up to 0.24 degrees.
    """
    u, _, vt = np.linalg.svd(t[:3, :3])
    out = t.copy()
    out[:3, :3] = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    return out
