"""Tests of raum.io."""

from pathlib import Path

import numpy as np
import pytest

import raum

DATA = Path(__file__).parents[2] / "crates" / "raum" / "tests" / "data"
POSITIONS = np.array([[1.5, -2.0, 0.25], [0.0, 1e-3, 7.0], [-3.0, 4.5, 1.0]], dtype=np.float32)
NORMALS = np.array([[0.0, 0.0, 1.0], [0.6, 0.8, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
COLORS = np.array([[255, 0, 128], [1, 2, 3], [0, 255, 51]], dtype=np.float32) / 255
NAMES = ["cloud.ply", "cloud.pcd"]


def test_reads_open3d_files() -> None:
    """Files written by Open3D read with their positions, normals and colors."""
    for path in sorted(DATA.glob("open3d_*")):
        pc = raum.io.read(path)
        np.testing.assert_array_equal(pc.positions, POSITIONS)
        attrs = pc.attributes
        assert sorted(attrs) == ["colors", "normals"]
        np.testing.assert_array_equal(attrs["normals"], NORMALS)
        np.testing.assert_array_equal(attrs["colors"], COLORS.astype(np.float32))
        assert attrs["colors"].dtype == np.float32


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("text", [False, True])
def test_round_trip(tmp_path: Path, name: str, *, text: bool) -> None:
    """Every attribute survives writing and reading, in binary and ascii."""
    pc = raum.io.read(DATA / "open3d_binary.ply")
    path = tmp_path / name
    raum.io.write(str(path), pc, ascii=text)
    back = raum.io.read(path)
    np.testing.assert_array_equal(back.positions, pc.positions)
    for key, value in pc.attributes.items():
        np.testing.assert_array_equal(back.attributes[key], value)


def test_errors(tmp_path: Path) -> None:
    """Missing files raise OSError subclasses; bad extensions and files raise ValueError."""
    with pytest.raises(FileNotFoundError):
        raum.io.read(tmp_path / "missing.ply")
    with pytest.raises(ValueError, match="extension"):
        raum.io.read(tmp_path / "cloud.xyz")
    bad = tmp_path / "bad.pcd"
    bad.write_bytes(b"FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nWIDTH 1000000000000\nDATA binary\n")
    with pytest.raises(ValueError, match="claims"):
        raum.io.read(bad)
    assert raum.PointCloud(np.zeros((1, 3))).attributes == {}


@pytest.mark.parametrize("name", NAMES)
def test_open3d_parity(tmp_path: Path, name: str) -> None:
    """Open3D reads the values raum writes, and raum reads the values Open3D writes."""
    o3d = pytest.importorskip("open3d")
    pc = raum.io.read(DATA / "open3d_binary.ply")
    ours = tmp_path / name
    raum.io.write(ours, pc)
    theirs = o3d.io.read_point_cloud(str(ours))
    np.testing.assert_array_equal(np.asarray(theirs.points, dtype=np.float32), POSITIONS)
    np.testing.assert_array_equal(np.asarray(theirs.normals, dtype=np.float32), NORMALS)
    np.testing.assert_allclose(np.asarray(theirs.colors), COLORS, atol=1e-7)
    for compressed in [False, True]:
        path = tmp_path / f"o3d_{name}"
        o3d.io.write_point_cloud(str(path), theirs, compressed=compressed)
        np.testing.assert_array_equal(raum.io.read(path).positions, POSITIONS)
