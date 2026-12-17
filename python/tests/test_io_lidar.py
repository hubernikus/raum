"""Tests of raum.io for LAS, LAZ and E57."""

from pathlib import Path

import numpy as np
import pytest

import raum

NAMES = ["cloud.las", "cloud.laz"]
ORIGIN = (512_345.67, 5_402_311.25, 431.5)


def sample(n: int = 50) -> raum.PointCloud:
    """Return a cloud with every attribute LAS stores, on grids LAS holds exactly."""
    i = np.arange(n)
    positions = (np.arange(3 * n, dtype=np.float32).reshape(n, 3) * 0.375 - 5).astype(np.float32)
    colors = ((np.arange(3 * n).reshape(n, 3) * 2027) % 65536 / 65535).astype(np.float32)
    pc = raum.PointCloud(positions, colors=colors)
    for name, values in {
        "intensity": i * 1000 % 65536,
        "classification": i % 32,
        "return_number": i % 8,
        "number_of_returns": 7 - i % 8,
        "gps_time_s": 300_000 + i,
        "gps_time_ns": i * 123_457,
    }.items():
        pc.set_attribute(name, values.astype(np.int32))
    return pc


def assert_same(a: raum.PointCloud, b: raum.PointCloud) -> None:
    """Positions and every attribute are equal."""
    np.testing.assert_array_equal(a.positions, b.positions)
    assert sorted(a.attributes) == sorted(b.attributes)
    for key, value in a.attributes.items():
        np.testing.assert_array_equal(b.attributes[key], value, err_msg=key)
        assert b.attributes[key].dtype == value.dtype


@pytest.mark.parametrize("name", NAMES)
def test_round_trip(tmp_path: Path, name: str) -> None:
    """Every LAS attribute survives writing and reading exactly, with and without an origin."""
    pc = sample()
    path = tmp_path / name
    raum.io.write(path, pc)
    assert_same(pc, raum.io.read(path))
    raum.io.write(str(path), pc, origin=ORIGIN)
    assert_same(pc, raum.io.read(path, origin=np.array(ORIGIN)))
    with pytest.raises(ValueError, match="origin near the data"):
        raum.io.read(path)


@pytest.mark.parametrize("name", NAMES)
def test_empty_cloud(tmp_path: Path, name: str) -> None:
    """An empty cloud reads back empty, with the fields LAS always has."""
    path = tmp_path / name
    raum.io.write(path, raum.PointCloud(np.zeros((0, 3))))
    back = raum.io.read(path)
    assert len(back) == 0
    assert sorted(back.attributes) == [
        "classification",
        "intensity",
        "number_of_returns",
        "return_number",
    ]


def test_errors(tmp_path: Path) -> None:
    """Unsupported combinations, bad values and malformed files raise the documented errors."""
    pc = sample(3)
    las = tmp_path / "cloud.las"
    with pytest.raises(ValueError, match="ascii"):
        raum.io.write(las, pc, ascii=True)
    with pytest.raises(ValueError, match="origin"):
        raum.io.write(tmp_path / "cloud.ply", pc, origin=ORIGIN)
    with pytest.raises(ValueError, match="origin"):
        raum.io.read(tmp_path / "cloud.pcd", origin=ORIGIN)
    with pytest.raises(ValueError, match="E57"):
        raum.io.write(tmp_path / "cloud.e57", pc)
    with pytest.raises(ValueError, match="shape"):
        raum.io.write(las, pc, origin=(1.0, 2.0))
    with pytest.raises(TypeError):
        raum.io.write(las, pc, origin=np.array([True, False, True]))
    with pytest.raises(ValueError, match="finite"):
        raum.io.write(las, pc, origin=(np.nan, 0.0, 0.0))
    pc.set_attribute("intensity", np.array([0, 70_000, 1], dtype=np.int32))
    with pytest.raises(ValueError, match="intensity"):
        raum.io.write(las, pc)
    pc.normals = np.zeros((3, 3))
    with pytest.raises(ValueError, match="normals"):
        raum.io.write(las, pc)
    assert not las.exists()
    for name in ["bad.las", "bad.laz", "bad.e57"]:
        for data in [b"", b"LASF" + bytes(300), b"ASTM-E57" + bytes(100)]:
            path = tmp_path / name
            path.write_bytes(data)
            with pytest.raises(ValueError, match="invalid file"):
                raum.io.read(path)


@pytest.mark.parametrize("name", NAMES)
def test_laspy_parity(tmp_path: Path, name: str) -> None:
    """Check that laspy reads what raum writes, and raum reads what laspy writes."""
    laspy = pytest.importorskip("laspy")
    pc = sample()
    ours = tmp_path / name
    raum.io.write(ours, pc, origin=ORIGIN)
    theirs = laspy.read(ours)
    attrs = pc.attributes
    xyz = np.stack([theirs.x, theirs.y, theirs.z], axis=1)
    np.testing.assert_array_equal(xyz - np.array(ORIGIN), pc.positions.astype(np.float64))
    for field in ["intensity", "classification", "return_number", "number_of_returns"]:
        np.testing.assert_array_equal(np.asarray(theirs[field]), attrs[field], err_msg=field)
    gps = attrs["gps_time_s"] + attrs["gps_time_ns"] * 1e-9
    np.testing.assert_array_equal(np.asarray(theirs.gps_time), gps)
    rgb = np.stack([theirs.red, theirs.green, theirs.blue], axis=1)
    np.testing.assert_array_equal(rgb, np.round(attrs["colors"] * 65535))

    header = laspy.LasHeader(point_format=3, version="1.2")
    header.offsets = np.array(ORIGIN)
    header.scales = np.array([0.01, 0.01, 0.001])
    las = laspy.LasData(header)
    rng = np.random.default_rng(0)
    n = 100
    las.x = ORIGIN[0] + rng.integers(-50_000, 50_000, n) * 0.01
    las.y = ORIGIN[1] + rng.integers(-50_000, 50_000, n) * 0.01
    las.z = ORIGIN[2] + rng.integers(-50_000, 50_000, n) * 0.001
    las.intensity = rng.integers(0, 65536, n)
    las.classification = rng.integers(0, 32, n)
    las.return_number = rng.integers(1, 8, n)
    las.gps_time = 4e8 + rng.random(n) * 1e3
    las.red, las.green, las.blue = rng.integers(0, 65536, (3, n))
    path = tmp_path / f"laspy_{name}"
    las.write(str(path))
    back = raum.io.read(path, origin=ORIGIN)
    expect = np.stack([las.x, las.y, las.z], axis=1) - np.array(ORIGIN)
    np.testing.assert_allclose(back.positions, expect, atol=1e-4, rtol=0)
    got = back.attributes
    np.testing.assert_array_equal(got["intensity"], las.intensity)
    np.testing.assert_array_equal(got["classification"], las.classification)
    np.testing.assert_array_equal(got["return_number"], las.return_number)
    seconds = got["gps_time_s"] + got["gps_time_ns"] * 1e-9
    np.testing.assert_array_equal(seconds, np.asarray(las.gps_time))
    rgb = np.stack([las.red, las.green, las.blue], axis=1) / 65535
    np.testing.assert_array_equal(got["colors"], rgb.astype(np.float32))


def test_pye57_parity(tmp_path: Path) -> None:
    """Check that raum reads pye57 scans as a batch, with poses applied as pye57 does."""
    pye57 = pytest.importorskip("pye57")
    rng = np.random.default_rng(0)
    path = tmp_path / "scans.e57"
    e57 = pye57.E57(str(path), mode="w")
    poses = [((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), ((0.6, 0.0, 0.0, 0.8), (5.5, -2.0, 1.25))]
    for count, (rotation, translation) in zip([30, 20], poses, strict=True):
        data = {
            "cartesianX": rng.random(count) * 10,
            "cartesianY": rng.random(count) * 10,
            "cartesianZ": rng.random(count) * 3,
            "intensity": rng.random(count).astype(np.float32),
            "colorRed": rng.integers(0, 256, count).astype(np.uint8),
            "colorGreen": rng.integers(0, 256, count).astype(np.uint8),
            "colorBlue": rng.integers(0, 256, count).astype(np.uint8),
        }
        e57.write_scan_raw(data, rotation=np.array(rotation), translation=np.array(translation))
    e57.close()
    pc = raum.io.read(path)
    np.testing.assert_array_equal(pc.offsets, [0, 30, 50])
    reader = pye57.E57(str(path))
    expect = [
        reader.read_scan(i, intensity=True, colors=True, ignore_missing_fields=True)
        for i in range(2)
    ]
    xyz = np.concatenate(
        [np.stack([s["cartesianX"], s["cartesianY"], s["cartesianZ"]], 1) for s in expect]
    )
    np.testing.assert_allclose(pc.positions, xyz, atol=1e-5, rtol=0)
    intensity = np.concatenate([s["intensity"] for s in expect])
    np.testing.assert_allclose(pc.attributes["intensity"], intensity, rtol=1e-6)
    rgb = np.concatenate(
        [np.stack([s["colorRed"], s["colorGreen"], s["colorBlue"]], 1) for s in expect]
    )
    np.testing.assert_allclose(pc.attributes["colors"], rgb / 255, atol=1e-6, rtol=0)


FIRST_EXTENDED_FORMAT = 6
LASPY_FORMATS = [
    (version, point_format, ext)
    for version, formats in [("1.1", 2), ("1.2", 4), ("1.3", 6), ("1.4", 11)]
    for point_format in range(formats)
    for ext in ["las", "laz"]
]


@pytest.mark.parametrize(("version", "point_format", "ext"), LASPY_FORMATS)
def test_reads_every_laspy_format(
    tmp_path: Path, version: str, point_format: int, ext: str
) -> None:
    """Check that raum reads exactly what laspy writes, in every version and point format.

    Every file carries an extra-bytes dimension, which raum skips by the record length.
    """
    laspy = pytest.importorskip("laspy")
    header = laspy.LasHeader(point_format=point_format, version=version)
    header.offsets = np.array(ORIGIN)
    header.scales = np.array([0.01, 0.001, 0.0005])
    header.add_extra_dim(laspy.ExtraBytesParams(name="extra", type=np.uint32))
    las = laspy.LasData(header)
    rng = np.random.default_rng(point_format)
    n = 300
    las.X, las.Y, las.Z = rng.integers(-(2**20), 2**20, (3, n))
    las.intensity = rng.integers(0, 65536, n)
    extended = point_format >= FIRST_EXTENDED_FORMAT
    las.classification = rng.integers(0, 256 if extended else 32, n)
    las.return_number = rng.integers(0, 16 if extended else 8, n)
    las.number_of_returns = rng.integers(0, 16 if extended else 8, n)
    las.extra = rng.integers(0, 2**32, n, dtype=np.uint32)
    names = set(las.point_format.dimension_names)
    if "gps_time" in names:
        las.gps_time = 4e8 + rng.random(n) * 1e3
    if "red" in names:
        las.red, las.green, las.blue = rng.integers(0, 65536, (3, n))
    path = tmp_path / f"laspy.{ext}"
    las.write(str(path))

    back = raum.io.read(path, origin=ORIGIN)
    expect = np.stack([las.x, las.y, las.z], axis=1) - np.array(ORIGIN)
    np.testing.assert_array_equal(back.positions, expect.astype(np.float32))
    got = back.attributes
    for field in ["intensity", "classification", "return_number", "number_of_returns"]:
        np.testing.assert_array_equal(got[field], np.asarray(las[field]), err_msg=field)
    if "gps_time" in names:
        seconds = got["gps_time_s"] + got["gps_time_ns"] * 1e-9
        np.testing.assert_array_equal(seconds, np.asarray(las.gps_time))
    else:
        assert "gps_time_s" not in got
    if "red" in names:
        rgb = np.stack([las.red, las.green, las.blue], axis=1) / 65535
        np.testing.assert_array_equal(got["colors"], rgb.astype(np.float32))
    else:
        assert "colors" not in got


@pytest.mark.parametrize("name", NAMES)
def test_gps_time_type_matches_laspy(tmp_path: Path, name: str) -> None:
    """Adjusted standard GPS time reads into its own attributes, and laspy sees the type."""
    laspy = pytest.importorskip("laspy")
    header = laspy.LasHeader(point_format=1, version="1.4")
    header.global_encoding.gps_time_type = laspy.header.GpsTimeType.STANDARD
    las = laspy.LasData(header)
    las.x = np.arange(4.0)
    las.gps_time = np.array([-1.5, 0.0, 3.25e8 + 0.5, 4.5e8])
    path = tmp_path / f"laspy_{name}"
    las.write(str(path))
    back = raum.io.read(path)
    assert "gps_time_s" not in back.attributes
    got = back.attributes
    seconds = got["adjusted_gps_time_s"] + got["adjusted_gps_time_ns"] * 1e-9
    np.testing.assert_array_equal(seconds, las.gps_time)

    ours = tmp_path / name
    raum.io.write(ours, back)
    theirs = laspy.read(ours)
    assert theirs.header.global_encoding.gps_time_type == laspy.header.GpsTimeType.STANDARD
    np.testing.assert_array_equal(np.asarray(theirs.gps_time), las.gps_time)
    week = sample(4)
    raum.io.write(ours, week)
    assert (
        laspy.read(ours).header.global_encoding.gps_time_type == laspy.header.GpsTimeType.WEEK_TIME
    )
