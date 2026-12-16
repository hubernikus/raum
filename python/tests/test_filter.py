"""Tests of raum.filter, with the exact results of the Rust filter tests."""

import itertools

import numpy as np
import pytest

import raum
from raum import filter as flt

LINE = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [10.0, 0.0, 0.0]]


def labels_of(pc: raum.PointCloud) -> np.ndarray:
    """Return the labels, which must be set."""
    assert pc.labels is not None
    return pc.labels


def test_voxel_downsample_traces_centroids_in_first_point_order() -> None:
    """Voxels come in the order of their first point; labels vote, ties to the smallest."""
    pts = np.array(
        [[0.6, 0.1, 0.1], [0.1, 0.1, 0.1], [0.9, 0.3, 0.2], [-0.1, 0.0, 0.0], [0.3, 0.2, 0.4]],
        dtype=np.float32,
    )
    pc = raum.PointCloud(pts, labels=[7, 1, 3, 9, 1])
    down, idx, offsets = flt.voxel_downsample(pc, 0.5)
    assert idx.dtype == offsets.dtype == np.int64
    np.testing.assert_array_equal(idx, [0, 2, 1, 4, 3])
    np.testing.assert_array_equal(offsets, [0, 2, 4, 5])
    groups = [idx[a:b] for a, b in itertools.pairwise(offsets)]
    centroids = [pts[g].astype(np.float64).mean(axis=0) for g in groups]
    np.testing.assert_array_equal(down.positions, np.array(centroids, dtype=np.float32))
    np.testing.assert_array_equal(labels_of(down), [3, 1, 9])
    np.testing.assert_array_equal(down.offsets, [0, 3])


def test_voxel_downsample_keeps_segments_and_drops_non_finite() -> None:
    """Batch segments never mix, an empty one stays; NaN and inf points are traced nowhere."""
    p = [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]
    pc = raum.PointCloud.batched(p + p[:1] + p, [0, 2, 2, 3, 5])
    down, idx, offsets = flt.voxel_downsample(pc, 1.0)
    np.testing.assert_array_equal(down.offsets, [0, 1, 1, 2, 3])
    np.testing.assert_array_equal(idx, [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(offsets, [0, 2, 3, 5])
    nan = raum.PointCloud([[np.nan, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, np.inf, 0.0]])
    down, idx, offsets = flt.voxel_downsample(nan, 1.0)
    np.testing.assert_array_equal(down.positions, [[1.0, 1.0, 1.0]])
    np.testing.assert_array_equal(idx, [1])
    np.testing.assert_array_equal(offsets, [0, 1])
    down, idx, offsets = flt.voxel_downsample(raum.PointCloud(np.zeros((0, 3))), 1.0)
    assert len(down) == len(idx) == 0
    np.testing.assert_array_equal(offsets, [0])


def test_statistical_outliers_keep_points_at_the_threshold() -> None:
    """Mean distances 0.5 x4 and 3.5: mean 1.1, std 1.342, so 10 goes below 1.8 std."""
    pc = raum.PointCloud(LINE, labels=[0, 1, 2, 3, 4])
    kept, idx = flt.remove_statistical_outliers(pc, 2, 1.0)
    assert idx.dtype == np.int64
    np.testing.assert_array_equal(idx, [0, 1, 2, 3])
    np.testing.assert_array_equal(kept.positions, LINE[:4])
    np.testing.assert_array_equal(labels_of(kept), [0, 1, 2, 3])
    np.testing.assert_array_equal(flt.remove_statistical_outliers(pc, 2, 1.8)[1], range(5))
    np.testing.assert_array_equal(flt.remove_statistical_outliers(pc, 2, 1.78)[1], range(4))
    # Every mean distance is 0 with k = 1, or 0.5 on an even line: all lie at the threshold.
    np.testing.assert_array_equal(flt.remove_statistical_outliers(pc, 1, 1.0)[1], range(5))
    even = raum.PointCloud(LINE[:4])
    np.testing.assert_array_equal(flt.remove_statistical_outliers(even, 2, 1.0)[1], range(4))


def test_statistical_outliers_single_point_nan_and_segments() -> None:
    """A single valid point stays, a NaN point goes; statistics are per segment."""
    nan = raum.PointCloud([[np.nan, 0.0, 0.0], [1.0, 1.0, 1.0]])
    np.testing.assert_array_equal(flt.remove_statistical_outliers(nan, 3, 1.0)[1], [1])
    scaled = (np.array(LINE) * 100).tolist()
    pc = raum.PointCloud.batched(LINE + scaled, [0, 5, 5, 10])
    kept, idx = flt.remove_statistical_outliers(pc, 2, 1.0)
    np.testing.assert_array_equal(idx, [0, 1, 2, 3, 5, 6, 7, 8])
    np.testing.assert_array_equal(kept.offsets, [0, 4, 4, 8])


def test_radius_outliers_count_other_points_inclusively() -> None:
    """Points at exactly the radius and coincident points count; segments do not mix."""
    pc = raum.PointCloud(LINE[:3] + LINE[4:])
    np.testing.assert_array_equal(flt.remove_radius_outliers(pc, 1, 1.0)[1], [0, 1, 2])
    np.testing.assert_array_equal(flt.remove_radius_outliers(pc, 2, 1.0)[1], [1])
    kept, idx = flt.remove_radius_outliers(pc, 3, 2.0)
    assert len(kept) == len(idx) == 0
    dup = raum.PointCloud([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]])
    np.testing.assert_array_equal(flt.remove_radius_outliers(dup, 1, 0.1)[1], [0, 1])
    b = raum.PointCloud.batched([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], [0, 1, 2])
    kept, idx = flt.remove_radius_outliers(b, 1, 1.0)
    assert len(idx) == 0
    np.testing.assert_array_equal(kept.offsets, [0, 0, 0])


def test_crop_box_is_inclusive_and_carries_attributes() -> None:
    """The boundary is inside, infinite bounds open an axis, a flat box keeps its plane."""
    pts = [[0, 0, 0], [1, 1, 1], [1.5, 0.5, 0.5], [0.5, 0.5, 2], [np.nan, 0.5, 0.5]]
    pc = raum.PointCloud.batched(pts, [0, 2, 5])
    pc.labels = np.arange(5)
    kept, idx = flt.crop_box(pc, np.zeros(3), [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(idx, [0, 1])
    np.testing.assert_array_equal(kept.offsets, [0, 2, 2])
    np.testing.assert_array_equal(labels_of(kept), [0, 1])
    inf = np.inf
    np.testing.assert_array_equal(flt.crop_box(pc, [0, 0, -inf], [1, 1, inf])[1], [0, 1, 3])
    np.testing.assert_array_equal(flt.crop_box(pc, [1.5, -inf, -inf], [1.5, inf, inf])[1], [2])


def test_crop_oriented_box_tests_in_the_box_frame() -> None:
    """A 2 x 1 x 1 box at (1, 1, 0) turned 45 degrees about z."""
    c = s = np.sqrt(0.5)
    pose = np.array([[c, -s, 0, 1], [s, c, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]])
    h = np.float32(np.sqrt(0.5))
    pts = np.array(
        [
            [1, 1, 0],
            [1 + 0.99 * h, 1 + 0.99 * h, 0],
            [1 + 1.01 * h, 1 + 1.01 * h, 0],
            [1 + 0.4 * h, 1 - 0.4 * h, 0.49],
            [1 + 0.6 * h, 1 - 0.6 * h, 0],
            [1, 1, 0.51],
            [np.nan, 1, 0],
        ],
        dtype=np.float32,
    )
    kept, idx = flt.crop_oriented_box(raum.PointCloud(pts), pose, [2.0, 1.0, 1.0])
    np.testing.assert_array_equal(idx, [0, 1, 3])
    np.testing.assert_array_equal(kept.positions, pts[[0, 1, 3]])
    unit = raum.PointCloud([[0.5, -0.5, 0.0], [0.5, 0.0, 0.500001]])
    np.testing.assert_array_equal(flt.crop_oriented_box(unit, np.eye(4), np.ones(3))[1], [0])


def test_results_are_independent_copies() -> None:
    """The filtered cloud and the indices share no memory with the input."""
    pc = raum.PointCloud(LINE)
    kept, idx = flt.crop_box(pc, [-1, -1, -1], [20, 1, 1])
    assert idx.flags.owndata
    assert idx.flags.writeable
    idx[:] = 0
    kept.transform(np.diag([1.0, -1.0, -1.0, 1.0]))
    np.testing.assert_array_equal(pc.positions, LINE)


def test_invalid_arguments_raise() -> None:
    """Invalid parameters raise ValueError, bools TypeError, as for every other binding."""
    pc = raum.PointCloud(LINE)
    for call in [
        lambda: flt.voxel_downsample(pc, 0.0),
        lambda: flt.voxel_downsample(pc, np.nan),
        lambda: flt.voxel_downsample(raum.PointCloud([[0, 0, 0], [3e9, 0, 0]]), 1.0),
        lambda: flt.remove_statistical_outliers(pc, 0, 1.0),
        lambda: flt.remove_statistical_outliers(pc, -1, 1.0),
        lambda: flt.remove_statistical_outliers(pc, 2, 0.0),
        lambda: flt.remove_radius_outliers(pc, 0, 1.0),
        lambda: flt.remove_radius_outliers(pc, 1, -1.0),
        lambda: flt.crop_box(pc, [1, 0, 0], [0, 1, 1]),
        lambda: flt.crop_box(pc, [np.nan, 0, 0], [1, 1, 1]),
        lambda: flt.crop_box(pc, [0, 0], [1, 1]),
        lambda: flt.crop_oriented_box(pc, np.eye(3), [1, 1, 1]),
        lambda: flt.crop_oriented_box(pc, 2 * np.eye(4), [1, 1, 1]),
        lambda: flt.crop_oriented_box(pc, np.eye(4), [-1, 1, 1]),
    ]:
        with pytest.raises(ValueError):  # noqa: PT011  # the cases differ, the type is the contract
            call()
    for name, call in [
        ("voxel_size", lambda: flt.voxel_downsample(pc, 1e39)),
        ("std_ratio", lambda: flt.remove_statistical_outliers(pc, 2, 1e39)),
        ("radius", lambda: flt.remove_radius_outliers(pc, 1, 1e39)),
        ("max_bound", lambda: flt.crop_box(pc, [0, 0, 0], [1e39, 1, 1])),
        ("extents", lambda: flt.crop_oriented_box(pc, np.eye(4), [1e39, 1, 1])),
    ]:
        with pytest.raises(ValueError, match=f"{name} .* overflow float32"):
            call()
    for call in [
        lambda: flt.voxel_downsample(pc, True),  # noqa: FBT003  # the bool is the test
        lambda: flt.remove_statistical_outliers(pc, True, 1.0),  # noqa: FBT003
        lambda: flt.remove_radius_outliers(pc, 1, True),  # noqa: FBT003
        lambda: flt.crop_box(pc, np.zeros(3, dtype=bool), [1, 1, 1]),
        lambda: flt.crop_oriented_box(pc, np.eye(4, dtype=bool), [1, 1, 1]),
    ]:
        with pytest.raises(TypeError, match="bool"):
            call()
    with pytest.raises(TypeError):
        flt.voxel_downsample(np.zeros((2, 3)), 1.0)  # ty: ignore[invalid-argument-type]


def test_dlpack_dtypes_numpy_lacks_raise_type_error() -> None:
    """A bfloat16 bound raises TypeError naming its dtype."""
    torch = pytest.importorskip("torch")
    pc = raum.PointCloud(LINE)
    with pytest.raises(TypeError, match="bfloat16"):
        flt.crop_box(pc, torch.zeros(3, dtype=torch.bfloat16), [1, 1, 1])
