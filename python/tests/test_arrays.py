"""Tests of arrays in and out: numpy, the buffer protocol, DLPack and threads."""

import gc
import threading
from typing import Any

import numpy as np
import pytest

import raum


def address(a: np.ndarray) -> int:
    """Return the address of the first element."""
    return int(a.__array_interface__["data"][0])


def owner_address(a: np.ndarray) -> int:
    """Return the address of the memory that the base object of `a` describes."""
    assert a.base is not None
    return address(np.asarray(a.base))


class DLPackOnly:
    """A CPU tensor that only speaks DLPack, like a jax array."""

    def __init__(self, a: np.ndarray) -> None:
        """Wrap `a`."""
        self.a = a

    def __dlpack__(self, **kwargs: Any) -> object:  # noqa: ANN401
        """Export `a`."""
        return self.a.__dlpack__(**kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        """Report the CPU."""
        return (1, 0)


class FakeCuda:
    """A tensor on CUDA device 1, which must never be exported."""

    def __dlpack__(self, **kwargs: object) -> object:
        """Fail: a host copy must not be attempted."""
        raise AssertionError(kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        """Report CUDA device 1."""
        return (2, 1)


def test_results_own_rust_memory_without_a_copy() -> None:
    """Results wrap the memory Rust allocated: numpy describes the owner's buffer directly."""
    tree = raum.KdTree(np.random.default_rng(0).random((100, 3)))
    idx, d2 = tree.knn(np.zeros((4, 3)), 5)
    for a in [idx, d2, *tree.radius(np.zeros((4, 3)), 0.5)]:
        assert not a.flags.owndata
        assert a.flags.writeable
        assert a.flags.c_contiguous
        assert address(a) == owner_address(a)
        assert np.from_dlpack(a).ctypes.data == address(a)
    offsets = raum.PointCloud(np.zeros((3, 3))).offsets
    assert address(offsets) == owner_address(offsets)


def test_results_outlive_their_source() -> None:
    """Dropping the tree or cloud keeps returned arrays intact."""
    pts = np.arange(30, dtype=np.float32).reshape(10, 3)
    tree = raum.KdTree(pts)
    idx, d2 = tree.knn(pts[:1], 3)
    pc = raum.PointCloud(pts, labels=np.arange(10))
    positions, labels = pc.positions, pc.labels
    del tree, pc
    gc.collect()
    np.testing.assert_array_equal(idx, [[0, 1, 2]])
    np.testing.assert_array_equal(d2, [[0.0, 27.0, 108.0]])
    np.testing.assert_array_equal(positions, pts)
    np.testing.assert_array_equal(labels, np.arange(10))
    idx[0, 0] = 9
    view = idx[0]
    del idx
    gc.collect()
    np.testing.assert_array_equal(view, [9, 1, 2])


def test_inputs_are_copied() -> None:
    """Changing an input later never changes the cloud, and getters never alias it."""
    pts = np.zeros((3, 3), dtype=np.float32)
    normals = np.zeros((3, 3), dtype=np.float32)
    pc = raum.PointCloud(pts, normals=normals)
    pts[:] = 1.0
    normals[:] = 1.0
    assert (pc.positions == 0.0).all()
    assert (pc.attribute("normals") == 0.0).all()
    first, second = pc.positions, pc.positions
    assert address(first) not in {address(pts), address(second)}


def test_array_likes_and_conversions() -> None:
    """Strided arrays, buffers and lists convert; only same-kind or widening casts happen."""
    want = np.arange(6, dtype=np.float32).reshape(2, 3)
    for obj in [
        want.tolist(),
        want.astype(np.float64),
        want.astype(np.float16),
        want.astype(np.int64),
        np.asfortranarray(want),
        np.arange(12, dtype=np.float32).reshape(2, 6)[:, ::2] / 2,
        memoryview(want),
        DLPackOnly(want),
        DLPackOnly(want.T.copy().T),
    ]:
        np.testing.assert_array_equal(raum.PointCloud(obj).positions, want)
    with pytest.raises(TypeError, match="same_kind"):
        raum.PointCloud(want.astype(np.complex64))
    with pytest.raises(TypeError, match="same_kind"):
        raum.PointCloud([["a", "b", "c"]])


def test_non_cpu_tensors_raise_buffer_error() -> None:
    """Every array argument refuses device memory, naming the device."""
    pc = raum.PointCloud(np.zeros((1, 3)))
    tree = raum.KdTree(pc)
    for call in [
        lambda: raum.PointCloud(FakeCuda()),
        lambda: raum.PointCloud(np.zeros((1, 3)), normals=FakeCuda()),
        lambda: raum.PointCloud.batched(np.zeros((1, 3)), FakeCuda()),
        lambda: pc.set_attribute("x", FakeCuda()),
        lambda: pc.transform(FakeCuda()),
        lambda: raum.KdTree(FakeCuda()),
        lambda: tree.knn(FakeCuda(), 1),
    ]:
        with pytest.raises(BufferError, match="cuda:1"):
            call()


def test_concurrent_searches_match() -> None:
    """Searches release the GIL and run in parallel on one tree with identical results."""
    rng = np.random.default_rng(1)
    tree = raum.KdTree(rng.random((20_000, 3), dtype=np.float32))
    queries = rng.random((5_000, 3), dtype=np.float32)
    want = tree.knn(queries, 8)
    results: list[tuple[np.ndarray, np.ndarray]] = []

    def search() -> None:
        results.append(tree.knn(queries, 8))

    threads = [threading.Thread(target=search) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == len(threads)
    for idx, d2 in results:
        np.testing.assert_array_equal(idx, want[0])
        np.testing.assert_array_equal(d2, want[1])


def test_readers_never_see_a_partial_transform() -> None:
    """A transform without the GIL holds the cloud exclusively; readers wait or raise."""
    pc = raum.PointCloud(np.zeros((200_000, 3)))
    shift = np.eye(4)
    shift[0, 3] = 1.0
    steps = 30
    seen: list[float] = []
    done = threading.Event()

    def move() -> None:
        for _ in range(steps):
            pc.transform(shift)
        done.set()

    def read() -> None:
        while not done.is_set():
            try:
                x = pc.positions[:, 0]
            except RuntimeError as e:
                assert "borrowed" in str(e)  # noqa: PT017
                continue
            assert (x == x[0]).all()
            seen.append(float(x[0]))

    threads = [threading.Thread(target=move), threading.Thread(target=read)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == sorted(seen)
    assert pc.positions[0, 0] == steps


def test_torch_round_trip() -> None:
    """Torch CPU tensors go in by copy and results come out shared through DLPack."""
    torch = pytest.importorskip("torch")
    t = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    pc = raum.PointCloud(t, normals=torch.zeros(4, 3), labels=torch.arange(4))
    np.testing.assert_array_equal(pc.positions, t.numpy())
    assert pc.labels is not None
    np.testing.assert_array_equal(pc.labels, [0, 1, 2, 3])
    pc.transform(torch.eye(4))
    positions = torch.from_dlpack(pc.positions)
    assert positions.dtype == torch.float32
    idx, d2 = raum.KdTree(t.float()).knn(t[:2].float(), 2)
    tidx = torch.from_dlpack(idx)
    assert tidx.data_ptr() == address(idx)
    assert torch.from_dlpack(d2).data_ptr() == address(d2)
    tidx[0, 0] = 7
    np.testing.assert_array_equal(idx[0], [7, 1])
    del idx, d2
    gc.collect()
    assert tidx[0].tolist() == [7, 1]
    t[:] = 0
    np.testing.assert_array_equal(pc.positions[1], [3.0, 4.0, 5.0])


def test_float32_overflow_raises_naming_the_argument() -> None:
    """Finite values that round to inf in float32 raise; inf and NaN pass through."""
    f32_max = float(np.finfo(np.float32).max)
    first_inf = f32_max + 2.0**103  # half an ulp above the largest float32 rounds to inf
    pc = raum.PointCloud(np.zeros((1, 3)))
    for bad in [1e39, -1e39, first_inf]:
        row = np.array([[bad, 0.0, 0.0]])
        with pytest.raises(ValueError, match=r"positions .* overflow float32"):
            raum.PointCloud(row)
        with pytest.raises(ValueError, match="normals"):
            pc.normals = row
        with pytest.raises(ValueError, match="score"):
            pc.set_attribute("score", row.astype(np.longdouble))
    largest = np.nextafter(first_inf, 0.0)
    special = np.array([[np.inf, -np.inf, np.nan], [largest, 0.0, 0.0]])
    out = raum.PointCloud(special).positions
    np.testing.assert_array_equal(out[0], special[0])
    assert out[1, 0] == f32_max
    assert pc.attributes == {}


def test_bool_arrays_raise_type_error() -> None:
    """Bool is never read as a number, whatever the argument."""
    flags = np.zeros((2, 3), dtype=bool)
    pc = raum.PointCloud(np.zeros((2, 3)))
    for call in [
        lambda: raum.PointCloud(flags),
        lambda: raum.PointCloud(np.zeros((2, 3)), normals=flags),
        lambda: raum.PointCloud(np.zeros((2, 3)), colors=flags),
        lambda: raum.PointCloud(np.zeros((2, 3)), covariances=np.zeros((2, 3, 3), dtype=bool)),
        lambda: raum.PointCloud(np.zeros((2, 3)), labels=[True, False]),
        lambda: raum.PointCloud.batched(np.zeros((2, 3)), np.array([False, True])),
        lambda: pc.set_attribute("mask", flags[:, 0]),
        lambda: pc.transform(np.eye(4, dtype=bool)),
        lambda: raum.KdTree(flags),
        lambda: raum.KdTree(pc).knn(flags, 1),
    ]:
        with pytest.raises(TypeError, match="bool"):
            call()


def test_dlpack_dtypes_numpy_lacks_raise_type_error() -> None:
    """A bfloat16 tensor raises TypeError naming its dtype, not BufferError."""
    torch = pytest.importorskip("torch")
    t = torch.zeros(2, 3, dtype=torch.bfloat16)
    pc = raum.PointCloud(np.zeros((2, 3)))
    for call in [lambda: raum.PointCloud(t), lambda: pc.set_attribute("x", t)]:
        with pytest.raises(TypeError, match="bfloat16"):
            call()
    with pytest.raises(TypeError, match="bool"):
        raum.PointCloud(torch.zeros(2, 3, dtype=torch.bool))


def test_large_integers_are_not_float32_overflow() -> None:
    """Integers near the int64 and uint64 limits are finite in float32 and convert."""
    for big in [np.array([[2**63 - 1, 0, 0]]), np.array([[2**64 - 1, 0, 0]], dtype=np.uint64)]:
        out = raum.PointCloud(big).positions
        assert np.isfinite(out).all()
        assert out[0, 0] == np.float32(big[0, 0])
