"""Tests of the PointCloud binding."""

import numpy as np
import pytest

import raum

ROT_Z_90 = np.array(
    [[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0]]
)


def test_round_trip() -> None:
    """Positions come back unchanged as an independent float32 copy."""
    pts = np.arange(12, dtype=np.float32).reshape(4, 3)
    pc = raum.PointCloud(pts)
    assert len(pc) == len(pts)
    out = pc.positions
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, pts)
    out[0, 0] = 99.0
    assert pc.positions[0, 0] == 0.0


def test_converts_and_rejects_shapes() -> None:
    """Array-likes convert to float32; shapes other than [N, 3] raise."""
    assert len(raum.PointCloud([[0.0, 1.0, 2.0]])) == 1
    assert len(raum.PointCloud(np.zeros((0, 3)))) == 0
    with pytest.raises(ValueError, match="shape"):
        raum.PointCloud(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        raum.PointCloud(np.zeros(3, dtype=np.float32))


def test_transform() -> None:
    """A rigid 4x4 matrix moves the positions."""
    pc = raum.PointCloud(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32))
    pc.transform(ROT_Z_90)
    np.testing.assert_allclose(pc.positions, [[1.0, 3.0, 3.0], [1.0, 2.0, 4.0]], atol=1e-6)


def test_transform_rejects_non_rigid() -> None:
    """Non-rigid or non-4x4 matrices raise."""
    pc = raum.PointCloud(np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="rotation"):
        pc.transform(np.diag([2.0, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="shape"):
        pc.transform(np.eye(3))
