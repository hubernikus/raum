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


def test_attributes_from_keywords_and_properties() -> None:
    """Built-in attributes convert to their dtype; unset ones are None."""
    pts = np.zeros((2, 3))
    normals = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    pc = raum.PointCloud(pts, normals=normals, labels=[3, -1])
    assert pc.normals is not None
    assert pc.normals.dtype == np.float32
    np.testing.assert_array_equal(pc.normals, normals)
    assert pc.labels is not None
    assert pc.labels.dtype == np.int32
    np.testing.assert_array_equal(pc.labels, [3, -1])
    assert pc.colors is None
    assert pc.covariances is None
    pc.colors = np.full((2, 3), 0.5)
    pc.covariances = np.broadcast_to(np.eye(3), (2, 3, 3))
    assert sorted(pc.attributes) == ["colors", "covariances", "labels", "normals"]
    assert pc.attribute("covariances").shape == (2, 3, 3)
    with pytest.raises(KeyError, match="missing"):
        pc.attribute("missing")


def test_user_attributes_keep_their_kind() -> None:
    """Float arrays become float32, integer arrays int32, any row shape."""
    pc = raum.PointCloud(np.zeros((2, 3)))
    pc.set_attribute("fpfh", np.ones((2, 33)))
    pc.set_attribute("ids", np.array([7, 8], dtype=np.uint16))
    assert pc.attribute("fpfh").dtype == np.float32
    assert pc.attribute("fpfh").shape == (2, 33)
    assert pc.attribute("ids").dtype == np.int32
    np.testing.assert_array_equal(pc.attribute("ids"), [7, 8])
    assert repr(pc) == "PointCloud(points=2, batch_size=1, attributes=['fpfh', 'ids'])"


def test_attribute_errors() -> None:
    """Wrong kinds raise TypeError, wrong shapes and values ValueError."""
    pc = raum.PointCloud(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="rows"):
        pc.normals = np.zeros((3, 3))
    with pytest.raises(ValueError, match="shape"):
        pc.covariances = np.zeros((2, 9))
    with pytest.raises(TypeError, match="same_kind"):
        pc.labels = [0.5, 1.5]
    with pytest.raises(TypeError, match="dtype"):
        pc.set_attribute("names", np.array(["a", "b"]))
    with pytest.raises(TypeError):
        pc.colors = np.zeros((2, 3), dtype=np.complex64)
    with pytest.raises(ValueError, match="int32"):
        pc.labels = np.array([0, 2**40])
    with pytest.raises(ValueError, match="shape"):
        pc.set_attribute("scalar", np.float32(1.0))
    assert pc.attributes == {}


def test_getters_return_independent_copies() -> None:
    """Writing a returned attribute leaves the cloud unchanged."""
    pc = raum.PointCloud(np.zeros((2, 3)), colors=np.zeros((2, 3)))
    colors = pc.colors
    assert colors is not None
    colors[0, 0] = 1.0
    assert pc.attribute("colors")[0, 0] == 0.0


def test_batched_from_positions_and_offsets() -> None:
    """Offsets partition the points into clouds."""
    offsets = [0, 2, 2, 5]
    pc = raum.PointCloud.batched(np.zeros((5, 3)), offsets)
    assert len(pc) == offsets[-1]
    assert pc.batch_size == len(offsets) - 1
    assert pc.offsets.dtype == np.int64
    np.testing.assert_array_equal(pc.offsets, [0, 2, 2, 5])
    assert raum.PointCloud(np.zeros((4, 3))).batch_size == 1
    for bad, match in [([0, 2], "end"), ([1, 5], "start"), ([0, 3, 2, 5], "decrease")]:
        with pytest.raises(ValueError, match=match):
            raum.PointCloud.batched(np.zeros((5, 3)), bad)
    with pytest.raises(ValueError, match="negative"):
        raum.PointCloud.batched(np.zeros((5, 3)), [0, -1, 5])
    with pytest.raises(TypeError):
        raum.PointCloud.batched(np.zeros((5, 3)), [0.0, 5.0])


def test_from_clouds_keeps_attributes() -> None:
    """Clouds concatenate into one batch with their attributes."""
    a = raum.PointCloud(np.zeros((2, 3)), labels=[1, 2])
    b = raum.PointCloud(np.ones((1, 3)), labels=[3])
    pc = raum.PointCloud.from_clouds([a, b, a])
    assert (len(pc), pc.batch_size) == (5, 3)
    np.testing.assert_array_equal(pc.offsets, [0, 2, 3, 5])
    np.testing.assert_array_equal(pc.labels, [1, 2, 3, 1, 2])
    np.testing.assert_array_equal(pc.positions[2], [1.0, 1.0, 1.0])
    assert raum.PointCloud.from_clouds([]).batch_size == 0
    with pytest.raises(ValueError, match="attributes"):
        raum.PointCloud.from_clouds([a, raum.PointCloud(np.zeros((1, 3)))])


def test_transform_rotates_normals() -> None:
    """Normals rotate with the positions; colors stay."""
    pc = raum.PointCloud(np.zeros((1, 3)), normals=[[1.0, 0.0, 0.0]], colors=[[0.1, 0.2, 0.3]])
    pc.transform(ROT_Z_90)
    np.testing.assert_allclose(pc.positions, [[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(pc.attribute("normals"), [[0.0, 1.0, 0.0]], atol=1e-6)
    np.testing.assert_allclose(pc.attribute("colors"), [[0.1, 0.2, 0.3]])


# 3DMatch 7-scenes-redkitchen gt.log pair (0, 1): orthonormal only to 1.3e-5.
DRIFTED = np.array(
    [
        [9.96926560e-01, 6.68735757e-02, -4.06664421e-02, -1.15576939e-01],
        [-6.61289946e-02, 9.97617877e-01, 1.94008687e-02, -3.87705398e-02],
        [4.18675510e-02, -1.66517807e-02, 9.98977765e-01, 1.14874890e-01],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def test_transform_projects_drifted_rotation() -> None:
    """A slightly non-orthonormal pose applies its nearest rotation; non-rigid ones raise."""
    u, _, vt = np.linalg.svd(DRIFTED[:3, :3])
    nearest = u @ vt
    pts = np.eye(3)
    pc = raum.PointCloud(pts)
    pc.transform(DRIFTED)
    np.testing.assert_allclose(pc.positions, pts @ nearest.T + DRIFTED[:3, 3], atol=1e-6)
    reflected = DRIFTED.copy()
    reflected[:, 0] *= -1
    scaled = DRIFTED @ np.diag([1.0, 1.0, 1.001, 1.0])
    bottom = DRIFTED.copy()
    bottom[3, 0] = 1e-4
    far = DRIFTED.copy()
    far[0, 3] = 1e39
    for bad, msg in [
        (reflected, "rotation"),
        (scaled, "rotation"),
        (bottom, "last row"),
        (far, "transform: translation overflows float32"),
    ]:
        with pytest.raises(ValueError, match=msg):
            pc.transform(bad)
