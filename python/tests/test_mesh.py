"""Tests of raum.TriangleMesh and the mesh io, against Open3D and trimesh where installed."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import raum
from benchmarks import data
from benchmarks.data import torus_mesh

# The unit cube: vertex x + 2y + 4z at the corner (x, y, z), 12 triangles facing outward.
CUBE = np.array([[(i >> k) & 1 for k in range(3)] for i in range(8)], dtype=np.float32)
CUBE_TRIANGLES = np.array([
    [0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
    [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5],
])  # fmt: skip


def cube(side: float = 1.0) -> raum.TriangleMesh:
    """Return the cube of edge `side`."""
    return raum.TriangleMesh(CUBE * side, CUBE_TRIANGLES)


def test_construction_validates() -> None:
    """Arrays convert as for PointCloud; bad triangles and offsets raise."""
    m = cube()
    assert m.batch_size == 1
    assert m.triangles.dtype == np.int64
    np.testing.assert_array_equal(m.triangles, CUBE_TRIANGLES)
    np.testing.assert_array_equal(m.positions, CUBE)
    np.testing.assert_array_equal(m.vertex_offsets, [0, 8])
    np.testing.assert_array_equal(m.face_offsets, [0, 12])
    assert repr(m) == (
        "TriangleMesh(vertices=8, faces=12, batch_size=1, vertex_attributes=[], face_attributes=[])"
    )
    with pytest.raises(TypeError):
        raum.TriangleMesh(CUBE, CUBE_TRIANGLES > 0)
    with pytest.raises(TypeError):
        raum.TriangleMesh(CUBE, CUBE_TRIANGLES.astype(np.float64))
    with pytest.raises(ValueError, match="vertex indices"):
        raum.TriangleMesh(CUBE, -CUBE_TRIANGLES)
    with pytest.raises(ValueError, match="vertex indices"):
        raum.TriangleMesh(CUBE, CUBE_TRIANGLES + 2**32)
    with pytest.raises(ValueError, match="outside the vertices"):
        raum.TriangleMesh(CUBE, CUBE_TRIANGLES + 1)
    with pytest.raises(ValueError, match="shape"):
        raum.TriangleMesh(CUBE, CUBE_TRIANGLES.reshape(-1, 2))
    with pytest.raises(ValueError, match="overflow"):
        raum.TriangleMesh(CUBE.astype(np.float64) * 1e39, CUBE_TRIANGLES)
    with pytest.raises(ValueError, match="rows"):
        raum.TriangleMesh(CUBE, CUBE_TRIANGLES, vertex_normals=np.zeros((7, 3)))
    with pytest.raises(TypeError):
        raum.TriangleMesh(CUBE, CUBE_TRIANGLES, vertex_colors=np.ones((8, 3), bool))
    with pytest.raises(ValueError, match="faces"):
        raum.TriangleMesh(CUBE, CUBE_TRIANGLES, face_normals=np.zeros((8, 3)))
    vertices = raum.PointCloud.batched(CUBE, [0, 4, 8])
    with pytest.raises(ValueError, match="must not be negative"):
        raum.TriangleMesh.from_vertices(vertices, [[0, 1, 2]], [0, -1, 1])
    with pytest.raises(ValueError, match="offsets"):
        raum.TriangleMesh.from_vertices(vertices, [[0, 1, 2]])
    empty = raum.TriangleMesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    np.testing.assert_array_equal(empty.surface_area(), [0.0])
    np.testing.assert_array_equal(empty.volume(), [0.0])
    lo, hi = empty.bounding_box()
    np.testing.assert_array_equal(lo, [[np.inf] * 3])
    np.testing.assert_array_equal(hi, [[-np.inf] * 3])


def test_attributes_are_copies() -> None:
    """Vertex and face attributes round-trip, are copied and check their rows."""
    m = raum.TriangleMesh(CUBE, CUBE_TRIANGLES, vertex_colors=CUBE * 0.5)
    colors = m.vertex_colors
    assert colors is not None
    colors[:] = 9
    np.testing.assert_array_equal(m.vertex_colors, CUBE * 0.5)
    m.set_face_attribute("part", np.arange(12))
    m.set_vertex_attribute("weight", np.linspace(0, 1, 8))
    assert m.face_attribute("part").dtype == np.int32
    assert sorted(m.vertex_attributes) == ["colors", "weight"]
    assert sorted(m.face_attributes) == ["part"]
    assert m.face_normals is None
    with pytest.raises(KeyError):
        m.face_attribute("missing")
    with pytest.raises(ValueError, match="rows"):
        m.set_face_attribute("part", np.arange(8))
    vertices = m.vertices
    assert isinstance(vertices, raum.PointCloud)
    assert sorted(vertices.attributes) == ["colors", "weight"]


def test_cube_measures_are_exact() -> None:
    """Area, volume, bounds and closedness of the cube, and of it turned inside out."""
    m = cube(2.0)
    np.testing.assert_array_equal(m.surface_area(), [24.0])
    np.testing.assert_array_equal(m.volume(), [8.0])
    assert m.is_watertight() == [True]
    assert m.is_edge_manifold(allow_boundary=False) == [True]
    lo, hi = m.bounding_box()
    np.testing.assert_array_equal(lo, [[0, 0, 0]])
    np.testing.assert_array_equal(hi, [[2, 2, 2]])
    inside_out = raum.TriangleMesh(CUBE * 2, CUBE_TRIANGLES[:, ::-1])
    np.testing.assert_array_equal(inside_out.volume(), [-8.0])
    open_box = raum.TriangleMesh(CUBE, CUBE_TRIANGLES[1:])
    assert open_box.is_watertight() == [False]
    assert open_box.is_edge_manifold() == [True]
    assert open_box.is_edge_manifold(allow_boundary=False) == [False]
    with pytest.raises(ValueError, match="not watertight"):
        open_box.volume()


def test_batches_are_measured_per_mesh() -> None:
    """A batch built from a batched cloud answers per mesh."""
    vertices = raum.PointCloud.batched(np.concatenate([CUBE, CUBE * 3]), [0, 8, 8, 16])
    tris = np.concatenate([CUBE_TRIANGLES, CUBE_TRIANGLES[2:] + 8])
    m = raum.TriangleMesh.from_vertices(vertices, tris, [0, 12, 12, 22])
    assert m.batch_size == 3  # noqa: PLR2004 -- three meshes
    np.testing.assert_array_equal(m.surface_area(), [6.0, 0.0, 45.0])
    assert m.is_watertight() == [True, True, False]
    _, hi = m.bounding_box()
    np.testing.assert_array_equal(hi, [[1, 1, 1], [-np.inf] * 3, [3, 3, 3]])
    np.testing.assert_array_equal(m.face_offsets, [0, 12, 12, 22])


def test_normals_and_transform() -> None:
    """Face normals are unit, vertex normals area-weighted; transform moves and rotates them."""
    m = cube()
    m.compute_face_normals()
    m.compute_vertex_normals()
    face = m.face_normals
    assert face is not None
    np.testing.assert_array_equal(
        face[::2], [[0, 0, -1], [0, 0, 1], [0, -1, 0], [0, 1, 0], [-1, 0, 0], [1, 0, 0]]
    )
    vertex = m.vertex_normals
    assert vertex is not None
    np.testing.assert_allclose(vertex[0], -np.ones(3) / np.sqrt(3), atol=1e-7)
    np.testing.assert_allclose(vertex[1], [1 / 3, -2 / 3, -2 / 3], atol=1e-7)
    rot_z = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]], dtype=np.float64)
    m.transform(rot_z)
    face = m.face_normals
    assert face is not None
    np.testing.assert_allclose(face[10], [0, 1, 0], atol=1e-7)
    np.testing.assert_allclose(m.positions[1], [1, 3, 3], atol=1e-6)
    np.testing.assert_allclose(m.volume(), [1.0], atol=1e-6)


def test_cleanup_returns_new_meshes() -> None:
    """Duplicates merge to the first, unused vertices go, degenerate triangles go."""
    soup = raum.TriangleMesh(CUBE[CUBE_TRIANGLES.ravel()], np.arange(36).reshape(-1, 3))
    joined = soup.remove_duplicated_vertices()
    assert len(joined.positions) == 8  # noqa: PLR2004 -- the cube's corners
    np.testing.assert_array_equal(joined.volume(), [1.0])
    assert len(soup.positions) == 36  # noqa: PLR2004 -- unchanged
    extra = raum.TriangleMesh(np.concatenate([[[5, 5, 5]], CUBE]), CUBE_TRIANGLES + 1)
    used = extra.remove_unreferenced_vertices()
    np.testing.assert_array_equal(used.positions, CUBE)
    np.testing.assert_array_equal(used.triangles, CUBE_TRIANGLES)
    degenerate = raum.TriangleMesh(CUBE, np.concatenate([CUBE_TRIANGLES, [[1, 1, 2]]]))
    np.testing.assert_array_equal(degenerate.remove_degenerate_faces().triangles, CUBE_TRIANGLES)


@pytest.mark.parametrize("ext", ["ply", "stl", "obj"])
@pytest.mark.parametrize("text", [False, True])
def test_io_round_trip(tmp_path: Path, ext: str, *, text: bool) -> None:
    """Meshes come back from every format; STL as a soup that joins back to the mesh."""
    m = raum.TriangleMesh(*torus_mesh(300, 1e-3))
    m.compute_vertex_normals()
    path = tmp_path / f"mesh.{ext}"
    raum.io.write_mesh(path, m, ascii=text)
    back = raum.io.read_mesh(str(path))
    if ext == "stl":
        assert len(back.positions) == 3 * len(m.triangles)
        back = back.remove_duplicated_vertices()
        np.testing.assert_array_equal(back.surface_area(), m.surface_area())
        np.testing.assert_array_equal(back.volume(), m.volume())
    else:
        np.testing.assert_array_equal(back.positions, m.positions)
        np.testing.assert_array_equal(back.triangles, m.triangles)
        np.testing.assert_array_equal(back.vertex_normals, m.vertex_normals)
    if ext == "ply":
        np.testing.assert_array_equal(raum.io.read(path).positions, m.positions)


def test_io_errors(tmp_path: Path) -> None:
    """Malformed files and unknown extensions raise; files that do not exist too."""
    bad = tmp_path / "bad.obj"
    bad.write_text("v 0 0 0\nf 1 2 3\n")
    with pytest.raises(ValueError, match="index 2"):
        raum.io.read_mesh(bad)
    with pytest.raises(ValueError, match="extension"):
        raum.io.read_mesh(tmp_path / "mesh.pcd")
    with pytest.raises(FileNotFoundError):
        raum.io.read_mesh(tmp_path / "missing.stl")
    with pytest.raises(ValueError, match="extension"):
        raum.io.write_mesh(tmp_path / "mesh.las", cube())


def open3d_mesh(o3d: Any, m: raum.TriangleMesh) -> Any:  # noqa: ANN401 -- Open3D is untyped
    """Make the legacy Open3D mesh of `m`."""
    v = o3d.utility.Vector3dVector(m.positions.astype(np.float64))
    return o3d.geometry.TriangleMesh(v, o3d.utility.Vector3iVector(m.triangles))


def check_open3d(o3d: Any, m: raum.TriangleMesh) -> None:  # noqa: ANN401 -- Open3D is untyped
    """Check that the normals, area, volume, bounds and checks of `m` match Open3D's."""
    o = open3d_mesh(o3d, m)
    o.compute_vertex_normals()
    m.compute_vertex_normals()
    m.compute_face_normals()
    vertex, face = m.vertex_normals, m.face_normals
    assert vertex is not None
    assert face is not None
    # Open3D gives [0, 0, 1] where raum gives zero: vertices without a usable normal.
    used = np.any(vertex != 0, axis=1)
    np.testing.assert_allclose(vertex[used], np.asarray(o.vertex_normals)[used], atol=2e-7)
    np.testing.assert_allclose(face, np.asarray(o.triangle_normals), atol=2e-7)
    assert m.surface_area()[0] == pytest.approx(o.get_surface_area(), rel=1e-12)
    assert m.is_edge_manifold() == [o.is_edge_manifold(allow_boundary_edges=True)]
    assert m.is_edge_manifold(allow_boundary=False) == [
        o.is_edge_manifold(allow_boundary_edges=False)
    ]
    if o.is_watertight():
        assert abs(m.volume()[0]) == pytest.approx(o.get_volume(), rel=1e-12)
    lo, hi = m.bounding_box()
    box = o.get_axis_aligned_bounding_box()
    np.testing.assert_array_equal(lo[0], box.min_bound)
    np.testing.assert_array_equal(hi[0], box.max_bound)
    soup = raum.TriangleMesh(
        m.positions[m.triangles.ravel()], np.arange(m.triangles.size).reshape(-1, 3)
    )
    o_soup = open3d_mesh(o3d, soup).remove_duplicated_vertices()
    joined = soup.remove_duplicated_vertices()
    np.testing.assert_array_equal(joined.positions, np.asarray(o_soup.vertices, np.float32))
    np.testing.assert_array_equal(joined.triangles, np.asarray(o_soup.triangles))


def obj_vertices(path: Path) -> np.ndarray:
    """Parse the `v` lines of an OBJ file with Python, which rounds correctly."""
    lines = path.read_text().splitlines()
    return np.array([v.split()[1:4] for v in lines if v.startswith("v ")], np.float32)


def test_open3d_parity(tmp_path: Path) -> None:
    """Mesh properties and files match Open3D 0.20 on a noisy torus."""
    o3d = pytest.importorskip("open3d")
    m = raum.TriangleMesh(*torus_mesh(2000, 1e-3))
    assert m.is_watertight() == [True]
    check_open3d(o3d, m)
    for ext in ["ply", "stl", "obj"]:
        path = tmp_path / f"mesh.{ext}"
        raum.io.write_mesh(path, m)
        o = o3d.io.read_triangle_mesh(path)
        back = raum.io.read_mesh(path)
        # Open3D joins the vertices of STL triangles, so compare the triangle corners.
        corners = np.asarray(o.vertices, np.float32)[np.asarray(o.triangles)]
        if ext == "obj":
            # Open3D's OBJ reader (tinyobjloader) parses decimals up to 1 ulp off; Python
            # reads raum's text back exactly.
            np.testing.assert_array_max_ulp(corners, back.positions[back.triangles], maxulp=1)
            np.testing.assert_array_equal(obj_vertices(path), m.positions)
        else:
            np.testing.assert_array_equal(corners, back.positions[back.triangles])
        o.compute_triangle_normals()
        o3d.io.write_triangle_mesh(path, o)
        again = raum.io.read_mesh(path)
        if ext == "obj":
            # Open3D writes OBJ coordinates with 6 significant digits.
            np.testing.assert_array_equal(again.positions, obj_vertices(path))
            corners = again.positions[again.triangles]
            np.testing.assert_allclose(corners, back.positions[back.triangles], rtol=1e-5)
        else:
            np.testing.assert_array_equal(
                again.positions[again.triangles], back.positions[back.triangles]
            )


def test_trimesh_parity(tmp_path: Path) -> None:
    """Area, signed volume, closedness and files match trimesh."""
    trimesh = pytest.importorskip("trimesh")
    m = raum.TriangleMesh(*torus_mesh(2000, 1e-3))
    t = trimesh.Trimesh(m.positions.astype(np.float64), m.triangles, process=False)
    assert m.surface_area()[0] == pytest.approx(t.area, rel=1e-12)
    assert m.volume()[0] == pytest.approx(t.volume, rel=1e-12)
    assert m.is_watertight() == [t.is_watertight and t.is_winding_consistent]
    flipped = raum.TriangleMesh(m.positions, m.triangles[:, ::-1])
    assert flipped.volume()[0] == pytest.approx(-t.volume, rel=1e-12)
    for ext in ["ply", "stl", "obj"]:
        path = tmp_path / f"mesh.{ext}"
        raum.io.write_mesh(path, m)
        loaded = trimesh.load_mesh(path, process=False)
        corners = loaded.vertices.astype(np.float32)[loaded.faces]
        np.testing.assert_array_equal(corners, m.positions[m.triangles])


def test_bunny_matches_open3d() -> None:
    """The Stanford bunny mesh from the benchmark cache matches Open3D; skipped when not cached."""
    o3d = pytest.importorskip("open3d")
    archive = data.CACHE / "downloads" / data.BUNNY.sha256[:16] / "bunny.tar.gz"
    if not archive.exists():
        pytest.skip("the bunny is not in the benchmark cache")
    path = data.member(archive, "bunny/reconstruction/bun_zipper.ply")
    m = raum.io.read_mesh(path)
    o = o3d.io.read_triangle_mesh(path)
    assert (len(m.positions), len(m.triangles)) == (35947, 69451)
    np.testing.assert_array_equal(m.positions, np.asarray(o.vertices, np.float32))
    np.testing.assert_array_equal(m.triangles, np.asarray(o.triangles))
    assert m.is_watertight() == [False]
    check_open3d(o3d, m)
