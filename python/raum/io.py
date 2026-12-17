"""Reading and writing point clouds and triangle meshes, chosen by the file extension.

Triangle meshes are read and written by `read_mesh` and `write_mesh` as PLY, STL or OBJ, so
that `read` always returns a `PointCloud` (the vertices, for a PLY mesh). STL keeps three
vertices per triangle, as stored; `TriangleMesh.remove_duplicated_vertices` joins them.
OBJ materials and texture coordinates are not read.

PLY and PCD are read and written, LAS and LAZ too, E57 only read. LAS and E57 hold float64
coordinates, often georeferenced, that float32 cannot hold to 0.1 mm: `read` then raises
`ValueError` and suggests an `origin`, which is subtracted in float64 before rounding;
`write(..., origin=...)` adds it back as the LAS offset. An E57 file reads as a batch with one
cloud per scan, each with its pose applied. LAS GPS times are split into the int32 attributes
`gps_time_s` and `gps_time_ns`; `gps_time_s + gps_time_ns * 1e-9` is the time in seconds.
The Rust docs of `raum::io` list every attribute mapping.
"""

from raum._raum import read, read_mesh, write, write_mesh

__all__ = ["read", "read_mesh", "write", "write_mesh"]
