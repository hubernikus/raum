"""Reading and writing point clouds, chosen by the file extension.

PLY and PCD are read and written, LAS and LAZ too, E57 only read. LAS and E57 hold float64
coordinates, often georeferenced, that float32 cannot hold to 0.1 mm: `read` then raises
`ValueError` and suggests an `origin`, which is subtracted in float64 before rounding;
`write(..., origin=...)` adds it back as the LAS offset. An E57 file reads as a batch with one
cloud per scan, each with its pose applied. LAS GPS times are split into the int32 attributes
`gps_time_s` and `gps_time_ns`; `gps_time_s + gps_time_ns * 1e-9` is the time in seconds.
Files that store adjusted standard GPS time instead of GPS week time use
`adjusted_gps_time_s` and `adjusted_gps_time_ns`, and writing them keeps that time type.
The Rust docs of `raum::io` list every attribute mapping.
"""

from raum._raum import read, write

__all__ = ["read", "write"]
