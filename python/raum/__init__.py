"""raum: Robust Algorithms for Understanding and Modelling of 3D space.

Array arguments take numpy arrays, anything `numpy.asarray` accepts, and CPU tensors with
`__dlpack__` such as torch and jax tensors. Tensors on another device raise `BufferError`.
Positions and float attributes convert to float32, labels and integer attributes to int32;
only conversions within a kind or to a wider kind are made, others raise `TypeError`.
Bool arrays and dtypes that numpy cannot import through DLPack, such as bfloat16, raise
`TypeError` too. Finite values that overflow float32 raise `ValueError`; inf and NaN pass
through and mark invalid points.

Feature methods such as `PointCloud.estimate_normals` change the cloud in place, as in Open3D.
They and `transform` run without the GIL and hold the cloud exclusively meanwhile, so another
thread using the cloud raises `RuntimeError` instead of seeing a half-written result.

Every argument is copied and every result is a numpy array that owns its memory, so nothing
raum returns aliases a cloud and nothing a cloud holds aliases your arrays. Results are handed
to numpy without a further copy and are owned by Python from then on; `torch.from_dlpack`
shares them without a copy. Cloud data (positions, attributes) is first copied out of the
cloud: raum works without the GIL and torch ignores read-only flags, so a shared cloud buffer
could be written by another thread while raum reads it.
"""

from raum import cluster, features, filter, io, registration, segment  # noqa: A004  # the module name matches the docs, as raum.io
from raum._raum import KdTree, PointCloud, TriangleMesh

__all__ = [
    "KdTree",
    "PointCloud",
    "TriangleMesh",
    "cluster",
    "features",
    "filter",
    "io",
    "registration",
    "segment",
]
