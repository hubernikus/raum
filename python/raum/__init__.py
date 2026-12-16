"""raum: Robust Algorithms for Understanding and Modelling of 3D space.

Array arguments take numpy arrays, anything `numpy.asarray` accepts, and CPU tensors with
`__dlpack__` such as torch and jax tensors. Tensors on another device raise `BufferError`.
Positions and float attributes convert to float32, labels and integer attributes to int32;
only conversions within a kind or to a wider kind are made, others raise `TypeError`.

Every argument is copied and every result is a numpy array that owns its memory, so nothing
raum returns aliases a cloud and nothing a cloud holds aliases your arrays. `torch.from_dlpack`
shares the memory of a result without a copy. Sharing a cloud's memory itself is not sound:
raum works without the GIL, torch ignores the DLPack read-only flag, and a write from another
thread could race with raum reading.
"""

from raum import io
from raum._raum import KdTree, PointCloud

__all__ = ["KdTree", "PointCloud", "io"]
