"""Spatial search structures: the kd-tree (also `raum.KdTree`) and the octree.

Both find exactly the same neighbors, ordered by squared distance, ties by index, for any
number of threads. The octree adds box and ray queries and exposes its cells.
"""

from raum._raum import KdTree, Octree

__all__ = ["KdTree", "Octree"]
