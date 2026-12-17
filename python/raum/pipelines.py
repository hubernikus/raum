"""Pose graphs and multi-scan registration, as Open3D's pose graph pipeline.

A `PoseGraph` holds one pose per scan, mapping it into the world, and edges with the relative
transform, information matrix and uncertain flag that a pairwise registration measured.
`global_optimization` makes the poses agree with the edges and prunes wrong loop closures
(Choi et al. 2015). `multiway_registration` builds and optimizes such a graph from a sequence
of scans. Results do not depend on the number of threads.
"""

from raum._raum import (
    PoseGraph,
    get_information_matrix,
    global_optimization,
    multiway_registration,
)

__all__ = [
    "PoseGraph",
    "get_information_matrix",
    "global_optimization",
    "multiway_registration",
]
