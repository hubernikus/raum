"""Segmentation into regions: Euclidean clusters, region growing and supervoxels, as PCL.

Each function returns `[N]` int32 labels (supervoxels within a `SupervoxelGraph`), -1 for points
in no kept segment and for points with a NaN or infinite coordinate. Each cloud of a batch is
segmented on its own and numbers its segments from 0. Results do not depend on the number of
threads.
"""

from raum._raum import SupervoxelGraph, euclidean_clusters, region_growing, supervoxels

__all__ = [
    "SupervoxelGraph",
    "euclidean_clusters",
    "region_growing",
    "supervoxels",
]
