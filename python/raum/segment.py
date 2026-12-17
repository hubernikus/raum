"""Segmentation into regions: Euclidean clusters and region growing, as PCL.

Each function returns `[N]` int32 labels, -1 for points in no kept segment and for points with
a NaN or infinite coordinate. Each cloud of a batch is segmented on its own and numbers its
segments from 0. Results do not depend on the number of threads.
"""

from raum._raum import euclidean_clusters, region_growing

__all__ = ["euclidean_clusters", "region_growing"]
