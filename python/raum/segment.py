"""Segmentation into regions and primitives.

`euclidean_clusters` and `region_growing` work as PCL's. Each returns `[N]` int32 labels, -1 for
points in no kept segment and for points with a NaN or infinite coordinate. Each cloud of a batch
is segmented on its own and numbers its segments from 0.

`fit_primitive` finds the best plane, sphere, cylinder, cone or torus of a cloud by RANSAC, as
`Open3D`'s `segment_plane` does for planes; `extract_primitives` finds several one after another.
Both return float64 model parameters and the int64 indices of the inliers, as numpy-allocated
copies.

Results do not depend on the number of threads.
"""

from raum._raum import euclidean_clusters, extract_primitives, fit_primitive, region_growing

__all__ = ["euclidean_clusters", "extract_primitives", "fit_primitive", "region_growing"]
