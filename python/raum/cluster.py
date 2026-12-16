"""Clustering of 3D points: DBSCAN, HDBSCAN and k-means, as scikit-learn.

Each cloud of a batch is clustered on its own; labels are int32, numbered from 0 per cloud, and
-1 marks noise. Points with a NaN or infinite coordinate get -1 and are left out.
Results do not depend on the number of threads.
"""

from raum._raum import dbscan, hdbscan, kmeans

__all__ = ["dbscan", "hdbscan", "kmeans"]
