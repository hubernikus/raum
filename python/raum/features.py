"""Point feature histograms for global registration: FPFH, Faster-PFH and feature matching.

Normals, curvature and covariances are `PointCloud` methods, as in Open3D.
"""

from raum._raum import compute_faster_pfh_feature, compute_fpfh_feature, match_features

__all__ = ["compute_faster_pfh_feature", "compute_fpfh_feature", "match_features"]
