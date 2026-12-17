"""Keypoints and descriptors for global registration.

FPFH, Faster-PFH and SHOT signatures, ISS and Harris 3D keypoints, and feature matching.
Normals, curvature and covariances are `PointCloud` methods, as in Open3D.
"""

from raum._raum import (
    compute_faster_pfh_feature,
    compute_fpfh_feature,
    compute_harris_keypoints,
    compute_iss_keypoints,
    compute_shot_feature,
    match_features,
)

__all__ = [
    "compute_faster_pfh_feature",
    "compute_fpfh_feature",
    "compute_harris_keypoints",
    "compute_iss_keypoints",
    "compute_shot_feature",
    "match_features",
]
