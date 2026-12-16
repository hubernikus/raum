"""Segmentation: RANSAC fitting of planes, spheres, cylinders, cones and tori.

`fit_primitive` finds the best primitive of a cloud, as `Open3D`'s `segment_plane` does for
planes; `extract_primitives` finds several one after another. Both return float64 model
parameters and the int64 indices of the inliers, as numpy-allocated copies.
"""

from raum._raum import extract_primitives, fit_primitive

__all__ = ["extract_primitives", "fit_primitive"]
