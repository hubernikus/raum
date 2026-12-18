"""Point cloud filters: voxel downsampling, outlier removal, cropping and MLS smoothing.

Every filter works on each cloud of a batch on its own and keeps the batch size, so a cloud may
end up empty. It returns a new cloud and the int64 indices of its points in the input.
Points with a NaN or infinite coordinate are never kept.
The index arrays are numpy-allocated copies, not Rust memory handed to numpy.
"""

from raum._raum import (
    crop_box,
    crop_oriented_box,
    moving_least_squares,
    remove_radius_outliers,
    remove_statistical_outliers,
    voxel_downsample,
)

__all__ = [
    "crop_box",
    "crop_oriented_box",
    "moving_least_squares",
    "remove_radius_outliers",
    "remove_statistical_outliers",
    "voxel_downsample",
]
