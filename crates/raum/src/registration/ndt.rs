// Derived from Open3D 0.20.0 (MIT), https://github.com/isl-org/Open3D cpp/open3d/pipelines/registration/NormalDistributionsTransform.cpp.
// Copyright (c) 2018-2026 www.open3d.org.

//! The voxel Gaussians of the normal distributions transform (Magnusson 2009, "The
//! Three-Dimensional Normal-Distributions Transform"), as `Open3D`'s `BuildVoxelGaussians`.

use nalgebra::{Matrix3, SymmetricEigen, Vector3};
use rayon::prelude::*;

use super::{count64, f64s};
use crate::spatial::VoxelHash;

/// The fewest points of a voxel with a Gaussian, `Open3D`'s `min_points_per_voxel`.
pub(super) const MIN_POINTS: usize = 6;
/// Covariance eigenvalues are raised to this fraction of the largest, `Open3D`'s
/// `covariance_regularization`.
pub(super) const REGULARIZATION: f64 = 1e-3;

/// The mean and inverse sample covariance of the points in each voxel of `hash`, in its voxel
/// order; a NaN mean for a voxel with fewer than [`MIN_POINTS`] points or no spread.
pub(super) fn gaussians(
    points: &[[f32; 3]],
    hash: &VoxelHash,
) -> (Vec<Vector3<f64>>, Vec<Matrix3<f64>>) {
    hash.iter()
        .map(|(_, idx)| idx)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|idx| {
            let none = (Vector3::repeat(f64::NAN), Matrix3::zeros());
            if idx.len() < MIN_POINTS {
                return none;
            }
            let n = count64(idx.len());
            let pts = || idx.iter().map(|&i| f64s(&points[i as usize]));
            let mean = pts().sum::<Vector3<f64>>() / n;
            let cov = pts()
                .map(|p| (p - mean) * (p - mean).transpose())
                .sum::<Matrix3<f64>>()
                / (n - 1.0);
            let eig = SymmetricEigen::new(cov);
            let max = eig.eigenvalues.max();
            if !(max > 0.0 && max.is_finite()) {
                return none;
            }
            let inv = eig.eigenvalues.map(|v| 1.0 / v.max(max * REGULARIZATION));
            let info =
                eig.eigenvectors * Matrix3::from_diagonal(&inv) * eig.eigenvectors.transpose();
            (mean, info)
        })
        .unzip()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussians_need_six_points_and_are_regularized() {
        // A flat voxel of 8 points: the normal eigenvalue is raised to 1e-3 of the largest.
        let flat: Vec<[f32; 3]> = (0..8_u8)
            .map(|k| {
                [
                    f32::from(k % 4) * 0.2 + 0.1,
                    f32::from(k / 4) * 0.2 + 0.1,
                    0.5,
                ]
            })
            .chain([[1.5, 0.5, 0.5]; 5])
            .collect();
        let hash = VoxelHash::new(&flat, 1.0).unwrap();
        let (means, infos) = gaussians(&flat, &hash);
        assert!((means[0] - Vector3::new(0.4, 0.2, 0.5)).norm() < 1e-6);
        // Sample variances: x 0.1 to 0.7 twice, 0.4 / 7; y 0.1 and 0.3, 0.08 / 7.
        let (var_x, var_y) = (0.4 / 7.0, 0.08 / 7.0);
        let want = [1.0 / var_x, 1.0 / var_y, 1.0 / (var_x * REGULARIZATION)];
        for (d, w) in want.into_iter().enumerate() {
            assert!((infos[0][(d, d)] / w - 1.0).abs() < 1e-5, "{}", infos[0]);
        }
        assert!(means[1].x.is_nan());
    }
}
