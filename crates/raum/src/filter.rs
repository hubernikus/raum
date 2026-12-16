//! Point cloud filters: voxel downsampling, statistical and radius outlier removal, cropping.
//!
//! Every filter works on each batch segment on its own, never mixes segments and keeps their
//! number, so a segment may end up empty. It returns the filtered cloud with recomputed
//! offsets and, per output point, the indices of its source points in the input.
//!
//! Points with a NaN or infinite coordinate are never kept: voxel downsampling skips them,
//! they have no neighbours for the outlier filters and lie in no box.
//!
//! Results do not depend on the number of threads.

use nalgebra::{Point3, Vector3};
use rayon::prelude::*;

use crate::core::{Attribute, Buffer, Error, PointCloud, Result, Transform};
use crate::features::Search;
use crate::spatial::VoxelHash;

/// The source points of each output point of [`voxel_downsample`]: output point `v` is the
/// centroid of the input points `indices[offsets[v]..offsets[v + 1]]`, listed by increasing
/// index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxelPoints {
    /// The start of each output point's sources, `[M + 1]`.
    pub offsets: Vec<usize>,
    /// Indices into the input cloud.
    pub indices: Vec<u32>,
}

/// One point per occupied voxel of side `voxel_size` in metres: the centroid of the points
/// inside, with every attribute aggregated.
///
/// # Voxels
/// A point `p` lies in voxel `floor(p / voxel_size)` per axis, with the grid origin at 0, as
/// [`VoxelHash`] defines it and as `small_gicp`'s `voxelgrid_sampling` does. `Open3D`'s
/// `voxel_down_sample` puts the origin at the bounding-box minimum minus half a voxel instead,
/// so its grid moves with the data; both agree when that corner is a multiple of `voxel_size`
/// on every axis. Points must lie within `±2^31` voxels of the origin (`small_gicp`: `±2^20`,
/// dropping the others).
///
/// # Order
/// Per segment, voxels come in the order of their first point, the same for any number of
/// threads (`Open3D`: hash-map order; `small_gicp`: sorted by voxel coordinates).
///
/// # Aggregation
/// Centroids are accumulated in f64. Attributes per voxel:
/// - [`PointCloud::NORMALS`]: the sum of the finite normals, renormalised; `[0, 0, 0]` when it
///   is zero or every normal is NaN (`Open3D` also skips NaN normals but does not renormalise);
/// - every other f32 attribute, [`PointCloud::COLORS`] and [`PointCloud::COVARIANCES`]
///   included, the element-wise mean in f64, as `Open3D`. Averaged covariances keep the
///   surface shape of the neighbourhoods they were estimated from but are not the covariance
///   of the merged points, which would add the spread of the points around the centroid;
///   GICP pipelines usually re-estimate them on the downsampled cloud anyway;
/// - every i32 attribute, [`PointCloud::LABELS`] included, the most frequent row, ties going
///   to the lexicographically smallest row, so a label row that occurs in no input point is
///   never invented.
///
/// # Errors
/// [`Error::Value`] when `voxel_size` is not positive and finite or a finite point lies
/// outside the voxel range; [`Error::Shape`] when there are more than `u32::MAX` points.
pub fn voxel_downsample(cloud: &PointCloud, voxel_size: f32) -> Result<(PointCloud, VoxelPoints)> {
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    check_u32(points.len())?;
    let mut groups = VoxelPoints {
        offsets: vec![0],
        indices: Vec::with_capacity(points.len()),
    };
    let mut offsets = vec![0];
    for w in cloud.offsets().windows(2) {
        let start = index_u32(w[0]);
        for (_, idx) in VoxelHash::new(&points[w[0]..w[1]], voxel_size)?.iter() {
            groups.indices.extend(idx.iter().map(|&i| start + i));
            groups.offsets.push(groups.indices.len());
        }
        offsets.push(groups.offsets.len() - 1);
    }

    let mut out = PointCloud::batched(mean_rows(cloud.positions(), &groups)?, offsets)?;
    for (name, attr) in cloud.attributes() {
        let row = &attr.shape()[1..];
        let shape = [&[groups.offsets.len() - 1], row].concat();
        let value = match attr {
            Attribute::F32(b) if name == PointCloud::NORMALS => {
                Attribute::F32(Buffer::new(mean_normals(b, &groups)?, shape)?)
            }
            Attribute::F32(b) => Attribute::F32(Buffer::new(mean_rows(b, &groups)?, shape)?),
            Attribute::I32(b) => Attribute::I32(Buffer::new(vote_rows(b, &groups)?, shape)?),
        };
        out.set_attribute(name, value)?;
    }
    Ok((out, groups))
}

/// Removes the points whose mean distance to their `k` nearest neighbours exceeds the mean of
/// that distance over the segment by more than `std_ratio` standard deviations.
///
/// As `Open3D`'s `remove_statistical_outlier`: the `k` neighbours include the point itself
/// (at distance 0), and the standard deviation has Bessel's correction (`n - 1`). Distances
/// are recomputed and averaged in f64. Unlike `Open3D`, a point is kept at exactly the
/// threshold (`Open3D` keeps only points below it, so a cloud of equal mean distances loses
/// every point), a mean distance of 0 (`k = 1`, or `k` coincident points) is a valid one
/// (`Open3D` removes such points and leaves them out of the statistics), and a segment with a
/// single valid point keeps it (`Open3D`: none). The statistics are per batch segment.
///
/// # Errors
/// [`Error::Value`] when `k` is 0 or `std_ratio` is not positive and finite;
/// [`Error::Shape`] when there are more than `u32::MAX` points.
pub fn remove_statistical_outliers(
    cloud: &PointCloud,
    k: usize,
    std_ratio: f32,
) -> Result<(PointCloud, Vec<u32>)> {
    if !(std_ratio.is_finite() && std_ratio > 0.0) {
        return Err(Error::Value(format!(
            "std_ratio must be positive and finite, not {std_ratio}"
        )));
    }
    let lists = Search::Knn(k).neighbors(cloud)?;
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    let p = |i: usize| Vector3::from(points[i]).cast::<f64>();
    // NaN for points without neighbours, which fails the threshold comparison.
    let mean: Vec<f64> = lists
        .offsets
        .par_windows(2)
        .enumerate()
        .map(|(i, w)| {
            let idx = &lists.indices[w[0]..w[1]];
            let sum: f64 = idx.iter().map(|&j| (p(j as usize) - p(i)).norm()).sum();
            sum / count_f64(idx.len())
        })
        .collect();
    let mut threshold = vec![f64::NAN; points.len()];
    for w in cloud.offsets().windows(2) {
        let seg = || mean[w[0]..w[1]].iter().filter(|m| !m.is_nan());
        let n = count_f64(seg().count());
        let mu = seg().sum::<f64>() / n;
        let var = seg().map(|m| (m - mu) * (m - mu)).sum::<f64>() / (n - 1.0);
        let t = mu + f64::from(std_ratio) * if n > 1.0 { var.sqrt() } else { 0.0 };
        threshold[w[0]..w[1]].fill(t);
    }
    keep(cloud, |i| mean[i] <= threshold[i])
}

/// Removes the points with fewer than `min_points` other points within `radius` metres in
/// their segment.
///
/// As `Open3D`'s `remove_radius_outlier`, which counts the point itself and keeps it when that
/// count exceeds `nb_points`. The radius is inclusive (distance `<= radius`), as raum's
/// [`KdTree`](crate::spatial::KdTree); `Open3D`'s FLANN search excludes points at exactly the
/// radius.
///
/// # Errors
/// [`Error::Value`] when `min_points` is 0 or `radius` is not positive;
/// [`Error::Shape`] when there are more than `u32::MAX` points.
pub fn remove_radius_outliers(
    cloud: &PointCloud,
    min_points: usize,
    radius: f32,
) -> Result<(PointCloud, Vec<u32>)> {
    if min_points == 0 || radius.is_nan() || radius <= 0.0 {
        return Err(Error::Value(format!(
            "min_points and radius must be positive, not {min_points} and {radius}"
        )));
    }
    let k = min_points.saturating_add(1);
    let lists = Search::Hybrid { radius, k }.neighbors(cloud)?;
    keep(cloud, |i| lists.offsets[i + 1] - lists.offsets[i] == k)
}

/// Keeps the points inside the axis-aligned box from `min` to `max` in metres, boundary
/// included, as `Open3D`'s `crop` with an `AxisAlignedBoundingBox`. Infinite bounds leave an
/// axis open; a flat box (`min == max` on an axis) keeps the points on that plane, which
/// `Open3D` refuses.
///
/// # Errors
/// [`Error::Value`] when a bound is NaN or `min > max` on an axis; [`Error::Shape`] when there
/// are more than `u32::MAX` points.
pub fn crop_box(
    cloud: &PointCloud,
    min: [f32; 3],
    max: [f32; 3],
) -> Result<(PointCloud, Vec<u32>)> {
    if !(0..3).all(|d| min[d] <= max[d]) {
        return Err(Error::Value(format!(
            "box bounds must be ordered and not NaN, not {min:?} to {max:?}"
        )));
    }
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    keep(cloud, |i| {
        (0..3).all(|d| min[d] <= points[i][d] && points[i][d] <= max[d])
    })
}

/// Keeps the points inside the box of side lengths `extents` in metres centred at the origin
/// of `pose`, its edges along the axes of `pose`, boundary included, as `Open3D`'s `crop` with
/// an `OrientedBoundingBox` of centre `pose.translation`, rotation `pose.rotation` and extent
/// `extents`. The test runs in f64.
///
/// # Errors
/// [`Error::Value`] when `pose` is not finite or an extent is negative or NaN;
/// [`Error::Shape`] when there are more than `u32::MAX` points.
pub fn crop_oriented_box(
    cloud: &PointCloud,
    pose: &Transform,
    extents: [f32; 3],
) -> Result<(PointCloud, Vec<u32>)> {
    if !pose.to_homogeneous().iter().all(|v| v.is_finite()) || !extents.iter().all(|&e| e >= 0.0) {
        return Err(Error::Value(format!(
            "the box pose must be finite and its extents non-negative, not {extents:?}"
        )));
    }
    let pose = pose.cast::<f64>();
    let half = extents.map(|e| f64::from(e) / 2.0);
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    keep(cloud, |i| {
        let local = pose.inverse_transform_point(&Point3::from(points[i]).cast());
        (0..3).all(|d| local[d].abs() <= half[d])
    })
}

/// The cloud of the points for which `f` of their index holds, and their indices.
fn keep(cloud: &PointCloud, f: impl Fn(usize) -> bool + Sync) -> Result<(PointCloud, Vec<u32>)> {
    let n = check_u32(cloud.len())?;
    let kept: Vec<u32> = (0..n).into_par_iter().filter(|&i| f(i as usize)).collect();
    Ok((cloud.select(&kept)?, kept))
}

/// The element-wise mean of each group's rows of `b`, in f64.
fn mean_rows(b: &Buffer<f32>, groups: &VoxelPoints) -> Result<Vec<f32>> {
    let data = b.as_slice()?;
    let width: usize = b.shape()[1..].iter().product();
    let mut out = vec![0.0; (groups.offsets.len() - 1) * width];
    if width == 0 {
        return Ok(out);
    }
    out.par_chunks_mut(width)
        .zip(groups.offsets.par_windows(2))
        .for_each_init(
            || vec![0.0_f64; width],
            |sum, (row, g)| {
                sum.fill(0.0);
                let idx = &groups.indices[g[0]..g[1]];
                for &i in idx {
                    let src = &data[i as usize * width..(i as usize + 1) * width];
                    for (s, &v) in sum.iter_mut().zip(src) {
                        *s += f64::from(v);
                    }
                }
                let n = count_f64(idx.len());
                for (v, s) in row.iter_mut().zip(&*sum) {
                    *v = to_f32(s / n);
                }
            },
        );
    Ok(out)
}

/// The renormalised sum of each group's finite normals, `[0, 0, 0]` when it is zero.
fn mean_normals(b: &Buffer<f32>, groups: &VoxelPoints) -> Result<Vec<f32>> {
    let normals: &[[f32; 3]] = b.as_slice()?.as_chunks().0;
    Ok(groups
        .offsets
        .par_windows(2)
        .flat_map_iter(|g| {
            let sum: Vector3<f64> = groups.indices[g[0]..g[1]]
                .iter()
                .map(|&i| Vector3::from(normals[i as usize]).cast::<f64>())
                .filter(|n| n.iter().all(|c| c.is_finite()))
                .sum();
            let norm = sum.norm();
            let unit = if norm > 0.0 { sum / norm } else { sum };
            <[f64; 3]>::from(unit).map(to_f32)
        })
        .collect())
}

/// The most frequent of each group's rows of `b`, ties going to the smallest row.
fn vote_rows(b: &Buffer<i32>, groups: &VoxelPoints) -> Result<Vec<i32>> {
    let data = b.as_slice()?;
    let width: usize = b.shape()[1..].iter().product();
    let mut out = vec![0; (groups.offsets.len() - 1) * width];
    if width == 0 {
        return Ok(out);
    }
    let row = |i: u32| &data[i as usize * width..(i as usize + 1) * width];
    out.par_chunks_mut(width)
        .zip(groups.offsets.par_windows(2))
        .for_each(|(out, g)| {
            let mut idx = groups.indices[g[0]..g[1]].to_vec();
            idx.sort_unstable_by(|&a, &b| row(a).cmp(row(b)));
            let (mut best, mut best_len, mut start) = (0, 0, 0);
            for end in 1..=idx.len() {
                if end == idx.len() || row(idx[end]) != row(idx[start]) {
                    if end - start > best_len {
                        (best, best_len) = (start, end - start);
                    }
                    start = end;
                }
            }
            out.copy_from_slice(row(idx[best]));
        });
    Ok(out)
}

fn check_u32(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::Shape(format!("{n} points do not fit u32 indices")))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "callers check that point counts fit u32"
)]
fn index_u32(i: usize) -> u32 {
    i as u32
}

#[expect(
    clippy::cast_precision_loss,
    reason = "counts fit u32, which f64 holds exactly"
)]
fn count_f64(n: usize) -> f64 {
    n as f64
}

#[expect(clippy::cast_possible_truncation, reason = "f32 is the storage type")]
fn to_f32(x: f64) -> f32 {
    x as f32
}
