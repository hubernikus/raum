// Derived from PCL 1.14.1 (BSD-3-Clause), https://github.com/PointCloudLibrary/pcl segmentation/include/pcl/segmentation/{region_growing.h,impl/region_growing.hpp,impl/extract_clusters.hpp}.
// Copyright (c) 2009-2012, Willow Garage, Inc.; 2012-, Open Perception, Inc.; region growing by Sergey Ushakov.
//! Region segmentation: Euclidean cluster extraction and region growing, as PCL.
//!
//! Both label every point of a cloud with the index of its cluster or region, or
//! [`UNASSIGNED`] (-1), as `i32` like [`PointCloud::LABELS`]. Each batch segment is segmented on
//! its own and numbers its clusters from 0. Points with a NaN or infinite coordinate are
//! never assigned. Results do not depend on the number of threads.

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use nalgebra::Vector3;
use rayon::prelude::*;

use crate::core::{Attribute, Error, PointCloud, Result};
use crate::features::{CURVATURE, Search};

/// The label of a point in no cluster or region.
pub const UNASSIGNED: i32 = -1;

/// Labels the connected components of the graph that joins points at most `tolerance` metres
/// apart, keeping those of `min_size` to `max_size` points, as PCL's
/// `EuclideanClusterExtraction`.
///
/// Clusters are numbered by decreasing size, as PCL sorts them, ties by their smallest point
/// index (PCL's sort leaves ties unordered). Points of smaller or larger clusters are
/// [`UNASSIGNED`]. The distance is inclusive (`<= tolerance`, compared squared in f32, as
/// [`KdTree`](crate::spatial::KdTree)); PCL's FLANN radius search is exclusive.
///
/// # Errors
/// [`Error::Value`] when `tolerance` is negative or NaN or `min_size > max_size`;
/// [`Error::Shape`] when there are more than `i32::MAX` points.
pub fn euclidean_clusters(
    cloud: &PointCloud,
    tolerance: f32,
    min_size: usize,
    max_size: usize,
) -> Result<Vec<i32>> {
    check_sizes(min_size, max_size)?;
    let n = check_len(cloud.len())?;
    let parent: Vec<AtomicU32> = (0..n).map(AtomicU32::new).collect();
    Search::Radius(tolerance).map(cloud, |i, nb| {
        let i = index_u32(i);
        for j in nb.iter().map(|nb| nb.index).filter(|&j| j < i) {
            union(&parent, i, j);
        }
    })?;
    let root: Vec<u32> = (0..n).into_par_iter().map(|i| find(&parent, i)).collect();
    let finite = finite_points(cloud)?;
    let mut size = vec![0_usize; root.len()];
    for (i, &r) in root.iter().enumerate() {
        if finite[i] {
            size[r as usize] += 1;
        }
    }
    let mut id = vec![UNASSIGNED; root.len()];
    for w in cloud.offsets().windows(2) {
        // A component lies in one segment and its root is its smallest index.
        let mut kept: Vec<usize> = (w[0]..w[1])
            .filter(|&i| root[i] as usize == i && finite[i])
            .filter(|&i| (min_size..=max_size).contains(&size[i]))
            .collect();
        kept.sort_by_key(|&i| (Reverse(size[i]), i));
        for (label, &i) in kept.iter().enumerate() {
            id[i] = label_i32(label);
        }
    }
    Ok(root
        .iter()
        .zip(&finite)
        .map(|(&r, &f)| if f { id[r as usize] } else { UNASSIGNED })
        .collect())
}

/// The settings of [`region_growing`]; the defaults are PCL's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionGrowing {
    /// The number of nearest points, the point itself included, a region grows to.
    pub k: usize,
    /// The largest angle between the normals of a point and a neighbor that joins it, in
    /// degrees; normals are unoriented, so 90 or more joins every neighbor.
    pub angle_deg: f32,
    /// A point with a larger curvature joins a region but grows it no further; `None` lets
    /// every point grow it. Needs the [`CURVATURE`] attribute.
    pub curvature_threshold: Option<f32>,
    /// A point farther than this many metres from the tangent plane of the point it joins
    /// grows the region no further; `None` (the default) skips the test.
    pub residual_threshold: Option<f32>,
    /// Whether a neighbor's normal is compared with that of the point it joins (`true`) or
    /// with that of the region's first point.
    pub smooth_mode: bool,
    /// The fewest points of a kept region.
    pub min_size: usize,
    /// The most points of a kept region.
    pub max_size: usize,
}

impl Default for RegionGrowing {
    fn default() -> Self {
        Self {
            k: 30,
            angle_deg: 30.0,
            curvature_threshold: Some(0.05),
            residual_threshold: None,
            smooth_mode: true,
            min_size: 1,
            max_size: usize::MAX,
        }
    }
}

/// Labels the regions of smoothly varying normals, as PCL's `RegionGrowing`.
///
/// Regions start from the unassigned point of lowest curvature (by index without the
/// [`CURVATURE`] attribute; PCL's sort leaves ties unordered, raum takes the lower index).
/// Breadth first, each region takes the unassigned ones of the `k` nearest points of every
/// growing point whose normal is within `angle_deg` of that point's (or the first point's,
/// without `smooth_mode`); a taken point grows the region further unless it fails the
/// curvature or residual test. Regions are numbered in the order they started, as in PCL, and
/// those with fewer than `min_size` or more than `max_size` points are dropped, leaving their
/// points [`UNASSIGNED`].
///
/// Needs [`PointCloud::NORMALS`], as [`estimate_normals`](crate::features::estimate_normals)
/// sets them together with the curvature. Points with a non-finite coordinate or a zero or
/// non-finite normal (an invalid neighborhood) are never assigned (PCL makes each its own
/// region). A NaN curvature fails no threshold and sorts last. Unlike PCL, which turns one of
/// the curvature and residual tests back on, both may be off.
///
/// # Errors
/// [`Error::Value`] when the cloud has no normals, or no `[N]` f32 curvature while
/// `curvature_threshold` is set, `k` is 0, `angle_deg` is negative or not finite, a threshold
/// is NaN, the residual threshold is not positive (as PCL), or `min_size > max_size`;
/// [`Error::Shape`] when there are more than `i32::MAX` points.
pub fn region_growing(cloud: &PointCloud, settings: &RegionGrowing) -> Result<Vec<i32>> {
    let s = settings;
    check_sizes(s.min_size, s.max_size)?;
    check_len(cloud.len())?;
    if !(s.angle_deg.is_finite() && s.angle_deg >= 0.0)
        || s.curvature_threshold.is_some_and(f32::is_nan)
        || s.residual_threshold.is_some_and(|r| r.is_nan() || r <= 0.0)
    {
        return Err(Error::Value(format!(
            "angle_deg must be non-negative and finite, the thresholds not NaN and the residual \
             threshold positive, not {}, {:?} and {:?}",
            s.angle_deg, s.curvature_threshold, s.residual_threshold
        )));
    }
    let f32s = |name: &str, row: &[usize]| match cloud.attribute(name) {
        Some(Attribute::F32(b)) if &b.shape()[1..] == row => b.as_slice().map(Some),
        _ => Ok(None),
    };
    let normals: &[[f32; 3]] = f32s(PointCloud::NORMALS, &[3])?
        .ok_or_else(|| Error::Value("the cloud has no normals; estimate them first".into()))?
        .as_chunks()
        .0;
    let curvature = f32s(CURVATURE, &[])?;
    if s.curvature_threshold.is_some() && curvature.is_none() {
        return Err(Error::Value(
            "the cloud has no [N] f32 curvature; estimate normals first or disable the \
             curvature threshold"
                .into(),
        ));
    }
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    let finite = finite_points(cloud)?;
    let valid: Vec<bool> = (0..points.len())
        .map(|i| {
            let n = normals[i];
            finite[i] && n.iter().all(|c| c.is_finite()) && n.iter().any(|&c| c != 0.0)
        })
        .collect();
    let lists = Search::Knn(s.k).neighbors(cloud)?;
    let grower = Grower {
        s,
        // cos(90 deg) rounds above 0, which would reject exactly perpendicular normals.
        cos: if s.angle_deg >= 90.0 {
            0.0
        } else {
            to_f32(f64::from(s.angle_deg).to_radians().cos())
        },
        points,
        normals,
        curvature,
        valid: &valid,
        neighbors: &lists,
    };
    let mut labels = vec![UNASSIGNED; points.len()];
    let mut parts = Vec::with_capacity(cloud.batch_size());
    let mut rest = labels.as_mut_slice();
    for w in cloud.offsets().windows(2) {
        let (part, tail) = rest.split_at_mut(w[1] - w[0]);
        parts.push((w[0], part));
        rest = tail;
    }
    parts
        .into_par_iter()
        .for_each(|(start, out)| grower.grow(start, out));
    Ok(labels)
}

/// The inputs of [`region_growing`], shared by the segments.
struct Grower<'a> {
    s: &'a RegionGrowing,
    cos: f32,
    points: &'a [[f32; 3]],
    normals: &'a [[f32; 3]],
    curvature: Option<&'a [f32]>,
    valid: &'a [bool],
    neighbors: &'a crate::spatial::NeighborLists,
}

impl Grower<'_> {
    /// Labels the segment of the points `start..start + out.len()`.
    fn grow(&self, start: usize, out: &mut [i32]) {
        let s = self.s;
        let curv = |i: usize| self.curvature.map_or(0.0, |c| c[i]);
        let mut seeds: Vec<usize> = (start..start + out.len())
            .filter(|&i| self.valid[i])
            .collect();
        if self.curvature.is_some() {
            let key = |i: usize| {
                if curv(i).is_nan() {
                    f32::INFINITY
                } else {
                    curv(i)
                }
            };
            seeds.sort_by(|&a, &b| key(a).total_cmp(&key(b)).then(a.cmp(&b)));
        }
        let normal = |i: usize| Vector3::from(self.normals[i]);
        let mut sizes: Vec<usize> = Vec::new();
        let mut queue = VecDeque::new();
        for first in seeds {
            if out[first - start] != UNASSIGNED {
                continue;
            }
            let region = label_i32(sizes.len());
            out[first - start] = region;
            let mut size = 1;
            queue.push_back(first);
            while let Some(cur) = queue.pop_front() {
                let reference = normal(if s.smooth_mode { cur } else { first });
                let (found, _) = self.neighbors.get(cur).unwrap_or_default();
                for &j in found {
                    let j = j as usize;
                    if out[j - start] != UNASSIGNED
                        || !self.valid[j]
                        || normal(j).dot(&reference).abs() < self.cos
                    {
                        continue;
                    }
                    out[j - start] = region;
                    size += 1;
                    let offset = Vector3::from(self.points[cur]) - Vector3::from(self.points[j]);
                    let curved = s.curvature_threshold.is_some_and(|t| curv(j) > t);
                    let off_plane = s
                        .residual_threshold
                        .is_some_and(|t| normal(cur).dot(&offset).abs() > t);
                    if !curved && !off_plane {
                        queue.push_back(j);
                    }
                }
            }
            sizes.push(size);
        }
        let mut id = vec![UNASSIGNED; sizes.len()];
        let mut next = 0;
        for (r, &size) in sizes.iter().enumerate() {
            if (s.min_size..=s.max_size).contains(&size) {
                id[r] = next;
                next += 1;
            }
        }
        for l in out.iter_mut().filter(|l| **l != UNASSIGNED) {
            *l = id[l.unsigned_abs() as usize];
        }
    }
}

/// The root of `i`, halving its path. Every parent is at most its child, so the root is the
/// smallest index of the set and the links never form a cycle, under any interleaving.
fn find(parent: &[AtomicU32], mut i: u32) -> u32 {
    // Relaxed suffices: parents only decrease, and rayon's join orders the final reads.
    loop {
        let p = parent[i as usize].load(Relaxed);
        if p == i {
            return i;
        }
        let gp = parent[p as usize].load(Relaxed);
        if gp != p {
            let _ = parent[i as usize].compare_exchange_weak(p, gp, Relaxed, Relaxed);
        }
        i = gp;
    }
}

/// Joins the sets of `a` and `b`, linking the larger root under the smaller.
fn union(parent: &[AtomicU32], mut a: u32, mut b: u32) {
    loop {
        a = find(parent, a);
        b = find(parent, b);
        if a == b {
            return;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        // Fails only when another thread linked `hi` meanwhile; then retry from the new roots.
        if parent[hi as usize]
            .compare_exchange(hi, lo, Relaxed, Relaxed)
            .is_ok()
        {
            return;
        }
    }
}

fn finite_points(cloud: &PointCloud) -> Result<Vec<bool>> {
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    Ok(points
        .iter()
        .map(|p| p.iter().all(|c| c.is_finite()))
        .collect())
}

fn check_sizes(min_size: usize, max_size: usize) -> Result<()> {
    if min_size > max_size {
        return Err(Error::Value(format!(
            "min_size must not exceed max_size, not {min_size} and {max_size}"
        )));
    }
    Ok(())
}

/// `n` as u32, checking that labels up to `n - 1` fit i32.
fn check_len(n: usize) -> Result<u32> {
    i32::try_from(n)
        .map(|_| index_u32(n))
        .map_err(|_| Error::Shape(format!("{n} points do not fit i32 labels")))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "callers check that point counts fit i32"
)]
fn index_u32(i: usize) -> u32 {
    i as u32
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "labels are below the point count, which fits i32"
)]
fn label_i32(l: usize) -> i32 {
    l as i32
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "f32 is the comparison type"
)]
fn to_f32(x: f64) -> f32 {
    x as f32
}
