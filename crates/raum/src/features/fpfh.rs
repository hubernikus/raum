// Derived from Open3D 0.20.0 (MIT), https://github.com/isl-org/Open3D cpp/open3d/pipelines/registration/Feature.cpp.
// Copyright (c) 2018-2026 www.open3d.org.
// Derived from KISS-Matcher 1.0.2 (MIT), https://github.com/MIT-SPARK/KISS-Matcher cpp/kiss_matcher/core/kiss_matcher/{FasterPFH,ROBINMatching}.cpp.
// Copyright (c) 2025 MIT-SPARK.

//! Fast point feature histograms (FPFH) for global registration, as `Open3D` and KISS-Matcher
//! compute them, and matching of features between two clouds.
//!
//! A histogram has [`FPFH_BINS`] = 33 bins, 11 for each of the three angles between the
//! normals of a point pair in the Darboux frame of Rusu et al., "Fast Point Feature Histograms
//! (FPFH) for 3D registration" (2009): bins 0 to 10 for the angle `atan2(w·n₂, u·n₁)` over
//! `[-π, π]`, 11 to 21 for `v·n₂` and 22 to 32 for `u·d/|d|`, both over `[-1, 1]`. Angles are
//! computed in f64.

use std::cmp::Ordering;
use std::f64::consts::PI;
use std::sync::atomic::{self, AtomicU32};

use nalgebra::{DMatrix, SymmetricEigen, Vector3};
use rayon::prelude::*;

use super::{Search, covariance, index_u32, normals, to_f32};
use crate::core::{Error, PointCloud, Result};
use crate::spatial::Neighbor;

/// The number of bins of an FPFH signature.
pub const FPFH_BINS: usize = 33;

type Histogram = [f64; FPFH_BINS];

/// The FPFH signature of every point, as `Open3D`'s `compute_fpfh_feature` with the same
/// normals and search.
///
/// The simplified point feature histogram (SPFH) of a point bins the pair features with each
/// neighbor, each adding `100 / (neighbors - 1)`. The FPFH sums the neighbors' SPFHs
/// weighted by `1 / d²` (squared distance; coincident neighbors are skipped), scales each of
/// the three 11-bin blocks to sum to 100 and adds the point's own SPFH. A pair whose distance or
/// Darboux axis `v` is zero, such as coincident points or a zero normal, falls into the middle
/// bins (5, 16, 27), as in `Open3D`. A point without other neighbors gets all zeros.
///
/// The first neighbor of each point is skipped as the point itself, as in `Open3D`; a
/// coincident duplicate in its place contributes exactly what the point would. The search
/// includes points at exactly the radius (`Open3D` excludes them), finds ties at the `k`-th
/// neighbor by index and works within each batch segment. Points with a NaN or infinite
/// coordinate get all zeros.
///
/// # Errors
/// As [`Search::neighbors`]; [`Error::Value`] when the cloud has no normals or a normal is not
/// finite.
pub fn fpfh(cloud: &PointCloud, search: Search) -> Result<Vec<[f32; FPFH_BINS]>> {
    let normals = normals(cloud)?;
    if normals.iter().flatten().any(|c| !c.is_finite()) {
        return Err(Error::Value("normals must be finite".into()));
    }
    let local = Local::new(cloud, search, |_, nb| {
        nb.iter().skip(1).map(|n| n.index).collect()
    })?;
    let (points, normals) = (&local.points, local.take(&normals));
    let at = |i: u32| point(points, i);
    let normal = |i: u32| Vector3::from(normals[i as usize]).cast::<f64>();
    let others = |i: usize| &local.lists[i][..];

    let spfh: Vec<Histogram> = (0..points.len())
        .into_par_iter()
        .map(|i| {
            let mut h = [0.0; FPFH_BINS];
            let nb = others(i);
            let incr = 100.0 / count_f64(nb.len());
            let i = index_u32(i);
            for &j in nb {
                let f = pair_features(at(i), normal(i), at(j), normal(j)).unwrap_or_default();
                for b in bins(f) {
                    h[b] += incr;
                }
            }
            h
        })
        .collect();

    let features: Vec<[f32; FPFH_BINS]> = (0..points.len())
        .into_par_iter()
        .map(|i| {
            let nb = others(i);
            if nb.is_empty() {
                return [0.0; FPFH_BINS];
            }
            let pi = at(index_u32(i));
            let mut f = weighted(nb.iter().filter_map(|&j| {
                let d2 = (at(j) - pi).norm_squared();
                (d2 != 0.0).then(|| (&spfh[j as usize], 1.0 / d2))
            }));
            for (fb, s) in f.iter_mut().zip(&spfh[i]) {
                *fb += s;
            }
            f.map(to_f32)
        })
        .collect();
    Ok(local.back(&features))
}

/// The parameters of [`faster_pfh`]; KISS-Matcher uses `3 voxel`, `5 voxel` and `1.0` for its
/// voxel size `voxel`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FasterPfh {
    /// The radius of the normal estimate in meters, at most `fpfh_radius`.
    pub normal_radius: f32,
    /// The radius of the histograms in meters.
    pub fpfh_radius: f32,
    /// Points whose normal neighborhood has a linearity `(λ₂ - λ₁) / λ₂` (largest
    /// eigenvalues `λ₂ ≥ λ₁`) above this get no normal; 1 or more keeps every point.
    pub max_linearity: f32,
}

/// The points [`faster_pfh`] describes and their signatures.
#[derive(Debug, Clone, PartialEq)]
pub struct Keypoints {
    /// The indices of the described points, ascending.
    pub indices: Vec<u32>,
    /// The signature of each described point.
    pub features: Vec<[f32; FPFH_BINS]>,
}

/// The Faster-PFH signatures of KISS-Matcher (Lim et al., "KISS-Matcher: Fast and Robust Point
/// Cloud Registration Revisited", 2025): normals and FPFH from one radius search, for the points
/// that have a reliable normal.
///
/// Neighbors lie strictly within `fpfh_radius`, as KISS-Matcher's search. A point with at
/// least 3 neighbors within `normal_radius`, itself included, that are not all coincident and
/// whose linearity is at most `max_linearity` gets a normal, the eigenvector of the smallest
/// eigenvalue of their covariance, flipped to face the origin (the sensor of a scan). A point
/// with a normal and at least 3 neighbors with a normal, itself included, is a keypoint.
///
/// The SPFH of a keypoint bins the pair features with each other neighbor with a normal, each
/// adding `100 / count`; pairs whose distance or Darboux axis is zero add nothing. Its signature
/// sums the SPFHs of its keypoint neighbors, itself included, weighted by `1 / d²` (1 for
/// coincident points), and scales each 11-bin block to sum to 100. Unlike `Open3D`'s FPFH, the
/// point's own SPFH is part of the normalized sum.
///
/// Deviations from KISS-Matcher 1.0.2, whose descriptors its Python API does not expose:
/// - its SPFH loop also bins neighbors without a normal (the skip test joins "no normal" and
///   "itself" with `&&`); their NaN angles land in bins 0 and 11 on x86. Here they are skipped,
///   as the bin increment, which counts only neighbors with a normal, intends;
/// - coincident neighborhoods get no normal here instead of an arbitrary one;
/// - angles and sums are f64 instead of f32;
/// - keypoints come in index order instead of a thread-dependent order.
///
/// The search works within each batch segment; normals face the origin in every segment.
///
/// # Errors
/// [`Error::Value`] when a radius is not positive, its square not finite, `normal_radius`
/// exceeds `fpfh_radius` or `max_linearity` is NaN.
pub fn faster_pfh(cloud: &PointCloud, params: FasterPfh) -> Result<Keypoints> {
    let FasterPfh {
        normal_radius,
        fpfh_radius,
        max_linearity,
    } = params;
    for (name, r) in [
        ("normal_radius", normal_radius),
        ("fpfh_radius", fpfh_radius),
    ] {
        if !(r > 0.0 && (r * r).is_finite()) {
            return Err(Error::Value(format!(
                "{name} must be positive with a finite square, not {r}"
            )));
        }
    }
    if normal_radius > fpfh_radius {
        return Err(Error::Value(format!(
            "normal_radius {normal_radius} exceeds fpfh_radius {fpfh_radius}"
        )));
    }
    if max_linearity.is_nan() {
        return Err(Error::Value("max_linearity must not be NaN".into()));
    }
    let all: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    // KISS-Matcher compares f64 squared distances with the f32 square of the radius.
    let (r2, nr2) = (fpfh_radius * fpfh_radius, normal_radius * normal_radius);
    // Pads the inclusive f32 search so that its rounding drops no point the strict f64 test
    // keeps.
    let padded = Search::Radius((fpfh_radius * (1.0 + 1e-4)).min(f32::MAX));
    let local = Local::new(cloud, padded, |i, nb| {
        let pi = point(all, index_u32(i));
        nb.iter()
            .map(|n| n.index)
            .filter(|&j| (point(all, j) - pi).norm_squared() < f64::from(r2))
            .collect()
    })?;
    let points = &local.points[..];
    // The f64 squared distances are cheaper to recompute than to store.
    let near = |i: usize| {
        let pi = point(points, index_u32(i));
        local.lists[i]
            .iter()
            .map(move |&j| (j, (point(points, j) - pi).norm_squared()))
    };

    let normals: Vec<Option<Vector3<f64>>> = (0..points.len())
        .into_par_iter()
        .map(|i| kiss_normal(points, near(i), nr2, max_linearity))
        .collect();
    let keypoint: Vec<bool> = (0..points.len())
        .into_par_iter()
        .map(|i| {
            normals[i].is_some()
                && near(i)
                    .filter(|(j, _)| normals[*j as usize].is_some())
                    .count()
                    >= 3
        })
        .collect();

    let spfh = kiss_spfh(points, &near, &normals, &keypoint);

    let features: Vec<Option<[f32; FPFH_BINS]>> = (0..points.len())
        .into_par_iter()
        .map(|i| {
            keypoint[i].then(|| {
                weighted(near(i).filter_map(|(j, d2)| {
                    let w = if d2 == 0.0 { 1.0 } else { 1.0 / d2 };
                    Some((spfh[j as usize].as_ref()?, w))
                }))
                .map(to_f32)
            })
        })
        .collect();
    let indices: Vec<u32> = (0..points.len())
        .filter(|&i| keypoint[local.inv[i] as usize])
        .map(index_u32)
        .collect();
    let features = indices
        .par_iter()
        .filter_map(|&i| features[local.inv[i as usize] as usize])
        .collect();
    Ok(Keypoints { indices, features })
}

/// The positions and neighbor lists of a search in the order of its kd-tree, in which
/// neighbors lie close in memory: the passes over neighbors then find their data in cache,
/// twice as fast as on a shuffled cloud. Each point sees its neighbors in the search's order,
/// so the sums over them come out bit for bit the same.
struct Local {
    /// The point at each position.
    order: Vec<u32>,
    /// The position of each point.
    inv: Vec<u32>,
    points: Vec<[f32; 3]>,
    /// The neighbors of each position, as positions.
    lists: Vec<Vec<u32>>,
}

impl Local {
    /// `select` picks the neighbors of a point, as point indices, from the search's.
    fn new(
        cloud: &PointCloud,
        search: Search,
        select: impl Fn(usize, &[Neighbor]) -> Vec<u32> + Sync,
    ) -> Result<Self> {
        let (order, mut lists) = search.map_in_order(cloud, select)?;
        let mut inv = vec![0; order.len()];
        for (k, &i) in order.iter().enumerate() {
            inv[i as usize] = index_u32(k);
        }
        lists
            .par_iter_mut()
            .for_each(|nb| nb.iter_mut().for_each(|j| *j = inv[*j as usize]));
        let all: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
        let points = order.iter().map(|&i| all[i as usize]).collect();
        Ok(Self {
            order,
            inv,
            points,
            lists,
        })
    }

    /// Per-point `data` in this order.
    fn take<T: Copy>(&self, data: &[T]) -> Vec<T> {
        self.order.iter().map(|&i| data[i as usize]).collect()
    }

    /// Data in this order back in point order.
    fn back<T: Copy + Send + Sync>(&self, data: &[T]) -> Vec<T> {
        self.inv.par_iter().map(|&k| data[k as usize]).collect()
    }
}

/// The SPFH of each keypoint of [`faster_pfh`], `None` for the other points.
fn kiss_spfh<I: Iterator<Item = (u32, f64)>>(
    points: &[[f32; 3]],
    near: &(impl Fn(usize) -> I + Sync),
    normals: &[Option<Vector3<f64>>],
    keypoint: &[bool],
) -> Vec<Option<Histogram>> {
    // Bin counts per keypoint. A pair's features are the same from either end unless its
    // projections tie, so each pair of keypoints is computed once, by its lower index; the
    // integer counts make the result independent of the order.
    let counts: Vec<[AtomicU32; FPFH_BINS]> = (0..points.len())
        .map(|_| std::array::from_fn(|_| AtomicU32::new(0)))
        .collect();
    let add = |i: usize, f: Option<[f64; 3]>| {
        for b in f.map(bins).into_iter().flatten() {
            counts[i][b].fetch_add(1, atomic::Ordering::Relaxed);
        }
    };
    (0..points.len())
        .into_par_iter()
        .filter(|&i| keypoint[i])
        .for_each(|i| {
            let (pi, ni) = (point(points, index_u32(i)), normals[i]);
            for (j, _) in near(i) {
                let j = j as usize;
                let (Some(ni), Some(nj)) = (ni, normals[j]) else {
                    continue;
                };
                if j == i || (keypoint[j] && j < i) {
                    continue;
                }
                let pj = point(points, index_u32(j));
                let f = pair_features(pi, ni, pj, nj);
                add(i, f);
                if keypoint[j] {
                    add(
                        j,
                        if tie(pi, ni, pj, nj) {
                            pair_features(pj, nj, pi, ni)
                        } else {
                            f
                        },
                    );
                }
            }
        });
    (0..points.len())
        .into_par_iter()
        .map(|i| {
            if !keypoint[i] {
                return None;
            }
            let others = near(i)
                .filter(|&(j, _)| j as usize != i && normals[j as usize].is_some())
                .count();
            let incr = 100.0 / count_f64(others);
            // Repeated addition, bit for bit as adding `incr` once per pair.
            Some(std::array::from_fn(|b| {
                (0..counts[i][b].load(atomic::Ordering::Relaxed)).fold(0.0, |h, _| h + incr)
            }))
        })
        .collect()
}

/// The normal of KISS-Matcher for a point with the neighbors `nb` and their squared distances
/// in f64: from those within the squared normal radius `nr2`, facing the origin; `None` for
/// fewer than 3 neighbors, coincident points or a linearity above `max_linearity`.
fn kiss_normal(
    points: &[[f32; 3]],
    nb: impl Iterator<Item = (u32, f64)> + Clone,
    nr2: f32,
    max_linearity: f32,
) -> Option<Vector3<f64>> {
    if nb.clone().count() < 3 {
        return None;
    }
    // KISS-Matcher stores the squared distances as f32 before this comparison.
    let near: Vec<Neighbor> = nb
        .map(|(index, d2)| Neighbor {
            index,
            dist2: to_f32(d2),
        })
        .filter(|n| n.dist2 < nr2)
        .collect();
    let eig = SymmetricEigen::new(covariance(points, &near)?);
    let normal = eig.eigenvectors.column(eig.eigenvalues.imin()).normalize();
    let mut l = eig.eigenvalues.map(|v| v.max(0.0));
    l.as_mut_slice().sort_by(f64::total_cmp);
    if (l[2] - l[1]) / l[2] > f64::from(max_linearity) {
        return None;
    }
    let mean: Vector3<f64> = near.iter().map(|n| point(points, n.index)).sum();
    Some(if mean.dot(&normal) > 0.0 {
        -normal
    } else {
        normal
    })
}

/// The sum of the histograms times their weights, each 11-bin block scaled to sum to 100
/// (left at 0 when it sums to 0).
fn weighted<'a>(terms: impl Iterator<Item = (&'a Histogram, f64)>) -> Histogram {
    let mut f = [0.0; FPFH_BINS];
    let mut sum = [0.0; 3];
    for (h, w) in terms {
        for (b, (fb, s)) in f.iter_mut().zip(h).enumerate() {
            let val = s * w;
            sum[b / 11] += val;
            *fb += val;
        }
    }
    let scale = sum.map(|s| if s == 0.0 { s } else { 100.0 / s });
    for (b, fb) in f.iter_mut().enumerate() {
        *fb *= scale[b / 11];
    }
    f
}

/// The correspondences `[source, target]` between two sets of features, by index, ordered by
/// source: each source feature's nearest target feature in Euclidean distance, ties to the
/// lowest index.
///
/// With `mutual`, a pair is kept only when the source feature is also the nearest of the
/// target feature among the sources (ties to the lowest index). With `max_ratio`, Lowe's ratio
/// test keeps a pair only when the nearest distance is at most `max_ratio` times the second
/// nearest (always, with a single target). KISS-Matcher queries from the smaller cloud with both
/// tests, a ratio of 0.9 on squared distances (`max_ratio = sqrt(0.9)`) and a squared feature
/// distance of at most 900; `Open3D`'s `correspondences_from_features` keeps the mutual pairs only when
/// they are enough and otherwise all source-to-target pairs.
///
/// The search is exact (see `FeatureTree`), in parallel, and its result does not
/// depend on the number of threads.
///
/// # Errors
/// [`Error::Value`] when a feature is not finite, there are more than `u32::MAX` features or
/// `max_ratio` is not in `(0, 1]`.
pub fn match_features<const D: usize>(
    source: &[[f32; D]],
    target: &[[f32; D]],
    mutual: bool,
    max_ratio: Option<f32>,
) -> Result<Vec<[u32; 2]>> {
    if source
        .iter()
        .chain(target)
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(Error::Value("features must be finite".into()));
    }
    if u32::try_from(source.len().max(target.len())).is_err() {
        return Err(Error::Value("too many features for u32 indices".into()));
    }
    if let Some(r) = max_ratio
        && !(r > 0.0 && r <= 1.0)
    {
        return Err(Error::Value(format!(
            "max_ratio must be in (0, 1], not {r}"
        )));
    }
    let ratio2 = max_ratio.map(|r| f64::from(r) * f64::from(r));
    let target_tree = FeatureTree::new(target);
    let forward: Vec<Option<u32>> = source
        .par_iter()
        .map(|q| {
            let (j, best, second) = target_tree.nearest(q)?;
            let ok = ratio2.is_none_or(|r2| f64::from(best) <= r2 * f64::from(second));
            ok.then_some(j)
        })
        .collect();
    let mut matched: Vec<u32> = forward.iter().flatten().copied().collect();
    let reverse: Vec<u32> = if mutual {
        matched.sort_unstable();
        matched.dedup();
        let source_tree = FeatureTree::new(source);
        matched
            .par_iter()
            .map(|&j| {
                source_tree
                    .nearest(&target[j as usize])
                    .map_or(u32::MAX, |(i, _, _)| i)
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(forward
        .iter()
        .enumerate()
        .filter_map(|(i, j)| {
            let (i, j) = (index_u32(i), (*j)?);
            let back = |k| reverse[k] == i;
            (!mutual || matched.binary_search(&j).is_ok_and(back)).then_some([i, j])
        })
        .collect())
}

/// Principal components of the features that bound their distances from below.
const FEATURE_RANK: usize = 8;

/// Features sampled to estimate the principal axes; the axes only steer the pruning, so any
/// sample keeps the search exact.
const FEATURE_SAMPLE: usize = 1024;

/// An exact nearest-neighbor index for high-dimensional features (FPFH, SHOT), where a
/// kd-tree prunes little: the features sorted along their principal axis in blocks of 8,
/// scanned outward from the query until the gap along that axis exceeds the second best
/// distance; the distance in the first [`FEATURE_RANK`] principal components, 8 lanes at a
/// time, skips most features before their exact [`dist2`].
struct FeatureTree<'a, const D: usize> {
    set: &'a [[f32; D]],
    mean: [f64; D],
    axes: [[f64; D]; FEATURE_RANK],
    order: Vec<u32>,
    /// The principal components of `order`'s features, transposed per block of 8.
    blocks: Vec<[[f32; 8]; FEATURE_RANK]>,
    /// Their squared norms, infinite past the end.
    norms: Vec<[f32; 8]>,
    /// The largest squared distance of a feature from `mean`.
    spread: f64,
}

impl<'a, const D: usize> FeatureTree<'a, D> {
    fn new(set: &'a [[f32; D]]) -> Self {
        let mut tree = Self {
            set,
            mean: [0.0; D],
            axes: [[0.0; D]; FEATURE_RANK],
            order: Vec::new(),
            blocks: Vec::new(),
            norms: Vec::new(),
            spread: 0.0,
        };
        if set.is_empty() {
            return tree;
        }
        // Below 4 D features the eigendecomposition costs more than the exhaustive scan that
        // zero axes make.
        if set.len() >= 4 * D {
            tree.find_axes();
        }
        let projected: Vec<([f32; FEATURE_RANK], f64)> =
            set.par_iter().map(|f| tree.project(f)).collect();
        tree.spread = projected.iter().map(|p| p.1).fold(0.0, f64::max);
        tree.order = (0..set.len()).map(index_u32).collect();
        tree.order.sort_unstable_by(|&a, &b| {
            projected[a as usize].0[0]
                .total_cmp(&projected[b as usize].0[0])
                .then(a.cmp(&b))
        });
        for block in tree.order.chunks(8) {
            // Past the end, the last feature again, so that lane 7 holds the block's largest
            // first component.
            let x = |j: usize| projected[block[j.min(block.len() - 1)] as usize].0;
            tree.blocks
                .push(std::array::from_fn(|a| std::array::from_fn(|j| x(j)[a])));
            tree.norms.push(std::array::from_fn(|j| {
                if j < block.len() {
                    norm2(&x(j))
                } else {
                    f32::INFINITY
                }
            }));
        }
        tree
    }

    /// The principal axes of a sample of the features, by decreasing variance.
    fn find_axes(&mut self) {
        let sample: Vec<&[f32; D]> = self
            .set
            .iter()
            .step_by(self.set.len().div_ceil(FEATURE_SAMPLE))
            .collect();
        #[expect(clippy::cast_precision_loss, reason = "at most FEATURE_SAMPLE")]
        let n = sample.len() as f64;
        for f in &sample {
            for (m, v) in self.mean.iter_mut().zip(*f) {
                *m += f64::from(*v) / n;
            }
        }
        let x = DMatrix::from_fn(sample.len(), D, |i, k| {
            f64::from(sample[i][k]) - self.mean[k]
        });
        let eig = SymmetricEigen::new(x.transpose() * x);
        let mut by_variance: Vec<usize> = (0..D).collect();
        by_variance.sort_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));
        for (axis, &c) in self.axes.iter_mut().zip(&by_variance) {
            *axis = std::array::from_fn(|k| eig.eigenvectors[(k, c)]);
        }
    }

    /// The first principal components of `f`, and its squared distance from the mean.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounded once, which the search's slack covers"
    )]
    fn project(&self, f: &[f32; D]) -> ([f32; FEATURE_RANK], f64) {
        let c: [f64; D] = std::array::from_fn(|k| f64::from(f[k]) - self.mean[k]);
        let x = self
            .axes
            .map(|axis| axis.iter().zip(&c).map(|(a, v)| a * v).sum::<f64>() as f32);
        (x, c.iter().map(|v| v * v).sum())
    }

    /// The index of the nearest feature to `q` (ties to the lowest index), its squared distance
    /// and the second smallest squared distance (infinite with one feature); exactly what an
    /// exhaustive search finds.
    fn nearest(&self, q: &[f32; D]) -> Option<(u32, f32, f32)> {
        if self.blocks.is_empty() {
            return None;
        }
        let (x, spread) = self.project(q);
        let nx = norm2(&x);
        // Every bound below is within (FEATURE_RANK + D / 4 + 50) u (|q - mean|² + spread) of
        // the true one, and the true bounds are below the exact distance's; underflow adds at
        // most a few `MIN_POSITIVE`. Overflow makes the slack infinite and visits everything.
        #[expect(clippy::cast_possible_truncation, reason = "saturates to infinity")]
        #[expect(clippy::cast_precision_loss, reason = "a slack factor")]
        let slack = ((D as f64 + 64.0)
            * (0.5 * f64::from(f32::EPSILON) * (spread + self.spread)
                + f64::from(f32::MIN_POSITIVE))) as f32;
        let mut best = [(f32::INFINITY, u32::MAX); 2];
        let visit = |b: usize, best: &mut [(f32, u32); 2]| {
            let mut dot = [0.0_f32; 8];
            for (xa, row) in x.iter().zip(&self.blocks[b]) {
                for (d, r) in dot.iter_mut().zip(row) {
                    *d += xa * r;
                }
            }
            let bound = std::array::from_fn::<f32, 8, _>(|j| nx + self.norms[b][j] - 2.0 * dot[j]);
            let limit = best[1].0 + slack;
            if bound.iter().all(|&l| l > limit) {
                return;
            }
            for (&i, l) in self.order[8 * b..].iter().zip(bound) {
                // Not `<=`: a NaN bound from overflow must not skip the feature.
                if l > best[1].0 + slack {
                    continue;
                }
                let c = (dist2(q, &self.set[i as usize]), i);
                let less =
                    |x: (f32, u32), y: (f32, u32)| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).is_lt();
                if less(c, best[0]) {
                    best[1] = best[0];
                    best[0] = c;
                } else if less(c, best[1]) {
                    best[1] = c;
                }
            }
        };
        let start = self
            .blocks
            .partition_point(|block| block[0][7] < x[0])
            .min(self.blocks.len() - 1);
        for (b, block) in self.blocks.iter().enumerate().skip(start) {
            let gap = block[0][0] - x[0];
            if gap > 0.0 && gap * gap > best[1].0 + slack {
                break;
            }
            visit(b, &mut best);
        }
        for (b, block) in self.blocks[..start].iter().enumerate().rev() {
            let gap = x[0] - block[0][7];
            if gap > 0.0 && gap * gap > best[1].0 + slack {
                break;
            }
            visit(b, &mut best);
        }
        Some((best[0].1, best[0].0, best[1].0))
    }
}

/// The squared norm, summed in `f64` and rounded once.
#[expect(clippy::cast_possible_truncation, reason = "rounded once")]
fn norm2(x: &[f32; FEATURE_RANK]) -> f32 {
    x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() as f32
}

/// The squared distance in eight lanes, so that it vectorizes; the order is fixed, so the
/// result is too.
fn dist2<const D: usize>(a: &[f32; D], b: &[f32; D]) -> f32 {
    let mut acc = [0.0_f32; 8];
    // Lane `k % 8` takes term `k`, in whole chunks of 8 so that long features vectorize too.
    let ((a8, a_tail), (b8, b_tail)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in a8.iter().zip(b8) {
        for (s, (x, y)) in acc.iter_mut().zip(x.iter().zip(y)) {
            let d = x - y;
            *s += d * d;
        }
    }
    for (s, (x, y)) in acc.iter_mut().zip(a_tail.iter().zip(b_tail)) {
        let d = x - y;
        *s += d * d;
    }
    acc.iter().sum()
}

/// The angles `(atan2(w·n₂, u·n₂), v·n₂, u·d/|d|)` of the pair in the Darboux frame `u = n₁,
/// v = d × u / |d × u|, w = u × v` with `d = p₂ - p₁`, the points swapped so that `u` makes the
/// larger angle with `d`; `None` when `d` or `d × u` is zero.
fn pair_features(
    p1: Vector3<f64>,
    n1: Vector3<f64>,
    p2: Vector3<f64>,
    n2: Vector3<f64>,
) -> Option<[f64; 3]> {
    let (mut d, a1, a2) = projections(p1, n1, p2, n2)?;
    let (u, n2, f3) = if a1.abs() < a2.abs() {
        d = -d;
        (n2, n1, -a2)
    } else {
        (n1, n2, a1)
    };
    let v = d.cross(&u);
    let v_norm = v.norm();
    if v_norm == 0.0 {
        return None;
    }
    let v = v / v_norm;
    let w = u.cross(&v);
    Some([w.dot(&n2).atan2(u.dot(&n2)), v.dot(&n2), f3])
}

/// Whether [`pair_features`] differs with the points swapped: IEEE negation is exact, so the
/// swap picks the same frame unless both normals make the same angle with `d`.
fn tie(p1: Vector3<f64>, n1: Vector3<f64>, p2: Vector3<f64>, n2: Vector3<f64>) -> bool {
    // Neither orientation swaps exactly when neither projection is smaller.
    projections(p1, n1, p2, n2).is_some_and(|(_, a1, a2)| {
        matches!(
            a1.abs().partial_cmp(&a2.abs()),
            Some(Ordering::Equal) | None
        )
    })
}

/// `d = p₂ - p₁` and the projections `n·d/|d|` of both normals; `None` when `d` is zero.
fn projections(
    p1: Vector3<f64>,
    n1: Vector3<f64>,
    p2: Vector3<f64>,
    n2: Vector3<f64>,
) -> Option<(Vector3<f64>, f64, f64)> {
    let d = p2 - p1;
    let dist = d.norm();
    (dist != 0.0).then(|| (d, n1.dot(&d) / dist, n2.dot(&d) / dist))
}

/// The histogram bins of the pair features `f`, one per 11-bin block.
fn bins(f: [f64; 3]) -> [usize; 3] {
    [
        bin(11.0 * (f[0] + PI) / (2.0 * PI)),
        11 + bin(11.0 * (f[1] + 1.0) * 0.5),
        22 + bin(11.0 * (f[2] + 1.0) * 0.5),
    ]
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to 0..=10 first; NaN casts to 0"
)]
fn bin(x: f64) -> usize {
    x.floor().clamp(0.0, 10.0) as usize
}

pub(super) fn point(points: &[[f32; 3]], i: u32) -> Vector3<f64> {
    Vector3::from(points[i as usize]).cast::<f64>()
}

/// `n` as f64; neighbor counts are far below 2^53.
#[expect(clippy::cast_precision_loss, reason = "counts are far below 2^53")]
pub(super) fn count_f64(n: usize) -> f64 {
    n as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::estimate_normals;

    /// A wavy patch of 20 x 20 points with 0.1 m spacing.
    fn wavy() -> Vec<f32> {
        (0..400_u16)
            .flat_map(|i| {
                let (x, y) = (f32::from(i % 20) * 0.1, f32::from(i / 20) * 0.1);
                [x, y, (3.0 * x).sin() * 0.2 + (2.0 * y).cos() * 0.1]
            })
            .collect()
    }

    fn with_normals(xyz: Vec<f32>, offsets: Vec<usize>) -> PointCloud {
        let mut c = PointCloud::batched(xyz, offsets).unwrap();
        estimate_normals(&mut c, Search::Knn(10)).unwrap();
        c
    }

    #[test]
    fn pair_features_of_known_pairs() {
        let v = |x: f64, y: f64, z: f64| Vector3::new(x, y, z);
        // Parallel normals perpendicular to the pair: all angles zero, the middle bins.
        let f = pair_features(v(0., 0., 0.), v(0., 0., 1.), v(1., 0., 0.), v(0., 0., 1.)).unwrap();
        assert_eq!(f, [0.0, 0.0, 0.0]);
        assert_eq!(bins(f), [5, 16, 27]);
        // n2 tilted by 45 degrees towards the pair makes the larger angle with it, so the
        // points swap: u = n2, v = y, w = (-1, 0, 1) / sqrt(2).
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let f = pair_features(v(0., 0., 0.), v(0., 0., 1.), v(1., 0., 0.), v(h, 0., h)).unwrap();
        let want = [PI / 4.0, 0.0, -h];
        assert!(
            f.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-15),
            "{f:?}"
        );
        assert_eq!(bins(f), [6, 16, 23]);
        assert_eq!(
            pair_features(v(1., 2., 3.), v(0., 0., 1.), v(1., 2., 3.), v(1., 0., 0.)),
            None
        );
        assert_eq!(
            pair_features(v(0., 0., 0.), v(0., 0., 0.), v(1., 0., 0.), v(0., 0., 1.)),
            None
        );
        assert_eq!(bin(f64::NAN), 0);
        assert_eq!(bin(11.0), 10);
        assert_eq!(bin(-0.5), 0);
    }

    #[test]
    fn fpfh_sums_and_plane_signature() {
        let c = with_normals(wavy(), vec![0, 400]);
        let f = fpfh(
            &c,
            Search::Hybrid {
                radius: 0.25,
                k: 30,
            },
        )
        .unwrap();
        assert_eq!(f.len(), 400);
        for h in &f {
            // Neighbor blocks sum to 100 and the own SPFH adds 100 more.
            for block in h.chunks(11) {
                let s: f32 = block.iter().sum();
                assert!((s - 200.0).abs() < 1e-3, "{s}");
            }
        }
        // On a plane every pair has parallel normals perpendicular to it.
        let xyz: Vec<f32> = (0..100_u8)
            .flat_map(|i| [f32::from(i % 10) * 0.1, f32::from(i / 10) * 0.1, 1.0])
            .collect();
        let mut c = with_normals(xyz, vec![0, 100]);
        crate::features::orient_normals_towards_direction(&mut c, [0.0, 0.0, 1.0]).unwrap();
        for h in fpfh(&c, Search::Knn(8)).unwrap() {
            for (b, v) in h.iter().enumerate() {
                let want = if [5, 16, 27].contains(&b) { 200.0 } else { 0.0 };
                assert!((v - want).abs() < 1e-3, "{b} {v}");
            }
        }
    }

    #[test]
    fn fpfh_edge_cases() {
        // A lone point, a NaN point and a coincident pair in their own segments.
        let xyz = vec![
            0.0,
            0.0,
            0.0,
            f32::NAN,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ];
        let mut c = PointCloud::batched(xyz, vec![0, 1, 2, 4]).unwrap();
        c.set_attribute(
            PointCloud::NORMALS,
            crate::Attribute::F32(
                crate::Buffer::new([0.0, 0.0, 1.0].repeat(4), vec![4, 3]).unwrap(),
            ),
        )
        .unwrap();
        let f = fpfh(&c, Search::Knn(5)).unwrap();
        assert_eq!(f[0], [0.0; FPFH_BINS]);
        assert_eq!(f[1], [0.0; FPFH_BINS]);
        // The duplicate is skipped in the weighting, so only the SPFH (middle bins) remains.
        for h in &f[2..] {
            for (b, v) in h.iter().enumerate() {
                assert_eq!(*v, if [5, 16, 27].contains(&b) { 100.0 } else { 0.0 });
            }
        }
        assert!(
            fpfh(&PointCloud::new(vec![]).unwrap(), Search::Knn(5))
                .is_err_and(|e| matches!(e, Error::Value(_)))
        );
        let mut empty = PointCloud::new(vec![]).unwrap();
        estimate_normals(&mut empty, Search::Knn(5)).unwrap();
        assert_eq!(fpfh(&empty, Search::Knn(5)).unwrap().len(), 0);
        let mut bad = c.clone();
        bad.set_attribute(
            PointCloud::NORMALS,
            crate::Attribute::F32(crate::Buffer::new(vec![f32::NAN; 12], vec![4, 3]).unwrap()),
        )
        .unwrap();
        assert!(matches!(fpfh(&bad, Search::Knn(5)), Err(Error::Value(_))));
        assert!(matches!(fpfh(&c, Search::Knn(0)), Err(Error::Value(_))));
    }

    #[test]
    fn fpfh_is_invariant_to_rigid_motion_and_batches() {
        let xyz = wavy();
        let c = with_normals(xyz.clone(), vec![0, 400]);
        let search = Search::Radius(0.25);
        let f = fpfh(&c, search).unwrap();
        // The same patch twice in one batch gives the same signatures in both segments.
        let twice = with_normals([xyz.clone(), xyz].concat(), vec![0, 400, 800]);
        let g = fpfh(&twice, search).unwrap();
        assert_eq!(&g[..400], &f[..]);
        assert_eq!(&g[400..], &f[..]);
        // A rotated and moved copy keeps its signatures up to rounding.
        let mut moved = c.clone();
        let rot = nalgebra::UnitQuaternion::from_euler_angles(0.3, -0.2, 1.1);
        moved.transform(&nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::new(1.0, -2.0, 0.5),
            rot,
        ));
        let h = fpfh(&moved, search).unwrap();
        let max = f
            .iter()
            .flatten()
            .zip(h.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max < 1e-2, "{max}");
    }

    #[test]
    fn faster_pfh_keypoints_and_normalization() {
        // The patch plus two far points, too few for a normal.
        let mut xyz = wavy();
        xyz.extend([9.0, 9.0, 9.0, 9.05, 9.0, 9.0]);
        let c = PointCloud::new(xyz).unwrap();
        let params = FasterPfh {
            normal_radius: 0.15,
            fpfh_radius: 0.25,
            max_linearity: 1.0,
        };
        let k = faster_pfh(&c, params).unwrap();
        assert_eq!(k.indices, (0..400).collect::<Vec<_>>());
        assert_eq!(k.features.len(), 400);
        for h in &k.features {
            for block in h.chunks(11) {
                let s: f32 = block.iter().sum();
                assert!((s - 100.0).abs() < 1e-3, "{s}");
            }
        }
        // Collinear points have linearity 1, so a threshold below 1 drops them, and a tiny
        // normal radius leaves fewer than 3 neighbors everywhere.
        let mut line = vec![];
        for i in 0..10_u8 {
            line.extend([f32::from(i) * 0.05, 0.0, 0.0]);
        }
        let l = PointCloud::new(line).unwrap();
        assert_eq!(faster_pfh(&l, params).unwrap().indices.len(), 10);
        let strict = FasterPfh {
            max_linearity: 0.9,
            ..params
        };
        assert_eq!(faster_pfh(&l, strict).unwrap().indices.len(), 0);
        let tiny = FasterPfh {
            normal_radius: 0.01,
            ..params
        };
        assert_eq!(faster_pfh(&c, tiny).unwrap().indices.len(), 0);
        // Exactly at the radius is outside: points 0.05 apart with radius 0.05 see nobody.
        let at = FasterPfh {
            normal_radius: 0.05,
            fpfh_radius: 0.05,
            max_linearity: 1.0,
        };
        let grid: Vec<f32> = (0..25_u8)
            .flat_map(|i| [f32::from(i % 5) * 0.25, f32::from(i / 5) * 0.25, 0.0])
            .collect();
        let g = PointCloud::new(grid).unwrap();
        assert_eq!(faster_pfh(&g, at).unwrap().indices.len(), 0);
        let wider = FasterPfh {
            normal_radius: 0.2501,
            fpfh_radius: 0.2501,
            max_linearity: 1.0,
        };
        // The 4-neighborhood plus the point itself: corners have exactly 3.
        assert_eq!(faster_pfh(&g, wider).unwrap().indices.len(), 25);
        for bad in [
            FasterPfh {
                normal_radius: 0.3,
                ..params
            },
            FasterPfh {
                fpfh_radius: -1.0,
                ..params
            },
            FasterPfh {
                normal_radius: f32::NAN,
                ..params
            },
            FasterPfh {
                fpfh_radius: f32::INFINITY,
                ..params
            },
            FasterPfh {
                max_linearity: f32::NAN,
                ..params
            },
        ] {
            assert!(
                matches!(faster_pfh(&c, bad), Err(Error::Value(_))),
                "{bad:?}"
            );
        }
        assert_eq!(
            faster_pfh(&PointCloud::new(vec![]).unwrap(), params)
                .unwrap()
                .indices
                .len(),
            0
        );
    }

    #[test]
    fn faster_pfh_normals_face_the_origin() {
        // A patch around z = 1 and its mirror image through z = 0. Normals facing the origin
        // mirror too, which keeps the angles atan2(w·n₂, u·n₂) and u·d and negates v·n₂.
        let up: Vec<f32> = wavy()
            .chunks(3)
            .flat_map(|p| [p[0], p[1], p[2] + 1.0])
            .collect();
        let down: Vec<f32> = up.chunks(3).flat_map(|p| [p[0], p[1], -p[2]]).collect();
        let params = FasterPfh {
            normal_radius: 0.15,
            fpfh_radius: 0.25,
            max_linearity: 1.0,
        };
        let a = faster_pfh(&PointCloud::new(up).unwrap(), params).unwrap();
        let b = faster_pfh(&PointCloud::new(down).unwrap(), params).unwrap();
        assert_eq!(a.indices, b.indices);
        for (x, y) in a.features.iter().zip(&b.features) {
            for k in 0..33 {
                let mirrored = if (11..22).contains(&k) { 32 - k } else { k };
                assert!((x[k] - y[mirrored]).abs() < 1e-2, "{x:?} {y:?}");
            }
        }
    }

    #[test]
    fn faster_pfh_matches_the_per_point_definition() {
        // Each pair is computed once for both ends: on the wavy patch the angles differ, on the
        // flat grid every pair ties.
        let mut xyz = wavy();
        xyz.extend((0..100_u8).flat_map(|i| {
            [
                f32::from(i % 10) * 0.05 + 5.0,
                f32::from(i / 10) * 0.05,
                1.0,
            ]
        }));
        let cloud = PointCloud::new(xyz).unwrap();
        let (radius, nr) = (0.25_f32, 0.15_f32);
        let got = faster_pfh(
            &cloud,
            FasterPfh {
                normal_radius: nr,
                fpfh_radius: radius,
                max_linearity: 0.99,
            },
        )
        .unwrap();
        let pts: &[[f32; 3]] = cloud.positions().as_slice().unwrap().as_chunks().0;
        let at = |i: usize| point(pts, index_u32(i));
        let near: Vec<Vec<(u32, f64)>> = (0..pts.len())
            .map(|i| {
                (0..pts.len())
                    .map(|j| (index_u32(j), (at(j) - at(i)).norm_squared()))
                    .filter(|&(_, d2)| d2 < f64::from(radius * radius))
                    .collect()
            })
            .collect();
        let normal: Vec<_> = near
            .iter()
            .map(|nb| kiss_normal(pts, nb.iter().copied(), nr * nr, 0.99))
            .collect();
        let has = |j: u32| normal[j as usize].is_some();
        let key: Vec<bool> = (0..pts.len())
            .map(|i| has(index_u32(i)) && near[i].iter().filter(|n| has(n.0)).count() >= 3)
            .collect();
        let spfh: Vec<Option<Histogram>> = (0..pts.len())
            .map(|i| {
                let ni = normal[i].filter(|_| key[i])?;
                let others: Vec<u32> = near[i]
                    .iter()
                    .map(|n| n.0)
                    .filter(|&j| j as usize != i && has(j))
                    .collect();
                let mut hist = [0.0; FPFH_BINS];
                for &j in &others {
                    let nj = normal[j as usize].unwrap();
                    let pair = pair_features(at(i), ni, at(j as usize), nj);
                    for b in pair.map(bins).into_iter().flatten() {
                        hist[b] += 100.0 / count_f64(others.len());
                    }
                }
                Some(hist)
            })
            .collect();
        assert!(key[0] && key[450]);
        let indices: Vec<u32> = (0..pts.len()).filter(|&i| key[i]).map(index_u32).collect();
        assert_eq!(got.indices, indices);
        for (&i, sig) in indices.iter().zip(&got.features) {
            let want = weighted(near[i as usize].iter().filter_map(|&(j, d2)| {
                Some((
                    spfh[j as usize].as_ref()?,
                    if d2 == 0.0 { 1.0 } else { 1.0 / d2 },
                ))
            }));
            for (a, b) in sig.iter().zip(want) {
                assert!((f64::from(*a) - b).abs() < 1e-3, "{i}: {a} != {b}");
            }
        }
    }

    #[test]
    fn faster_pfh_is_deterministic_across_threads() {
        let c = PointCloud::new(wavy()).unwrap();
        let params = FasterPfh {
            normal_radius: 0.15,
            fpfh_radius: 0.3,
            max_linearity: 1.0,
        };
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let many = rayon::ThreadPoolBuilder::new()
            .num_threads(7)
            .build()
            .unwrap();
        let a = one.install(|| faster_pfh(&c, params).unwrap());
        let b = many.install(|| faster_pfh(&c, params).unwrap());
        assert_eq!(a, b);
        let c = with_normals(wavy(), vec![0, 400]);
        let a = one.install(|| fpfh(&c, Search::Radius(0.3)).unwrap());
        let b = many.install(|| fpfh(&c, Search::Radius(0.3)).unwrap());
        assert_eq!(a, b);
        let a = one.install(|| match_features(&b, &b[100..], true, Some(0.9)).unwrap());
        let m = many.install(|| match_features(&b, &b[100..], true, Some(0.9)).unwrap());
        assert_eq!(a, m);
    }

    #[test]
    fn feature_tree_equals_exhaustive_search() {
        // Integer-valued features in few levels make many exact distance ties.
        let mut x = 12345_u32;
        let mut next = || {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            f32::from(u8::try_from((x >> 16) % 4).unwrap())
        };
        let set: Vec<[f32; 5]> = (0..700).map(|_| std::array::from_fn(|_| next())).collect();
        let queries: Vec<[f32; 5]> = (0..300).map(|_| std::array::from_fn(|_| next())).collect();
        let tree = FeatureTree::new(&set);
        for q in &queries {
            let mut want = (u32::MAX, f32::INFINITY, f32::INFINITY);
            for (j, f) in set.iter().enumerate() {
                let d = dist2(q, f);
                if d < want.1 {
                    want = (index_u32(j), d, want.1);
                } else if d < want.2 {
                    want.2 = d;
                }
            }
            assert_eq!(tree.nearest(q), Some(want));
        }
        assert_eq!(FeatureTree::<5>::new(&[]).nearest(&queries[0]), None);
        assert_eq!(
            FeatureTree::new(&set[..1]).nearest(&queries[0]).unwrap().2,
            f32::INFINITY
        );
    }

    #[test]
    fn feature_tree_is_exact_at_any_scale() {
        let mut x = 777_u32;
        let mut next = || {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            f32::from(u8::try_from((x >> 16) % 5).unwrap())
        };
        let set: Vec<[f32; 33]> = (0..300).map(|_| std::array::from_fn(|_| next())).collect();
        let queries: Vec<[f32; 33]> = (0..60).map(|_| std::array::from_fn(|_| next())).collect();
        // Squares that underflow to zero or to subnormals, ordinary ones and squares that
        // overflow to infinity.
        for scale in [1e-25_f32, 3e-21, 1e-3, 1.0, 7.0, 1e20] {
            let scaled = |f: &[f32; 33]| f.map(|v| v * scale);
            let set: Vec<_> = set.iter().map(scaled).collect();
            let tree = FeatureTree::new(&set);
            for q in queries.iter().map(scaled) {
                let mut want = [(f32::INFINITY, u32::MAX); 2];
                for (j, f) in set.iter().enumerate() {
                    // Infinite distances still pick the lowest index.
                    let c = (dist2(&q, f), index_u32(j));
                    if c.0 < want[0].0 || want[0].1 == u32::MAX {
                        want = [c, want[0]];
                    } else if c.0 < want[1].0 || want[1].1 == u32::MAX {
                        want[1] = c;
                    }
                }
                assert_eq!(tree.nearest(&q), Some((want[0].1, want[0].0, want[1].0)));
            }
        }
    }

    #[test]
    fn match_features_filters() {
        let s = [[0.0_f32, 0.0], [1.0, 0.0], [3.0, 3.0], [1.1, 0.0]];
        let t = [[0.1_f32, 0.0], [1.05, 0.0], [9.0, 9.0]];
        // Squared distances: source 2 has 17.41, 12.8 and 72, so it picks target 1 too.
        let all = match_features(&s, &t, false, None).unwrap();
        assert_eq!(all, vec![[0, 0], [1, 1], [2, 1], [3, 1]]);
        // Target 1 is nearest to source 1 (in f32, 1.05 - 1.0 < 1.1 - 1.05).
        let mutual = match_features(&s, &t, true, None).unwrap();
        assert_eq!(mutual, vec![[0, 0], [1, 1]]);
        // Ratio: source 0 has 0.1 vs 1.05 (pass at 0.5); source 1 has 0.05 vs 0.95 (pass);
        // source 2 has sqrt(12.8 / 17.41) = 0.86 (fail); source 3 has 0.05 vs 1.0 (pass).
        let ratio = match_features(&s, &t, false, Some(0.5)).unwrap();
        assert_eq!(ratio, vec![[0, 0], [1, 1], [3, 1]]);
        // A single target always passes the ratio test; no target matches nothing.
        assert_eq!(
            match_features(&s[..1], &t[..1], true, Some(0.1)).unwrap(),
            vec![[0, 0]]
        );
        assert_eq!(match_features(&s, &[], true, Some(0.5)).unwrap().len(), 0);
        assert_eq!(match_features::<2>(&[], &t, true, None).unwrap().len(), 0);
        // Equal distances to two targets fail any ratio below 1.
        let tie = [[1.0_f32, 0.0], [-1.0, 0.0]];
        assert_eq!(
            match_features(&[[0.0, 0.0]], &tie, false, Some(0.99))
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            match_features(&[[0.0, 0.0]], &tie, false, Some(1.0)).unwrap(),
            vec![[0, 0]]
        );
        for bad in [Some(0.0), Some(1.5), Some(f32::NAN)] {
            assert!(matches!(
                match_features(&s, &t, true, bad),
                Err(Error::Value(_))
            ));
        }
        assert!(matches!(
            match_features(&[[f32::NAN, 0.0]], &t, true, None),
            Err(Error::Value(_))
        ));
    }

    #[test]
    fn fpfh_matches_itself_under_motion() {
        // Signatures of a moved copy match their own points mutually for most points.
        let c = with_normals(wavy(), vec![0, 400]);
        let mut moved = c.clone();
        let rot = nalgebra::UnitQuaternion::from_euler_angles(0.1, 0.4, -0.7);
        moved.transform(&nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::new(3.0, 0.0, 0.0),
            rot,
        ));
        let search = Search::Hybrid {
            radius: 0.35,
            k: 40,
        };
        let (a, b) = (fpfh(&c, search).unwrap(), fpfh(&moved, search).unwrap());
        let m = match_features(&a, &b, true, None).unwrap();
        let right = m.iter().filter(|[i, j]| i == j).count();
        assert!(right > 300, "{right} of {}", m.len());
    }
}
