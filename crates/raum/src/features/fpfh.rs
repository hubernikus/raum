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

use std::f64::consts::PI;

use nalgebra::{SymmetricEigen, Vector3};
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
    let lists = search.neighbors(cloud)?;
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    let at = |i: u32| point(points, i);
    let normal = |i: u32| Vector3::from(normals[i as usize]).cast::<f64>();
    let others = |i: usize| {
        lists
            .get(i)
            .map_or(&[][..], |(nb, _)| nb.get(1..).unwrap_or(&[]))
    };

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

    Ok((0..points.len())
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
        .collect())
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
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    // KISS-Matcher compares f64 squared distances with the f32 square of the radius.
    let (r2, nr2) = (fpfh_radius * fpfh_radius, normal_radius * normal_radius);
    // Pads the inclusive f32 search so that its rounding drops no point the strict f64 test
    // keeps.
    let padded = Search::Radius((fpfh_radius * (1.0 + 1e-4)).min(f32::MAX));
    let lists: Vec<Vec<(u32, f64)>> = padded.map(cloud, |i, nb| {
        let pi = point(points, index_u32(i));
        nb.iter()
            .map(|n| (n.index, (point(points, n.index) - pi).norm_squared()))
            .filter(|&(_, d2)| d2 < f64::from(r2))
            .collect()
    })?;

    let normals: Vec<Option<Vector3<f64>>> = lists
        .par_iter()
        .map(|nb| kiss_normal(points, nb, nr2, max_linearity))
        .collect();
    let keypoint: Vec<bool> = lists
        .iter()
        .zip(&normals)
        .map(|(nb, n)| {
            n.is_some()
                && nb
                    .iter()
                    .filter(|(j, _)| normals[*j as usize].is_some())
                    .count()
                    >= 3
        })
        .collect();

    let spfh: Vec<Option<Histogram>> = (0..points.len())
        .into_par_iter()
        .map(|i| {
            if !keypoint[i] {
                return None;
            }
            let ni = normals[i]?;
            let pi = point(points, index_u32(i));
            let others = || {
                lists[i]
                    .iter()
                    .filter(move |(j, _)| *j as usize != i)
                    .filter_map(|&(j, _)| Some((j, normals[j as usize]?)))
            };
            let incr = 100.0 / count_f64(others().count());
            let mut h = [0.0; FPFH_BINS];
            for (j, nj) in others() {
                if let Some(f) = pair_features(pi, ni, point(points, j), nj) {
                    for b in bins(f) {
                        h[b] += incr;
                    }
                }
            }
            Some(h)
        })
        .collect();

    let indices: Vec<u32> = (0..points.len())
        .filter(|&i| keypoint[i])
        .map(index_u32)
        .collect();
    let features = indices
        .par_iter()
        .map(|&i| {
            weighted(lists[i as usize].iter().filter_map(|&(j, d2)| {
                let w = if d2 == 0.0 { 1.0 } else { 1.0 / d2 };
                Some((spfh[j as usize].as_ref()?, w))
            }))
            .map(to_f32)
        })
        .collect();
    Ok(Keypoints { indices, features })
}

/// The normal of KISS-Matcher for a point with the neighbors `nb` and their squared distances
/// in f64: from those within the squared normal radius `nr2`, facing the origin; `None` for
/// fewer than 3 neighbors, coincident points or a linearity above `max_linearity`.
fn kiss_normal(
    points: &[[f32; 3]],
    nb: &[(u32, f64)],
    nr2: f32,
    max_linearity: f32,
) -> Option<Vector3<f64>> {
    if nb.len() < 3 {
        return None;
    }
    // KISS-Matcher stores the squared distances as f32 before this comparison.
    let near: Vec<Neighbor> = nb
        .iter()
        .map(|&(index, d2)| Neighbor {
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
/// The search is exact (a kd-tree over the features), in parallel, and its result does not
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

/// Points per leaf of a [`FeatureTree`].
const FEATURE_LEAF: usize = 16;

/// An exact kd-tree over feature vectors: FPFH signatures have a low intrinsic dimension, so it
/// prunes most of the set, as `FLANN`'s single kd-tree does in KISS-Matcher and `Open3D`.
struct FeatureTree<'a, const D: usize> {
    set: &'a [[f32; D]],
    order: Vec<u32>,
    /// `(dim, split, a, b)`: an inner node splits along `dim` at `split` with children `a` (at
    /// most `split`) and `b` (at least `split`); a leaf (`dim == u32::MAX`) holds
    /// `order[a..b]`.
    nodes: Vec<(u32, f32, u32, u32)>,
}

impl<'a, const D: usize> FeatureTree<'a, D> {
    fn new(set: &'a [[f32; D]]) -> Self {
        let mut tree = Self {
            set,
            order: (0..set.len()).map(index_u32).collect(),
            nodes: Vec::new(),
        };
        if !set.is_empty() {
            tree.build(0, set.len());
        }
        tree
    }

    fn build(&mut self, start: usize, end: usize) -> u32 {
        let id = index_u32(self.nodes.len());
        if end - start <= FEATURE_LEAF {
            self.nodes
                .push((u32::MAX, 0.0, index_u32(start), index_u32(end)));
            return id;
        }
        let set = self.set;
        let range = &mut self.order[start..end];
        let spread = |d: usize| {
            let (lo, hi) = range
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &i| {
                    let v = set[i as usize][d];
                    (lo.min(v), hi.max(v))
                });
            hi - lo
        };
        let dim = (0..D).max_by(|&a, &b| spread(a).total_cmp(&spread(b)).then(b.cmp(&a)));
        let dim = dim.unwrap_or(0);
        let mid = range.len() / 2;
        range.select_nth_unstable_by(mid, |&a, &b| {
            set[a as usize][dim]
                .total_cmp(&set[b as usize][dim])
                .then(a.cmp(&b))
        });
        let split = set[range[mid] as usize][dim];
        self.nodes.push((index_u32(dim), split, 0, 0));
        let a = self.build(start, start + mid);
        let b = self.build(start + mid, end);
        self.nodes[id as usize].2 = a;
        self.nodes[id as usize].3 = b;
        id
    }

    /// The index of the nearest feature to `q` (ties to the lowest index), its squared distance
    /// and the second smallest squared distance (infinite with one feature); exactly what an
    /// exhaustive search finds.
    fn nearest(&self, q: &[f32; D]) -> Option<(u32, f32, f32)> {
        let mut best = [(f32::INFINITY, u32::MAX); 2];
        if !self.nodes.is_empty() {
            self.visit(0, q, &mut best);
        }
        (best[0].1 != u32::MAX).then_some((best[0].1, best[0].0, best[1].0))
    }

    fn visit(&self, node: u32, q: &[f32; D], best: &mut [(f32, u32); 2]) {
        let (dim, split, a, b) = self.nodes[node as usize];
        if dim == u32::MAX {
            for &i in &self.order[a as usize..b as usize] {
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
            return;
        }
        let diff = q[dim as usize] - split;
        let (near, far) = if diff < 0.0 { (a, b) } else { (b, a) };
        self.visit(near, q, best);
        // The margin keeps every point whose rounded distance could tie or beat the second best.
        if diff * diff * (1.0 - 1e-5) <= best[1].0 {
            self.visit(far, q, best);
        }
    }
}

/// The squared distance in eight lanes, so that it vectorizes; the order is fixed, so the
/// result is too.
fn dist2<const D: usize>(a: &[f32; D], b: &[f32; D]) -> f32 {
    let mut acc = [0.0_f32; 8];
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        let d = x - y;
        acc[k % 8] += d * d;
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
    let mut d = p2 - p1;
    let dist = d.norm();
    if dist == 0.0 {
        return None;
    }
    let (a1, a2) = (n1.dot(&d) / dist, n2.dot(&d) / dist);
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
