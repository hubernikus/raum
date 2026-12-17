// Derived from Open3D 0.20.0 (MIT), https://github.com/isl-org/Open3D cpp/open3d/pipelines/registration/{Registration,CorrespondenceChecker}.cpp.
// Copyright (c) 2018-2026 www.open3d.org.

//! Global registration by RANSAC on given correspondences, as `Open3D`'s
//! `registration_ransac_based_on_correspondence`.

use nalgebra::{Isometry3, Matrix3, Point3, Translation3, UnitQuaternion, Vector3};
use rayon::prelude::*;

use super::{count64, f32s, f64s};
use crate::core::{Error, PointCloud, Result, Transform};
use crate::spatial::{KdTree, Neighbor};

/// The settings of [`ransac`]; the defaults are `Open3D`'s, without checkers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RansacSettings {
    /// The largest distance in meters between a transformed source point and its target point
    /// that counts as an inlier, inclusive; may be infinite.
    pub max_correspondence_distance: f32,
    /// The correspondences per hypothesis, at least 3.
    pub ransac_n: usize,
    /// `Open3D`'s `CorrespondenceCheckerBasedOnEdgeLength`: a sample is rejected before
    /// validation when the lengths of an edge between two of its source points and between
    /// their target points differ by more than this ratio (`0.9` rejects a ratio below 0.9).
    pub edge_length_threshold: Option<f64>,
    /// `Open3D`'s `CorrespondenceCheckerBasedOnDistance`: a sample is rejected before
    /// validation when one of its correspondences lies more than this many meters apart under
    /// the transform of the sample.
    pub distance_threshold: Option<f64>,
    /// The largest number of hypotheses drawn.
    pub max_iterations: usize,
    /// The probability of drawing an all-inlier sample before stopping, in `[0, 1]`; 1 always
    /// draws `max_iterations`.
    pub confidence: f64,
    /// The seed of the samples; the same seed gives the same result at any thread count.
    pub seed: u64,
}

impl Default for RansacSettings {
    /// `Open3D`'s defaults (3 correspondences per sample, 100000 iterations, confidence
    /// 0.999), 1 m inliers and seed 0.
    fn default() -> Self {
        Self {
            max_correspondence_distance: 1.0,
            ransac_n: 3,
            edge_length_threshold: None,
            distance_threshold: None,
            max_iterations: 100_000,
            confidence: 0.999,
            seed: 0,
        }
    }
}

impl RansacSettings {
    fn validate(&self) -> Result<()> {
        let d = self.max_correspondence_distance;
        if d.is_nan() || d <= 0.0 {
            return Err(Error::Value(format!(
                "max_correspondence_distance must be positive, not {d}"
            )));
        }
        if self.ransac_n < 3 {
            return Err(Error::Value(format!(
                "ransac_n must be at least 3, not {}",
                self.ransac_n
            )));
        }
        if let Some(t) = self.edge_length_threshold
            && !(0.0..=1.0).contains(&t)
        {
            return Err(Error::Value(format!(
                "edge_length_threshold must be in [0, 1], not {t}"
            )));
        }
        if let Some(t) = self.distance_threshold
            && (t.is_nan() || t < 0.0)
        {
            return Err(Error::Value(format!(
                "distance_threshold must not be negative, not {t}"
            )));
        }
        if !(0.0..=1.0).contains(&self.confidence) {
            return Err(Error::Value(format!(
                "confidence must be in [0, 1], not {}",
                self.confidence
            )));
        }
        Ok(())
    }
}

/// The result of [`ransac`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ransac {
    /// The transform mapping the source onto the target; identity when not `valid`.
    pub transform: Transform,
    /// [`Ransac::transform`] in f64, as estimated.
    pub pose: Isometry3<f64>,
    /// Whether a hypothesis had at least one inlier.
    pub valid: bool,
    /// The indices of the correspondences whose points lie within
    /// `max_correspondence_distance` under the transform, ascending.
    pub inliers: Vec<u32>,
    /// The share of source points with a target point within `max_correspondence_distance`
    /// under the transform, `Open3D`'s `fitness`, which ranks the hypotheses.
    pub fitness: f64,
    /// The root mean square distance in meters of those source points to their nearest target
    /// points, `Open3D`'s `inlier_rmse`, which breaks ties of `fitness`.
    pub inlier_rmse: f64,
    /// The number of hypotheses drawn.
    pub iterations: usize,
    /// The number of hypotheses that passed the checkers and were validated.
    pub validations: usize,
}

/// One hypothesis that passed the checkers, scored against the whole clouds.
#[derive(Debug, Clone, Copy)]
struct Scored {
    pose: Isometry3<f64>,
    inliers: usize,
    sum2: f64,
}

impl Scored {
    /// `Open3D`'s `IsBetterRANSACThan`: higher fitness, then lower RMSE.
    fn better_than(&self, other: Option<&Self>) -> bool {
        let Some(o) = other else {
            return self.inliers > 0;
        };
        self.inliers > o.inliers || (self.inliers == o.inliers && self.rmse2() < o.rmse2())
    }

    fn rmse2(&self) -> f64 {
        self.sum2 / count64(self.inliers)
    }
}

/// Estimates the transform mapping `source` onto `target` from `correspondences`, pairs of a
/// source and a target point index, of which any share may be wrong.
///
/// Each iteration fits the transform of `ransac_n` distinct random correspondences in closed
/// form (Kabsch/Umeyama), rejects it by the checkers of the settings, and otherwise counts the
/// source points whose nearest target point lies within `max_correspondence_distance`. The
/// hypothesis with the most such points, then the lowest RMSE, wins, as in `Open3D`. After an
/// improvement with `w` the share of inlier correspondences, the iterations are capped at
/// `log(1 - confidence) / log(1 - w^n)`. The winner is refitted once on all its inlier
/// correspondences, which `Open3D` does not do; [`super::icp`] from the result refines it
/// further on the whole clouds.
///
/// Unlike `Open3D`, a sample never repeats a correspondence, samples whose source or target
/// points are nearly collinear are skipped (their rotation about the line is undetermined),
/// and distances are inclusive, as in all of raum. Correspondences with a non-finite point
/// are never sampled and never inliers. The iterations run in parallel and their results are
/// replayed in order, so the result is that of the sequential loop for every thread count.
///
/// Fewer than `ransac_n` usable correspondences, or none whose hypothesis has an inlier, give
/// an invalid result with the identity.
///
/// # Errors
/// [`Error::Value`] when a setting is out of range, a cloud is a batch of more than one, or
/// a correspondence index is out of range, and the errors of [`KdTree::new`].
pub fn ransac(
    source: &PointCloud,
    target: &PointCloud,
    correspondences: &[[u32; 2]],
    settings: &RansacSettings,
) -> Result<Ransac> {
    settings.validate()?;
    let (src, tgt) = (points(source, "source")?, points(target, "target")?);
    let usable = usable(src, tgt, correspondences)?;
    let mut out = Ransac {
        transform: Transform::identity(),
        pose: Isometry3::identity(),
        valid: false,
        inliers: Vec::new(),
        fitness: 0.0,
        inlier_rmse: 0.0,
        iterations: 0,
        validations: 0,
    };
    let n = settings.ransac_n;
    if usable.len() < n {
        return Ok(out);
    }
    let tree = KdTree::new(tgt)?;
    let max2 = settings.max_correspondence_distance.powi(2);
    let hypothesis = |it: usize| -> Option<Scored> {
        let sample = draw(settings.seed, it, n, usable.len());
        let pairs: Vec<_> = sample
            .iter()
            .map(|&k| correspondences[usable[k] as usize])
            .collect();
        let pose = fit(src, tgt, &pairs)?;
        checks(src, tgt, &pairs, &pose, settings).then(|| score(src, &tree, &pose, max2))
    };
    let log_conf = (1.0 - settings.confidence).ln();
    let mut limit = settings.max_iterations;
    let mut best: Option<Scored> = None;
    // Wider batches waste fewer synchronizations but more hypotheses past the final limit.
    let batch = 4 * rayon::current_num_threads();
    while out.iterations < limit {
        let end = limit.min(out.iterations + batch);
        let scored: Vec<_> = (out.iterations..end)
            .into_par_iter()
            .map(hypothesis)
            .collect();
        for h in scored {
            if out.iterations >= limit {
                break;
            }
            out.iterations += 1;
            let Some(h) = h else { continue };
            out.validations += 1;
            if h.better_than(best.as_ref()) {
                let w = count64(inliers(src, tgt, correspondences, &h.pose, max2).len())
                    / count64(correspondences.len());
                let k = log_conf / (1.0 - w.powi(i32::try_from(n).unwrap_or(i32::MAX))).ln();
                if k >= 0.0 && k < count64(limit) {
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "0 <= k < limit"
                    )]
                    let k = k.ceil() as usize;
                    limit = k;
                }
                best = Some(h);
            }
        }
    }
    if let Some(mut b) = best {
        // The minimal sample fits its own noise; refitting on all inlier correspondences
        // averages it out (Fischler and Bolles 1981). Open3D returns the sample's fit.
        let pairs: Vec<_> = inliers(src, tgt, correspondences, &b.pose, max2)
            .iter()
            .map(|&k| correspondences[k as usize])
            .collect();
        if let Some(refit) = fit(src, tgt, &pairs)
            .map(|pose| score(src, &tree, &pose, max2))
            .filter(|r| r.inliers > 0)
        {
            b = refit;
        }
        out.pose = b.pose;
        out.transform = b.pose.cast();
        out.valid = true;
        out.inliers = inliers(src, tgt, correspondences, &b.pose, max2);
        out.fitness = count64(b.inliers) / count64(src.len());
        out.inlier_rmse = b.rmse2().sqrt();
    }
    Ok(out)
}

/// The positions of a single cloud.
pub(super) fn points<'a>(cloud: &'a PointCloud, role: &str) -> Result<&'a [[f32; 3]]> {
    if cloud.batch_size() != 1 {
        return Err(Error::Value(format!(
            "the {role} cloud is a batch of {}; give a single cloud",
            cloud.batch_size()
        )));
    }
    Ok(cloud.positions().as_slice()?.as_chunks().0)
}

/// The indices of the correspondences whose points are finite, after checking every index.
pub(super) fn usable(
    src: &[[f32; 3]],
    tgt: &[[f32; 3]],
    correspondences: &[[u32; 2]],
) -> Result<Vec<u32>> {
    if u32::try_from(correspondences.len()).is_err() {
        return Err(Error::Shape(format!(
            "{} correspondences do not fit u32 indices",
            correspondences.len()
        )));
    }
    if let Some((k, c)) = correspondences
        .iter()
        .enumerate()
        .find(|(_, c)| c[0] as usize >= src.len() || c[1] as usize >= tgt.len())
    {
        return Err(Error::Value(format!(
            "correspondence {k} is {c:?}, but there are {} source and {} target points",
            src.len(),
            tgt.len()
        )));
    }
    let finite = |p: &[f32; 3]| p.iter().all(|v| v.is_finite());
    Ok((0..correspondences.len())
        .filter(|&k| {
            let [s, t] = correspondences[k];
            finite(&src[s as usize]) && finite(&tgt[t as usize])
        })
        .map(index_u32)
        .collect())
}

/// `i` as u32, for indices already checked to fit.
pub(super) fn index_u32(i: usize) -> u32 {
    u32::try_from(i).unwrap_or(u32::MAX)
}

/// `pose` applied to the point `p`.
pub(super) fn apply(pose: &Isometry3<f64>, p: &[f32; 3]) -> Vector3<f64> {
    pose.transform_point(&Point3::from(f64s(p))).coords
}

/// `n` distinct indices below `m` for iteration `it`, from a splitmix64 stream of its own, so
/// that any iteration can be drawn on any thread.
fn draw(seed: u64, it: usize, n: usize, m: usize) -> Vec<usize> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (it as u64);
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        // Lemire's multiply-shift: the bias is below m / 2^64.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the product shifted by 64 is below m"
        )]
        let k = ((u128::from(next()) * m as u128) >> 64) as usize;
        if !out.contains(&k) {
            out.push(k);
        }
    }
    out
}

/// A cross-covariance whose second singular value is at most this share of the first
/// describes nearly collinear points: a side ratio of 1e-4, where f32 rounding of coordinates
/// already turns the rotation about the line.
pub(super) const COLLINEAR: f64 = 1e-8;

/// The least-squares rigid transform of the pairs (Umeyama 1991 without scale, `Open3D`'s
/// `TransformationEstimationPointToPoint`), `None` when the points are nearly collinear.
fn fit(src: &[[f32; 3]], tgt: &[[f32; 3]], pairs: &[[u32; 2]]) -> Option<Isometry3<f64>> {
    let w = count64(pairs.len());
    let p = |c: &[u32; 2]| f64s(&src[c[0] as usize]);
    let q = |c: &[u32; 2]| f64s(&tgt[c[1] as usize]);
    let mp = pairs.iter().map(p).sum::<Vector3<f64>>() / w;
    let mq = pairs.iter().map(q).sum::<Vector3<f64>>() / w;
    let cross: Matrix3<f64> = pairs
        .iter()
        .map(|c| (q(c) - mq) * (p(c) - mp).transpose())
        .sum();
    let rotation = rotation_of(&cross)?;
    Some(Isometry3::from_parts(
        Translation3::from(mq - rotation * mp),
        rotation,
    ))
}

/// The rotation `R` maximizing `trace(Rᵀ H)` for the cross-covariance `H = Σ q pᵀ` (Kabsch),
/// `None` when `H` has rank below 2 by [`COLLINEAR`] or is not finite.
pub(super) fn rotation_of(cross: &Matrix3<f64>) -> Option<UnitQuaternion<f64>> {
    let svd = cross.svd(true, true);
    let (u, v_t) = (svd.u?, svd.v_t?);
    let mut s = svd.singular_values;
    s.as_mut_slice().sort_by(|a, b| b.total_cmp(a));
    if s[1].is_nan() || s[1] <= COLLINEAR * s[0] {
        return None;
    }
    let mut flip = Matrix3::identity();
    if (u * v_t).determinant() < 0.0 {
        let k = svd.singular_values.imin();
        flip[(k, k)] = -1.0;
    }
    Some(UnitQuaternion::from_matrix(&(u * flip * v_t)))
}

/// `Open3D`'s edge-length and distance checkers.
fn checks(
    src: &[[f32; 3]],
    tgt: &[[f32; 3]],
    pairs: &[[u32; 2]],
    pose: &Isometry3<f64>,
    settings: &RansacSettings,
) -> bool {
    let p = |c: &[u32; 2]| f64s(&src[c[0] as usize]);
    let q = |c: &[u32; 2]| f64s(&tgt[c[1] as usize]);
    if let Some(t) = settings.edge_length_threshold {
        for (i, a) in pairs.iter().enumerate() {
            for b in &pairs[i + 1..] {
                let ds = (p(a) - p(b)).norm();
                let dt = (q(a) - q(b)).norm();
                if ds < dt * t || dt < ds * t {
                    return false;
                }
            }
        }
    }
    if let Some(t) = settings.distance_threshold
        && pairs
            .iter()
            .any(|c| (q(c) - apply(pose, &src[c[0] as usize])).norm() > t)
    {
        return false;
    }
    true
}

/// The source points with a target point within `sqrt(max2)` under `pose`, and the sum of
/// their squared distances.
fn score(src: &[[f32; 3]], tree: &KdTree, pose: &Isometry3<f64>, max2: f32) -> Scored {
    let mut found: Vec<Neighbor> = Vec::with_capacity(1);
    let (mut inliers, mut sum2) = (0, 0.0);
    for p in src {
        tree.nearest_into(f32s(&apply(pose, p)), max2, &mut found);
        if let Some(n) = found.first() {
            inliers += 1;
            sum2 += f64::from(n.dist2);
        }
    }
    Scored {
        pose: *pose,
        inliers,
        sum2,
    }
}

/// The indices of the correspondences within `sqrt(max2)` under `pose`.
fn inliers(
    src: &[[f32; 3]],
    tgt: &[[f32; 3]],
    correspondences: &[[u32; 2]],
    pose: &Isometry3<f64>,
    max2: f32,
) -> Vec<u32> {
    let max2 = f64::from(max2);
    (0..correspondences.len())
        .filter(|&k| {
            let [s, t] = correspondences[k];
            (f64s(&tgt[t as usize]) - apply(pose, &src[s as usize])).norm_squared() <= max2
        })
        .map(index_u32)
        .collect()
}
