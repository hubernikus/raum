// Derived from KISS-Matcher 1.0.2 (MIT), https://github.com/MIT-SPARK/KISS-Matcher cpp/kiss_matcher/core/kiss_matcher/{GncSolver,KISSMatcher,ROBINMatching}.cpp.
// Copyright (c) 2020, 2024 Massachusetts Institute of Technology; Copyright (c) 2025 MIT-SPARK.
// Derived from ROBIN (BSD-2-Clause), https://github.com/MIT-SPARK/ROBIN at 64f4096, src/{robin,pkc,graph_solvers}.cpp and include/robin/problems.hpp.
// Copyright (c) 2020 Massachusetts Institute of Technology.

//! Global registration from correspondences with many outliers, as `KISS-Matcher`'s
//! `prune_and_solve`: `ROBIN` outlier pruning, then GNC-TLS rotation and TLS translation
//! (`TEASER++`'s solvers as `KISS-Matcher` ships them).

use nalgebra::{Isometry3, Matrix3, Translation3, UnitQuaternion, Vector3};
use rayon::prelude::*;

use super::ransac::{index_u32, points, rotation_of, usable};
use super::{count64, f64s};
use crate::core::{Error, PointCloud, Result, Transform};

/// Which consistent subset of the correspondences [`robust`] keeps before solving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pruning {
    /// Keep every correspondence.
    None,
    /// The maximum k-core of the consistency graph (`ROBIN`'s `MAX_CORE`, `KISS-Matcher`'s
    /// default): every kept correspondence agrees with at least `k` others kept, for the
    /// largest such `k`. Linear in the edges.
    MaxCore,
    /// The maximum clique of the consistency graph (`ROBIN`'s `MAX_CLIQUE`): the largest set
    /// of pairwise consistent correspondences. Exact by branch and bound, so exponential in
    /// the worst case, but fast when the outliers are inconsistent with each other.
    MaxClique,
}

/// The settings of [`robust`]; the defaults are `KISS-Matcher`'s for a voxel size of 0.3 m.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobustSettings {
    /// Two correspondences are consistent when the distance between their source points and
    /// that between their target points differ by at most this many metres (`KISS-Matcher`'s
    /// `robin_noise_bound`, the voxel size by default).
    pub noise_bound: f32,
    /// The largest residual in metres of an inlier in the solvers (`KISS-Matcher`'s
    /// `solver_noise_bound`, 0.75 voxel sizes by default); the rotation solver, which compares
    /// differences of two points, uses twice this.
    pub solver_noise_bound: f32,
    /// The pruning before solving.
    pub pruning: Pruning,
    /// The factor by which GNC raises its control parameter each iteration, above 1.
    pub gnc_factor: f64,
    /// The largest number of GNC iterations.
    pub max_iterations: usize,
    /// GNC stops when its cost changes by less than this many square metres.
    pub cost_threshold: f64,
}

impl Default for RobustSettings {
    fn default() -> Self {
        Self {
            noise_bound: 0.3,
            solver_noise_bound: 0.225,
            pruning: Pruning::MaxCore,
            gnc_factor: 1.4,
            max_iterations: 100,
            cost_threshold: 1e-6,
        }
    }
}

impl RobustSettings {
    fn validate(&self) -> Result<()> {
        for (what, v) in [
            ("noise_bound", self.noise_bound),
            ("solver_noise_bound", self.solver_noise_bound),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(Error::Value(format!(
                    "{what} must be positive and finite, not {v}"
                )));
            }
        }
        if !(self.gnc_factor.is_finite() && self.gnc_factor > 1.0) {
            return Err(Error::Value(format!(
                "gnc_factor must be finite and above 1, not {}",
                self.gnc_factor
            )));
        }
        if self.cost_threshold.is_nan() || self.cost_threshold < 0.0 {
            return Err(Error::Value(format!(
                "cost_threshold must not be negative, not {}",
                self.cost_threshold
            )));
        }
        Ok(())
    }
}

/// The result of [`robust`].
#[derive(Debug, Clone, PartialEq)]
pub struct Robust {
    /// The transform mapping the source onto the target; identity when fewer than two
    /// correspondences survive the pruning or the rotation is undetermined.
    pub transform: Transform,
    /// [`Robust::transform`] in f64, as estimated.
    pub pose: Isometry3<f64>,
    /// Whether the solution is determined: at least two correspondences survived the pruning,
    /// at least two of the rotation solver's measurements are inliers, their points are not
    /// collinear and at least one correspondence is a translation inlier.
    pub valid: bool,
    /// The indices of the correspondences the translation solver kept, ascending
    /// (`KISS-Matcher`'s final inliers).
    pub inliers: Vec<u32>,
    /// The indices of the correspondences that survived the pruning, ascending.
    pub pruned: Vec<u32>,
    /// The number of inlier measurements of the rotation solver, each the difference of two
    /// consecutive pruned correspondences.
    pub rotation_inliers: usize,
}

/// Estimates the transform mapping `source` onto `target` from `correspondences`, pairs of a
/// source and a target point index, of which most may be wrong, as `KISS-Matcher`'s
/// `prune_and_solve`.
///
/// 1. Pruning: two correspondences are consistent when a rigid motion can map both, within
///    `noise_bound`; [`Pruning`] picks the subset of this graph that is kept (`ROBIN`).
/// 2. Rotation: GNC with a truncated least squares cost (Yang et al. 2020) on the differences
///    of consecutive kept correspondences, which do not depend on the translation; an
///    inlier has a residual within `2 solver_noise_bound`.
/// 3. Translation: truncated least squares per axis on the rotated kept correspondences, by
///    an exact scan of the intervals of width `solver_noise_bound`; inliers on all three
///    axes are the result's `inliers`.
///
/// Unlike `KISS-Matcher`, a graph without any consistent pair keeps nothing (`ROBIN`'s
/// maximum core then keeps everything), collinear inliers make the result invalid, and ties
/// in the translation scan are broken by position. Correspondences with a non-finite point
/// are dropped before pruning. The consistency graph is built in parallel; everything else
/// is sequential, so the result does not depend on the number of threads.
///
/// # Errors
/// [`Error::Value`] when a setting is out of range, a cloud is a batch of more than one, or
/// a correspondence index is out of range.
pub fn robust(
    source: &PointCloud,
    target: &PointCloud,
    correspondences: &[[u32; 2]],
    settings: &RobustSettings,
) -> Result<Robust> {
    settings.validate()?;
    let (src, tgt) = (points(source, "source")?, points(target, "target")?);
    let usable = usable(src, tgt, correspondences)?;
    let p: Vec<_> = usable
        .iter()
        .map(|&k| f64s(&src[correspondences[k as usize][0] as usize]))
        .collect();
    let q: Vec<_> = usable
        .iter()
        .map(|&k| f64s(&tgt[correspondences[k as usize][1] as usize]))
        .collect();
    let kept = match settings.pruning {
        Pruning::None => (0..usable.len()).collect(),
        Pruning::MaxCore => max_core(&graph(&p, &q, f64::from(settings.noise_bound))),
        Pruning::MaxClique => max_clique(&graph(&p, &q, f64::from(settings.noise_bound))),
    };
    let mut out = Robust {
        transform: Transform::identity(),
        pose: Isometry3::identity(),
        valid: false,
        inliers: Vec::new(),
        pruned: kept.iter().map(|&i| usable[i]).collect(),
        rotation_inliers: 0,
    };
    if kept.len() < 2 {
        return Ok(out);
    }
    let (p, q): (Vec<_>, Vec<_>) = kept.iter().map(|&i| (p[i], q[i])).unzip();
    let bound = f64::from(settings.solver_noise_bound);
    let Some((rotation, rotation_inliers)) = gnc_tls_rotation(&p, &q, 2.0 * bound, settings) else {
        return Ok(out);
    };
    out.rotation_inliers = rotation_inliers;
    if rotation_inliers < 2 {
        return Ok(out);
    }
    let rotated: Vec<_> = p.iter().map(|v| rotation * v).collect();
    let mut translation = Vector3::zeros();
    let mut inlier = vec![true; p.len()];
    for axis in 0..3 {
        let x: Vec<f64> = rotated
            .iter()
            .zip(&q)
            .map(|(r, q)| q[axis] - r[axis])
            .collect();
        let t = tls(&x, bound);
        translation[axis] = t;
        for (keep, xi) in inlier.iter_mut().zip(&x) {
            *keep &= (xi - t).abs() <= bound;
        }
    }
    out.pose = Isometry3::from_parts(Translation3::from(translation), rotation);
    out.transform = out.pose.cast();
    out.inliers = kept
        .iter()
        .zip(&inlier)
        .filter(|&(_, &keep)| keep)
        .map(|(&i, _)| usable[i])
        .collect();
    out.valid = !out.inliers.is_empty();
    Ok(out)
}

/// The consistency graph as sorted adjacency lists (`ROBIN`'s `Make3dRegInvGraph` with
/// `Points3dRegCompCheck`), built in parallel per vertex.
fn graph(p: &[Vector3<f64>], q: &[Vector3<f64>], bound: f64) -> Vec<Vec<u32>> {
    (0..p.len())
        .into_par_iter()
        .map(|i| {
            (0..p.len())
                .filter(|&j| j != i && ((q[i] - q[j]).norm() - (p[i] - p[j]).norm()).abs() <= bound)
                .map(index_u32)
                .collect()
        })
        .collect()
}

/// The core number of every vertex and the vertices in the order the cores peel them
/// (Batagelj and Zaversnik 2003, `ROBIN`'s `BZ_kCores`).
fn cores(adj: &[Vec<u32>]) -> (Vec<usize>, Vec<usize>) {
    let n = adj.len();
    let mut deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let max_deg = deg.iter().copied().max().unwrap_or(0);
    let mut bin = vec![0; max_deg + 1];
    for &d in &deg {
        bin[d] += 1;
    }
    let mut start = 0;
    for b in &mut bin {
        (*b, start) = (start, start + *b);
    }
    let (mut pos, mut vert) = (vec![0; n], vec![0; n]);
    for v in 0..n {
        pos[v] = bin[deg[v]];
        vert[pos[v]] = v;
        bin[deg[v]] += 1;
    }
    for d in (1..=max_deg).rev() {
        bin[d] = bin[d - 1];
    }
    if let Some(b) = bin.first_mut() {
        *b = 0;
    }
    for i in 0..n {
        let v = vert[i];
        for &u in &adj[v] {
            let u = u as usize;
            if deg[u] > deg[v] {
                let (du, pu) = (deg[u], pos[u]);
                let (pw, w) = (bin[du], vert[bin[du]]);
                if u != w {
                    (pos[u], vert[pu], pos[w], vert[pw]) = (pw, w, pu, u);
                }
                bin[du] += 1;
                deg[u] -= 1;
            }
        }
    }
    (deg, vert)
}

/// The vertices of the maximum k-core, ascending; none when no vertex has an edge.
fn max_core(adj: &[Vec<u32>]) -> Vec<usize> {
    let (core, _) = cores(adj);
    let k = core.iter().copied().max().unwrap_or(0);
    if k == 0 {
        return Vec::new();
    }
    (0..adj.len()).filter(|&v| core[v] == k).collect()
}

/// A maximum clique, ascending; none when no vertex has an edge.
///
/// Written from the papers: a greedy clique from each vertex, highest cores first, gives a
/// lower bound, and the maximum core number plus one an upper bound (as `PMC`, which `ROBIN`
/// calls). When they differ, each vertex in reverse peeling order seeds an exact search among
/// its neighbors later in that order, so each clique is searched once, pruned by core
/// numbers and greedy coloring bounds (Tomita and Seki 2003, `MCQ`).
fn max_clique(adj: &[Vec<u32>]) -> Vec<usize> {
    let (core, order) = cores(adj);
    let upper = core.iter().copied().max().unwrap_or(0) + 1;
    let mut rank = vec![0; adj.len()];
    for (r, &v) in order.iter().enumerate() {
        rank[v] = r;
    }
    let by_core = |a: &usize, b: &usize| core[*b].cmp(&core[*a]).then(rank[*b].cmp(&rank[*a]));
    let mut best: Vec<usize> = Vec::new();
    for &v in order.iter().rev() {
        if best.len() >= upper {
            break;
        }
        if core[v] < best.len() {
            continue;
        }
        let mut cands: Vec<usize> = adj[v]
            .iter()
            .map(|&u| u as usize)
            .filter(|&u| core[u] >= best.len())
            .collect();
        cands.sort_by(by_core);
        let mut clique = vec![v];
        for u in cands {
            if clique.iter().all(|&w| adjacent(adj, u, w)) {
                clique.push(u);
            }
        }
        if clique.len() > best.len() {
            best = clique;
        }
    }
    for &v in order.iter().rev() {
        if best.len() >= upper {
            break;
        }
        if core[v] < best.len() {
            continue;
        }
        let cands: Vec<usize> = adj[v]
            .iter()
            .map(|&u| u as usize)
            .filter(|&u| rank[u] > rank[v] && core[u] >= best.len())
            .collect();
        if cands.len() < best.len() {
            continue;
        }
        expand(adj, &mut vec![v], cands, &mut best);
    }
    if best.len() < 2 {
        return Vec::new();
    }
    best.sort_unstable();
    best
}

fn adjacent(adj: &[Vec<u32>], a: usize, b: usize) -> bool {
    adj[a].binary_search(&index_u32(b)).is_ok()
}

/// Grows `clique` from the candidates, all adjacent to every member, into `best` when larger.
fn expand(adj: &[Vec<u32>], clique: &mut Vec<usize>, cands: Vec<usize>, best: &mut Vec<usize>) {
    if cands.is_empty() {
        if clique.len() > best.len() {
            best.clone_from(clique);
        }
        return;
    }
    // Greedy coloring: a clique holds at most one vertex per color.
    let mut classes: Vec<Vec<usize>> = Vec::new();
    for &v in &cands {
        match classes
            .iter_mut()
            .find(|c| c.iter().all(|&u| !adjacent(adj, u, v)))
        {
            Some(c) => c.push(v),
            None => classes.push(vec![v]),
        }
    }
    if classes.len() == cands.len() {
        // Every candidate has its own color, so they are pairwise adjacent.
        if clique.len() + cands.len() > best.len() {
            best.clone_from(clique);
            best.extend(cands);
        }
        return;
    }
    let ordered: Vec<(usize, usize)> = classes
        .iter()
        .enumerate()
        .flat_map(|(c, vs)| vs.iter().map(move |&v| (v, c + 1)))
        .collect();
    let mut rest = cands;
    for &(v, color) in ordered.iter().rev() {
        if clique.len() + color <= best.len() {
            return;
        }
        let next: Vec<usize> = rest
            .iter()
            .copied()
            .filter(|&u| u != v && adjacent(adj, v, u))
            .collect();
        clique.push(v);
        expand(adj, clique, next, best);
        clique.pop();
        rest.retain(|&u| u != v);
    }
}

/// GNC-TLS rotation (Yang et al. 2020, `KISS-Matcher`'s `GNCTLSRotationSolver`) on the chain of
/// differences `p[i + 1] - p[i]` (wrapping), with inlier residual `bound`. Returns the rotation
/// and the number of inlier differences (weight at least 0.5), or `None` when the weighted
/// differences are collinear.
fn gnc_tls_rotation(
    src: &[Vector3<f64>],
    dst: &[Vector3<f64>],
    bound: f64,
    settings: &RobustSettings,
) -> Option<(UnitQuaternion<f64>, usize)> {
    let chain = |v: &[Vector3<f64>]| -> Vec<Vector3<f64>> {
        (0..v.len()).map(|i| v[(i + 1) % v.len()] - v[i]).collect()
    };
    let (a, b) = (chain(src), chain(dst));
    let bound2 = (bound * bound).max(1e-16);
    let mut weights = vec![1.0; a.len()];
    let mut rotation = UnitQuaternion::identity();
    let mut mu = 1.0;
    let mut prev_cost = f64::INFINITY;
    let cross = |w: &[f64]| -> Matrix3<f64> {
        a.iter()
            .zip(&b)
            .zip(w)
            .map(|((a, b), w)| b * a.transpose() * *w)
            .sum()
    };
    for it in 0..settings.max_iterations {
        rotation = rotation_of(&cross(&weights))?;
        let r2: Vec<f64> = a
            .iter()
            .zip(&b)
            .map(|(a, b)| (b - rotation * a).norm_squared())
            .collect();
        if it == 0 {
            let max = r2.iter().copied().fold(0.0, f64::max);
            mu = 1.0 / (2.0 * max / bound2 - 1.0);
            // All residuals within sqrt(1/2) of the bound already: every difference is an
            // inlier and GNC has nothing to do.
            if !(mu > 0.0 && mu.is_finite()) {
                break;
            }
        }
        let th1 = (mu + 1.0) / mu * bound2;
        let th2 = mu / (mu + 1.0) * bound2;
        let mut cost = 0.0;
        for (w, &r) in weights.iter_mut().zip(&r2) {
            cost += *w * r;
            *w = if r >= th1 {
                0.0
            } else if r <= th2 {
                1.0
            } else {
                (bound2 * mu * (mu + 1.0) / r).sqrt() - mu
            };
        }
        let diff = (cost - prev_cost).abs();
        mu *= settings.gnc_factor;
        prev_cost = cost;
        if diff < settings.cost_threshold {
            break;
        }
    }
    rotation_of(&cross(&weights))?;
    Some((rotation, weights.iter().filter(|&&w| w >= 0.5).count()))
}

/// The truncated least squares estimate of a scalar from measurements `x` that are inliers
/// within `bound` (`KISS-Matcher`'s `ScalarTLSEstimator::estimate`): the inlier set changes
/// only where an interval `[x - bound, x + bound]` starts or ends, so scanning those events in
/// order visits every candidate set. Each costs the squared residuals of its members plus
/// `bound` per non-member, as upstream.
fn tls(x: &[f64], bound: f64) -> f64 {
    let mut events: Vec<(f64, bool, usize)> = x
        .iter()
        .enumerate()
        .flat_map(|(i, &v)| [(v - bound, true, i), (v + bound, false, i)])
        .collect();
    // Starts before ends at the same position: the intervals are closed.
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
    let (mut count, mut sum, mut sum2) = (0.0, 0.0, 0.0);
    let mut outside = bound * count64(x.len());
    let (mut best, mut best_cost) = (0.0, f64::INFINITY);
    for (_, start, i) in events {
        let s = if start { 1.0 } else { -1.0 };
        count += s;
        sum += s * x[i];
        sum2 += s * x[i] * x[i];
        outside -= s * bound;
        if count < 0.5 {
            continue;
        }
        let mean = sum / count;
        let cost = count * mean * mean + sum2 - 2.0 * sum * mean + outside;
        if cost < best_cost {
            (best, best_cost) = (mean, cost);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn complete(n: usize) -> Vec<Vec<u32>> {
        (0..n)
            .map(|i| (0..n).filter(|&j| j != i).map(index_u32).collect())
            .collect()
    }

    #[test]
    fn cores_of_a_clique_with_a_tail() {
        // A 4-clique 0..4 plus the path 3-4-5: the clique is the 3-core.
        let mut adj = complete(4);
        adj.extend([vec![3, 5], vec![4]]);
        adj[3].push(4);
        let (core, order) = cores(&adj);
        assert_eq!(core, [3, 3, 3, 3, 1, 1]);
        assert_eq!(order.len(), 6);
        assert_eq!(max_core(&adj), [0, 1, 2, 3]);
        assert_eq!(max_clique(&adj), [0, 1, 2, 3]);
    }

    #[test]
    fn max_clique_beats_max_core_on_a_crown() {
        // A 4-clique {0, 1, 2, 3} and a 6-cycle-with-chords where every vertex has degree 3
        // but no 4-clique: both are 3-cores, only the first is a clique.
        let mut adj = complete(4);
        let ring = [
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 8],
            [8, 9],
            [9, 4],
            [4, 7],
            [5, 8],
            [6, 9],
        ];
        adj.resize(10, Vec::new());
        for [a, b] in ring {
            adj[a].push(index_u32(b));
            adj[b].push(index_u32(a));
        }
        for l in &mut adj {
            l.sort_unstable();
        }
        assert_eq!(max_core(&adj).len(), 10);
        assert_eq!(max_clique(&adj), [0, 1, 2, 3]);
    }

    #[test]
    fn max_clique_matches_brute_force_on_random_graphs() {
        let mut state = 1_u64;
        let mut coin = |percent: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) % 100 < percent
        };
        for trial in 0..200 {
            let n = 4 + trial % 11;
            let density = [20, 50, 80][trial % 3];
            let mut adj = vec![Vec::new(); n];
            for a in 0..n {
                for b in a + 1..n {
                    if coin(density) {
                        adj[a].push(index_u32(b));
                        adj[b].push(index_u32(a));
                    }
                }
            }
            let is_clique = |vs: &[usize]| {
                vs.iter()
                    .enumerate()
                    .all(|(i, &a)| vs[i + 1..].iter().all(|&b| adjacent(&adj, a, b)))
            };
            let largest = (0_u32..1 << n)
                .map(|mask| (0..n).filter(|&v| mask >> v & 1 == 1).collect::<Vec<_>>())
                .filter(|vs| is_clique(vs))
                .map(|vs| vs.len())
                .max()
                .unwrap_or(0);
            let found = max_clique(&adj);
            assert!(is_clique(&found), "trial {trial}: {found:?}");
            let expected = if largest < 2 { 0 } else { largest };
            assert_eq!(found.len(), expected, "trial {trial}");
        }
    }

    #[test]
    fn no_edges_keep_nothing() {
        let adj = vec![Vec::new(); 5];
        assert_eq!(max_core(&adj), [0_usize; 0]);
        assert_eq!(max_clique(&adj), [0_usize; 0]);
    }

    #[test]
    fn tls_takes_the_densest_cluster() {
        let x = [0.0, 0.05, -0.05, 0.02, 5.0, 9.0];
        let t = tls(&x, 0.1);
        assert!((t - 0.005).abs() < 1e-12, "{t}");
        // A tie in cost between two separate singletons goes to the first.
        assert!((tls(&[1.0, 3.0], 0.1) - 1.0).abs() < 1e-12);
    }
}
