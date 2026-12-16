// Derived from scikit-learn 1.10.0 (BSD-3-Clause), sklearn/cluster/_dbscan_inner.pyx,
// sklearn/cluster/_hdbscan/{hdbscan.py,_linkage.pyx,_tree.pyx}, sklearn/cluster/_kmeans.py,
// sklearn/cluster/_k_means_lloyd.pyx and sklearn/cluster/_k_means_common.pyx.
// Copyright (c) 2007-2026 The scikit-learn developers.

//! Clustering of 3D points: DBSCAN, HDBSCAN and k-means, as scikit-learn.
//!
//! Every function clusters each batch segment on its own and returns one `i32` label per
//! point, numbered from 0 within each segment; -1 marks noise. Points with a NaN or infinite
//! coordinate are never clustered: they get -1 and are left out of every computation, where
//! scikit-learn's DBSCAN and k-means refuse them and its HDBSCAN labels them -2 or -3.
//!
//! Results do not depend on the number of threads.

use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

use crate::core::{Error, PointCloud, Result};
use crate::spatial::{KdTree, MIXED, Sink, UNBOUNDED};

/// The noise label.
pub const NOISE: i32 = -1;

/// Points per parallel task of k-means; fixed, so that sums are added in the same order for
/// any number of threads.
const CHUNK: usize = 4096;

/// DBSCAN labels: points with at least `min_samples` points (themselves included) within `eps`
/// meters are core points; core points within `eps` of each other share a cluster, and every
/// other point within `eps` of a core point joins one of their clusters; the rest is noise.
///
/// The labels equal scikit-learn's `DBSCAN(eps, min_samples=min_samples)`, not only up to a
/// permutation: clusters are numbered in the order of their lowest-index core point, and a
/// border point reachable from several clusters joins the lowest-numbered, the cluster
/// scikit-learn's depth-first search reaches it from first. The neighborhood is inclusive,
/// as scikit-learn's, but tested in f32 as `|p - q|^2 <= eps^2`, so a pair within a few ulps
/// of `eps` may count differently than in scikit-learn's f64.
///
/// # Errors
/// [`Error::Value`] when `eps` is not positive and finite or `min_samples` is 0;
/// [`Error::Shape`] when a segment has more than `i32::MAX` points.
pub fn dbscan(cloud: &PointCloud, eps: f32, min_samples: usize) -> Result<Vec<i32>> {
    if !(eps.is_finite() && eps > 0.0) || min_samples == 0 {
        return Err(Error::Value(format!(
            "eps must be positive and finite and min_samples positive, not {eps} and {min_samples}"
        )));
    }
    per_segment(cloud, |points| {
        dbscan_segment(points, eps * eps, min_samples)
    })
}

fn dbscan_segment(points: &[[f32; 3]], r2: f32, min_samples: usize) -> Result<Vec<i32>> {
    let tree = KdTree::new(points)?;
    let offsets = [0, points.len()];
    let core = tree.map_where(
        points,
        &offsets,
        tree.knn_k(min_samples),
        r2,
        |_| true,
        |_, nb| nb.len() >= min_samples,
    );
    let parent: Vec<AtomicU32> = (0..points.len())
        .map(|i| AtomicU32::new(u32_index(i)))
        .collect();
    tree.map_where(
        points,
        &offsets,
        UNBOUNDED,
        r2,
        |i| core[i],
        |i, nb| {
            for n in nb {
                if core[n.index as usize] && (n.index as usize) < i {
                    union(&parent, u32_index(i), n.index);
                }
            }
        },
    );
    // Roots are the lowest index of their component, so this numbers clusters as scikit-learn.
    let mut labels = vec![NOISE; points.len()];
    let mut next = 0;
    for i in 0..points.len() {
        if core[i] {
            let root = find(&parent, u32_index(i)) as usize;
            if root == i {
                labels[i] = next;
                next += 1;
            } else {
                labels[i] = labels[root];
            }
        }
    }
    let border = tree.map_where(
        points,
        &offsets,
        UNBOUNDED,
        r2,
        |i| !core[i],
        |_, nb| {
            nb.iter()
                .filter(|n| core[n.index as usize])
                .map(|n| labels[n.index as usize])
                .min()
                .unwrap_or(NOISE)
        },
    );
    for (l, (b, &c)) in labels.iter_mut().zip(border.into_iter().zip(&core)) {
        if !c {
            *l = b;
        }
    }
    Ok(labels)
}

/// The root of `x` in the concurrent union-find `parent`, halving the path on the way.
/// Every parent has a lower index than its child, so links never form a cycle.
fn find(parent: &[AtomicU32], mut x: u32) -> u32 {
    loop {
        let p = parent[x as usize].load(Ordering::Acquire);
        if p == x {
            return x;
        }
        let gp = parent[p as usize].load(Ordering::Acquire);
        // Another thread may have moved `x` meanwhile; then this halving is skipped.
        let _ = parent[x as usize].compare_exchange(p, gp, Ordering::AcqRel, Ordering::Acquire);
        x = p;
    }
}

/// Merges the sets of `a` and `b`, linking the higher root below the lower one.
fn union(parent: &[AtomicU32], a: u32, b: u32) {
    loop {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra == rb {
            return;
        }
        let (lo, hi) = (ra.min(rb), ra.max(rb));
        if parent[hi as usize]
            .compare_exchange(hi, lo, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return;
        }
    }
}

/// How [`hdbscan`] selects the flat clusters from the cluster tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Selection {
    /// Excess of mass: the most persistent clusters.
    #[default]
    Eom,
    /// The leaves of the condensed tree: many small, homogeneous clusters.
    Leaf,
}

/// The settings of [`hdbscan`], with scikit-learn's defaults and parameter names.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdbscanSettings {
    /// The smallest number of points a cluster may have, at least 2.
    pub min_cluster_size: usize,
    /// The number of points, the point itself included, whose farthest distance is a point's
    /// core distance; `None` takes `min_cluster_size`.
    pub min_samples: Option<usize>,
    /// Clusters that split below this distance in meters are merged; 0 disables it.
    pub cluster_selection_epsilon: f32,
    /// How the flat clusters are selected.
    pub cluster_selection_method: Selection,
    /// Whether the whole segment may be one cluster.
    pub allow_single_cluster: bool,
}

impl Default for HdbscanSettings {
    fn default() -> Self {
        Self {
            min_cluster_size: 5,
            min_samples: None,
            cluster_selection_epsilon: 0.0,
            cluster_selection_method: Selection::Eom,
            allow_single_cluster: false,
        }
    }
}

/// HDBSCAN labels, as scikit-learn's `HDBSCAN` with the same settings.
///
/// The minimum spanning tree of the mutual reachability distance `max(core(p), core(q),
/// |p - q|)` is built by Borůvka's algorithm on the kd-tree, which skips subtrees inside the
/// searching point's component, instead of scikit-learn's quadratic Prim's algorithm; both give
/// a minimum spanning tree. From there, the single-linkage tree, its condensation, the
/// stabilities and the selection follow scikit-learn step by step.
///
/// Distances are compared squared in f32 and become f64 for the tree. Equal mutual
/// reachability distances are common (every pair within both core distances has one), and
/// scikit-learn breaks those ties by its traversal order where raum breaks them by point
/// index, which can make the trees differ: labels then agree with scikit-learn's only up to a
/// permutation and a few points. A segment with fewer points than `min_samples` or than 2 is
/// all noise (scikit-learn refuses it).
///
/// # Errors
/// [`Error::Value`] when `min_cluster_size` is below 2, `min_samples` is 0 or
/// `cluster_selection_epsilon` is negative or not finite; [`Error::Shape`] when a segment has
/// more than `i32::MAX` points.
pub fn hdbscan(cloud: &PointCloud, settings: &HdbscanSettings) -> Result<Vec<i32>> {
    let s = settings;
    if s.min_cluster_size < 2
        || s.min_samples == Some(0)
        || !(s.cluster_selection_epsilon.is_finite() && s.cluster_selection_epsilon >= 0.0)
    {
        return Err(Error::Value(format!(
            "min_cluster_size must be at least 2, min_samples positive and \
             cluster_selection_epsilon non-negative and finite, not {s:?}"
        )));
    }
    per_segment(cloud, |points| {
        let min_samples = s.min_samples.unwrap_or(s.min_cluster_size);
        if points.len() < min_samples.max(2) {
            return Ok(vec![NOISE; points.len()]);
        }
        let tree = KdTree::new(points)?;
        let core2 = tree.map_where(
            points,
            &[0, points.len()],
            min_samples,
            f32::INFINITY,
            |_| true,
            |_, nb| nb.last().map_or(f32::INFINITY, |n| n.dist2),
        );
        let mut edges = mst(points, &core2, &tree);
        edges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        let links = single_linkage(points.len(), &edges);
        let condensed = condense(&links, s.min_cluster_size);
        Ok(select(&condensed, points.len(), s))
    })
}

/// The minimum spanning tree of the mutual reachability graph as `(squared weight, a, b)`
/// edges, by Borůvka's algorithm: each round, every component takes its lightest outgoing
/// edge. Edges are ordered by weight, then by their end points, so the tree is unique and the
/// same for any number of threads.
fn mst(points: &[[f32; 3]], core2: &[f32], tree: &KdTree) -> Vec<(f32, u32, u32)> {
    let n = points.len();
    let mut comp: Vec<u32> = (0..n).map(u32_index).collect();
    let mut sets: Vec<u32> = comp.clone();
    let mut edges = Vec::with_capacity(n - 1);
    while edges.len() + 1 < n {
        let nodes = tree.node_labels(&comp);
        let bound: Vec<AtomicU32> = (0..n)
            .map(|_| AtomicU32::new(f32::INFINITY.to_bits()))
            .collect();
        // A search for no neighbors: only the parallel loop in tree order, whose neighboring
        // queries share their cells.
        let found = tree.map_where(
            points,
            &[0, n],
            0,
            0.0,
            |_| true,
            |i, _| {
                let c = comp[i];
                let limit = f32::from_bits(bound[c as usize].load(Ordering::Relaxed));
                // Every edge of `i` weighs at least its core distance.
                if core2[i] > limit {
                    return None;
                }
                let mut sink = Lightest {
                    comp: c,
                    comps: &comp,
                    nodes: &nodes,
                    core2,
                    own: core2[i],
                    best: limit,
                    index: u32::MAX,
                };
                tree.descend_all(&points[i], &mut sink);
                if sink.index == u32::MAX {
                    return None;
                }
                // Positive floats order as their bits.
                bound[c as usize].fetch_min(sink.best.to_bits(), Ordering::Relaxed);
                let (a, b) = (u32_index(i).min(sink.index), u32_index(i).max(sink.index));
                Some((sink.best, a, b))
            },
        );
        let mut lightest: Vec<Option<(f32, u32, u32)>> = vec![None; n];
        for (i, e) in found.into_iter().enumerate() {
            let slot = &mut lightest[comp[i] as usize];
            if let Some(e) = e
                && slot.is_none_or(|s| key_less(e, s))
            {
                *slot = Some(e);
            }
        }
        for e in lightest.into_iter().flatten() {
            let (ra, rb) = (find_seq(&mut sets, e.1), find_seq(&mut sets, e.2));
            if ra != rb {
                sets[ra.max(rb) as usize] = ra.min(rb);
                edges.push(e);
            }
        }
        for (i, c) in comp.iter_mut().enumerate() {
            *c = find_seq(&mut sets, u32_index(i));
        }
    }
    edges
}

fn key_less(a: (f32, u32, u32), b: (f32, u32, u32)) -> bool {
    a.0.total_cmp(&b.0)
        .then((a.1, a.2).cmp(&(b.1, b.2)))
        .is_lt()
}

/// The root of `x` in the union-find `sets`, compressing the path.
fn find_seq(sets: &mut [u32], x: u32) -> u32 {
    let mut root = x;
    while sets[root as usize] != root {
        root = sets[root as usize];
    }
    let mut x = x;
    while sets[x as usize] != root {
        let next = sets[x as usize];
        sets[x as usize] = root;
        x = next;
    }
    root
}

/// The lightest mutual reachability edge from a point to another component; ties go to the
/// lower index, which for a fixed point orders edges as their end points do.
struct Lightest<'a> {
    comp: u32,
    comps: &'a [u32],
    nodes: &'a [u32],
    core2: &'a [f32],
    own: f32,
    best: f32,
    index: u32,
}

impl Sink for Lightest<'_> {
    fn worst(&self) -> f32 {
        self.best
    }

    fn leaf(&mut self, d2s: &[f32], indices: &[u32]) {
        for (&d2, &j) in d2s.iter().zip(indices) {
            if d2 <= self.best && self.comps[j as usize] != self.comp {
                let w = d2.max(self.own).max(self.core2[j as usize]);
                if (w, j) < (self.best, self.index) {
                    (self.best, self.index) = (w, j);
                }
            }
        }
    }

    fn enter(&self, node: u32) -> bool {
        let label = self.nodes[node as usize];
        label == MIXED || label != self.comp
    }
}

/// A merge of the single-linkage tree, scipy's format: node `n + i` joins `left` and `right`
/// (points below `n`, merges from `n` on) at `dist` meters into `size` points.
#[derive(Debug, Clone, Copy)]
struct Link {
    left: usize,
    right: usize,
    dist: f64,
    size: usize,
}

/// The single-linkage tree of the sorted MST `edges`, as scikit-learn's `make_single_linkage`.
fn single_linkage(n: usize, edges: &[(f32, u32, u32)]) -> Vec<Link> {
    let mut parent: Vec<usize> = (0..2 * n - 1).collect();
    let mut size = vec![1; 2 * n - 1];
    let root = |parent: &mut Vec<usize>, mut x: usize| {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    edges
        .iter()
        .enumerate()
        .map(|(i, &(w2, a, b))| {
            let (l, r) = (root(&mut parent, a as usize), root(&mut parent, b as usize));
            let node = n + i;
            size[node] = size[l] + size[r];
            parent[l] = node;
            parent[r] = node;
            Link {
                left: l,
                right: r,
                dist: f64::from(w2).sqrt(),
                size: size[node],
            }
        })
        .collect()
}

/// A row of the condensed tree: `child` (a point below `n`, a cluster from `n` on) leaves
/// `parent` at density `lambda`, `1 / distance`, with `size` points.
#[derive(Debug, Clone, Copy)]
struct Condensed {
    parent: usize,
    child: usize,
    lambda: f64,
    size: usize,
}

/// The nodes of the subtree `root` of `links`, breadth first.
fn bfs(links: &[Link], root: usize) -> Vec<usize> {
    let n = links.len() + 1;
    let mut out = vec![root];
    let mut at = 0;
    while at < out.len() {
        let node = out[at];
        at += 1;
        if node >= n {
            out.push(links[node - n].left);
            out.push(links[node - n].right);
        }
    }
    out
}

/// The condensed tree, as scikit-learn's `_condense_tree`: walking down from the root, a split
/// into two parts of at least `min_cluster_size` points makes two new clusters; smaller parts
/// fall out of their cluster as points.
fn condense(links: &[Link], min_cluster_size: usize) -> Vec<Condensed> {
    let n = links.len() + 1;
    let root = 2 * n - 2;
    let mut relabel = vec![0; root + 1];
    relabel[root] = n;
    let mut next = n + 1;
    let mut ignore = vec![false; root + 1];
    let mut rows = Vec::with_capacity(2 * n);
    let size = |node: usize| if node >= n { links[node - n].size } else { 1 };
    for node in bfs(links, root) {
        if ignore[node] || node < n {
            continue;
        }
        let Link {
            left, right, dist, ..
        } = links[node - n];
        let lambda = if dist > 0.0 {
            1.0 / dist
        } else {
            f64::INFINITY
        };
        let parent = relabel[node];
        let mut fall_out = |sub: usize, rows: &mut Vec<Condensed>| {
            for p in bfs(links, sub) {
                if p < n {
                    rows.push(Condensed {
                        parent,
                        child: p,
                        lambda,
                        size: 1,
                    });
                }
                ignore[p] = true;
            }
        };
        let (big_left, big_right) = (
            size(left) >= min_cluster_size,
            size(right) >= min_cluster_size,
        );
        match (big_left, big_right) {
            (true, true) => {
                for child in [left, right] {
                    relabel[child] = next;
                    rows.push(Condensed {
                        parent,
                        child: next,
                        lambda,
                        size: size(child),
                    });
                    next += 1;
                }
            }
            (false, false) => {
                fall_out(left, &mut rows);
                fall_out(right, &mut rows);
            }
            (false, true) => {
                relabel[right] = parent;
                fall_out(left, &mut rows);
            }
            (true, false) => {
                relabel[left] = parent;
                fall_out(right, &mut rows);
            }
        }
    }
    rows
}

/// The labels of the clusters selected from the condensed tree `rows` of `n` points, as
/// scikit-learn's `_compute_stability`, `_get_clusters` and `_do_labelling`.
///
/// Selects the clusters; [`label_points`] assigns the points to them.
fn select(rows: &[Condensed], n: usize, s: &HdbscanSettings) -> Vec<i32> {
    let root = n;
    let clusters = rows
        .iter()
        .map(|r| r.parent.max(r.child) + 1)
        .max()
        .unwrap_or(root + 1)
        .max(root + 1);
    let mut birth = vec![0.0; clusters];
    let mut parent_of = vec![usize::MAX; clusters];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); clusters];
    for r in rows.iter().filter(|r| r.child >= n) {
        birth[r.child] = r.lambda;
        parent_of[r.child] = r.parent;
        children[r.parent].push(r.child);
    }
    let mut stability = vec![0.0; clusters];
    for r in rows {
        stability[r.parent] += (r.lambda - birth[r.parent]) * count_f64(r.size);
    }
    let first = if s.allow_single_cluster {
        root
    } else {
        root + 1
    };
    let mut chosen = vec![false; clusters];
    let leaves: Vec<usize> = (root..clusters)
        .filter(|&c| children[c].is_empty())
        .collect();
    let has_tree = rows.iter().any(|r| r.size > 1);
    let eps = f64::from(s.cluster_selection_epsilon);
    match s.cluster_selection_method {
        Selection::Eom => {
            chosen[first..].fill(true);
            for c in (first..clusters).rev() {
                let sub: f64 = children[c].iter().map(|&k| stability[k]).sum();
                if sub > stability[c] {
                    chosen[c] = false;
                    stability[c] = sub;
                } else {
                    let mut stack = children[c].clone();
                    while let Some(k) = stack.pop() {
                        chosen[k] = false;
                        stack.extend(&children[k]);
                    }
                }
            }
            if eps != 0.0 && has_tree {
                let eom: Vec<usize> = (root..clusters).filter(|&c| chosen[c]).collect();
                let selected = if eom == [root] {
                    if s.allow_single_cluster {
                        eom
                    } else {
                        Vec::new()
                    }
                } else {
                    epsilon_search(&eom, &birth, &parent_of, &children, root, eps, s)
                };
                chosen.fill(false);
                for c in selected {
                    chosen[c] = true;
                }
            }
        }
        Selection::Leaf => {
            let leaves = if has_tree { leaves } else { Vec::new() };
            let selected = if eps == 0.0 {
                leaves
            } else {
                epsilon_search(&leaves, &birth, &parent_of, &children, root, eps, s)
            };
            for c in selected {
                chosen[c] = true;
            }
        }
    }
    label_points(rows, n, &chosen, &parent_of, s)
}

/// The label of each point: that of its nearest chosen ancestor in the condensed tree `rows`,
/// as scikit-learn's `_do_labelling`.
fn label_points(
    rows: &[Condensed],
    n: usize,
    chosen: &[bool],
    parent_of: &[usize],
    s: &HdbscanSettings,
) -> Vec<i32> {
    let (root, clusters) = (n, chosen.len());
    let eps = f64::from(s.cluster_selection_epsilon);
    let mut label = vec![NOISE; clusters];
    let mut next = 0;
    for c in root..clusters {
        if chosen[c] {
            label[c] = next;
            next += 1;
        }
    }
    // Each cluster's nearest chosen ancestor (itself included), the root when there is none;
    // parents have lower ids than their children.
    let mut owner: Vec<usize> = (0..clusters).collect();
    for c in root + 1..clusters {
        if !chosen[c] {
            owner[c] = owner[parent_of[c]];
        }
    }
    let single = next == 1 && s.allow_single_cluster;
    let threshold = if eps == 0.0 {
        rows.iter()
            .filter(|r| r.parent == root)
            .map(|r| r.lambda)
            .fold(f64::NEG_INFINITY, f64::max)
    } else {
        1.0 / eps
    };
    let mut out = vec![NOISE; n];
    for r in rows.iter().filter(|r| r.child < n) {
        let c = owner[r.parent];
        out[r.child] = if c != root {
            label[c]
        } else if single && r.lambda >= threshold {
            label[root]
        } else {
            NOISE
        };
    }
    out
}

/// scikit-learn's `epsilon_search`: each selected cluster born below `eps` meters is replaced
/// by its ancestor alive at `eps`.
fn epsilon_search(
    selected: &[usize],
    birth: &[f64],
    parent_of: &[usize],
    children: &[Vec<usize>],
    root: usize,
    eps: f64,
    s: &HdbscanSettings,
) -> Vec<usize> {
    let mut out = Vec::new();
    let mut processed = vec![false; birth.len()];
    for &leaf in selected {
        if 1.0 / birth[leaf] >= eps {
            out.push(leaf);
            continue;
        }
        if processed[leaf] {
            continue;
        }
        let mut node = leaf;
        let chosen = loop {
            let parent = parent_of[node];
            if parent == root {
                break if s.allow_single_cluster { parent } else { node };
            }
            if 1.0 / birth[parent] > eps {
                break parent;
            }
            node = parent;
        };
        out.push(chosen);
        let mut stack = children[chosen].clone();
        while let Some(k) = stack.pop() {
            processed[k] = true;
            stack.extend(&children[k]);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// How [`kmeans`] picks its initial centers.
#[derive(Debug, Clone, PartialEq)]
pub enum KMeansInit {
    /// Greedy k-means++ as scikit-learn's default, from a deterministic generator seeded with
    /// `seed`; scikit-learn's generator differs, so its centers do too.
    PlusPlus {
        /// The seed of the generator.
        seed: u64,
    },
    /// These centers in meters, `k` per batch segment.
    Centers(Vec<[f32; 3]>),
}

/// The result of [`kmeans`], per batch segment `b`: `centers[b * k..(b + 1) * k]`,
/// `inertia[b]` and `iterations[b]`.
#[derive(Debug, Clone, PartialEq)]
pub struct KMeans {
    /// The index of each point's center within its segment, -1 for non-finite points.
    pub labels: Vec<i32>,
    /// The centers in meters.
    pub centers: Vec<[f32; 3]>,
    /// The sum of squared distances of the points to their centers, in square meters.
    pub inertia: Vec<f64>,
    /// The number of Lloyd iterations run.
    pub iterations: Vec<usize>,
}

/// k-means clustering into `k` clusters by Lloyd's algorithm, as scikit-learn's `KMeans` with
/// `algorithm="lloyd"` and `n_init=1`.
///
/// As scikit-learn: the data is centered on its mean first, iterations stop when the labels no
/// longer change or the squared center shifts sum to at most `tol` times the mean squared
/// distance to the mean over the three axes, with a last assignment to the final centers in
/// the second case; empty clusters move to the points farthest from their centers. All in f64,
/// with exact squared distances (scikit-learn expands them as `|c|^2 - 2 x.c`), ties going to
/// the lower center index. Given the same initial centers, the result matches scikit-learn's
/// up to rounding.
///
/// # Errors
/// [`Error::Value`] when `k` or `max_iterations` is 0, `tol` is negative or NaN, a segment has
/// fewer than `k` finite points, or given centers are not finite or not `k` per segment;
/// [`Error::Shape`] when a segment has more than `i32::MAX` points.
pub fn kmeans(
    cloud: &PointCloud,
    k: usize,
    init: &KMeansInit,
    max_iterations: usize,
    tol: f64,
) -> Result<KMeans> {
    if k == 0 || max_iterations == 0 || tol.is_nan() || tol < 0.0 {
        return Err(Error::Value(format!(
            "k and max_iterations must be positive and tol non-negative, not {k}, \
             {max_iterations} and {tol}"
        )));
    }
    if let KMeansInit::Centers(c) = init
        && (c.len() != k * cloud.batch_size() || !c.iter().flatten().all(|v| v.is_finite()))
    {
        return Err(Error::Value(format!(
            "init needs {k} finite centers per segment, {} in all, not {}",
            k * cloud.batch_size(),
            c.len()
        )));
    }
    let mut out = KMeans {
        labels: Vec::with_capacity(cloud.len()),
        centers: Vec::with_capacity(k * cloud.batch_size()),
        inertia: Vec::new(),
        iterations: Vec::new(),
    };
    let mut segment = 0;
    let labels = per_segment(cloud, |points| {
        if points.len() < k {
            return Err(Error::Value(format!(
                "k = {k} needs as many finite points, segment {segment} has {}",
                points.len()
            )));
        }
        let start = match init {
            KMeansInit::PlusPlus { seed } => Start::PlusPlus(*seed),
            KMeansInit::Centers(c) => Start::Given(&c[segment * k..(segment + 1) * k]),
        };
        let (labels, centers, inertia, iterations) = lloyd(points, k, start, max_iterations, tol);
        out.centers.extend(centers);
        out.inertia.push(inertia);
        out.iterations.push(iterations);
        segment += 1;
        Ok(labels)
    })?;
    out.labels = labels;
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
enum Start<'a> {
    PlusPlus(u64),
    Given(&'a [[f32; 3]]),
}

type V3 = [f64; 3];

fn d2(a: &V3, b: &V3) -> f64 {
    (0..3).map(|d| (a[d] - b[d]) * (a[d] - b[d])).sum()
}

/// The nearest of `centers` to `p` and its squared distance, ties to the lower index.
fn nearest(p: &V3, centers: &[V3]) -> (usize, f64) {
    let mut best = (0, d2(p, &centers[0]));
    for (j, c) in centers.iter().enumerate().skip(1) {
        let d = d2(p, c);
        if d < best.1 {
            best = (j, d);
        }
    }
    best
}

/// Lloyd's algorithm on one segment of finite points: labels, centers, inertia, iterations.
fn lloyd(
    points: &[[f32; 3]],
    k: usize,
    start: Start<'_>,
    max_iterations: usize,
    tol: f64,
) -> (Vec<i32>, Vec<[f32; 3]>, f64, usize) {
    let mut mean = [0.0; 3];
    for p in points {
        for d in 0..3 {
            mean[d] += f64::from(p[d]);
        }
    }
    let mean = mean.map(|m| m / count_f64(points.len()));
    let x: Vec<V3> = points
        .iter()
        .map(|p| [0, 1, 2].map(|d| f64::from(p[d]) - mean[d]))
        .collect();
    let tol = tol * x.iter().map(|p| d2(p, &[0.0; 3])).sum::<f64>() / count_f64(x.len()) / 3.0;
    let mut centers: Vec<V3> = match start {
        Start::PlusPlus(seed) => plus_plus(&x, k, seed),
        Start::Given(c) => c
            .iter()
            .map(|c| [0, 1, 2].map(|d| f64::from(c[d]) - mean[d]))
            .collect(),
    };
    let mut labels = vec![-1_i32; x.len()];
    let mut strict = false;
    let mut iterations = 0;
    while iterations < max_iterations {
        iterations += 1;
        let (new_labels, new_centers) = lloyd_step(&x, &centers);
        let shift: f64 = centers
            .iter()
            .zip(&new_centers)
            .map(|(a, b)| d2(a, b))
            .sum();
        centers = new_centers;
        if new_labels == labels {
            strict = true;
            break;
        }
        labels = new_labels;
        if shift <= tol {
            break;
        }
    }
    if !strict {
        labels = x
            .par_iter()
            .with_min_len(CHUNK)
            .map(|p| index_i32(nearest(p, &centers).0))
            .collect();
    }
    let inertia = chunked_sum(x.len(), |i| {
        d2(&x[i], &centers[labels[i].unsigned_abs() as usize])
    });
    let centers = centers
        .iter()
        .map(|c| [0, 1, 2].map(|d| to_f32(c[d] + mean[d])))
        .collect();
    (labels, centers, inertia, iterations)
}

/// One Lloyd iteration: the labels under `centers` and the new centers, empty clusters moved
/// to the farthest points as scikit-learn's `_relocate_empty_clusters_dense`.
fn lloyd_step(x: &[V3], centers: &[V3]) -> (Vec<i32>, Vec<V3>) {
    let k = centers.len();
    let assigned: Vec<(usize, f64)> = x
        .par_iter()
        .with_min_len(CHUNK)
        .map(|p| nearest(p, centers))
        .collect();
    let parts: Vec<(Vec<V3>, Vec<f64>)> = assigned
        .par_chunks(CHUNK)
        .zip(x.par_chunks(CHUNK))
        .map(|(a, p)| {
            let (mut sum, mut weight) = (vec![[0.0; 3]; k], vec![0.0; k]);
            for (&(j, _), p) in a.iter().zip(p) {
                weight[j] += 1.0;
                for d in 0..3 {
                    sum[j][d] += p[d];
                }
            }
            (sum, weight)
        })
        .collect();
    let (mut sum, mut weight) = (vec![[0.0; 3]; k], vec![0.0; k]);
    for (s, w) in parts {
        for j in 0..k {
            weight[j] += w[j];
            for d in 0..3 {
                sum[j][d] += s[j][d];
            }
        }
    }
    let labels: Vec<i32> = assigned.iter().map(|&(j, _)| index_i32(j)).collect();
    let empty: Vec<usize> = (0..k).filter(|&j| weight[j] == 0.0).collect();
    if !empty.is_empty() && assigned.iter().any(|a| a.1 > 0.0) {
        let mut far: Vec<usize> = (0..x.len()).collect();
        let nth = empty.len().min(far.len()) - 1;
        let order =
            |&a: &usize, &b: &usize| assigned[b].1.total_cmp(&assigned[a].1).then(a.cmp(&b));
        far.select_nth_unstable_by(nth, order);
        far.truncate(nth + 1);
        far.sort_unstable_by(order);
        for (&j, &i) in empty.iter().zip(&far) {
            let old = assigned[i].0;
            for d in 0..3 {
                sum[old][d] -= x[i][d];
                sum[j][d] = x[i][d];
            }
            weight[j] = 1.0;
            weight[old] -= 1.0;
        }
    }
    let heaviest = (0..k).fold(0, |b, j| if weight[j] > weight[b] { j } else { b });
    let mut centers: Vec<V3> = (0..k)
        .map(|j| {
            if weight[j] > 0.0 {
                sum[j].map(|s| s / weight[j])
            } else {
                [0.0; 3]
            }
        })
        .collect();
    for j in 0..k {
        if weight[j] <= 0.0 {
            centers[j] = centers[heaviest];
        }
    }
    (labels, centers)
}

/// Greedy k-means++ as scikit-learn's `_kmeans_plusplus`: the first center uniformly at
/// random, then each next one the best, by the summed squared distance to the nearest center,
/// of `2 + floor(ln k)` candidates drawn with probability proportional to that distance.
fn plus_plus(x: &[V3], k: usize, seed: u64) -> Vec<V3> {
    let mut rng = SplitMix64(seed);
    let n = x.len();
    let trials = 2 + floor_ln(k);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "uniform in [0, 1) times n is in [0, n)"
    )]
    let first = ((rng.uniform() * count_f64(n)) as usize).min(n - 1);
    let mut centers = vec![x[first]];
    let mut closest: Vec<f64> = x.par_iter().map(|p| d2(p, &x[first])).collect();
    while centers.len() < k {
        let chunk_sums: Vec<f64> = closest.par_chunks(CHUNK).map(|c| c.iter().sum()).collect();
        let total: f64 = chunk_sums.iter().sum();
        let candidates: Vec<usize> = (0..trials)
            .map(|_| sample(&closest, &chunk_sums, rng.uniform() * total))
            .collect();
        let (mut best, mut best_pot, mut best_dist) = (0, f64::INFINITY, Vec::new());
        for &c in &candidates {
            let dist: Vec<f64> = closest
                .par_iter()
                .zip(x)
                .map(|(&old, p)| old.min(d2(p, &x[c])))
                .collect();
            let pot = chunked_sum(n, |i| dist[i]);
            if pot < best_pot {
                (best, best_pot, best_dist) = (c, pot, dist);
            }
        }
        centers.push(x[best]);
        closest = best_dist;
    }
    centers
}

/// The first index whose cumulative weight reaches `target`, `numpy.searchsorted` on the
/// cumulative sum, clipped to the last index.
fn sample(weights: &[f64], chunk_sums: &[f64], target: f64) -> usize {
    let mut acc = 0.0;
    for (c, &s) in chunk_sums.iter().enumerate() {
        if acc + s >= target {
            let mut within = acc;
            for (i, &w) in weights[c * CHUNK..].iter().take(CHUNK).enumerate() {
                within += w;
                if within >= target {
                    return c * CHUNK + i;
                }
            }
        }
        acc += s;
    }
    weights.len() - 1
}

/// The sum of `f` over `0..n`, added in fixed chunks so that it does not depend on threads.
fn chunked_sum(n: usize, f: impl Fn(usize) -> f64 + Sync) -> f64 {
    let parts: Vec<f64> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(|c| (c * CHUNK..((c + 1) * CHUNK).min(n)).map(&f).sum())
        .collect();
    parts.iter().sum()
}

/// `floor(ln k)` for `k >= 1`.
fn floor_ln(k: usize) -> usize {
    let mut out = 0;
    while (count_f64(out + 1)).exp() <= count_f64(k) {
        out += 1;
    }
    out
}

/// A small deterministic generator (Steele, Lea and Flood, "Fast splittable pseudorandom
/// number generators", 2014), enough to draw seeds.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)` with 53 random bits.
    #[expect(clippy::cast_precision_loss, reason = "53 bits fit f64 exactly")]
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// Runs `f` on the finite points of each segment of `cloud` and scatters its labels back,
/// -1 for the non-finite points.
fn per_segment(
    cloud: &PointCloud,
    mut f: impl FnMut(&[[f32; 3]]) -> Result<Vec<i32>>,
) -> Result<Vec<i32>> {
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    let mut labels = vec![NOISE; points.len()];
    for w in cloud.offsets().windows(2) {
        let seg = &points[w[0]..w[1]];
        if i32::try_from(seg.len()).is_err() {
            return Err(Error::Shape(format!(
                "{} points in a segment do not fit i32 labels",
                seg.len()
            )));
        }
        let finite: Vec<usize> = (0..seg.len())
            .filter(|&i| seg[i].iter().all(|v| v.is_finite()))
            .collect();
        if finite.len() == seg.len() {
            labels[w[0]..w[1]].copy_from_slice(&f(seg)?);
        } else {
            let kept: Vec<[f32; 3]> = finite.iter().map(|&i| seg[i]).collect();
            for (&i, l) in finite.iter().zip(f(&kept)?) {
                labels[w[0] + i] = l;
            }
        }
    }
    Ok(labels)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "callers check that point counts fit i32"
)]
fn u32_index(i: usize) -> u32 {
    i as u32
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "labels are below the point count of a segment, which callers check fits i32"
)]
fn index_i32(i: usize) -> i32 {
    i as i32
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The total weight of the minimum spanning tree by Prim's algorithm on all pairs.
    fn prim_weight(points: &[[f32; 3]], core2: &[f32]) -> f64 {
        let n = points.len();
        let mut done = vec![false; n];
        let mut best = vec![f32::INFINITY; n];
        let (mut at, mut total) = (0, 0.0);
        for _ in 1..n {
            done[at] = true;
            for j in 0..n {
                if !done[j] {
                    let w = crate::spatial::dist2(&points[at], &points[j])
                        .max(core2[at])
                        .max(core2[j]);
                    best[j] = best[j].min(w);
                }
            }
            let next = (0..n)
                .filter(|&j| !done[j])
                .min_by(|&a, &b| best[a].total_cmp(&best[b]))
                .unwrap();
            total += f64::from(best[next]).sqrt();
            at = next;
        }
        total
    }

    #[test]
    fn boruvka_finds_a_minimum_spanning_tree() {
        let mut state = 11_u64;
        let mut unit = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            to_f32(count_f64(usize::try_from(state >> 40).unwrap()) / count_f64(1 << 24))
        };
        for (n, k) in [(2, 1), (50, 1), (300, 5), (500, 12)] {
            let points: Vec<[f32; 3]> = (0..n).map(|_| [unit(), unit(), unit() * 0.1]).collect();
            let tree = KdTree::new(&points).unwrap();
            let core2 = tree.map_where(
                &points,
                &[0, n],
                k,
                f32::INFINITY,
                |_| true,
                |_, nb| nb.last().unwrap().dist2,
            );
            let edges = mst(&points, &core2, &tree);
            assert_eq!(edges.len(), n - 1);
            let total: f64 = edges.iter().map(|e| f64::from(e.0).sqrt()).sum();
            let reference = prim_weight(&points, &core2);
            assert!(
                (total - reference).abs() <= 1e-9 * reference.max(1.0),
                "{n}: {total} {reference}"
            );
            let mut sets: Vec<u32> = (0..u32_index(n)).collect();
            for e in &edges {
                let (a, b) = (find_seq(&mut sets, e.1), find_seq(&mut sets, e.2));
                assert_ne!(a, b, "a cycle");
                sets[a as usize] = b;
            }
        }
    }
}
