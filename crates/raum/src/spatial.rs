//! Spatial search: a kd-tree and an octree for exact nearest-neighbor queries and a sparse
//! voxel hash.
//!
//! All store `u32` indices into the positions they were built from, never copies of
//! attributes, and all skip points with a NaN or infinite coordinate: such points are never
//! returned.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

use crate::core::{Error, PointCloud, Result};

mod octree;
pub use octree::{MAX_OCTREE_DEPTH, NO_CHILD, Octree, OctreeNode, RayHit};

/// A point found by a [`KdTree`] query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Neighbor {
    /// The index of the point in the positions the tree was built from.
    pub index: u32,
    /// The squared Euclidean distance to the query, in square metres.
    pub dist2: f32,
}

/// The neighbors of many queries: query `i` found `indices[offsets[i]..offsets[i + 1]]`, at the
/// squared distances `dist2[offsets[i]..offsets[i + 1]]`, ordered as [`KdTree`] describes.
#[derive(Debug, Clone, PartialEq)]
pub struct NeighborLists {
    /// The start of each query's neighbors, `[Q + 1]`.
    pub offsets: Vec<usize>,
    /// Point indices into the positions the tree was built from.
    pub indices: Vec<u32>,
    /// Squared distances in square metres.
    pub dist2: Vec<f32>,
}

impl NeighborLists {
    /// The number of queries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Whether there are no queries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The indices and squared distances found for query `i`, `None` when out of range.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<(&[u32], &[f32])> {
        let range = *self.offsets.get(i)?..*self.offsets.get(i + 1)?;
        Some((&self.indices[range.clone()], &self.dist2[range]))
    }
}

const LEAF_SIZE: usize = 32;
const LEAF: u32 = u32::MAX;
/// Queries per parallel task: enough to amortise scheduling, few enough to balance load.
const CHUNK: usize = 256;
/// Subtrees with fewer points are built on one thread: below this, task overhead dominates.
const PAR_BUILD: usize = 1 << 15;

/// An inner node splits at `split` along `dim`; its left child follows it, `a` is its right
/// child. A leaf (`dim == LEAF`) holds the points `a..b`.
#[derive(Debug, Clone, Copy)]
struct Node {
    split: f32,
    dim: u32,
    a: u32,
    b: u32,
}

/// A kd-tree over 3D points for exact k-nearest-neighbor, radius and hybrid search.
///
/// Results are [`Neighbor`]s: indices into the positions the tree was built from and
/// squared distances in square metres.
///
/// Every query returns its neighbors ordered by increasing squared distance, ties broken by
/// increasing index. Exactly the same points are found as by a brute-force search with this
/// order, independent of the tree layout and the number of threads: kNN keeps the `k` first
/// points of that order.
///
/// Radius search includes points at exactly the radius (`dist2 <= r * r`).
/// A query with a NaN or infinite coordinate finds nothing.
///
/// # Batches
/// A tree built [from a batched cloud](KdTree::from_cloud) holds one subtree per batch
/// segment. The batched queries ([`KdTree::knn_batch`] and the others) take a query cloud with
/// the same number of segments and search query segment `b` only within point segment `b`.
/// The single-query methods search all segments.
///
/// Coordinates are stored per axis so that a leaf's distances vectorise.
#[derive(Debug, Clone)]
pub struct KdTree {
    xyz: [Vec<f32>; 3],
    indices: Vec<u32>,
    nodes: Vec<Node>,
    roots: Vec<u32>,
}

impl KdTree {
    /// A tree over `positions` in metres, as one segment.
    ///
    /// # Errors
    /// [`Error::Shape`] when there are more than `u32::MAX` points.
    pub fn new(positions: &[[f32; 3]]) -> Result<Self> {
        Self::build(positions, &[0, positions.len()])
    }

    /// A tree over the positions of `cloud`, one segment per cloud of the batch.
    ///
    /// # Errors
    /// As [`KdTree::new`].
    pub fn from_cloud(cloud: &PointCloud) -> Result<Self> {
        Self::build(cloud.positions().as_slice()?.as_chunks().0, cloud.offsets())
    }

    fn build(positions: &[[f32; 3]], offsets: &[usize]) -> Result<Self> {
        if u32::try_from(positions.len()).is_err() {
            return Err(Error::Shape(format!(
                "{} points do not fit u32 indices",
                positions.len()
            )));
        }
        let mut items = Vec::with_capacity(positions.len());
        let mut sizes = Vec::with_capacity(offsets.len() - 1);
        for w in offsets.windows(2) {
            let before = items.len();
            items.extend(
                (w[0]..w[1])
                    .filter(|&i| positions[i].iter().all(|v| v.is_finite()))
                    .map(|i| (positions[i], index_u32(i))),
            );
            sizes.push(items.len() - before);
        }
        let leaf = Node {
            split: 0.0,
            dim: LEAF,
            a: 0,
            b: 0,
        };
        let mut nodes = vec![leaf; sizes.iter().map(|&n| node_count(n)).sum()];
        let mut roots = Vec::with_capacity(sizes.len());
        let (mut rest_items, mut rest_nodes) = (&mut items[..], &mut nodes[..]);
        let (mut start, mut id) = (0, 0);
        for &n in &sizes {
            let (seg, tail) = std::mem::take(&mut rest_items).split_at_mut(n);
            let (seg_nodes, node_tail) =
                std::mem::take(&mut rest_nodes).split_at_mut(node_count(n));
            build_node(seg_nodes, id, seg, start);
            roots.push(index_u32(id));
            (start, id) = (start + n, id + seg_nodes.len());
            (rest_items, rest_nodes) = (tail, node_tail);
        }
        let axis = |d: usize| items.iter().map(|(p, _)| p[d]).collect();
        Ok(Self {
            xyz: [axis(0), axis(1), axis(2)],
            indices: items.iter().map(|&(_, i)| i).collect(),
            nodes,
            roots,
        })
    }

    /// The number of points in the tree, without skipped non-finite points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    /// Whether the tree holds no points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// The number of batch segments.
    #[must_use]
    pub fn segments(&self) -> usize {
        self.roots.len()
    }

    /// The `k` nearest neighbors of `query`, fewer when the tree holds fewer points.
    #[must_use]
    pub fn knn(&self, query: [f32; 3], k: usize) -> Vec<Neighbor> {
        let mut out = Vec::new();
        self.search(&self.roots, query, self.knn_k(k), f32::INFINITY, &mut out);
        out
    }

    /// All neighbors of `query` within radius `r` in metres.
    ///
    /// # Errors
    /// [`Error::Value`] when `r` is negative or NaN.
    pub fn radius(&self, query: [f32; 3], r: f32) -> Result<Vec<Neighbor>> {
        let mut out = Vec::new();
        self.search(&self.roots, query, UNBOUNDED, radius2(r)?, &mut out);
        Ok(out)
    }

    /// The at most `k` nearest neighbors of `query` within radius `r` in metres.
    ///
    /// # Errors
    /// As [`KdTree::radius`].
    pub fn hybrid(&self, query: [f32; 3], r: f32, k: usize) -> Result<Vec<Neighbor>> {
        let mut out = Vec::new();
        self.search(&self.roots, query, self.knn_k(k), radius2(r)?, &mut out);
        Ok(out)
    }

    /// The nearest neighbor of `query` at a squared distance of at most `max_dist2` square
    /// metres, written to `out` (cleared, then at most one neighbor) to reuse its allocation.
    ///
    /// For hot loops such as the correspondence search of ICP, which bound the search by the
    /// [`dist2`] to the previous match: the result equals an unbounded search whenever that
    /// match lies within the bound, ties included. A NaN bound finds nothing.
    pub fn nearest_into(&self, query: [f32; 3], max_dist2: f32, out: &mut Vec<Neighbor>) {
        self.search(&self.roots, query, self.knn_k(1), max_dist2, out);
    }

    /// [`KdTree::knn`] for every point of `queries`, in parallel, within its batch segment.
    ///
    /// # Errors
    /// [`Error::Offsets`] when `queries` has another number of segments than the tree.
    pub fn knn_batch(&self, queries: &PointCloud, k: usize) -> Result<NeighborLists> {
        self.search_batch(queries, self.knn_k(k), f32::INFINITY)
    }

    /// [`KdTree::radius`] for every point of `queries`, in parallel, within its batch segment.
    ///
    /// # Errors
    /// As [`KdTree::radius`] and [`KdTree::knn_batch`].
    pub fn radius_batch(&self, queries: &PointCloud, r: f32) -> Result<NeighborLists> {
        self.search_batch(queries, UNBOUNDED, radius2(r)?)
    }

    /// [`KdTree::hybrid`] for every point of `queries`, in parallel, within its batch segment.
    ///
    /// # Errors
    /// As [`KdTree::radius`] and [`KdTree::knn_batch`].
    pub fn hybrid_batch(&self, queries: &PointCloud, r: f32, k: usize) -> Result<NeighborLists> {
        self.search_batch(queries, self.knn_k(k), radius2(r)?)
    }

    /// `k` capped at the number of points, so that it never means [`UNBOUNDED`] or reserves
    /// more than needed.
    pub(crate) fn knn_k(&self, k: usize) -> usize {
        k.min(self.len())
    }

    pub(crate) fn search_batch(
        &self,
        queries: &PointCloud,
        k: usize,
        r2: f32,
    ) -> Result<NeighborLists> {
        search_segments(queries, self.segments(), k, |seg, q, out| {
            self.search(&self.roots[seg..=seg], q, k, r2, out);
        })
    }

    /// `f` of the index and the neighbors of every point of `cloud`, the cloud the tree was
    /// [built from](KdTree::from_cloud), within its batch segment, as [`KdTree::knn_batch`]
    /// and the others find them, in parallel, without materialising the neighbor lists.
    ///
    /// The queries run in tree order, in which consecutive queries share most neighbors, so
    /// that `f` finds their points in cache; the results are in point order.
    pub(crate) fn map_own<T: Default + Send>(
        &self,
        cloud: &PointCloud,
        k: usize,
        r2: f32,
        f: impl Fn(usize, &[Neighbor]) -> T + Sync,
    ) -> Result<Vec<T>> {
        let (order, found) = self.map_own_in_order(cloud, k, r2, f)?;
        let mut res: Vec<T> = (0..order.len()).map(|_| T::default()).collect();
        for (&i, t) in order.iter().zip(found) {
            res[i as usize] = t;
        }
        Ok(res)
    }

    /// As [`KdTree::map_own`], but the results in tree order, the non-finite points last, with
    /// the point of each: callers that keep per-point data in this order find the data of
    /// neighbors close together in memory.
    pub(crate) fn map_own_in_order<T: Send>(
        &self,
        cloud: &PointCloud,
        k: usize,
        r2: f32,
        f: impl Fn(usize, &[Neighbor]) -> T + Sync,
    ) -> Result<(Vec<u32>, Vec<T>)> {
        let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
        let offsets = cloud.offsets();
        let mut order = self.indices.clone();
        // The tree skipped the non-finite points, which find nothing.
        order.extend(
            (0..points.len())
                .filter(|&i| !points[i].iter().all(|v| v.is_finite()))
                .map(index_u32),
        );
        let found = order
            .par_iter()
            .with_min_len(CHUNK)
            .map_init(Vec::new, |out, &i| {
                let i = i as usize;
                let seg = offsets.partition_point(|&o| o <= i) - 1;
                self.search(&self.roots[seg..=seg], points[i], k, r2, out);
                f(i, out)
            })
            .collect();
        Ok((order, found))
    }

    /// [`KdTree::map_own`] on the `points` and segment `offsets` the tree was built from, only
    /// for the points where `keep` of their index holds; the others get `T::default()`
    /// without a search.
    pub(crate) fn map_where<T: Default + Send>(
        &self,
        points: &[[f32; 3]],
        offsets: &[usize],
        k: usize,
        r2: f32,
        keep: impl Fn(usize) -> bool + Sync,
        f: impl Fn(usize, &[Neighbor]) -> T + Sync,
    ) -> Vec<T> {
        let found: Vec<T> = self
            .indices
            .par_iter()
            .with_min_len(CHUNK)
            .map_init(Vec::new, |out, &i| {
                let i = i as usize;
                if !keep(i) {
                    return T::default();
                }
                let seg = offsets.partition_point(|&o| o <= i) - 1;
                self.search(&self.roots[seg..=seg], points[i], k, r2, out);
                f(i, out)
            })
            .collect();
        let mut res: Vec<T> = (0..points.len()).map(|_| T::default()).collect();
        for (&i, t) in self.indices.iter().zip(found) {
            res[i as usize] = t;
        }
        // The tree skipped the non-finite points, which find nothing.
        for (i, p) in points.iter().enumerate() {
            if !p.iter().all(|v| v.is_finite()) && keep(i) {
                res[i] = f(i, &[]);
            }
        }
        res
    }

    /// Runs `sink` over every segment of the tree from `q`, nearer cells first, skipping the
    /// subtrees it does not [enter](Sink::enter).
    pub(crate) fn descend_all(&self, q: &[f32; 3], sink: &mut impl Sink) {
        if q.iter().all(|v| v.is_finite()) {
            for &root in &self.roots {
                self.descend(root, q, sink);
            }
        }
    }

    /// Per node its parent, and per point of the `points` the tree was built from its leaf;
    /// [`NO_NODE`] for roots and skipped points. For sinks that track what is left below a node.
    pub(crate) fn node_parents(&self, points: usize) -> (Vec<u32>, Vec<u32>) {
        let mut parent = vec![NO_NODE; self.nodes.len()];
        let mut leaf = vec![NO_NODE; points];
        for (id, n) in self.nodes.iter().enumerate() {
            if n.dim == LEAF {
                for &i in &self.indices[n.a as usize..n.b as usize] {
                    leaf[i as usize] = index_u32(id);
                }
            } else {
                parent[id + 1] = index_u32(id);
                parent[n.a as usize] = index_u32(id);
            }
        }
        (parent, leaf)
    }

    /// Per node, the label that every point below it has in `label` (indexed by point), or
    /// [`MIXED`] when they differ; node ids are those [`Sink::enter`] receives.
    pub(crate) fn node_labels(&self, label: &[u32]) -> Vec<u32> {
        let mut out = vec![MIXED; self.nodes.len()];
        // Children have larger ids than their parent, so they come first in reverse.
        for id in (0..self.nodes.len()).rev() {
            let n = self.nodes[id];
            out[id] = if n.dim == LEAF {
                let mut it = self.indices[n.a as usize..n.b as usize]
                    .iter()
                    .map(|&i| label[i as usize]);
                match it.next() {
                    Some(first) if it.all(|l| l == first) => first,
                    _ => MIXED,
                }
            } else if out[id + 1] == out[n.a as usize] {
                out[id + 1]
            } else {
                MIXED
            };
        }
        out
    }

    /// `f` of the index and the neighbors of the points `queries` of `cloud`, the cloud the tree
    /// was [built from](KdTree::from_cloud), within their batch segments, in parallel; the
    /// results are in the order of `queries`, whose indices must be in bounds.
    pub(crate) fn map_at<T: Send>(
        &self,
        cloud: &PointCloud,
        queries: &[u32],
        k: usize,
        r2: f32,
        f: impl Fn(usize, &[Neighbor]) -> T + Sync,
    ) -> Result<Vec<T>> {
        let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
        let offsets = cloud.offsets();
        Ok(queries
            .par_iter()
            .with_min_len(CHUNK)
            .map_init(Vec::new, |out, &i| {
                let i = i as usize;
                let seg = offsets.partition_point(|&o| o <= i) - 1;
                self.search(&self.roots[seg..=seg], points[i], k, r2, out);
                f(i, out)
            })
            .collect())
    }

    /// Writes the neighbors of `q` in the subtrees `roots` to `out`, ordered.
    fn search(&self, roots: &[u32], q: [f32; 3], k: usize, r2: f32, out: &mut Vec<Neighbor>) {
        out.clear();
        if k == 0 || !q.iter().all(|v| v.is_finite()) {
            return;
        }
        if k == 1 {
            // The hot case of ICP: the best so far in a local instead of a list.
            let mut best = Neighbor {
                index: NO_POINT,
                dist2: r2,
            };
            for &root in roots {
                self.descend(root, &q, &mut best);
            }
            if best.index != NO_POINT {
                out.push(best);
            }
            return;
        }
        let mut res = Results { k, worst: r2, out };
        for &root in roots {
            self.descend(root, &q, &mut res);
        }
        if res.out.len() < k {
            sort(res.out);
        }
    }

    /// Searches the subtree `root` depth first, nearer child first; `off` holds the per-axis
    /// distances from `q` to the current cell. Iterative, as a loop with an explicit stack is
    /// faster than recursion here.
    ///
    /// The cell bound sums the squared offsets in the order [`dist2`] does, and each offset is
    /// at most the rounded coordinate difference to any point in the cell, so the bound never
    /// exceeds a point's computed distance: pruning is exact in f32, not only in real numbers.
    fn descend(&self, root: u32, q: &[f32; 3], res: &mut impl Sink) {
        // Far children still to visit, with the offsets to their cells and their bound.
        let mut stack = [(0_u32, [0.0_f32; 3], 0.0_f32); MAX_DEPTH];
        let mut top = 0;
        let (mut node, mut off) = (root, [0.0_f32; 3]);
        loop {
            if res.enter(node) {
                let n = self.nodes[node as usize];
                if n.dim != LEAF {
                    let d = n.dim as usize;
                    let diff = q[d] - n.split;
                    let (near, far) = if diff < 0.0 {
                        (node + 1, n.a)
                    } else {
                        (n.a, node + 1)
                    };
                    let mut far_off = off;
                    far_off[d] = diff.abs();
                    let bound =
                        far_off[0] * far_off[0] + far_off[1] * far_off[1] + far_off[2] * far_off[2];
                    stack[top] = (far, far_off, bound);
                    top += 1;
                    node = near;
                    continue;
                }
                let range = n.a as usize..n.b as usize;
                let [xs, ys, zs] = self.xyz.each_ref().map(|v| &v[range.clone()]);
                // All distances first, in a loop without branches that the compiler vectorizes.
                let mut d2s = [0.0; LEAF_SIZE];
                for (((d2, &x), &y), &z) in d2s.iter_mut().zip(xs).zip(ys).zip(zs) {
                    *d2 = dist2(&[x, y, z], q);
                }
                res.leaf(&d2s, &self.indices[range]);
            }
            loop {
                if top == 0 {
                    return;
                }
                top -= 1;
                let (far, far_off, bound) = stack[top];
                // `<=`, not `<`: a point at the worst distance may still win the tie on its index.
                if bound <= res.worst() {
                    (node, off) = (far, far_off);
                    break;
                }
            }
        }
    }
}

/// Runs `search` (segment, query, output) on every query of `queries`, in parallel, within
/// its batch segment of a tree with `segments` segments; `k` bounds the expected list sizes.
pub(crate) fn search_segments(
    queries: &PointCloud,
    segments: usize,
    k: usize,
    search: impl Fn(usize, [f32; 3], &mut Vec<Neighbor>) + Sync,
) -> Result<NeighborLists> {
    if queries.batch_size() != segments {
        return Err(Error::Offsets(format!(
            "{} query segments for {} tree segments",
            queries.batch_size(),
            segments
        )));
    }
    let qs: &[[f32; 3]] = queries.positions().as_slice()?.as_chunks().0;
    let qoff = queries.offsets();
    let parts: Vec<_> = qs
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(c, chunk)| {
            let first = c * CHUNK;
            let mut seg = qoff.partition_point(|&o| o <= first) - 1;
            let mut counts = Vec::with_capacity(chunk.len());
            let mut indices = Vec::with_capacity(chunk.len() * k.min(64));
            let mut dist2 = Vec::with_capacity(indices.capacity());
            let mut out = Vec::new();
            for (j, &q) in chunk.iter().enumerate() {
                while qoff[seg + 1] <= first + j {
                    seg += 1;
                }
                search(seg, q, &mut out);
                counts.push(out.len());
                indices.extend(out.iter().map(|n| n.index));
                dist2.extend(out.iter().map(|n| n.dist2));
            }
            (counts, indices, dist2)
        })
        .collect();
    let total = parts.iter().map(|p| p.1.len()).sum();
    let mut lists = NeighborLists {
        offsets: Vec::with_capacity(qs.len() + 1),
        indices: Vec::with_capacity(total),
        dist2: Vec::with_capacity(total),
    };
    lists.offsets.push(0);
    for (counts, indices, dist2) in parts {
        for c in counts {
            lists
                .offsets
                .push(lists.offsets[lists.offsets.len() - 1] + c);
        }
        lists.indices.extend(indices);
        lists.dist2.extend(dist2);
    }
    Ok(lists)
}

/// More than the depth of any tree: [`build_node`] halves the points per level, so `u32::MAX`
/// points take 27 levels above the leaves.
const MAX_DEPTH: usize = 32;

/// The `k` of a search without a count limit.
pub(crate) const UNBOUNDED: usize = usize::MAX;
/// No point found yet; tree indices fit u32, so they never reach it.
const NO_POINT: u32 = u32::MAX;

/// No common label, in [`KdTree::node_labels`].
pub(crate) const MIXED: u32 = u32::MAX;
/// No node, in [`KdTree::node_parents`].
pub(crate) const NO_NODE: u32 = u32::MAX;

/// What [`KdTree::descend`] collects.
pub(crate) trait Sink {
    /// The largest squared distance a new neighbor may have.
    fn worst(&self) -> f32;
    /// Offers the points `indices` of a leaf at the squared distances `d2s`.
    fn leaf(&mut self, d2s: &[f32], indices: &[u32]);
    /// Whether to search the subtree of the node `node`.
    fn enter(&self, _node: u32) -> bool {
        true
    }
}

/// The single nearest neighbor: `index` is [`NO_POINT`] and `dist2` the bound until one is
/// found.
impl Sink for Neighbor {
    fn worst(&self) -> f32 {
        self.dist2
    }

    fn leaf(&mut self, d2s: &[f32], indices: &[u32]) {
        for (&dist2, &index) in d2s.iter().zip(indices) {
            if dist2 <= self.dist2 {
                let n = Neighbor { index, dist2 };
                if before(n, *self) {
                    *self = n;
                }
            }
        }
    }
}

impl Sink for Results<'_> {
    fn worst(&self) -> f32 {
        self.worst
    }

    fn leaf(&mut self, d2s: &[f32], indices: &[u32]) {
        for (&dist2, &index) in d2s.iter().zip(indices) {
            if dist2 <= self.worst {
                self.push(Neighbor { index, dist2 });
            }
        }
    }
}

/// The neighbors found so far, sorted once `k` are found.
struct Results<'a> {
    k: usize,
    /// The largest squared distance a new neighbor may have: the radius until `k` are found,
    /// then the distance of the `k`-th.
    worst: f32,
    out: &'a mut Vec<Neighbor>,
}

impl Results<'_> {
    /// Adds `n`, which must not be farther than `worst`.
    ///
    /// Unsorted pushes until `k` are found and one sort, then insertion by shifting from the
    /// back: cheaper than keeping the list sorted from the start (as kiddo found).
    fn push(&mut self, n: Neighbor) {
        let out = &mut *self.out;
        if out.len() < self.k {
            out.push(n);
            if out.len() == self.k {
                sort(out);
                self.worst = out[self.k - 1].dist2;
            }
            return;
        }
        let mut at = self.k - 1;
        if !before(n, out[at]) {
            return;
        }
        while at > 0 && before(n, out[at - 1]) {
            out[at] = out[at - 1];
            at -= 1;
        }
        out[at] = n;
        self.worst = out[self.k - 1].dist2;
    }
}

/// Sorts `ns` into the result order.
fn sort(ns: &mut [Neighbor]) {
    ns.sort_unstable_by(|a, b| a.dist2.total_cmp(&b.dist2).then(a.index.cmp(&b.index)));
}

/// Whether `a` comes before `b` in the result order: closer, or as close with a lower index.
fn before(a: Neighbor, b: Neighbor) -> bool {
    (a.dist2, a.index) < (b.dist2, b.index)
}

/// The squared distance between `a` and `b`, the one formula every search uses.
#[must_use]
pub fn dist2(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    dx * dx + dy * dy + dz * dz
}

pub(crate) fn radius2(r: f32) -> Result<f32> {
    if r.is_nan() || r < 0.0 {
        return Err(Error::Value(format!(
            "radius must be non-negative, not {r}"
        )));
    }
    Ok(r * r)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "callers check that point counts fit u32"
)]
fn index_u32(i: usize) -> u32 {
    i as u32
}

/// The number of nodes [`build_node`] makes for `n` points.
fn node_count(n: usize) -> usize {
    if n <= LEAF_SIZE {
        1
    } else {
        1 + node_count(n / 2) + node_count(n - n / 2)
    }
}

/// Builds the subtree over `items`, which start at `start` in the tree's point order, into
/// `nodes`, whose first node has index `id`; the left child follows its parent. Splits at the
/// median of the widest axis, so the depth is `log2(N / LEAF_SIZE)` and the build O(N log N).
/// Each node's slot depends only on the point counts, so large subtrees build in parallel and
/// the tree is the same for any number of threads.
fn build_node(nodes: &mut [Node], id: usize, items: &mut [([f32; 3], u32)], start: usize) {
    let [node, rest @ ..] = nodes else {
        return;
    };
    if items.len() <= LEAF_SIZE {
        node.a = index_u32(start);
        node.b = index_u32(start + items.len());
        return;
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for (p, _) in &*items {
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let dim = (0..3)
        .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
        .unwrap_or(0);
    let mid = items.len() / 2;
    items.select_nth_unstable_by(mid, |a, b| a.0[dim].total_cmp(&b.0[dim]));
    let (left_nodes, right_nodes) = rest.split_at_mut(node_count(mid));
    let right_id = id + 1 + left_nodes.len();
    *node = Node {
        split: items[mid].0[dim],
        dim: index_u32(dim),
        a: index_u32(right_id),
        b: 0,
    };
    let parallel = items.len() >= PAR_BUILD;
    let (left, right) = items.split_at_mut(mid);
    if parallel {
        rayon::join(
            || build_node(left_nodes, id + 1, left, start),
            || build_node(right_nodes, right_id, right, start + mid),
        );
    } else {
        build_node(left_nodes, id + 1, left, start);
        build_node(right_nodes, right_id, right, start + mid);
    }
}

/// A sparse hash from integer voxel coordinates to the indices of the points inside.
///
/// Voxel `[i, j, k]` holds the points with `floor(x / voxel_size) == i` and likewise for y
/// and z, computed in f64 so that far-away points are not merged into coarser voxels.
/// Voxel coordinates are `i32`, so points must lie within `±2^31 * voxel_size` of the
/// origin, e.g. ±21 474 km at 1 cm voxels.
///
/// Voxels are numbered in the order of their first point, and each voxel lists its points by
/// increasing index.
#[derive(Debug, Clone)]
pub struct VoxelHash {
    voxel_size: f32,
    ids: OnceLock<HashMap<[i32; 3], usize, BuildHasherDefault<VoxelHasher>>>,
    keys: Vec<[i32; 3]>,
    offsets: Vec<usize>,
    indices: Vec<u32>,
}

impl VoxelHash {
    /// The voxels of side `voxel_size` in metres occupied by `positions` in metres.
    ///
    /// # Errors
    /// [`Error::Value`] when `voxel_size` is not positive and finite or a finite point lies
    /// outside the voxel coordinate range; [`Error::Shape`] when there are more than
    /// `u32::MAX` points.
    pub fn new(positions: &[[f32; 3]], voxel_size: f32) -> Result<Self> {
        if !voxel_size.is_finite() || voxel_size <= 0.0 {
            return Err(Error::Value(format!(
                "voxel size must be positive and finite, not {voxel_size}"
            )));
        }
        if u32::try_from(positions.len()).is_err() {
            return Err(Error::Shape(format!(
                "{} points do not fit u32 indices",
                positions.len()
            )));
        }
        let point_keys: Vec<_> = positions
            .par_iter()
            .map(|p| voxel_key(*p, voxel_size))
            .collect();
        if let Some(p) = positions
            .par_iter()
            .zip(&point_keys)
            .find_first(|(p, k)| k.is_none() && p.iter().all(|v| v.is_finite()))
            .map(|(p, _)| p)
        {
            return Err(Error::Value(format!(
                "point {p:?} is outside the voxel range at voxel size {voxel_size}"
            )));
        }
        let (keys, offsets, indices) = if rayon::current_num_threads() == 1 {
            let bucket = Bucket::new(
                point_keys
                    .iter()
                    .enumerate()
                    .filter_map(|(i, key)| Some((index_u32(i), (*key)?))),
            );
            let keys = bucket.first.iter().map(|f| f.1).collect();
            (keys, bucket.offsets, bucket.indices)
        } else {
            in_buckets(&point_keys, positions.len())
        };
        Ok(Self {
            voxel_size,
            ids: OnceLock::new(),
            keys,
            offsets,
            indices,
        })
    }

    /// The number of each voxel, built on first use: downsampling only iterates.
    fn ids(&self) -> &HashMap<[i32; 3], usize, BuildHasherDefault<VoxelHasher>> {
        self.ids.get_or_init(|| {
            self.keys
                .iter()
                .enumerate()
                .map(|(id, &k)| (k, id))
                .collect()
        })
    }

    /// The voxel side in metres.
    #[must_use]
    pub fn voxel_size(&self) -> f32 {
        self.voxel_size
    }

    /// The number of occupied voxels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether no voxel is occupied.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The voxel containing `p`, `None` when `p` is not finite or outside the range.
    #[must_use]
    pub fn voxel_of(&self, p: [f32; 3]) -> Option<[i32; 3]> {
        voxel_key(p, self.voxel_size)
    }

    /// The indices of the points in `voxel`, empty when it is not occupied.
    #[must_use]
    pub fn points(&self, voxel: [i32; 3]) -> &[u32] {
        self.ids()
            .get(&voxel)
            .map_or(&[], |&id| self.voxel_points(id))
    }

    /// The number of `voxel` in the order of [`VoxelHash::iter`], `None` when it is not
    /// occupied; lets callers keep per-voxel data in a `Vec`.
    #[must_use]
    pub fn index(&self, voxel: [i32; 3]) -> Option<usize> {
        self.ids().get(&voxel).copied()
    }

    /// The occupied voxels with their points, in order of their first point.
    pub fn iter(&self) -> impl Iterator<Item = ([i32; 3], &[u32])> {
        self.keys
            .iter()
            .enumerate()
            .map(|(id, &key)| (key, self.voxel_points(id)))
    }

    /// The occupied voxels among the 27 around and including `voxel`, with their points,
    /// ordered by z, then y, then x offset.
    pub fn neighbors(&self, voxel: [i32; 3]) -> impl Iterator<Item = ([i32; 3], &[u32])> {
        (-1..=1)
            .flat_map(|dz| (-1..=1).flat_map(move |dy| (-1..=1).map(move |dx| [dx, dy, dz])))
            .filter_map(move |o: [i32; 3]| {
                let key = [
                    voxel[0].checked_add(o[0])?,
                    voxel[1].checked_add(o[1])?,
                    voxel[2].checked_add(o[2])?,
                ];
                let &id = self.ids().get(&key)?;
                Some((key, self.voxel_points(id)))
            })
    }

    /// The offsets and indices of the points of every voxel, as [`VoxelHash::iter`] lists them.
    pub(crate) fn groups(&self) -> (&[usize], &[u32]) {
        (&self.offsets, &self.indices)
    }

    fn voxel_points(&self, id: usize) -> &[u32] {
        &self.indices[self.offsets[id]..self.offsets[id + 1]]
    }
}

/// Points per task when [`VoxelHash::new`] sorts them into buckets.
const VOXEL_CHUNK: usize = 1 << 14;
/// The number of voxel buckets [`VoxelHash::new`] groups in parallel.
const VOXEL_BUCKETS: usize = 256;

/// The bucket of a voxel: a hash independent of [`VoxelHasher`], whose bits the maps use.
fn bucket(key: [i32; 3]) -> usize {
    let h = key.iter().fold(0_u64, |h, &k| {
        (h ^ u64::from(k.cast_unsigned())).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    });
    usize::from(h.to_be_bytes()[0])
}

/// The keys, offsets and indices of [`VoxelHash`], in parallel: one hash map per bucket of
/// voxels, each given its points in index order as a single map would be, then the voxels of
/// all buckets in order of their first point.
fn in_buckets(point_keys: &[Option<[i32; 3]>], n: usize) -> VoxelGroups {
    let parts: Vec<Vec<Vec<_>>> = point_keys
        .par_chunks(VOXEL_CHUNK)
        .enumerate()
        .map(|(c, chunk)| {
            let mut part = vec![Vec::new(); VOXEL_BUCKETS];
            for (o, key) in chunk.iter().enumerate() {
                if let Some(key) = *key {
                    part[bucket(key)].push((index_u32(c * VOXEL_CHUNK + o), key));
                }
            }
            part
        })
        .collect();
    let buckets: Vec<Bucket> = (0..VOXEL_BUCKETS)
        .into_par_iter()
        .map(|b| Bucket::new(parts.iter().flat_map(|part| part[b].iter().copied())))
        .collect();
    drop(parts);
    // Mark each first point with its voxel, then read the marks in point order.
    let voxels: Vec<(usize, usize)> = buckets
        .par_iter()
        .enumerate()
        .flat_map_iter(|(b, bk)| (0..bk.first.len()).map(move |v| (b, v)))
        .collect();
    let mark: Vec<AtomicU32> = (0..n)
        .into_par_iter()
        .map(|_| AtomicU32::new(u32::MAX))
        .collect();
    voxels.par_iter().enumerate().for_each(|(id, &(b, v))| {
        mark[buckets[b].first[v].0 as usize].store(index_u32(id), Ordering::Relaxed);
    });
    let order: Vec<(usize, usize)> = mark
        .into_par_iter()
        .filter_map(|m| {
            let id = m.into_inner();
            (id != u32::MAX).then(|| voxels[id as usize])
        })
        .collect();
    let keys: Vec<[i32; 3]> = order
        .par_iter()
        .map(|&(b, v)| buckets[b].first[v].1)
        .collect();
    let indices: Vec<u32> = order
        .par_iter()
        .flat_map_iter(|&(b, v)| buckets[b].points(v).iter().copied())
        .collect();
    let sizes: Vec<usize> = order
        .par_iter()
        .map(|&(b, v)| buckets[b].points(v).len())
        .collect();
    let offsets = std::iter::once(0)
        .chain(sizes.iter().scan(0, |end, &n| {
            *end += n;
            Some(*end)
        }))
        .collect();
    (keys, offsets, indices)
}

type VoxelGroups = (Vec<[i32; 3]>, Vec<usize>, Vec<u32>);

/// The voxels of one bucket, in order of their first point, and their points.
struct Bucket {
    /// The first point and key of each voxel.
    first: Vec<(u32, [i32; 3])>,
    offsets: Vec<usize>,
    indices: Vec<u32>,
}

impl Bucket {
    /// Groups `points`, given in index order with their voxels.
    fn new(points: impl Iterator<Item = (u32, [i32; 3])> + Clone) -> Self {
        let mut ids = HashMap::with_hasher(BuildHasherDefault::<VoxelHasher>::default());
        let mut first = Vec::new();
        let voxel: Vec<usize> = points
            .clone()
            .map(|(i, key)| {
                *ids.entry(key).or_insert_with(|| {
                    first.push((i, key));
                    first.len() - 1
                })
            })
            .collect();
        let mut offsets = vec![0; first.len() + 1];
        for &v in &voxel {
            offsets[v + 1] += 1;
        }
        for v in 1..offsets.len() {
            offsets[v] += offsets[v - 1];
        }
        let mut fill = offsets.clone();
        let mut indices = vec![0; voxel.len()];
        for ((i, _), &v) in points.zip(&voxel) {
            indices[fill[v]] = i;
            fill[v] += 1;
        }
        Self {
            first,
            offsets,
            indices,
        }
    }

    fn points(&self, v: usize) -> &[u32] {
        &self.indices[self.offsets[v]..self.offsets[v + 1]]
    }
}

/// A multiplicative hash (as rustc's `FxHasher`) for voxel keys: several times faster than
/// the default `SipHash`, whose resistance to chosen keys a voxel grid does not need.
#[derive(Debug, Default)]
struct VoxelHasher(u64);

impl Hasher for VoxelHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<4>();
        for w in words {
            self.write_u32(u32::from_le_bytes(*w));
        }
        for &b in rest {
            self.write_u32(u32::from(b));
        }
    }

    fn write_u32(&mut self, v: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(v)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, v: usize) {
        self.write(&v.to_le_bytes());
    }

    // hashbrown buckets by the low bits, which a product mixes only from the low key bits;
    // the rotation brings the well-mixed high bits down (as rustc-hash 2).
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is an integer checked to be within i32"
)]
fn voxel_key(p: [f32; 3], voxel_size: f32) -> Option<[i32; 3]> {
    let mut key = [0; 3];
    for d in 0..3 {
        let v = f64::from(p[d]) / f64::from(voxel_size);
        // `floor(v)` within i32, NaN outside.
        if !(f64::from(i32::MIN)..f64::from(i32::MAX) + 1.0).contains(&v) {
            return None;
        }
        // `f64::floor` is a libm call without SSE4.1; truncation then a step down is exact.
        let t = v as i32;
        key[d] = if f64::from(t) > v { t - 1 } else { t };
    }
    Some(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PTS: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],
        [f32::NAN, 0.0, 0.0],
    ];

    fn ids(ns: &[Neighbor]) -> Vec<u32> {
        ns.iter().map(|n| n.index).collect()
    }

    #[test]
    fn knn_orders_by_distance_then_index_and_skips_nan_points() {
        let t = KdTree::new(&PTS).unwrap();
        assert_eq!(t.len(), 4);
        assert!(!t.is_empty());
        assert_eq!(t.segments(), 1);
        let n = t.knn([0.9, 0.0, 0.0], 10);
        assert_eq!(ids(&n), [1, 3, 0, 2]);
        assert!((n[0].dist2 - 0.01).abs() < 1e-6);
        assert_eq!(ids(&t.knn([0.9, 0.0, 0.0], 1)), [1]);
        assert_eq!(t.knn([0.0; 3], 0), []);
        assert_eq!(t.knn([f32::NAN, 0.0, 0.0], 3), []);
    }

    #[test]
    fn radius_is_inclusive_and_hybrid_caps_count() {
        let t = KdTree::new(&PTS).unwrap();
        assert_eq!(ids(&t.radius([0.0; 3], 1.0).unwrap()), [0, 1, 3]);
        assert_eq!(ids(&t.radius([0.0; 3], 0.0).unwrap()), [0]);
        assert_eq!(ids(&t.hybrid([0.0; 3], 1.0, 2).unwrap()), [0, 1]);
        assert_eq!(ids(&t.hybrid([0.0; 3], 5.0, 9).unwrap()), [0, 1, 3, 2]);
        let mut out = vec![Neighbor {
            index: 7,
            dist2: 0.0,
        }];
        let q = [0.9, 0.0, 0.0];
        let d = dist2(&PTS[1], &q);
        t.nearest_into(q, d, &mut out);
        assert_eq!(ids(&out), [1]);
        t.nearest_into(q, d.next_down(), &mut out);
        assert_eq!(out, []);
        t.nearest_into([0.0; 3], f32::NAN, &mut out);
        assert_eq!(out, []);
        for bad in [-1.0, f32::NAN] {
            assert!(matches!(t.radius([0.0; 3], bad), Err(Error::Value(_))));
            assert!(matches!(t.hybrid([0.0; 3], bad, 1), Err(Error::Value(_))));
        }
    }

    #[test]
    fn batches_search_their_own_segment() {
        let cloud =
            PointCloud::batched(vec![0.0, 0.0, 0.0, 10.0, 0.0, 0.0], vec![0, 1, 2]).unwrap();
        let t = KdTree::from_cloud(&cloud).unwrap();
        assert_eq!(t.segments(), 2);
        let q = PointCloud::batched(vec![9.0, 0.0, 0.0, 1.0, 0.0, 0.0], vec![0, 1, 2]).unwrap();
        let knn = t.knn_batch(&q, 5).unwrap();
        assert_eq!(knn.len(), 2);
        assert!(!knn.is_empty());
        assert_eq!(knn.get(0).unwrap().0, [0]);
        assert_eq!(knn.get(1).unwrap().0, [1]);
        assert!(knn.get(2).is_none());
        assert_eq!(t.radius_batch(&q, 1.0).unwrap().indices, Vec::<u32>::new());
        assert_eq!(t.hybrid_batch(&q, 9.0, 1).unwrap().indices, [0, 1]);
        assert_eq!(ids(&t.knn([9.0, 0.0, 0.0], 1)), [1]);
        let single = PointCloud::new(vec![0.0; 3]).unwrap();
        assert!(matches!(t.knn_batch(&single, 1), Err(Error::Offsets(_))));
        assert!(matches!(t.radius_batch(&q, -1.0), Err(Error::Value(_))));
    }

    #[test]
    fn map_own_follows_each_segment_in_point_order() {
        let xyz = vec![
            0.0,
            0.0,
            0.0,
            10.0,
            0.0,
            0.0,
            f32::NAN,
            0.0,
            0.0,
            11.0,
            0.0,
            0.0,
            13.0,
            0.0,
            0.0,
        ];
        let cloud = PointCloud::batched(xyz, vec![0, 1, 5]).unwrap();
        let t = KdTree::from_cloud(&cloud).unwrap();
        let got = t
            .map_own(&cloud, 2, f32::INFINITY, |i, nb| (i, ids(nb)))
            .unwrap();
        assert_eq!(
            got,
            [
                (0, vec![0]),
                (1, vec![1, 3]),
                (2, vec![]),
                (3, vec![3, 1]),
                (4, vec![4, 3])
            ]
        );
        let near = t.map_own(&cloud, UNBOUNDED, 1.0, |_, nb| ids(nb)).unwrap();
        assert_eq!(near, [vec![0], vec![1, 3], vec![], vec![3, 1], vec![4]]);
    }

    #[test]
    fn dist2_sums_squares() {
        assert!((dist2(&[1.0, 2.0, 3.0], &[0.0, 0.0, 1.0]) - 9.0).abs() < 1e-6);
    }

    #[test]
    fn voxel_hash_groups_points() {
        let pts = [
            [0.05, 0.05, 0.05],
            [0.15, 0.05, 0.05],
            [0.06, 0.01, 0.09],
            [-0.05, 0.0, 0.0],
            [f32::INFINITY, 0.0, 0.0],
        ];
        let h = VoxelHash::new(&pts, 0.1).unwrap();
        assert!((h.voxel_size() - 0.1).abs() < 1e-9);
        assert_eq!(h.len(), 3);
        assert!(!h.is_empty());
        assert_eq!(h.voxel_of(pts[3]), Some([-1, 0, 0]));
        assert_eq!(h.voxel_of(pts[4]), None);
        assert_eq!(h.points([0, 0, 0]), [0, 2]);
        assert_eq!(h.points([5, 5, 5]), [] as [u32; 0]);
        let all: Vec<_> = h.iter().map(|(k, _)| k).collect();
        assert_eq!(all, [[0, 0, 0], [1, 0, 0], [-1, 0, 0]]);
        assert_eq!(h.index([-1, 0, 0]), Some(2));
        assert_eq!(h.index([5, 5, 5]), None);
        let near: Vec<_> = h
            .neighbors([0, 0, 0])
            .map(|(k, p)| (k, p.to_vec()))
            .collect();
        assert_eq!(
            near,
            [
                ([-1, 0, 0], vec![3]),
                ([0, 0, 0], vec![0, 2]),
                ([1, 0, 0], vec![1])
            ]
        );
        assert_eq!(h.neighbors([i32::MAX, 0, 0]).count(), 0);
    }

    #[test]
    fn voxel_hash_checks_size_and_range() {
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(VoxelHash::new(&[], bad), Err(Error::Value(_))));
        }
        let far = [[1.5e9, 0.0, 0.0]];
        assert!(matches!(VoxelHash::new(&far, 0.5), Err(Error::Value(_))));
        let h = VoxelHash::new(&[[-1.0e9, 0.0, 0.0]], 0.5).unwrap();
        assert_eq!(h.voxel_of([-1.0e9, 0.0, 0.0]), Some([-2_000_000_000, 0, 0]));
        assert!(VoxelHash::new(&[], 1.0).unwrap().is_empty());
    }

    #[test]
    fn voxel_keys_are_the_floor_within_i32() {
        let two31 = 2.0_f32.powi(31);
        let edge = two31 - 128.0; // the largest f32 below 2^31
        let cases = [
            (-0.5, 1.0, Some(-1)),
            (-0.0, 1.0, Some(0)),
            (-1e-30, 1.0, Some(-1)),
            (2.5, 0.5, Some(5)),
            (-2.5, 0.5, Some(-5)),
            (edge, 1.0, Some(2_147_483_520)),
            (two31, 1.0, None),
            (edge, 0.5, None),
            (-two31, 1.0, Some(i32::MIN)),
            (-two31 - 256.0, 1.0, None),
            (f32::NAN, 1.0, None),
            (f32::NEG_INFINITY, 1.0, None),
        ];
        for (v, size, want) in cases {
            assert_eq!(
                voxel_key([v, 0.0, 0.0], size).map(|k| k[0]),
                want,
                "{v} {size}"
            );
        }
    }
}
