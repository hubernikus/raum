//! A pointer-free octree: nodes in one flat array, points sorted along a Morton curve.

use rayon::prelude::*;

use super::{
    Neighbor, NeighborLists, Results, Sink, UNBOUNDED, dist2, index_u32, radius2, search_segments,
    sort,
};
use crate::core::{Error, PointCloud, Result};

/// The deepest level an [`Octree`] may split to: 21 levels of 3 bits fill a `u64` Morton code.
pub const MAX_OCTREE_DEPTH: u8 = 21;

/// No child: the `first_child` of a leaf.
pub const NO_CHILD: u32 = u32::MAX;

/// A node of an [`Octree`]: a cubic cell of its segment's root cube and the points inside.
///
/// The children of a node are the non-empty octants of its cell, stored one after the other
/// from `first_child`, in octant order. Octant `o` holds bit 0 of `o` along x, bit 1 along y
/// and bit 2 along z: a 1 is the upper half.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OctreeNode {
    /// The smallest corner of the box around the node's points, in meters.
    pub lo: [f32; 3],
    /// The largest corner of the box around the node's points, in meters.
    pub hi: [f32; 3],
    /// The node's points are [`Octree::indices`]`[start..end]`.
    pub start: u32,
    /// The end of the node's points in [`Octree::indices`].
    pub end: u32,
    /// The index of the first child in [`Octree::nodes`], [`NO_CHILD`] for a leaf.
    pub first_child: u32,
    /// Bit `o` is set when octant `o` is a child.
    pub child_mask: u8,
    /// The level of the cell, 0 at the root; its side is the root side over `2^depth`.
    pub depth: u8,
    /// The integer coordinates of the cell among the `2^depth` cells per axis of the root.
    pub key: [u32; 3],
}

impl OctreeNode {
    /// Whether the node has no children.
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.child_mask == 0
    }

    /// The node indices of the children in [`Octree::nodes`], empty for a leaf.
    #[must_use]
    pub fn children(&self) -> std::ops::Range<usize> {
        if self.is_leaf() {
            return 0..0;
        }
        let first = self.first_child as usize;
        first..first + self.child_mask.count_ones() as usize
    }
}

/// A leaf cell crossed by a ray: [`Octree::ray`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// The leaf's index in [`Octree::nodes`].
    pub node: u32,
    /// The distance along the ray at which it enters the cell, in meters.
    pub t_enter: f32,
    /// The distance along the ray at which it leaves the cell, in meters.
    pub t_exit: f32,
}

/// An octree over 3D points, for exact neighbor, box and ray queries and as a cell hierarchy.
///
/// Each batch segment gets a root cube: the bounding cube of its finite points, anchored at
/// their smallest corner. Points are sorted by the Morton code of their cell at
/// `max_depth` (ties by index), so every node's points are one contiguous run of
/// [`Octree::indices`]. A node splits into its non-empty octants while it holds more than
/// `leaf_size` points and is shallower than `max_depth`. Nodes are numbered breadth first per
/// segment, so a node's children follow one another; nothing is a pointer, so the tree can
/// be copied, sent and stored as is.
///
/// Neighbor queries return exactly what [`KdTree`](super::KdTree) returns: ordered by squared
/// distance, ties by index, radius inclusive, the same points for any tree layout and thread
/// count. They prune by each node's box around its points, which contains the points in f32,
/// so pruning is exact. Points with a NaN or infinite coordinate are never found.
#[derive(Debug, Clone)]
pub struct Octree {
    xyz: [Vec<f32>; 3],
    indices: Vec<u32>,
    nodes: Vec<OctreeNode>,
    /// Segment `b` has the nodes `segment_nodes[b]..segment_nodes[b + 1]`, its root first.
    segment_nodes: Vec<usize>,
    /// The smallest corner and the side of each segment's root cube, in meters.
    cubes: Vec<([f64; 3], f64)>,
    leaf_size: usize,
    max_depth: u8,
}

struct Segment {
    sorted: Vec<([f32; 3], u32)>,
    nodes: Vec<OctreeNode>,
    cube: ([f64; 3], f64),
}

impl Octree {
    /// An octree over `positions` in meters, as one segment.
    ///
    /// # Errors
    /// [`Error::Value`] when `leaf_size` is 0 or `max_depth` exceeds [`MAX_OCTREE_DEPTH`];
    /// [`Error::Shape`] when there are more than `u32::MAX` points.
    pub fn new(positions: &[[f32; 3]], leaf_size: usize, max_depth: u8) -> Result<Self> {
        Self::build(positions, &[0, positions.len()], leaf_size, max_depth)
    }

    /// An octree over the positions of `cloud`, one root per cloud of the batch.
    ///
    /// # Errors
    /// As [`Octree::new`].
    pub fn from_cloud(cloud: &PointCloud, leaf_size: usize, max_depth: u8) -> Result<Self> {
        let positions = cloud.positions().as_slice()?.as_chunks().0;
        Self::build(positions, cloud.offsets(), leaf_size, max_depth)
    }

    fn build(
        positions: &[[f32; 3]],
        offsets: &[usize],
        leaf_size: usize,
        max_depth: u8,
    ) -> Result<Self> {
        if leaf_size == 0 || max_depth > MAX_OCTREE_DEPTH {
            return Err(Error::Value(format!(
                "leaf_size must be positive and max_depth at most {MAX_OCTREE_DEPTH}, not \
                 {leaf_size} and {max_depth}"
            )));
        }
        if u32::try_from(positions.len()).is_err() {
            return Err(Error::Shape(format!(
                "{} points do not fit u32 indices",
                positions.len()
            )));
        }
        let segments: Vec<Segment> = offsets
            .par_windows(2)
            .map(|w| build_segment(positions, w[0]..w[1], leaf_size, max_depth))
            .collect();
        let mut tree = Self {
            xyz: [Vec::new(), Vec::new(), Vec::new()],
            indices: Vec::new(),
            nodes: Vec::new(),
            segment_nodes: vec![0],
            cubes: Vec::new(),
            leaf_size,
            max_depth,
        };
        for seg in segments {
            let (points, nodes) = (index_u32(tree.indices.len()), index_u32(tree.nodes.len()));
            for (p, i) in &seg.sorted {
                for d in 0..3 {
                    tree.xyz[d].push(p[d]);
                }
                tree.indices.push(*i);
            }
            tree.nodes.extend(seg.nodes.into_iter().map(|mut n| {
                n.start += points;
                n.end += points;
                if !n.is_leaf() {
                    n.first_child += nodes;
                }
                n
            }));
            tree.segment_nodes.push(tree.nodes.len());
            tree.cubes.push(seg.cube);
        }
        Ok(tree)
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
        self.cubes.len()
    }

    /// The largest number of points a node holds without splitting, below `max_depth`.
    #[must_use]
    pub fn leaf_size(&self) -> usize {
        self.leaf_size
    }

    /// The deepest level a node may have.
    #[must_use]
    pub fn max_depth(&self) -> u8 {
        self.max_depth
    }

    /// All nodes, segment by segment, each breadth first from its root.
    #[must_use]
    pub fn nodes(&self) -> &[OctreeNode] {
        &self.nodes
    }

    /// The index of the root of segment `b` in [`Octree::nodes`], `None` when the segment
    /// holds no finite point or does not exist.
    #[must_use]
    pub fn root(&self, b: usize) -> Option<usize> {
        let start = *self.segment_nodes.get(b)?;
        (start < *self.segment_nodes.get(b + 1)?).then_some(start)
    }

    /// The point indices in Morton order; node `n` holds `indices()[n.start..n.end]`.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// The indices of the points of node `node`, in Morton order.
    ///
    /// # Panics
    /// When `node` is out of range.
    #[must_use]
    pub fn points(&self, node: usize) -> &[u32] {
        let n = &self.nodes[node];
        &self.indices[n.start as usize..n.end as usize]
    }

    /// The leaves in node order, which is Morton order within a segment.
    pub fn leaves(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.nodes.len()).filter(|&i| self.nodes[i].is_leaf())
    }

    /// The smallest corner and the side of the cell of node `node`, in meters.
    ///
    /// # Panics
    /// When `node` is out of range.
    #[must_use]
    pub fn cell(&self, node: usize) -> ([f32; 3], f32) {
        let (lo, side) = self.cell_f64(node);
        (lo.map(to_f32), to_f32(side))
    }

    fn cell_f64(&self, node: usize) -> ([f64; 3], f64) {
        let seg = self.segment_nodes.partition_point(|&s| s <= node) - 1;
        let (origin, root_side) = self.cubes[seg];
        let n = &self.nodes[node];
        let side = root_side / f64::from(1_u32 << n.depth);
        let lo = [0, 1, 2].map(|d| origin[d] + f64::from(n.key[d]) * side);
        (lo, side)
    }

    /// The `k` nearest neighbors of `query` in all segments.
    #[must_use]
    pub fn knn(&self, query: [f32; 3], k: usize) -> Vec<Neighbor> {
        let mut out = Vec::new();
        self.search(
            0..self.segments(),
            query,
            k.min(self.len()),
            f32::INFINITY,
            &mut out,
        );
        out
    }

    /// All neighbors of `query` within radius `r` in meters, in all segments.
    ///
    /// # Errors
    /// [`Error::Value`] when `r` is negative or NaN.
    pub fn radius(&self, query: [f32; 3], r: f32) -> Result<Vec<Neighbor>> {
        let mut out = Vec::new();
        self.search(0..self.segments(), query, UNBOUNDED, radius2(r)?, &mut out);
        Ok(out)
    }

    /// The at most `k` nearest neighbors of `query` within radius `r` in meters.
    ///
    /// # Errors
    /// As [`Octree::radius`].
    pub fn hybrid(&self, query: [f32; 3], r: f32, k: usize) -> Result<Vec<Neighbor>> {
        let mut out = Vec::new();
        self.search(
            0..self.segments(),
            query,
            k.min(self.len()),
            radius2(r)?,
            &mut out,
        );
        Ok(out)
    }

    /// [`Octree::knn`] for every point of `queries`, in parallel, within its batch segment.
    ///
    /// # Errors
    /// [`Error::Offsets`] when `queries` has another number of segments than the tree.
    pub fn knn_batch(&self, queries: &PointCloud, k: usize) -> Result<NeighborLists> {
        self.search_batch(queries, k.min(self.len()), f32::INFINITY)
    }

    /// [`Octree::radius`] for every point of `queries`, in parallel, within its batch segment.
    ///
    /// # Errors
    /// As [`Octree::radius`] and [`Octree::knn_batch`].
    pub fn radius_batch(&self, queries: &PointCloud, r: f32) -> Result<NeighborLists> {
        self.search_batch(queries, UNBOUNDED, radius2(r)?)
    }

    /// [`Octree::hybrid`] for every point of `queries`, in parallel, within its batch segment.
    ///
    /// # Errors
    /// As [`Octree::radius`] and [`Octree::knn_batch`].
    pub fn hybrid_batch(&self, queries: &PointCloud, r: f32, k: usize) -> Result<NeighborLists> {
        self.search_batch(queries, k.min(self.len()), radius2(r)?)
    }

    fn search_batch(&self, queries: &PointCloud, k: usize, r2: f32) -> Result<NeighborLists> {
        search_segments(queries, self.segments(), k, |seg, q, out| {
            self.search(seg..seg + 1, q, k, r2, out);
        })
    }

    /// Writes the neighbors of `q` in the segments `segs` to `out`, ordered.
    fn search(
        &self,
        segs: std::ops::Range<usize>,
        q: [f32; 3],
        k: usize,
        r2: f32,
        out: &mut Vec<Neighbor>,
    ) {
        out.clear();
        if k == 0 || !q.iter().all(|v| v.is_finite()) {
            return;
        }
        let mut res = Results { k, worst: r2, out };
        for seg in segs {
            if let Some(root) = self.root(seg) {
                self.descend(root, &q, &mut res);
            }
        }
        if res.out.len() < k {
            sort(res.out);
        }
    }

    /// The squared distance from `q` to the box of node `node`, at most the computed
    /// [`dist2`] of any of its points: each offset is at most the rounded coordinate
    /// difference to a point in the box.
    fn bound(&self, node: usize, q: &[f32; 3]) -> f32 {
        let n = &self.nodes[node];
        let off = [0, 1, 2].map(|d| (n.lo[d] - q[d]).max(q[d] - n.hi[d]).max(0.0));
        off[0] * off[0] + off[1] * off[1] + off[2] * off[2]
    }

    /// Searches the subtree `root` depth first, nearer children first, skipping nodes
    /// farther than the worst neighbor so far.
    fn descend(&self, root: usize, q: &[f32; 3], res: &mut impl Sink) {
        // At most 7 siblings wait per level, plus the 8 children of the deepest node.
        let mut stack = [(0_usize, 0.0_f32); 8 * (MAX_OCTREE_DEPTH as usize + 1)];
        stack[0] = (root, self.bound(root, q));
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let (node, bound) = stack[top];
            // `<=`, not `<`: a point at the worst distance may still win the tie on its index.
            if bound > res.worst() {
                continue;
            }
            let n = &self.nodes[node];
            if n.is_leaf() {
                self.leaf(n, q, res);
                continue;
            }
            let children = n.children();
            let mut near = [(0_usize, 0.0_f32); 8];
            let count = children.len();
            for (slot, c) in near.iter_mut().zip(children) {
                *slot = (c, self.bound(c, q));
            }
            // Farthest pushed first, so that the nearest is searched first.
            near[..count].sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
            for &c in &near[..count] {
                if c.1 <= res.worst() {
                    stack[top] = c;
                    top += 1;
                }
            }
        }
    }

    /// Offers the points of leaf `n` to `res`, 32 distances at a time.
    fn leaf(&self, n: &OctreeNode, q: &[f32; 3], res: &mut impl Sink) {
        const BLOCK: usize = 32;
        let mut d2s = [0.0_f32; BLOCK];
        let mut start = n.start as usize;
        while start < n.end as usize {
            let end = (start + BLOCK).min(n.end as usize);
            let [xs, ys, zs] = self.xyz.each_ref().map(|v| &v[start..end]);
            for (((d2, &x), &y), &z) in d2s.iter_mut().zip(xs).zip(ys).zip(zs) {
                *d2 = dist2(&[x, y, z], q);
            }
            res.leaf(&d2s[..end - start], &self.indices[start..end]);
            start = end;
        }
    }

    /// The indices of the points in the axis-aligned box `lo..=hi` in meters, of all segments,
    /// in increasing order. Points on the box faces are inside.
    ///
    /// # Errors
    /// [`Error::Value`] when a corner has a NaN coordinate.
    pub fn in_box(&self, lo: [f32; 3], hi: [f32; 3]) -> Result<Vec<u32>> {
        if lo.iter().chain(&hi).any(|v| v.is_nan()) {
            return Err(Error::Value(format!(
                "box corners must not be NaN, not {lo:?} and {hi:?}"
            )));
        }
        let inside = |p: [f32; 3]| (0..3).all(|d| lo[d] <= p[d] && p[d] <= hi[d]);
        let mut out = Vec::new();
        let mut stack: Vec<usize> = (0..self.segments()).filter_map(|b| self.root(b)).collect();
        while let Some(node) = stack.pop() {
            let n = &self.nodes[node];
            if (0..3).any(|d| n.hi[d] < lo[d] || n.lo[d] > hi[d]) {
                continue;
            }
            let range = n.start as usize..n.end as usize;
            if inside(n.lo) && inside(n.hi) {
                out.extend_from_slice(&self.indices[range]);
            } else if n.is_leaf() {
                out.extend(range.filter_map(|i| {
                    inside([self.xyz[0][i], self.xyz[1][i], self.xyz[2][i]])
                        .then_some(self.indices[i])
                }));
            } else {
                stack.extend(n.children());
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    /// The leaf cells, of all segments, that the ray from `origin` along `direction` crosses
    /// within `max_distance` meters, in the order the ray enters them (ties by node index).
    ///
    /// `direction` need not be unit; distances are in meters along it. Cells are closed, so
    /// a ray along a cell face crosses the cells on both sides. Computed in f64.
    ///
    /// # Errors
    /// [`Error::Value`] when `origin` is not finite, `direction` is zero or not finite, or
    /// `max_distance` is negative or NaN.
    pub fn ray(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        max_distance: f32,
    ) -> Result<Vec<RayHit>> {
        let dir = direction.map(f64::from);
        let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if !origin.iter().all(|v| v.is_finite())
            || !norm.is_finite()
            || norm == 0.0
            || max_distance.is_nan()
            || max_distance < 0.0
        {
            return Err(Error::Value(format!(
                "a ray needs a finite origin, a finite non-zero direction and a non-negative \
                 maximum distance, not {origin:?}, {direction:?} and {max_distance}"
            )));
        }
        let (o, dir) = (origin.map(f64::from), dir.map(|v| v / norm));
        let mut hits = Vec::new();
        let mut stack: Vec<usize> = (0..self.segments()).filter_map(|b| self.root(b)).collect();
        while let Some(node) = stack.pop() {
            let (lo, side) = self.cell_f64(node);
            let Some((t0, t1)) = slab(&o, &dir, &lo, side, f64::from(max_distance)) else {
                continue;
            };
            let n = &self.nodes[node];
            if n.is_leaf() {
                hits.push((t0, t1, node));
            } else {
                stack.extend(n.children());
            }
        }
        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
        Ok(hits
            .into_iter()
            .map(|(t0, t1, node)| RayHit {
                node: index_u32(node),
                t_enter: to_f32(t0),
                t_exit: to_f32(t1),
            })
            .collect())
    }
}

/// The distances at which the ray `o + t dir`, `0 <= t <= t_max`, enters and leaves the
/// closed cube `lo..=lo + side`, `None` when it misses.
fn slab(o: &[f64; 3], dir: &[f64; 3], lo: &[f64; 3], side: f64, t_max: f64) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0_f64, t_max);
    for d in 0..3 {
        let (a, b) = (lo[d], lo[d] + side);
        if dir[d] == 0.0 {
            if o[d] < a || o[d] > b {
                return None;
            }
            continue;
        }
        let (ta, tb) = ((a - o[d]) / dir[d], (b - o[d]) / dir[d]);
        t0 = t0.max(ta.min(tb));
        t1 = t1.min(ta.max(tb));
    }
    (t0 <= t1).then_some((t0, t1))
}

/// The finite points of `range`, Morton-sorted, and their nodes, breadth first.
fn build_segment(
    positions: &[[f32; 3]],
    range: std::ops::Range<usize>,
    leaf_size: usize,
    max_depth: u8,
) -> Segment {
    let mut sorted: Vec<([f32; 3], u32)> = range
        .filter(|&i| positions[i].iter().all(|v| v.is_finite()))
        .map(|i| (positions[i], index_u32(i)))
        .collect();
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for (p, _) in &sorted {
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let origin = lo.map(f64::from);
    let side = (0..3)
        .map(|d| f64::from(hi[d]) - f64::from(lo[d]))
        .fold(0.0, f64::max);
    let cells = f64::from(1_u32 << max_depth);
    let scale = if side > 0.0 { cells / side } else { 0.0 };
    let code = |p: &[f32; 3]| {
        let key = [0, 1, 2].map(|d| cell_of((f64::from(p[d]) - origin[d]) * scale, cells));
        morton(key)
    };
    let mut keyed: Vec<(u64, u32, [f32; 3])> =
        sorted.par_iter().map(|(p, i)| (code(p), *i, *p)).collect();
    keyed.par_sort_unstable_by_key(|&(c, i, _)| (c, i));
    sorted = keyed.iter().map(|&(_, i, p)| (p, i)).collect();
    let codes: Vec<u64> = keyed.iter().map(|&(c, _, _)| c).collect();

    let mut nodes = Vec::new();
    if !sorted.is_empty() {
        nodes.push(OctreeNode {
            lo,
            hi,
            start: 0,
            end: index_u32(sorted.len()),
            first_child: NO_CHILD,
            child_mask: 0,
            depth: 0,
            key: [0; 3],
        });
    }
    let mut next = 0;
    while next < nodes.len() {
        let n = nodes[next];
        let (start, end) = (n.start as usize, n.end as usize);
        if end - start > leaf_size && n.depth < max_depth {
            let shift = 3 * u32::from(max_depth - n.depth - 1);
            nodes[next].first_child = index_u32(nodes.len());
            let mut s = start;
            while s < end {
                let octant = (codes[s] >> shift) & 7;
                let e = s + codes[s..end].partition_point(|&c| (c >> shift) & 7 == octant);
                nodes[next].child_mask |= 1 << octant;
                let mut child = OctreeNode {
                    lo: [f32::INFINITY; 3],
                    hi: [f32::NEG_INFINITY; 3],
                    start: index_u32(s),
                    end: index_u32(e),
                    first_child: NO_CHILD,
                    child_mask: 0,
                    depth: n.depth + 1,
                    key: [0, 1, 2].map(|d| 2 * n.key[d] + u32::from((octant >> d) & 1 == 1)),
                };
                for (p, _) in &sorted[s..e] {
                    for d in 0..3 {
                        child.lo[d] = child.lo[d].min(p[d]);
                        child.hi[d] = child.hi[d].max(p[d]);
                    }
                }
                nodes.push(child);
                s = e;
            }
        }
        next += 1;
    }
    Segment {
        sorted,
        nodes,
        cube: (origin, side),
    }
}

/// The cell of a coordinate `v` in cells from the root's corner, clamped into the root.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to 0..cells, at most 2^21"
)]
fn cell_of(v: f64, cells: f64) -> u32 {
    v.floor().clamp(0.0, cells - 1.0) as u32
}

/// The Morton code of `key`: bit `i` of axis `d` at bit `3 i + d`.
fn morton(key: [u32; 3]) -> u64 {
    let spread = |v: u32| {
        let mut x = u64::from(v) & 0x1f_ffff;
        x = (x | (x << 32)) & 0x1f_0000_0000_ffff;
        x = (x | (x << 16)) & 0x1f_0000_ff00_00ff;
        x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
        x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
        (x | (x << 2)) & 0x1249_2492_4924_9249
    };
    spread(key[0]) | (spread(key[1]) << 1) | (spread(key[2]) << 2)
}

#[expect(clippy::cast_possible_truncation, reason = "f32 is the storage type")]
fn to_f32(v: f64) -> f32 {
    v as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton_interleaves_x_lowest() {
        assert_eq!(morton([1, 0, 0]), 1);
        assert_eq!(morton([0, 1, 0]), 2);
        assert_eq!(morton([0, 0, 1]), 4);
        assert_eq!(morton([2, 0, 0]), 8);
        let max = (1 << MAX_OCTREE_DEPTH) - 1;
        assert_eq!(morton([max, max, max]), (1 << 63) - 1);
    }

    #[test]
    fn slab_enters_and_leaves_a_unit_cube() {
        let hit = slab(&[-1.0, 0.5, 0.5], &[1.0, 0.0, 0.0], &[0.0; 3], 1.0, 10.0);
        assert_eq!(hit, Some((1.0, 2.0)));
        assert_eq!(
            slab(&[-1.0, 1.5, 0.5], &[1.0, 0.0, 0.0], &[0.0; 3], 1.0, 10.0),
            None
        );
        assert_eq!(
            slab(&[-1.0, 0.5, 0.5], &[1.0, 0.0, 0.0], &[0.0; 3], 1.0, 0.5),
            None
        );
    }
}
