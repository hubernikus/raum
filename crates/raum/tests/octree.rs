//! The octree against brute force and the kd-tree, its layout, box and ray queries.
#![cfg(test)]

use raum::PointCloud;
use raum::spatial::{KdTree, MAX_OCTREE_DEPTH, Neighbor, NeighborLists, Octree, dist2};
use raum::{Error, Result};

/// splitmix64, so that the tests need no random-number dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    #[expect(
        clippy::cast_precision_loss,
        reason = "24 random bits are exact in f32"
    )]
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u64 << 24) as f32
    }

    fn point(&mut self, scale: f32) -> [f32; 3] {
        [0; 3].map(|_| (self.unit() - 0.5) * scale)
    }
}

fn brute(points: &[[f32; 3]], q: [f32; 3], k: usize, r: f32) -> Vec<Neighbor> {
    if q.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let mut all: Vec<_> = (0..points.len())
        .filter(|&i| points[i].iter().all(|v| v.is_finite()))
        .map(|i| Neighbor {
            index: u32::try_from(i).unwrap(),
            dist2: dist2(&points[i], &q),
        })
        .filter(|n| n.dist2 <= r * r)
        .collect();
    all.sort_by(|a, b| a.dist2.total_cmp(&b.dist2).then(a.index.cmp(&b.index)));
    all.truncate(k);
    all
}

fn row(lists: &NeighborLists, i: usize) -> Vec<Neighbor> {
    let (idx, d2) = lists.get(i).unwrap();
    idx.iter()
        .zip(d2)
        .map(|(&index, &dist2)| Neighbor { index, dist2 })
        .collect()
}

/// Checks the layout, then knn, radius and hybrid, single and batched, against brute force
/// and the kd-tree, for several leaf sizes and depths.
fn check(points: &[[f32; 3]], queries: &[[f32; 3]], radii: &[f32]) {
    let kd = KdTree::new(points).unwrap();
    let qcloud = PointCloud::new(queries.as_flattened().to_vec()).unwrap();
    for (leaf_size, depth) in [(1, MAX_OCTREE_DEPTH), (8, 4), (32, 16), (1000, 0)] {
        let tree = Octree::new(points, leaf_size, depth).unwrap();
        check_layout(&tree, points);
        for k in [0, 1, 3, 16, 5000] {
            let batch = tree.knn_batch(&qcloud, k).unwrap();
            assert_eq!(batch, kd.knn_batch(&qcloud, k).unwrap());
            for (i, &q) in queries.iter().enumerate() {
                let want = brute(points, q, k, f32::INFINITY);
                assert_eq!(tree.knn(q, k), want, "knn k={k} q={q:?}");
                assert_eq!(row(&batch, i), want);
            }
        }
        for &r in radii {
            let batch = tree.radius_batch(&qcloud, r).unwrap();
            assert_eq!(batch, kd.radius_batch(&qcloud, r).unwrap());
            assert_eq!(
                tree.hybrid_batch(&qcloud, r, 5).unwrap(),
                kd.hybrid_batch(&qcloud, r, 5).unwrap()
            );
            for (i, &q) in queries.iter().enumerate() {
                let want = brute(points, q, usize::MAX, r);
                assert_eq!(tree.radius(q, r).unwrap(), want, "radius r={r} q={q:?}");
                assert_eq!(row(&batch, i), want);
                assert_eq!(tree.hybrid(q, r, 5).unwrap(), brute(points, q, 5, r));
            }
        }
    }
}

/// Every node's points lie in its box and its cell, children partition their parent's
/// points in octant order, leaves respect the leaf size or the depth limit.
fn check_layout(tree: &Octree, points: &[[f32; 3]]) {
    let finite = points
        .iter()
        .filter(|p| p.iter().all(|v| v.is_finite()))
        .count();
    assert_eq!(tree.len(), finite);
    let mut sorted = tree.indices().to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), finite);
    for (i, n) in tree.nodes().iter().enumerate() {
        assert!(n.start < n.end, "empty node {i}");
        let (lo, side) = tree.cell(i);
        for &p in tree.points(i) {
            let p = points[p as usize];
            for d in 0..3 {
                assert!(n.lo[d] <= p[d] && p[d] <= n.hi[d]);
                // The cell holds the point up to the rounding of its corner.
                let tol = 1e-5 * (1.0 + lo[d].abs() + side);
                assert!(
                    lo[d] - tol <= p[d] && p[d] <= lo[d] + side + tol,
                    "{p:?} {lo:?} {side}"
                );
            }
        }
        if n.is_leaf() {
            assert!(
                n.end - n.start <= u32::try_from(tree.leaf_size()).unwrap()
                    || n.depth == tree.max_depth()
            );
            continue;
        }
        let mut at = n.start;
        let mut octant = 0;
        for c in n.children() {
            let ch = &tree.nodes()[c];
            assert_eq!(ch.start, at);
            assert_eq!(ch.depth, n.depth + 1);
            let o = (0..3).map(|d| (ch.key[d] & 1) << d).sum::<u32>();
            assert!(o >= octant && n.child_mask & (1 << o) != 0);
            assert_eq!(ch.key.map(|k| k / 2), n.key);
            (at, octant) = (ch.end, o + 1);
        }
        assert_eq!(at, n.end);
        assert_eq!(n.children().len(), n.child_mask.count_ones() as usize);
    }
}

fn queries(rng: &mut Rng, points: &[[f32; 3]], scale: f32) -> Vec<[f32; 3]> {
    let mut qs: Vec<_> = (0..30).map(|_| rng.point(scale)).collect();
    qs.extend(points.iter().take(10));
    qs.push([f32::NAN, 0.0, 0.0]);
    qs
}

#[test]
fn random_clouds_match_brute_force_and_the_kd_tree() {
    let mut rng = Rng(1);
    for n in [0, 1, 2, 9, 100, 2000] {
        let pts: Vec<_> = (0..n).map(|_| rng.point(2.0)).collect();
        let qs = queries(&mut rng, &pts, 2.5);
        check(&pts, &qs, &[0.0, 0.05, 0.3, f32::INFINITY]);
    }
}

#[test]
fn grids_duplicates_and_degenerate_clouds_keep_tie_order() {
    let mut rng = Rng(2);
    let grid: Vec<_> = (0..2000)
        .map(|_| rng.point(8.0).map(|v| v.round() * 0.25))
        .collect();
    let qs = queries(&mut rng, &grid, 2.0);
    check(&grid, &qs, &[0.0, 0.25, 0.5]);
    // All points equal: one cell at every depth, so one leaf at the depth limit.
    let same = vec![[1.0, 2.0, 3.0]; 50];
    check(&same, &[[1.0, 2.0, 3.0], [0.0; 3]], &[0.0, 1.0]);
    let tree = Octree::new(&same, 4, 6).unwrap();
    assert_eq!(tree.leaves().count(), 1);
    assert_eq!(tree.nodes().len(), 7);
    // Collinear points and points far from the origin.
    let line: Vec<_> = (0..300)
        .map(|i| [f32::from(u16::try_from(i).unwrap()) * 0.01, 0.0, 0.0])
        .collect();
    check(&line, &[[0.5, 0.1, 0.0], [3.0, 0.0, 0.0]], &[0.02, 0.5]);
    let far: Vec<_> = (0..500)
        .map(|_| rng.point(1.0).map(|v| v + 1.0e5))
        .collect();
    check(&far, &[[1.0e5, 1.0e5, 1.0e5]], &[0.1]);
}

#[test]
fn non_finite_points_are_skipped() {
    let mut pts = vec![
        [0.0, 0.0, 0.0],
        [f32::NAN, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [f32::INFINITY, 1.0, 1.0],
    ];
    pts.extend((0..20).map(|i| [0.1 * f32::from(u8::try_from(i).unwrap()), 1.0, 0.0]));
    check(
        &pts,
        &[[0.0; 3], [0.5, 0.5, 0.0]],
        &[0.0, 1.0, f32::INFINITY],
    );
    let tree = Octree::new(&pts, 2, 8).unwrap();
    assert!(!tree.indices().contains(&1) && !tree.indices().contains(&3));
    let empty = Octree::new(&[], 4, 8).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.root(0), None);
    assert_eq!(empty.knn([0.0; 3], 3), []);
    assert_eq!(empty.ray([0.0; 3], [1.0, 0.0, 0.0], 1.0).unwrap(), []);
}

#[test]
fn settings_and_query_arguments_are_checked() {
    let pts = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    let value = |r: Result<Octree>| matches!(r, Err(Error::Value(_)));
    assert!(value(Octree::new(&pts, 0, 8)));
    assert!(value(Octree::new(&pts, 1, MAX_OCTREE_DEPTH + 1)));
    let tree = Octree::new(&pts, 1, 8).unwrap();
    assert!(tree.radius([0.0; 3], -1.0).is_err());
    assert!(tree.in_box([f32::NAN, 0.0, 0.0], [1.0; 3]).is_err());
    for (o, d, t) in [
        ([f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0),
        ([0.0; 3], [0.0; 3], 1.0),
        ([0.0; 3], [f32::INFINITY, 0.0, 0.0], 1.0),
        ([0.0; 3], [1.0, 0.0, 0.0], -1.0),
        ([0.0; 3], [1.0, 0.0, 0.0], f32::NAN),
    ] {
        assert!(matches!(tree.ray(o, d, t), Err(Error::Value(_))));
    }
}

#[test]
fn box_query_matches_brute_force() {
    let mut rng = Rng(4);
    let mut pts: Vec<_> = (0..3000)
        .map(|_| rng.point(2.0).map(|v| (v * 16.0).round() / 16.0))
        .collect();
    pts[7] = [f32::NAN, 0.0, 0.0];
    let tree = Octree::new(&pts, 8, 10).unwrap();
    for _ in 0..50 {
        let (a, b) = (
            rng.point(2.4).map(|v| (v * 8.0).round() / 8.0),
            rng.point(2.4).map(|v| (v * 8.0).round() / 8.0),
        );
        let (lo, hi) = (
            [0, 1, 2].map(|d| a[d].min(b[d])),
            [0, 1, 2].map(|d| a[d].max(b[d])),
        );
        let want: Vec<u32> = (0..pts.len())
            .filter(|&i| (0..3).all(|d| lo[d] <= pts[i][d] && pts[i][d] <= hi[d]))
            .map(|i| u32::try_from(i).unwrap())
            .collect();
        assert_eq!(tree.in_box(lo, hi).unwrap(), want);
    }
    assert_eq!(tree.in_box([1.0; 3], [0.0; 3]).unwrap(), []);
    assert_eq!(
        tree.in_box([f32::NEG_INFINITY; 3], [f32::INFINITY; 3])
            .unwrap()
            .len(),
        2999
    );
}

#[test]
fn hand_computed_tree_and_ray() {
    // Unit cube corners: the root cube is [0, 1]^3, each corner its own octant at depth 1.
    let pts: Vec<[f32; 3]> = (0..8_u8)
        .map(|o| [0, 1, 2].map(|d| f32::from((o >> d) & 1)))
        .collect();
    let tree = Octree::new(&pts, 1, 3).unwrap();
    assert_eq!(tree.nodes().len(), 9);
    let root = &tree.nodes()[0];
    assert_eq!((root.child_mask, root.first_child), (0xff, 1));
    for (o, p) in pts.iter().enumerate() {
        let leaf = &tree.nodes()[1 + o];
        assert_eq!(tree.points(1 + o), [u32::try_from(o).unwrap()]);
        assert_eq!(tree.cell(1 + o), (p.map(|v| v * 0.5), 0.5));
        assert!(leaf.is_leaf());
    }
    assert_eq!(
        tree.leaves().collect::<Vec<_>>(),
        (1..9).collect::<Vec<_>>()
    );
    // Along y = z = 0.25 from x = -1: cells of octant 0 (x in [0, 0.5]) then 1.
    let hits = tree.ray([-1.0, 0.25, 0.25], [2.0, 0.0, 0.0], 10.0).unwrap();
    let got: Vec<_> = hits.iter().map(|h| (h.node, h.t_enter, h.t_exit)).collect();
    assert_eq!(got, [(1, 1.0, 1.5), (2, 1.5, 2.0)]);
    // A diagonal through the cube's center crosses cell 0, then the seven others, which it
    // enters at the center, at the same distance, so by node index.
    let hits = tree.ray([-1.0; 3], [1.0; 3], 10.0).unwrap();
    let nodes: Vec<_> = hits.iter().map(|h| h.node).collect();
    assert_eq!(nodes, [1, 2, 3, 4, 5, 6, 7, 8]);
    assert!((hits[0].t_enter - 3_f32.sqrt()).abs() < 1e-6);
    assert!((hits[7].t_exit - 2.0 * 3_f32.sqrt()).abs() < 1e-6);
    // Stops at the maximum distance; misses outside.
    assert_eq!(
        tree.ray([-1.0, 0.25, 0.25], [1.0, 0.0, 0.0], 1.2)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        tree.ray([-1.0, 2.0, 0.25], [1.0, 0.0, 0.0], 10.0).unwrap(),
        []
    );
}

#[test]
fn batches_have_one_root_each_and_search_within_their_segment() {
    let mut rng = Rng(5);
    let a: Vec<_> = (0..500).map(|_| rng.point(1.0)).collect();
    let b: Vec<_> = (0..700).map(|_| rng.point(1.0)).collect();
    let all = [a.as_flattened(), b.as_flattened()].concat();
    let cloud = PointCloud::batched(all.clone(), vec![0, 500, 500, 1200]).unwrap();
    let tree = Octree::from_cloud(&cloud, 16, 12).unwrap();
    assert_eq!(tree.segments(), 3);
    assert_eq!(tree.root(0), Some(0));
    assert_eq!(tree.root(1), None);
    assert!(tree.root(2).is_some());
    let kd = KdTree::from_cloud(&cloud).unwrap();
    let qs = PointCloud::batched(all, vec![0, 500, 500, 1200]).unwrap();
    assert_eq!(
        tree.knn_batch(&qs, 4).unwrap(),
        kd.knn_batch(&qs, 4).unwrap()
    );
    assert_eq!(
        tree.radius_batch(&qs, 0.1).unwrap(),
        kd.radius_batch(&qs, 0.1).unwrap()
    );
    let one = PointCloud::new(vec![0.0; 3]).unwrap();
    assert!(matches!(tree.knn_batch(&one, 1), Err(Error::Offsets(_))));
    // The second segment's indices continue the first's.
    let root = tree.root(2).unwrap();
    assert!(tree.points(root).iter().all(|&i| (500..1200).contains(&i)));
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let mut rng = Rng(6);
    let pts: Vec<_> = (0..60_000).map(|_| rng.point(3.0)).collect();
    let cloud = PointCloud::batched(pts.as_flattened().to_vec(), vec![0, 20_000, 60_000]).unwrap();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let tree = Octree::from_cloud(&cloud, 16, 16).unwrap();
                let knn = tree.knn_batch(&cloud, 8).unwrap();
                (tree.nodes().to_vec(), tree.indices().to_vec(), knn)
            })
    };
    let one = run(1);
    assert_eq!(run(4), one);
    assert_eq!(run(7), one);
}

#[test]
fn rays_from_inside_along_faces_and_cut_by_the_maximum_distance() {
    let pts: Vec<[f32; 3]> = (0..8_u8)
        .map(|o| [0, 1, 2].map(|d| f32::from((o >> d) & 1)))
        .collect();
    let tree = Octree::new(&pts, 1, 3).unwrap();
    let hits = |o, d, t| -> Vec<(u32, f32, f32)> {
        let found = tree.ray(o, d, t).unwrap();
        found
            .iter()
            .map(|h| (h.node, h.t_enter, h.t_exit))
            .collect()
    };
    // From inside octant 0: entered at 0.
    assert_eq!(
        hits([0.25; 3], [1.0, 0.0, 0.0], 10.0),
        [(1, 0.0, 0.25), (2, 0.25, 0.75)]
    );
    // Along the face y = 0.5: the closed cells on both sides, ties by node.
    assert_eq!(
        hits([-1.0, 0.5, 0.25], [1.0, 0.0, 0.0], 10.0),
        [(1, 1.0, 1.5), (3, 1.0, 1.5), (2, 1.5, 2.0), (4, 1.5, 2.0)]
    );
    // The maximum distance cuts the exit; a ray pointing away finds nothing.
    assert_eq!(
        hits([-1.0, 0.25, 0.25], [1.0, 0.0, 0.0], 1.2),
        [(1, 1.0, 1.2)]
    );
    assert_eq!(hits([-1.0, 0.25, 0.25], [-1.0, 0.0, 0.0], 10.0), []);
}

#[test]
fn points_on_the_upper_bound_fall_in_the_last_cell_at_full_depth() {
    let pts = [[0.0; 3], [1.0; 3], [1.0; 3]];
    let tree = Octree::new(&pts, 1, MAX_OCTREE_DEPTH).unwrap();
    let last = (1_u32 << MAX_OCTREE_DEPTH) - 1;
    let leaf = tree.leaves().find(|&l| tree.points(l) == [1, 2]).unwrap();
    let n = &tree.nodes()[leaf];
    assert_eq!((n.depth, n.key), (MAX_OCTREE_DEPTH, [last; 3]));
    let side = 0.5_f32.powi(i32::from(MAX_OCTREE_DEPTH));
    assert_eq!(tree.cell(leaf), ([1.0 - side; 3], side));
}
