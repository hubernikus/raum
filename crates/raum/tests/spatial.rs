//! The kd-tree against brute force on random and degenerate clouds.
#![cfg(test)]

use raum::PointCloud;
use raum::spatial::{KdTree, Neighbor, NeighborLists, dist2};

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

fn brute(
    points: &[[f32; 3]],
    range: std::ops::Range<usize>,
    q: [f32; 3],
    k: usize,
    r: f32,
) -> Vec<Neighbor> {
    if q.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let mut all: Vec<_> = range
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

/// Checks knn, radius and hybrid for each query, single and batched, against brute force.
fn check(points: &[[f32; 3]], queries: &[[f32; 3]], ks: &[usize], radii: &[f32]) {
    let tree = KdTree::new(points).unwrap();
    let qcloud = PointCloud::new(queries.as_flattened().to_vec()).unwrap();
    let all = 0..points.len();
    for &k in ks {
        let batch = tree.knn_batch(&qcloud, k).unwrap();
        for (i, &q) in queries.iter().enumerate() {
            let want = brute(points, all.clone(), q, k, f32::INFINITY);
            assert_eq!(tree.knn(q, k), want, "knn k={k} q={q:?}");
            assert_eq!(row(&batch, i), want, "knn_batch k={k} q={q:?}");
        }
    }
    for &r in radii {
        let batch = tree.radius_batch(&qcloud, r).unwrap();
        for (i, &q) in queries.iter().enumerate() {
            let want = brute(points, all.clone(), q, usize::MAX, r);
            assert_eq!(tree.radius(q, r).unwrap(), want, "radius r={r} q={q:?}");
            assert_eq!(row(&batch, i), want, "radius_batch r={r} q={q:?}");
            for &k in ks {
                let want = brute(points, all.clone(), q, k, r);
                assert_eq!(tree.hybrid(q, r, k).unwrap(), want, "hybrid r={r} k={k}");
            }
        }
        for &k in ks {
            let batch = tree.hybrid_batch(&qcloud, r, k).unwrap();
            for (i, &q) in queries.iter().enumerate() {
                assert_eq!(row(&batch, i), brute(points, all.clone(), q, k, r));
            }
        }
    }
}

fn row(lists: &NeighborLists, i: usize) -> Vec<Neighbor> {
    let (idx, d2) = lists.get(i).unwrap();
    idx.iter()
        .zip(d2)
        .map(|(&index, &dist2)| Neighbor { index, dist2 })
        .collect()
}

/// Random queries plus the first points themselves, so that exact hits and ties occur.
fn queries(rng: &mut Rng, points: &[[f32; 3]], scale: f32) -> Vec<[f32; 3]> {
    let mut qs: Vec<_> = (0..40).map(|_| rng.point(scale)).collect();
    qs.extend(points.iter().take(10));
    qs
}

const KS: [usize; 6] = [0, 1, 3, 16, 50, 5000];
const RADII: [f32; 4] = [0.0, 0.05, 0.3, f32::INFINITY];

#[test]
fn random_clouds_match_brute_force() {
    let mut rng = Rng(1);
    for n in [0, 1, 2, 5, 16, 17, 100, 1000, 3000] {
        let pts: Vec<_> = (0..n).map(|_| rng.point(2.0)).collect();
        let qs = queries(&mut rng, &pts, 2.5);
        check(&pts, &qs, &KS, &RADII);
    }
}

#[test]
fn duplicates_and_grids_keep_tie_order() {
    let mut rng = Rng(2);
    // Coarse grid coordinates: many duplicates and many equal distances.
    let pts: Vec<_> = (0..2000)
        .map(|_| rng.point(8.0).map(|v| v.round() * 0.25))
        .collect();
    let qs = queries(&mut rng, &pts, 2.0);
    check(&pts, &qs, &KS, &[0.0, 0.25, 0.5]);
}

#[test]
fn collinear_and_identical_points() {
    let mut rng = Rng(3);
    let line: Vec<_> = (0..500)
        .map(|_| {
            let t = rng.unit();
            [t, 2.0 * t, -t]
        })
        .collect();
    let qs = queries(&mut rng, &line, 2.0);
    check(&line, &qs, &KS, &RADII);
    let same = vec![[0.5, -0.25, 3.0]; 300];
    let qs = queries(&mut rng, &same, 2.0);
    check(&same, &qs, &KS, &RADII);
}

#[test]
fn nan_queries_find_nothing_and_nan_points_are_skipped() {
    let mut rng = Rng(4);
    let mut pts: Vec<_> = (0..200).map(|_| rng.point(1.0)).collect();
    pts[7] = [f32::NAN, 0.0, 0.0];
    pts[50] = [0.0, f32::INFINITY, 0.0];
    let mut qs = queries(&mut rng, &pts, 1.0);
    qs.extend([[f32::NAN; 3], [0.0, 0.0, f32::NEG_INFINITY]]);
    check(&pts, &qs, &KS, &RADII);
    assert_eq!(KdTree::new(&pts).unwrap().len(), 198);
}

#[test]
fn large_coordinates() {
    let mut rng = Rng(5);
    // Far from the origin with millimetre spacing: f32 resolution is the limit here.
    let far: Vec<_> = (0..1000)
        .map(|_| rng.point(1.0).map(|v| v + 1.0e6))
        .collect();
    let qs = queries(&mut rng, &far, 1.0)
        .into_iter()
        .map(|q| q.map(|v| v + 1.0e6))
        .collect::<Vec<_>>();
    check(&far, &qs, &KS, &[0.0, 0.1, 1.0]);
    // Squared distances overflow to infinity; the order still follows the index.
    let huge: Vec<_> = (0..300).map(|_| rng.point(4.0e19)).collect();
    let qs = queries(&mut rng, &huge, 4.0e19);
    check(&huge, &qs, &KS, &[0.0, 1.0e19, f32::INFINITY]);
}

#[test]
fn batch_segments_are_isolated() {
    let mut rng = Rng(6);
    let offsets = vec![0, 300, 300, 301, 1200, 1500];
    let pts: Vec<_> = (0..1500).map(|_| rng.point(1.0)).collect();
    let qoff = vec![0, 100, 140, 141, 141, 900];
    let qs: Vec<_> = (0..900).map(|_| rng.point(1.2)).collect();
    let cloud = PointCloud::batched(pts.as_flattened().to_vec(), offsets.clone()).unwrap();
    let qcloud = PointCloud::batched(qs.as_flattened().to_vec(), qoff.clone()).unwrap();
    let tree = KdTree::from_cloud(&cloud).unwrap();
    assert_eq!(tree.segments(), 5);
    let knn = tree.knn_batch(&qcloud, 8).unwrap();
    let radius = tree.radius_batch(&qcloud, 0.2).unwrap();
    let hybrid = tree.hybrid_batch(&qcloud, 0.2, 4).unwrap();
    for b in 0..5 {
        for (i, &q) in qs.iter().enumerate().take(qoff[b + 1]).skip(qoff[b]) {
            let seg = offsets[b]..offsets[b + 1];
            assert_eq!(row(&knn, i), brute(&pts, seg.clone(), q, 8, f32::INFINITY));
            assert_eq!(
                row(&radius, i),
                brute(&pts, seg.clone(), q, usize::MAX, 0.2)
            );
            assert_eq!(row(&hybrid, i), brute(&pts, seg, q, 4, 0.2));
        }
    }
    // Single queries see every segment.
    assert_eq!(
        tree.knn(qs[0], 8),
        brute(&pts, 0..1500, qs[0], 8, f32::INFINITY)
    );
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let mut rng = Rng(7);
    let pts: Vec<_> = (0..20_000)
        .map(|_| rng.point(1.0).map(|v| (v * 64.0).round()))
        .collect();
    let qs: Vec<_> = (0..5000).map(|_| rng.point(64.0)).collect();
    let tree = KdTree::new(&pts).unwrap();
    let qcloud = PointCloud::new(qs.as_flattened().to_vec()).unwrap();
    let many = tree.knn_batch(&qcloud, 10).unwrap();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| tree.knn_batch(&qcloud, 10).unwrap());
    assert_eq!(many, one);
    assert_eq!(many.offsets.last(), Some(&50_000));
}

#[test]
fn clouds_large_enough_for_a_parallel_build_match_brute_force() {
    let mut rng = Rng(8);
    // Grid points (ties) and exact copies of earlier points (duplicates), over the size above
    // which subtrees build in parallel.
    let mut pts: Vec<_> = (0..30_000)
        .map(|_| rng.point(4.0).map(|v| (v * 8.0).round() / 8.0))
        .collect();
    for i in 0..10_000 {
        pts.push(pts[i * 3]);
    }
    let qs = queries(&mut rng, &pts, 4.0);
    check(&pts, &qs, &[1, 7, 40], &[0.0, 0.125, 0.3]);
}

#[test]
fn parallel_build_in_a_later_segment_matches_brute_force_and_one_thread() {
    let mut rng = Rng(9);
    // Odd sizes, an empty segment, and a segment that starts after others and splits in
    // parallel twice (at least 2 * 32768 points), so node slots and point starts are offset.
    let offsets = vec![0, 33, 33, 33 + 70_001, 33 + 70_001 + 65];
    let pts: Vec<_> = (0..offsets[4])
        .map(|_| rng.point(2.0).map(|v| (v * 16.0).round() / 16.0))
        .collect();
    let cloud = PointCloud::batched(pts.as_flattened().to_vec(), offsets.clone()).unwrap();
    let tree = KdTree::from_cloud(&cloud).unwrap();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| KdTree::from_cloud(&cloud).unwrap());
    assert_eq!(format!("{tree:?}"), format!("{one:?}"));
    let qoff = vec![0, 20, 25, 85, 105];
    let qs: Vec<_> = (0..qoff[4]).map(|_| rng.point(2.2)).collect();
    let qcloud = PointCloud::batched(qs.as_flattened().to_vec(), qoff.clone()).unwrap();
    let knn = tree.knn_batch(&qcloud, 12).unwrap();
    let hybrid = tree.hybrid_batch(&qcloud, 0.125, 5).unwrap();
    for b in 0..4 {
        for (i, &q) in qs.iter().enumerate().take(qoff[b + 1]).skip(qoff[b]) {
            let seg = offsets[b]..offsets[b + 1];
            assert_eq!(row(&knn, i), brute(&pts, seg.clone(), q, 12, f32::INFINITY));
            assert_eq!(row(&hybrid, i), brute(&pts, seg, q, 5, 0.125));
        }
    }
}
