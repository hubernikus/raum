//! Tests of `raum::cluster` on known inputs and against brute-force references.
#![cfg(test)]

use raum::PointCloud;
use raum::cluster::{
    Extraction, HdbscanSettings, KMeansInit, MeanShiftSettings, MixtureInit, NOISE, OpticsSettings,
    Selection, dbscan, gaussian_mixture, hdbscan, kmeans, mean_shift, optics,
};
use raum::spatial::dist2;

/// A deterministic generator for test data (splitmix64).
struct Rng(u64);

impl Rng {
    #[expect(
        clippy::cast_precision_loss,
        reason = "53 random bits are exact in f64"
    )]
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as f64 / 2f64.powi(64)
    }

    /// `n` points around `center`, uniform in a cube of side `side`.
    #[expect(clippy::cast_possible_truncation, reason = "f32 test data")]
    fn cube(&mut self, n: usize, center: [f32; 3], side: f64) -> Vec<[f32; 3]> {
        (0..n)
            .map(|_| center.map(|c| (f64::from(c) + side * (self.unit() - 0.5)) as f32))
            .collect()
    }
}

fn cloud(points: &[[f32; 3]]) -> PointCloud {
    PointCloud::new(points.as_flattened().to_vec()).unwrap()
}

/// scikit-learn's DBSCAN by brute force: core points by neighbor count, then its depth-first
/// search from each unlabeled core point in index order.
fn dbscan_reference(points: &[[f32; 3]], eps: f32, min_samples: usize) -> Vec<i32> {
    let n = points.len();
    let nb: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| dist2(&points[i], &points[j]) <= eps * eps)
                .collect()
        })
        .collect();
    let core: Vec<bool> = nb.iter().map(|v| v.len() >= min_samples).collect();
    let mut labels = vec![NOISE; n];
    let mut next = 0;
    for start in 0..n {
        if labels[start] != NOISE || !core[start] {
            continue;
        }
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            if labels[i] == NOISE {
                labels[i] = next;
                if core[i] {
                    stack.extend(nb[i].iter().filter(|&&j| labels[j] == NOISE));
                }
            }
        }
        next += 1;
    }
    labels
}

#[test]
fn dbscan_labels_core_border_and_noise() {
    let s = 1.5;
    let mut pts = vec![[3.0, 0.0, 0.0]];
    pts.extend([
        [3.0, 1.0, 0.0],
        [3.0, -1.0, 0.0],
        [3.0, 0.0, 1.0],
        [3.0, 0.0, -1.0],
        [4.0, 0.0, 0.0],
    ]);
    // Within exactly `eps` of both centers, and of nothing else: a border point of both.
    pts.push([s, 0.0, 0.0]);
    pts.push([10.0, 10.0, 10.0]);
    pts.push([0.0, 0.0, 0.0]);
    pts.extend([
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
    ]);
    pts.push([f32::NAN, 0.0, 0.0]);
    let labels = dbscan(&cloud(&pts), s, 6).unwrap();
    assert_eq!(labels, [0, 0, 0, 0, 0, 0, 0, -1, 1, 1, 1, 1, 1, 1, -1]);
    // Clusters are numbered by their lowest core index, so with the second group first the
    // shared border point joins it.
    let moved: Vec<[f32; 3]> = pts[8..14]
        .iter()
        .chain(&pts[..8])
        .chain(&pts[14..])
        .copied()
        .collect();
    let labels = dbscan(&cloud(&moved), s, 6).unwrap();
    assert_eq!(labels, [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, -1, -1]);
    assert_eq!(labels[..14], dbscan_reference(&moved[..14], s, 6)[..]);
}

#[test]
fn dbscan_matches_the_reference_on_random_clouds() {
    let mut rng = Rng(1);
    for (n, eps, min_samples) in [
        (400, 0.08, 4),
        (600, 0.05, 3),
        (300, 0.2, 10),
        (200, 0.01, 1),
    ] {
        let pts = rng.cube(n, [0.0; 3], 1.0);
        assert_eq!(
            dbscan(&cloud(&pts), eps, min_samples).unwrap(),
            dbscan_reference(&pts, eps, min_samples)
        );
    }
}

#[test]
fn dbscan_edge_cases() {
    assert_eq!(dbscan(&cloud(&[]), 1.0, 1).unwrap(), Vec::<i32>::new());
    assert_eq!(dbscan(&cloud(&[[0.0; 3]]), 1.0, 1).unwrap(), [0]);
    assert_eq!(dbscan(&cloud(&[[0.0; 3]]), 1.0, 2).unwrap(), [-1]);
    // Duplicates are each other's neighbors.
    assert_eq!(dbscan(&cloud(&[[1.0; 3]; 3]), 1e-6, 3).unwrap(), [0, 0, 0]);
    assert!(dbscan(&cloud(&[[0.0; 3]]), 0.0, 1).is_err());
    assert!(dbscan(&cloud(&[[0.0; 3]]), f32::NAN, 1).is_err());
    assert!(dbscan(&cloud(&[[0.0; 3]]), f32::INFINITY, 1).is_err());
    assert!(dbscan(&cloud(&[[0.0; 3]]), 1.0, 0).is_err());
}

#[test]
fn segments_are_clustered_and_numbered_on_their_own() {
    let mut rng = Rng(2);
    let mut a = rng.cube(50, [0.0; 3], 0.2);
    a.extend(rng.cube(50, [5.0, 0.0, 0.0], 0.2));
    let b = rng.cube(40, [9.0; 3], 0.2);
    let all: Vec<[f32; 3]> = a.iter().chain(&b).copied().collect();
    let batch = PointCloud::batched(all.as_flattened().to_vec(), vec![0, 100, 140]).unwrap();
    let labels = dbscan(&batch, 0.5, 5).unwrap();
    let expected: Vec<i32> = [vec![0; 50], vec![1; 50], vec![0; 40]].concat();
    assert_eq!(labels, expected);
    let s = HdbscanSettings {
        min_cluster_size: 10,
        ..HdbscanSettings::default()
    };
    let labels = hdbscan(&batch, &s).unwrap();
    assert_eq!(labels[..100], hdbscan(&cloud(&a), &s).unwrap()[..]);
    assert!(labels[..50].iter().all(|&l| l == labels[0]) && labels[0] >= 0);
    // One group alone is no cluster without allow_single_cluster.
    assert_eq!(labels[100..], [NOISE; 40][..]);
}

#[test]
fn hdbscan_separates_groups_from_an_outlier() {
    let mut rng = Rng(3);
    let mut pts = rng.cube(30, [0.0; 3], 1.0);
    pts.extend(rng.cube(30, [10.0, 0.0, 0.0], 1.0));
    pts.push([50.0, 50.0, 50.0]);
    pts.push([f32::INFINITY, 0.0, 0.0]);
    let labels = hdbscan(&cloud(&pts), &HdbscanSettings::default()).unwrap();
    let (a, b) = (labels[0], labels[30]);
    assert!(a >= 0 && b >= 0 && a != b, "{labels:?}");
    let core = |l: &[i32], x| l.iter().filter(|&&v| v == x).count();
    // Points of a uniform cube may fall out as noise, never into the other group.
    assert!(labels[..30].iter().all(|&l| l == a || l == NOISE));
    assert!(labels[30..60].iter().all(|&l| l == b || l == NOISE));
    assert!(core(&labels, a) > 20 && core(&labels, b) > 20);
    assert_eq!(labels[60..], [NOISE, NOISE]);
}

#[test]
fn hdbscan_single_cluster_and_selection_methods() {
    let mut rng = Rng(4);
    let pts = rng.cube(100, [0.0; 3], 1.0);
    let c = cloud(&pts);
    let mut s = HdbscanSettings {
        min_cluster_size: 60,
        ..HdbscanSettings::default()
    };
    // No two parts of 60 points: only the root, which is not a cluster by default.
    assert!(hdbscan(&c, &s).unwrap().iter().all(|&l| l == NOISE));
    s.allow_single_cluster = true;
    let labels = hdbscan(&c, &s).unwrap();
    assert!(labels.iter().all(|&l| l == 0 || l == NOISE));
    assert!(labels.iter().filter(|&&l| l == 0).count() > 50);
    s.cluster_selection_method = Selection::Leaf;
    s.allow_single_cluster = false;
    assert!(hdbscan(&c, &s).unwrap().iter().all(|&l| l == NOISE));
}

#[test]
fn hdbscan_edge_cases() {
    let s = HdbscanSettings::default();
    assert_eq!(hdbscan(&cloud(&[]), &s).unwrap(), Vec::<i32>::new());
    assert_eq!(hdbscan(&cloud(&[[0.0; 3]; 4]), &s).unwrap(), [-1; 4]);
    // Identical points: every distance is 0, so every density infinite.
    let labels = hdbscan(
        &cloud(&[[1.0; 3]; 20]),
        &HdbscanSettings {
            allow_single_cluster: true,
            ..s
        },
    )
    .unwrap();
    assert_eq!(labels, [0; 20]);
    for bad in [
        HdbscanSettings {
            min_cluster_size: 1,
            ..s
        },
        HdbscanSettings {
            min_samples: Some(0),
            ..s
        },
        HdbscanSettings {
            cluster_selection_epsilon: -1.0,
            ..s
        },
        HdbscanSettings {
            cluster_selection_epsilon: f32::NAN,
            ..s
        },
    ] {
        assert!(hdbscan(&cloud(&[[0.0; 3]]), &bad).is_err());
    }
}

#[test]
fn kmeans_converges_from_given_centers() {
    let pts = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [10.0, 0.0, 0.0],
        [10.0, 0.0, 1.0],
    ];
    let init = KMeansInit::Centers(vec![[0.0; 3], [10.0, 0.0, 0.0]]);
    let r = kmeans(&cloud(&pts), 2, &init, 300, 1e-4).unwrap();
    assert_eq!(r.labels, [0, 0, 1, 1]);
    assert_eq!(r.centers, [[0.0, 0.0, 0.5], [10.0, 0.0, 0.5]]);
    assert!((r.inertia[0] - 1.0).abs() < 1e-12);
    // The second iteration keeps the labels of the first: strict convergence.
    assert_eq!(r.iterations, [2]);
    let r = kmeans(&cloud(&pts), 2, &init, 1, 1e-4).unwrap();
    assert_eq!(r.iterations, [1]);
    for seed in 0..5 {
        let r = kmeans(&cloud(&pts), 2, &KMeansInit::PlusPlus { seed }, 300, 1e-4).unwrap();
        assert!((r.inertia[0] - 1.0).abs() < 1e-12, "seed {seed}");
        assert_eq!(r.labels[0], r.labels[1]);
        assert_ne!(r.labels[1], r.labels[2]);
    }
}

#[test]
fn kmeans_moves_an_empty_cluster_to_the_farthest_point() {
    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [9.0, 0.0, 0.0],
    ];
    // Every point is nearest to the first center, so the second starts empty and takes the
    // point farthest from the first: [9, 0, 0].
    let init = KMeansInit::Centers(vec![[0.0; 3], [100.0, 0.0, 0.0]]);
    let r = kmeans(&cloud(&pts), 2, &init, 300, 0.0).unwrap();
    assert_eq!(r.labels, [0, 0, 0, 1]);
    assert_eq!(r.centers, [[1.0, 0.0, 0.0], [9.0, 0.0, 0.0]]);
}

#[test]
fn kmeans_edge_cases() {
    let pts = [[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let r = kmeans(&cloud(&pts), 1, &KMeansInit::PlusPlus { seed: 0 }, 10, 1e-4).unwrap();
    assert_eq!(r.labels, [0, -1, 0]);
    assert_eq!(r.centers, [[0.5, 0.0, 0.0]]);
    let pp = KMeansInit::PlusPlus { seed: 0 };
    assert!(kmeans(&cloud(&pts), 3, &pp, 10, 1e-4).is_err());
    assert!(kmeans(&cloud(&pts), 0, &pp, 10, 1e-4).is_err());
    assert!(kmeans(&cloud(&pts), 1, &pp, 0, 1e-4).is_err());
    assert!(kmeans(&cloud(&pts), 1, &pp, 10, -1.0).is_err());
    let two = KMeansInit::Centers(vec![[0.0; 3]; 2]);
    assert!(kmeans(&cloud(&pts), 1, &two, 10, 1e-4).is_err());
    let nan = KMeansInit::Centers(vec![[f32::NAN; 3]]);
    assert!(kmeans(&cloud(&pts), 1, &nan, 10, 1e-4).is_err());
    // k equal to the distinct points of a segment: duplicates stay together.
    let dup = [[2.0; 3]; 3];
    let r = kmeans(&cloud(&dup), 2, &pp, 10, 1e-4).unwrap();
    assert!(r.inertia[0].abs() < 1e-12);
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let mut rng = Rng(5);
    let mut pts = Vec::new();
    for c in 0..6_u8 {
        pts.extend(rng.cube(8000, [f32::from(c) * 1.5, 0.0, 0.0], 1.0));
    }
    pts.extend(rng.cube(2000, [4.0, 0.0, 0.0], 12.0));
    let c = cloud(&pts);
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            (
                dbscan(&c, 0.05, 5).unwrap(),
                hdbscan(&c, &HdbscanSettings::default()).unwrap(),
                kmeans(&c, 6, &KMeansInit::PlusPlus { seed: 7 }, 300, 1e-4).unwrap(),
            )
        })
    };
    let one = run(1);
    assert!(one.1.iter().any(|&l| l > 0));
    assert_eq!(run(4), one);
    assert_eq!(run(7), one);
}

fn dist64(a: &[f32; 3], b: &[f32; 3]) -> f64 {
    (0..3)
        .map(|d| (f64::from(a[d]) - f64::from(b[d])).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn round15(x: f64) -> f64 {
    (x * 1e15).round_ties_even() / 1e15
}

/// scikit-learn's `compute_optics_graph` by brute force: ordering and reachability.
fn optics_reference(
    points: &[[f32; 3]],
    min_samples: usize,
    max_eps: f64,
) -> (Vec<usize>, Vec<f64>) {
    let n = points.len();
    let core: Vec<f64> = (0..n)
        .map(|i| {
            let mut d: Vec<f64> = (0..n).map(|j| dist64(&points[i], &points[j])).collect();
            d.sort_by(f64::total_cmp);
            let c = d[min_samples - 1];
            if c > max_eps {
                f64::INFINITY
            } else {
                round15(c)
            }
        })
        .collect();
    let mut reach = vec![f64::INFINITY; n];
    let mut done = vec![false; n];
    let mut ordering = Vec::new();
    for _ in 0..n {
        let p = (0..n)
            .filter(|&i| !done[i])
            .min_by(|&a, &b| reach[a].total_cmp(&reach[b]).then(a.cmp(&b)))
            .unwrap();
        done[p] = true;
        ordering.push(p);
        if core[p].is_finite() {
            for q in (0..n).filter(|&q| !done[q]) {
                let d = dist64(&points[p], &points[q]);
                if d <= max_eps {
                    let r = round15(d.max(core[p]));
                    if r < reach[q] {
                        reach[q] = r;
                    }
                }
            }
        }
    }
    (ordering, reach)
}

#[test]
fn optics_visits_points_as_the_reference() {
    let mut rng = Rng(21);
    let mut pts = rng.cube(150, [0.0, 0.0, 0.0], 1.0);
    pts.extend(rng.cube(150, [3.0, 0.0, 0.0], 0.5));
    pts.extend(rng.cube(40, [1.5, 1.5, 1.5], 8.0));
    for (min_samples, max_eps) in [(5, f32::INFINITY), (10, 0.4), (2, 1.0)] {
        let settings = OpticsSettings {
            min_samples,
            max_eps,
            ..OpticsSettings::default()
        };
        let r = optics(&cloud(&pts), &settings).unwrap();
        let (ordering, reach) = optics_reference(&pts, min_samples, f64::from(max_eps));
        assert_eq!(r.ordering, ordering, "{min_samples} {max_eps}");
        assert_eq!(r.reachability, reach, "{min_samples} {max_eps}");
    }
}

#[test]
fn optics_extracts_clusters() {
    let mut rng = Rng(22);
    let mut pts = rng.cube(100, [0.0, 0.0, 0.0], 0.5);
    pts.extend(rng.cube(100, [5.0, 0.0, 0.0], 0.5));
    pts.push([20.0, 20.0, 20.0]);
    let c = cloud(&pts);
    let xi = optics(&c, &OpticsSettings::default()).unwrap().labels;
    let db = optics(
        &c,
        &OpticsSettings {
            extraction: Extraction::Dbscan { eps: 1.0 },
            ..OpticsSettings::default()
        },
    )
    .unwrap()
    .labels;
    // The first point is visited first, so its group is cluster 0.
    let mut expected = vec![0; 100];
    expected.extend([1; 100]);
    expected.push(NOISE);
    assert_eq!(db, expected);
    // Xi also splits the uniform groups at steep fluctuations, as scikit-learn, but never
    // joins them.
    assert!(
        xi[..100]
            .iter()
            .all(|&l| l == NOISE || !xi[100..].contains(&l))
    );
    assert_eq!(xi[200], NOISE);
}

#[test]
fn optics_edge_cases() {
    let bad = |s: OpticsSettings| optics(&cloud(&[[0.0; 3]; 3]), &s).is_err();
    let d = OpticsSettings::default();
    assert!(bad(OpticsSettings {
        min_samples: 1,
        ..d
    }));
    assert!(bad(OpticsSettings {
        max_eps: f32::NAN,
        ..d
    }));
    assert!(bad(OpticsSettings {
        max_eps: 1.0,
        extraction: Extraction::Dbscan { eps: 2.0 },
        ..d
    }));
    assert!(bad(OpticsSettings {
        extraction: Extraction::Xi {
            xi: 1.5,
            min_cluster_size: None,
            predecessor_correction: true
        },
        ..d
    }));
    let r = optics(&cloud(&[]), &d).unwrap();
    assert!(r.labels.is_empty() && r.ordering.is_empty());
    let r = optics(
        &cloud(&[[0.0; 3], [f32::NAN, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        &d,
    )
    .unwrap();
    assert_eq!(r.labels, [NOISE; 3]);
    assert_eq!(r.ordering, [0, 2, 1]);
    assert!(r.reachability.iter().all(|v| v.is_infinite()));
}

#[test]
fn mean_shift_finds_the_modes() {
    let mut rng = Rng(23);
    let mut pts = rng.cube(200, [0.0, 0.0, 0.0], 0.4);
    pts.extend(rng.cube(100, [3.0, 0.0, 0.0], 0.4));
    pts.push([10.0, 0.0, 0.0]);
    let mean = |r: std::ops::Range<usize>| {
        let n = f64::from(u32::try_from(r.len()).unwrap());
        [0, 1, 2].map(|d| pts[r.clone()].iter().map(|p| f64::from(p[d])).sum::<f64>() / n)
    };
    let c = cloud(&pts);
    for bin_seeding in [false, true] {
        let s = MeanShiftSettings {
            bin_seeding,
            ..MeanShiftSettings::default()
        };
        let r = mean_shift(&c, 1.0, &s).unwrap();
        assert_eq!(r.offsets, [0, 3]);
        for (center, group) in r.centers.iter().zip([mean(0..200), mean(200..300)]) {
            for d in 0..3 {
                assert!(
                    (f64::from(center[d]) - group[d]).abs() < 1e-5,
                    "{center:?} {group:?}"
                );
            }
        }
        assert_eq!(r.centers[2], [10.0, 0.0, 0.0]);
        let mut expected = vec![0; 200];
        expected.extend([1; 100]);
        expected.push(2);
        assert_eq!(r.labels, expected);
    }
    // Without the outlier's mode, the outlier is beyond the bandwidth of every mode.
    let r = mean_shift(&cloud(&pts[..300]), 1.0, &MeanShiftSettings::default()).unwrap();
    assert_eq!(r.centers.len(), 2);
    let mut with_outlier = pts[..300].to_vec();
    with_outlier.push([f32::INFINITY, 0.0, 0.0]);
    let s = MeanShiftSettings {
        cluster_all: false,
        min_bin_freq: 2,
        bin_seeding: true,
        ..MeanShiftSettings::default()
    };
    let mut far = with_outlier.clone();
    far.push([10.0, 0.0, 0.0]);
    let r = mean_shift(&cloud(&far), 1.0, &s).unwrap();
    assert_eq!(r.centers.len(), 2);
    assert_eq!(r.labels[300..], [NOISE, NOISE]);
}

#[test]
fn mean_shift_edge_cases() {
    let d = MeanShiftSettings::default();
    assert!(mean_shift(&cloud(&[[0.0; 3]]), 0.0, &d).is_err());
    assert!(mean_shift(&cloud(&[[0.0; 3]]), f32::INFINITY, &d).is_err());
    assert!(
        mean_shift(
            &cloud(&[[0.0; 3]]),
            1.0,
            &MeanShiftSettings {
                min_bin_freq: 0,
                ..d
            }
        )
        .is_err()
    );
    let r = mean_shift(&cloud(&[]), 1.0, &d).unwrap();
    assert!(r.labels.is_empty() && r.centers.is_empty());
    assert_eq!(r.offsets, [0, 0]);
    let batch = PointCloud::batched(
        vec![0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0],
        vec![0, 1, 3],
    )
    .unwrap();
    let r = mean_shift(&batch, 1.0, &d).unwrap();
    assert_eq!(r.labels, [0, 0, 0]);
    assert_eq!(r.centers, [[0.0; 3], [5.0, 0.0, 0.0]]);
    assert_eq!(r.offsets, [0, 1, 2]);
}

#[test]
fn gaussian_mixture_of_one_component_is_the_sample_gaussian() {
    let mut rng = Rng(24);
    let pts: Vec<[f32; 3]> = rng
        .cube(500, [1.0, 2.0, 3.0], 1.0)
        .into_iter()
        .map(|p| [p[0], p[1] * 0.5 + p[0] * 0.3, p[2] * 0.2])
        .collect();
    let n = f64::from(u32::try_from(pts.len()).unwrap());
    let mean = [0, 1, 2].map(|d| pts.iter().map(|p| f64::from(p[d])).sum::<f64>() / n);
    let cov = [0, 1, 2].map(|a| {
        [0, 1, 2].map(|b| {
            pts.iter()
                .map(|p| (f64::from(p[a]) - mean[a]) * (f64::from(p[b]) - mean[b]))
                .sum::<f64>()
                / n
        })
    });
    let det = cov[0][0] * (cov[1][1] * cov[2][2] - cov[1][2] * cov[2][1])
        - cov[0][1] * (cov[1][0] * cov[2][2] - cov[1][2] * cov[2][0])
        + cov[0][2] * (cov[1][0] * cov[2][1] - cov[1][1] * cov[2][0]);
    let init = MixtureInit::Given {
        weights: vec![1.0],
        means: vec![[0.0; 3]],
        covariances: vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
    };
    let r = gaussian_mixture(&cloud(&pts), 1, &init, 100, 1e-3, 0.0).unwrap();
    assert_eq!(r.labels, vec![0; 500]);
    assert_eq!(r.weights, [1.0]);
    // The first step reaches the maximum likelihood; the next two see no change.
    assert_eq!(r.iterations, [3]);
    for a in 0..3 {
        assert!((f64::from(r.means[0][a]) - mean[a]).abs() < 1e-6);
        for b in 0..3 {
            assert!((f64::from(r.covariances[0][a][b]) - cov[a][b]).abs() < 1e-7);
        }
    }
    // The mean log-likelihood of the sample Gaussian, where the Mahalanobis term averages to 3.
    let expected = -0.5 * (3.0 * (2.0 * std::f64::consts::PI).ln() + det.ln() + 3.0);
    assert!(
        (r.lower_bound[0] - expected).abs() < 1e-9,
        "{} {expected}",
        r.lower_bound[0]
    );
}

#[test]
fn gaussian_mixture_separates_groups() {
    let mut rng = Rng(25);
    let mut pts = rng.cube(300, [0.0, 0.0, 0.0], 1.0);
    pts.extend(rng.cube(100, [5.0, 5.0, 0.0], 1.0));
    let r = gaussian_mixture(
        &cloud(&pts),
        2,
        &MixtureInit::KMeans { seed: 3 },
        100,
        1e-3,
        1e-6,
    )
    .unwrap();
    let first = r.labels[0];
    assert!(r.labels[..300].iter().all(|&l| l == first));
    assert!(r.labels[300..].iter().all(|&l| l == 1 - first));
    let w = r.weights[usize::try_from(first).unwrap()];
    assert!((w - 0.75).abs() < 1e-6, "{w}");
}

#[test]
fn gaussian_mixture_edge_cases() {
    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let c = cloud(&pts);
    let km = MixtureInit::KMeans { seed: 0 };
    assert!(gaussian_mixture(&c, 0, &km, 100, 1e-3, 1e-6).is_err());
    assert!(gaussian_mixture(&c, 1, &km, 0, 1e-3, 1e-6).is_err());
    assert!(gaussian_mixture(&c, 1, &km, 100, f64::NAN, 1e-6).is_err());
    assert!(gaussian_mixture(&c, 1, &km, 100, 1e-3, -1.0).is_err());
    assert!(gaussian_mixture(&c, 5, &km, 100, 1e-3, 1e-6).is_err());
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let given = |weights: Vec<f32>, cov: [[f32; 3]; 3]| MixtureInit::Given {
        weights,
        means: vec![[0.0; 3]; 2],
        covariances: vec![cov; 2],
    };
    assert!(gaussian_mixture(&c, 2, &given(vec![0.5, 0.6], eye), 100, 1e-3, 1e-6).is_err());
    let mut skew = eye;
    skew[0][1] = 0.5;
    assert!(gaussian_mixture(&c, 2, &given(vec![0.5, 0.5], skew), 100, 1e-3, 1e-6).is_err());
    let mut indefinite = eye;
    indefinite[2][2] = -1.0;
    assert!(gaussian_mixture(&c, 2, &given(vec![0.5, 0.5], indefinite), 100, 1e-3, 1e-6).is_err());
    assert!(gaussian_mixture(&c, 2, &given(vec![0.5, 0.5], eye), 100, 1e-3, 1e-6).is_ok());
    // A component of one point collapses without regularization.
    let two = cloud(&[[0.0; 3], [9.0, 9.0, 9.0]]);
    assert!(gaussian_mixture(&two, 2, &km, 100, 1e-3, 0.0).is_err());
    let r = gaussian_mixture(&two, 2, &km, 100, 1e-3, 1e-6).unwrap();
    assert_ne!(r.labels[0], r.labels[1]);
}

#[test]
fn optics_mean_shift_and_mixtures_do_not_depend_on_thread_count() {
    let mut rng = Rng(26);
    let mut pts = Vec::new();
    for c in 0..4_u8 {
        pts.extend(rng.cube(5000, [f32::from(c) * 2.0, 0.0, 0.0], 1.0));
    }
    pts.extend(rng.cube(1000, [4.0, 0.0, 0.0], 12.0));
    let c = cloud(&pts);
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            (
                optics(&c, &OpticsSettings::default()).unwrap(),
                mean_shift(
                    &c,
                    0.8,
                    &MeanShiftSettings {
                        bin_seeding: true,
                        ..MeanShiftSettings::default()
                    },
                )
                .unwrap(),
                gaussian_mixture(&c, 4, &MixtureInit::KMeans { seed: 1 }, 100, 1e-3, 1e-6).unwrap(),
            )
        })
    };
    let one = run(1);
    assert!(one.0.labels.iter().any(|&l| l > 0));
    assert_eq!(run(4), one);
    assert_eq!(run(7), one);
}
