//! Global registration from correspondences: known poses at 0 to 99 % outliers, degenerate
//! and too small sets, invalid input, and the same result at every thread count.
#![cfg(test)]

use raum::nalgebra::{Isometry3, Matrix3, Point3, Translation3, UnitQuaternion, Vector3};
use raum::registration::{Pruning, Ransac, RansacSettings, Robust, RobustSettings, ransac, robust};
use raum::{Error, PointCloud};

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "53 random bits are exact in f64"
    )]
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    #[expect(clippy::cast_possible_truncation, reason = "below n")]
    fn below(&mut self, n: usize) -> u32 {
        (self.next() % n as u64) as u32
    }
}

/// A global pose: 120 degrees about a skew axis and a meter-scale shift.
fn truth() -> Isometry3<f64> {
    Isometry3::from_parts(
        Translation3::new(1.5, -2.0, 0.7),
        UnitQuaternion::from_scaled_axis(
            Vector3::new(0.3, -0.5, 0.8).normalize() * 120_f64.to_radians(),
        ),
    )
}

#[expect(clippy::cast_possible_truncation, reason = "clouds store f32")]
fn cloud(points: &[Point3<f64>]) -> PointCloud {
    PointCloud::new(
        points
            .iter()
            .flat_map(|p| [p.x as f32, p.y as f32, p.z as f32])
            .collect(),
    )
    .unwrap()
}

/// A source cloud of `n` points in a 4 x 3 x 2 m box, the target its image under [`truth`]
/// with 2 mm of uniform noise per axis, and `m` correspondences of which the first
/// `inliers` are true (`(i, i)`) and the rest pair each source point with a target point at
/// least 0.3 m from its true image. Returns the clouds and the correspondences.
fn problem(
    n: usize,
    m: usize,
    inliers: usize,
    seed: u64,
) -> (PointCloud, PointCloud, Vec<[u32; 2]>) {
    let mut rng = Rng(seed);
    let src: Vec<Point3<f64>> = (0..n)
        .map(|_| Point3::new(4.0 * rng.unit(), 3.0 * rng.unit(), 2.0 * rng.unit()))
        .collect();
    let tf = truth();
    let tgt: Vec<Point3<f64>> = src
        .iter()
        .map(|p| tf * p + Vector3::from_fn(|_, _| 0.004 * (rng.unit() - 0.5)))
        .collect();
    let mut corr = Vec::with_capacity(m);
    for k in 0..m {
        let i = u32::try_from(k % n).unwrap();
        if k < inliers {
            corr.push([i, i]);
            continue;
        }
        loop {
            let j = rng.below(n);
            if (tgt[j as usize] - tf * src[i as usize]).norm() >= 0.3 {
                corr.push([i, j]);
                break;
            }
        }
    }
    (cloud(&src), cloud(&tgt), corr)
}

fn errors(pose: &Isometry3<f64>) -> (f64, f64) {
    let d = truth().inverse() * pose;
    (
        d.rotation.angle().to_degrees(),
        (pose.translation.vector - truth().translation.vector).norm(),
    )
}

fn ransac_settings() -> RansacSettings {
    RansacSettings {
        max_correspondence_distance: 0.05,
        edge_length_threshold: Some(0.9),
        distance_threshold: Some(0.05),
        ..RansacSettings::default()
    }
}

fn robust_settings() -> RobustSettings {
    RobustSettings {
        noise_bound: 0.02,
        solver_noise_bound: 0.015,
        ..RobustSettings::default()
    }
}

fn first(m: usize) -> Vec<u32> {
    (0..u32::try_from(m).unwrap()).collect()
}

fn threads<T: Send>(n: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
        .install(f)
}

#[test]
fn ransac_recovers_the_pose_up_to_90_percent_outliers() {
    for (inliers, seed) in [(400, 1), (200, 2), (40, 3)] {
        let (s, t, c) = problem(400, 400, inliers, seed);
        let r = ransac(&s, &t, &c, &ransac_settings()).unwrap();
        let (rot, trans) = errors(&r.pose);
        assert!(r.valid, "{inliers}");
        assert!(rot < 0.5 && trans < 0.02, "{inliers}: {rot} deg {trans} m");
        assert_eq!(r.inliers, first(inliers), "{inliers}");
        assert!(r.fitness > 0.99, "{inliers}: {}", r.fitness);
        assert!(r.inlier_rmse < 0.01, "{inliers}: {}", r.inlier_rmse);
        assert!(
            r.validations <= r.iterations && r.iterations < 100_000,
            "{r:?}"
        );
    }
}

/// The least-squares rigid transform of `pairs` (Kabsch), in f64.
fn kabsch(source: &PointCloud, target: &PointCloud, pairs: &[[u32; 2]]) -> Isometry3<f64> {
    let point = |cloud: &PointCloud, index: u32| {
        let xyz = cloud.positions().as_slice().unwrap();
        let at = index as usize * 3;
        Vector3::new(xyz[at], xyz[at + 1], xyz[at + 2]).cast::<f64>()
    };
    let (from, to): (Vec<_>, Vec<_>) = pairs
        .iter()
        .map(|&[i, j]| (point(source, i), point(target, j)))
        .unzip();
    let count = f64::from(u32::try_from(pairs.len()).unwrap());
    let mean_from = from.iter().sum::<Vector3<f64>>() / count;
    let mean_to = to.iter().sum::<Vector3<f64>>() / count;
    let cross: Matrix3<f64> = from
        .iter()
        .zip(&to)
        .map(|(a, b)| (b - mean_to) * (a - mean_from).transpose())
        .sum();
    let svd = cross.svd(true, true);
    let (u, v_t) = (svd.u.unwrap(), svd.v_t.unwrap());
    let mut flip = Matrix3::identity();
    if (u * v_t).determinant() < 0.0 {
        let k = svd.singular_values.imin();
        flip[(k, k)] = -1.0;
    }
    let rotation = UnitQuaternion::from_matrix(&(u * flip * v_t));
    Isometry3::from_parts(Translation3::from(mean_to - rotation * mean_from), rotation)
}

#[test]
fn ransac_refits_the_winner_on_all_its_inliers() {
    for (inliers, seed) in [(200, 2), (40, 3)] {
        let (source, target, corr) = problem(400, 400, inliers, seed);
        let result = ransac(&source, &target, &corr, &ransac_settings()).unwrap();
        assert_eq!(result.inliers, first(inliers));
        let expected = kabsch(&source, &target, &corr[..inliers]);
        let delta = expected.inverse() * result.pose;
        assert!(
            delta.rotation.angle() < 1e-9 && delta.translation.vector.norm() < 1e-9,
            "{inliers}: {delta:?}"
        );
    }
}

#[test]
fn ransac_stops_early_without_outliers() {
    let (s, t, c) = problem(200, 200, 200, 4);
    let r = ransac(&s, &t, &c, &ransac_settings()).unwrap();
    // Every correspondence is an inlier after the first valid hypothesis: the bound
    // log(1 - confidence) / log(1 - 1) is 0.
    assert_eq!(r.validations, 1);
    assert!(r.iterations < 10, "{}", r.iterations);
}

#[test]
fn ransac_is_the_same_at_every_thread_count_and_follows_the_seed() {
    let (s, t, c) = problem(300, 300, 60, 5);
    let (s, t, c) = (&s, &t, &c);
    let run = |seed| {
        let settings = RansacSettings {
            seed,
            ..ransac_settings()
        };
        move || ransac(s, t, c, &settings).unwrap()
    };
    let one: Ransac = threads(1, run(7));
    for n in [2, 3, 8] {
        assert_eq!(threads(n, run(7)), one, "{n} threads");
    }
    let other = threads(4, run(8));
    assert_ne!(other.iterations, 0);
    assert_eq!(other.inliers, one.inliers);
}

#[test]
fn ransac_without_checkers_and_with_more_samples() {
    let (s, t, c) = problem(300, 300, 150, 6);
    for n in [3, 4, 6] {
        let settings = RansacSettings {
            ransac_n: n,
            edge_length_threshold: None,
            distance_threshold: None,
            ..ransac_settings()
        };
        let r = ransac(&s, &t, &c, &settings).unwrap();
        let (rot, trans) = errors(&r.pose);
        assert!(rot < 0.5 && trans < 0.02, "{n}: {rot} deg {trans} m");
        assert_eq!(r.inliers, first(150), "{n}");
    }
}

#[test]
fn ransac_on_degenerate_and_tiny_sets_is_invalid() {
    let (s, t, c) = problem(50, 50, 50, 7);
    let invalid = |r: &Ransac| {
        assert!(!r.valid);
        assert_eq!(r.pose, Isometry3::identity());
        assert!(r.inliers.is_empty() && r.fitness == 0.0);
    };
    invalid(&ransac(&s, &t, &c[..2], &ransac_settings()).unwrap());
    invalid(&ransac(&s, &t, &[], &ransac_settings()).unwrap());
    let none = RansacSettings {
        max_iterations: 0,
        ..ransac_settings()
    };
    let r = ransac(&s, &t, &c, &none).unwrap();
    invalid(&r);
    assert_eq!(r.iterations, 0);
    // Collinear points: the rotation about their line is undetermined.
    let line: Vec<Point3<f64>> = (0..20)
        .map(|i| Point3::new(0.1 * f64::from(i), 0.0, 0.0))
        .collect();
    let image: Vec<Point3<f64>> = line.iter().map(|p| truth() * p).collect();
    let pairs: Vec<[u32; 2]> = (0..20).map(|i| [i, i]).collect();
    let r = ransac(&cloud(&line), &cloud(&image), &pairs, &ransac_settings()).unwrap();
    invalid(&r);
    assert_eq!(r.validations, 0);
    assert!(r.iterations > 0);
}

#[test]
fn non_finite_points_are_never_sampled_nor_inliers() {
    let (s, t, mut c) = problem(100, 100, 100, 8);
    let mut pos = s.positions().as_slice().unwrap().to_vec();
    pos[0] = f32::NAN;
    let s = PointCloud::new(pos).unwrap();
    c.push([0, 5]);
    let sac = ransac(&s, &t, &c, &ransac_settings()).unwrap();
    assert!(sac.valid);
    assert_eq!(sac.inliers, (1..100).collect::<Vec<u32>>());
    let gnc = robust(&s, &t, &c, &robust_settings()).unwrap();
    assert_eq!(gnc.inliers, (1..100).collect::<Vec<u32>>());
    assert!(!gnc.pruned.contains(&0) && !gnc.pruned.contains(&100));
}

#[test]
fn invalid_input_is_rejected() {
    let (s, t, c) = problem(10, 10, 10, 9);
    let value = |e: Error| assert!(matches!(e, Error::Value(_)), "{e:?}");
    value(ransac(&s, &t, &[[0, 10]], &ransac_settings()).unwrap_err());
    value(robust(&s, &t, &[[10, 0]], &robust_settings()).unwrap_err());
    for bad in [
        RansacSettings {
            ransac_n: 2,
            ..ransac_settings()
        },
        RansacSettings {
            max_correspondence_distance: 0.0,
            ..ransac_settings()
        },
        RansacSettings {
            max_correspondence_distance: f32::NAN,
            ..ransac_settings()
        },
        RansacSettings {
            confidence: 1.5,
            ..ransac_settings()
        },
        RansacSettings {
            confidence: f64::NAN,
            ..ransac_settings()
        },
        RansacSettings {
            edge_length_threshold: Some(1.1),
            ..ransac_settings()
        },
        RansacSettings {
            distance_threshold: Some(-1.0),
            ..ransac_settings()
        },
    ] {
        value(ransac(&s, &t, &c, &bad).unwrap_err());
    }
    for bad in [
        RobustSettings {
            noise_bound: 0.0,
            ..robust_settings()
        },
        RobustSettings {
            solver_noise_bound: f32::INFINITY,
            ..robust_settings()
        },
        RobustSettings {
            gnc_factor: 1.0,
            ..robust_settings()
        },
        RobustSettings {
            cost_threshold: -1.0,
            ..robust_settings()
        },
    ] {
        value(robust(&s, &t, &c, &bad).unwrap_err());
    }
    let batch = PointCloud::from_clouds([&s, &s]).unwrap();
    value(ransac(&batch, &t, &c, &ransac_settings()).unwrap_err());
    value(robust(&s, &batch, &c, &robust_settings()).unwrap_err());
}

#[test]
fn robust_recovers_the_pose_up_to_99_percent_outliers() {
    for (inliers, seed) in [(1000, 10), (500, 11), (100, 12), (10, 13)] {
        let (s, t, c) = problem(1000, 1000, inliers, seed);
        for pruning in [Pruning::MaxCore, Pruning::MaxClique] {
            let settings = RobustSettings {
                pruning,
                ..robust_settings()
            };
            let r = robust(&s, &t, &c, &settings).unwrap();
            let (rot, trans) = errors(&r.pose);
            assert!(r.valid, "{inliers} {pruning:?}");
            assert!(
                rot < 0.5 && trans < 0.02,
                "{inliers} {pruning:?}: {rot} deg {trans} m"
            );
            assert_eq!(r.inliers, first(inliers), "{inliers} {pruning:?}");
            assert!(r.inliers.iter().all(|i| r.pruned.contains(i)));
            assert!(r.rotation_inliers >= inliers.min(r.pruned.len()) / 2);
        }
    }
}

#[test]
fn robust_without_pruning_handles_moderate_outliers() {
    let (s, t, c) = problem(300, 300, 240, 14);
    let settings = RobustSettings {
        pruning: Pruning::None,
        ..robust_settings()
    };
    let r = robust(&s, &t, &c, &settings).unwrap();
    assert_eq!(r.pruned, first(300));
    let (rot, trans) = errors(&r.pose);
    assert!(rot < 0.5 && trans < 0.02, "{rot} deg {trans} m");
    assert_eq!(r.inliers, first(240));
}

#[test]
fn robust_is_the_same_at_every_thread_count() {
    let (s, t, c) = problem(800, 800, 80, 15);
    let run = || robust(&s, &t, &c, &robust_settings()).unwrap();
    let one: Robust = threads(1, run);
    for n in [2, 5, 8] {
        assert_eq!(threads(n, run), one, "{n} threads");
    }
}

#[test]
fn robust_on_degenerate_and_tiny_sets_is_invalid() {
    let (s, t, c) = problem(50, 50, 50, 16);
    for pairs in [&c[..1], &[]] {
        let r = robust(&s, &t, pairs, &robust_settings()).unwrap();
        assert!(!r.valid);
        assert_eq!(r.pose, Isometry3::identity());
    }
    // No two outliers agree: nothing survives the pruning.
    let (s, t, c) = problem(50, 50, 0, 17);
    let far: Vec<_> = c.iter().copied().step_by(10).collect();
    let r = robust(
        &s,
        &t,
        &far,
        &RobustSettings {
            noise_bound: 1e-4,
            ..robust_settings()
        },
    )
    .unwrap();
    assert!(!r.valid && r.pruned.is_empty() && r.inliers.is_empty());
    // Collinear points: the rotation about their line is undetermined.
    let line: Vec<Point3<f64>> = (0..20)
        .map(|i| Point3::new(0.1 * f64::from(i), 0.0, 0.0))
        .collect();
    let image: Vec<Point3<f64>> = line.iter().map(|p| truth() * p).collect();
    let pairs: Vec<[u32; 2]> = (0..20).map(|i| [i, i]).collect();
    let r = robust(&cloud(&line), &cloud(&image), &pairs, &robust_settings()).unwrap();
    assert!(!r.valid);
    assert_eq!(r.pruned, first(20));
    assert_eq!(r.pose, Isometry3::identity());
}
