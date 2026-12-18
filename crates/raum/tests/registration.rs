//! Registration on synthetic clouds with known transforms, robust kernels against outliers,
//! degenerate geometry, batches, thread counts, clouds far from the origin, and parity with
//! `small_gicp` and `Open3D` fixtures.
#![cfg(test)]

use raum::features::{Regularization, Search, estimate_covariances, estimate_normals};
use raum::nalgebra::{
    Isometry3, Matrix4, Matrix6, Point3, Rotation3, Translation3, UnitQuaternion, Vector3,
};
use raum::registration::{
    IcpTarget, Kernel, Method, Optimizer, Registration, Settings, VoxelNeighbors, evaluate, icp,
    icp_to, preprocess,
};
use raum::{Error, PointCloud, Transform};

/// splitmix64, as `registration_fixtures.py`.
struct Rng(u64);

impl Rng {
    /// Uniform in [0, 1) from the top 53 bits.
    #[expect(
        clippy::cast_precision_loss,
        reason = "53 random bits are exact in f64"
    )]
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// Standard normal by Box-Muller.
    fn normal(&mut self) -> f64 {
        let (u, v) = (1.0 - self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// `n` points on the surface of a box with half extents `half`, uniform by area.
fn box_points(rng: &mut Rng, n: usize, half: [f64; 3]) -> Vec<[f64; 3]> {
    let areas = [half[1] * half[2], half[0] * half[2], half[0] * half[1]];
    let total: f64 = areas.iter().sum();
    (0..n)
        .map(|_| {
            let pick = rng.unit() * total;
            let axis = if pick < areas[0] {
                0
            } else if pick < areas[0] + areas[1] {
                1
            } else {
                2
            };
            let mut p = [0.0; 3];
            for (d, v) in p.iter_mut().enumerate() {
                *v = (2.0 * rng.unit() - 1.0) * half[d];
            }
            p[axis] = if rng.unit() < 0.5 {
                -half[axis]
            } else {
                half[axis]
            };
            p
        })
        .collect()
}

/// `n` points on a sphere of radius 1 with bumps that break its rotational symmetry.
fn bumpy_sphere(rng: &mut Rng, n: usize) -> Vec<[f64; 3]> {
    (0..n)
        .map(|_| {
            let z = 2.0 * rng.unit() - 1.0;
            let phi = std::f64::consts::TAU * rng.unit();
            let s = (1.0 - z * z).sqrt();
            let r = 1.0 + 0.15 * (3.0 * phi).sin() * (2.0 * z).cos() + 0.1 * z;
            [r * s * phi.cos(), r * s * phi.sin(), r * z]
        })
        .collect()
}

#[expect(clippy::cast_possible_truncation, reason = "clouds store f32")]
fn cloud(points: &[[f64; 3]], tf: &Isometry3<f64>, noise: f64, rng: &mut Rng) -> PointCloud {
    let data = points
        .iter()
        .flat_map(|p| {
            let q = tf * Point3::from(*p);
            let jitter = [rng.normal(), rng.normal(), rng.normal()];
            [0, 1, 2].map(|d| (q[d] + noise * jitter[d]) as f32)
        })
        .collect();
    PointCloud::new(data).unwrap()
}

fn with_features(mut c: PointCloud) -> PointCloud {
    estimate_normals(&mut c, Search::Knn(10)).unwrap();
    estimate_covariances(
        &mut c,
        Search::Knn(10),
        Some(Regularization::Plane { epsilon: 1e-3 }),
    )
    .unwrap();
    c
}

fn truth() -> Isometry3<f64> {
    Isometry3::from_parts(
        Translation3::new(0.08, -0.05, 0.1),
        UnitQuaternion::from_scaled_axis(
            Vector3::new(0.3, -0.2, 0.5).normalize() * 10_f64.to_radians(),
        ),
    )
}

/// Rotation error in degrees and translation error in metres at the origin.
fn errors(r: &Registration, expected: &Isometry3<f64>) -> (f64, f64) {
    errors_at(r, expected, &Point3::origin())
}

/// Rotation error in degrees and translation error in metres at `centre`: far from the
/// origin, the translation of a transform also holds the rotation error times the distance.
fn errors_at(r: &Registration, expected: &Isometry3<f64>, centre: &Point3<f64>) -> (f64, f64) {
    let d = expected.inverse() * r.pose;
    (
        d.rotation.angle().to_degrees(),
        (r.pose * centre - expected * centre).norm(),
    )
}

fn methods() -> Vec<(Method, Optimizer)> {
    let vgicp = |neighbors| Method::Vgicp {
        voxel_size: 0.15,
        neighbors,
    };
    vec![
        (Method::PointToPoint, Optimizer::GAUSS_NEWTON),
        (Method::PointToPoint, Optimizer::LEVENBERG_MARQUARDT),
        (Method::PointToPoint, Optimizer::ClosedForm),
        (Method::PointToPlane, Optimizer::GAUSS_NEWTON),
        (Method::Gicp, Optimizer::GAUSS_NEWTON),
        (Method::Gicp, Optimizer::LEVENBERG_MARQUARDT),
        (vgicp(VoxelNeighbors::Center), Optimizer::GAUSS_NEWTON),
        (vgicp(VoxelNeighbors::Faces), Optimizer::LEVENBERG_MARQUARDT),
        (vgicp(VoxelNeighbors::Cube), Optimizer::GAUSS_NEWTON),
    ]
}

fn settings(method: Method, optimizer: Optimizer) -> Settings {
    Settings {
        method,
        optimizer,
        max_correspondence_distance: 0.5,
        max_iterations: 100,
        rotation_eps: 1e-6,
        translation_eps: 1e-6,
        ..Settings::default()
    }
}

fn run(source: &PointCloud, target: &PointCloud, s: &Settings) -> Registration {
    icp(source, target, &[Transform::identity()], s)
        .unwrap()
        .remove(0)
}

/// Every method recovers the transform of a noise-free copy almost exactly, except VGICP,
/// whose voxel means are not the target points.
#[test]
fn every_method_recovers_known_transforms() {
    for (name, points) in [
        ("box", box_points(&mut Rng(1), 3000, [1.0, 0.7, 0.4])),
        ("sphere", bumpy_sphere(&mut Rng(2), 3000)),
    ] {
        let mut rng = Rng(3);
        let source = with_features(cloud(&points, &Isometry3::identity(), 0.0, &mut rng));
        let target = with_features(cloud(&points, &truth(), 0.0, &mut rng));
        for (method, optimizer) in methods() {
            let r = run(&source, &target, &settings(method, optimizer));
            let (rot, trans) = errors(&r, &truth());
            let vgicp = matches!(method, Method::Vgicp { .. });
            let (rot_tol, trans_tol) = if vgicp { (0.5, 0.01) } else { (1e-3, 1e-5) };
            assert!(
                r.converged && rot < rot_tol && trans < trans_tol,
                "{name} {method:?} {optimizer:?}: {rot}° {trans} m after {} steps",
                r.iterations
            );
            // VGICP ends a little off, so points next to an empty voxel lose their match.
            assert!(
                r.inliers >= if vgicp { 2950 } else { 3000 },
                "{name} {method:?}"
            );
            if !vgicp {
                assert!(r.inlier_rmse < 1e-5, "{name} {method:?}: {}", r.inlier_rmse);
            }
            assert!(r.transform.translation.vector.iter().all(|v| v.is_finite()));
        }
    }
}

/// Independent samplings with 2 mm noise: plane-based methods stay within a fraction of the
/// point spacing, point-to-point within its bias.
#[test]
fn noisy_scans_register_within_tolerance() {
    let half = [1.0, 0.7, 0.4];
    let source = with_features(cloud(
        &box_points(&mut Rng(10), 4000, half),
        &Isometry3::identity(),
        0.002,
        &mut Rng(11),
    ));
    let target = with_features(cloud(
        &box_points(&mut Rng(12), 4000, half),
        &truth(),
        0.002,
        &mut Rng(13),
    ));
    for (method, optimizer) in methods() {
        let r = run(&source, &target, &settings(method, optimizer));
        let (rot, trans) = errors(&r, &truth());
        let (rot_tol, trans_tol) = match method {
            Method::PointToPoint => (0.5, 0.01),
            _ => (0.15, 0.004),
        };
        assert!(
            rot < rot_tol && trans < trans_tol,
            "{method:?} {optimizer:?}: {rot}° {trans} m"
        );
    }
}

/// 20 % of the source is clutter 0.1 to 0.3 m off the surface, which pulls least squares away:
/// every kernel lands closer to the truth than plain least squares, the redescending ones
/// within a tight tolerance.
#[test]
fn robust_kernels_reject_outliers() {
    let small = Isometry3::from_parts(
        Translation3::new(0.02, -0.01, 0.015),
        UnitQuaternion::from_scaled_axis(
            Vector3::new(0.3, -0.2, 0.5).normalize() * 3_f64.to_radians(),
        ),
    );
    let mut rng = Rng(20);
    let points = box_points(&mut rng, 3000, [1.0, 0.7, 0.4]);
    let mut source_points = points.clone();
    for p in points.iter().take(750) {
        let dir = Vector3::new(rng.normal(), rng.normal(), rng.normal()).normalize();
        source_points.push((Vector3::from(*p) + dir * (0.1 + 0.2 * rng.unit())).into());
    }
    let source = with_features(cloud(&source_points, &Isometry3::identity(), 0.0, &mut rng));
    let target = with_features(cloud(&points, &small, 0.0, &mut rng));
    let cases = [
        (Method::PointToPoint, Optimizer::GAUSS_NEWTON, 0.03),
        (Method::PointToPoint, Optimizer::ClosedForm, 0.03),
        (Method::PointToPlane, Optimizer::GAUSS_NEWTON, 0.03),
        (Method::Gicp, Optimizer::GAUSS_NEWTON, 0.3),
    ];
    for (method, optimizer, scale) in cases {
        let plain = run(&source, &target, &settings(method, optimizer));
        let plain_rot = errors(&plain, &small).0;
        for (kernel, tol) in [
            (Kernel::Huber(scale), 0.1),
            (Kernel::Cauchy(scale), 0.1),
            (Kernel::GemanMcClure(scale), 0.05),
            (Kernel::Tukey(scale * 3.0), 0.05),
            (Kernel::Welsch(scale), 0.05),
        ] {
            let s = Settings {
                kernel: Some(kernel),
                ..settings(method, optimizer)
            };
            let r = run(&source, &target, &s);
            let (rot, trans) = errors(&r, &small);
            assert!(
                rot < plain_rot && rot < tol && trans < tol / 50.0,
                "{method:?} {kernel:?}: {rot}° {trans} m, plain {plain_rot}°"
            );
        }
    }
}

/// A plane leaves two translations and one rotation free: H is rank-deficient, the
/// eigenvalues say so, and nothing is NaN.
#[test]
fn a_plane_reports_its_degeneracy() {
    let mut rng = Rng(30);
    let points: Vec<[f64; 3]> = (0..2000)
        .map(|_| [2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0, 0.0])
        .collect();
    let shift = Isometry3::translation(0.0, 0.0, 0.05);
    let source = with_features(cloud(&points, &Isometry3::identity(), 0.0, &mut rng));
    let target = with_features(cloud(&points, &shift, 0.0, &mut rng));
    for (method, optimizer) in methods() {
        let r = run(&source, &target, &settings(method, optimizer));
        let all = r
            .information
            .iter()
            .chain(&r.rotation_eigenvalues)
            .chain(&r.translation_eigenvalues);
        assert!(all.clone().all(|v| v.is_finite()), "{method:?}");
        assert!(r.pose.translation.vector.iter().all(|v| v.is_finite()));
        // The offset along the normal is found.
        assert!(
            (r.pose.translation.vector.z - 0.05).abs() < 1e-3,
            "{method:?}: {}",
            r.pose
        );
        // Regularised GICP covariances keep a relative in-plane information of epsilon.
        let ratio = match method {
            Method::PointToPoint => continue,
            Method::PointToPlane => 1e-9,
            _ => 2e-3,
        };
        let t = r.translation_eigenvalues;
        let rot = r.rotation_eigenvalues;
        assert!(t[1] < ratio * t[2], "{method:?} {optimizer:?}: {t}");
        assert!(rot[0] < ratio * rot[2], "{method:?} {optimizer:?}: {rot}");
    }
}

/// Point-to-plane on a sphere cannot see rotations about its centre.
#[test]
fn a_sphere_leaves_rotation_free_for_point_to_plane() {
    let mut rng = Rng(31);
    let points: Vec<[f64; 3]> = (0..2000)
        .map(|_| {
            let v = Vector3::new(rng.normal(), rng.normal(), rng.normal()).normalize();
            v.into()
        })
        .collect();
    let mut source = cloud(&points, &Isometry3::identity(), 0.0, &mut rng);
    let normals: Vec<f32> = source.positions().as_slice().unwrap().to_vec();
    source
        .set_attribute(
            PointCloud::NORMALS,
            raum::Attribute::F32(raum::Buffer::new(normals, vec![2000, 3]).unwrap()),
        )
        .unwrap();
    let r = run(
        &source,
        &source,
        &settings(Method::PointToPlane, Optimizer::GAUSS_NEWTON),
    );
    let (rot, t) = (r.rotation_eigenvalues, r.translation_eigenvalues);
    assert!(rot[2] < 1e-9 * t[0], "{rot} {t}");
}

#[test]
fn too_few_correspondences_give_a_defined_result() {
    let mut rng = Rng(40);
    let points = box_points(&mut rng, 500, [1.0, 0.7, 0.4]);
    let source = with_features(cloud(&points, &Isometry3::identity(), 0.0, &mut rng));
    let far = with_features(cloud(
        &points,
        &Isometry3::translation(100.0, 0.0, 0.0),
        0.0,
        &mut rng,
    ));
    for (method, optimizer) in methods() {
        let r = run(&source, &far, &settings(method, optimizer));
        assert_eq!((r.inliers, r.iterations, r.converged), (0, 0, false));
        assert_eq!((r.fitness, r.inlier_rmse), (0.0, 0.0));
        assert_eq!(r.transform, Transform::identity());
    }
    // One correspondence: a translation-only answer, still finite.
    let one = PointCloud::new(vec![0.0, 0.0, 0.0]).unwrap();
    let other = PointCloud::new(vec![0.1, 0.0, 0.0]).unwrap();
    for optimizer in [Optimizer::GAUSS_NEWTON, Optimizer::ClosedForm] {
        let r = run(&one, &other, &settings(Method::PointToPoint, optimizer));
        assert_eq!(r.inliers, 1);
        assert!(
            (r.pose.translation.vector.x - 0.1).abs() < 1e-6,
            "{optimizer:?}: {}",
            r.pose
        );
    }
    // Empty and all-NaN sources.
    let empty = PointCloud::new(vec![]).unwrap();
    assert_eq!(run(&empty, &source, &Settings::default()).inliers, 0);
    let nan = PointCloud::new(vec![f32::NAN; 3]).unwrap();
    let r = run(&nan, &source, &Settings::default());
    assert_eq!((r.inliers, r.fitness, r.converged), (0, 0.0, false));
}

#[test]
fn missing_attributes_and_bad_batches_are_errors() {
    let mut rng = Rng(50);
    let points = box_points(&mut rng, 200, [1.0, 0.7, 0.4]);
    let bare = cloud(&points, &Isometry3::identity(), 0.0, &mut rng);
    let id = [Transform::identity()];
    for method in [Method::PointToPlane, Method::Gicp] {
        let s = Settings {
            method,
            ..Settings::default()
        };
        assert!(matches!(icp(&bare, &bare, &id, &s), Err(Error::Value(_))));
    }
    let two = PointCloud::from_clouds([&bare, &bare]).unwrap();
    let s = Settings::default();
    assert!(matches!(icp(&two, &bare, &id, &s), Err(Error::Offsets(_))));
    assert!(matches!(
        icp(&two, &two, &[id[0]; 3], &s),
        Err(Error::Shape(_))
    ));
    assert!(matches!(icp(&bare, &bare, &[], &s), Err(Error::Shape(_))));
    let bad = Settings {
        max_correspondence_distance: -1.0,
        ..s
    };
    assert!(matches!(icp(&bare, &bare, &id, &bad), Err(Error::Value(_))));
    assert!(matches!(
        evaluate(&bare, &bare, &id, f32::NAN),
        Err(Error::Value(_))
    ));
}

/// Segment b registers to segment b, with its own initial guess, exactly as on its own.
#[test]
fn batches_register_segment_to_segment() {
    let mut rng = Rng(60);
    let a = box_points(&mut rng, 1500, [1.0, 0.7, 0.4]);
    let b = bumpy_sphere(&mut rng, 1500);
    let other = Isometry3::new(Vector3::new(-0.05, 0.02, 0.0), Vector3::new(0.0, 0.1, 0.0));
    let sa = with_features(cloud(&a, &Isometry3::identity(), 0.0, &mut rng));
    let ta = with_features(cloud(&a, &truth(), 0.0, &mut rng));
    let sb = with_features(cloud(&b, &Isometry3::identity(), 0.0, &mut rng));
    let tb = with_features(cloud(&b, &other, 0.0, &mut rng));
    let source = PointCloud::from_clouds([&sa, &sb]).unwrap();
    let target = PointCloud::from_clouds([&ta, &tb]).unwrap();
    let inits = [Transform::identity(), other.cast()];
    for (method, optimizer) in methods() {
        let s = settings(method, optimizer);
        let batch = icp(&source, &target, &inits, &s).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0], icp(&sa, &ta, &inits[..1], &s).unwrap()[0]);
        assert_eq!(batch[1], icp(&sb, &tb, &inits[1..], &s).unwrap()[0]);
    }
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    let mut rng = Rng(70);
    let points = box_points(&mut rng, 5000, [1.0, 0.7, 0.4]);
    let source = with_features(cloud(&points, &Isometry3::identity(), 0.003, &mut rng));
    let target = with_features(cloud(&points, &truth(), 0.003, &mut rng));
    let in_pool = |threads, s: &Settings| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&source, &target, s))
    };
    for (method, optimizer) in methods() {
        let s = Settings {
            kernel: Some(Kernel::Huber(0.05)),
            ..settings(method, optimizer)
        };
        let one = in_pool(1, &s);
        assert_eq!(one, in_pool(3, &s), "{method:?}");
        assert_eq!(one, in_pool(8, &s), "{method:?}");
    }
}

/// 10 km from the origin, where f32 resolves 1 mm, every method is as accurate as the input
/// rounding allows, and the f64 pose keeps the translation that f32 would round.
#[test]
fn clouds_far_from_the_origin_keep_their_accuracy() {
    let points = box_points(&mut Rng(80), 3000, [1.0, 0.7, 0.4]);
    let offset = Isometry3::translation(10_000.0, -5_000.0, 200.0);
    let mut rng = Rng(81);
    let source = with_features(cloud(&points, &offset, 0.0, &mut rng));
    let expected = offset * truth() * offset.inverse();
    let target = with_features(cloud(&points, &(offset * truth()), 0.0, &mut rng));
    for (method, optimizer) in methods() {
        let s = Settings {
            method: match method {
                Method::Vgicp { neighbors, .. } => Method::Vgicp {
                    voxel_size: 0.15,
                    neighbors,
                },
                m => m,
            },
            ..settings(method, optimizer)
        };
        let r = run(&source, &target, &s);
        let (rot, trans) = errors_at(&r, &expected, &Point3::new(10_000.0, -5_000.0, 200.0));
        let vgicp = matches!(method, Method::Vgicp { .. });
        let (rot_tol, trans_tol) = if vgicp { (0.5, 0.01) } else { (0.02, 2e-3) };
        assert!(
            rot < rot_tol && trans < trans_tol,
            "{method:?} {optimizer:?}: {rot}° {trans} m, {} steps, {} rmse",
            r.iterations,
            r.inlier_rmse
        );
    }
}

#[test]
fn convergence_criteria_follow_both_references() {
    let mut rng = Rng(90);
    let points = box_points(&mut rng, 2000, [1.0, 0.7, 0.4]);
    let source = with_features(cloud(&points, &Isometry3::identity(), 0.0, &mut rng));
    let target = with_features(cloud(&points, &truth(), 0.0, &mut rng));
    let base = settings(Method::PointToPlane, Optimizer::GAUSS_NEWTON);
    let off = Settings {
        rotation_eps: 0.0,
        translation_eps: 0.0,
        relative_fitness: 0.0,
        relative_rmse: 0.0,
        max_iterations: 7,
        ..base
    };
    let capped = run(&source, &target, &off);
    assert_eq!((capped.iterations, capped.converged), (7, false));
    // Coarse step thresholds stop earlier than fine ones.
    let coarse = run(
        &source,
        &target,
        &Settings {
            rotation_eps: 0.01,
            translation_eps: 0.01,
            relative_fitness: 0.0,
            relative_rmse: 0.0,
            ..base
        },
    );
    let fine = run(
        &source,
        &target,
        &Settings {
            relative_fitness: 0.0,
            relative_rmse: 0.0,
            ..base
        },
    );
    assert!(coarse.converged && fine.converged && coarse.iterations < fine.iterations);
    // Open3D's criterion alone also converges.
    let open3d = run(
        &source,
        &target,
        &Settings {
            rotation_eps: 0.0,
            translation_eps: 0.0,
            ..base
        },
    );
    assert!(open3d.converged && open3d.iterations < 100);
}

#[test]
fn evaluate_reports_fitness_and_rmse() {
    let src = PointCloud::new(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 5.0, 0.0, 0.0]).unwrap();
    let tgt = PointCloud::new(vec![0.1, 0.0, 0.0, 1.0, 0.3, 0.0]).unwrap();
    let e = evaluate(&src, &tgt, &[Transform::identity()], 0.3).unwrap()[0];
    // Inclusive: the point at exactly 0.3 m (as f32) counts.
    assert_eq!(e.inliers, 2);
    assert!((e.fitness - 2.0 / 3.0).abs() < 1e-12);
    assert!((e.inlier_rmse - f64::midpoint(0.01, 0.09).sqrt()).abs() < 1e-6);
    let moved = evaluate(&src, &tgt, &[Isometry3::translation(0.1, 0.0, 0.0)], 0.05).unwrap()[0];
    assert_eq!(moved.inliers, 1);
    assert!(moved.inlier_rmse < 1e-6);
}

#[test]
fn preprocess_downsamples_and_adds_features() {
    let points = box_points(&mut Rng(100), 20_000, [1.0, 0.7, 0.4]);
    let dense = cloud(&points, &Isometry3::identity(), 0.0, &mut Rng(101));
    let p = preprocess(&dense, 0.1, 10).unwrap();
    assert!(p.len() < dense.len() / 5);
    assert!(p.attribute(PointCloud::NORMALS).is_some());
    assert!(p.attribute(PointCloud::COVARIANCES).is_some());
    let target = preprocess(&cloud(&points, &truth(), 0.0, &mut Rng(102)), 0.1, 10).unwrap();
    let r = run(
        &p,
        &target,
        &settings(Method::Gicp, Optimizer::GAUSS_NEWTON),
    );
    let (rot, trans) = errors(&r, &truth());
    assert!(rot < 0.5 && trans < 0.01, "{rot}° {trans} m");
    assert!(matches!(preprocess(&dense, 0.0, 10), Err(Error::Value(_))));
}

/// One scan of `registration_fixtures.py`: a bumpy floor and two walls with 4 mm of noise.
fn fixture_scan(seed: u64) -> Vec<[f64; 3]> {
    let mut rng = Rng(seed);
    (0..500)
        .map(|_| {
            let (s, u, v) = (rng.unit(), 2.0 * rng.unit() - 1.0, rng.unit());
            let p = if s < 0.4 {
                let y = 2.0 * v - 1.0;
                [u, y, 0.1 * u * u - 0.05 * y + 0.08 * u * y]
            } else if s < 0.7 {
                [u, 1.0 + 0.1 * u * v - 0.05 * v * v, v]
            } else {
                [1.0 + 0.07 * u * u - 0.1 * v, u, v]
            };
            p.map(|c| c + 0.004 * (rng.unit() - 0.5))
        })
        .collect()
}

/// The source and target of `registration_fixtures.py`, bit for bit, with features.
#[expect(clippy::cast_possible_truncation, reason = "clouds store f32")]
fn fixture_clouds() -> (PointCloud, PointCloud) {
    let (qw, qx, qy, qz) = (1.0_f64, 0.02_f64, -0.03_f64, 0.05_f64);
    let norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
    let (qw, qx, qy, qz) = (qw / norm, qx / norm, qy / norm, qz / norm);
    let r = [
        [
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qw * qz),
            2.0 * (qx * qz + qw * qy),
        ],
        [
            2.0 * (qx * qy + qw * qz),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qw * qx),
        ],
        [
            2.0 * (qx * qz - qw * qy),
            2.0 * (qy * qz + qw * qx),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ],
    ];
    let t = [0.1, -0.05, 0.08];
    let moved: Vec<[f64; 3]> = fixture_scan(2)
        .iter()
        .map(|p| [0, 1, 2].map(|i| r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2] + t[i]))
        .collect();
    let to_cloud = |pts: &[[f64; 3]]| {
        with_features(PointCloud::new(pts.iter().flatten().map(|&c| c as f32).collect()).unwrap())
    };
    (to_cloud(&fixture_scan(1)), to_cloud(&moved))
}

/// A reference result of `registration_fixtures.py`.
struct Reference {
    pose: Isometry3<f64>,
    iterations: usize,
    inliers: usize,
    fitness: f64,
    rmse: f64,
    error: f64,
    h: Matrix6<f64>,
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "counts stored as f64"
)]
fn references() -> (Vec<f64>, Vec<Reference>) {
    let data: Vec<f64> = include_bytes!("data/registration.bin")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    let refs = data[6..]
        .as_chunks::<57>()
        .0
        .iter()
        .map(|r| {
            let m = Matrix4::from_row_slice(&r[..16]);
            let rot = Rotation3::from_matrix(&m.fixed_view::<3, 3>(0, 0).into());
            Reference {
                pose: Isometry3::from_parts(
                    Translation3::new(m[(0, 3)], m[(1, 3)], m[(2, 3)]),
                    UnitQuaternion::from_rotation_matrix(&rot),
                ),
                iterations: r[16] as usize,
                inliers: r[17] as usize,
                fitness: r[18],
                rmse: r[19],
                error: r[20],
                h: Matrix6::from_row_slice(&r[21..]),
            }
        })
        .collect();
    (data[..6].to_vec(), refs)
}

/// raum reaches the optima of `small_gicp` (Levenberg-Marquardt, its step criterion) and
/// `Open3D` (Gauss-Newton or closed form, its fitness and RMSE criterion) in the same number of
/// steps, on independently sampled noisy scans where the optimum is not the true motion.
#[test]
fn parity_with_small_gicp_and_open3d() {
    let (source, target) = fixture_clouds();
    let (sums, refs) = references();
    for (c, cloud) in [&source, &target].iter().enumerate() {
        let pts = cloud.positions().as_slice().unwrap();
        for d in 0..3 {
            let sum: f64 = pts.iter().skip(d).step_by(3).map(|&v| f64::from(v)).sum();
            assert!((sum - sums[3 * c + d]).abs() < 1e-9, "inputs differ");
        }
    }
    let sg = Settings {
        optimizer: Optimizer::LEVENBERG_MARQUARDT,
        relative_fitness: 0.0,
        relative_rmse: 0.0,
        max_correspondence_distance: 0.5,
        max_iterations: 100,
        ..Settings::default()
    };
    let o3d = Settings {
        rotation_eps: 0.0,
        translation_eps: 0.0,
        relative_fitness: 1e-6,
        relative_rmse: 1e-6,
        ..sg
    };
    let vgicp = Method::Vgicp {
        voxel_size: 0.25,
        neighbors: VoxelNeighbors::Center,
    };
    let cases = [
        ("sg_icp", Method::PointToPoint, sg),
        ("sg_plane", Method::PointToPlane, sg),
        ("sg_gicp", Method::Gicp, sg),
        ("sg_vgicp", vgicp, sg),
        (
            "o3d_p2p",
            Method::PointToPoint,
            Settings {
                optimizer: Optimizer::ClosedForm,
                ..o3d
            },
        ),
        (
            "o3d_plane",
            Method::PointToPlane,
            Settings {
                optimizer: Optimizer::GAUSS_NEWTON,
                ..o3d
            },
        ),
        (
            "o3d_gicp",
            Method::Gicp,
            Settings {
                optimizer: Optimizer::GAUSS_NEWTON,
                ..o3d
            },
        ),
    ];
    for ((name, method, s), want) in cases.into_iter().zip(&refs) {
        let r = run(&source, &target, &Settings { method, ..s });
        let (rot, trans) = errors(&r, &want.pose);
        // small_gicp's PLANE_ICP minimises another error (see the module docs); Open3D's
        // GICP derives its covariances from its own normals.
        let (rot_tol, trans_tol) = match name {
            "sg_plane" => (0.5, 5e-3),
            "o3d_gicp" => (1e-4, 1e-6),
            _ => (1e-5, 1e-7),
        };
        let msg = format!("{name}: {rot:.1e} deg {trans:.1e} m");
        assert!(rot < rot_tol && trans < trans_tol, "{msg}");
        assert_eq!(r.inliers, want.inliers, "{msg}");
        if name.starts_with("sg") {
            // small_gicp counts the iterations before its last step and reports the
            // statistics at the pose before that step.
            if name != "sg_plane" {
                assert_eq!(r.iterations, want.iterations + 1, "{msg}");
                assert!((r.error - want.error).abs() < 1e-2 * want.error, "{msg}");
                let h = (r.information - want.h).norm() / want.h.norm();
                assert!(h < 1e-2, "{msg}: H {h:.1e}");
            }
        } else {
            assert_eq!(r.iterations, want.iterations, "{msg}");
            assert!((r.fitness - want.fitness).abs() < 1e-12, "{msg}");
            assert!((r.inlier_rmse - want.rmse).abs() < 1e-8, "{msg}");
        }
    }
}

/// Levenberg-Marquardt accepts steps by the robust loss, not by `Σ w m / 2`: four points
/// moved by 0.999 m against a Tukey scale of 1 m, where moving closer raises `w m` but lowers
/// the loss, reach the exact translation instead of stopping at the start.
#[test]
fn levenberg_marquardt_descends_the_robust_loss() {
    let src = [
        0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0,
    ];
    // 1023/1024: every moved coordinate is exact in f32, so the motion is a pure translation.
    let shift = 1023.0_f32 / 1024.0;
    let tgt: Vec<f32> = src
        .chunks(3)
        .flat_map(|p| [p[0] + shift, p[1], p[2]])
        .collect();
    let (source, target) = (
        PointCloud::new(src.to_vec()).unwrap(),
        PointCloud::new(tgt).unwrap(),
    );
    let s = Settings {
        optimizer: Optimizer::LEVENBERG_MARQUARDT,
        kernel: Some(Kernel::Tukey(1.0)),
        max_correspondence_distance: 2.0,
        ..settings(Method::PointToPoint, Optimizer::LEVENBERG_MARQUARDT)
    };
    let r = run(&source, &target, &s);
    let t = r.pose.translation.vector;
    assert!(r.converged, "{r:?}");
    assert!(
        (t - Vector3::new(f64::from(shift), 0.0, 0.0)).norm() < 1e-6,
        "{t}"
    );
    assert!(r.pose.rotation.angle() < 1e-9);
    assert!(r.error < 1e-12);
}

/// A NaN normal or covariance in the target drops only its own correspondence: every method
/// still recovers the transform.
#[test]
fn non_finite_target_features_drop_their_correspondence() {
    let mut rng = Rng(100);
    let points = box_points(&mut rng, 2000, [1.0, 0.7, 0.4]);
    let source = with_features(cloud(&points, &Isometry3::identity(), 0.0, &mut rng));
    let mut target = with_features(cloud(&points, &truth(), 0.0, &mut rng));
    for (name, width) in [(PointCloud::NORMALS, 3), (PointCloud::COVARIANCES, 9)] {
        let Some(raum::Attribute::F32(b)) = target.attribute(name) else {
            panic!("{name}")
        };
        let shape = b.shape().to_vec();
        let mut data = b.as_slice().unwrap().to_vec();
        for i in (0..2000).step_by(97) {
            data[i * width] = f32::NAN;
        }
        let poisoned = raum::Buffer::new(data, shape).unwrap();
        target
            .set_attribute(name, raum::Attribute::F32(poisoned))
            .unwrap();
    }
    for (method, optimizer) in methods() {
        let r = run(&source, &target, &settings(method, optimizer));
        let (rot, trans) = errors(&r, &truth());
        let tol = if matches!(method, Method::Vgicp { .. }) {
            (0.5, 0.01)
        } else {
            (1e-3, 1e-5)
        };
        assert!(
            rot < tol.0 && trans < tol.1,
            "{method:?} {optimizer:?}: {rot}° {trans} m"
        );
    }
}

/// A step of exactly zero, here on a cloud matched to itself, does not converge when either
/// step threshold is zero: one zero turns the whole step criterion off.
#[test]
fn zero_thresholds_never_converge_on_a_zero_step() {
    let corners: Vec<f32> = (0..8)
        .flat_map(|i| [0, 1, 2].map(|d| if i >> d & 1 == 1 { 1.0 } else { -1.0 }))
        .collect();
    let c = PointCloud::new(corners).unwrap();
    let d = Settings::default();
    for (rotation_eps, translation_eps) in
        [(0.0, 0.0), (0.0, d.translation_eps), (d.rotation_eps, 0.0)]
    {
        let off = Settings {
            rotation_eps,
            translation_eps,
            relative_fitness: 0.0,
            relative_rmse: 0.0,
            max_iterations: 3,
            ..Settings::default()
        };
        let r = run(&c, &c, &off);
        assert_eq!((r.iterations, r.converged), (3, false), "{off:?} {r:?}");
    }
}

/// `c` with gray values that vary over the surface, for colored ICP.
fn with_colors(mut c: PointCloud) -> PointCloud {
    let colors: Vec<f32> = c
        .positions()
        .as_slice()
        .unwrap()
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [0.5 + 0.4 * (7.0 * p[0]).sin() * (5.0 * p[2]).cos(); 3])
        .collect();
    let n = c.len();
    c.set_attribute(
        PointCloud::COLORS,
        raum::Attribute::F32(raum::Buffer::new(colors, vec![n, 3]).unwrap()),
    )
    .unwrap();
    c
}

/// A prepared target gives exactly the results of its cloud, for one segment or a batch; one
/// k-d tree serves every point method, and settings that need another structure are refused.
#[test]
fn prepared_targets_give_the_results_of_their_cloud() {
    let mut rng = Rng(90);
    let a = bumpy_sphere(&mut rng, 1500);
    let b = box_points(&mut rng, 1500, [1.0, 0.7, 0.4]);
    let make = |p: &[[f64; 3]], tf: &Isometry3<f64>, rng: &mut Rng| {
        with_colors(with_features(cloud(p, tf, 0.002, rng)))
    };
    let (sa, ta) = (
        make(&a, &Isometry3::identity(), &mut rng),
        make(&a, &truth(), &mut rng),
    );
    let (sb, tb) = (
        make(&b, &Isometry3::identity(), &mut rng),
        make(&b, &truth(), &mut rng),
    );
    let source = PointCloud::from_clouds([&sa, &sb]).unwrap();
    let target = PointCloud::from_clouds([&ta, &tb]).unwrap();
    let inits = [Transform::identity(), truth().cast()];
    let gn = Optimizer::GAUSS_NEWTON;
    let tree = IcpTarget::new(&target, &settings(Method::PointToPoint, gn)).unwrap();
    assert_eq!(tree.cloud(), &target);
    let ndt = Method::Ndt {
        voxel_size: 0.15,
        neighbors: VoxelNeighbors::Faces,
    };
    let mut all = methods();
    all.extend([(Method::Symmetric, gn), (Method::COLORED, gn), (ndt, gn)]);
    for (method, optimizer) in all {
        let s = settings(method, optimizer);
        let want = icp(&source, &target, &inits, &s).unwrap();
        let own = IcpTarget::new(&target, &s).unwrap();
        assert_eq!(
            icp_to(&source, &own, &inits, &s).unwrap(),
            want,
            "{method:?}"
        );
        let shared = icp_to(&source, &tree, &inits, &s);
        match method {
            Method::PointToPoint | Method::PointToPlane | Method::Gicp | Method::Symmetric => {
                assert_eq!(shared.unwrap(), want, "{method:?}");
            }
            _ => assert!(matches!(shared, Err(Error::Value(_))), "{method:?}"),
        }
    }
    let vgicp = |voxel_size, neighbors| {
        settings(
            Method::Vgicp {
                voxel_size,
                neighbors,
            },
            gn,
        )
    };
    let voxels = IcpTarget::new(&target, &vgicp(0.15, VoxelNeighbors::Center)).unwrap();
    for s in [
        vgicp(0.2, VoxelNeighbors::Center),
        vgicp(0.15, VoxelNeighbors::Faces),
        settings(ndt, gn),
        settings(Method::Gicp, gn),
    ] {
        let r = icp_to(&source, &voxels, &inits, &s);
        assert!(matches!(r, Err(Error::Value(_))), "{:?}", s.method);
    }
    let colored = settings(Method::COLORED, gn);
    let gradients = IcpTarget::new(&target, &colored).unwrap();
    let weighted = settings(
        Method::Colored {
            lambda_geometric: 0.5,
        },
        gn,
    );
    assert!(icp_to(&source, &gradients, &inits, &weighted).is_ok());
    let farther = Settings {
        max_correspondence_distance: 0.4,
        ..colored
    };
    let r = icp_to(&source, &gradients, &inits, &farther);
    assert!(matches!(r, Err(Error::Value(_))));
    let r = icp_to(&sa, &tree, &inits[..1], &settings(Method::PointToPoint, gn));
    assert!(matches!(r, Err(Error::Offsets(_))));
    let bare = PointCloud::new(ta.positions().as_slice().unwrap().to_vec()).unwrap();
    let bare = IcpTarget::new(&bare, &settings(Method::PointToPoint, gn)).unwrap();
    let r = icp_to(&sa, &bare, &inits[..1], &settings(Method::PointToPlane, gn));
    assert!(matches!(r, Err(Error::Value(_))));
    let s = Settings {
        max_iterations: 0,
        max_correspondence_distance: -1.0,
        ..settings(Method::PointToPoint, gn)
    };
    assert!(matches!(IcpTarget::new(&target, &s), Err(Error::Value(_))));
}
