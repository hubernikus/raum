//! Symmetric ICP, colored ICP, NDT and degeneracy handling on synthetic clouds with known
//! transforms. Parity with `Open3D` is checked in `python/tests/test_icp_variants.py`.
#![cfg(test)]

use raum::features::{Search, estimate_normals};
use raum::nalgebra::{Isometry3, Point3, Translation3, UnitQuaternion, Vector3};
use raum::registration::{Kernel, Method, Optimizer, Registration, Settings, VoxelNeighbors, icp};
use raum::{Attribute, Buffer, Error, PointCloud, Transform};

/// splitmix64.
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
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// `n` points on the surface of a box with half extents `half`, uniform by area.
fn box_points(rng: &mut Rng, n: usize, half: [f64; 3]) -> Vec<[f64; 3]> {
    let areas = [half[1] * half[2], half[0] * half[2], half[0] * half[1]];
    let total: f64 = areas.iter().sum();
    (0..n)
        .map(|_| {
            let pick = rng.unit() * total;
            let axis = usize::from(pick >= areas[0]) + usize::from(pick >= areas[0] + areas[1]);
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

/// `n` points of a 2 x 2 m square in the plane z = 0.
fn plane_points(rng: &mut Rng, n: usize) -> Vec<[f64; 3]> {
    (0..n)
        .map(|_| [2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0, 0.0])
        .collect()
}

/// A smooth gray texture fixed to the surface, in the frame of `points`.
fn texture(p: &[f64; 3]) -> f32 {
    let v = 0.5 + 0.25 * (3.0 * p[0]).sin() + 0.2 * (2.5 * p[1] + 0.5).cos() + 0.1 * p[2];
    #[expect(clippy::cast_possible_truncation, reason = "colors are f32")]
    let v = v as f32;
    v
}

/// The cloud of `points` moved by `tf`, with normals from 10 neighbors and the colors of
/// `texture` at the unmoved points.
#[expect(clippy::cast_possible_truncation, reason = "clouds store f32")]
fn cloud(points: &[[f64; 3]], tf: &Isometry3<f64>) -> PointCloud {
    let data = points
        .iter()
        .flat_map(|p| {
            let q = tf * Point3::from(*p);
            [q.x as f32, q.y as f32, q.z as f32]
        })
        .collect();
    let mut c = PointCloud::new(data).unwrap();
    estimate_normals(&mut c, Search::Knn(10)).unwrap();
    let colors = points.iter().flat_map(|p| [texture(p); 3]).collect();
    let colors = Buffer::new(colors, vec![points.len(), 3]).unwrap();
    c.set_attribute(PointCloud::COLORS, Attribute::F32(colors))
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

/// Rotation error in degrees and translation error in meters.
fn errors(r: &Registration, expected: &Isometry3<f64>) -> (f64, f64) {
    let d = expected.inverse() * r.pose;
    (
        d.rotation.angle().to_degrees(),
        (r.pose.translation.vector - expected.translation.vector).norm(),
    )
}

fn ndt() -> Method {
    Method::Ndt {
        voxel_size: 0.3,
        neighbors: VoxelNeighbors::Faces,
    }
}

/// Symmetric and colored ICP recover the transform of a copy exactly with either optimizer;
/// NDT, whose Gaussians are not the points, within a fraction of its voxel.
#[test]
fn new_methods_recover_known_transforms() {
    let points = box_points(&mut Rng(1), 4000, [1.0, 0.7, 0.4]);
    let source = cloud(&points, &Isometry3::identity());
    let target = cloud(&points, &truth());
    for method in [Method::Symmetric, Method::COLORED, ndt()] {
        for optimizer in [Optimizer::GAUSS_NEWTON, Optimizer::LEVENBERG_MARQUARDT] {
            let r = run(&source, &target, &settings(method, optimizer));
            let (rot, trans) = errors(&r, &truth());
            let (rot_tol, trans_tol) = if method == ndt() {
                (0.5, 0.01)
            } else {
                (1e-3, 1e-5)
            };
            assert!(
                r.converged && rot < rot_tol && trans < trans_tol,
                "{method:?} {optimizer:?}: {rot}° {trans} m after {} steps",
                r.iterations
            );
            assert_eq!(r.degenerate_directions, 0);
        }
    }
}

/// On a plane, geometry leaves the in-plane motion free: point-to-plane cannot recover it, the
/// texture lets colored ICP find it, and the degeneracy test reports the three free directions.
#[test]
fn colored_icp_registers_a_textured_plane() {
    let points = plane_points(&mut Rng(2), 6000);
    let shift = Isometry3::from_parts(
        Translation3::new(0.04, -0.03, 0.02),
        UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.0, 2_f64.to_radians())),
    );
    let source = cloud(&points, &Isometry3::identity());
    let target = cloud(&points, &shift);
    let colored = run(
        &source,
        &target,
        &settings(Method::COLORED, Optimizer::GAUSS_NEWTON),
    );
    let (rot, trans) = errors(&colored, &shift);
    assert!(rot < 1e-3 && trans < 1e-5, "colored: {rot}° {trans} m");
    let plane = Settings {
        degeneracy_threshold: 1e-3,
        ..settings(Method::PointToPlane, Optimizer::GAUSS_NEWTON)
    };
    let r = run(&source, &target, &plane);
    let (rot, trans) = errors(&r, &shift);
    assert!(rot > 1.0 && trans > 0.04, "plane: {rot}° {trans} m");
    assert_eq!(r.degenerate_directions, 3);
    // Only the normal motion is recovered; the constrained step never slides in the plane.
    let t = r.pose.translation.vector;
    assert!(
        (t.z - 0.02).abs() < 1e-5 && t.x.abs() < 1e-9 && t.y.abs() < 1e-9,
        "{t}"
    );
    assert!(r.pose.rotation.angle() < 1e-9);
    // Without the photometric term colored ICP is point-to-plane.
    let geometric = run(
        &source,
        &target,
        &Settings {
            method: Method::Colored {
                lambda_geometric: 1.0,
            },
            ..plane
        },
    );
    assert!((geometric.pose.to_homogeneous() - r.pose.to_homogeneous()).amax() < 1e-12);
}

/// Degeneracy along a corridor: two parallel walls and a floor constrain everything but the
/// sliding along them, so only that direction is degenerate and the constrained steps never
/// move along it.
#[test]
fn degeneracy_reports_and_freezes_a_corridor() {
    let mut rng = Rng(3);
    let mut points = Vec::new();
    for _ in 0..4000 {
        // Apart, so that no neighborhood spans a corner, whose normal would point along x.
        let (x, z) = (4.0 * rng.unit() - 2.0, 0.2 + rng.unit());
        let y = if rng.unit() < 0.5 { -0.5 } else { 0.5 };
        points.push([x, y, z]);
        points.push([x, 0.8 * rng.unit() - 0.4, 0.0]);
    }
    let move_ = Isometry3::translation(0.0, 0.03, 0.02);
    let source = cloud(&points, &Isometry3::identity());
    let target = cloud(&points, &move_);
    let s = Settings {
        degeneracy_threshold: 1e-3,
        ..settings(Method::PointToPlane, Optimizer::GAUSS_NEWTON)
    };
    let r = run(&source, &target, &s);
    assert_eq!(r.degenerate_directions, 1);
    let (rot, trans) = errors(&r, &move_);
    assert!(rot < 1e-4 && trans < 1e-5, "{rot}° {trans} m");
    assert!(r.pose.translation.vector.x.abs() < 1e-9);
    let off = run(
        &source,
        &target,
        &Settings {
            degeneracy_threshold: 0.0,
            ..s
        },
    );
    assert_eq!(off.degenerate_directions, 0);
    assert!(r.translation_eigenvalues[0] < 1e-6 * r.translation_eigenvalues[2]);
}

/// NDT with independent samplings: a robust Welsch kernel on the Mahalanobis distance is
/// Magnusson's score, and both land within a fraction of the voxel.
#[test]
fn ndt_with_and_without_its_score() {
    let half = [1.0, 0.7, 0.4];
    let source = cloud(&box_points(&mut Rng(4), 6000, half), &Isometry3::identity());
    let target = cloud(&box_points(&mut Rng(5), 6000, half), &truth());
    for kernel in [None, Some(Kernel::Welsch(2.0))] {
        let r = run(
            &source,
            &target,
            &Settings {
                kernel,
                ..settings(ndt(), Optimizer::GAUSS_NEWTON)
            },
        );
        let (rot, trans) = errors(&r, &truth());
        assert!(
            r.converged && rot < 0.5 && trans < 0.01,
            "{kernel:?}: {rot}° {trans} m"
        );
    }
    // Voxels of fewer than 6 points have no Gaussian, so a sparse target has no match.
    let sparse = cloud(&box_points(&mut Rng(6), 20, half), &truth());
    let r = run(&source, &sparse, &settings(ndt(), Optimizer::GAUSS_NEWTON));
    assert_eq!((r.inliers, r.iterations, r.converged), (0, 0, false));
}

/// Results do not depend on the number of threads.
#[test]
fn new_methods_are_deterministic_across_threads() {
    let points = box_points(&mut Rng(7), 5000, [1.0, 0.7, 0.4]);
    let source = cloud(&points, &Isometry3::identity());
    let target = cloud(&box_points(&mut Rng(8), 5000, [1.0, 0.7, 0.4]), &truth());
    for method in [Method::Symmetric, Method::COLORED, ndt()] {
        let s = Settings {
            degeneracy_threshold: 1e-4,
            ..settings(method, Optimizer::LEVENBERG_MARQUARDT)
        };
        let in_pool = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&source, &target, &s))
        };
        assert_eq!(in_pool(1), in_pool(4), "{method:?}");
    }
}

/// Non-finite points and attributes drop only their own correspondences.
#[test]
fn nan_points_and_attributes_are_skipped() {
    let points = box_points(&mut Rng(9), 3000, [1.0, 0.7, 0.4]);
    let mut source = cloud(&points, &Isometry3::identity());
    let target = cloud(&points, &truth());
    let mut pos = source.positions().as_slice().unwrap().to_vec();
    pos[..3].fill(f32::NAN);
    let mut normals = source.attribute(PointCloud::NORMALS).unwrap().clone();
    if let Attribute::F32(b) = &mut normals {
        b.as_mut_slice().unwrap()[3..6].fill(f32::NAN);
    }
    let colors = source.attribute(PointCloud::COLORS).unwrap().clone();
    source = PointCloud::new(pos).unwrap();
    source.set_attribute(PointCloud::NORMALS, normals).unwrap();
    source.set_attribute(PointCloud::COLORS, colors).unwrap();
    for method in [Method::Symmetric, Method::COLORED, ndt()] {
        let r = run(&source, &target, &settings(method, Optimizer::GAUSS_NEWTON));
        let tol = if method == ndt() { 0.5 } else { 1e-3 };
        assert!(errors(&r, &truth()).0 < tol, "{method:?}");
        assert!(r.inliers < 3000);
    }
}

#[test]
fn missing_attributes_and_bad_settings_are_rejected() {
    let points = box_points(&mut Rng(10), 200, [1.0, 0.7, 0.4]);
    let bare = PointCloud::new(
        points
            .iter()
            .flatten()
            .map(|&v| {
                #[expect(clippy::cast_possible_truncation, reason = "clouds store f32")]
                let v = v as f32;
                v
            })
            .collect(),
    )
    .unwrap();
    let full = cloud(&points, &Isometry3::identity());
    let id = [Transform::identity()];
    for method in [Method::Symmetric, Method::COLORED] {
        let s = settings(method, Optimizer::GAUSS_NEWTON);
        assert!(
            matches!(icp(&bare, &full, &id, &s), Err(Error::Value(_))),
            "{method:?}"
        );
        assert!(
            matches!(icp(&full, &bare, &id, &s), Err(Error::Value(_))),
            "{method:?}"
        );
    }
    // NDT needs no attributes.
    assert!(icp(&bare, &bare, &id, &settings(ndt(), Optimizer::GAUSS_NEWTON)).is_ok());
    let ok = settings(Method::PointToPoint, Optimizer::GAUSS_NEWTON);
    let bad = [
        Settings {
            method: Method::Colored {
                lambda_geometric: 1.5,
            },
            ..ok
        },
        Settings {
            method: Method::Colored {
                lambda_geometric: f64::NAN,
            },
            ..ok
        },
        Settings {
            degeneracy_threshold: 1.0,
            ..ok
        },
        Settings {
            degeneracy_threshold: -0.1,
            ..ok
        },
        Settings {
            degeneracy_threshold: 0.1,
            optimizer: Optimizer::ClosedForm,
            ..ok
        },
        Settings {
            method: Method::Ndt {
                voxel_size: 0.0,
                neighbors: VoxelNeighbors::Center,
            },
            ..ok
        },
    ];
    for s in bad {
        assert!(
            matches!(icp(&full, &full, &id, &s), Err(Error::Value(_))),
            "{s:?}"
        );
    }
    let empty = PointCloud::new(Vec::new()).unwrap();
    for method in [Method::PointToPlane, ndt()] {
        let s = settings(method, Optimizer::GAUSS_NEWTON);
        let r = icp(&empty, &full, &id, &s).unwrap().remove(0);
        assert_eq!((r.inliers, r.converged), (0, false));
    }
}
