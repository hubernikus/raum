//! Moving least squares on surfaces with known geometry, degenerate inputs, batches, upsampling
//! and thread counts.
#![cfg(test)]

use raum::features::CURVATURE;
use raum::filter::mls::{Mls, Projection, Upsampling, moving_least_squares};
use raum::nalgebra::Vector3;
use raum::spatial::KdTree;
use raum::{Attribute, Buffer, Error, PointCloud};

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

    fn symmetric(&mut self, half: f64) -> f64 {
        half * (2.0 * self.unit() - 1.0)
    }
}

#[expect(clippy::cast_possible_truncation, reason = "clouds store f32")]
fn f32x3(v: Vector3<f64>) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

/// `n` points of the Fibonacci lattice on the unit sphere, each moved radially by uniform
/// noise in `±noise` meters.
#[expect(clippy::cast_precision_loss, reason = "small counts")]
fn sphere(n: usize, noise: f64) -> Vec<[f32; 3]> {
    let mut rng = Rng(1);
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..n)
        .map(|i| {
            let height = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let radial = (1.0 - height * height).sqrt();
            let angle = golden * i as f64;
            let p = Vector3::new(radial * angle.cos(), radial * angle.sin(), height);
            f32x3(p * (1.0 + rng.symmetric(noise)))
        })
        .collect()
}

/// A `side` x `side` grid of spacing `step` in the plane z = 0.
#[expect(clippy::cast_precision_loss, reason = "small counts")]
fn grid(side: usize, step: f64) -> Vec<[f32; 3]> {
    (0..side * side)
        .map(|i| {
            f32x3(Vector3::new(
                (i % side) as f64 * step,
                (i / side) as f64 * step,
                0.0,
            ))
        })
        .collect()
}

fn cloud(points: &[[f32; 3]]) -> PointCloud {
    PointCloud::new(points.as_flattened().to_vec()).unwrap()
}

fn positions(c: &PointCloud) -> &[[f32; 3]] {
    c.positions().as_slice().unwrap().as_chunks().0
}

fn normals(c: &PointCloud) -> &[[f32; 3]] {
    match c.attribute(PointCloud::NORMALS) {
        Some(Attribute::F32(b)) => b.as_slice().unwrap().as_chunks().0,
        _ => panic!("no normals"),
    }
}

fn v(p: [f32; 3]) -> Vector3<f64> {
    Vector3::from(p).cast()
}

/// The RMS distance of `points` to the unit sphere.
#[expect(clippy::cast_precision_loss, reason = "small counts")]
fn sphere_rms(points: &[[f32; 3]]) -> f64 {
    let sum: f64 = points.iter().map(|&p| (v(p).norm() - 1.0).powi(2)).sum();
    (sum / points.len() as f64).sqrt()
}

/// The largest angle in degrees between a normal and the radial direction of its point.
fn max_sphere_normal_error_deg(c: &PointCloud) -> f64 {
    positions(c)
        .iter()
        .zip(normals(c))
        .map(|(&p, &n)| {
            v(n).dot(&v(p).normalize())
                .abs()
                .min(1.0)
                .acos()
                .to_degrees()
        })
        .fold(0.0, f64::max)
}

#[test]
fn smoothing_brings_a_noisy_sphere_closer_to_its_surface() {
    let points = sphere(20000, 0.01);
    let before = sphere_rms(&points);
    for projection in [Projection::Simple, Projection::Orthogonal] {
        let mls = Mls {
            projection,
            ..Mls::new(0.15)
        };
        let (out, idx) = moving_least_squares(&cloud(&points), &mls).unwrap();
        assert_eq!(idx, (0..20000).collect::<Vec<u32>>());
        let after = sphere_rms(positions(&out));
        assert!(after < before / 2.0, "{projection:?}: {before} -> {after}");
        assert!(max_sphere_normal_error_deg(&out) < 3.0);
    }
    // The plane alone cannot follow the curvature: the points move inward by about r²/2R.
    let (out, _) = moving_least_squares(
        &cloud(&points),
        &Mls {
            order: 1,
            ..Mls::new(0.15)
        },
    )
    .unwrap();
    assert!(sphere_rms(positions(&out)) > 0.002);
}

#[test]
fn an_exact_sphere_stays_on_its_surface() {
    let points = sphere(4000, 0.0);
    for projection in [Projection::Simple, Projection::Orthogonal] {
        let mls = Mls {
            projection,
            order: 3,
            ..Mls::new(0.15)
        };
        let (out, _) = moving_least_squares(&cloud(&points), &mls).unwrap();
        assert!(sphere_rms(positions(&out)) < 2e-5, "{projection:?}");
        assert!(max_sphere_normal_error_deg(&out) < 0.1);
    }
}

#[test]
fn a_plane_is_a_fixed_point() {
    let points = grid(20, 0.01);
    let (out, idx) = moving_least_squares(&cloud(&points), &Mls::new(0.025)).unwrap();
    assert_eq!(idx.len(), 400);
    for (p, q) in points.iter().zip(positions(&out)) {
        assert!((v(*p) - v(*q)).norm() < 1e-6);
    }
    for n in normals(&out) {
        assert!((v(*n).z.abs() - 1.0).abs() < 1e-6);
    }
    let Some(Attribute::F32(c)) = out.attribute(CURVATURE) else {
        panic!("no curvature")
    };
    assert!(c.as_slice().unwrap().iter().all(|&c| c.abs() < 1e-6));
}

#[test]
fn order_zero_and_one_project_onto_the_plane() {
    // A 3 x 3 grid in z = 0 with its center lifted by 1 cm: by symmetry the fitted plane is
    // z = 0.01 / 9, and every point lands on it.
    let mut points = grid(3, 0.1);
    points[4][2] = 0.01;
    for order in [0, 1] {
        let (out, _) = moving_least_squares(
            &cloud(&points),
            &Mls {
                order,
                ..Mls::new(1.0)
            },
        )
        .unwrap();
        for q in positions(&out) {
            assert!((f64::from(q[2]) - 0.01 / 9.0).abs() < 1e-7, "{q:?}");
        }
    }
}

#[test]
fn normals_follow_the_input_normals() {
    let points = sphere(2000, 0.0);
    let mut c = cloud(&points);
    let inward: Vec<f32> = points.iter().flat_map(|p| p.map(|x| -x)).collect();
    c.set_attribute(
        PointCloud::NORMALS,
        Attribute::F32(Buffer::new(inward, vec![2000, 3]).unwrap()),
    )
    .unwrap();
    let (out, _) = moving_least_squares(&c, &Mls::new(0.2)).unwrap();
    for (p, n) in positions(&out).iter().zip(normals(&out)) {
        assert!(v(*n).dot(&v(*p)) < -0.99);
    }
}

#[test]
fn degenerate_points_are_dropped() {
    let mut points = grid(5, 0.01);
    points.push([10.0, 0.0, 0.0]);
    points.push([10.0, 0.001, 0.0]);
    points.push([f32::NAN, 0.0, 0.0]);
    points.extend([[20.0, 0.0, 0.0]; 4]);
    let (out, idx) = moving_least_squares(&cloud(&points), &Mls::new(0.05)).unwrap();
    assert_eq!(idx, (0..25).collect::<Vec<u32>>());
    assert_eq!(out.len(), 25);

    let (out, idx) = moving_least_squares(&cloud(&[]), &Mls::new(0.05)).unwrap();
    assert!(out.is_empty() && idx.is_empty());
}

#[test]
fn segments_are_fitted_on_their_own() {
    let a = grid(6, 0.01);
    let b: Vec<[f32; 3]> = a.iter().map(|p| [p[0], p[1], 0.002]).collect();
    let both = PointCloud::batched(
        [a.as_flattened(), b.as_flattened()].concat(),
        vec![0, 36, 72],
    )
    .unwrap();
    let (out, idx) = moving_least_squares(&both, &Mls::new(0.03)).unwrap();
    assert_eq!(out.offsets(), &[0, 36, 72]);
    assert_eq!(idx.len(), 72);
    for (i, q) in positions(&out).iter().enumerate() {
        let z = if i < 36 { 0.0 } else { 0.002 };
        assert!((q[2] - z).abs() < 1e-6);
    }
}

#[test]
fn sample_local_plane_adds_a_disc_grid_per_point() {
    let mut c = cloud(&grid(10, 0.01));
    let labels: Vec<i32> = (0..100).collect();
    c.set_attribute(
        PointCloud::LABELS,
        Attribute::I32(Buffer::new(labels, vec![100]).unwrap()),
    )
    .unwrap();
    let mls = Mls {
        upsampling: Upsampling::SampleLocalPlane {
            radius: 0.005,
            step: 0.0025,
        },
        ..Mls::new(0.03)
    };
    let (out, idx) = moving_least_squares(&c, &mls).unwrap();
    // Of the offsets -0.005..=0.005 in steps of 0.0025, only the inner 3 x 3 lie strictly
    // inside the disc of radius 0.005.
    let per = 9;
    assert_eq!(idx.len(), 100 * per);
    assert!(
        idx.chunks(per)
            .enumerate()
            .all(|(i, c)| c.iter().all(|&j| j as usize == i))
    );
    let Some(Attribute::I32(l)) = out.attribute(PointCloud::LABELS) else {
        panic!("no labels")
    };
    assert!(
        l.as_slice()
            .unwrap()
            .iter()
            .zip(&idx)
            .all(|(&l, &i)| i64::from(l) == i64::from(i))
    );
    assert!(positions(&out).iter().all(|q| q[2].abs() < 1e-6));
}

#[test]
fn random_uniform_density_fills_sparse_points_deterministically() {
    let points = sphere(20000, 0.0);
    let mls = |seed| Mls {
        upsampling: Upsampling::RandomUniformDensity {
            points_in_radius: 400,
            seed,
        },
        ..Mls::new(0.1)
    };
    let run = |threads, seed| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| moving_least_squares(&cloud(&points), &mls(seed)).unwrap())
    };
    let (out, idx) = run(1, 3);
    assert!(out.len() > 20000);
    // floor(400 / 2 / n) samples per point with n neighbors, or the point itself.
    let mut counts = vec![0; 20000];
    for &i in &idx {
        counts[i as usize] += 1;
    }
    let tree = KdTree::new(&points).unwrap();
    for (p, &c) in points.iter().zip(&counts) {
        let n = tree.radius(*p, 0.1).unwrap().len();
        assert_eq!(c, (200 / n).max(1));
    }
    assert!(counts.iter().any(|&c| c > 1));
    // Samples lie within half the search radius of their point's projection, on the surface.
    for (q, &i) in positions(&out).iter().zip(&idx) {
        assert!((v(*q) - v(points[i as usize])).norm() < 0.051);
        assert!((v(*q).norm() - 1.0).abs() < 1e-4);
    }
    for threads in [4, 7] {
        let (o, i) = run(threads, 3);
        assert_eq!((positions(&o), i), (positions(&out), idx.clone()));
    }
    assert_ne!(positions(&run(1, 4).0), positions(&out));
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    let points = sphere(3000, 0.01);
    let mls = Mls {
        projection: Projection::Orthogonal,
        ..Mls::new(0.12)
    };
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| moving_least_squares(&cloud(&points), &mls).unwrap())
    };
    let (one, _) = run(1);
    for threads in [4, 7] {
        let (other, _) = run(threads);
        assert_eq!(positions(&one), positions(&other));
        assert_eq!(normals(&one), normals(&other));
    }
}

#[test]
fn invalid_parameters_are_rejected() {
    let c = cloud(&grid(3, 0.1));
    let bad = [
        Mls::new(0.0),
        Mls::new(f32::NAN),
        Mls::new(f32::INFINITY),
        Mls {
            order: 9,
            ..Mls::new(1.0)
        },
        Mls {
            upsampling: Upsampling::SampleLocalPlane {
                radius: 0.1,
                step: 0.0,
            },
            ..Mls::new(1.0)
        },
        Mls {
            upsampling: Upsampling::SampleLocalPlane {
                radius: -0.1,
                step: 0.01,
            },
            ..Mls::new(1.0)
        },
        Mls {
            upsampling: Upsampling::SampleLocalPlane {
                radius: 1.0,
                step: 1e-4,
            },
            ..Mls::new(1.0)
        },
        Mls {
            upsampling: Upsampling::RandomUniformDensity {
                points_in_radius: usize::MAX,
                seed: 0,
            },
            ..Mls::new(1.0)
        },
    ];
    for mls in bad {
        assert!(
            matches!(moving_least_squares(&c, &mls), Err(Error::Value(_))),
            "{mls:?}"
        );
    }
}
