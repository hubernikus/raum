//! Covariances, normals, curvature and orientation on analytic surfaces, degenerate inputs and
//! against `Open3D` and `small_gicp` fixtures.
#![cfg(test)]

use std::f64::consts::{PI, TAU};

use raum::features::{
    CURVATURE, Regularization, Search, estimate_covariances, estimate_normals,
    orient_normals_consistently, orient_normals_towards_direction, orient_normals_towards_points,
};
use raum::nalgebra::{Matrix3, SymmetricEigen, Vector3};
use raum::{Attribute, Error, PointCloud};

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
        reason = "53 random bits are exact in f64"
    )]
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// Standard normal, by Box-Muller.
    fn gauss(&mut self) -> f64 {
        (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (TAU * self.unit()).cos()
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "positions are stored in f32"
)]
fn f32_point(p: Vector3<f64>) -> [f32; 3] {
    [p.x as f32, p.y as f32, p.z as f32]
}

fn cloud(points: &[[f32; 3]]) -> PointCloud {
    PointCloud::new(points.as_flattened().to_vec()).unwrap()
}

fn f32s<'a>(c: &'a PointCloud, name: &str) -> &'a [f32] {
    match c.attribute(name) {
        Some(Attribute::F32(b)) => b.as_slice().unwrap(),
        _ => panic!("no f32 attribute {name}"),
    }
}

fn normals(c: &PointCloud) -> Vec<Vector3<f64>> {
    f32s(c, PointCloud::NORMALS)
        .as_chunks::<3>()
        .0
        .iter()
        .map(|n| Vector3::from(*n).cast())
        .collect()
}

fn covariances(c: &PointCloud) -> Vec<Matrix3<f64>> {
    f32s(c, PointCloud::COVARIANCES)
        .as_chunks::<9>()
        .0
        .iter()
        .map(|m| Matrix3::from_row_slice(m).cast())
        .collect()
}

/// The angle in radians between the lines along `a` and `b`.
fn line_angle(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    a.normalize().dot(&b.normalize()).abs().min(1.0).acos()
}

/// Normals and curvature of `points`.
fn features(points: &[[f32; 3]], search: Search) -> (Vec<Vector3<f64>>, Vec<f32>) {
    let mut c = cloud(points);
    estimate_normals(&mut c, search).unwrap();
    (normals(&c), f32s(&c, CURVATURE).to_vec())
}

/// `n` near-uniform points on the unit sphere (Fibonacci lattice).
fn fibonacci_sphere(n: u32) -> Vec<Vector3<f64>> {
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    (0..n)
        .map(|i| {
            let z = 1.0 - 2.0 * (f64::from(i) + 0.5) / f64::from(n);
            let r = (1.0 - z * z).sqrt();
            let phi = golden * f64::from(i);
            Vector3::new(r * phi.cos(), r * phi.sin(), z)
        })
        .collect()
}

#[test]
fn plane_with_noise_anisotropic_density_far_from_origin() {
    let normal = Vector3::new(1.0, 2.0, 3.0).normalize();
    let u = normal.cross(&Vector3::x()).normalize();
    let v = normal.cross(&u);
    for offset in [Vector3::zeros(), Vector3::new(1e4, -2e4, 5e3)] {
        let mut rng = Rng(1);
        // 4x denser along u than along v; a kNN would pick nearly collinear neighbours.
        let points: Vec<[f32; 3]> = (0..60)
            .flat_map(|i| (0..15).map(move |j| (f64::from(i) * 0.01, f64::from(j) * 0.04)))
            .map(|(a, b)| f32_point(offset + u * a + v * b + normal * 1e-3 * rng.gauss()))
            .collect();
        let (ns, curv) = features(&points, Search::Radius(0.1));
        for (n, c) in ns.iter().zip(&curv) {
            assert!(line_angle(n, &normal) < 0.02, "{offset} {n}");
            assert!(*c < 2e-3, "{offset} {c}");
        }
    }
}

#[test]
fn sphere_normals_and_curvature() {
    // Surface variation of a disc of radius a on a sphere of radius R: a² / (24 R²).
    let (r, a) = (1.0, 0.2);
    let expected = a * a / (24.0 * r * r);
    for centre in [Vector3::zeros(), Vector3::new(1e3, -1e3, 1e3)] {
        let dirs = fibonacci_sphere(6000);
        let points: Vec<_> = dirs.iter().map(|d| f32_point(centre + d * r)).collect();
        #[expect(clippy::cast_possible_truncation, reason = "a is exact in f32")]
        let (ns, curv) = features(&points, Search::Radius(a as f32));
        for ((n, c), d) in ns.iter().zip(&curv).zip(&dirs) {
            // The PCA normal is the normal at the neighbourhood centroid, which the lattice
            // moves off the point by up to 12 mm (numpy's eigh agrees: at most 0.0121 rad).
            assert!(line_angle(n, d) < 0.015, "{centre} {n} {d}");
            assert!(
                (f64::from(*c) / expected - 1.0).abs() < 0.15,
                "{centre} {c}"
            );
        }
    }
    let mut rng = Rng(2);
    let dirs = fibonacci_sphere(3000);
    let noisy: Vec<_> = dirs
        .iter()
        .map(|d| f32_point(d * (1.0 + 2e-3 * rng.gauss())))
        .collect();
    let (ns, _) = features(&noisy, Search::Knn(30));
    for (n, d) in ns.iter().zip(&dirs) {
        assert!(line_angle(n, d) < 0.05, "{n} {d}");
    }
}

#[test]
fn cylinder_normals_and_curvature() {
    // Surface variation of a disc of radius a on a cylinder of radius R: a² / (32 R²).
    let (r, a) = (0.5, 0.1);
    let expected = a * a / (32.0 * r * r);
    let mut rng = Rng(3);
    let mut points = Vec::new();
    let mut radial = Vec::new();
    for _ in 0..20_000 {
        let phi = TAU * rng.unit();
        let d = Vector3::new(phi.cos(), phi.sin(), 0.0);
        points.push(f32_point(d * r + Vector3::z() * rng.unit()));
        radial.push(d);
    }
    #[expect(clippy::cast_possible_truncation, reason = "a is exact in f32")]
    let (ns, curv) = features(&points, Search::Radius(a as f32));
    let mut mean = 0.0;
    for ((n, c), (p, d)) in ns.iter().zip(&curv).zip(points.iter().zip(&radial)) {
        assert!(line_angle(n, d) < 0.05, "{n} {d}");
        // Away from the open ends the neighbourhood is a full disc.
        if (0.15..0.85).contains(&p[2]) {
            mean += f64::from(*c);
        }
    }
    let inner = points
        .iter()
        .filter(|p| (0.15..0.85).contains(&p[2]))
        .count();
    #[expect(clippy::cast_precision_loss, reason = "a small count")]
    let mean = mean / inner as f64;
    assert!((mean / expected - 1.0).abs() < 0.1, "{mean} {expected}");
}

#[test]
fn covariance_is_exact_far_from_origin() {
    // A 5 cm patch on a 2^-7 m grid: exact in f32 even at 1e5 m, where the f32 spacing is
    // 2^-7 m. E[xxᵀ] - μμᵀ cancels 1e10 m² down to 1e-4 m² and loses the result even in f64.
    let step = 1.0 / 128.0;
    let pattern: Vec<Vector3<f64>> = (0..7_u32)
        .flat_map(|i| (0..7_u32).map(move |j| [i, j, (i * j) % 3]))
        .map(|v| Vector3::from(v.map(f64::from)) * step)
        .collect();
    let at = |o: Vector3<f64>| -> (Vec<Matrix3<f64>>, Vec<Vector3<f64>>) {
        let points: Vec<_> = pattern.iter().map(|p| f32_point(o + p)).collect();
        let mut c = cloud(&points);
        estimate_covariances(&mut c, Search::Knn(49), None).unwrap();
        let shifted = points.iter().map(|p| Vector3::from(*p).cast()).collect();
        (covariances(&c), shifted)
    };
    let (near, _) = at(Vector3::zeros());
    let (far, points) = at(Vector3::from_element(1e5));
    for (a, b) in near.iter().zip(&far) {
        assert!((a - b).amax() < 1e-12 * a.amax(), "{a} {b}");
    }
    // The raw formula in f32 loses everything; in f64 this grid happens to survive.
    let n = 49.0_f32;
    let pf: Vec<Vector3<f32>> = points.iter().map(|p| p.cast()).collect();
    let mean = pf.iter().sum::<Vector3<f32>>() / n;
    let raw =
        pf.iter().map(|p| p * p.transpose()).sum::<Matrix3<f32>>() / n - mean * mean.transpose();
    assert!(
        (raw.cast::<f64>() - near[0]).amax() > near[0].amax(),
        "test is not sensitive"
    );
}

#[test]
fn invalid_neighbourhoods_get_identity_zero_normal_and_nan_curvature() {
    let two = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let same = [[1.0, 2.0, 3.0]; 4];
    for points in [&two[..], &same[..]] {
        let mut c = cloud(points);
        estimate_normals(&mut c, Search::Knn(10)).unwrap();
        estimate_covariances(&mut c, Search::Knn(10), None).unwrap();
        for ((n, k), cov) in normals(&c)
            .iter()
            .zip(f32s(&c, CURVATURE))
            .zip(covariances(&c))
        {
            assert_eq!(*n, Vector3::zeros());
            assert!(k.is_nan());
            assert_eq!(cov, Matrix3::identity());
        }
    }
    let mut empty = cloud(&[]);
    estimate_normals(&mut empty, Search::Knn(3)).unwrap();
    assert_eq!(f32s(&empty, PointCloud::NORMALS), []);
}

#[test]
fn nan_points_are_invalid_and_never_neighbours() {
    let grid: Vec<[f32; 3]> = (0..25_u8)
        .map(|i| [f32::from(i % 5), f32::from(i / 5), 0.0])
        .collect();
    let (clean, clean_curv) = features(&grid, Search::Knn(6));
    let mut with_nan = grid.clone();
    with_nan.insert(7, [f32::NAN, 1.0, 0.0]);
    with_nan.insert(3, [0.5, f32::INFINITY, 0.0]);
    let (ns, curv) = features(&with_nan, Search::Knn(6));
    assert_eq!(ns[3], Vector3::zeros());
    assert_eq!(ns[8], Vector3::zeros());
    assert!(curv[3].is_nan() && curv[8].is_nan());
    let kept: Vec<usize> = (0..27).filter(|&i| i != 3 && i != 8).collect();
    for (j, &i) in kept.iter().enumerate() {
        assert_eq!(ns[i], clean[j]);
        assert_eq!(curv[i].to_bits(), clean_curv[j].to_bits());
    }
}

#[test]
fn collinear_points_get_a_perpendicular_unit_normal() {
    let dir = Vector3::new(1.0, 2.0, 2.0) / 3.0;
    let points: Vec<_> = (0..6)
        .map(|i| f32_point(dir * f64::from(i) * 0.75))
        .collect();
    let mut c = cloud(&points);
    estimate_normals(&mut c, Search::Knn(6)).unwrap();
    estimate_covariances(&mut c, Search::Knn(6), None).unwrap();
    let ns = normals(&c);
    for (n, k) in ns.iter().zip(f32s(&c, CURVATURE)) {
        assert!((n.norm() - 1.0).abs() < 1e-6);
        assert!(n.dot(&dir).abs() < 1e-6, "{n}");
        assert!(k.abs() < 1e-6);
        assert_eq!(n, &ns[0]);
    }
    // Positions 0, 0.75, ..., 3.75 along the line have variance 0.75² · 35 / 12.
    let expected = dir * dir.transpose() * (0.5625 * 35.0 / 12.0);
    assert!((covariances(&c)[0] - expected).amax() < 1e-6);
}

#[test]
fn isotropic_neighbourhood_has_a_unit_normal_and_curvature_one_third() {
    let points = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let (ns, curv) = features(&points, Search::Knn(7));
    for (n, k) in ns.iter().zip(&curv) {
        assert!((n.norm() - 1.0).abs() < 1e-6, "{n}");
        assert!((k - 1.0 / 3.0).abs() < 1e-6, "{k}");
    }
}

/// Two interpenetrating planes as two batch segments.
fn two_planes() -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let mut rng = Rng(4);
    let mut flat = || {
        #[expect(clippy::cast_possible_truncation, reason = "test data in f32")]
        let a = (rng.unit() - 0.5) as f32;
        a
    };
    let z0: Vec<_> = (0..300).map(|_| [flat(), flat(), 0.0]).collect();
    let x0: Vec<_> = (0..200).map(|_| [0.0, flat(), flat()]).collect();
    (z0, x0)
}

#[test]
fn batch_segments_are_isolated() {
    let (z0, x0) = two_planes();
    let all: Vec<f32> = z0.iter().chain(&x0).flatten().copied().collect();
    let mut batch = PointCloud::batched(all, vec![0, 300, 500]).unwrap();
    let search = Search::Hybrid { radius: 0.2, k: 12 };
    estimate_normals(&mut batch, search).unwrap();
    estimate_covariances(&mut batch, search, None).unwrap();
    let mut alone = Vec::new();
    let mut alone_cov = Vec::new();
    for (part, axis) in [(&z0, Vector3::z()), (&x0, Vector3::x())] {
        let mut c = cloud(part);
        estimate_normals(&mut c, search).unwrap();
        estimate_covariances(&mut c, search, None).unwrap();
        assert!(normals(&c).iter().all(|n| line_angle(n, &axis) < 1e-6));
        alone.extend(normals(&c));
        alone_cov.extend(covariances(&c));
    }
    assert_eq!(normals(&batch), alone);
    assert_eq!(covariances(&batch), alone_cov);
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let mut rng = Rng(5);
    let points: Vec<_> = (0..20_000)
        .map(|_| f32_point(Vector3::new(rng.gauss(), rng.gauss(), rng.gauss()).normalize()))
        .collect();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut c = cloud(&points);
            estimate_normals(&mut c, Search::Knn(10)).unwrap();
            estimate_covariances(&mut c, Search::Radius(0.05), None).unwrap();
            orient_normals_consistently(&mut c, 10).unwrap();
            c
        })
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn search_finds_the_point_itself_and_checks_parameters() {
    let c = cloud(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]);
    let knn = Search::Knn(2).neighbors(&c).unwrap();
    assert_eq!(knn.get(2).unwrap().0, [2, 1]);
    assert_eq!(
        Search::Radius(1.0).neighbors(&c).unwrap().get(0).unwrap().0,
        [0, 1]
    );
    let hybrid = Search::Hybrid { radius: 5.0, k: 1 }.neighbors(&c).unwrap();
    assert_eq!(hybrid.indices, [0, 1, 2]);
    let mut m = c.clone();
    for bad in [
        Search::Knn(0),
        Search::Hybrid { radius: 1.0, k: 0 },
        Search::Radius(-1.0),
        Search::Radius(f32::NAN),
    ] {
        assert!(matches!(bad.neighbors(&c), Err(Error::Value(_))), "{bad:?}");
        assert!(matches!(
            estimate_normals(&mut m, bad),
            Err(Error::Value(_))
        ));
    }
}

#[test]
fn plane_regularization_keeps_eigenvectors_and_leaves_invalid_points() {
    let mut rng = Rng(6);
    let mut points: Vec<_> = (0..500)
        .map(|_| f32_point(Vector3::new(rng.unit(), rng.unit(), 0.01 * rng.unit())))
        .collect();
    points.push([50.0, 50.0, 50.0]);
    let mut c = cloud(&points);
    let search = Search::Hybrid { radius: 0.2, k: 20 };
    let reg = Some(Regularization::Plane { epsilon: 1e-3 });
    estimate_normals(&mut c, search).unwrap();
    estimate_covariances(&mut c, search, reg).unwrap();
    let covs = covariances(&c);
    for (cov, n) in covs.iter().zip(normals(&c)).take(500) {
        let eig = SymmetricEigen::new(*cov);
        let mut values: Vec<f64> = eig.eigenvalues.iter().copied().collect();
        values.sort_by(f64::total_cmp);
        assert!((values[0] - 1e-3).abs() < 1e-6 && (values[1] - 1.0).abs() < 1e-6);
        assert!((values[2] - 1.0).abs() < 1e-6, "{values:?}");
        assert!((cov * n - n * 1e-3).amax() < 1e-5);
    }
    assert_eq!(covs[500], Matrix3::identity());
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let r = estimate_covariances(&mut c, search, Some(Regularization::Plane { epsilon: bad }));
        assert!(matches!(r, Err(Error::Value(_))));
    }
}

/// A cloud on z = 0 with normals of alternating sign and one zero normal.
fn flat_with_normals(points: &[[f32; 3]]) -> PointCloud {
    let mut c = cloud(points);
    estimate_normals(&mut c, Search::Knn(8)).unwrap();
    let mut ns = f32s(&c, PointCloud::NORMALS).to_vec();
    for (i, n) in ns.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        *n = match i {
            0 => [0.0; 3],
            _ if i % 2 == 0 => [0.0, 0.0, -1.0],
            _ => [0.0, 0.0, 1.0],
        };
    }
    let len = points.len();
    let buf = raum::Buffer::new(ns, vec![len, 3]).unwrap();
    c.set_attribute(PointCloud::NORMALS, Attribute::F32(buf))
        .unwrap();
    c
}

#[test]
fn orient_towards_points_per_segment() {
    let (z0, _) = two_planes();
    let mut c = flat_with_normals(&z0);
    orient_normals_towards_points(&mut c, &[[0.0, 0.0, 10.0]]).unwrap();
    let ns = normals(&c);
    assert_eq!(ns[0], Vector3::zeros());
    assert!(ns[1..].iter().all(|n| n.z > 0.0));

    let flat: Vec<f32> = z0.iter().chain(&z0).flatten().copied().collect();
    let mut batch = PointCloud::batched(flat, vec![0, 300, 600]).unwrap();
    let normals_attr = flat_with_normals(&[z0.clone(), z0.clone()].concat())
        .attribute(PointCloud::NORMALS)
        .cloned()
        .unwrap();
    batch
        .set_attribute(PointCloud::NORMALS, normals_attr)
        .unwrap();
    orient_normals_towards_points(&mut batch, &[[0.0, 0.0, 1e5], [0.0, 0.0, -1.0]]).unwrap();
    let ns = normals(&batch);
    assert!(ns[1..300].iter().all(|n| n.z > 0.0));
    assert!(ns[301..].iter().all(|n| n.z < 0.0));

    let one = [[0.0, 0.0, 1.0]];
    assert!(matches!(
        orient_normals_towards_points(&mut batch, &one),
        Err(Error::Shape(_))
    ));
    let nan = [[f32::NAN, 0.0, 0.0]; 2];
    assert!(matches!(
        orient_normals_towards_points(&mut batch, &nan),
        Err(Error::Value(_))
    ));
    let mut bare = cloud(&z0);
    assert!(matches!(
        orient_normals_towards_points(&mut bare, &one),
        Err(Error::Value(_))
    ));
}

#[test]
fn orient_towards_direction() {
    let (z0, _) = two_planes();
    let mut c = flat_with_normals(&z0);
    orient_normals_towards_direction(&mut c, [0.1, 0.0, -1.0]).unwrap();
    let ns = normals(&c);
    assert_eq!(ns[0], Vector3::zeros());
    assert!(ns[1..].iter().all(|n| n.z < 0.0));
    for bad in [[0.0; 3], [f32::NAN, 0.0, 1.0]] {
        assert!(matches!(
            orient_normals_towards_direction(&mut c, bad),
            Err(Error::Value(_))
        ));
    }
    let mut bare = cloud(&z0);
    assert!(matches!(
        orient_normals_towards_direction(&mut bare, [0.0, 0.0, 1.0]),
        Err(Error::Value(_))
    ));
}

#[test]
fn consistent_orientation_points_out_of_every_component() {
    // Two spheres in one segment, too far apart to share an edge, and a third in a second
    // segment at the same place as the first.
    let dirs = fibonacci_sphere(800);
    let centres = [
        Vector3::zeros(),
        Vector3::new(5.0, 0.0, 0.0),
        Vector3::zeros(),
    ];
    let points: Vec<_> = centres
        .iter()
        .flat_map(|c| dirs.iter().map(move |d| f32_point(c + d * 0.5)))
        .collect();
    let mut c = PointCloud::batched(points.as_flattened().to_vec(), vec![0, 1600, 2400]).unwrap();
    estimate_normals(&mut c, Search::Knn(10)).unwrap();
    // Scramble the signs, so that only the propagation can make them consistent.
    let mut rng = Rng(7);
    let mut ns = f32s(&c, PointCloud::NORMALS).to_vec();
    for n in ns.as_chunks_mut::<3>().0 {
        if rng.unit() < 0.5 {
            *n = n.map(|v| -v);
        }
    }
    ns[3..6].fill(0.0);
    let buf = raum::Buffer::new(ns, vec![2400, 3]).unwrap();
    c.set_attribute(PointCloud::NORMALS, Attribute::F32(buf))
        .unwrap();
    orient_normals_consistently(&mut c, 10).unwrap();
    let ns = normals(&c);
    assert_eq!(ns[1], Vector3::zeros());
    for (i, n) in ns.iter().enumerate().filter(|&(i, _)| i != 1) {
        assert!(n.dot(&dirs[i % 800]) > 0.9, "{i} {n}");
    }
    assert!(matches!(
        orient_normals_consistently(&mut c, 0),
        Err(Error::Value(_))
    ));
    let mut bare = cloud(&points);
    assert!(matches!(
        orient_normals_consistently(&mut bare, 10),
        Err(Error::Value(_))
    ));
}

/// The records of a fixture written by `data/features_fixtures.py`.
fn fixture(name: &str) -> Vec<[f32; 27]> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    let bytes = std::fs::read(path).unwrap();
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    values.as_chunks::<27>().0.to_vec()
}

/// Compares with the `Open3D` normals up to sign, covariances, oriented normals with exact
/// signs (up to one global sign for the consistent orientation) and `small_gicp` covariances.
fn parity(name: &str, search: Search, orient: impl Fn(&mut PointCloud)) {
    let rec = fixture(name);
    assert_eq!(rec.len(), 200);
    let points: Vec<[f32; 3]> = rec.iter().map(|r| [r[0], r[1], r[2]]).collect();
    let vec3 = |r: &[f32]| Vector3::new(r[0], r[1], r[2]).cast::<f64>();
    let mat3 = |r: &[f32]| Matrix3::from_row_slice(r).cast::<f64>();

    let mut c = cloud(&points);
    estimate_normals(&mut c, search).unwrap();
    estimate_covariances(&mut c, search, None).unwrap();
    let ns = normals(&c);
    for ((r, n), cov) in rec.iter().zip(&ns).zip(covariances(&c)) {
        assert!(line_angle(n, &vec3(&r[3..6])) < 1e-6, "{name} normal {n}");
        let o3d = mat3(&r[6..15]);
        assert!(
            (cov - o3d).amax() <= 1e-6 * o3d.amax(),
            "{name} {cov} {o3d}"
        );
    }

    orient(&mut c);
    let sign = normals(&c)[0].dot(&vec3(&rec[0][15..18])).signum();
    for (r, n) in rec.iter().zip(normals(&c)) {
        assert!(
            n.dot(&vec3(&r[15..18])) * sign > 0.9999,
            "{name} oriented {n}"
        );
    }

    let mut sg = cloud(&points);
    let reg = Some(Regularization::Plane { epsilon: 1e-3 });
    estimate_covariances(&mut sg, Search::Knn(15), reg).unwrap();
    for (r, cov) in rec.iter().zip(covariances(&sg)) {
        let reference = mat3(&r[18..27]);
        assert!((cov - reference).amax() < 1e-6, "{name} {cov} {reference}");
    }
}

#[test]
fn open3d_and_small_gicp_parity_on_a_noisy_sphere() {
    parity("features_sphere.bin", Search::Knn(15), |c| {
        orient_normals_consistently(c, 15).unwrap();
    });
}

#[test]
fn open3d_and_small_gicp_parity_on_an_anisotropic_wave() {
    let search = Search::Hybrid { radius: 0.3, k: 20 };
    parity("features_wave.bin", search, |c| {
        orient_normals_towards_points(c, &[[0.0, 0.0, 5.0]]).unwrap();
    });
}

#[test]
fn regularized_covariance_flattens_along_the_estimated_normal_of_collinear_points() {
    // Integer directions keep the points exactly collinear in f32, so two eigenvalues are 0
    // up to the solver's rounding, with either sign.
    for code in 1..343_i16 {
        let dir =
            [code.rem_euclid(7), (code / 7).rem_euclid(7), code / 49].map(|v| f32::from(v - 3));
        let points: Vec<_> = (0..6_u8).map(|i| dir.map(|d| d * f32::from(i))).collect();
        let mut c = cloud(&points);
        estimate_normals(&mut c, Search::Knn(6)).unwrap();
        let reg = Some(Regularization::Plane { epsilon: 1e-3 });
        estimate_covariances(&mut c, Search::Knn(6), reg).unwrap();
        for (cov, n) in covariances(&c).iter().zip(normals(&c)) {
            assert!((cov * n - n * 1e-3).amax() < 1e-5, "{dir:?} {n} {cov}");
        }
    }
}
