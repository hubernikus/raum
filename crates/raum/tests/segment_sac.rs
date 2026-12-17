//! RANSAC primitive fitting on exact and noisy synthetic primitives with outliers, degenerate
//! inputs, batches, thread counts and sequential extraction.
#![cfg(test)]

use raum::features::{Search, estimate_normals};
use raum::nalgebra::{Point3, Vector3};
use raum::segment::sac::{Fit, Model, Primitive, Settings, extract, fit};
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

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit().max(1e-300), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

/// A frame `(e1, e2)` perpendicular to the unit `axis`.
fn frame(axis: Vector3<f64>) -> (Vector3<f64>, Vector3<f64>) {
    let helper = if axis.x.abs() < 0.9 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let e1 = axis.cross(&helper).normalize();
    (e1, axis.cross(&e1))
}

/// A point of `model` from two uniform numbers, with its unit normal.
fn sample(model: &Model, first: f64, second: f64) -> (Point3<f64>, Vector3<f64>) {
    let (u, v) = (first, second);
    let tau = std::f64::consts::TAU;
    match *model {
        Model::Plane { normal, offset } => {
            let (e1, e2) = frame(normal);
            let origin = Point3::from(-normal * offset);
            (origin + e1 * (2.0 * u - 1.0) + e2 * (2.0 * v - 1.0), normal)
        }
        Model::Sphere { center, radius } => {
            let height = 2.0 * u - 1.0;
            let ring = (1.0 - height * height).sqrt();
            let dir = Vector3::new(ring * (tau * v).cos(), ring * (tau * v).sin(), height);
            (center + dir * radius, dir)
        }
        Model::Cylinder {
            point,
            axis,
            radius,
        } => {
            let (e1, e2) = frame(axis);
            let n = e1 * (tau * u).cos() + e2 * (tau * u).sin();
            (point + n * radius + axis * (2.0 * v - 1.0), n)
        }
        Model::Cone {
            apex,
            axis,
            half_angle,
        } => {
            let (e1, e2) = frame(axis);
            let radial = e1 * (tau * u).cos() + e2 * (tau * u).sin();
            let (sin, cos) = half_angle.sin_cos();
            let along = 0.5 + 1.5 * v;
            (
                apex + (axis * cos + radial * sin) * along,
                radial * cos - axis * sin,
            )
        }
        Model::Torus {
            center,
            axis,
            major_radius,
            minor_radius,
        } => {
            let (e1, e2) = frame(axis);
            let radial = e1 * (tau * u).cos() + e2 * (tau * u).sin();
            let n = radial * (tau * v).cos() + axis * (tau * v).sin();
            (center + radial * major_radius + n * minor_radius, n)
        }
    }
}

const PLANE: Model = Model::Plane {
    normal: Vector3::new(0.0, 0.6, 0.8),
    offset: -0.5,
};
const SPHERE: Model = Model::Sphere {
    center: Point3::new(0.5, -0.2, 1.0),
    radius: 0.7,
};
const CYLINDER: Model = Model::Cylinder {
    point: Point3::new(0.2, 0.1, 0.0),
    axis: Vector3::new(0.0, 0.6, 0.8),
    radius: 0.4,
};
const CONE: Model = Model::Cone {
    apex: Point3::new(0.1, 0.2, -0.5),
    axis: Vector3::new(0.6, 0.0, 0.8),
    half_angle: 0.5,
};
const TORUS: Model = Model::Torus {
    center: Point3::new(0.3, -0.1, 0.2),
    axis: Vector3::new(0.0, 0.6, 0.8),
    major_radius: 1.0,
    minor_radius: 0.25,
};

/// `n` points of `model` with Gaussian noise `sigma` along the normal, then `outliers` uniform
/// points in the cube of side 4 m around the origin.
fn scene(model: &Model, n: usize, sigma: f64, outliers: usize, seed: u64) -> Vec<[f32; 3]> {
    let mut rng = Rng(seed);
    let mut pts: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            let (p, normal) = sample(model, rng.unit(), rng.unit());
            f32_point(p + normal * (sigma * rng.normal()))
        })
        .collect();
    pts.extend((0..outliers).map(|_| {
        f32_point(Point3::new(
            rng.range(-2.0, 2.0),
            rng.range(-2.0, 2.0),
            rng.range(-2.0, 2.0),
        ))
    }));
    pts
}

#[expect(clippy::cast_possible_truncation, reason = "clouds store f32")]
fn f32_point(p: Point3<f64>) -> [f32; 3] {
    [p.x as f32, p.y as f32, p.z as f32]
}

fn cloud(points: &[[f32; 3]]) -> PointCloud {
    PointCloud::new(points.concat()).unwrap()
}

fn with_normals(points: &[[f32; 3]]) -> PointCloud {
    let mut c = cloud(points);
    estimate_normals(&mut c, Search::Knn(15)).unwrap();
    c
}

fn one(cloud: &PointCloud, primitive: Primitive, settings: &Settings) -> Fit {
    fit(cloud, primitive, settings)
        .unwrap()
        .remove(0)
        .expect("a model")
}

/// The largest parameter error, directions compared up to sign.
fn param_error(got: &Model, want: &Model) -> f64 {
    let (g, w) = (got.params(), want.params());
    let mut g = g.clone();
    let axis = match got {
        Model::Plane { .. } => Some(0),
        Model::Cylinder { .. } | Model::Torus { .. } => Some(3),
        _ => None,
    };
    if let Some(a) = axis {
        let dot: f64 = (a..a + 3).map(|i| g[i] * w[i]).sum();
        if dot < 0.0 {
            for v in &mut g[a..a + 3] {
                *v = -*v;
            }
            if a == 0 {
                g[3] = -g[3];
            }
        }
    }
    if let (Model::Cylinder { axis, .. }, Model::Cylinder { point, .. }) = (got, want) {
        // Compare the axis points at the same height.
        let p = Point3::new(g[0], g[1], g[2]);
        let q = p + axis * (point - p).dot(axis);
        g[..3].copy_from_slice(q.coords.as_slice());
    }
    g.iter()
        .zip(&w)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// Recall and precision of `inliers` against the first `n` points being the true ones.
fn recall_precision(inliers: &[u32], n: usize) -> (f64, f64) {
    let hits = inliers.iter().filter(|&&i| (i as usize) < n).count();
    #[expect(clippy::cast_precision_loss, reason = "small counts")]
    (hits as f64 / n as f64, hits as f64 / inliers.len() as f64)
}

#[test]
fn every_primitive_from_noisy_points_with_outliers() {
    let cases = [
        (PLANE, Primitive::Plane, 2e-3),
        (SPHERE, Primitive::Sphere, 3e-3),
        (CYLINDER, Primitive::Cylinder, 4e-3),
        (CONE, Primitive::Cone, 5e-3),
        (TORUS, Primitive::Torus, 5e-3),
    ];
    for (truth, primitive, tol) in cases {
        let pts = scene(&truth, 3000, 2e-3, 1000, 7);
        let c = with_normals(&pts);
        let f = one(&c, primitive, &Settings::new(0.01));
        assert_eq!(f.model.primitive(), primitive);
        let err = param_error(&f.model, &truth);
        let (recall, precision) = recall_precision(&f.inliers, 3000);
        assert!(err < tol, "{primitive:?}: error {err}, {:?}", f.model);
        assert!(recall > 0.99, "{primitive:?}: recall {recall}");
        assert!(precision > 0.97, "{primitive:?}: precision {precision}");
        assert!(
            f.rmse > 1e-3 && f.rmse < 4e-3,
            "{primitive:?}: rmse {}",
            f.rmse
        );
        assert!(f.inliers.windows(2).all(|w| w[0] < w[1]));
    }
}

#[test]
fn exact_plane_and_its_inliers() {
    let pts = [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.5, 0.5, 1.01],
        [0.5, 0.5, 3.0],
    ];
    let f = one(&cloud(&pts), Primitive::Plane, &Settings::new(0.01));
    // The point 0.01 above is an inlier (inclusive); it lies at the center of the others, so
    // the refined plane only shifts up by 0.01 / 5.
    assert_eq!(f.inliers, [0, 1, 2, 3, 4]);
    let p = f.model.params();
    assert!((p[0]).abs() < 1e-12 && p[1].abs() < 1e-12 && (p[2] - 1.0).abs() < 1e-12);
    assert!((p[3] + 1.002).abs() < 1e-6, "{p:?}");
}

#[test]
fn the_normal_angle_rejects_points_with_wrong_normals() {
    let pts = scene(&PLANE, 400, 0.0, 0, 3);
    let mut c = cloud(&pts);
    let Model::Plane { normal, .. } = PLANE else {
        unreachable!()
    };
    let tilted = normal.cross(&Vector3::x()).normalize();
    #[expect(clippy::cast_possible_truncation, reason = "normals are f32")]
    let normals: Vec<f32> = (0..400)
        .flat_map(|i| {
            // Half of the points get a normal 90 degrees off, half the true one with its sign
            // flipped, which must not matter.
            let n = if i % 2 == 0 { tilted } else { -normal };
            [n.x as f32, n.y as f32, n.z as f32]
        })
        .collect();
    c.set_attribute(
        PointCloud::NORMALS,
        Attribute::F32(Buffer::new(normals, vec![400, 3]).unwrap()),
    )
    .unwrap();
    let mut s = Settings::new(0.01);
    assert_eq!(one(&c, Primitive::Plane, &s).inliers.len(), 400);
    s.max_normal_angle_deg = Some(20.0);
    let f = one(&c, Primitive::Plane, &s);
    assert_eq!(
        f.inliers,
        (0..400).filter(|i| i % 2 == 1).collect::<Vec<u32>>()
    );
    assert!(param_error(&f.model, &PLANE) < 1e-6);
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    let pts = scene(&TORUS, 3000, 2e-3, 1000, 11);
    let c = with_normals(&pts);
    let s = Settings::new(0.01);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                (
                    fit(&c, Primitive::Torus, &s).unwrap(),
                    extract(&c, &[Primitive::Plane, Primitive::Torus], &s, 500, 3).unwrap(),
                )
            })
    };
    let one_thread = run(1);
    assert_eq!(run(4), one_thread);
    assert_eq!(run(7), one_thread);
}

#[test]
fn seeds_and_probability() {
    let pts = scene(&SPHERE, 2000, 2e-3, 2000, 5);
    let c = cloud(&pts);
    let mut s = Settings::new(0.01);
    let a = one(&c, Primitive::Sphere, &s);
    assert_eq!(one(&c, Primitive::Sphere, &s), a);
    s.seed = 99;
    let b = one(&c, Primitive::Sphere, &s);
    assert!(param_error(&b.model, &SPHERE) < 3e-3);
    // Half of the points are inliers: 1 - 0.5^4 per hypothesis, so far fewer than 1000.
    assert!(
        a.iterations < 1000 && a.iterations.is_multiple_of(32),
        "{}",
        a.iterations
    );
    s.probability = 1.0;
    assert_eq!(one(&c, Primitive::Sphere, &s).iterations, 1000);
    s.max_iterations = 5;
    assert_eq!(one(&c, Primitive::Sphere, &s).iterations, 5);
}

#[test]
fn batches_fit_each_cloud_alone() {
    let a = scene(&PLANE, 500, 1e-3, 100, 1);
    let b = scene(&SPHERE, 500, 1e-3, 100, 2);
    let batch = PointCloud::from_clouds([&cloud(&a), &cloud(&b), &cloud(&[])]).unwrap();
    let s = Settings::new(0.01);
    let fits = fit(&batch, Primitive::Plane, &s).unwrap();
    assert_eq!(fits.len(), 3);
    assert_eq!(
        fits[0].as_ref(),
        Some(&one(&cloud(&a), Primitive::Plane, &s))
    );
    let alone = one(&cloud(&b), Primitive::Plane, &s);
    let second = fits[1].as_ref().unwrap();
    assert_eq!(second.model, alone.model);
    assert_eq!(
        second.inliers,
        alone.inliers.iter().map(|i| i + 600).collect::<Vec<_>>()
    );
    assert!(fits[2].is_none());
}

#[test]
fn degenerate_inputs() {
    let s = Settings::new(0.01);
    assert_eq!(fit(&cloud(&[]), Primitive::Plane, &s).unwrap(), [None]);
    let two = cloud(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
    assert_eq!(fit(&two, Primitive::Plane, &s).unwrap(), [None]);
    // Collinear points define no plane.
    let line: Vec<[f32; 3]> = (0..10_u8).map(|i| [f32::from(i), 0.0, 0.0]).collect();
    assert_eq!(fit(&cloud(&line), Primitive::Plane, &s).unwrap(), [None]);
    // NaN and infinite points are never sampled or inliers.
    let mut pts = scene(&PLANE, 100, 0.0, 0, 4);
    pts.push([f32::NAN, 0.0, 0.0]);
    pts.push([0.0, f32::INFINITY, 0.0]);
    let f = one(&cloud(&pts), Primitive::Plane, &s);
    assert_eq!(f.inliers, (0..100).collect::<Vec<u32>>());
    // Points with invalid normals are no candidates where normals are used.
    let mut c = with_normals(&scene(&CYLINDER, 300, 0.0, 0, 4));
    let Some(Attribute::F32(b)) = c.attribute(PointCloud::NORMALS) else {
        unreachable!()
    };
    let mut normals = b.as_slice().unwrap().to_vec();
    normals[..3].fill(0.0);
    normals[3..6].fill(f32::NAN);
    c.set_attribute(
        PointCloud::NORMALS,
        Attribute::F32(Buffer::new(normals, vec![300, 3]).unwrap()),
    )
    .unwrap();
    let f = one(&c, Primitive::Cylinder, &s);
    assert_eq!(f.inliers, (2..300).collect::<Vec<u32>>());
}

#[test]
fn invalid_arguments() {
    let c = cloud(&scene(&PLANE, 50, 0.0, 0, 1));
    let value = |r: raum::Result<Vec<Option<Fit>>>| matches!(r, Err(Error::Value(_)));
    assert!(value(fit(&c, Primitive::Cylinder, &Settings::new(0.01))));
    let mut s = Settings::new(0.01);
    s.max_normal_angle_deg = Some(10.0);
    assert!(value(fit(&c, Primitive::Plane, &s)));
    for t in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(value(fit(&c, Primitive::Plane, &Settings::new(t))));
    }
    for p in [0.0, 1.5, f64::NAN] {
        let s = Settings {
            probability: p,
            ..Settings::new(0.01)
        };
        assert!(value(fit(&c, Primitive::Plane, &s)));
    }
    let s = Settings {
        max_iterations: 0,
        ..Settings::new(0.01)
    };
    assert!(value(fit(&c, Primitive::Plane, &s)));
    let s = Settings {
        max_normal_angle_deg: Some(91.0),
        ..Settings::new(0.01)
    };
    assert!(value(fit(&c, Primitive::Plane, &s)));
    assert!(matches!(
        extract(&c, &[], &Settings::new(0.01), 10, 3),
        Err(Error::Value(_))
    ));
    assert!(matches!(
        extract(&c, &[Primitive::Plane], &Settings::new(0.01), 0, 3),
        Err(Error::Value(_))
    ));
    assert!(matches!("cube".parse::<Primitive>(), Err(Error::Value(_))));
    assert_eq!("torus".parse::<Primitive>().unwrap(), Primitive::Torus);
    assert!(matches!(
        Model::from_params(Primitive::Sphere, &[1.0, 2.0]),
        Err(Error::Shape(_))
    ));
}

#[test]
fn params_round_trip() {
    for m in [PLANE, SPHERE, CYLINDER, CONE, TORUS] {
        assert_eq!(Model::from_params(m.primitive(), &m.params()).unwrap(), m);
    }
}

#[test]
fn extract_finds_each_primitive_once() {
    let shift = |m: Model, by: Vector3<f64>| match m {
        Model::Sphere { center, radius } => Model::Sphere {
            center: center + by,
            radius,
        },
        Model::Cylinder {
            point,
            axis,
            radius,
        } => Model::Cylinder {
            point: point + by,
            axis,
            radius,
        },
        other => other,
    };
    let plane = Model::Plane {
        normal: Vector3::z(),
        offset: 2.0,
    };
    let sphere = shift(SPHERE, Vector3::new(3.0, 0.0, 0.0));
    let cylinder = shift(CYLINDER, Vector3::new(-3.0, 0.0, 0.0));
    let mut pts = scene(&plane, 3000, 1e-3, 0, 1);
    pts.extend(scene(&sphere, 2000, 1e-3, 0, 2));
    pts.extend(scene(&cylinder, 1500, 1e-3, 300, 3));
    let c = with_normals(&pts);
    let primitives = [Primitive::Plane, Primitive::Sphere, Primitive::Cylinder];
    let fits = extract(&c, &primitives, &Settings::new(0.005), 200, 10)
        .unwrap()
        .remove(0);
    let found: Vec<Primitive> = fits.iter().map(|f| f.model.primitive()).collect();
    assert_eq!(found, primitives);
    for (f, truth) in fits.iter().zip([plane, sphere, cylinder]) {
        assert!(param_error(&f.model, &truth) < 3e-3, "{:?}", f.model);
    }
    let (r, p) = recall_precision(&fits[0].inliers, 3000);
    assert!(r > 0.99 && p > 0.99);
    // Every point is taken at most once.
    let mut all: Vec<u32> = fits.iter().flat_map(|f| f.inliers.clone()).collect();
    let n = all.len();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), n);
    // max_models stops early.
    let first = extract(&c, &primitives, &Settings::new(0.005), 200, 1).unwrap();
    assert_eq!(first[0].len(), 1);
    assert_eq!(first[0][0], fits[0]);
}
