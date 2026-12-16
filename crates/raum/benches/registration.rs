//! Times preprocessing and every registration method: `cargo bench -p raum --bench registration`.
//!
//! A synthetic scene of 1M points (a 60 m ground plane with 40 boxes, 1 cm noise) and a
//! second, independently sampled scan moved by 2° and 0.3 m, downsampled at 0.25 m and 0.1 m
//! as `small_gicp`'s benchmark does, at 1 thread and all threads; each timing is the best of
//! three runs.
#![expect(clippy::print_stdout, reason = "a benchmark reports its timings")]

use std::hint::black_box;
use std::time::Instant;

use raum::nalgebra::{Isometry3, Point3, Vector3};
use raum::registration::{Method, Optimizer, Settings, VoxelNeighbors, icp, preprocess};
use raum::{PointCloud, Transform};

/// xorshift64 in [0, 1).
struct Rng(u64);

impl Rng {
    #[expect(
        clippy::cast_precision_loss,
        reason = "53 random bits are exact in f64"
    )]
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// `n` points of the scene seen through `tf`, with uniform noise of ±1 cm.
#[expect(clippy::cast_possible_truncation, reason = "clouds store f32")]
fn scene(n: usize, seed: u64, tf: &Isometry3<f64>) -> PointCloud {
    let mut layout = Rng(7);
    let boxes: Vec<([f64; 3], [f64; 3])> = (0..40)
        .map(|_| {
            let c = [
                60.0 * layout.unit() - 30.0,
                60.0 * layout.unit() - 30.0,
                0.0,
            ];
            let h = [
                0.5 + 3.0 * layout.unit(),
                0.5 + 3.0 * layout.unit(),
                0.5 + 4.0 * layout.unit(),
            ];
            ([c[0], c[1], h[2]], h)
        })
        .collect();
    let mut rng = Rng(seed);
    let data = (0..n)
        .flat_map(|i| {
            let mut p = if i % 2 == 0 {
                [60.0 * rng.unit() - 30.0, 60.0 * rng.unit() - 30.0, 0.0]
            } else {
                let (c, h) = boxes[i / 2 % boxes.len()];
                let mut p = [0, 1, 2].map(|d| c[d] + (2.0 * rng.unit() - 1.0) * h[d]);
                let axis = i / 80 % 3;
                p[axis] = c[axis] + if rng.unit() < 0.5 { -h[axis] } else { h[axis] };
                p
            };
            for v in &mut p {
                *v += 0.02 * rng.unit() - 0.01;
            }
            let q = tf * Point3::from(p);
            [q.x as f32, q.y as f32, q.z as f32]
        })
        .collect();
    PointCloud::new(data).unwrap_or_else(|e| unreachable!("{e}"))
}

/// The best of three runs of `f`, in milliseconds.
fn time<T>(mut f: impl FnMut() -> T) -> f64 {
    (0..3)
        .map(|_| {
            let t = Instant::now();
            black_box(f());
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() {
    let motion = Isometry3::new(
        Vector3::new(0.3, -0.2, 0.05),
        Vector3::z() * 2_f64.to_radians(),
    );
    let source = scene(1_000_000, 1, &Isometry3::identity());
    let target = scene(1_000_000, 2, &motion);
    let all = rayon::current_num_threads();
    for threads in [1, all] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap_or_else(|e| unreachable!("{e}"));
        pool.install(|| {
            for voxel in [0.25, 0.1] {
                let mut src = None;
                let ms = time(|| src = preprocess(&source, voxel, 10).ok());
                let src = src.unwrap_or_else(|| unreachable!());
                let tgt = preprocess(&target, voxel, 10).unwrap_or_else(|e| unreachable!("{e}"));
                println!(
                    "threads {threads:2} voxel {voxel:4} preprocess 1M -> {:6}: {ms:8.2} ms",
                    src.len()
                );
                for (name, method, optimizer) in [
                    (
                        "point_to_point",
                        Method::PointToPoint,
                        Optimizer::GAUSS_NEWTON,
                    ),
                    (
                        "p2p closed form",
                        Method::PointToPoint,
                        Optimizer::ClosedForm,
                    ),
                    (
                        "point_to_plane",
                        Method::PointToPlane,
                        Optimizer::GAUSS_NEWTON,
                    ),
                    ("gicp", Method::Gicp, Optimizer::GAUSS_NEWTON),
                    ("gicp lm", Method::Gicp, Optimizer::LEVENBERG_MARQUARDT),
                    (
                        "vgicp",
                        Method::Vgicp {
                            voxel_size: 1.0,
                            neighbors: VoxelNeighbors::Center,
                        },
                        Optimizer::GAUSS_NEWTON,
                    ),
                ] {
                    let settings = Settings {
                        method,
                        optimizer,
                        max_correspondence_distance: 1.0,
                        ..Settings::default()
                    };
                    let mut steps = 0;
                    let ms = time(|| {
                        let r = icp(&src, &tgt, &[Transform::identity()], &settings);
                        steps = r.as_ref().map_or(0, |r| r[0].iterations);
                        r
                    });
                    println!(
                        "threads {threads:2} voxel {voxel:4} {name:16} {steps:3} steps: {ms:8.2} ms"
                    );
                }
            }
        });
    }
}
