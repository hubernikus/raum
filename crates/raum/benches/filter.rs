//! Times voxel downsampling and statistical outlier removal: `cargo bench -p raum --bench filter`.
//!
//! 1M random points in the unit cube projected onto the unit sphere, as the features
//! benchmark, at 1 thread and all threads; each timing is the best of three runs.
#![expect(clippy::print_stdout, reason = "a benchmark reports its timings")]

use std::hint::black_box;
use std::time::Instant;

use raum::PointCloud;
use raum::filter::{remove_statistical_outliers, voxel_downsample};

fn sphere_points(n: usize, mut state: u64) -> Vec<f32> {
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        #[expect(
            clippy::cast_precision_loss,
            reason = "24 random bits are exact in f32"
        )]
        let v = (state >> 40) as f32 / (1_u64 << 24) as f32;
        v - 0.5
    };
    (0..n)
        .flat_map(|_| {
            let p = [unit(), unit(), unit()];
            let norm = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            p.map(|v| v / norm)
        })
        .collect()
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
    let cloud = PointCloud::new(sphere_points(1_000_000, 0x2545_f491_4f6c_dd1d))
        .unwrap_or_else(|e| unreachable!("{e}"));
    let all = rayon::current_num_threads();
    for threads in [1, all] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap_or_else(|e| unreachable!("{e}"));
        pool.install(|| {
            for size in [0.005, 0.01, 0.05] {
                let mut voxels = 0;
                let ms = time(|| {
                    let r = voxel_downsample(&cloud, size);
                    voxels = r.as_ref().map_or(0, |(c, _)| c.len());
                    r
                });
                println!(
                    "1M points {threads:>2} threads   voxel {size:<5} m -> {voxels:>6} points \
                     {ms:8.1} ms"
                );
            }
            let ms = time(|| remove_statistical_outliers(&cloud, 20, 2.0));
            println!("1M points {threads:>2} threads   statistical outliers k=20 {ms:8.1} ms");
        });
    }
}
