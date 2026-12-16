//! Times normal and covariance estimation: `cargo bench -p raum --bench features`.
//!
//! 1M random points in the unit cube projected onto the unit sphere, at 1 thread and all
//! threads; each timing includes the kd-tree build and is the best of three runs.
#![expect(clippy::print_stdout, reason = "a benchmark reports its timings")]

use std::hint::black_box;
use std::time::Instant;

use raum::PointCloud;
use raum::features::{Search, estimate_covariances, estimate_normals};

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
        for k in [10, 30] {
            let search = Search::Knn(k);
            let run = |f: fn(&mut PointCloud, Search) -> raum::Result<()>| {
                pool.install(|| {
                    time(|| {
                        let mut c = cloud.clone();
                        f(&mut c, search)
                    })
                })
            };
            let normals = run(estimate_normals);
            let covs = run(|c, s| estimate_covariances(c, s, None));
            let search_only = pool.install(|| time(|| search.neighbors(&cloud)));
            println!(
                "1M points k={k:<2} {threads:>2} threads   normals {normals:8.1} ms   \
                 covariances {covs:8.1} ms   search only {search_only:8.1} ms"
            );
        }
    }
}
