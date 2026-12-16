//! Times the kd-tree against kiddo: `cargo bench -p raum --bench spatial`.
//!
//! Uniform random points in a unit cube, 100k random queries, at 1 thread and all threads.
//! Each timing is the best of three runs.
#![expect(clippy::print_stdout, reason = "a benchmark reports its timings")]

use std::hint::black_box;
use std::num::NonZero;
use std::time::Instant;

use kiddo::{ImmutableKdTree, SquaredEuclidean};
use raum::PointCloud;
use raum::spatial::KdTree;

fn random_points(n: usize, mut state: u64) -> Vec<[f32; 3]> {
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        #[expect(
            clippy::cast_precision_loss,
            reason = "24 random bits are exact in f32"
        )]
        let v = (state >> 40) as f32 / (1_u64 << 24) as f32;
        v
    };
    (0..n).map(|_| [unit(), unit(), unit()]).collect()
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

fn row(what: &str, raum_ms: f64, kiddo_ms: f64) {
    println!(
        "{what:<24} raum {raum_ms:9.2} ms   kiddo {kiddo_ms:9.2} ms   ratio {:5.2}",
        raum_ms / kiddo_ms
    );
}

fn run(n: usize, queries: &[[f32; 3]]) {
    let points = random_points(n, 0x2545_f491_4f6c_dd1d);
    let qcloud = PointCloud::new(queries.as_flattened().to_vec()).unwrap_or_else(|e| {
        unreachable!("{e}");
    });
    let tree = KdTree::new(&points).unwrap_or_else(|e| unreachable!("{e}"));
    let ktree: ImmutableKdTree<f32, 3> =
        ImmutableKdTree::new_from_slice(&points).unwrap_or_else(|e| unreachable!("{e:?}"));
    row(
        "build",
        time(|| KdTree::new(&points)),
        time(|| ImmutableKdTree::<f32, 3>::new_from_slice(&points)),
    );
    for k in [1, 10, 30] {
        let nk = NonZero::new(k).unwrap_or(NonZero::<usize>::MIN);
        row(
            &format!("knn k={k}"),
            time(|| tree.knn_batch(&qcloud, k)),
            time(|| {
                ktree
                    .query_batch(queries)
                    .nearest_n::<SquaredEuclidean<f32>>(nk)
                    .execute()
            }),
        );
    }
    // About 30 neighbors per query.
    #[expect(clippy::cast_precision_loss, reason = "a rough radius suffices")]
    let r = (30.0 * 3.0 / (4.0 * std::f32::consts::PI * n as f32)).cbrt();
    row(
        "radius (~30, sorted)",
        time(|| tree.radius_batch(&qcloud, r)),
        time(|| {
            ktree
                .query_batch(queries)
                .within::<SquaredEuclidean<f32>>(r * r)
                .execute()
        }),
    );
}

fn main() {
    let queries = random_points(100_000, 0x9e37_79b9_7f4a_7c15);
    let all = rayon::current_num_threads();
    for threads in [1, all] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap_or_else(|e| unreachable!("{e}"));
        for n in [100_000, 1_000_000] {
            println!("--- {n} points, 100k queries, {threads} threads");
            pool.install(|| run(n, &queries));
        }
    }
}
