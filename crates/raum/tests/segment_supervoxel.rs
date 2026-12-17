//! Supervoxels on a hand-computed row of voxels, normal and color boundaries, degenerate
//! inputs, batches and thread counts.
#![cfg(test)]

use raum::segment::supervoxel::{Supervoxels, supervoxels};
use raum::{Attribute, Buffer, Error, PointCloud};

/// splitmix64.
struct Rng(u64);

impl Rng {
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "53 random bits as an f32 in [0, 1)"
    )]
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64) as f32
    }
}

fn cloud(points: &[[f32; 3]]) -> PointCloud {
    PointCloud::new(points.as_flattened().to_vec()).unwrap()
}

fn with(mut c: PointCloud, name: &str, rows: &[[f32; 3]]) -> PointCloud {
    let b = Buffer::new(rows.as_flattened().to_vec(), vec![rows.len(), 3]).unwrap();
    c.set_attribute(name, Attribute::F32(b)).unwrap();
    c
}

fn small(i: usize) -> f32 {
    f32::from(u16::try_from(i).unwrap())
}

/// One point at the center of each of 12 unit voxels along x, all with the same normal.
fn row() -> Vec<[f32; 3]> {
    (0..12).map(|i| [small(i) + 0.5, 0.5, 0.5]).collect()
}

#[test]
fn row_of_voxels_splits_at_the_seed_cells() {
    // Seed cells of side 4 seed voxels 1, 5 and 9 (ties to the lower index); 6 rounds of
    // spatial distance give each the four voxels of its cell.
    let c = with(cloud(&row()), PointCloud::NORMALS, &[[0.0, 0.0, 1.0]; 12]);
    let g = supervoxels(&c, &Supervoxels::new(1.0, 4.0)).unwrap();
    assert_eq!(g.labels, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
    assert_eq!(g.offsets, [0, 3]);
    assert_eq!(
        g.centroids,
        [[2.0, 0.5, 0.5], [6.0, 0.5, 0.5], [10.0, 0.5, 0.5]]
    );
    assert_eq!(g.normals, [[0.0, 0.0, 1.0]; 3]);
    assert_eq!(g.edges, [[0, 1], [1, 2]]);
}

#[test]
fn batches_number_per_segment_and_index_edges_globally() {
    let mut points = row();
    points.extend(row());
    let mut c = PointCloud::batched(points.as_flattened().to_vec(), vec![0, 12, 12, 24]).unwrap();
    c = with(c, PointCloud::NORMALS, &[[0.0, 0.0, 1.0]; 24]);
    let g = supervoxels(&c, &Supervoxels::new(1.0, 4.0)).unwrap();
    let one = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    assert_eq!(g.labels, [one, one].concat());
    assert_eq!(g.offsets, [0, 3, 3, 6]);
    assert_eq!(g.edges, [[0, 1], [1, 2], [3, 4], [4, 5]]);
}

#[test]
fn non_finite_points_empty_clouds_and_errors() {
    let mut points = row();
    points[3] = [f32::NAN, 0.0, 0.0];
    let c = with(cloud(&points), PointCloud::NORMALS, &[[0.0, 0.0, 1.0]; 12]);
    let g = supervoxels(&c, &Supervoxels::new(1.0, 4.0)).unwrap();
    assert_eq!(g.labels[3], -1);
    assert!(g.labels.iter().enumerate().all(|(i, &l)| i == 3 || l >= 0));
    let g = supervoxels(&cloud(&[]), &Supervoxels::new(1.0, 4.0)).unwrap();
    assert_eq!(g.labels, [] as [i32; 0]);
    assert_eq!(g.offsets, [0, 0]);
    let s = Supervoxels::new(1.0, 4.0);
    for bad in [
        Supervoxels::new(0.0, 4.0),
        Supervoxels::new(1.0, 0.5),
        Supervoxels::new(f32::NAN, 4.0),
        Supervoxels::new(1.0, f32::INFINITY),
        Supervoxels {
            spatial_importance: -1.0,
            ..s
        },
        Supervoxels {
            color_importance: f32::NAN,
            ..s
        },
    ] {
        assert!(
            matches!(supervoxels(&c, &bad), Err(Error::Value(_))),
            "{bad:?}"
        );
    }
}

/// Two 1 m squares meeting at a right angle along a line parallel to y, 1 mm noise, away
/// from the origin, towards which voxel normals turn.
fn corner(n: usize) -> (Vec<[f32; 3]>, Vec<usize>) {
    let mut rng = Rng(5);
    let (mut points, mut face) = (Vec::new(), Vec::new());
    for i in 0..n {
        let (u, v, noise) = (rng.unit(), rng.unit(), (rng.unit() - 0.5) * 0.002);
        let point = if i % 2 == 0 {
            [u, v, noise]
        } else {
            [noise, v, u]
        };
        points.push(point.map(|c| c + 3.0));
        face.push(i % 2);
    }
    (points, face)
}

/// The fraction of points whose supervoxel's majority face is another face.
fn leakage(labels: &[i32], truth: &[usize], faces: usize) -> f32 {
    let n = labels
        .iter()
        .max()
        .map_or(0, |&m| m.unsigned_abs() as usize + 1);
    let mut counts = vec![vec![0_usize; faces]; n];
    for (&l, &t) in labels.iter().zip(truth) {
        if l >= 0 {
            counts[l.unsigned_abs() as usize][t] += 1;
        }
    }
    let leaked: usize = counts
        .iter()
        .map(|c| c.iter().sum::<usize>() - c.iter().max().unwrap())
        .sum();
    small(leaked) / small(labels.len())
}

#[test]
fn estimated_normals_keep_supervoxels_on_one_face() {
    let (points, face) = corner(20_000);
    let g = supervoxels(&cloud(&points), &Supervoxels::new(0.02, 0.1)).unwrap();
    assert!(g.labels.iter().all(|&l| l >= 0));
    // About one supervoxel per 0.1 m seed cell on 2 m² of faces.
    assert!(
        (100..=400).contains(&g.centroids.len()),
        "{}",
        g.centroids.len()
    );
    assert!(
        leakage(&g.labels, &face, 2) < 0.01,
        "{}",
        leakage(&g.labels, &face, 2)
    );
    // Normals are unit, and along x or z away from the edge.
    for (n, c) in g.normals.iter().zip(&g.centroids) {
        let len = n.iter().map(|v| v * v).sum::<f32>();
        assert!((len - 1.0).abs() < 1e-5);
        if c[0].max(c[2]) > 3.05 {
            assert!(n[0].abs().max(n[2].abs()) > 0.99, "{n:?} at {c:?}");
        }
    }
    // Every edge joins supervoxels with centroids at most two seed cells apart.
    for &[a, b] in &g.edges {
        let (p, q) = (g.centroids[a as usize], g.centroids[b as usize]);
        let d2: f32 = (0..3).map(|k| (p[k] - q[k]) * (p[k] - q[k])).sum();
        assert!(d2 < 0.2 * 0.2 * 3.0);
        assert!(a < b);
    }
}

#[test]
fn colors_split_a_flat_square() {
    let mut rng = Rng(9);
    let points: Vec<[f32; 3]> = (0..20_000).map(|_| [rng.unit(), rng.unit(), 0.0]).collect();
    // The color boundary at x = 0.53 is off the seed grid.
    let half: Vec<usize> = points.iter().map(|p| usize::from(p[0] > 0.53)).collect();
    let colors: Vec<[f32; 3]> = half
        .iter()
        .map(|&h| {
            if h == 0 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();
    let c = with(cloud(&points), PointCloud::COLORS, &colors);
    let s = Supervoxels::new(0.02, 0.1);
    let plain = supervoxels(&cloud(&points), &s).unwrap();
    let colored = supervoxels(
        &c,
        &Supervoxels {
            color_importance: 1.0,
            ..s
        },
    )
    .unwrap();
    let (before, after) = (
        leakage(&plain.labels, &half, 2),
        leakage(&colored.labels, &half, 2),
    );
    assert!(before > 0.01 && after < before / 2.0, "{before} {after}");
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let (points, _) = corner(20_000);
    let c = PointCloud::batched(points.as_flattened().to_vec(), vec![0, 7000, 20_000]).unwrap();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| supervoxels(&c, &Supervoxels::new(0.02, 0.1)).unwrap())
    };
    let one = run(1);
    for threads in [2, 7] {
        assert_eq!(run(threads), one);
    }
}

#[test]
fn non_finite_given_normals_are_left_out() {
    let mut points = row();
    points.push([0.6, 0.5, 0.5]);
    let mut normals = vec![[0.0, 0.0, 1.0]; 12];
    normals.push([f32::NAN, 0.0, 0.0]);
    let c = with(cloud(&points), PointCloud::NORMALS, &normals);
    let g = supervoxels(&c, &Supervoxels::new(1.0, 4.0)).unwrap();
    assert_eq!(g.labels, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0]);
    assert_eq!(g.normals, [[0.0, 0.0, 1.0]; 3]);
}
