//! Euclidean clusters and region growing on hand-computed cases, degenerate inputs, batches
//! and thread counts, and Euclidean clusters against a brute-force search.
#![cfg(test)]

use raum::features::{CURVATURE, Search, estimate_normals};
use raum::segment::region::{RegionGrowing, UNASSIGNED, euclidean_clusters, region_growing};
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

    #[expect(clippy::cast_possible_truncation, reason = "points are f32")]
    fn points(&mut self, n: usize, scale: f64) -> Vec<[f32; 3]> {
        (0..n)
            .map(|_| [(); 3].map(|()| (scale * self.unit()) as f32))
            .collect()
    }
}

fn cloud(points: &[[f32; 3]]) -> PointCloud {
    PointCloud::new(points.as_flattened().to_vec()).unwrap()
}

fn with_normals(points: &[[f32; 3]], normals: &[[f32; 3]], curvature: &[f32]) -> PointCloud {
    set_normals(cloud(points), normals, curvature)
}

fn set_normals(mut c: PointCloud, normals: &[[f32; 3]], curvature: &[f32]) -> PointCloud {
    let n = normals.len();
    let normals = Buffer::new(normals.as_flattened().to_vec(), vec![n, 3]).unwrap();
    c.set_attribute(PointCloud::NORMALS, Attribute::F32(normals))
        .unwrap();
    let curvature = Buffer::new(curvature.to_vec(), vec![n]).unwrap();
    c.set_attribute(CURVATURE, Attribute::F32(curvature))
        .unwrap();
    c
}

/// A small count as f32.
fn small(i: usize) -> f32 {
    f32::from(u16::try_from(i).unwrap())
}

fn line(n: usize) -> Vec<[f32; 3]> {
    (0..n).map(|i| [small(i), 0.0, 0.0]).collect()
}

/// The same partition, labels as in `expected` up to their names.
fn same_partition(a: &[i32], b: &[i32]) -> bool {
    let mut map = std::collections::HashMap::new();
    let mut inv = std::collections::HashMap::new();
    a.len() == b.len()
        && a.iter().zip(b).all(|(&x, &y)| {
            (x == UNASSIGNED) == (y == UNASSIGNED)
                && *map.entry(x).or_insert(y) == y
                && *inv.entry(y).or_insert(x) == x
        })
}

#[test]
fn euclidean_clusters_by_size_then_index_with_inclusive_tolerance() {
    // Groups {0, 1, 2} (spacing exactly 1), {10, 11}, {20, 21, 22, 23}, {30} and {40, 41, 42}.
    let xs = [0, 1, 2, 10, 11, 20, 21, 22, 23, 30, 40, 41, 42];
    let points: Vec<[f32; 3]> = xs.iter().map(|&x| [small(x), 0.0, 0.0]).collect();
    let c = cloud(&points);
    let labels = euclidean_clusters(&c, 1.0, 1, usize::MAX).unwrap();
    assert_eq!(labels, [1, 1, 1, 3, 3, 0, 0, 0, 0, 4, 2, 2, 2]);
    let labels = euclidean_clusters(&c, 1.0, 2, 3).unwrap();
    assert_eq!(labels, [0, 0, 0, 2, 2, -1, -1, -1, -1, -1, 1, 1, 1]);
    let labels = euclidean_clusters(&c, 0.999, 1, usize::MAX).unwrap();
    assert!((0..13).all(|l| labels.contains(&l)));
    // Coincident points join at tolerance 0.
    let c = cloud(&[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 4.0]]);
    assert_eq!(
        euclidean_clusters(&c, 0.0, 1, usize::MAX).unwrap(),
        [0, 0, 1]
    );
}

#[test]
fn euclidean_clusters_match_brute_force_components() {
    let points = Rng(7).points(800, 10.0);
    let c = cloud(&points);
    let tol = 0.6_f32;
    // Breadth-first search over the brute-force graph with the same f32 distance.
    let mut reference = vec![UNASSIGNED; points.len()];
    let mut next = 0;
    for s in 0..points.len() {
        if reference[s] != UNASSIGNED {
            continue;
        }
        reference[s] = next;
        let mut queue = vec![s];
        while let Some(i) = queue.pop() {
            for j in 0..points.len() {
                if reference[j] == UNASSIGNED
                    && raum::spatial::dist2(&points[i], &points[j]) <= tol * tol
                {
                    reference[j] = next;
                    queue.push(j);
                }
            }
        }
        next += 1;
    }
    let labels = euclidean_clusters(&c, tol, 1, usize::MAX).unwrap();
    assert!(same_partition(&labels, &reference));
    assert!(
        next > 20 && next < 700,
        "{next} components: pick another tolerance"
    );
    // Sizes never increase with the label.
    let size = |l: i32| labels.iter().filter(|&&x| x == l).count();
    assert!((1..next).all(|l| size(l - 1) >= size(l)));
}

#[test]
fn euclidean_clusters_skip_non_finite_points_and_handle_empty_clouds() {
    let c = cloud(&[
        [0.0, 0.0, 0.0],
        [f32::NAN, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [f32::INFINITY, 0.0, 0.0],
    ]);
    assert_eq!(
        euclidean_clusters(&c, 1.0, 1, usize::MAX).unwrap(),
        [0, -1, 0, -1]
    );
    assert_eq!(
        euclidean_clusters(&cloud(&[]), 1.0, 1, usize::MAX).unwrap(),
        [] as [i32; 0]
    );
    assert!(matches!(
        euclidean_clusters(&c, -1.0, 1, 2),
        Err(Error::Value(_))
    ));
    assert!(matches!(
        euclidean_clusters(&c, f32::NAN, 1, 2),
        Err(Error::Value(_))
    ));
    assert!(matches!(
        euclidean_clusters(&c, 1.0, 3, 2),
        Err(Error::Value(_))
    ));
}

#[test]
fn batch_segments_are_clustered_on_their_own() {
    // The same position in both segments must not join them.
    let points = [
        [0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [5.5, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0],
    ];
    let c = PointCloud::batched(points.as_flattened().to_vec(), vec![0, 3, 3, 5]).unwrap();
    assert_eq!(
        euclidean_clusters(&c, 1.0, 1, usize::MAX).unwrap(),
        [1, 0, 0, 0, 0]
    );
    let b = set_normals(c, &[[0.0, 0.0, 1.0]; 5], &[0.0; 5]);
    let settings = RegionGrowing {
        k: 5,
        ..RegionGrowing::default()
    };
    assert_eq!(region_growing(&b, &settings).unwrap(), [0, 0, 0, 0, 0]);
}

/// Unit normals in the xz plane turning by `step_deg` per point.
fn turning(n: usize, step_deg: f32) -> Vec<[f32; 3]> {
    (0..n)
        .map(|i| {
            let a = (small(i) * step_deg).to_radians();
            [a.sin(), 0.0, a.cos()]
        })
        .collect()
}

#[test]
fn smooth_mode_compares_with_the_growing_point_else_with_the_first() {
    let c = with_normals(&line(9), &turning(9, 12.0), &[0.0; 9]);
    let smooth = RegionGrowing {
        k: 3,
        ..RegionGrowing::default()
    };
    assert_eq!(region_growing(&c, &smooth).unwrap(), [0; 9]);
    let first = RegionGrowing {
        smooth_mode: false,
        ..smooth
    };
    assert_eq!(
        region_growing(&c, &first).unwrap(),
        [0, 0, 0, 1, 1, 1, 2, 2, 2]
    );
    // Normals are unoriented: flipping one changes nothing.
    let mut normals = turning(9, 12.0);
    normals[4] = normals[4].map(|v| -v);
    let c = with_normals(&line(9), &normals, &[0.0; 9]);
    assert_eq!(
        region_growing(&c, &first).unwrap(),
        [0, 0, 0, 1, 1, 1, 2, 2, 2]
    );
    // 90 degrees joins even exactly perpendicular normals.
    let all = RegionGrowing {
        angle_deg: 90.0,
        ..first
    };
    let normals: Vec<[f32; 3]> = (0..9).map(|i| [0.0, 0.0, 1.0 - small(i % 2)]).collect();
    let normals: Vec<[f32; 3]> = normals.iter().map(|n| [1.0 - n[2], 0.0, n[2]]).collect();
    let c = with_normals(&line(9), &normals, &[0.0; 9]);
    assert_eq!(region_growing(&c, &all).unwrap(), [0; 9]);
    let below = RegionGrowing {
        angle_deg: 89.9,
        ..first
    };
    assert_eq!(
        region_growing(&c, &below).unwrap(),
        [0, 1, 0, 2, 3, 4, 5, 6, 7]
    );
}

#[test]
fn curved_points_join_but_do_not_grow_and_seeds_go_by_curvature() {
    let normals = [[0.0, 0.0, 1.0]; 9];
    let mut curvature = [0.0; 9];
    curvature[2] = 0.5;
    let c = with_normals(&line(9), &normals, &curvature);
    let s = RegionGrowing {
        k: 3,
        ..RegionGrowing::default()
    };
    assert_eq!(region_growing(&c, &s).unwrap(), [0, 0, 0, 1, 1, 1, 1, 1, 1]);
    let off = RegionGrowing {
        curvature_threshold: None,
        ..s
    };
    assert_eq!(region_growing(&c, &off).unwrap(), [0; 9]);
    // The lowest curvature starts the first region.
    let curvature = [0.04, 0.03, 0.5, 0.0, 0.01, 0.02, 0.02, 0.02, 0.02];
    let c = with_normals(&line(9), &normals, &curvature);
    assert_eq!(region_growing(&c, &s).unwrap(), [1, 1, 0, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn off_plane_points_join_but_do_not_grow() {
    let mut points = line(9);
    points[2][2] = 0.3;
    let normals = [[0.0, 0.0, 1.0]; 9];
    let c = with_normals(&points, &normals, &[0.0; 9]);
    let s = RegionGrowing {
        k: 3,
        curvature_threshold: None,
        residual_threshold: Some(0.2),
        ..RegionGrowing::default()
    };
    // Point 2 is 0.3 off the plane of 1, so it joins region 0 but does not grow it to 3.
    assert_eq!(region_growing(&c, &s).unwrap(), [0, 0, 0, 1, 1, 1, 1, 1, 1]);
}

#[test]
fn sizes_and_invalid_points() {
    let mut normals = [[0.0, 0.0, 1.0]; 9];
    normals[3] = [0.0; 3];
    normals[6] = [f32::NAN, 0.0, 1.0];
    let mut points = line(9);
    points[8] = [f32::NAN; 3];
    let c = with_normals(&points, &normals, &[0.0; 9]);
    let s = RegionGrowing {
        k: 3,
        ..RegionGrowing::default()
    };
    // Invalid points 3, 6 and 8 split the line into {0, 1, 2}, {4, 5} and {7}.
    assert_eq!(
        region_growing(&c, &s).unwrap(),
        [0, 0, 0, -1, 1, 1, -1, 2, -1]
    );
    let sized = RegionGrowing {
        min_size: 2,
        max_size: 2,
        ..s
    };
    assert_eq!(
        region_growing(&c, &sized).unwrap(),
        [-1, -1, -1, -1, 0, 0, -1, -1, -1]
    );
    let empty = with_normals(&[], &[], &[]);
    assert_eq!(region_growing(&empty, &s).unwrap(), [] as [i32; 0]);
}

#[test]
fn region_growing_checks_its_inputs() {
    let p = line(4);
    let s = RegionGrowing::default();
    assert!(matches!(
        region_growing(&cloud(&p), &s),
        Err(Error::Value(_))
    ));
    let mut no_curvature = cloud(&p);
    no_curvature
        .set_attribute(
            PointCloud::NORMALS,
            Attribute::F32(Buffer::new([0.0, 0.0, 1.0].repeat(4), vec![4, 3]).unwrap()),
        )
        .unwrap();
    assert!(matches!(
        region_growing(&no_curvature, &s),
        Err(Error::Value(_))
    ));
    let none = RegionGrowing {
        curvature_threshold: None,
        ..s
    };
    assert_eq!(region_growing(&no_curvature, &none).unwrap(), [0; 4]);
    let c = with_normals(&p, &[[0.0, 0.0, 1.0]; 4], &[0.0; 4]);
    for bad in [
        RegionGrowing { k: 0, ..s },
        RegionGrowing {
            angle_deg: -1.0,
            ..s
        },
        RegionGrowing {
            angle_deg: f32::NAN,
            ..s
        },
        RegionGrowing {
            curvature_threshold: Some(f32::NAN),
            ..s
        },
        RegionGrowing {
            residual_threshold: Some(0.0),
            ..s
        },
        RegionGrowing {
            min_size: 3,
            max_size: 2,
            ..s
        },
    ] {
        assert!(
            matches!(region_growing(&c, &bad), Err(Error::Value(_))),
            "{bad:?}"
        );
    }
}

#[expect(clippy::cast_possible_truncation, reason = "points are f32")]
/// Two 1 m squares meeting at a right angle along the y axis, 0.05 m spacing, with jitter.
fn corner() -> (Vec<[f32; 3]>, Vec<usize>) {
    let mut rng = Rng(3);
    let (mut points, mut truth) = (Vec::new(), Vec::new());
    for face in 0..2 {
        for i in 1..=20 {
            for j in 0..20 {
                let (u, v) = (small(i) * 0.05, small(j) * 0.05);
                let e = (rng.unit() as f32 - 0.5) * 0.002;
                points.push(if face == 0 { [u, v, e] } else { [e, v, u] });
                truth.push(face);
            }
        }
    }
    (points, truth)
}

#[test]
fn corner_splits_into_its_two_faces() {
    let (points, truth) = corner();
    let mut c = cloud(&points);
    estimate_normals(&mut c, Search::Knn(10)).unwrap();
    let s = RegionGrowing {
        k: 10,
        min_size: 50,
        ..RegionGrowing::default()
    };
    let labels = region_growing(&c, &s).unwrap();
    assert_eq!(labels.iter().max(), Some(&1));
    // Away from the edge every point has its face's label.
    for face in 0..2 {
        let inner: Vec<i32> = (0..points.len())
            .filter(|&i| truth[i] == face && points[i][2 * face] > 0.2)
            .map(|i| labels[i])
            .collect();
        assert!(inner.iter().all(|&l| l == inner[0] && l != UNASSIGNED));
    }
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let points = Rng(11).points(20_000, 5.0);
    let mut c = PointCloud::batched(points.as_flattened().to_vec(), vec![0, 7000, 20_000]).unwrap();
    estimate_normals(&mut c, Search::Knn(10)).unwrap();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                (
                    euclidean_clusters(&c, 0.12, 1, usize::MAX).unwrap(),
                    region_growing(
                        &c,
                        &RegionGrowing {
                            k: 10,
                            ..RegionGrowing::default()
                        },
                    )
                    .unwrap(),
                )
            })
    };
    let one = run(1);
    assert!(one.0.iter().any(|&l| l > 10));
    assert!(one.1.iter().any(|&l| l > 10));
    for threads in [2, 7] {
        assert_eq!(run(threads), one);
    }
}
