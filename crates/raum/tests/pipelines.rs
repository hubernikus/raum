//! Pose graph optimization on synthetic graphs with noise and outlier loop closures, the
//! information matrix of known correspondences, and multi-scan registration of synthetic scans.
#![cfg(test)]

use raum::features::{Search, estimate_normals};
use raum::nalgebra::{Isometry3, Matrix6, Point3, Translation3, UnitQuaternion, Vector3, Vector6};
use raum::pipelines::{
    MultiwaySettings, OptimizationSettings, PoseGraph, PoseGraphEdge, global_optimization,
    information_matrix, multiway_registration,
};
use raum::{Error, PointCloud, Transform};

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
        let (u, v) = (1.0 - self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    /// A pose with Gaussian rotation vector and translation of the given deviations.
    fn pose(&mut self, rot: f64, trans: f64) -> Isometry3<f64> {
        let r = Vector3::new(self.normal(), self.normal(), self.normal()) * rot;
        let t = Vector3::new(self.normal(), self.normal(), self.normal()) * trans;
        Isometry3::from_parts(Translation3::from(t), UnitQuaternion::from_scaled_axis(r))
    }
}

/// The rotation angle in radians and translation distance between two poses.
fn error(a: &Isometry3<f64>, b: &Isometry3<f64>) -> (f64, f64) {
    let d = a.inverse() * b;
    (d.rotation.angle(), d.translation.vector.norm())
}

fn info(scale: f64) -> Matrix6<f64> {
    Matrix6::identity() * scale
}

/// A ring of `n` ground-truth poses, odometry edges between neighbors with noise, and loop
/// closures from every node to the ones 2 and 3 ahead: exact ones and, every third, an
/// outlier. Returns the truth, the graph (nodes chained along the noisy odometry) and which
/// edges are outliers.
fn ring(rng: &mut Rng, n: usize) -> (Vec<Isometry3<f64>>, PoseGraph, Vec<bool>) {
    let truth: Vec<Isometry3<f64>> = (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * f64::from(u32::try_from(i).unwrap()) / 8.0;
            Isometry3::new(
                Vector3::new(3.0 * a.cos(), 3.0 * a.sin(), 0.1 * a),
                Vector3::z() * a,
            )
        })
        .collect();
    let rel = |i: usize, j: usize| truth[j].inverse() * truth[i];
    let mut edges = Vec::new();
    let mut outlier = Vec::new();
    let mut nodes = vec![truth[0]];
    for i in 0..n {
        for gap in 1..=3 {
            let j = i + gap;
            if j >= n {
                break;
            }
            let uncertain = gap > 1;
            let bad = uncertain && (i + gap) % 3 == 0;
            let noise = if bad {
                rng.pose(0.5, 1.0)
            } else {
                rng.pose(0.002, 0.01)
            };
            let x = noise * rel(i, j);
            if gap == 1 {
                let next = nodes[i] * x.inverse();
                nodes.push(next);
            }
            edges.push(PoseGraphEdge::new(i, j, x, info(1000.0), uncertain));
            outlier.push(bad);
        }
    }
    (truth, PoseGraph { nodes, edges }, outlier)
}

#[test]
fn consistent_graph_is_solved_exactly() {
    let mut rng = Rng(1);
    let truth: Vec<_> = (0..6).map(|_| rng.pose(0.5, 2.0)).collect();
    let mut edges = Vec::new();
    for i in 0..6 {
        for j in i + 1..6 {
            edges.push(PoseGraphEdge::new(
                i,
                j,
                truth[j].inverse() * truth[i],
                info(500.0),
                false,
            ));
        }
    }
    let nodes = truth
        .iter()
        .enumerate()
        .map(|(i, p)| if i == 0 { *p } else { p * rng.pose(0.05, 0.1) })
        .collect();
    let settings = OptimizationSettings {
        reference_node: Some(0),
        ..OptimizationSettings::default()
    };
    let out = global_optimization(&PoseGraph { nodes, edges }, &settings).unwrap();
    assert_eq!(out.edges.len(), 15);
    for (p, t) in out.nodes.iter().zip(&truth) {
        let (r, d) = error(p, t);
        // Not exact: the default criteria stop at a relative change of 1e-6.
        assert!(r < 1e-7 && d < 1e-6, "{r} {d}");
    }
}

#[test]
fn outlier_loop_closures_are_pruned() {
    let mut rng = Rng(7);
    let (truth, graph, outlier) = ring(&mut rng, 16);
    let settings = OptimizationSettings {
        reference_node: Some(0),
        ..OptimizationSettings::default()
    };
    let out = global_optimization(&graph, &settings).unwrap();
    let kept = |e: &PoseGraphEdge| {
        out.edges
            .iter()
            .any(|k| k.source == e.source && k.target == e.target)
    };
    for (e, &bad) in graph.edges.iter().zip(&outlier) {
        assert_eq!(kept(e), !bad, "edge {} -> {}", e.source, e.target);
    }
    for e in &out.edges {
        assert!(!e.uncertain || e.confidence > 0.25);
    }
    assert_eq!(out.nodes[0], graph.nodes[0]);
    let clean = PoseGraph {
        nodes: graph.nodes.clone(),
        edges: graph
            .edges
            .iter()
            .zip(&outlier)
            .filter(|(_, bad)| !**bad)
            .map(|(e, _)| *e)
            .collect(),
    };
    let oracle = global_optimization(&clean, &settings).unwrap();
    for ((p, o), t) in out.nodes.iter().zip(&oracle.nodes).zip(&truth) {
        let (r, d) = error(p, o);
        // Both runs stop at the 1e-6 relative criteria, far below the 2e-3 rad edge noise.
        assert!(r < 1e-4 && d < 1e-4, "{r} {d}");
        assert!(error(p, t).1 < 0.1);
    }
}

#[test]
fn certain_outliers_are_never_pruned() {
    let mut rng = Rng(7);
    let (_, mut graph, outlier) = ring(&mut rng, 16);
    for e in &mut graph.edges {
        e.uncertain = false;
    }
    let out = global_optimization(&graph, &OptimizationSettings::default()).unwrap();
    assert_eq!(out.edges.len(), graph.edges.len());
    assert!(outlier.iter().any(|&b| b));
    assert!(
        out.edges
            .iter()
            .all(|e| e.confidence.total_cmp(&1.0).is_eq())
    );
}

#[test]
fn optimization_does_not_depend_on_the_thread_count() {
    let mut rng = Rng(3);
    let (_, graph, _) = ring(&mut rng, 24);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| global_optimization(&graph, &OptimizationSettings::default()).unwrap())
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn trivial_graphs() {
    let s = OptimizationSettings::default();
    assert_eq!(
        global_optimization(&PoseGraph::default(), &s).unwrap(),
        PoseGraph::default()
    );
    let one = PoseGraph {
        nodes: vec![Isometry3::translation(1.0, 2.0, 3.0)],
        edges: vec![],
    };
    assert_eq!(global_optimization(&one, &s).unwrap(), one);
}

#[test]
fn invalid_graphs_and_settings_are_rejected() {
    let s = OptimizationSettings::default();
    let id = Isometry3::identity();
    let graph = |edges| PoseGraph {
        nodes: vec![id; 3],
        edges,
    };
    let edge = |a, b| PoseGraphEdge::new(a, b, id, info(1.0), false);
    let value = |g: &PoseGraph, s: &OptimizationSettings| {
        matches!(global_optimization(g, s), Err(Error::Value(_)))
    };
    assert!(value(&graph(vec![edge(0, 3)]), &s));
    assert!(value(&graph(vec![edge(0, 1)]), &s), "node 2 is unreachable");
    let mut nan = edge(0, 1);
    nan.information[(2, 2)] = f64::NAN;
    assert!(value(&graph(vec![nan, edge(1, 2)]), &s));
    let mut conf = edge(0, 1);
    conf.confidence = 1.5;
    assert!(value(&graph(vec![conf, edge(1, 2)]), &s));
    let ok = graph(vec![edge(0, 1), edge(1, 2)]);
    assert!(global_optimization(&ok, &s).is_ok());
    for bad in [
        OptimizationSettings {
            reference_node: Some(3),
            ..s
        },
        OptimizationSettings {
            edge_prune_threshold: 1.5,
            ..s
        },
        OptimizationSettings {
            max_correspondence_distance: f64::NAN,
            ..s
        },
        OptimizationSettings {
            lower_scale_factor: 0.9,
            ..s
        },
    ] {
        assert!(value(&ok, &bad));
    }
}

fn cloud(points: &[[f64; 3]]) -> PointCloud {
    #[expect(clippy::cast_possible_truncation, reason = "test data fits f32")]
    let data = points.iter().flatten().map(|&v| v as f32).collect();
    PointCloud::new(data).unwrap()
}

/// `Σ JᵀJ` with `J = [-[q]×, I]`, written out as `Open3D` does.
fn expected_information(targets: &[[f64; 3]]) -> Matrix6<f64> {
    let mut gtg = Matrix6::zeros();
    for &[x, y, z] in targets {
        for row in [
            [0.0, z, -y, 1.0, 0.0, 0.0],
            [-z, 0.0, x, 0.0, 1.0, 0.0],
            [y, -x, 0.0, 0.0, 0.0, 1.0],
        ] {
            let g = Vector6::from(row);
            gtg += g * g.transpose();
        }
    }
    gtg
}

#[test]
fn information_matrix_sums_the_matched_target_points() {
    let target = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
    ];
    // Shifted by 0.1 along x, with one point too far and one NaN.
    let source = [
        [-0.1, 0.0, 0.0],
        [0.9, 0.0, 0.0],
        [-0.1, 2.0, 0.0],
        [5.0, 5.0, 5.0],
        [f64::NAN, 0.0, 0.0],
    ];
    let tf = Transform::translation(0.1, 0.0, 0.0);
    let info = information_matrix(&cloud(&source), &cloud(&target), &[tf], 0.05).unwrap();
    let want = expected_information(&target[..3]);
    assert!((info[0] - want).amax() < 1e-6, "{}", info[0]);
    assert!((info[0][(5, 5)] - 3.0).abs() < 1e-12);
    let none = information_matrix(
        &cloud(&source),
        &cloud(&target),
        &[Transform::identity()],
        0.05,
    )
    .unwrap();
    assert_eq!(none[0], Matrix6::zeros());
    assert!(matches!(
        information_matrix(&cloud(&source), &cloud(&target), &[tf], 0.0),
        Err(Error::Value(_))
    ));
}

#[test]
fn information_matrix_per_segment() {
    let a = [[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]];
    let b = [[0.0, 0.0, 1.0]];
    let both = PointCloud::from_clouds([&cloud(&a), &cloud(&b)]).unwrap();
    let info = information_matrix(&both, &both, &[Transform::identity()], 0.01).unwrap();
    assert_eq!(info.len(), 2);
    assert!((info[0] - expected_information(&a)).amax() < 1e-6);
    assert!((info[1] - expected_information(&b)).amax() < 1e-6);
}

/// Points on the inside of a room with two boxes in it, so that every scan constrains all six
/// degrees of freedom.
fn room(rng: &mut Rng, n: usize) -> Vec<[f64; 3]> {
    let boxes = [
        ([0.0, 0.0, 1.0], [3.0, 2.0, 1.0]),
        ([1.0, 0.5, 0.3], [0.4, 0.3, 0.3]),
        ([-1.2, -0.6, 0.5], [0.3, 0.5, 0.5]),
    ];
    (0..n)
        .map(|k| {
            let (center, half) = boxes[if k % 4 == 0 { 1 + (k / 4) % 2 } else { 0 }];
            let pick = rng.unit();
            let axis = if pick < 1.0 / 3.0 {
                0
            } else if pick < 2.0 / 3.0 {
                1
            } else {
                2
            };
            let mut point = [0.0; 3];
            for (dim, v) in point.iter_mut().enumerate() {
                *v = center[dim] + (2.0 * rng.unit() - 1.0) * half[dim];
            }
            let side = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
            point[axis] = center[axis] + side * half[axis];
            point
        })
        .collect()
}

#[test]
fn multiway_registration_recovers_the_scan_poses() {
    let mut rng = Rng(11);
    let world = room(&mut rng, 40_000);
    let truth: Vec<Isometry3<f64>> = (0..5)
        .map(|i| {
            let a = 0.3 * f64::from(i);
            Isometry3::new(Vector3::new(0.3 * a, 0.1 * a, 1.0), Vector3::z() * a)
        })
        .collect();
    let scans: Vec<PointCloud> = truth
        .iter()
        .map(|t| {
            let inv = t.inverse();
            let pts: Vec<[f64; 3]> = world
                .iter()
                .filter(|_| rng.unit() < 0.5)
                .map(|p| {
                    let q = inv * Point3::from(*p);
                    [q.x, q.y, q.z]
                })
                .collect();
            let mut c = cloud(&pts);
            estimate_normals(&mut c, Search::Knn(10)).unwrap();
            c
        })
        .collect();
    let init: Vec<Isometry3<f64>> = truth
        .iter()
        .enumerate()
        .map(|(i, t)| if i == 0 { *t } else { t * rng.pose(0.02, 0.05) })
        .collect();
    let mut settings = MultiwaySettings::default();
    settings.icp.max_correspondence_distance = 0.05;
    settings.icp.max_iterations = 50;
    settings.coarse_distance = Some(0.3);
    let refs: Vec<&PointCloud> = scans.iter().collect();
    let out = multiway_registration(&refs, &init, &settings).unwrap();
    assert_eq!(out.nodes.len(), 5);
    assert_eq!(out.nodes[0], truth[0]);
    assert_eq!(out.edges.len(), 10);
    for (p, t) in out.nodes.iter().zip(&truth) {
        let (r, d) = error(p, t);
        assert!(r < 2e-3 && d < 5e-3, "{r} {d}");
    }
    assert!(matches!(
        multiway_registration(&refs, &init[..2], &settings),
        Err(Error::Shape(_))
    ));
}

#[test]
fn multiway_of_no_or_one_scan() {
    let s = MultiwaySettings::default();
    assert_eq!(
        multiway_registration(&[], &[], &s).unwrap(),
        PoseGraph::default()
    );
    let mut c = cloud(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    c.set_attribute(
        PointCloud::NORMALS,
        raum::Attribute::F32(raum::Buffer::new([0.0, 0.0, 1.0].repeat(3), vec![3, 3]).unwrap()),
    )
    .unwrap();
    let out = multiway_registration(&[&c], &[], &s).unwrap();
    assert_eq!(out.nodes, vec![Isometry3::identity()]);
}
