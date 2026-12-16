//! Voxel downsampling, outlier removal and cropping on hand-computed cases, degenerate inputs,
//! batches, thread counts and against `Open3D` and `small_gicp` fixtures.
#![cfg(test)]

use std::f32::consts::FRAC_PI_4;

use raum::filter::{
    VoxelPoints, crop_box, crop_oriented_box, remove_radius_outliers, remove_statistical_outliers,
    voxel_downsample,
};
use raum::nalgebra::{Isometry3, Vector3};
use raum::{Attribute, Buffer, Error, PointCloud, Transform};

/// splitmix64, as `filter_fixtures.py`.
struct Rng(u64);

impl Rng {
    /// Uniform in [0, 1) from the top 53 bits.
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

    /// `n` rows of `lo + scale * unit()` rounded to f32, row-major.
    #[expect(clippy::cast_possible_truncation, reason = "the fixtures store f32")]
    fn rows(&mut self, n: usize, width: usize, lo: f64, scale: f64) -> Vec<f32> {
        (0..n * width)
            .map(|_| (lo + scale * self.unit()) as f32)
            .collect()
    }
}

fn cloud(points: &[[f32; 3]]) -> PointCloud {
    PointCloud::new(points.as_flattened().to_vec()).unwrap()
}

fn positions(c: &PointCloud) -> &[[f32; 3]] {
    c.positions().as_slice().unwrap().as_chunks().0
}

fn f32s<'a>(c: &'a PointCloud, name: &str) -> &'a [f32] {
    match c.attribute(name) {
        Some(Attribute::F32(b)) => b.as_slice().unwrap(),
        _ => panic!("no f32 attribute {name}"),
    }
}

fn i32s<'a>(c: &'a PointCloud, name: &str) -> &'a [i32] {
    match c.attribute(name) {
        Some(Attribute::I32(b)) => b.as_slice().unwrap(),
        _ => panic!("no i32 attribute {name}"),
    }
}

fn set_f32(c: &mut PointCloud, name: &str, data: Vec<f32>, row: &[usize]) {
    let shape = [&[c.len()], row].concat();
    c.set_attribute(name, Attribute::F32(Buffer::new(data, shape).unwrap()))
        .unwrap();
}

fn set_i32(c: &mut PointCloud, name: &str, data: Vec<i32>, row: &[usize]) {
    let shape = [&[c.len()], row].concat();
    c.set_attribute(name, Attribute::I32(Buffer::new(data, shape).unwrap()))
        .unwrap();
}

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

fn groups(g: &VoxelPoints) -> Vec<Vec<u32>> {
    g.offsets
        .windows(2)
        .map(|w| g.indices[w[0]..w[1]].to_vec())
        .collect()
}

#[test]
fn voxel_centroids_in_first_point_order() {
    let c = cloud(&[
        [0.6, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [0.9, 0.3, 0.2],
        [-0.1, 0.0, 0.0],
        [0.3, 0.2, 0.4],
    ]);
    let (down, g) = voxel_downsample(&c, 0.5).unwrap();
    assert_eq!(groups(&g), [vec![0, 2], vec![1, 4], vec![3]]);
    assert_eq!(down.offsets(), &[0, 3]);
    assert!(close(
        positions(&down).as_flattened(),
        &[0.75, 0.2, 0.15, 0.2, 0.15, 0.25, -0.1, 0.0, 0.0],
        1e-7
    ));
}

#[test]
fn voxel_boundaries_are_floor_from_the_origin() {
    // 0.5 is the first point of voxel 1, -0.5 the first of voxel -1.
    let c = cloud(&[[0.5, 0.0, 0.0], [0.499_999_97, 0.0, 0.0], [-0.5, 0.0, 0.0]]);
    let (_, g) = voxel_downsample(&c, 0.5).unwrap();
    assert_eq!(groups(&g), [vec![0], vec![1], vec![2]]);
}

#[test]
fn voxel_centroid_is_accumulated_in_f64() {
    // In f32, adding 0.25 to 1e7 rounds away entirely; the f64 mean keeps it.
    let mut pts = vec![[1.0e7_f32, 0.0, 0.0]];
    pts.extend(std::iter::repeat_n([1.0e7 + 1.0, 0.0, 0.0], 3));
    let (down, _) = voxel_downsample(&cloud(&pts), 100.0).unwrap();
    assert!((f64::from(positions(&down)[0][0]) - 1.0e7 - 0.75).abs() < 0.5);
    assert!(positions(&down)[0][0] > 1.0e7);
}

#[test]
fn voxel_aggregates_every_attribute() {
    let mut c = cloud(&[
        [0.1, 0.1, 0.1],
        [0.2, 0.2, 0.2],
        [0.3, 0.3, 0.3],
        [5.1, 0.1, 0.1],
        [5.2, 0.1, 0.1],
        [9.1, 0.0, 0.0],
        [9.2, 0.0, 0.0],
    ]);
    #[rustfmt::skip]
    let normals = vec![
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, f32::NAN, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
        f32::NAN, f32::NAN, f32::NAN, 0.0, f32::NAN, 0.0,
    ];
    set_f32(&mut c, PointCloud::NORMALS, normals, &[3]);
    let colors = (0..21_u8).map(|v| f32::from(v) / 20.0).collect();
    set_f32(&mut c, PointCloud::COLORS, colors, &[3]);
    let covs = (0..63_u8).map(f32::from).collect();
    set_f32(&mut c, PointCloud::COVARIANCES, covs, &[3, 3]);
    set_i32(&mut c, PointCloud::LABELS, vec![4, 2, 4, 7, 3, -1, -1], &[]);
    set_i32(
        &mut c,
        "pairs",
        vec![1, 2, 0, 9, 1, 2, 5, 5, 4, 4, 0, 0, 0, 0],
        &[2],
    );
    set_f32(&mut c, "feat", (0..14_u8).map(f32::from).collect(), &[2]);
    set_f32(&mut c, "none", vec![], &[0]);

    let (down, _) = voxel_downsample(&c, 1.0).unwrap();
    assert_eq!(down.len(), 3);
    let s = std::f32::consts::FRAC_1_SQRT_2;
    // The NaN normal is skipped, opposite normals cancel to zero, NaN-only sums give zero.
    assert!(close(
        f32s(&down, PointCloud::NORMALS),
        &[s, s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        1e-7
    ));
    let mean = |rows: &[usize], col: usize, width: usize, f: fn(u8) -> f32| {
        rows.iter()
            .map(|&r| f(u8::try_from(r * width + col).unwrap()))
            .sum::<f32>()
            / f32::from(u8::try_from(rows.len()).unwrap())
    };
    let voxels = [vec![0, 1, 2], vec![3, 4], vec![5, 6]];
    let expect = |width: usize, f: fn(u8) -> f32| -> Vec<f32> {
        voxels
            .iter()
            .flat_map(|v| (0..width).map(move |c| mean(v, c, width, f)))
            .collect()
    };
    assert!(close(
        f32s(&down, PointCloud::COLORS),
        &expect(3, |v| f32::from(v) / 20.0),
        1e-6
    ));
    assert!(close(
        f32s(&down, PointCloud::COVARIANCES),
        &expect(9, f32::from),
        1e-5
    ));
    assert_eq!(
        down.attribute(PointCloud::COVARIANCES).unwrap().shape(),
        &[3, 3, 3]
    );
    assert!(close(f32s(&down, "feat"), &expect(2, f32::from), 1e-6));
    // Majority, then the smallest on ties: 4 wins, 3 beats 7, -1 is unanimous.
    assert_eq!(i32s(&down, PointCloud::LABELS), &[4, 3, -1]);
    // Rows vote as a whole: [1, 2] twice beats [0, 9]; [4, 4] beats [5, 5] on the tie.
    assert_eq!(i32s(&down, "pairs"), &[1, 2, 4, 4, 0, 0]);
    assert_eq!(down.attribute("none").unwrap().shape(), &[3, 0]);
}

#[test]
fn voxel_batches_never_mix_segments() {
    let p = [0.1, 0.1, 0.1, 0.2, 0.2, 0.2];
    let all = [&p[..], &p[..3], &p[..]].concat();
    let c = PointCloud::batched(all, vec![0, 2, 2, 3, 5]).unwrap();
    let (down, g) = voxel_downsample(&c, 1.0).unwrap();
    assert_eq!(down.offsets(), &[0, 1, 1, 2, 3]);
    assert_eq!(groups(&g), [vec![0, 1], vec![2], vec![3, 4]]);
    assert!(close(
        positions(&down).as_flattened(),
        &[0.15, 0.15, 0.15, 0.1, 0.1, 0.1, 0.15, 0.15, 0.15],
        1e-7
    ));
}

#[test]
fn voxel_degenerate_inputs() {
    let empty = PointCloud::new(vec![]).unwrap();
    let (down, g) = voxel_downsample(&empty, 1.0).unwrap();
    assert!(down.is_empty());
    assert_eq!(down.offsets(), &[0, 0]);
    assert_eq!(g.offsets, [0]);

    let one = cloud(&[[0.1, 0.2, 0.3], [0.3, 0.2, 0.1], [0.2, 0.2, 0.2]]);
    let (down, g) = voxel_downsample(&one, 10.0).unwrap();
    assert_eq!(groups(&g), [vec![0, 1, 2]]);
    assert!(close(
        positions(&down).as_flattened(),
        &[0.2, 0.2, 0.2],
        1e-7
    ));

    // Non-finite points are skipped and traced nowhere.
    let nan = cloud(&[
        [f32::NAN, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.0, f32::INFINITY, 0.0],
    ]);
    let (down, g) = voxel_downsample(&nan, 1.0).unwrap();
    assert_eq!(groups(&g), [vec![1]]);
    assert_eq!(down.len(), 1);

    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(voxel_downsample(&one, bad), Err(Error::Value(_))));
    }
    let far = cloud(&[[0.0; 3], [3.0e9, 0.0, 0.0]]);
    assert!(matches!(voxel_downsample(&far, 1.0), Err(Error::Value(_))));
    assert!(voxel_downsample(&far, 2.0).is_ok());
}

#[test]
fn statistical_outliers_count_the_point_itself() {
    // k = 2 with the point itself: mean distances 0.5, 0.5, 0.5, 0.5, 3.5; their mean is 1.1
    // and their standard deviation sqrt(7.2 / 4) = 1.342 (Bessel).
    let c = cloud(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
    ]);
    let (kept, idx) = remove_statistical_outliers(&c, 2, 1.0).unwrap();
    assert_eq!(idx, [0, 1, 2, 3]);
    assert_eq!(kept.len(), 4);
    // 3.5 <= 1.1 + 1.8 * 1.342 = 3.515, but not 1.1 + 1.78 * 1.342 = 3.488.
    assert_eq!(remove_statistical_outliers(&c, 2, 1.8).unwrap().1.len(), 5);
    assert_eq!(remove_statistical_outliers(&c, 2, 1.78).unwrap().1.len(), 4);
    // k = 1 finds only the point itself: every mean is 0, at the threshold, so all stay.
    assert_eq!(remove_statistical_outliers(&c, 1, 1.0).unwrap().1.len(), 5);
}

#[test]
fn statistical_outliers_degenerate_inputs() {
    let c = cloud(&[[0.0; 3], [1.0, 0.0, 0.0]]);
    assert!(matches!(
        remove_statistical_outliers(&c, 0, 1.0),
        Err(Error::Value(_))
    ));
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            remove_statistical_outliers(&c, 2, bad),
            Err(Error::Value(_))
        ));
    }
    let empty = PointCloud::new(vec![]).unwrap();
    assert!(
        remove_statistical_outliers(&empty, 3, 1.0)
            .unwrap()
            .0
            .is_empty()
    );
    // A single point is kept; a NaN point is removed and does not count.
    let nan = cloud(&[[f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]]);
    assert_eq!(remove_statistical_outliers(&nan, 3, 1.0).unwrap().1, [1]);
}

#[test]
fn statistical_outliers_use_per_segment_statistics() {
    // The same cloud twice, the second scaled by 100: scale-free, so the same points stay.
    let base = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
    ];
    let scaled = base.map(|p| p.map(|v| v * 100.0));
    let all = [base.as_flattened(), scaled.as_flattened()].concat();
    let c = PointCloud::batched(all, vec![0, 5, 5, 10]).unwrap();
    let (kept, idx) = remove_statistical_outliers(&c, 2, 1.0).unwrap();
    assert_eq!(idx, [0, 1, 2, 3, 5, 6, 7, 8]);
    assert_eq!(kept.offsets(), &[0, 4, 4, 8]);
}

#[test]
fn radius_outliers_count_other_points_inclusively() {
    let c = cloud(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
    ]);
    // Points at exactly the radius count (Open3D's FLANN search would not count them).
    assert_eq!(remove_radius_outliers(&c, 1, 1.0).unwrap().1, [0, 1, 2]);
    assert_eq!(remove_radius_outliers(&c, 2, 1.0).unwrap().1, [1]);
    assert_eq!(
        remove_radius_outliers(&c, 3, 2.0).unwrap().1,
        Vec::<u32>::new()
    );
    assert_eq!(
        remove_radius_outliers(&c, usize::MAX, 2.0).unwrap().1,
        Vec::<u32>::new()
    );
    // Coincident points are neighbours too; NaN points are nobody's.
    let dup = cloud(&[[0.0; 3], [0.0; 3], [f32::NAN, 0.0, 0.0]]);
    assert_eq!(remove_radius_outliers(&dup, 1, 0.1).unwrap().1, [0, 1]);
    for (n, r) in [(0, 1.0), (1, 0.0), (1, -1.0), (1, f32::NAN)] {
        assert!(matches!(
            remove_radius_outliers(&c, n, r),
            Err(Error::Value(_))
        ));
    }
    // Segments do not see each other.
    let b = PointCloud::batched(vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0], vec![0, 1, 2]).unwrap();
    let (kept, idx) = remove_radius_outliers(&b, 1, 1.0).unwrap();
    assert_eq!(idx, [] as [u32; 0]);
    assert_eq!(kept.offsets(), &[0, 0, 0]);
}

#[test]
fn crop_box_is_inclusive_and_carries_attributes() {
    let mut c = PointCloud::batched(
        vec![
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.5,
            0.5,
            0.5,
            0.5,
            0.5,
            2.0,
            f32::NAN,
            0.5,
            0.5,
        ],
        vec![0, 2, 5],
    )
    .unwrap();
    set_i32(&mut c, PointCloud::LABELS, vec![0, 1, 2, 3, 4], &[]);
    let (kept, idx) = crop_box(&c, [0.0; 3], [1.0; 3]).unwrap();
    assert_eq!(idx, [0, 1]);
    assert_eq!(kept.offsets(), &[0, 2, 2]);
    assert_eq!(i32s(&kept, PointCloud::LABELS), &[0, 1]);
    // An open axis and a flat box.
    let inf = f32::INFINITY;
    assert_eq!(
        crop_box(&c, [0.0, 0.0, -inf], [1.0, 1.0, inf]).unwrap().1,
        [0, 1, 3]
    );
    assert_eq!(
        crop_box(&c, [1.5, -inf, -inf], [1.5, inf, inf]).unwrap().1,
        [2]
    );
    for (lo, hi) in [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 1.0]),
        ([f32::NAN, 0.0, 0.0], [1.0; 3]),
    ] {
        assert!(matches!(crop_box(&c, lo, hi), Err(Error::Value(_))));
    }
}

#[test]
fn crop_oriented_box_tests_in_the_box_frame() {
    // A 2 x 1 x 1 box at (1, 1, 0), turned 45 degrees about z: its long axis runs along
    // (1, 1, 0) / sqrt(2) and ends sqrt(1/2) from the centre in x and y.
    let pose: Transform = Isometry3::new(Vector3::new(1.0, 1.0, 0.0), Vector3::z() * FRAC_PI_4);
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let c = cloud(&[
        [1.0, 1.0, 0.0],
        [1.0 + 0.99 * h, 1.0 + 0.99 * h, 0.0],
        [1.0 + 1.01 * h, 1.0 + 1.01 * h, 0.0],
        [1.0 + 0.4 * h, 1.0 - 0.4 * h, 0.49],
        [1.0 + 0.6 * h, 1.0 - 0.6 * h, 0.0],
        [1.0, 1.0, 0.51],
        [f32::NAN, 1.0, 0.0],
    ]);
    let (kept, idx) = crop_oriented_box(&c, &pose, [2.0, 1.0, 1.0]).unwrap();
    assert_eq!(idx, [0, 1, 3]);
    assert_eq!(kept.len(), 3);
    // The identity pose is the axis-aligned box around the origin, boundary included.
    let unit = cloud(&[[0.5, -0.5, 0.0], [0.5, 0.0, 0.500_001]]);
    assert_eq!(
        crop_oriented_box(&unit, &Transform::identity(), [1.0; 3])
            .unwrap()
            .1,
        [0]
    );
    let mut bad_pose = Transform::identity();
    bad_pose.translation.x = f32::NAN;
    assert!(matches!(
        crop_oriented_box(&c, &bad_pose, [1.0; 3]),
        Err(Error::Value(_))
    ));
    for e in [[-1.0, 1.0, 1.0], [1.0, f32::NAN, 1.0]] {
        assert!(matches!(
            crop_oriented_box(&c, &pose, e),
            Err(Error::Value(_))
        ));
    }
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let mut rng = Rng(5);
    let n = 20_000;
    let mut c = PointCloud::batched(rng.rows(n, 3, -1.0, 2.0), vec![0, n / 3, n]).unwrap();
    set_f32(&mut c, PointCloud::NORMALS, rng.rows(n, 3, -1.0, 2.0), &[3]);
    #[expect(clippy::cast_possible_truncation, reason = "labels in 0..4")]
    let labels = rng.rows(n, 1, 0.0, 4.0).iter().map(|&v| v as i32).collect();
    set_i32(&mut c, PointCloud::LABELS, labels, &[]);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            (
                voxel_downsample(&c, 0.1).unwrap(),
                remove_statistical_outliers(&c, 20, 1.0).unwrap(),
                remove_radius_outliers(&c, 3, 0.05).unwrap(),
            )
        })
    };
    let one = run(1);
    assert!(one.0.0.len() > 1000 && one.1.1.len() > n / 2 && !one.2.1.is_empty());
    assert_eq!(one, run(4));
}

/// The inputs of `filter_fixtures.py`.
fn voxel_inputs() -> PointCloud {
    let mut rng = Rng(11);
    let n = 200;
    let mut points = rng.rows(n, 3, 0.25, 1.0);
    points[..3].fill(0.25);
    let mut c = PointCloud::new(points).unwrap();
    set_f32(&mut c, PointCloud::NORMALS, rng.rows(n, 3, -1.0, 2.0), &[3]);
    set_f32(&mut c, PointCloud::COLORS, rng.rows(n, 3, 0.0, 1.0), &[3]);
    let upper = rng.rows(n, 6, -1.0, 2.0);
    let covs = upper
        .chunks(6)
        .flat_map(|u| [u[0], u[1], u[2], u[1], u[3], u[4], u[2], u[4], u[5]])
        .collect();
    set_f32(&mut c, PointCloud::COVARIANCES, covs, &[3, 3]);
    c
}

fn fixture_f32(name: &str) -> Vec<f32> {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The voxel of side 0.5 holding `p`, the order in which the references are compared.
#[expect(clippy::cast_possible_truncation, reason = "small voxel coordinates")]
fn key(p: &[f32]) -> [i32; 3] {
    [0, 1, 2].map(|d| (p[d] / 0.5).floor() as i32)
}

fn sorted_by_key(rows: &[f32], width: usize) -> Vec<&[f32]> {
    let mut rows: Vec<&[f32]> = rows.chunks(width).collect();
    rows.sort_by_key(|r| key(r));
    rows
}

#[test]
fn voxel_matches_open3d_and_small_gicp() {
    let data = fixture_f32("filter_voxel.bin");
    let m = data.len() / 21;
    let (o3d, sg) = data.split_at(m * 18);
    let (down, _) = voxel_downsample(&voxel_inputs(), 0.5).unwrap();
    assert_eq!(down.len(), m);
    let ours: Vec<f32> = (0..m)
        .flat_map(|i| {
            [
                &positions(&down)[i][..],
                &f32s(&down, PointCloud::NORMALS)[i * 3..i * 3 + 3],
                &f32s(&down, PointCloud::COLORS)[i * 3..i * 3 + 3],
                &f32s(&down, PointCloud::COVARIANCES)[i * 9..i * 9 + 9],
            ]
            .concat()
        })
        .collect();
    let ours = sorted_by_key(&ours, 18);
    for ((a, b), c) in ours
        .iter()
        .zip(sorted_by_key(o3d, 18))
        .zip(sorted_by_key(sg, 3))
    {
        assert!(close(&a[..3], &b[..3], 1e-6), "{a:?} {b:?}");
        assert!(close(&a[..3], c, 1e-6), "{a:?} {c:?}");
        // Open3D does not renormalise the mean normal.
        let n = Vector3::new(b[3], b[4], b[5]).normalize();
        assert!(close(&a[3..6], n.as_slice(), 1e-6), "{a:?} {b:?}");
        assert!(close(&a[6..], &b[6..], 1e-6), "{a:?} {b:?}");
    }
}

#[test]
fn outlier_filters_and_crops_match_open3d() {
    let path = format!("{}/tests/data/filter_masks.bin", env!("CARGO_MANIFEST_DIR"));
    let masks = std::fs::read(path).unwrap();
    let n = 200;
    let mut rng = Rng(23);
    let points = [rng.rows(n - 10, 3, 0.0, 1.0), rng.rows(10, 3, 1.0, 0.5)].concat();
    let c = PointCloud::new(points).unwrap();
    let pose: Transform = Isometry3::new(Vector3::new(0.5, 0.5, 0.5), Vector3::new(0.3, -0.5, 0.8));
    let kept = [
        remove_statistical_outliers(&c, 10, 0.5).unwrap().1,
        remove_radius_outliers(&c, 4, 0.15).unwrap().1,
        crop_box(&c, [0.2, 0.1, 0.3], [0.8, 0.9, 0.7]).unwrap().1,
        crop_oriented_box(&c, &pose, [0.6, 0.4, 0.8]).unwrap().1,
    ];
    for (mask, idx) in masks.chunks(n).zip(kept) {
        let expected: Vec<u32> = (0..n)
            .filter(|&i| mask[i] == 1)
            .map(|i| u32::try_from(i).unwrap())
            .collect();
        assert_ne!(expected, [] as [u32; 0]);
        assert_eq!(idx, expected);
    }
}
