// Derived from PCL 1.14.1 (BSD-3-Clause), https://github.com/PointCloudLibrary/pcl features/include/pcl/features/impl/{shot,shot_lrf}.hpp.
// Copyright (c) 2010-2012, Willow Garage, Inc.
// Copyright (c) 2012-, Open Perception, Inc.

//! Signatures of histograms of orientations (SHOT) of Tombari et al., "Unique Signatures of
//! Histograms for Local Surface Description" (2010), as PCL's `SHOTEstimation` computes them.
//!
//! A signature has [`SHOT_BINS`] = 352 entries: 32 spatial volumes (8 azimuth sectors, 2
//! elevations and 2 radial shells of the local reference frame) of 11 entries, which hold a
//! histogram of the cosine between the neighbor's normal and the frame's z axis in 10 bins,
//! quadrilinearly interpolated. As in PCL, the interpolation up from bin 9 wraps around to bin
//! 0, and cosines in the upper half of bin 9 land in the eleventh entry.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use nalgebra::{Matrix3, SymmetricEigen, Vector3};

use super::fpfh::point;
use super::keypoints::valid_normal;
use super::{Search, normals, to_f32};
use crate::core::{Error, PointCloud, Result};
use crate::spatial::Neighbor;

/// The number of entries of a SHOT signature.
pub const SHOT_BINS: usize = 352;

const SHAPE_BINS: usize = 10;
const SECTORS: usize = 32;
const PI_7_8: f64 = 7.0 * PI / 8.0;
const FRAC_3PI_4: f64 = 3.0 * PI / 4.0;

/// The parameters of [`shot`]; PCL's default `lrf_radius` is `radius`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shot {
    /// The radius in meters of the signature.
    pub radius: f32,
    /// The radius in meters of the local reference frame.
    pub lrf_radius: f32,
}

/// The SHOT signature of the points `indices` of the cloud (all points for `None`), in their
/// order, as PCL's `SHOTEstimation` with the same normals and radii; the cloud needs normals.
///
/// The local reference frame of a point is that of Tombari et al. as PCL computes it: the
/// eigenvectors of the covariance of its other neighbors within `lrf_radius` (coincident points
/// left out) about the point, each weighted by `lrf_radius - d`; x along the largest eigenvalue,
/// z along the smallest, each flipped towards the majority of the neighbors, and `y = z × x`.
/// The signature bins every neighbor within `radius` with a valid normal (finite, not
/// `[0, 0, 0]`) and is scaled to unit L2 norm.
///
/// A signature is all NaN, as in PCL, for a point with a NaN or infinite coordinate, fewer than
/// 5 points within `radius` (itself included), fewer than 5 other non-coincident points within
/// `lrf_radius`, or no neighbor with a valid normal. Filter such rows out before
/// [`super::match_features`], which rejects them.
///
/// Deviations from PCL 1.14.1: the arithmetic is f64 throughout, where PCL rounds the offsets,
/// frames and normal products to f32, so entries can differ in the last f32 digits and, for a
/// neighbor within rounding of a volume boundary, by one bin; searches include points at
/// exactly the radius and break distance ties by index. The searches work within each batch
/// segment.
///
/// # Errors
/// [`Error::Value`] when the cloud has no normals, a radius is not positive with a finite square
/// or an index is out of bounds.
pub fn shot(
    cloud: &PointCloud,
    params: Shot,
    indices: Option<&[u32]>,
) -> Result<Vec<[f32; SHOT_BINS]>> {
    let Shot { radius, lrf_radius } = params;
    for (name, r) in [("radius", radius), ("lrf_radius", lrf_radius)] {
        if !(r > 0.0 && (r * r).is_finite()) {
            return Err(Error::Value(format!(
                "{name} must be positive with a finite square, not {r}"
            )));
        }
    }
    let normals = normals(cloud)?;
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    let all: Vec<u32>;
    let indices = if let Some(i) = indices {
        i
    } else {
        all = (0..points.len()).map(super::index_u32).collect();
        &all
    };
    // One search with the larger radius, filtered as the tree filters, finds both neighborhoods.
    let (r2, lrf_r2) = (radius * radius, lrf_radius * lrf_radius);
    Search::Radius(radius.max(lrf_radius)).map_at(cloud, indices, |i, nb| {
        let within = |r2: f32| nb.iter().filter(move |n| n.dist2 <= r2);
        let lrf: Vec<Neighbor> = within(lrf_r2).copied().collect();
        let near: Vec<Neighbor> = within(r2).copied().collect();
        signature(points, &normals, i, &lrf, &near, radius, lrf_radius)
            .unwrap_or([f32::NAN; SHOT_BINS])
    })
}

/// The SHOT signature of point `i`, as PCL's `computePointSHOT`, from its neighbors within the
/// frame radius `lrf_radius` and the signature radius `radius`.
fn signature(
    points: &[[f32; 3]],
    normals: &[[f32; 3]],
    i: usize,
    lrf: &[Neighbor],
    near: &[Neighbor],
    radius: f32,
    lrf_radius: f32,
) -> Option<[f32; SHOT_BINS]> {
    if near.len() < 5 {
        return None;
    }
    let frame = local_frame(points, i, lrf, f64::from(lrf_radius))?;
    let center = point(points, super::index_u32(i));
    let mut shot = [0.0_f64; SHOT_BINS];
    for n in near {
        let normal = normals[n.index as usize];
        if !valid_normal(&normal) {
            continue;
        }
        let distance = f64::from(n.dist2.sqrt());
        if distance.abs() < 1e-15 {
            continue;
        }
        let cosine = Vector3::from(normal)
            .cast::<f64>()
            .dot(&frame.row(2).transpose())
            .clamp(-1.0, 1.0);
        let local = frame * (point(points, n.index) - center);
        vote(
            &mut shot,
            &local,
            distance,
            (1.0 + cosine) * step_f64(SHAPE_BINS) / 2.0,
            f64::from(radius),
        );
    }
    // PCL accumulates in f32 and normalizes in f64.
    let norm = shot.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm == 0.0 {
        return None;
    }
    Some(shot.map(|v| to_f32(v / norm)))
}

/// Adds the quadrilinearly interpolated vote of a neighbor at `local` in the frame, at
/// `distance`, with the cosine bin coordinate `bin_distance` in `[0, 10]`, as PCL's
/// `interpolateSingleChannel`.
fn vote(
    shot: &mut [f64; SHOT_BINS],
    local: &Vector3<f64>,
    distance: f64,
    mut bin_distance: f64,
    radius: f64,
) {
    let (r1_4, r1_2, r3_4) = (radius / 4.0, radius / 2.0, radius * 3.0 / 4.0);
    let stride = SHAPE_BINS + 1;
    let small = |v: f64| if v.abs() < 1e-30 { 0.0 } else { v };
    let (lx, ly, lz) = (small(local[0]), small(local[1]), small(local[2]));

    let bit4 = usize::from(ly > 0.0 || (ly == 0.0 && lx < 0.0));
    let bit3 = if lx > 0.0 || (lx == 0.0 && ly > 0.0) {
        1 - bit4
    } else {
        bit4
    };
    let mut desc = ((bit4 << 3) + (bit3 << 2)) << 1;
    if lx * ly > 0.0 || lx == 0.0 {
        desc += if lx.abs() >= ly.abs() { 0 } else { 4 };
    } else {
        desc += if lx.abs() > ly.abs() { 4 } else { 0 };
    }
    desc += usize::from(lz > 0.0);
    desc += if distance > r1_2 { 2 } else { 0 };

    let step = round_half_up(bin_distance);
    let volume = desc * stride;
    bin_distance -= step_f64(step);
    let mut weight = 1.0 - bin_distance.abs();
    if bin_distance > 0.0 {
        shot[volume + (step + 1) % SHAPE_BINS] += bin_distance;
    } else {
        shot[volume + (step + SHAPE_BINS - 1) % SHAPE_BINS] -= bin_distance;
    }

    if distance > r1_2 {
        let radial = (distance - r3_4) / r1_2;
        if distance > r3_4 {
            weight += 1.0 - radial;
        } else {
            weight += 1.0 + radial;
            shot[(desc - 2) * stride + step] -= radial;
        }
    } else {
        let radial = (distance - r1_4) / r1_2;
        if distance < r1_4 {
            weight += 1.0 + radial;
        } else {
            weight += 1.0 - radial;
            shot[(desc + 2) * stride + step] += radial;
        }
    }

    let inclination = (lz / distance).clamp(-1.0, 1.0).acos();
    if inclination > FRAC_PI_2 || ((inclination - FRAC_PI_2).abs() < 1e-30 && lz <= 0.0) {
        let polar = (inclination - FRAC_3PI_4) / FRAC_PI_2;
        if inclination > FRAC_3PI_4 {
            weight += 1.0 - polar;
        } else {
            weight += 1.0 + polar;
            shot[(desc + 1) * stride + step] -= polar;
        }
    } else {
        let polar = (inclination - FRAC_PI_4) / FRAC_PI_2;
        if inclination < FRAC_PI_4 {
            weight += 1.0 + polar;
        } else {
            weight += 1.0 - polar;
            shot[(desc - 1) * stride + step] += polar;
        }
    }

    if ly != 0.0 || lx != 0.0 {
        let azimuth = ly.atan2(lx);
        let sector = step_f64(desc >> 2);
        let angular = ((azimuth - (-PI_7_8 + FRAC_PI_4 * sector)) / FRAC_PI_4).clamp(-0.5, 0.5);
        if angular > 0.0 {
            weight += 1.0 - angular;
            shot[((desc + 4) % SECTORS) * stride + step] += angular;
        } else {
            weight += 1.0 + angular;
            shot[((desc + SECTORS - 4) % SECTORS) * stride + step] -= angular;
        }
    }
    shot[volume + step] += weight;
}

/// The local reference frame of point `i` as rows x, y, z, as PCL's
/// `SHOTLocalReferenceFrameEstimation::getLocalRF`, from its neighbors `nb` within `radius`,
/// ordered by distance; `None` for fewer than 5 other non-coincident neighbors.
fn local_frame(
    points: &[[f32; 3]],
    i: usize,
    nb: &[Neighbor],
    radius: f64,
) -> Option<Matrix3<f64>> {
    let center = point(points, super::index_u32(i));
    let mut offsets = Vec::with_capacity(nb.len());
    let mut cov = Matrix3::zeros();
    let mut sum = 0.0;
    for n in nb {
        #[expect(clippy::float_cmp, reason = "PCL skips exactly coincident points")]
        if points[n.index as usize] == points[i] {
            continue;
        }
        let v = point(points, n.index) - center;
        let w = radius - f64::from(n.dist2.sqrt());
        cov += w * v * v.transpose();
        sum += w;
        offsets.push(v);
    }
    if offsets.len() < 5 {
        return None;
    }
    let eig = SymmetricEigen::new(cov / sum);
    if !eig.eigenvalues.iter().all(|e| e.is_finite()) {
        return None;
    }
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
    let x = disambiguate(eig.eigenvectors.column(order[2]).into(), &offsets);
    let z = disambiguate(eig.eigenvectors.column(order[0]).into(), &offsets);
    let y = z.cross(&x);
    Some(Matrix3::from_rows(&[
        x.transpose(),
        y.transpose(),
        z.transpose(),
    ]))
}

/// `axis` flipped towards the majority of `offsets`; on a tie, towards the majority of the 5
/// offsets around the median distance, as PCL.
fn disambiguate(axis: Vector3<f64>, offsets: &[Vector3<f64>]) -> Vector3<f64> {
    let positive = offsets.iter().filter(|v| v.dot(&axis) >= 0.0).count();
    let n = offsets.len();
    let flip = if 2 * positive == n {
        let median = n / 2;
        let ahead = offsets[median - 2..=median + 2]
            .iter()
            .filter(|v| v.dot(&axis) > 0.0)
            .count();
        ahead < 3
    } else {
        2 * positive < n
    };
    if flip { -axis } else { axis }
}

/// `floor(x + 0.5)` of a bin distance in `[0, 10]`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bin distances lie in [0, 10]"
)]
fn round_half_up(x: f64) -> usize {
    (x + 0.5).floor() as usize
}

/// A bin or sector index as f64.
#[expect(clippy::cast_precision_loss, reason = "indices are at most 32")]
fn step_f64(i: usize) -> f64 {
    i as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Attribute, Buffer};
    use crate::features::estimate_normals;

    /// A jittered wavy patch of 900 points with normals.
    fn patch() -> PointCloud {
        let xyz: Vec<f32> = (0..900_u16)
            .flat_map(|i| {
                let j = (f32::from(i) * 12.9898).sin() * 0.01;
                let (x, y) = (f32::from(i % 30) * 0.03 + j, f32::from(i / 30) * 0.03 - j);
                [x, y, (4.0 * x).sin() * 0.15 + (3.0 * y).cos() * 0.1]
            })
            .collect();
        let mut c = PointCloud::new(xyz).unwrap();
        estimate_normals(&mut c, Search::Knn(12)).unwrap();
        c
    }

    fn set_normals(c: &mut PointCloud, normals: Vec<f32>) {
        let n = normals.len() / 3;
        c.set_attribute(
            PointCloud::NORMALS,
            Attribute::F32(Buffer::new(normals, vec![n, 3]).unwrap()),
        )
        .unwrap();
    }

    const PARAMS: Shot = Shot {
        radius: 0.15,
        lrf_radius: 0.12,
    };

    #[test]
    fn vote_of_a_known_neighbor() {
        // Radius 1, a neighbor at x = 0.9 in the frame with a normal perpendicular to z
        // (cosine bin 5): volume 14 (x > 0, |x| > |y|, z = 0, outer shell). It gives 0.3 of
        // the radial vote to itself only (outermost quarter), half its polar vote to volume
        // 15 (z = 0 is the boundary) and half its azimuth vote to volume 18 (azimuth 0 is the
        // boundary of sectors 3 and 4).
        let mut shot = [0.0; SHOT_BINS];
        vote(&mut shot, &Vector3::new(0.9, 0.0, 0.0), 0.9, 5.0, 1.0);
        let mut want = [0.0; SHOT_BINS];
        want[14 * 11 + 5] = 2.7;
        want[15 * 11 + 5] = 0.5;
        want[18 * 11 + 5] = 0.5;
        for (b, (g, w)) in shot.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 1e-12, "{b}: {g} {w}");
        }
        // Volume 17 (y > 0, x > 0, |x| >= |y|, z > 0, inner shell). The upper half of the last
        // cosine bin lands in the eleventh entry, and the interpolation up from bin 9 wraps
        // to bin 0, as PCL.
        let volume = 17 * 11;
        let mut shot = [0.0; SHOT_BINS];
        vote(&mut shot, &Vector3::new(0.1, 0.1, 0.1), 0.3, 9.75, 1.0);
        assert!((shot[volume + 9] - 0.25).abs() < 1e-12);
        assert!(shot[volume + 10] > 1.0);
        let mut shot = [0.0; SHOT_BINS];
        vote(&mut shot, &Vector3::new(0.1, 0.1, 0.1), 0.3, 9.25, 1.0);
        assert!((shot[volume] - 0.25).abs() < 1e-12);
        assert!(shot[volume + 9] > 1.0);
        assert_eq!(shot[volume + 10], 0.0);
    }

    #[test]
    fn local_frame_follows_the_spread() {
        // An elongated, slightly tilted patch around the origin: x along the long axis, z
        // along the thin one, right-handed and facing the majority of the points.
        let xyz: Vec<f32> = (0..63_u8)
            .flat_map(|i| {
                let (u, v) = (f32::from(i % 9) - 4.0, f32::from(i / 9) - 3.0);
                [u * 0.1, v * 0.03, 0.002 * u + 0.001 * v * v]
            })
            .collect();
        let c = PointCloud::new(xyz).unwrap();
        let points: &[[f32; 3]] = c.positions().as_slice().unwrap().as_chunks().0;
        let center = 4 + 3 * 9;
        let nb = Search::Radius(1.0).neighbors(&c).unwrap();
        let (idx, d2) = nb.get(center).unwrap();
        let nb: Vec<Neighbor> = idx
            .iter()
            .zip(d2)
            .map(|(&index, &dist2)| Neighbor { index, dist2 })
            .collect();
        let f = local_frame(points, center, &nb, 1.0).unwrap();
        assert!((f * f.transpose() - Matrix3::identity()).norm() < 1e-12);
        assert!((f.determinant() - 1.0).abs() < 1e-12);
        assert!(f[(0, 0)].abs() > 0.99, "{f}");
        assert!(f[(2, 2)] > 0.99, "{f}");
        assert_eq!(local_frame(points, center, &nb[..5], 1.0), None);
    }

    #[test]
    fn shot_is_unit_and_rotation_invariant() {
        let c = patch();
        let f = shot(&c, PARAMS, None).unwrap();
        assert_eq!(f.len(), 900);
        let valid: Vec<usize> = (0..900).filter(|&i| f[i][0].is_finite()).collect();
        assert!(valid.len() > 800, "{}", valid.len());
        for &i in &valid {
            let n: f32 = f[i].iter().map(|v| v * v).sum();
            assert!((n - 1.0).abs() < 1e-5, "{i} {n}");
        }
        let rot = nalgebra::UnitQuaternion::from_euler_angles(0.4, -0.3, 1.2);
        let shift_by = Vector3::new(1.0, -2.0, 0.5);
        let move_all = |name: &str, shift: bool| -> Vec<f32> {
            let values = match c.attribute(name) {
                Some(Attribute::F32(b)) => b.as_slice().unwrap().to_vec(),
                _ => c.positions().as_slice().unwrap().to_vec(),
            };
            values
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| {
                    let v = rot * Vector3::from(*p);
                    let v = if shift { v + shift_by } else { v };
                    <[f32; 3]>::from(v)
                })
                .collect()
        };
        let mut moved = PointCloud::new(move_all("", true)).unwrap();
        set_normals(&mut moved, move_all(PointCloud::NORMALS, false));
        let g = shot(&moved, PARAMS, None).unwrap();
        let changed: Vec<usize> = valid
            .iter()
            .copied()
            .filter(|&i| f[i].iter().zip(&g[i]).any(|(a, b)| (a - b).abs() > 1e-4))
            .collect();
        // A neighbor within rounding of a volume boundary can move: point 639 has one with
        // |x| = |y| to 1e-6.
        assert!(changed.len() <= 2, "{changed:?}");
    }

    #[test]
    fn shot_subsets_threads_and_invalid_points() {
        let mut c = patch();
        let all = shot(&c, PARAMS, None).unwrap();
        let some = [899, 3, 450, 3];
        let sub = shot(&c, PARAMS, Some(&some)).unwrap();
        for (s, &i) in sub.iter().zip(&some) {
            assert_eq!(
                s.map(f32::to_bits),
                all[i as usize].map(f32::to_bits),
                "{i}"
            );
        }
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let many = rayon::ThreadPoolBuilder::new()
            .num_threads(7)
            .build()
            .unwrap();
        let a = one.install(|| shot(&c, PARAMS, None).unwrap());
        let b = many.install(|| shot(&c, PARAMS, None).unwrap());
        assert_eq!(
            a.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(shot(&c, PARAMS, Some(&[900])).is_err());
        assert!(
            shot(
                &c,
                Shot {
                    radius: 0.0,
                    ..PARAMS
                },
                None
            )
            .is_err()
        );
        assert!(
            shot(
                &c,
                Shot {
                    lrf_radius: f32::NAN,
                    ..PARAMS
                },
                None
            )
            .is_err()
        );
        assert!(
            shot(
                &c,
                Shot {
                    radius: f32::MAX,
                    ..PARAMS
                },
                None
            )
            .is_err()
        );
        // Tiny radii leave fewer than 5 neighbors; zero normals leave nothing to bin.
        let tiny = shot(
            &c,
            Shot {
                radius: 1e-3,
                lrf_radius: 1e-3,
            },
            Some(&[0]),
        )
        .unwrap();
        assert!(tiny[0].iter().all(|v| v.is_nan()));
        set_normals(&mut c, vec![0.0; 2700]);
        assert!(
            shot(&c, PARAMS, Some(&[450])).unwrap()[0]
                .iter()
                .all(|v| v.is_nan())
        );
        let bare = PointCloud::new(vec![0.0; 9]).unwrap();
        assert!(shot(&bare, PARAMS, None).is_err());
        let empty = PointCloud::new(Vec::new()).unwrap();
        let mut empty = empty;
        set_normals(&mut empty, Vec::new());
        assert_eq!(shot(&empty, PARAMS, None).unwrap().len(), 0);
    }
}
