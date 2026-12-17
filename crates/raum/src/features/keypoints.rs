// Derived from Open3D 0.20.0 (MIT), https://github.com/isl-org/Open3D cpp/open3d/geometry/ISSKeypoints.cpp.
// Copyright (c) 2018-2026 www.open3d.org.
// Derived from PCL 1.14.1 (BSD-3-Clause), https://github.com/PointCloudLibrary/pcl keypoints/include/pcl/keypoints/impl/harris_3d.hpp.
// Copyright (c) 2010-2011, Willow Garage, Inc.

//! Keypoint detectors: intrinsic shape signatures (ISS) as `Open3D` computes them and the
//! Harris 3D family of PCL's `HarrisKeypoint3D`.

use nalgebra::{Matrix3, SymmetricEigen};
use rayon::prelude::*;

use super::{CURVATURE, Search, covariance, index_u32, normals};
use crate::core::{Attribute, Error, PointCloud, Result};

/// The parameters of [`iss_keypoints`]; `Open3D` defaults to `None`, `None`, 0.975, 0.975 and 5.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Iss {
    /// The radius in meters of the scatter matrix; `None` is 6 times the cloud resolution.
    pub salient_radius: Option<f32>,
    /// The radius in meters of the non-maximum suppression; `None` is 4 times the resolution.
    pub non_max_radius: Option<f32>,
    /// The largest ratio `λ₂ / λ₁` of the middle to the largest eigenvalue.
    pub gamma_21: f32,
    /// The largest ratio `λ₃ / λ₂` of the smallest to the middle eigenvalue.
    pub gamma_32: f32,
    /// The fewest points, itself included, within either radius.
    pub min_neighbors: usize,
}

/// The intrinsic shape signature keypoints of Zhong, "Intrinsic shape signatures: A shape
/// descriptor for 3D object recognition" (2009), as `Open3D`'s `compute_iss_keypoints`: indices,
/// ascending.
///
/// A point with at least `min_neighbors` points within `salient_radius`, itself included, is
/// salient when the eigenvalues `λ₁ ≥ λ₂ ≥ λ₃` of their covariance (normalized by their count,
/// in f64) satisfy `λ₂ / λ₁ < gamma_21` and `λ₃ / λ₂ < gamma_32`; its saliency is `λ₃`. A
/// salient point with a positive saliency is a keypoint when at least `min_neighbors` points lie
/// within `non_max_radius` and none of them has a strictly larger saliency.
///
/// Points with the same neighbors get exactly the same saliency (the covariance is summed in
/// index order), so they tie as maxima; `Open3D` sums in distance order, which can break such
/// ties either way.
///
/// The resolution is the mean distance from each finite point to its nearest other point
/// (0 for a point alone in its batch segment). Deviations from `Open3D` 0.20.0:
/// - searches include points at exactly the radius (`Open3D` excludes them);
/// - a missing radius is computed on its own; `Open3D` recomputes both radii when either is 0;
/// - points with a NaN or infinite coordinate are left out of the resolution's mean;
/// - keypoints come in index order instead of a thread-dependent order.
///
/// The searches work within each batch segment.
///
/// # Errors
/// [`Error::Value`] when a radius is negative or NaN or a gamma is NaN.
pub fn iss_keypoints(cloud: &PointCloud, params: Iss) -> Result<Vec<u32>> {
    let Iss {
        salient_radius,
        non_max_radius,
        gamma_21,
        gamma_32,
        min_neighbors,
    } = params;
    if gamma_21.is_nan() || gamma_32.is_nan() {
        return Err(Error::Value("gamma_21 and gamma_32 must not be NaN".into()));
    }
    if cloud.is_empty() {
        return Ok(Vec::new());
    }
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    let resolution = || -> Result<f64> {
        let nearest =
            Search::Knn(2).map(cloud, |_, nb| nb.get(1).map(|n| f64::from(n.dist2).sqrt()))?;
        let finite = points
            .iter()
            .filter(|p| p.iter().all(|v| v.is_finite()))
            .count();
        let sum: f64 = nearest.iter().flatten().sum();
        Ok(if finite == 0 {
            0.0
        } else {
            sum / super::fpfh::count_f64(finite)
        })
    };
    let (salient, non_max) = match (salient_radius, non_max_radius) {
        (Some(s), Some(n)) => (s, n),
        (s, n) => {
            let res = resolution()?;
            (
                s.unwrap_or(super::to_f32(6.0 * res)),
                n.unwrap_or(super::to_f32(4.0 * res)),
            )
        }
    };
    let (g21, g32) = (f64::from(gamma_21), f64::from(gamma_32));
    let third: Vec<f64> = Search::Radius(salient).map(cloud, |_, nb| {
        if nb.len() < min_neighbors {
            return 0.0;
        }
        // In index order, so that points with the same neighbors get the same saliency and
        // tie, whatever their distance order.
        let mut nb = nb.to_vec();
        nb.sort_unstable_by_key(|n| n.index);
        let Some(cov) = covariance(points, &nb) else {
            return 0.0;
        };
        let mut e = SymmetricEigen::new(cov).eigenvalues;
        e.as_mut_slice().sort_by(f64::total_cmp);
        let (e3, e2, e1) = (e[0], e[1], e[2]);
        if e2 / e1 < g21 && e3 / e2 < g32 {
            e3
        } else {
            0.0
        }
    })?;
    let candidates: Vec<u32> = (0..points.len())
        .filter(|&i| third[i] > 0.0)
        .map(index_u32)
        .collect();
    let keep = Search::Radius(non_max).map_at(cloud, &candidates, |i, nb| {
        nb.len() >= min_neighbors && !nb.iter().any(|n| third[i] < third[n.index as usize])
    })?;
    Ok(candidates
        .into_iter()
        .zip(keep)
        .filter_map(|(i, k)| k.then_some(i))
        .collect())
}

/// The corner response of [`harris_keypoints`], as PCL's `HarrisKeypoint3D::ResponseMethod`.
/// `C` is the mean of `n nᵀ` over the valid normals `n` within the radius.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarrisResponse {
    /// `0.04 + det C - 0.04 (tr C)²`, with PCL's constant offset.
    Harris,
    /// `det C / tr C`, after Noble (1989).
    Noble,
    /// `det C / (tr C)²`, after Lowe.
    Lowe,
    /// The smallest eigenvalue of `C`, after Shi and Tomasi (1994).
    Tomasi,
    /// The [`CURVATURE`] attribute of the point, as [`super::estimate_normals`] writes it.
    Curvature,
}

/// The parameters of [`harris_keypoints`]; PCL defaults to a radius of 0.01 m, a threshold of
/// 0 and [`HarrisResponse::Harris`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Harris {
    /// The radius in meters of the response and of the non-maximum suppression.
    pub radius: f32,
    /// The smallest response of a keypoint.
    pub threshold: f32,
    /// The corner response.
    pub response: HarrisResponse,
}

/// The Harris 3D keypoints of PCL's `HarrisKeypoint3D` with non-maximum suppression: indices,
/// ascending. The cloud needs normals (and [`CURVATURE`] for [`HarrisResponse::Curvature`]).
///
/// Each finite point gets the response of the normals within `radius`, itself included; normals
/// that are not finite or `[0, 0, 0]` are left out, and a point without valid normals, or whose
/// `C` has a zero trace, gets 0. A finite point whose finite response is at least `threshold`
/// is a keypoint when no point within `radius` has a strictly larger response.
///
/// On flat or uniformly curved regions many neighbors share one response, and every one of
/// them is a local maximum; a positive `threshold` keeps those out, as in PCL.
///
/// Deviations from PCL 1.14.1: the responses are computed in f64 instead of f32; searches
/// include points at exactly the radius; normals must be given (PCL estimates missing ones);
/// the keypoints are not refined, which in PCL moves only their output positions, not their
/// indices; keypoints come in index order instead of a thread-dependent order. The searches work
/// within each batch segment.
///
/// # Errors
/// As [`Search::neighbors`]; [`Error::Value`] when the cloud has no normals, or no curvature for
/// [`HarrisResponse::Curvature`], or `threshold` is NaN.
pub fn harris_keypoints(cloud: &PointCloud, params: Harris) -> Result<Vec<u32>> {
    let Harris {
        radius,
        threshold,
        response,
    } = params;
    if threshold.is_nan() {
        return Err(Error::Value("threshold must not be NaN".into()));
    }
    let search = Search::Radius(radius);
    let normals = normals(cloud)?;
    let responses: Vec<f64> = if response == HarrisResponse::Curvature {
        match cloud.attribute(CURVATURE) {
            Some(Attribute::F32(b)) => b.as_slice()?.iter().copied().map(f64::from).collect(),
            _ => {
                return Err(Error::Value(
                    "the cloud has no curvature; estimate normals first".into(),
                ));
            }
        }
    } else {
        search.map(cloud, |_, nb| {
            let mut c = Matrix3::<f64>::zeros();
            let mut count = 0_u32;
            for n in nb {
                let v = normals[n.index as usize];
                if valid_normal(&v) {
                    let v = nalgebra::Vector3::from(v).cast::<f64>();
                    c += v * v.transpose();
                    count += 1;
                }
            }
            if count == 0 {
                return 0.0;
            }
            c /= f64::from(count);
            let trace = c.trace();
            if trace == 0.0 {
                return 0.0;
            }
            let det = c.determinant();
            match response {
                HarrisResponse::Harris => 0.04 + det - 0.04 * trace * trace,
                HarrisResponse::Noble => det / trace,
                HarrisResponse::Lowe => det / (trace * trace),
                HarrisResponse::Tomasi => SymmetricEigen::new(c).eigenvalues.min(),
                HarrisResponse::Curvature => unreachable!("read from the attribute"),
            }
        })?
    };
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    let candidates: Vec<u32> = (0..points.len())
        .into_par_iter()
        .filter(|&i| {
            points[i].iter().all(|v| v.is_finite())
                && responses[i].is_finite()
                && responses[i] >= f64::from(threshold)
        })
        .map(index_u32)
        .collect();
    let keep = search.map_at(cloud, &candidates, |i, nb| {
        !nb.iter()
            .any(|n| responses[i] < responses[n.index as usize])
    })?;
    Ok(candidates
        .into_iter()
        .zip(keep)
        .filter_map(|(i, k)| k.then_some(i))
        .collect())
}

/// Whether `n` is a normal: finite and not `[0, 0, 0]`, which marks an invalid neighborhood.
pub(super) fn valid_normal(n: &[f32; 3]) -> bool {
    n.iter().all(|c| c.is_finite()) && n.iter().any(|&c| c != 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Buffer;

    /// A cross of 7 points around `center`: half-axes `a`, `b` and `c` along x, y and z.
    fn cross(center: [f32; 3], a: f32, b: f32, c: f32) -> Vec<f32> {
        let mut xyz = center.to_vec();
        for (axis, half) in [(0, a), (1, b), (2, c)] {
            for sign in [-1.0, 1.0] {
                let mut arm = center;
                arm[axis] += sign * half;
                xyz.extend(arm);
            }
        }
        xyz
    }

    fn iss(salient: f32, non_max: f32) -> Iss {
        Iss {
            salient_radius: Some(salient),
            non_max_radius: Some(non_max),
            gamma_21: 0.975,
            gamma_32: 0.975,
            min_neighbors: 5,
        }
    }

    #[test]
    fn iss_keeps_anisotropic_centers() {
        // The center of a cross sees all 7 points, its arms only it: the covariance is
        // diag(a², b², c²) · 2/7. The second cross has two equal axes and fails gamma_21.
        let mut xyz = cross([0.0, 0.0, 0.0], 0.5, 0.4, 0.3);
        xyz.extend(cross([5.0, 0.0, 0.0], 0.5, 0.5, 0.3));
        let c = PointCloud::new(xyz.clone()).unwrap();
        assert_eq!(iss_keypoints(&c, iss(0.55, 0.55)).unwrap(), vec![0]);
        let loose = Iss {
            gamma_21: 1.01,
            ..iss(0.55, 0.55)
        };
        assert_eq!(iss_keypoints(&c, loose).unwrap(), vec![0, 7]);
        let strict = Iss {
            min_neighbors: 8,
            ..iss(0.55, 0.55)
        };
        assert_eq!(iss_keypoints(&c, strict).unwrap(), Vec::<u32>::new());
        // Two centers within the suppression radius: the larger λ₃ (0.35² > 0.3²) wins.
        let mut xyz = cross([0.0, 0.0, 0.0], 0.5, 0.4, 0.3);
        xyz.extend(cross([1.2, 0.0, 0.0], 0.5, 0.4, 0.35));
        let c = PointCloud::new(xyz.clone()).unwrap();
        assert_eq!(iss_keypoints(&c, iss(0.55, 0.55)).unwrap(), vec![0, 7]);
        assert_eq!(iss_keypoints(&c, iss(0.55, 1.3)).unwrap(), vec![7]);
        // In separate batch segments they do not suppress each other.
        let c = PointCloud::batched(xyz, vec![0, 7, 14]).unwrap();
        assert_eq!(iss_keypoints(&c, iss(0.55, 1.3)).unwrap(), vec![0, 7]);
    }

    #[test]
    fn iss_edge_cases() {
        let empty = PointCloud::new(Vec::new()).unwrap();
        let auto = Iss {
            salient_radius: None,
            non_max_radius: None,
            ..iss(0.0, 0.0)
        };
        assert_eq!(iss_keypoints(&empty, auto).unwrap(), Vec::<u32>::new());
        // A NaN point is never a neighbor and never a keypoint.
        let mut xyz = cross([0.0, 0.0, 0.0], 0.5, 0.4, 0.3);
        xyz.extend([f32::NAN, 0.0, 0.0]);
        let c = PointCloud::new(xyz).unwrap();
        assert_eq!(iss_keypoints(&c, iss(0.55, 0.55)).unwrap(), vec![0]);
        // The resolution is the mean nearest distance of the finite points, 2.7 / 7 m, so the
        // automatic radii cover the whole cross: every point has the same covariance and all
        // tie as maxima.
        assert_eq!(iss_keypoints(&c, auto).unwrap().len(), 7);
        let bad = Iss {
            gamma_32: f32::NAN,
            ..iss(0.55, 0.55)
        };
        assert!(matches!(iss_keypoints(&c, bad), Err(Error::Value(_))));
        assert!(matches!(
            iss_keypoints(&c, iss(-1.0, 0.5)),
            Err(Error::Value(_))
        ));
    }

    /// Seven points on a line, 0.1 m apart, with the normals `normals`.
    fn line(normals: &[[f32; 3]]) -> PointCloud {
        let xyz = (0..normals.len())
            .flat_map(|i| [f32::from(u8::try_from(i).unwrap()) * 0.1, 0.0, 0.0])
            .collect();
        let mut c = PointCloud::new(xyz).unwrap();
        let n = normals.len();
        c.set_attribute(
            PointCloud::NORMALS,
            Attribute::F32(Buffer::new(normals.as_flattened().to_vec(), vec![n, 3]).unwrap()),
        )
        .unwrap();
        c
    }

    #[test]
    fn harris_responses_peak_where_normals_vary_most() {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let (ex, ey, ez) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        // Point 3 sees ez, ex, ey: C = I/3, the largest determinant and smallest eigenvalue.
        // Point 4 sees ex, ey, (ey + ez)/√2: det C = 1/54. Points whose normals span a plane
        // or less have det C = 0 and, as tr C = 1, a Harris response of 0. A zero and a NaN
        // normal are left out.
        let c = line(&[ez, ez, ez, ex, ey, [0.0, h, h], ez, [0.0; 3], [f32::NAN; 3]]);
        for response in [
            HarrisResponse::Harris,
            HarrisResponse::Noble,
            HarrisResponse::Lowe,
            HarrisResponse::Tomasi,
        ] {
            let params = Harris {
                radius: 0.15,
                threshold: 1e-3,
                response,
            };
            assert_eq!(
                harris_keypoints(&c, params).unwrap(),
                vec![3],
                "{response:?}"
            );
        }
        // With a threshold of 0 every flat stretch ties at 0: points 0, 1 and 7, 8.
        let params = Harris {
            radius: 0.15,
            threshold: 0.0,
            response: HarrisResponse::Harris,
        };
        let k = harris_keypoints(&c, params).unwrap();
        assert!(
            k.contains(&3) && !k.contains(&4) && !k.contains(&2),
            "{k:?}"
        );
    }

    #[test]
    fn harris_curvature_and_errors() {
        let ez = [0.0, 0.0, 1.0];
        let mut c = line(&[ez; 7]);
        let params = Harris {
            radius: 0.15,
            threshold: 0.1,
            response: HarrisResponse::Curvature,
        };
        assert!(matches!(harris_keypoints(&c, params), Err(Error::Value(_))));
        let curvature = vec![0.0, 0.2, 0.5, 0.3, 0.4, 0.1, f32::NAN];
        c.set_attribute(
            CURVATURE,
            Attribute::F32(Buffer::new(curvature, vec![7]).unwrap()),
        )
        .unwrap();
        assert_eq!(harris_keypoints(&c, params).unwrap(), vec![2, 4]);
        let nan = Harris {
            threshold: f32::NAN,
            ..params
        };
        assert!(matches!(harris_keypoints(&c, nan), Err(Error::Value(_))));
        let no_normals = PointCloud::new(vec![0.0; 9]).unwrap();
        assert!(matches!(
            harris_keypoints(&no_normals, params),
            Err(Error::Value(_))
        ));
        let negative = Harris {
            radius: -1.0,
            response: HarrisResponse::Harris,
            ..params
        };
        assert!(matches!(
            harris_keypoints(&c, negative),
            Err(Error::Value(_))
        ));
    }

    #[test]
    fn keypoints_do_not_depend_on_threads() {
        let xyz: Vec<f32> = (0..2000_u16)
            .flat_map(|i| {
                // Jittered, so that no two neighborhoods are congruent.
                let j = (f32::from(i) * 12.9898).sin() * 0.005;
                let (x, y) = (f32::from(i % 50) * 0.02 + j, f32::from(i / 50) * 0.02 - j);
                [x, y, (7.0 * x).sin() * (5.0 * y).cos() * 0.1]
            })
            .collect();
        let mut c = PointCloud::new(xyz).unwrap();
        super::super::estimate_normals(&mut c, Search::Knn(10)).unwrap();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let many = rayon::ThreadPoolBuilder::new()
            .num_threads(7)
            .build()
            .unwrap();
        let params = Iss {
            gamma_21: 0.9,
            gamma_32: 0.9,
            ..iss(0.08, 0.06)
        };
        let a = one.install(|| iss_keypoints(&c, params).unwrap());
        assert_ne!(a.len(), 0);
        assert_eq!(a, many.install(|| iss_keypoints(&c, params).unwrap()));
        let params = Harris {
            radius: 0.05,
            threshold: 1e-8,
            response: HarrisResponse::Harris,
        };
        let a = one.install(|| harris_keypoints(&c, params).unwrap());
        assert_ne!(a.len(), 0);
        assert_eq!(a, many.install(|| harris_keypoints(&c, params).unwrap()));
    }
}
