// Derived from PCL 1.14.1 (BSD-3-Clause), https://github.com/PointCloudLibrary/pcl surface/include/pcl/surface/{mls.h,impl/mls.hpp}.
// Copyright (c) 2009-2011, Willow Garage, Inc.

//! Moving least squares (MLS) smoothing and upsampling, as PCL's `MovingLeastSquares`.
//!
//! Each point is replaced by its projection onto a local surface fitted to the points within
//! `radius` of it: the least-squares plane of those points (unweighted centroid and
//! covariance), and for `order >= 2` a bivariate polynomial height field over that plane,
//! fitted by weighted least squares with the Gaussian weight `exp(-d² / radius²)`, `d` being
//! the distance of a neighbor to the query point projected onto the plane.

#![expect(
    clippy::many_single_char_names,
    reason = "the frame coordinates u, v, w and coefficients c follow PCL's mls.hpp"
)]

use nalgebra::{DMatrix, DVector, Matrix2, SymmetricEigen, Vector2, Vector3};

use crate::core::{Attribute, Buffer, Error, PointCloud, Result};
use crate::features::{CURVATURE, Search, covariance_of};

/// The highest accepted polynomial order: 45 coefficients, needing at least that many
/// neighbors per point.
pub const MAX_ORDER: usize = 8;

/// Iteration cap of the orthogonal projection, which PCL leaves unbounded.
const MAX_PROJECTION_ITERATIONS: usize = 100;

/// Most points upsampling may add per input point.
const MAX_SAMPLES_PER_POINT: f64 = 1_048_576.0;

/// How a point is projected onto the fitted polynomial, as PCL's `ProjectionMethod`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    /// Onto the fitted plane only, ignoring the polynomial (PCL `NONE`).
    Plane,
    /// Along the plane normal (PCL `SIMPLE`, its default).
    Simple,
    /// To the closest point of the polynomial surface by Newton iterations, falling back to
    /// [`Projection::Simple`] when they diverge (PCL `ORTHOGONAL`).
    Orthogonal,
}

/// Which points the filter outputs, as PCL's `UpsamplingMethod`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Upsampling {
    /// One projected point per input point (PCL `NONE`).
    None,
    /// A square grid of spacing `step` in meters within the disc of `radius` in meters around
    /// the projected query point on the fitted plane, each grid point lifted to the polynomial
    /// along the plane normal (PCL `SAMPLE_LOCAL_PLANE`).
    SampleLocalPlane {
        /// The disc radius in meters, exclusive.
        radius: f32,
        /// The grid spacing in meters.
        step: f32,
    },
    /// For a point with `n` neighbors, `floor(points_in_radius / 2 / n)` uniform random
    /// samples of the disc of half the search radius on the fitted plane, lifted to the
    /// polynomial when there are at least 5 neighbors per coefficient; a point with enough
    /// neighbors is only projected (PCL `RANDOM_UNIFORM_DENSITY`). Each point draws from its
    /// own stream seeded by `seed` and its index, so the result does not depend on the
    /// number of threads (PCL seeds one shared generator from `std::random_device`).
    RandomUniformDensity {
        /// The desired number of points within the search radius.
        points_in_radius: usize,
        /// The random seed.
        seed: u64,
    },
}

/// The parameters of [`moving_least_squares`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mls {
    /// The neighbor search radius in meters, inclusive, also the Gaussian weight's width.
    pub radius: f32,
    /// The polynomial order. Orders 0 and 1 fit the plane only, as in PCL.
    pub order: usize,
    /// How points are projected onto the polynomial.
    pub projection: Projection,
    /// Which points are output.
    pub upsampling: Upsampling,
}

impl Mls {
    /// PCL's defaults for `radius`: order 2, [`Projection::Simple`], no upsampling.
    #[must_use]
    pub fn new(radius: f32) -> Self {
        Self {
            radius,
            order: 2,
            projection: Projection::Simple,
            upsampling: Upsampling::None,
        }
    }

    fn check(&self) -> Result<()> {
        let positive = |x: f32| x.is_finite() && x > 0.0;
        if !positive(self.radius) {
            return Err(Error::Value(format!(
                "radius must be positive and finite, not {}",
                self.radius
            )));
        }
        if self.order > MAX_ORDER {
            return Err(Error::Value(format!(
                "order must be at most {MAX_ORDER}, not {}",
                self.order
            )));
        }
        if let Upsampling::SampleLocalPlane { radius, step } = self.upsampling {
            if !positive(radius) || !positive(step) {
                return Err(Error::Value(format!(
                    "the upsampling radius and step must be positive and finite, not {radius} and {step}"
                )));
            }
            if (2.0 * f64::from(radius) / f64::from(step) + 1.0).powi(2) > MAX_SAMPLES_PER_POINT {
                return Err(Error::Value(format!(
                    "an upsampling radius of {radius} with step {step} adds over {MAX_SAMPLES_PER_POINT} points per point"
                )));
            }
        }
        // A kept point has at least 3 neighbors, so it adds at most points_in_radius / 6.
        if let Upsampling::RandomUniformDensity {
            points_in_radius, ..
        } = self.upsampling
            && points_in_radius / 6 > 1 << 20
        {
            return Err(Error::Value(format!(
                "points_in_radius {points_in_radius} adds over {MAX_SAMPLES_PER_POINT} points per point"
            )));
        }
        Ok(())
    }
}

/// Smooths, and optionally upsamples, each batch segment by moving least squares, as PCL's
/// `MovingLeastSquares` with `setComputeNormals(true)`.
///
/// Returns the output cloud and, per output point, the index of the input point it was
/// computed from (PCL's `getCorrespondingIndices`). Output points come in input order, those
/// of one input point together. Each output point copies every attribute of its input point,
/// except [`PointCloud::NORMALS`], set to the normal of the fitted surface at the output
/// point, and [`CURVATURE`], set to the surface variation `λ0 / (λ0 + λ1 + λ2)` of the
/// neighborhood. Normals take the sign of the input point's normal when the cloud has one,
/// else their sign is deterministic but arbitrary, as in [`estimate_normals`](crate::features::estimate_normals).
///
/// Points with fewer than 3 neighbors (the point included), whose neighbors all coincide, or
/// with a NaN or infinite coordinate are dropped, as PCL drops those with fewer than 3. The
/// polynomial is fitted with at least as many neighbors as coefficients,
/// `(order + 1)(order + 2) / 2`, and is used for the projection of the point itself with at
/// least that many, as in PCL; otherwise, or when the fit is singular, the point is projected
/// onto the plane.
///
/// Results do not depend on the number of threads.
///
/// # Errors
/// [`Error::Value`] when the radius or an upsampling length is not positive and finite, the
/// order exceeds [`MAX_ORDER`] or the upsampling could add over 2^20 points per point;
/// [`Error::Shape`] when there are more than `u32::MAX` points.
pub fn moving_least_squares(cloud: &PointCloud, mls: &Mls) -> Result<(PointCloud, Vec<u32>)> {
    mls.check()?;
    let n = cloud.len();
    u32::try_from(n).map_err(|_| Error::Shape(format!("{n} points do not fit u32 indices")))?;
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    let normals: Option<&[[f32; 3]]> = match cloud.attribute(PointCloud::NORMALS) {
        Some(Attribute::F32(b)) if b.shape()[1..] == [3] => Some(b.as_slice()?.as_chunks().0),
        _ => None,
    };
    let radius = f64::from(mls.radius);
    let outputs = Search::Radius(mls.radius).map(cloud, |i, nb| {
        let Some(cov) = covariance_of(points, nb.iter().map(|n| n.index as usize)) else {
            return Vec::new();
        };
        let nb: Vec<Vector3<f64>> = nb
            .iter()
            .map(|n| Vector3::from(points[n.index as usize]).cast())
            .collect();
        // Fewer than u32::MAX points, so the count is exact.
        #[expect(clippy::cast_precision_loss, reason = "exact below 2^53")]
        let mean = nb.iter().sum::<Vector3<f64>>() / nb.len() as f64;
        let query = Vector3::from(points[i]).cast();
        let surface = Surface::fit(query, mean, &cov, &nb, radius, mls.order);
        let mut out = surface.outputs(mls, &nb, i);
        if let Some(reference) = normals.map(|ns| Vector3::from(ns[i]).cast::<f64>()) {
            for (_, normal) in &mut out {
                if normal.dot(&reference) < 0.0 {
                    *normal = -*normal;
                }
            }
        }
        out.into_iter()
            .map(|(p, normal)| (p, normal, surface.curvature))
            .collect()
    })?;

    let mut sources = Vec::new();
    let (mut positions, mut out_normals, mut curvature) = (Vec::new(), Vec::new(), Vec::new());
    for (i, out) in outputs.into_iter().enumerate() {
        for (p, normal, c) in out {
            // Checked above: indices fit u32.
            sources.push(u32::try_from(i).unwrap_or(u32::MAX));
            positions.extend(p.iter().map(|&x| to_f32(x)));
            out_normals.extend(normal.iter().map(|&x| to_f32(x)));
            curvature.push(to_f32(c));
        }
    }
    let selected = cloud.select(&sources)?;
    let m = sources.len();
    let mut out = PointCloud::batched(positions, selected.offsets().to_vec())?;
    for (name, attr) in selected.attributes() {
        out.set_attribute(name, attr.clone())?;
    }
    out.set_attribute(
        PointCloud::NORMALS,
        Attribute::F32(Buffer::new(out_normals, vec![m, 3])?),
    )?;
    out.set_attribute(CURVATURE, Attribute::F32(Buffer::new(curvature, vec![m])?))?;
    Ok((out, sources))
}

/// PCL's `MLSResult`: the local frame and polynomial of one point.
struct Surface {
    query: Vector3<f64>,
    /// The query point projected onto the plane, the frame's origin.
    mean: Vector3<f64>,
    normal: Vector3<f64>,
    u_axis: Vector3<f64>,
    v_axis: Vector3<f64>,
    /// The polynomial coefficients, `None` when not fitted.
    coefficients: Option<DVector<f64>>,
    neighbors: usize,
    curvature: f64,
    order: usize,
}

/// A projected point and its unit normal.
type Projected = (Vector3<f64>, Vector3<f64>);

impl Surface {
    /// PCL's `computeMLSSurface`.
    fn fit(
        query: Vector3<f64>,
        centroid: Vector3<f64>,
        cov: &nalgebra::Matrix3<f64>,
        nb: &[Vector3<f64>],
        radius: f64,
        order: usize,
    ) -> Self {
        let eig = SymmetricEigen::new(*cov);
        let i = eig.eigenvalues.imin();
        let normal = eig.eigenvectors.column(i).normalize();
        let lambda = eig.eigenvalues.map(|l| l.max(0.0));
        let mean = query - (query - centroid).dot(&normal) * normal;
        let v_axis = unit_orthogonal(&normal);
        let u_axis = normal.cross(&v_axis);
        let mut s = Self {
            query,
            mean,
            normal,
            u_axis,
            v_axis,
            coefficients: None,
            neighbors: nb.len(),
            curvature: lambda[i] / lambda.sum(),
            order,
        };
        let count = coefficient_count(order);
        if order > 1 && nb.len() >= count {
            let (mut lhs, mut rhs) = (DMatrix::zeros(count, count), DVector::zeros(count));
            let mut terms = DVector::zeros(count);
            for p in nb {
                let d = p - mean;
                let weight = (-d.dot(&d) / (radius * radius)).exp();
                let (u, v) = (d.dot(&u_axis), d.dot(&v_axis));
                let mut j = 0;
                let mut u_pow = 1.0;
                for ui in 0..=order {
                    let mut v_pow = 1.0;
                    for _ in 0..=order - ui {
                        terms[j] = u_pow * v_pow;
                        j += 1;
                        v_pow *= v;
                    }
                    u_pow *= u;
                }
                lhs.syger(weight, &terms, &terms, 1.0);
                rhs.axpy(weight * d.dot(&normal), &terms, 1.0);
            }
            s.coefficients = lhs
                .cholesky()
                .map(|c| c.solve(&rhs))
                .filter(|c| c.iter().all(|x| x.is_finite()));
        }
        s
    }

    /// The points PCL's `computeMLSPointNormal` outputs for input point `index`.
    fn outputs(&self, mls: &Mls, nb: &[Vector3<f64>], index: usize) -> Vec<Projected> {
        let count = coefficient_count(self.order);
        match mls.upsampling {
            Upsampling::None => vec![self.project_query(mls.projection, count)],
            Upsampling::SampleLocalPlane { radius, step } => {
                let mut out = Vec::new();
                // f32 accumulation, as PCL's loop, so both visit the same grid.
                let mut u = -radius;
                while u <= radius {
                    let mut v = -radius;
                    while v <= radius {
                        if f64::from(u * u + v * v) < f64::from(radius) * f64::from(radius) {
                            out.push(self.project_simple(f64::from(u), f64::from(v)));
                        }
                        v += step;
                    }
                    u += step;
                }
                out
            }
            Upsampling::RandomUniformDensity {
                points_in_radius,
                seed,
            } => {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    clippy::cast_precision_loss,
                    reason = "a non-negative floor below points_in_radius"
                )]
                let add = (points_in_radius as f64 / 2.0 / nb.len() as f64).floor() as usize;
                if add == 0 {
                    return vec![self.project_query(mls.projection, count)];
                }
                let half = f64::from(mls.radius) / 2.0;
                let mut rng = SplitMix(mix(seed, index as u64));
                let mut out = Vec::with_capacity(add);
                while out.len() < add {
                    let u = rng.uniform(half);
                    let v = rng.uniform(half);
                    if u * u + v * v > half * half {
                        continue;
                    }
                    out.push(if self.order > 1 && self.neighbors >= 5 * count {
                        self.project_simple(u, v)
                    } else {
                        self.project_plane(u, v)
                    });
                }
                out
            }
        }
    }

    /// The polynomial coefficients when the polynomial applies.
    fn polynomial(&self) -> Option<&DVector<f64>> {
        self.coefficients.as_ref().filter(|_| self.order > 1)
    }

    /// PCL's `projectQueryPoint`.
    fn project_query(&self, method: Projection, required: usize) -> Projected {
        match self.polynomial() {
            Some(c) if self.neighbors >= required && method != Projection::Plane => {
                if method == Projection::Orthogonal {
                    let d = self.query - self.mean;
                    let (u, v, w) = (
                        d.dot(&self.u_axis),
                        d.dot(&self.v_axis),
                        d.dot(&self.normal),
                    );
                    self.project_orthogonal(c, u, v, w)
                } else {
                    let point = self.mean + c[0] * self.normal;
                    let normal =
                        (self.normal - c[self.order + 1] * self.u_axis - c[1] * self.v_axis)
                            .normalize();
                    (point, normal)
                }
            }
            _ => (self.mean, self.normal),
        }
    }

    /// PCL's `projectPointToMLSPlane`.
    fn project_plane(&self, u: f64, v: f64) -> Projected {
        (self.mean + u * self.u_axis + v * self.v_axis, self.normal)
    }

    /// PCL's `projectPointSimpleToPolynomialSurface`.
    fn project_simple(&self, u: f64, v: f64) -> Projected {
        let Some(c) = self.polynomial() else {
            return self.project_plane(u, v);
        };
        let d = Derivatives::at(c, self.order, u, v);
        let normal = (self.normal - d.z_u * self.u_axis - d.z_v * self.v_axis).normalize();
        (
            self.mean + u * self.u_axis + v * self.v_axis + d.z * self.normal,
            normal,
        )
    }

    /// PCL's `projectPointOrthogonalToPolynomialSurface`, with an iteration cap and a
    /// non-finite step treated as divergence (PCL would return NaN).
    fn project_orthogonal(&self, c: &DVector<f64>, u: f64, v: f64, w: f64) -> Projected {
        let (mut gu, mut gv) = (u, v);
        let mut d = Derivatives::at(c, self.order, gu, gv);
        let mut gw = d.z;
        let dist1 = (gw - w).abs();
        let mut dist2;
        let mut iterations = 0;
        loop {
            let e1 = (gu - u) + d.z_u * gw - d.z_u * w;
            let e2 = (gv - v) + d.z_v * gw - d.z_v * w;
            let f1u = 1.0 + d.z_uu * gw + d.z_u * d.z_u - d.z_uu * w;
            let f1v = d.z_uv * gw + d.z_u * d.z_v - d.z_uv * w;
            let f2u = d.z_uv * gw + d.z_v * d.z_u - d.z_uv * w;
            let f2v = 1.0 + d.z_vv * gw + d.z_v * d.z_v - d.z_vv * w;
            let update = Matrix2::new(f1u, f1v, f2u, f2v)
                .try_inverse()
                .map_or(Vector2::from_element(f64::NAN), |j| {
                    j * Vector2::new(e1, e2)
                });
            gu -= update[0];
            gv -= update[1];
            d = Derivatives::at(c, self.order, gu, gv);
            gw = d.z;
            dist2 = ((gu - u).powi(2) + (gv - v).powi(2) + (gw - w).powi(2)).sqrt();
            let err_total = e1.hypot(e2);
            iterations += 1;
            if !(err_total > 1e-8 && dist2 < dist1) || iterations == MAX_PROJECTION_ITERATIONS {
                break;
            }
        }
        if dist2 > dist1 || !dist2.is_finite() {
            (gu, gv) = (u, v);
            d = Derivatives::at(c, self.order, u, v);
            gw = d.z;
        }
        let normal = (self.normal - d.z_u * self.u_axis - d.z_v * self.v_axis).normalize();
        (
            self.mean + gu * self.u_axis + gv * self.v_axis + gw * self.normal,
            normal,
        )
    }
}

/// PCL's `PolynomialPartialDerivative`: the polynomial's height and partial derivatives.
struct Derivatives {
    z: f64,
    z_u: f64,
    z_v: f64,
    z_uu: f64,
    z_vv: f64,
    z_uv: f64,
}

impl Derivatives {
    /// PCL's `getPolynomialPartialDerivative`.
    #[expect(
        clippy::cast_precision_loss,
        reason = "exponents are at most MAX_ORDER"
    )]
    fn at(c: &DVector<f64>, order: usize, u: f64, v: f64) -> Self {
        let mut d = Self {
            z: 0.0,
            z_u: 0.0,
            z_v: 0.0,
            z_uu: 0.0,
            z_vv: 0.0,
            z_uv: 0.0,
        };
        let mut u_pow = [1.0; MAX_ORDER + 2];
        let mut v_pow = [1.0; MAX_ORDER + 2];
        for k in 1..=order + 1 {
            u_pow[k] = u_pow[k - 1] * u;
            v_pow[k] = v_pow[k - 1] * v;
        }
        let mut j = 0;
        for ui in 0..=order {
            for vi in 0..=order - ui {
                let (a, b) = (ui as f64, vi as f64);
                d.z += u_pow[ui] * v_pow[vi] * c[j];
                if ui >= 1 {
                    d.z_u += c[j] * a * u_pow[ui - 1] * v_pow[vi];
                }
                if vi >= 1 {
                    d.z_v += c[j] * b * u_pow[ui] * v_pow[vi - 1];
                }
                if ui >= 1 && vi >= 1 {
                    d.z_uv += c[j] * a * u_pow[ui - 1] * b * v_pow[vi - 1];
                }
                if ui >= 2 {
                    d.z_uu += c[j] * a * (a - 1.0) * u_pow[ui - 2] * v_pow[vi];
                }
                if vi >= 2 {
                    d.z_vv += c[j] * b * (b - 1.0) * u_pow[ui] * v_pow[vi - 2];
                }
                j += 1;
            }
        }
        d
    }
}

fn coefficient_count(order: usize) -> usize {
    (order + 1) * (order + 2) / 2
}

/// Eigen's `unitOrthogonal` of a 3-vector, which PCL uses for the frame's `v` axis.
fn unit_orthogonal(n: &Vector3<f64>) -> Vector3<f64> {
    // Eigen's isMuchSmallerThan with the double dummy precision.
    let much_smaller = |a: f64, b: f64| a.abs() <= b.abs() * 1e-12;
    if !much_smaller(n.x, n.z) || !much_smaller(n.y, n.z) {
        Vector3::new(-n.y, n.x, 0.0) / n.x.hypot(n.y)
    } else {
        Vector3::new(0.0, -n.z, n.y) / n.y.hypot(n.z)
    }
}

/// The splitmix64 finalizer of `seed` and `i`.
fn mix(seed: u64, i: u64) -> u64 {
    let mut z = seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The splitmix64 generator.
struct SplitMix(u64);

impl SplitMix {
    /// A uniform value in `[-half, half)`.
    #[expect(clippy::cast_precision_loss, reason = "53 bits fit f64 exactly")]
    fn uniform(&mut self, half: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let unit = (mix(self.0, 0) >> 11) as f64 / (1_u64 << 53) as f64;
        half * (2.0 * unit - 1.0)
    }
}

#[expect(clippy::cast_possible_truncation, reason = "f32 is the storage type")]
fn to_f32(x: f64) -> f32 {
    x as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_orthogonal_matches_eigen() {
        let v = unit_orthogonal(&Vector3::new(0.0, 0.0, 1.0));
        assert_eq!(v, Vector3::new(0.0, -1.0, 0.0));
        let v = unit_orthogonal(&Vector3::new(3.0, 4.0, 0.0));
        assert_eq!(v, Vector3::new(-0.8, 0.6, 0.0));
    }

    #[test]
    fn derivatives_of_a_quadratic() {
        // z = 1 + 2v + 3v² + 4u + 5uv + 6u², in PCL's coefficient order.
        let c = DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let d = Derivatives::at(&c, 2, 0.5, -1.0);
        let (u, v) = (0.5, -1.0);
        assert!(
            (d.z - (1.0 + 2.0 * v + 3.0 * v * v + 4.0 * u + 5.0 * u * v + 6.0 * u * u)).abs()
                < 1e-12
        );
        assert!((d.z_u - (4.0 + 5.0 * v + 12.0 * u)).abs() < 1e-12);
        assert!((d.z_v - (2.0 + 6.0 * v + 5.0 * u)).abs() < 1e-12);
        assert!((d.z_uu - 12.0).abs() < 1e-12);
        assert!((d.z_vv - 6.0).abs() < 1e-12);
        assert!((d.z_uv - 5.0).abs() < 1e-12);
    }

    #[test]
    fn uniform_stays_in_range() {
        let mut rng = SplitMix(mix(7, 3));
        for _ in 0..1000 {
            let x = rng.uniform(0.25);
            assert!((-0.25..0.25).contains(&x));
        }
    }
}
