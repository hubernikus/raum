//! Sample consensus (RANSAC) fitting of planes, spheres, cylinders, cones and tori, alone
//! ([`fit`]) or one after another ([`extract`]).
//!
//! # Algorithm
//! Each hypothesis is a [`Model`] through a minimal random sample of the candidate points; it
//! scores the number of inliers, ties going to the smaller sum of squared distances, then to
//! the earlier hypothesis. Each new best hypothesis is refined by least squares on its inliers
//! (planes by PCA, the others by Levenberg-Marquardt on the geometric distance), its inliers
//! are selected again with the refined model, and both steps repeat until the set settles; the
//! refined inlier count drives the stopping criterion (LO-RANSAC).
//!
//! The minimal samples follow Schnabel, Wahl and Klein, "Efficient RANSAC for Point-Cloud
//! Shape Detection" (2007): a plane from 3 points, a sphere from 4 points, a cylinder from 2
//! points with normals (axis along `n0 × n1`), a cone from 3 points with normals (apex where
//! their tangent planes meet). A torus comes from 4 points with normals: its axis is a line
//! meeting all 4 normal lines (Lukács, Marshall and Martin, "Faithful Least-Squares Fitting of
//! Spheres, Cylinders, Cones and Tori for Reliable Segmentation", 1998), and its tube circle
//! is fitted to the samples in the meridian plane. Cylinders, cones and tori therefore need
//! [`PointCloud::NORMALS`]; their sign does not matter. This is a clean-room implementation
//! from the papers, not a port of PCL.
//!
//! # Inliers
//! A point is an inlier when its distance to the surface is at most
//! [`Settings::distance_threshold`] (inclusive; `Open3D` and PCL take strictly less) and,
//! when [`Settings::max_normal_angle_deg`] is set, the angle between its normal and the
//! surface normal, ignoring the sign, is at most that angle (Schnabel et al.; PCL's
//! `SACMODEL_NORMAL_*` models blend the angle into the distance with a weight instead).
//! Only candidates can be inliers: points with finite coordinates and, where normals are used,
//! a finite non-zero normal.
//!
//! # Determinism
//! Hypothesis `i` draws its sample from its own generator seeded by [`Settings::seed`] and
//! `i`. Hypotheses run in parallel in batches of [`BATCH`]; after each batch the number of
//! hypotheses needed for [`Settings::probability`] is updated as in `Open3D`,
//! `ln(1 - p) / ln(1 - w^s)` for the refined inlier ratio `w` and sample size `s`. Results therefore do not
//! depend on the number of threads, and sums run in fixed chunks for the same reason.

use std::str::FromStr;

use nalgebra::{DMatrix, DVector, Matrix2, Matrix3, Point3, SymmetricEigen, Vector2, Vector3};
use rayon::prelude::*;

use crate::core::{Attribute, Error, PointCloud, Result};

/// The number of hypotheses evaluated between two checks of the stopping criterion.
pub const BATCH: usize = 32;

/// Rounds of refinement and inlier reselection after the best hypothesis.
const REFINE_ROUNDS: usize = 10;

/// Points per chunk of the deterministic parallel sums.
const CHUNK: usize = 4096;

/// A primitive shape [`fit`] can look for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Primitive {
    /// A plane, from 3 points.
    Plane,
    /// A sphere, from 4 points.
    Sphere,
    /// An infinite circular cylinder, from 2 points with normals.
    Cylinder,
    /// One nappe of an infinite circular cone, from 3 points with normals.
    Cone,
    /// A torus, from 4 points with normals.
    Torus,
}

impl Primitive {
    /// The lower-case name, as [`FromStr`] reads it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Plane => "plane",
            Self::Sphere => "sphere",
            Self::Cylinder => "cylinder",
            Self::Cone => "cone",
            Self::Torus => "torus",
        }
    }

    /// The number of points of a minimal sample.
    #[must_use]
    pub fn sample_size(self) -> usize {
        match self {
            Self::Plane | Self::Cone => 3,
            Self::Sphere | Self::Torus => 4,
            Self::Cylinder => 2,
        }
    }

    /// The number of parameters of its [`Model::params`].
    #[must_use]
    pub fn param_count(self) -> usize {
        match self {
            Self::Plane | Self::Sphere => 4,
            Self::Cylinder | Self::Cone => 7,
            Self::Torus => 8,
        }
    }

    /// Whether the minimal sample needs normals.
    #[must_use]
    pub fn needs_normals(self) -> bool {
        matches!(self, Self::Cylinder | Self::Cone | Self::Torus)
    }
}

impl FromStr for Primitive {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "plane" => Ok(Self::Plane),
            "sphere" => Ok(Self::Sphere),
            "cylinder" => Ok(Self::Cylinder),
            "cone" => Ok(Self::Cone),
            "torus" => Ok(Self::Torus),
            _ => Err(Error::Value(format!(
                "unknown primitive {s:?}; use plane, sphere, cylinder, cone or torus"
            ))),
        }
    }
}

/// A fitted primitive, in meters and radians.
///
/// Unit directions (`normal`, `axis`) of planes, cylinders and tori are signed so that their
/// component of largest magnitude is positive; a cone's axis points from the apex into the
/// cone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Model {
    /// The points `x` with `normal · x + offset = 0`, as `Open3D`'s `[a, b, c, d]`.
    Plane {
        /// The unit normal.
        normal: Vector3<f64>,
        /// The signed distance of the origin along `-normal`.
        offset: f64,
    },
    /// The points at `radius` from `center`.
    Sphere {
        /// The center.
        center: Point3<f64>,
        /// The radius.
        radius: f64,
    },
    /// The points at `radius` from the line through `point` along `axis`.
    Cylinder {
        /// The point of the axis nearest to the centroid of the inliers.
        point: Point3<f64>,
        /// The unit axis direction.
        axis: Vector3<f64>,
        /// The radius.
        radius: f64,
    },
    /// The points `x` whose direction `x - apex` makes `half_angle` with `axis`.
    Cone {
        /// The apex.
        apex: Point3<f64>,
        /// The unit axis, from the apex into the cone.
        axis: Vector3<f64>,
        /// The angle between the axis and the surface, in `(0, pi/2)` radians.
        half_angle: f64,
    },
    /// The points at `minor_radius` from the circle of `major_radius` around `center` in the
    /// plane perpendicular to `axis`.
    Torus {
        /// The center.
        center: Point3<f64>,
        /// The unit axis of revolution.
        axis: Vector3<f64>,
        /// The radius of the tube's center circle.
        major_radius: f64,
        /// The radius of the tube.
        minor_radius: f64,
    },
}

impl Model {
    /// The primitive this model is.
    #[must_use]
    pub fn primitive(&self) -> Primitive {
        match self {
            Self::Plane { .. } => Primitive::Plane,
            Self::Sphere { .. } => Primitive::Sphere,
            Self::Cylinder { .. } => Primitive::Cylinder,
            Self::Cone { .. } => Primitive::Cone,
            Self::Torus { .. } => Primitive::Torus,
        }
    }

    /// The parameters as one flat vector:
    /// - plane `[nx, ny, nz, offset]` (4, `Open3D`'s plane model);
    /// - sphere `[cx, cy, cz, radius]` (4, PCL's order);
    /// - cylinder `[px, py, pz, ax, ay, az, radius]` (7, PCL's order);
    /// - cone `[apex_x, apex_y, apex_z, ax, ay, az, half_angle]` (7, PCL's order);
    /// - torus `[cx, cy, cz, ax, ay, az, major_radius, minor_radius]` (8; PCL puts the radii
    ///   first).
    #[must_use]
    pub fn params(&self) -> Vec<f64> {
        match *self {
            Self::Plane { normal, offset } => vec![normal.x, normal.y, normal.z, offset],
            Self::Sphere { center, radius } => vec![center.x, center.y, center.z, radius],
            Self::Cylinder {
                point,
                axis,
                radius,
            } => [point.coords.as_slice(), axis.as_slice(), &[radius]].concat(),
            Self::Cone {
                apex,
                axis,
                half_angle,
            } => [apex.coords.as_slice(), axis.as_slice(), &[half_angle]].concat(),
            Self::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
            } => [
                center.coords.as_slice(),
                axis.as_slice(),
                &[major_radius, minor_radius],
            ]
            .concat(),
        }
    }

    /// The model of `primitive` with the flat `params` of [`Model::params`]; directions are
    /// normalized, nothing else is checked.
    ///
    /// # Errors
    /// [`Error::Shape`] when the number of parameters does not match the primitive.
    pub fn from_params(primitive: Primitive, params: &[f64]) -> Result<Self> {
        let want = primitive.param_count();
        if params.len() != want {
            return Err(Error::Shape(format!(
                "a {} has {want} parameters, not {}",
                primitive.name(),
                params.len()
            )));
        }
        let v = |i: usize| Vector3::new(params[i], params[i + 1], params[i + 2]);
        let p = |i: usize| Point3::from(v(i));
        Ok(match primitive {
            Primitive::Plane => Self::Plane {
                normal: v(0).normalize(),
                offset: params[3] / v(0).norm(),
            },
            Primitive::Sphere => Self::Sphere {
                center: p(0),
                radius: params[3],
            },
            Primitive::Cylinder => Self::Cylinder {
                point: p(0),
                axis: v(3).normalize(),
                radius: params[6],
            },
            Primitive::Cone => Self::Cone {
                apex: p(0),
                axis: v(3).normalize(),
                half_angle: params[6],
            },
            Primitive::Torus => Self::Torus {
                center: p(0),
                axis: v(3).normalize(),
                major_radius: params[6],
                minor_radius: params[7],
            },
        })
    }

    /// The distance from `x` to the surface.
    #[must_use]
    pub fn distance(&self, x: &Point3<f64>) -> f64 {
        self.signed_distance(x).abs()
    }

    /// The signed distance from `x` to the surface, positive outside spheres, cylinders,
    /// cones and tori and on the normal's side of a plane; behind a cone's apex the distance
    /// to the apex.
    fn signed_distance(&self, x: &Point3<f64>) -> f64 {
        self.surface(x).0
    }

    /// The signed distance from `x` to the surface and the unit surface normal at the
    /// nearest surface point, `[0, 0, 0]` where it is undefined (on an axis or a center).
    fn surface(&self, x: &Point3<f64>) -> (f64, Vector3<f64>) {
        match *self {
            Self::Plane { normal, offset } => (normal.dot(&x.coords) + offset, normal),
            Self::Sphere { center, radius } => {
                let v = x - center;
                let d = v.norm();
                (d - radius, unit(v, d))
            }
            Self::Cylinder {
                point,
                axis,
                radius,
            } => {
                let (_, radial) = split(x - point, axis);
                let rho = radial.norm();
                (rho - radius, unit(radial, rho))
            }
            Self::Cone {
                apex,
                axis,
                half_angle,
            } => {
                let v = x - apex;
                let (h, radial) = split(v, axis);
                let rho = radial.norm();
                let (sin, cos) = half_angle.sin_cos();
                if rho * sin + h * cos >= 0.0 {
                    (rho * cos - h * sin, unit(radial, rho) * cos - axis * sin)
                } else {
                    let d = v.norm();
                    (d, unit(v, d))
                }
            }
            Self::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
            } => {
                let (h, radial) = split(x - center, axis);
                let rho = radial.norm();
                let tube = unit(radial, rho) * (rho - major_radius) + axis * h;
                // On the axis the radial direction is undefined but the distance is not.
                let d = (rho - major_radius).hypot(h);
                (d - minor_radius, unit(tube, d))
            }
        }
    }

    fn is_finite(&self) -> bool {
        self.params().iter().all(|v| v.is_finite())
    }
}

/// `v / norm`, or zero when `norm` is zero.
fn unit(v: Vector3<f64>, norm: f64) -> Vector3<f64> {
    if norm > 0.0 {
        v / norm
    } else {
        Vector3::zeros()
    }
}

/// `v` split into its component along the unit `axis` and the rest.
fn split(v: Vector3<f64>, axis: Vector3<f64>) -> (f64, Vector3<f64>) {
    let h = v.dot(&axis);
    (h, v - axis * h)
}

/// `d` signed so that its component of largest magnitude is positive.
fn canonical(d: Vector3<f64>) -> Vector3<f64> {
    if d[d.iamax()] < 0.0 { -d } else { d }
}

/// The settings of [`fit`] and [`extract`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The largest distance in meters of an inlier to the surface, inclusive.
    pub distance_threshold: f32,
    /// When set, the largest angle in degrees between an inlier's normal and the surface
    /// normal, ignoring their signs; needs normals for every primitive.
    pub max_normal_angle_deg: Option<f32>,
    /// The largest number of hypotheses.
    pub max_iterations: usize,
    /// Stop once the best model was found with this probability, in `(0, 1]`; 1 never stops
    /// early.
    pub probability: f64,
    /// The seed of the hypotheses' samples.
    pub seed: u64,
}

impl Settings {
    /// Settings with the inlier distance `distance_threshold` in meters, at most 1000
    /// hypotheses, `Open3D`'s default probability `0.999_999_99`, seed 0 and no normal test.
    #[must_use]
    pub fn new(distance_threshold: f32) -> Self {
        Self {
            distance_threshold,
            max_normal_angle_deg: None,
            max_iterations: 1000,
            probability: 0.999_999_99,
            seed: 0,
        }
    }

    fn check(&self) -> Result<()> {
        let t = self.distance_threshold;
        if !(t.is_finite() && t > 0.0) {
            return Err(Error::Value(format!(
                "distance_threshold must be positive and finite, not {t}"
            )));
        }
        if let Some(a) = self.max_normal_angle_deg
            && !(0.0..=90.0).contains(&a)
        {
            return Err(Error::Value(format!(
                "max_normal_angle_deg must be in [0, 90], not {a}"
            )));
        }
        if self.max_iterations == 0 {
            return Err(Error::Value("max_iterations must be positive".into()));
        }
        if !(self.probability > 0.0 && self.probability <= 1.0) {
            return Err(Error::Value(format!(
                "probability must be in (0, 1], not {}",
                self.probability
            )));
        }
        Ok(())
    }
}

/// A primitive found by [`fit`] or [`extract`].
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    /// The refined model.
    pub model: Model,
    /// The indices of the inliers of `model` in the whole cloud, increasing.
    pub inliers: Vec<u32>,
    /// The root mean square distance of the inliers to `model`, in meters.
    pub rmse: f64,
    /// The number of hypotheses evaluated.
    pub iterations: usize,
}

/// The best `primitive` in each batch segment, or `None` where the segment has fewer
/// candidates than a minimal sample or no sample gave a model; as fitting each cloud alone.
///
/// # Errors
/// [`Error::Value`] for invalid settings, or when normals are needed (cylinders, cones, tori,
/// or a normal angle test) and the cloud has no f32 `[N, 3]` [`PointCloud::NORMALS`];
/// [`Error::Shape`] when there are more than `u32::MAX` points.
pub fn fit(
    cloud: &PointCloud,
    primitive: Primitive,
    settings: &Settings,
) -> Result<Vec<Option<Fit>>> {
    settings.check()?;
    let data = Data::new(
        cloud,
        settings.max_normal_angle_deg.is_some() || primitive.needs_normals(),
    )?;
    Ok(cloud
        .offsets()
        .windows(2)
        .map(|w| {
            let c = data.candidates(w[0]..w[1], &[]);
            ransac(&c, primitive, settings, settings.seed)
        })
        .collect())
}

/// Primitives found one after another in each batch segment: each round fits every primitive
/// of `primitives` to the points no earlier round took, keeps the fit with the most inliers
/// (ties to the earlier primitive) and removes its inliers. Stops after `max_models` fits or
/// when the best fit has fewer than `min_inliers` inliers.
///
/// Round `r` fits `primitives[j]` with a seed derived from [`Settings::seed`], `r` and `j`.
///
/// # Errors
/// As [`fit`] for any of `primitives`; [`Error::Value`] when `primitives` is empty or
/// `min_inliers` is 0.
pub fn extract(
    cloud: &PointCloud,
    primitives: &[Primitive],
    settings: &Settings,
    min_inliers: usize,
    max_models: usize,
) -> Result<Vec<Vec<Fit>>> {
    settings.check()?;
    if primitives.is_empty() || min_inliers == 0 {
        return Err(Error::Value(
            "extract needs at least one primitive and a positive min_inliers".into(),
        ));
    }
    let needs =
        settings.max_normal_angle_deg.is_some() || primitives.iter().any(|p| p.needs_normals());
    let data = Data::new(cloud, needs)?;
    let mut out = Vec::with_capacity(cloud.batch_size());
    for w in cloud.offsets().windows(2) {
        let mut taken = vec![false; w[1] - w[0]];
        let mut fits = Vec::new();
        for round in 0..max_models {
            let mut best: Option<Fit> = None;
            let c = data.candidates(w[0]..w[1], &taken);
            for (j, &primitive) in primitives.iter().enumerate() {
                let seed = mix(mix(settings.seed ^ 0x5eed, round as u64), j as u64);
                if let Some(f) = ransac(&c, primitive, settings, seed)
                    && best
                        .as_ref()
                        .is_none_or(|b| f.inliers.len() > b.inliers.len())
                {
                    best = Some(f);
                }
            }
            let Some(best) = best.filter(|b| b.inliers.len() >= min_inliers) else {
                break;
            };
            for &i in &best.inliers {
                taken[i as usize - w[0]] = true;
            }
            fits.push(best);
        }
        out.push(fits);
    }
    Ok(out)
}

/// The positions and, where needed, unit normals of a cloud in f64.
struct Data {
    points: Vec<Point3<f64>>,
    /// Empty when normals are not used; `None` for invalid normals.
    normals: Vec<Option<Vector3<f64>>>,
}

impl Data {
    fn new(cloud: &PointCloud, use_normals: bool) -> Result<Self> {
        if u32::try_from(cloud.len()).is_err() {
            return Err(Error::Shape(format!(
                "{} points do not fit u32 indices",
                cloud.len()
            )));
        }
        let raw: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
        let points = raw.iter().map(|p| Point3::from(*p).cast()).collect();
        let normals = if use_normals {
            let raw: &[[f32; 3]] = match cloud.attribute(PointCloud::NORMALS) {
                Some(Attribute::F32(b)) if b.shape()[1..] == [3] => b.as_slice()?.as_chunks().0,
                _ => {
                    return Err(Error::Value(
                        "this fit needs f32 [N, 3] normals; estimate them first".into(),
                    ));
                }
            };
            raw.iter()
                .map(|n| {
                    let n = Vector3::from(*n).cast::<f64>();
                    let norm = n.norm();
                    (norm.is_finite() && norm > 0.0).then(|| n / norm)
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self { points, normals })
    }

    /// The candidates of the points in `range` not marked in `taken` (indexed from the start
    /// of `range`; empty marks none).
    fn candidates(&self, range: std::ops::Range<usize>, taken: &[bool]) -> Candidates {
        let start = range.start;
        let mut c = Candidates::default();
        for i in range {
            if taken.get(i - start).copied().unwrap_or(false) {
                continue;
            }
            let p = self.points[i];
            if !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            if !self.normals.is_empty() {
                let Some(n) = self.normals[i] else { continue };
                c.normals.push(n);
            }
            #[expect(clippy::cast_possible_truncation, reason = "Data::new checks u32")]
            c.indices.push(i as u32);
            c.points.push(p);
        }
        c
    }
}

#[derive(Default)]
struct Candidates {
    indices: Vec<u32>,
    points: Vec<Point3<f64>>,
    /// Empty when normals are not used.
    normals: Vec<Vector3<f64>>,
}

/// The inlier test of `settings`.
struct Test {
    threshold: f64,
    /// The cosine of the largest normal angle, when normals are tested.
    min_cos: Option<f64>,
}

impl Test {
    fn new(settings: &Settings) -> Self {
        Self {
            threshold: f64::from(settings.distance_threshold),
            min_cos: settings
                .max_normal_angle_deg
                .map(|a| f64::from(a).to_radians().cos()),
        }
    }

    /// The distance of candidate `i` to `model` when it is an inlier.
    fn inlier(&self, model: &Model, c: &Candidates, i: usize) -> Option<f64> {
        let (d, normal) = model.surface(&c.points[i]);
        let d = d.abs();
        let angle_ok = self
            .min_cos
            .is_none_or(|m| normal.dot(&c.normals[i]).abs() >= m);
        (d <= self.threshold && angle_ok).then_some(d)
    }

    /// The number of inliers of `model` and the sum of their squared distances, or `None` as
    /// soon as fewer than `floor` inliers are reachable: such a model cannot beat a best one with
    /// `floor` inliers, so skipping the rest changes no result and saves most of the work.
    fn score(&self, model: &Model, c: &Candidates, floor: usize) -> Option<(usize, f64)> {
        let n = c.points.len();
        let (mut count, mut sse) = (0, 0.0);
        for i in 0..n {
            if let Some(d) = self.inlier(model, c, i) {
                count += 1;
                sse += d * d;
            } else if count + (n - i - 1) < floor {
                return None;
            }
        }
        Some((count, sse))
    }

    /// The candidate positions (into `c`) of the inliers of `model`.
    fn inliers(&self, model: &Model, c: &Candidates) -> Vec<usize> {
        let found: Vec<Vec<usize>> = (0..c.points.len())
            .collect::<Vec<_>>()
            .par_chunks(CHUNK)
            .map(|ch| {
                ch.iter()
                    .copied()
                    .filter(|&i| self.inlier(model, c, i).is_some())
                    .collect()
            })
            .collect();
        found.concat()
    }
}

/// RANSAC of `primitive` on the candidates `c`, refined.
fn ransac(c: &Candidates, primitive: Primitive, settings: &Settings, seed: u64) -> Option<Fit> {
    let n = c.points.len();
    let s = primitive.sample_size();
    if n < s {
        return None;
    }
    let test = Test::new(settings);
    let mut best: Option<(usize, f64, Model)> = None;
    let mut polished: Option<(Vec<usize>, Model)> = None;
    let (mut done, mut needed) = (0, settings.max_iterations);
    while done < needed {
        let end = (done + BATCH).min(settings.max_iterations);
        // Only the best of earlier batches, so the result does not depend on the threads.
        let floor = best.as_ref().map_or(0, |b| b.0);
        let scored: Vec<Option<(usize, f64, Model)>> = (done..end)
            .into_par_iter()
            .map(|i| {
                let sample = draw(n, s, mix(seed, i as u64));
                let model = minimal(primitive, c, &sample)?;
                let (count, sse) = test.score(&model, c, floor)?;
                Some((count, sse, model))
            })
            .collect();
        let mut improved = false;
        for (count, sse, model) in scored.into_iter().flatten() {
            if best
                .as_ref()
                .is_none_or(|b| count > b.0 || (count == b.0 && sse < b.1))
            {
                best = Some((count, sse, model));
                improved = true;
            }
        }
        done = end;
        if let Some(b) = best.as_ref().filter(|b| improved && b.0 > 0) {
            // Local optimization (Chum, Matas and Kittler, "Locally Optimized RANSAC", 2003):
            // a noisy minimal sample of a curved primitive misses much of its inlier band, so
            // the raw count underestimates the inlier ratio and the stopping criterion asks for
            // far more hypotheses (a torus about 17 times more) than the refined count does.
            let p = polish(b.2, c, &test);
            needed = needed.min(required(p.0.len().max(b.0), n, s, settings.probability));
            polished = Some(p);
        }
    }
    let (inliers, model) = polished?;
    let sse: f64 = sum_chunks(&inliers, |&i| model.distance(&c.points[i]).powi(2));
    Some(Fit {
        model,
        rmse: (sse / count_f64(inliers.len())).sqrt(),
        inliers: inliers.iter().map(|&i| c.indices[i]).collect(),
        iterations: done,
    })
}

/// `model` refined on its inliers among `c` and its inliers selected again, alternately: a
/// hypothesis drawn from noisy samples selects a biased inlier band, so one refinement stops
/// short of the optimum. Stops when the inlier set settles or after [`REFINE_ROUNDS`].
fn polish(model: Model, c: &Candidates, test: &Test) -> (Vec<usize>, Model) {
    let (mut inliers, mut model) = (test.inliers(&model, c), model);
    for _ in 0..REFINE_ROUNDS {
        let Some((next, m)) = refine(&model, c, &inliers)
            .map(|m| (test.inliers(&m, c), m))
            .filter(|(i, _)| !i.is_empty())
        else {
            break;
        };
        let settled = next == inliers;
        (inliers, model) = (next, m);
        if settled {
            break;
        }
    }
    (inliers, model)
}

/// The number of hypotheses after which a model with `inliers` of `n` candidates was drawn
/// with `probability`, as `Open3D` computes it.
fn required(inliers: usize, n: usize, s: usize, probability: f64) -> usize {
    let w = (count_f64(inliers) / count_f64(n)).powi(i32::try_from(s).unwrap_or(i32::MAX));
    if w >= 1.0 {
        return 0;
    }
    let k = (-probability).ln_1p() / (-w).ln_1p();
    if k.is_finite() && k >= 0.0 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "finite, non-negative and saturating"
        )]
        return k.ceil() as usize;
    }
    usize::MAX
}

/// splitmix64's output function, to derive independent seeds.
fn mix(seed: u64, i: u64) -> u64 {
    let mut z = seed
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(i.wrapping_mul(0xd1b5_4a32_d192_ed03));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `s` distinct indices below `n`, drawn uniformly from the generator seeded by `seed`.
fn draw(n: usize, s: usize, seed: u64) -> [usize; 4] {
    let mut out = [0; 4];
    let mut state = seed;
    let mut k = 0;
    while k < s {
        state = mix(state, 1);
        // Multiply-shift maps the 64 random bits to [0, n) with a bias below n / 2^64.
        #[expect(clippy::cast_possible_truncation, reason = "the result is below n")]
        let i = ((u128::from(state) * n as u128) >> 64) as usize;
        if !out[..k].contains(&i) {
            out[k] = i;
            k += 1;
        }
    }
    out
}

/// The model of `primitive` through the minimal `sample` of candidates, if not degenerate.
fn minimal(primitive: Primitive, c: &Candidates, sample: &[usize; 4]) -> Option<Model> {
    let p = |k: usize| c.points[sample[k]];
    let n = |k: usize| c.normals[sample[k]];
    let model = match primitive {
        Primitive::Plane => plane3([p(0), p(1), p(2)]),
        Primitive::Sphere => sphere4([p(0), p(1), p(2), p(3)]),
        Primitive::Cylinder => cylinder2([p(0), p(1)], [n(0), n(1)]),
        Primitive::Cone => cone3([p(0), p(1), p(2)], [n(0), n(1), n(2)]),
        Primitive::Torus => torus4([p(0), p(1), p(2), p(3)], [n(0), n(1), n(2), n(3)]),
    }?;
    model.is_finite().then_some(model)
}

/// Relative size below which a cross product or determinant counts as degenerate.
const DEGENERATE: f64 = 1e-9;
/// The sine of the smallest angle between two sample normals of a cylinder.
const MIN_NORMAL_SINE: f64 = 1e-3;

fn plane3(p: [Point3<f64>; 3]) -> Option<Model> {
    let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
    let cross = e1.cross(&e2);
    let norm = cross.norm();
    if norm <= DEGENERATE * e1.norm() * e2.norm() || norm == 0.0 {
        return None;
    }
    let normal = canonical(cross / norm);
    Some(Model::Plane {
        normal,
        offset: -normal.dot(&p[0].coords),
    })
}

fn sphere4(p: [Point3<f64>; 4]) -> Option<Model> {
    // The center c' relative to p0 solves 2 q_i · c' = |q_i|^2 for q_i = p_i - p0.
    let q = [p[1] - p[0], p[2] - p[0], p[3] - p[0]];
    let m = Matrix3::from_rows(&[q[0].transpose(), q[1].transpose(), q[2].transpose()]) * 2.0;
    let scale = 8.0 * q[0].norm() * q[1].norm() * q[2].norm();
    if m.determinant().abs() <= DEGENERATE * scale || scale == 0.0 {
        return None;
    }
    let c = m.lu().solve(&Vector3::new(
        q[0].norm_squared(),
        q[1].norm_squared(),
        q[2].norm_squared(),
    ))?;
    Some(Model::Sphere {
        center: p[0] + c,
        radius: c.norm(),
    })
}

fn cylinder2(p: [Point3<f64>; 2], n: [Vector3<f64>; 2]) -> Option<Model> {
    let cross = n[0].cross(&n[1]);
    let sine = cross.norm();
    if sine < MIN_NORMAL_SINE {
        return None;
    }
    let axis = canonical(cross / sine);
    // The normal lines p_i + t_i n_i meet the axis; in the plane across it they intersect.
    let (_, w) = split(p[1] - p[0], axis);
    let (m0, m1) = (split(n[0], axis).1, split(n[1], axis).1);
    let normal_eq = Matrix2::new(m0.dot(&m0), -m0.dot(&m1), -m0.dot(&m1), m1.dot(&m1));
    let t = normal_eq
        .lu()
        .solve(&Vector2::new(m0.dot(&w), -m1.dot(&w)))?;
    let center = p[0] + m0 * t[0];
    let r0 = split(p[0] - center, axis).1.norm();
    let r1 = split(p[1] - center, axis).1.norm();
    Some(Model::Cylinder {
        point: center,
        axis,
        radius: f64::midpoint(r0, r1),
    })
}

fn cone3(p: [Point3<f64>; 3], n: [Vector3<f64>; 3]) -> Option<Model> {
    // The apex lies on the three tangent planes n_i · (x - p_i) = 0.
    let m = Matrix3::from_rows(&[n[0].transpose(), n[1].transpose(), n[2].transpose()]);
    if m.determinant().abs() <= MIN_NORMAL_SINE.powi(2) {
        return None;
    }
    let rhs = Vector3::new(
        n[0].dot(&p[0].coords),
        n[1].dot(&p[1].coords),
        n[2].dot(&p[2].coords),
    );
    let apex = Point3::from(m.lu().solve(&rhs)?);
    // The unit directions from the apex end on a circle around the axis.
    let d = p.map(|x| (x - apex).try_normalize(0.0));
    let [Some(d0), Some(d1), Some(d2)] = d else {
        return None;
    };
    let mut axis = (d1 - d0).cross(&(d2 - d0)).try_normalize(DEGENERATE)?;
    if axis.dot(&(d0 + d1 + d2)) < 0.0 {
        axis = -axis;
    }
    let cos = [d0, d1, d2].map(|d| d.dot(&axis));
    if cos.iter().any(|&c| c <= 0.0) {
        return None;
    }
    let half_angle = cos.iter().map(|c| c.clamp(-1.0, 1.0).acos()).sum::<f64>() / 3.0;
    (half_angle > 0.0 && half_angle < std::f64::consts::FRAC_PI_2).then_some(Model::Cone {
        apex,
        axis,
        half_angle,
    })
}

fn torus4(p: [Point3<f64>; 4], n: [Vector3<f64>; 4]) -> Option<Model> {
    // The axis is a line through Q0 = p0 + t0 n0 and Q1 = p1 + t1 n1 that also meets the
    // normal lines of p2 and p3: (Q1 - Q0) x (p_i - Q0) . n_i = 0, which expands to
    // A_i + B_i t0 + C_i t1 + D_i t0 t1 = 0.
    let e = p[1] - p[0];
    let coef = |i: usize| {
        let g = p[i] - p[0];
        (
            e.cross(&g).dot(&n[i]),
            -n[0].cross(&(p[i] - p[1])).dot(&n[i]),
            n[1].cross(&g).dot(&n[i]),
            n[0].cross(&n[1]).dot(&n[i]),
        )
    };
    let (a2, b2, c2, d2) = coef(2);
    let (a3, b3, c3, d3) = coef(3);
    // Eliminating t0 leaves a quadratic in t1.
    let qa = c3 * d2 - c2 * d3;
    let qb = a3 * d2 + c3 * b2 - a2 * d3 - c2 * b3;
    let qc = a3 * b2 - a2 * b3;
    let scale = qa.abs().max(qb.abs()).max(qc.abs());
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let mut roots = Vec::with_capacity(2);
    if qa.abs() <= DEGENERATE * scale {
        roots.push(-qc / qb);
    } else {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc < 0.0 {
            return None;
        }
        // The numerically stable pair of roots.
        let q = -0.5 * (qb + qb.signum() * disc.sqrt());
        roots.extend([q / qa, qc / q]);
    }
    roots
        .into_iter()
        .filter_map(|t1| {
            let den = b2 + d2 * t1;
            let t0 = if den.abs() > DEGENERATE * scale {
                -(a2 + c2 * t1) / den
            } else {
                -(a3 + c3 * t1) / (b3 + d3 * t1)
            };
            let q0 = p[0] + n[0] * t0;
            let axis = canonical((p[1] + n[1] * t1 - q0).try_normalize(DEGENERATE)?);
            torus_on_axis(q0, axis, &p, &n)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(m, _)| m)
}

/// The torus around the line through `origin` along `axis` whose tube circle best fits the
/// samples in the meridian plane, and the spread of their distances to that circle.
fn torus_on_axis(
    origin: Point3<f64>,
    axis: Vector3<f64>,
    p: &[Point3<f64>; 4],
    n: &[Vector3<f64>; 4],
) -> Option<(Model, f64)> {
    // In (radial, height) coordinates, every sample's normal line passes the tube center.
    let mut lhs = Matrix2::zeros();
    let mut rhs = Vector2::zeros();
    let mut meridian = [Vector2::zeros(); 4];
    for k in 0..4 {
        let (height, radial) = split(p[k] - origin, axis);
        let rho = radial.norm();
        if rho == 0.0 {
            return None;
        }
        meridian[k] = Vector2::new(rho, height);
        let dir =
            Vector2::new(n[k].dot(&(radial / rho)), n[k].dot(&axis)).try_normalize(DEGENERATE)?;
        let perp = Vector2::new(-dir.y, dir.x);
        let proj = perp * perp.transpose();
        lhs += proj;
        rhs += proj * meridian[k];
    }
    let tube = lhs.lu().solve(&rhs)?;
    let dist = meridian.map(|m| (m - tube).norm());
    let minor = dist.iter().sum::<f64>() / 4.0;
    let spread = dist.iter().map(|d| (d - minor).powi(2)).sum::<f64>();
    (tube.x > 0.0 && minor > 0.0).then_some((
        Model::Torus {
            center: origin + axis * tube.y,
            axis,
            major_radius: tube.x,
            minor_radius: minor,
        },
        spread,
    ))
}

/// The model refined by least squares on the candidates `inliers`, if that succeeds.
fn refine(model: &Model, c: &Candidates, inliers: &[usize]) -> Option<Model> {
    let pts: Vec<Point3<f64>> = inliers.iter().map(|&i| c.points[i]).collect();
    let primitive = model.primitive();
    let refined = if primitive == Primitive::Plane {
        refine_plane(&pts)?
    } else {
        let x = levenberg_marquardt(DVector::from_vec(model.params()), &pts, |x, p| {
            Model::from_params(primitive, x.as_slice()).map_or(f64::NAN, |m| m.signed_distance(p))
        })?;
        canonical_model(Model::from_params(primitive, x.as_slice()).ok()?, &pts)?
    };
    refined.is_finite().then_some(refined)
}

/// The total least-squares plane of `pts`: through their centroid, normal to the direction of
/// least variance; accumulated in f64 around the centroid.
fn refine_plane(pts: &[Point3<f64>]) -> Option<Model> {
    if pts.len() < 3 {
        return None;
    }
    let centroid: Vector3<f64> = sum_chunks(pts, |p| p.coords) / count_f64(pts.len());
    let cov: Matrix3<f64> = sum_chunks(pts, |p| {
        let d = p.coords - centroid;
        d * d.transpose()
    });
    let eig = SymmetricEigen::new(cov);
    let normal = canonical(eig.eigenvectors.column(eig.eigenvalues.imin()).into_owned());
    Some(Model::Plane {
        normal,
        offset: -normal.dot(&centroid),
    })
}

/// `model` with its directions canonical and a cylinder's point nearest the centroid of `pts`,
/// or `None` when its sizes left their valid range.
fn canonical_model(model: Model, pts: &[Point3<f64>]) -> Option<Model> {
    let model = match model {
        Model::Sphere { center, radius } => Model::Sphere {
            center,
            radius: radius.abs(),
        },
        Model::Cylinder {
            point,
            axis,
            radius,
        } => {
            let centroid = Point3::from(sum_chunks(pts, |p| p.coords) / count_f64(pts.len()));
            let axis = canonical(axis);
            Model::Cylinder {
                point: point + axis * (centroid - point).dot(&axis),
                axis,
                radius: radius.abs(),
            }
        }
        Model::Cone { half_angle, .. } => {
            if !(half_angle > 0.0 && half_angle < std::f64::consts::FRAC_PI_2) {
                return None;
            }
            model
        }
        Model::Torus {
            center,
            axis,
            major_radius,
            minor_radius,
        } => {
            // A negative major radius is no torus: the tube circle would lie behind the axis.
            if major_radius <= 0.0 {
                return None;
            }
            Model::Torus {
                center,
                axis: canonical(axis),
                major_radius,
                minor_radius: minor_radius.abs(),
            }
        }
        Model::Plane { .. } => model,
    };
    Some(model)
}

/// Levenberg-Marquardt on the residuals `f(x, p)` of the points `pts`, from `x`, with a
/// forward-difference Jacobian; `None` when the start is not finite.
///
/// Parameters the residuals do not depend on (a direction's length, a cylinder point's
/// position along its axis) only make the normal equations singular, which the damping
/// handles.
fn levenberg_marquardt(
    mut x: DVector<f64>,
    pts: &[Point3<f64>],
    residual: impl Fn(&DVector<f64>, &Point3<f64>) -> f64 + Sync,
) -> Option<DVector<f64>> {
    const MAX_ITERATIONS: usize = 50;
    let k = x.len();
    let cost = |x: &DVector<f64>| sum_chunks(pts, |p| residual(x, p).powi(2));
    let mut current = cost(&x);
    if !current.is_finite() {
        return None;
    }
    let mut lambda = 1e-3;
    for _ in 0..MAX_ITERATIONS {
        let steps: Vec<f64> = x.iter().map(|v| 1e-7 * v.abs().max(1e-3)).collect();
        let partial: Vec<(DMatrix<f64>, DVector<f64>)> = pts
            .par_chunks(CHUNK)
            .map(|ch| {
                let (mut jtj, mut jtr) = (DMatrix::zeros(k, k), DVector::zeros(k));
                let (mut xh, mut row) = (x.clone(), DVector::zeros(k));
                for p in ch {
                    let r = residual(&x, p);
                    for j in 0..k {
                        xh[j] += steps[j];
                        row[j] = (residual(&xh, p) - r) / steps[j];
                        xh[j] = x[j];
                    }
                    jtj.syger(1.0, &row, &row, 1.0);
                    jtr.axpy(r, &row, 1.0);
                }
                (jtj, jtr)
            })
            .collect();
        let (mut jtj, mut jtr) = (DMatrix::zeros(k, k), DVector::zeros(k));
        for (part_jtj, part_jtr) in partial {
            jtj += part_jtj;
            jtr += part_jtr;
        }
        jtj.fill_upper_triangle_with_lower_triangle();
        let max_diag = jtj.diagonal().max();
        let mut improved = None;
        while lambda < 1e12 {
            let mut damped = jtj.clone();
            for j in 0..k {
                damped[(j, j)] += lambda * jtj[(j, j)].max(1e-12 * max_diag);
            }
            if let Some(chol) = damped.cholesky() {
                let step = chol.solve(&(-&jtr));
                let next = &x + &step;
                let next_cost = cost(&next);
                if next_cost < current {
                    lambda = (lambda / 10.0).max(1e-12);
                    improved = Some((next, next_cost, step.norm()));
                    break;
                }
            }
            lambda *= 10.0;
        }
        let Some((next, next_cost, step)) = improved else {
            break;
        };
        let gain = (current - next_cost) / current;
        let small = step <= 1e-12 * (x.norm() + 1e-12);
        x = next;
        current = next_cost;
        if gain < 1e-12 || small {
            break;
        }
    }
    Some(x)
}

/// The sum of `f` over `items`, computed in parallel over fixed chunks and added in order, so
/// the result does not depend on the number of threads.
fn sum_chunks<T: Sync, S: Send + std::iter::Sum + std::ops::Add<Output = S>>(
    items: &[T],
    f: impl Fn(&T) -> S + Sync,
) -> S {
    let partial: Vec<S> = items
        .par_chunks(CHUNK)
        .map(|ch| ch.iter().map(&f).sum())
        .collect();
    partial.into_iter().sum()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "counts fit u32, which f64 holds exactly"
)]
fn count_f64(n: usize) -> f64 {
    n as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn minimal_solvers_recover_exact_models() {
        let truth = Model::Sphere {
            center: Point3::new(1.0, -2.0, 0.5),
            radius: 2.0,
        };
        let on = |d: Vector3<f64>| Point3::new(1.0, -2.0, 0.5) + d.normalize() * 2.0;
        let s = sphere4([
            on(Vector3::x()),
            on(Vector3::y()),
            on(Vector3::new(-1.0, 0.2, 0.3)),
            on(Vector3::new(0.1, -0.4, -1.0)),
        ]);
        assert!(close(
            &s.map_or_else(Vec::new, |m| m.params()),
            &truth.params(),
            1e-12
        ));

        let p = plane3([
            Point3::origin(),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 1.0),
        ]);
        let r = std::f64::consts::FRAC_1_SQRT_2;
        assert!(close(
            &p.map_or_else(Vec::new, |m| m.params()),
            // The first of equal largest components is made positive.
            &[0.0, r, -r, 0.0],
            1e-15
        ));
        assert!(
            plane3([
                Point3::origin(),
                Point3::new(1.0, 1.0, 1.0),
                Point3::new(2.0, 2.0, 2.0)
            ])
            .is_none()
        );

        // Cylinder of radius 0.5 around the line x = 1, y = 0 along z.
        let cyl = cylinder2(
            [Point3::new(1.5, 0.0, 3.0), Point3::new(1.0, 0.5, -1.0)],
            [Vector3::x(), -Vector3::y()],
        );
        assert!(close(
            &cyl.map_or_else(Vec::new, |m| m.params()),
            &[1.0, 0.0, 3.0, 0.0, 0.0, 1.0, 0.5],
            1e-12
        ));
        assert!(
            cylinder2(
                [Point3::origin(), Point3::new(0.0, 0.0, 1.0)],
                [Vector3::x(); 2]
            )
            .is_none()
        );
    }

    #[test]
    fn cone_and_torus_from_their_surface() {
        let cone = Model::Cone {
            apex: Point3::new(0.2, 0.1, -0.3),
            axis: Vector3::new(0.1, 0.2, 1.0).normalize(),
            half_angle: 0.4,
        };
        let torus = Model::Torus {
            center: Point3::new(0.5, -0.5, 1.0),
            axis: canonical(Vector3::new(0.3, -0.2, 1.0).normalize()),
            major_radius: 1.0,
            minor_radius: 0.3,
        };
        for (model, params) in [
            (cone, [[0.3, 1.2], [2.0, 0.8], [4.0, 1.5], [5.0, 0.6]]),
            (torus, [[0.3, 1.2], [2.0, 2.8], [4.0, 4.5], [5.5, 0.6]]),
        ] {
            let (pts, nrm): (Vec<_>, Vec<_>) = params
                .iter()
                .map(|&[u, v]| surface_point(&model, u, v))
                .unzip();
            let fitted = match model {
                Model::Cone { .. } => cone3([pts[0], pts[1], pts[2]], [nrm[0], -nrm[1], nrm[2]]),
                _ => torus4(
                    [pts[0], pts[1], pts[2], pts[3]],
                    [nrm[0], -nrm[1], nrm[2], nrm[3]],
                ),
            };
            let got = fitted.map_or_else(Vec::new, |m| m.params());
            assert!(
                close(&got, &model.params(), 1e-9),
                "{got:?} vs {:?}",
                model.params()
            );
        }
    }

    /// The point of `model` at azimuth `u` and height or tube angle `v`, with its normal.
    pub(super) fn surface_point(model: &Model, u: f64, v: f64) -> (Point3<f64>, Vector3<f64>) {
        let frame = |axis: Vector3<f64>| {
            let e1 = axis.cross(&Vector3::x()).normalize();
            (e1, axis.cross(&e1))
        };
        match *model {
            Model::Cone {
                apex,
                axis,
                half_angle,
            } => {
                let (e1, e2) = frame(axis);
                let radial = e1 * u.cos() + e2 * u.sin();
                let (s, c) = half_angle.sin_cos();
                (apex + (axis * c + radial * s) * v, radial * c - axis * s)
            }
            Model::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
            } => {
                let (e1, e2) = frame(axis);
                let radial = e1 * u.cos() + e2 * u.sin();
                let n = radial * v.cos() + axis * v.sin();
                (center + radial * major_radius + n * minor_radius, n)
            }
            _ => (Point3::origin(), Vector3::zeros()),
        }
    }

    #[test]
    fn distances_and_normals() {
        let cone = Model::Cone {
            apex: Point3::origin(),
            axis: Vector3::z(),
            half_angle: std::f64::consts::FRAC_PI_4,
        };
        assert!((cone.distance(&Point3::new(1.0, 0.0, 1.0))).abs() < 1e-15);
        assert!(
            (cone.distance(&Point3::new(0.0, 0.0, 1.0)) - std::f64::consts::FRAC_1_SQRT_2).abs()
                < 1e-15
        );
        assert!((cone.distance(&Point3::new(0.0, 0.0, -2.0)) - 2.0).abs() < 1e-15);
        let torus = Model::Torus {
            center: Point3::origin(),
            axis: Vector3::z(),
            major_radius: 2.0,
            minor_radius: 0.5,
        };
        let (d, n) = torus.surface(&Point3::new(0.0, 3.0, 0.0));
        assert!((d - 0.5).abs() < 1e-15 && (n - Vector3::y()).norm() < 1e-15);
        assert!((torus.distance(&Point3::origin()) - 1.5).abs() < 1e-15);
    }

    #[test]
    fn stopping_and_sampling() {
        assert_eq!(required(10, 10, 3, 0.99), 0);
        // ln(0.01) / ln(1 - 0.125) = 34.49
        assert_eq!(required(5, 10, 3, 0.99), 35);
        assert_eq!(required(0, 10, 3, 0.99), usize::MAX);
        assert_eq!(required(5, 10, 3, 1.0), usize::MAX);
        for seed in 0..100 {
            let d = draw(4, 4, seed);
            let mut sorted = d;
            sorted.sort_unstable();
            assert_eq!(sorted, [0, 1, 2, 3]);
        }
        assert_eq!(draw(1000, 3, 7), draw(1000, 3, 7));
    }

    #[test]
    fn score_stops_only_when_the_floor_is_out_of_reach() {
        let model = Model::Plane {
            normal: Vector3::z(),
            offset: 0.0,
        };
        // Inliers at 0, 1 and 3 of 5 candidates, the last two at 0.005 and 0.002.
        let z = [0.0, 0.0, 1.0, 0.005, -0.002];
        let c = Candidates {
            indices: (0..5).collect(),
            points: z.iter().map(|&z| Point3::new(0.0, 0.0, z)).collect(),
            normals: Vec::new(),
        };
        let test = Test::new(&Settings::new(0.01));
        let full = Some((4, 0.005_f64.powi(2) + 0.002_f64.powi(2)));
        assert_eq!(test.score(&model, &c, 0), full);
        assert_eq!(test.score(&model, &c, 4), full);
        assert_eq!(test.score(&model, &c, 5), None);
    }

    #[test]
    fn refinement_rejects_a_negative_major_radius() {
        let torus = |major_radius| Model::Torus {
            center: Point3::origin(),
            axis: Vector3::z(),
            major_radius,
            minor_radius: -0.2,
        };
        assert_eq!(canonical_model(torus(-1.0), &[]), None);
        assert_eq!(
            canonical_model(torus(1.0), &[]),
            Some(Model::Torus {
                center: Point3::origin(),
                axis: Vector3::z(),
                major_radius: 1.0,
                minor_radius: 0.2,
            })
        );
    }

    #[test]
    fn levenberg_marquardt_fits_a_circle_offset() {
        let pts: Vec<Point3<f64>> = (0..20)
            .map(|i| {
                let a = f64::from(i) * 0.3;
                Point3::new(1.0 + 2.0 * a.cos(), -1.0 + 2.0 * a.sin(), 0.0)
            })
            .collect();
        let x = levenberg_marquardt(DVector::from_vec(vec![0.0, 0.0, 1.0]), &pts, |x, p| {
            (Vector2::new(p.x - x[0], p.y - x[1])).norm() - x[2]
        });
        assert!(close(
            x.unwrap_or_default().as_slice(),
            &[1.0, -1.0, 2.0],
            1e-8
        ));
    }
}
