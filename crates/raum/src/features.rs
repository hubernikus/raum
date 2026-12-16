//! Local surface features: per-point covariances, normals, curvature and normal orientation.
//!
//! Every feature is computed from the neighbourhood of a point, found by a [`Search`] within
//! the point's batch segment; the neighbourhood includes the point itself.
//!
//! # Invalid neighbourhoods
//! A neighbourhood with fewer than 3 points, or whose points all coincide, defines no
//! surface. Its point gets the identity covariance (1 m² in every direction: no information,
//! as in `Open3D`; `small_gicp` already gives it below 5 points and regularises coincident
//! points instead), the normal `[0, 0, 0]` (which contributes nothing to a
//! point-to-plane residual and is skipped by the orientation functions) and the curvature NaN
//! (which fails every threshold comparison). A point with a NaN or infinite coordinate finds
//! no neighbours, so it is invalid too, and it is never anyone's neighbour.
//!
//! Collinear points are valid: their normal is a deterministic unit vector perpendicular to the
//! line and their curvature 0.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use nalgebra::{Matrix3, SymmetricEigen, Vector3};
use rayon::prelude::*;

use crate::core::{Attribute, Buffer, Error, PointCloud, Result};
use crate::spatial::{KdTree, NeighborLists};

/// The curvature attribute, f32 `[N]`, written by [`estimate_normals`].
pub const CURVATURE: &str = "curvature";

/// How the neighbourhood of a point is found, as `Open3D`'s `KDTreeSearchParam`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Search {
    /// The `k` nearest points.
    Knn(usize),
    /// All points within the radius in metres.
    Radius(f32),
    /// The at most `k` nearest points within `radius` in metres.
    Hybrid {
        /// The radius in metres.
        radius: f32,
        /// The maximum number of points.
        k: usize,
    },
}

impl Search {
    /// The neighbours of every point of `cloud` within its batch segment, the point itself
    /// included, ordered as [`KdTree`] describes; found in parallel.
    ///
    /// # Errors
    /// [`Error::Value`] when `k` is 0 or the radius is negative or NaN.
    pub fn neighbors(self, cloud: &PointCloud) -> Result<NeighborLists> {
        let nonzero = |k: usize| {
            if k == 0 {
                return Err(Error::Value("k must be positive".into()));
            }
            Ok(k)
        };
        let tree = KdTree::from_cloud(cloud)?;
        match self {
            Self::Knn(k) => tree.knn_batch(cloud, nonzero(k)?),
            Self::Radius(r) => tree.radius_batch(cloud, r),
            Self::Hybrid { radius, k } => tree.hybrid_batch(cloud, radius, nonzero(k)?),
        }
    }
}

/// How [`estimate_covariances`] regularises a valid covariance for generalized ICP.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Regularization {
    /// Keeps the eigenvectors and sets the eigenvalues to `(epsilon, 1, 1)`, smallest first:
    /// the plane-to-plane model of Segal et al., "Generalized-ICP" (2009). `small_gicp` uses
    /// `epsilon = 1e-3`.
    Plane {
        /// The variance along the normal relative to the tangent variances.
        epsilon: f32,
    },
}

/// Sets [`PointCloud::COVARIANCES`] to the covariance of each point's neighbourhood,
/// optionally regularised; invalid neighbourhoods get the identity, unregularised.
///
/// The covariance is normalised by the number of points (not one less), as in `Open3D` and
/// `small_gicp`. It is accumulated in f64 around the neighbourhood mean (two passes), so points
/// far from the origin lose no precision.
///
/// # Errors
/// As [`Search::neighbors`]; [`Error::Value`] when the regularisation epsilon is not
/// positive and finite.
pub fn estimate_covariances(
    cloud: &mut PointCloud,
    search: Search,
    regularization: Option<Regularization>,
) -> Result<()> {
    if let Some(Regularization::Plane { epsilon }) = regularization
        && !(epsilon.is_finite() && epsilon > 0.0)
    {
        return Err(Error::Value(format!(
            "epsilon must be positive and finite, not {epsilon}"
        )));
    }
    let covs = per_point(cloud, search, |cov| {
        let cov = match (cov, regularization) {
            (None, _) => Matrix3::identity(),
            (Some(c), None) => c,
            (Some(c), Some(Regularization::Plane { epsilon })) => {
                let eig = SymmetricEigen::new(c);
                let mut values = Vector3::from_element(1.0);
                values[eig.eigenvalues.imin()] = f64::from(epsilon);
                eig.eigenvectors * Matrix3::from_diagonal(&values) * eig.eigenvectors.transpose()
            }
        };
        // Symmetric, so the columns are the rows.
        let c: [[f32; 3]; 3] = cov.cast::<f32>().into();
        c
    })?;
    let n = covs.len();
    cloud.set_attribute(
        PointCloud::COVARIANCES,
        Attribute::F32(Buffer::new(
            covs.into_flattened().into_flattened(),
            vec![n, 3, 3],
        )?),
    )
}

/// Sets [`PointCloud::NORMALS`] to the unit eigenvector of the smallest eigenvalue of each
/// point's neighbourhood covariance, and [`CURVATURE`] to the surface variation
/// `λ0 / (λ0 + λ1 + λ2)` of Pauly et al. (2002), as PCL and `Open3D` define it.
///
/// The normals are not oriented; their sign is deterministic but arbitrary. Invalid
/// neighbourhoods get the normal `[0, 0, 0]` and the curvature NaN.
///
/// The eigenvectors come from nalgebra's iterative symmetric QR in f64, which stays accurate
/// for nearly flat neighbourhoods (`λ0 ≪ λ2`) and returns orthonormal vectors for repeated
/// eigenvalues, where closed-form 3x3 solvers lose precision.
///
/// # Errors
/// As [`Search::neighbors`].
pub fn estimate_normals(cloud: &mut PointCloud, search: Search) -> Result<()> {
    let (normals, curvature): (Vec<[f32; 3]>, Vec<f32>) = per_point(cloud, search, |cov| {
        let Some(cov) = cov else {
            return ([0.0; 3], f32::NAN);
        };
        let eig = SymmetricEigen::new(cov);
        // The raw minimum, as the regularisation picks it, so both agree when rounding
        // leaves two eigenvalues slightly negative.
        let i = eig.eigenvalues.imin();
        let lambda = eig.eigenvalues.map(|l| l.max(0.0));
        let normal = eig.eigenvectors.column(i).normalize().cast::<f32>();
        (normal.into(), to_f32(lambda[i] / lambda.sum()))
    })?
    .into_iter()
    .unzip();
    let n = normals.len();
    cloud.set_attribute(
        PointCloud::NORMALS,
        Attribute::F32(Buffer::new(normals.into_flattened(), vec![n, 3])?),
    )?;
    cloud.set_attribute(CURVATURE, Attribute::F32(Buffer::new(curvature, vec![n])?))
}

/// Flips each normal of batch segment `b` to point towards `viewpoints[b]`, e.g. the sensor
/// location of that scan. Normals perpendicular to the view ray and `[0, 0, 0]` stay.
///
/// # Errors
/// [`Error::Value`] when the cloud has no normals or a viewpoint is not finite;
/// [`Error::Shape`] when there is not one viewpoint per batch segment.
pub fn orient_normals_towards_points(
    cloud: &mut PointCloud,
    viewpoints: &[[f32; 3]],
) -> Result<()> {
    if viewpoints.len() != cloud.batch_size() {
        return Err(Error::Shape(format!(
            "{} viewpoints for {} batch segments",
            viewpoints.len(),
            cloud.batch_size()
        )));
    }
    if viewpoints.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::Value("viewpoints must be finite".into()));
    }
    let mut normals = normals(cloud)?;
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    for (w, v) in cloud.offsets().windows(2).zip(viewpoints) {
        let v = Vector3::from(*v);
        for i in w[0]..w[1] {
            flip_towards(&mut normals[i], &(v - Vector3::from(points[i])));
        }
    }
    set_normals(cloud, normals)
}

/// Flips each normal to have a non-negative component along `direction`. Normals
/// perpendicular to it and `[0, 0, 0]` stay.
///
/// # Errors
/// [`Error::Value`] when the cloud has no normals or `direction` is zero or not finite.
pub fn orient_normals_towards_direction(cloud: &mut PointCloud, direction: [f32; 3]) -> Result<()> {
    if direction.iter().any(|v| !v.is_finite()) || direction.iter().all(|&v| v == 0.0) {
        return Err(Error::Value(format!(
            "direction must be finite and non-zero, not {direction:?}"
        )));
    }
    let mut normals = normals(cloud)?;
    let d = Vector3::from(direction);
    for n in &mut normals {
        flip_towards(n, &d);
    }
    set_normals(cloud, normals)
}

/// Orients the normals consistently by propagation over the `k`-nearest-neighbour graph, as
/// Hoppe et al., "Surface reconstruction from unorganized points" (1992).
///
/// The graph joins each point to its `k` nearest neighbours within its batch segment, both
/// ways, with the weight `1 - |nᵢ·nⱼ|`. Each connected component is traversed along its
/// minimum spanning tree (Prim), flipping every normal to agree with its parent's. The seed
/// of a component is its point with the largest z (ties: the lowest index), whose normal is
/// first flipped to a non-negative z, so closed surfaces end up with outward normals.
/// Points with the normal `[0, 0, 0]` are left out. The result does not depend on the number
/// of threads.
///
/// `Open3D`'s `orient_normals_consistent_tangent_plane` also adds the Euclidean minimum
/// spanning tree of a Delaunay tetrahedralisation to the graph, so its graph is always
/// connected and it propagates from a single seed (the lowest point, oriented to negative z).
/// Here, components that no `k`-nearest-neighbour edge joins are oriented independently.
///
/// # Errors
/// [`Error::Value`] when the cloud has no normals or `k` is 0.
pub fn orient_normals_consistently(cloud: &mut PointCloud, k: usize) -> Result<()> {
    let mut normals = normals(cloud)?;
    let lists = Search::Knn(k).neighbors(cloud)?;
    let count = normals.len();
    let valid = |v: &[f32; 3]| v.iter().any(|&c| c != 0.0) && v.iter().all(|c| c.is_finite());
    let ok: &[bool] = &normals.iter().map(valid).collect::<Vec<_>>();
    let lists = &lists;
    let edges = || {
        (0..count).flat_map(|i| {
            lists.get(i).into_iter().flat_map(move |(nb, _)| {
                nb.iter()
                    .map(move |&j| (i, j as usize))
                    .filter(|&(i, j)| i != j && ok[i] && ok[j])
            })
        })
    };
    // Undirected adjacency in compressed rows; duplicate edges are harmless to Prim.
    let mut start = vec![0_usize; count + 1];
    for (i, j) in edges() {
        start[i + 1] += 1;
        start[j + 1] += 1;
    }
    for i in 0..count {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut adj = vec![0_u32; start[count]];
    for (i, j) in edges() {
        adj[fill[i]] = index_u32(j);
        fill[i] += 1;
        adj[fill[j]] = index_u32(i);
        fill[j] += 1;
    }

    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    let mut seeds: Vec<usize> = (0..count).filter(|&i| ok[i]).collect();
    // Every point above a seed was reached from an earlier seed, so the first unvisited point
    // in this order is the highest of its component.
    seeds.sort_by(|&a, &b| points[b][2].total_cmp(&points[a][2]).then(a.cmp(&b)));
    let mut done = vec![false; count];
    let mut heap = BinaryHeap::new();
    for seed in seeds {
        if done[seed] {
            continue;
        }
        if normals[seed][2] < 0.0 {
            normals[seed] = normals[seed].map(|c| -c);
        }
        heap.push(Reverse((0_u64, index_u32(seed), index_u32(seed))));
        while let Some(Reverse((_, v, parent))) = heap.pop() {
            let (v, parent) = (v as usize, parent as usize);
            if done[v] {
                continue;
            }
            done[v] = true;
            let towards = Vector3::from(normals[parent]);
            flip_towards(&mut normals[v], &towards);
            let normal = Vector3::from(normals[v]).cast::<f64>();
            for &u in &adj[start[v]..start[v + 1]] {
                if !done[u as usize] {
                    let dot = normal.dot(&Vector3::from(normals[u as usize]).cast::<f64>());
                    // The bits of a non-negative f64 sort like its value.
                    let weight = (1.0 - dot.abs()).max(0.0).to_bits();
                    heap.push(Reverse((weight, u, index_u32(v))));
                }
            }
        }
    }
    set_normals(cloud, normals)
}

/// `f` of the covariance of every point's neighbourhood (`None` when invalid), in parallel.
fn per_point<T: Send>(
    cloud: &PointCloud,
    search: Search,
    f: impl Fn(Option<Matrix3<f64>>) -> T + Sync,
) -> Result<Vec<T>> {
    let lists = search.neighbors(cloud)?;
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    Ok(lists
        .offsets
        .par_windows(2)
        .map(|w| f(covariance(points, &lists.indices[w[0]..w[1]])))
        .collect())
}

/// The covariance of the points `idx` around their mean in f64, `None` for fewer than 3
/// points or no spread.
fn covariance(points: &[[f32; 3]], idx: &[u32]) -> Option<Matrix3<f64>> {
    if idx.len() < 3 {
        return None;
    }
    let p = |i: u32| Vector3::from(points[i as usize]).cast::<f64>();
    // Neighbour indices are u32, so their count is exact in f64.
    let n = f64::from(u32::try_from(idx.len()).ok()?);
    let mean = idx.iter().map(|&i| p(i)).sum::<Vector3<f64>>() / n;
    let cov = idx
        .iter()
        .map(|&i| {
            let d = p(i) - mean;
            d * d.transpose()
        })
        .sum::<Matrix3<f64>>()
        / n;
    (cov.trace() > 0.0).then_some(cov)
}

fn flip_towards(n: &mut [f32; 3], reference: &Vector3<f32>) {
    if Vector3::from(*n).dot(reference) < 0.0 {
        *n = n.map(|c| -c);
    }
}

fn normals(cloud: &PointCloud) -> Result<Vec<[f32; 3]>> {
    match cloud.attribute(PointCloud::NORMALS) {
        Some(Attribute::F32(b)) => Ok(b.as_slice()?.as_chunks().0.to_vec()),
        _ => Err(Error::Value(
            "the cloud has no normals; estimate them first".into(),
        )),
    }
}

fn set_normals(cloud: &mut PointCloud, normals: Vec<[f32; 3]>) -> Result<()> {
    let n = normals.len();
    cloud.set_attribute(
        PointCloud::NORMALS,
        Attribute::F32(Buffer::new(normals.into_flattened(), vec![n, 3])?),
    )
}

#[expect(clippy::cast_possible_truncation, reason = "f32 is the storage type")]
fn to_f32(x: f64) -> f32 {
    x as f32
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "point indices come from a KdTree, which checks that they fit u32"
)]
fn index_u32(i: usize) -> u32 {
    i as u32
}
