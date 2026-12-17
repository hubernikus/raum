//! Local surface features: per-point covariances, normals, curvature and normal orientation,
//! and FPFH signatures with their matching for global registration.
//! ISS and Harris 3D keypoints and SHOT signatures serve the same purpose.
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

mod fpfh;
mod keypoints;
mod shot;

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use nalgebra::{Matrix3, SymmetricEigen, U3, Vector3};

use crate::core::{Attribute, Buffer, Error, PointCloud, Result};
use crate::spatial::{KdTree, Neighbor, NeighborLists, UNBOUNDED, radius2};

pub use self::fpfh::{FPFH_BINS, FasterPfh, Keypoints, faster_pfh, fpfh, match_features};
pub use self::keypoints::{Harris, HarrisResponse, Iss, harris_keypoints, iss_keypoints};
pub use self::shot::{SHOT_BINS, Shot, shot};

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
        let tree = KdTree::from_cloud(cloud)?;
        let (k, r2) = self.bounds(&tree)?;
        tree.search_batch(cloud, k, r2)
    }

    /// `f` of the index and the neighbors of every point, as [`Search::neighbors`] finds them,
    /// without materialising the neighbor lists.
    pub(crate) fn map<T: Default + Send>(
        self,
        cloud: &PointCloud,
        f: impl Fn(usize, &[Neighbor]) -> T + Sync,
    ) -> Result<Vec<T>> {
        let tree = KdTree::from_cloud(cloud)?;
        let (k, r2) = self.bounds(&tree)?;
        tree.map_own(cloud, k, r2, f)
    }

    /// As [`Search::map`], but the results in the order of the search's kd-tree, with the point
    /// of each: per-point data kept in this order has the data of neighbors close in memory.
    pub(crate) fn map_in_order<T: Send>(
        self,
        cloud: &PointCloud,
        f: impl Fn(usize, &[Neighbor]) -> T + Sync,
    ) -> Result<(Vec<u32>, Vec<T>)> {
        let tree = KdTree::from_cloud(cloud)?;
        let (k, r2) = self.bounds(&tree)?;
        tree.map_own_in_order(cloud, k, r2, f)
    }

    /// [`Search::map`] for the points `indices` only, in their order.
    ///
    /// # Errors
    /// As [`Search::neighbors`]; [`Error::Value`] when an index is out of bounds.
    pub(crate) fn map_at<T: Send>(
        self,
        cloud: &PointCloud,
        indices: &[u32],
        f: impl Fn(usize, &[Neighbor]) -> T + Sync,
    ) -> Result<Vec<T>> {
        if let Some(&i) = indices.iter().find(|&&i| i as usize >= cloud.len()) {
            return Err(Error::Value(format!(
                "index {i} out of bounds for {} points",
                cloud.len()
            )));
        }
        let tree = KdTree::from_cloud(cloud)?;
        let (k, r2) = self.bounds(&tree)?;
        tree.map_at(cloud, indices, k, r2, f)
    }

    /// The count limit and squared radius of the search in `tree`.
    fn bounds(self, tree: &KdTree) -> Result<(usize, f32)> {
        let nonzero = |k: usize| {
            if k == 0 {
                return Err(Error::Value("k must be positive".into()));
            }
            Ok(tree.knn_k(k))
        };
        match self {
            Self::Knn(k) => Ok((nonzero(k)?, f32::INFINITY)),
            Self::Radius(r) => Ok((UNBOUNDED, radius2(r)?)),
            Self::Hybrid { radius, k } => Ok((nonzero(k)?, radius2(radius)?)),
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
    check_epsilon(regularization)?;
    let covs = per_point(cloud, search, |cov| {
        let eig = regularization.and(cov).map(SymmetricEigen::new);
        covariance_attribute(cov, eig.as_ref(), regularization)
    })?;
    set_covariances(cloud, covs)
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
    let normals = per_point(cloud, search, |cov| {
        normal(cov.map(SymmetricEigen::new).as_ref())
    })?;
    set_normals_and_curvature(cloud, normals)
}

/// [`estimate_normals`] and [`estimate_covariances`] from one neighbour search and one
/// eigendecomposition per point, with the same results.
///
/// # Errors
/// As [`estimate_covariances`].
pub(crate) fn estimate_normals_and_covariances(
    cloud: &mut PointCloud,
    search: Search,
    regularization: Option<Regularization>,
) -> Result<()> {
    check_epsilon(regularization)?;
    let (normals, covs): (Vec<_>, Vec<_>) = per_point(cloud, search, |cov| {
        let eig = cov.map(SymmetricEigen::new);
        (
            normal(eig.as_ref()),
            covariance_attribute(cov, eig.as_ref(), regularization),
        )
    })?
    .into_iter()
    .unzip();
    set_normals_and_curvature(cloud, normals)?;
    set_covariances(cloud, covs)
}

fn check_epsilon(regularization: Option<Regularization>) -> Result<()> {
    if let Some(Regularization::Plane { epsilon }) = regularization
        && !(epsilon.is_finite() && epsilon > 0.0)
    {
        return Err(Error::Value(format!(
            "epsilon must be positive and finite, not {epsilon}"
        )));
    }
    Ok(())
}

/// The covariance attribute of a point from its neighbourhood covariance (`None` when invalid)
/// and, when regularised, its eigendecomposition.
fn covariance_attribute(
    cov: Option<Matrix3<f64>>,
    eig: Option<&SymmetricEigen<f64, U3>>,
    regularization: Option<Regularization>,
) -> [[f32; 3]; 3] {
    let cov = match (cov, eig, regularization) {
        (Some(c), _, None) => c,
        (Some(_), Some(eig), Some(Regularization::Plane { epsilon })) => {
            let mut values = Vector3::from_element(1.0);
            values[eig.eigenvalues.imin()] = f64::from(epsilon);
            eig.eigenvectors * Matrix3::from_diagonal(&values) * eig.eigenvectors.transpose()
        }
        _ => Matrix3::identity(),
    };
    // Symmetric, so the columns are the rows.
    cov.cast::<f32>().into()
}

/// The normal and curvature of a point from the eigendecomposition of its neighbourhood
/// covariance (`None` when invalid).
pub(crate) fn normal(eig: Option<&SymmetricEigen<f64, U3>>) -> ([f32; 3], f32) {
    let Some(eig) = eig else {
        return ([0.0; 3], f32::NAN);
    };
    // The raw minimum, as the regularisation picks it, so both agree when rounding
    // leaves two eigenvalues slightly negative.
    let i = eig.eigenvalues.imin();
    let lambda = eig.eigenvalues.map(|l| l.max(0.0));
    let normal = eig.eigenvectors.column(i).normalize().cast::<f32>();
    (normal.into(), to_f32(lambda[i] / lambda.sum()))
}

fn set_normals_and_curvature(cloud: &mut PointCloud, nc: Vec<([f32; 3], f32)>) -> Result<()> {
    let (normals, curvature): (Vec<[f32; 3]>, Vec<f32>) = nc.into_iter().unzip();
    let n = normals.len();
    cloud.set_attribute(
        PointCloud::NORMALS,
        Attribute::F32(Buffer::new(normals.into_flattened(), vec![n, 3])?),
    )?;
    cloud.set_attribute(CURVATURE, Attribute::F32(Buffer::new(curvature, vec![n])?))
}

fn set_covariances(cloud: &mut PointCloud, covs: Vec<[[f32; 3]; 3]>) -> Result<()> {
    let n = covs.len();
    cloud.set_attribute(
        PointCloud::COVARIANCES,
        Attribute::F32(Buffer::new(
            covs.into_flattened().into_flattened(),
            vec![n, 3, 3],
        )?),
    )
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
fn per_point<T: Default + Send>(
    cloud: &PointCloud,
    search: Search,
    f: impl Fn(Option<Matrix3<f64>>) -> T + Sync,
) -> Result<Vec<T>> {
    let points: &[[f32; 3]] = cloud.positions().as_slice()?.as_chunks().0;
    search.map(cloud, |_, nb| f(covariance(points, nb)))
}

/// The covariance of the points `nb` around their mean in f64, `None` for fewer than 3
/// points or no spread.
fn covariance(points: &[[f32; 3]], nb: &[Neighbor]) -> Option<Matrix3<f64>> {
    covariance_of(points, nb.iter().map(|n| n.index as usize))
}

/// The covariance of the points `idx` (repeats count repeatedly) around their mean in f64,
/// `None` for fewer than 3 points or no spread.
pub(crate) fn covariance_of(
    points: &[[f32; 3]],
    idx: impl ExactSizeIterator<Item = usize> + Clone,
) -> Option<Matrix3<f64>> {
    if idx.len() < 3 {
        return None;
    }
    let p = |i: usize| Vector3::from(points[i]).cast::<f64>();
    // Counts are below u32::MAX here, so they are exact in f64.
    let n = f64::from(u32::try_from(idx.len()).ok()?);
    let mean = idx.clone().map(p).sum::<Vector3<f64>>() / n;
    let cov = idx
        .map(|i| {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_search_matches_separate_estimates_exactly() {
        // A wavy patch with a few coincident and isolated points: valid and invalid
        // neighbourhoods.
        let mut xyz: Vec<f32> = (0..400_u16)
            .flat_map(|i| {
                let (x, y) = (f32::from(i % 20) * 0.1, f32::from(i / 20) * 0.13);
                [x, y, (3.0 * x).sin() * 0.2 + y * y * 0.1]
            })
            .collect();
        xyz.extend([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, f32::NAN, 0.0, 0.0]);
        let cloud = PointCloud::batched(xyz, vec![0, 300, 403]).unwrap();
        let reg = Some(Regularization::Plane { epsilon: 1e-3 });
        for search in [
            Search::Knn(8),
            Search::Radius(0.25),
            Search::Hybrid { radius: 0.3, k: 5 },
        ] {
            let mut separate = cloud.clone();
            estimate_normals(&mut separate, search).unwrap();
            estimate_covariances(&mut separate, search, reg).unwrap();
            let mut shared = cloud.clone();
            estimate_normals_and_covariances(&mut shared, search, reg).unwrap();
            for name in [PointCloud::NORMALS, PointCloud::COVARIANCES, CURVATURE] {
                let bits = |c: &PointCloud| match c.attribute(name) {
                    Some(Attribute::F32(b)) => b
                        .as_slice()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    _ => unreachable!(),
                };
                assert_eq!(bits(&shared), bits(&separate), "{search:?} {name}");
            }
        }
        let mut c = cloud.clone();
        let bad = Some(Regularization::Plane { epsilon: 0.0 });
        assert!(matches!(
            estimate_normals_and_covariances(&mut c, Search::Knn(8), bad),
            Err(Error::Value(_))
        ));
        assert!(matches!(
            estimate_normals_and_covariances(&mut c, Search::Knn(0), None),
            Err(Error::Value(_))
        ));
    }

    #[test]
    fn map_sees_the_lists_of_neighbors() {
        let xyz: Vec<f32> = (0..50_u8)
            .flat_map(|i| [f32::from(i % 7), f32::from(i / 7), 0.0])
            .collect();
        let cloud = PointCloud::batched(xyz, vec![0, 20, 50]).unwrap();
        for search in [
            Search::Knn(4),
            Search::Radius(1.5),
            Search::Hybrid { radius: 1.0, k: 3 },
        ] {
            let lists = search.neighbors(&cloud).unwrap();
            let mapped = search
                .map(&cloud, |i, nb| {
                    (i, nb.iter().map(|n| (n.index, n.dist2)).collect::<Vec<_>>())
                })
                .unwrap();
            for (i, (j, nb)) in mapped.into_iter().enumerate() {
                let (idx, d2) = lists.get(i).unwrap();
                assert_eq!(j, i);
                assert_eq!(
                    nb,
                    idx.iter()
                        .copied()
                        .zip(d2.iter().copied())
                        .collect::<Vec<_>>()
                );
            }
        }
        assert!(matches!(
            Search::Radius(-1.0).map(&cloud, |_, _| ()),
            Err(Error::Value(_))
        ));
    }

    #[test]
    fn map_at_sees_the_same_neighbors_as_map() {
        let xyz: Vec<f32> = (0..50_u8)
            .flat_map(|i| [f32::from(i % 7), f32::from(i / 7), 0.0])
            .collect();
        let cloud = PointCloud::batched(xyz, vec![0, 20, 50]).unwrap();
        let search = Search::Hybrid { radius: 1.5, k: 4 };
        let f = |i: usize, nb: &[Neighbor]| (i, nb.iter().map(|n| n.index).collect::<Vec<_>>());
        let all = search.map(&cloud, f).unwrap();
        let some = [49, 0, 19, 20, 19];
        let at = search.map_at(&cloud, &some, f).unwrap();
        assert_eq!(at, some.map(|i| all[i as usize].clone()));
        assert!(matches!(
            search.map_at(&cloud, &[50], f),
            Err(Error::Value(_))
        ));
    }
}
