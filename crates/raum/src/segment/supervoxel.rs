// Derived from PCL 1.14.1 (BSD-3-Clause), https://github.com/PointCloudLibrary/pcl segmentation/include/pcl/segmentation/{supervoxel_clustering.h,impl/supervoxel_clustering.hpp} and octree/include/pcl/octree/impl/octree_pointcloud_adjacency.hpp.
// Copyright (c) 2009-2012, Willow Garage, Inc.; 2012-, Open Perception, Inc.; 2012, Jeremie Papon (octree_pointcloud_adjacency.hpp). Author of supervoxel_clustering.hpp: Jeremie Papon.
//! Supervoxels: Voxel Cloud Connectivity Segmentation (VCCS) of Papon et al., "Voxel Cloud
//! Connectivity Segmentation - Supervoxels for Point Clouds" (CVPR 2013), as PCL's
//! `SupervoxelClustering`.

use std::collections::BTreeSet;

use nalgebra::{SymmetricEigen, Vector3};
use rayon::prelude::*;

use crate::core::{Attribute, Error, PointCloud, Result};
use crate::features::{covariance_of, normal};
use crate::segment::region::UNASSIGNED;
use crate::spatial::{KdTree, VoxelHash, dist2};

/// The settings of [`supervoxels`]; the importances default to PCL's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Supervoxels {
    /// The side of the voxels in meters.
    pub voxel_size: f32,
    /// The side of the seed grid in meters, about the spacing of the supervoxels.
    pub seed_size: f32,
    /// The weight of the centroid distance, in units of `seed_size`.
    pub spatial_importance: f32,
    /// The weight of `1 - |cos|` of the angle between normals.
    pub normal_importance: f32,
    /// The weight of the Euclidean color distance, colors in `[0, 1]`.
    pub color_importance: f32,
}

impl Supervoxels {
    /// The settings with PCL's importances: spatial 0.4, normal 1, color 0.1.
    #[must_use]
    pub fn new(voxel_size: f32, seed_size: f32) -> Self {
        Self {
            voxel_size,
            seed_size,
            spatial_importance: 0.4,
            normal_importance: 1.0,
            color_importance: 0.1,
        }
    }
}

/// The result of [`supervoxels`].
#[derive(Debug, Clone, PartialEq)]
pub struct SupervoxelGraph {
    /// The supervoxel of each point, numbered from 0 per batch segment, [`UNASSIGNED`] for
    /// points in no supervoxel.
    pub labels: Vec<i32>,
    /// Segment `b` has the supervoxels `offsets[b]..offsets[b + 1]`: label `l` of a point in
    /// segment `b` is supervoxel `offsets[b] + l`. `[B + 1]`.
    pub offsets: Vec<usize>,
    /// The centroid of each supervoxel in meters: the mean of its voxel centroids.
    pub centroids: Vec<[f32; 3]>,
    /// The unit normal of each supervoxel, the normalized sum of its voxel normals;
    /// `[0, 0, 0]` when that sum is zero.
    pub normals: Vec<[f32; 3]>,
    /// The pairs of supervoxels with adjacent voxels, smaller index first, sorted.
    pub edges: Vec<[u32; 2]>,
}

/// Partitions each segment into supervoxels, as PCL's `SupervoxelClustering::extract` with
/// the corrections below.
///
/// # Algorithm
/// 1. The points are binned into voxels of side `voxel_size` (a [`VoxelHash`], origin at 0;
///    PCL's octree starts at the bounding-box minimum). Each voxel gets the mean position and
///    color of its points and a normal: the normalized sum of the points' finite
///    [`PointCloud::NORMALS`] when set, else, as PCL, the plane normal of its own centroid
///    and those of its neighbors and their neighbors (repeats counted), turned towards the
///    origin. Voxels are adjacent when they share a face, an edge or a corner.
/// 2. Seeds: the voxel centroids are binned on a grid of side `seed_size`; each occupied cell
///    seeds the voxel nearest its center, if more than `0.05 π (seed_size / 2)² /
///    voxel_size²` voxel centroids lie within `seed_size / 2` of it.
/// 3. For `floor(1.8 seed_size / voxel_size) - 1` rounds, each supervoxel in seed order claims
///    every voxel adjacent to one of its own that is nearer to its centroid than to the
///    supervoxel that holds it, with the distance
///    `spatial_importance |Δx| / seed_size + normal_importance (1 - |n·n'|) +
///    color_importance |Δc|`; then the empty supervoxels are dropped and the centroids
///    (mean position and color, normalized normal sum of the voxels) recomputed.
///
/// # Differences from PCL
/// - PCL measures the first round from a zero centroid (the origin, normal `[0, 0, 0]`)
///   because it does not set the centroids of the new seeds, and lets the first neighbor
///   to arrive take a seed voxel. Here each supervoxel starts at its seed voxel, which is at
///   distance 0 from it.
/// - A voxel nearest to two seed cells seeds one supervoxel (PCL: two, the first left with
///   a voxel it does not own).
/// - Voxels are numbered by first point (PCL: in octree leaf order), which sets the order in
///   which a supervoxel visits its voxels; sums run in f64, and the radius in step 2 is
///   inclusive (PCL: FLANN, exclusive).
/// - Non-finite given normals are left out of a voxel's normal (PCL adds them, so the voxel
///   normal becomes NaN).
/// - Colors are compared as given, so `[0, 1]` colors match PCL's 0-255 colors divided by
///   255. Without [`PointCloud::COLORS`] the color term is 0.
/// - The estimated normal of a voxel without neighbors is `[0, 0, 0]` (PCL: NaN); no
///   supervoxel can reach such a voxel unless it seeds one.
///
/// Points with a non-finite coordinate are [`UNASSIGNED`], as are the points of voxels no
/// supervoxel reached. Supervoxels are numbered in seed order. Results do not depend on the
/// number of threads.
///
/// # Errors
/// [`Error::Value`] when a size is not positive and finite, `seed_size < voxel_size`, an
/// importance is negative or not finite, or a point lies outside the voxel range;
/// [`Error::Shape`] when there are more than `i32::MAX` points.
pub fn supervoxels(cloud: &PointCloud, settings: &Supervoxels) -> Result<SupervoxelGraph> {
    let s = settings;
    let sizes_ok = [s.voxel_size, s.seed_size]
        .iter()
        .all(|v| v.is_finite() && *v > 0.0)
        && s.seed_size >= s.voxel_size;
    let weights_ok = [
        s.spatial_importance,
        s.normal_importance,
        s.color_importance,
    ]
    .iter()
    .all(|v| v.is_finite() && *v >= 0.0);
    if !sizes_ok || !weights_ok {
        return Err(Error::Value(format!(
            "sizes must be positive and finite with seed_size >= voxel_size, importances \
             non-negative and finite, not {s:?}"
        )));
    }
    if i32::try_from(cloud.len()).is_err() {
        return Err(Error::Shape(format!(
            "{} points do not fit i32 labels",
            cloud.len()
        )));
    }
    let f32s = |name: &str| match cloud.attribute(name) {
        Some(Attribute::F32(b)) if b.shape()[1..] == [3] => {
            b.as_slice().map(|v| Some(v.as_chunks::<3>().0))
        }
        _ => Ok(None),
    };
    let input = Input {
        points: cloud.positions().as_slice()?.as_chunks().0,
        normals: f32s(PointCloud::NORMALS)?,
        colors: f32s(PointCloud::COLORS)?,
    };
    let parts: Vec<Segment> = cloud
        .offsets()
        .par_windows(2)
        .map(|w| segment(&input, w[0]..w[1], s))
        .collect::<Result<_>>()?;

    let mut out = SupervoxelGraph {
        labels: Vec::with_capacity(cloud.len()),
        offsets: vec![0],
        centroids: Vec::new(),
        normals: Vec::new(),
        edges: Vec::new(),
    };
    for part in parts {
        let base = index_u32(out.centroids.len());
        out.labels.extend(part.labels);
        out.edges
            .extend(part.edges.iter().map(|e| e.map(|v| v + base)));
        out.centroids.extend(part.centroids);
        out.normals.extend(part.normals);
        out.offsets.push(out.centroids.len());
    }
    Ok(out)
}

struct Input<'a> {
    points: &'a [[f32; 3]],
    normals: Option<&'a [[f32; 3]]>,
    colors: Option<&'a [[f32; 3]]>,
}

/// The data a voxel or a supervoxel centroid is compared by.
#[derive(Debug, Clone, Copy, Default)]
struct Voxel {
    xyz: [f32; 3],
    rgb: [f32; 3],
    normal: [f32; 3],
}

struct Segment {
    labels: Vec<i32>,
    centroids: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    edges: Vec<[u32; 2]>,
}

const NONE: u32 = u32::MAX;

/// The occupied voxels of a segment, with their data and adjacency.
struct Voxels<'a> {
    /// The points of each voxel, indices into the segment.
    members: Vec<&'a [u32]>,
    data: Vec<Voxel>,
    /// Voxel `v` is adjacent to `adj[adj_start[v]..adj_start[v + 1]]`, itself included, as
    /// in PCL's adjacency octree.
    adj: Vec<usize>,
    adj_start: Vec<usize>,
}

impl Voxels<'_> {
    fn near(&self, v: usize) -> &[usize] {
        &self.adj[self.adj_start[v]..self.adj_start[v + 1]]
    }
}

fn voxelize<'a>(input: &Input<'_>, start: usize, hash: &'a VoxelHash) -> Voxels<'a> {
    let mut voxels = Voxels {
        members: hash.iter().map(|(_, idx)| idx).collect(),
        data: Vec::new(),
        adj: Vec::new(),
        adj_start: vec![0],
    };
    for (k, _) in hash.iter() {
        voxels
            .adj
            .extend(hash.neighbors(k).filter_map(|(n, _)| hash.index(n)));
        voxels.adj_start.push(voxels.adj.len());
    }
    let mean = |idx: &[u32], values: &[[f32; 3]]| -> [f32; 3] {
        let sum: Vector3<f64> = idx
            .iter()
            .map(|&i| Vector3::from(values[start + i as usize]).cast::<f64>())
            .sum();
        to_f32s(sum / count_f64(idx.len()))
    };
    let centroids: Vec<[f32; 3]> = voxels
        .members
        .par_iter()
        .map(|idx| mean(idx, input.points))
        .collect();
    let normal_of = |v: usize| {
        if let Some(n) = input.normals {
            return unit_sum(
                voxels.members[v]
                    .iter()
                    .map(|&i| n[start + i as usize])
                    .filter(|n| n.iter().all(|c| c.is_finite())),
            );
        }
        let idx = voxels
            .near(v)
            .iter()
            .flat_map(|&n| std::iter::once(n).chain(voxels.near(n).iter().copied()));
        let idx: Vec<usize> = std::iter::once(v).chain(idx).collect();
        let cov = covariance_of(&centroids, idx.iter().copied());
        let (mut n, _) = normal(cov.map(SymmetricEigen::new).as_ref());
        // Towards the origin, as PCL's flipNormalTowardsViewpoint at (0, 0, 0).
        if Vector3::from(n).dot(&Vector3::from(centroids[v])) > 0.0 {
            n = n.map(|c| -c);
        }
        n
    };
    let data = (0..centroids.len())
        .into_par_iter()
        .map(|v| Voxel {
            xyz: centroids[v],
            rgb: input
                .colors
                .map_or([0.0; 3], |c| mean(voxels.members[v], c)),
            normal: normal_of(v),
        })
        .collect();
    voxels.data = data;
    voxels
}

fn segment(input: &Input<'_>, range: std::ops::Range<usize>, s: &Supervoxels) -> Result<Segment> {
    let hash = VoxelHash::new(&input.points[range.clone()], s.voxel_size)?;
    let voxels = voxelize(input, range.start, &hash);
    let centroids: Vec<[f32; 3]> = voxels.data.iter().map(|v| v.xyz).collect();
    let seeds = seeds(&centroids, s)?;
    let mut grower = Grower {
        s,
        voxels: &voxels.data,
        owner: vec![NONE; centroids.len()],
        dist: vec![f32::MAX; centroids.len()],
        leaves: vec![BTreeSet::new(); seeds.len()],
        centroid: vec![Voxel::default(); seeds.len()],
        alive: (0..index_u32(seeds.len())).collect(),
    };
    for (h, &seed) in seeds.iter().enumerate() {
        grower.leaves[h].insert(index_u32(seed));
        grower.owner[seed] = index_u32(h);
        grower.dist[seed] = 0.0;
        grower.centroid[h] = voxels.data[seed];
    }
    let depth = to_i64(1.8 * s.seed_size / s.voxel_size);
    for _ in 1..depth {
        for &h in &grower.alive.clone() {
            grower.expand(h as usize, &voxels);
        }
        grower
            .alive
            .retain(|&h| !grower.leaves[h as usize].is_empty());
        for &h in &grower.alive.clone() {
            grower.update_centroid(h as usize);
        }
    }

    let mut id = vec![UNASSIGNED; seeds.len()];
    for (l, &h) in grower.alive.iter().enumerate() {
        id[h as usize] = label_i32(l);
    }
    let mut labels = vec![UNASSIGNED; range.len()];
    for (v, idx) in voxels.members.iter().enumerate() {
        if grower.owner[v] != NONE {
            for &i in *idx {
                labels[i as usize] = id[grower.owner[v] as usize];
            }
        }
    }
    let mut edges = BTreeSet::new();
    for (v, &o) in grower.owner.iter().enumerate() {
        for &n in voxels.near(v) {
            let p = grower.owner[n];
            if o != NONE && p != NONE && o != p {
                let (a, b) = (id[o as usize], id[p as usize]);
                edges.insert([a.min(b).unsigned_abs(), a.max(b).unsigned_abs()]);
            }
        }
    }
    let alive = |f: fn(&Voxel) -> [f32; 3]| -> Vec<[f32; 3]> {
        grower
            .alive
            .iter()
            .map(|&h| f(&grower.centroid[h as usize]))
            .collect()
    };
    Ok(Segment {
        labels,
        centroids: alive(|c| c.xyz),
        normals: alive(|c| c.normal),
        edges: edges.into_iter().collect(),
    })
}

/// The seed voxels, in the order of their seed cells, without repeats.
fn seeds(centroids: &[[f32; 3]], s: &Supervoxels) -> Result<Vec<usize>> {
    let tree = KdTree::new(centroids)?;
    let radius = 0.5 * s.seed_size;
    // 1/20 of the voxels in a planar slice through the search sphere, as PCL.
    let min_points = 0.05 * radius * radius * std::f32::consts::PI / (s.voxel_size * s.voxel_size);
    let mut taken = vec![false; centroids.len()];
    let mut out = Vec::new();
    for (key, _) in VoxelHash::new(centroids, s.seed_size)?.iter() {
        let center = key.map(|k| to_f32((f64::from(k) + 0.5) * f64::from(s.seed_size)));
        let Some(nearest) = tree.knn(center, 1).first().map(|n| n.index as usize) else {
            continue;
        };
        if !taken[nearest] && count_f32(tree.radius(centroids[nearest], radius)?.len()) > min_points
        {
            taken[nearest] = true;
            out.push(nearest);
        }
    }
    Ok(out)
}

struct Grower<'a> {
    s: &'a Supervoxels,
    voxels: &'a [Voxel],
    owner: Vec<u32>,
    dist: Vec<f32>,
    leaves: Vec<BTreeSet<u32>>,
    centroid: Vec<Voxel>,
    alive: Vec<u32>,
}

impl Grower<'_> {
    /// PCL's `voxelDataDistance`, in f32.
    fn distance(&self, a: &Voxel, b: &Voxel) -> f32 {
        let w = self.s;
        let spatial = dist2(&a.xyz, &b.xyz).sqrt() / w.seed_size;
        let color = dist2(&a.rgb, &b.rgb).sqrt();
        let (na, nb) = (&a.normal, &b.normal);
        let angle = 1.0 - (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2]).abs();
        angle * w.normal_importance + color * w.color_importance + spatial * w.spatial_importance
    }

    /// One round of supervoxel `h` claiming the voxels next to its own.
    fn expand(&mut self, h: usize, voxels: &Voxels<'_>) {
        let me = index_u32(h);
        let mut new_owned = Vec::new();
        let leaves: Vec<u32> = self.leaves[h].iter().copied().collect();
        for leaf in leaves {
            for &n in voxels.near(leaf as usize) {
                if self.owner[n] == me {
                    continue;
                }
                let d = self.distance(&self.centroid[h], &self.voxels[n]);
                if d < self.dist[n] {
                    self.dist[n] = d;
                    let old = self.owner[n];
                    if old != NONE {
                        self.leaves[old as usize].remove(&index_u32(n));
                    }
                    self.owner[n] = me;
                    new_owned.push(index_u32(n));
                }
            }
        }
        self.leaves[h].extend(new_owned);
    }

    /// The mean position and color and the normalized normal sum of the voxels of `h`.
    fn update_centroid(&mut self, h: usize) {
        let leaves = &self.leaves[h];
        let sum = |f: fn(&Voxel) -> [f32; 3]| -> Vector3<f64> {
            leaves
                .iter()
                .map(|&v| Vector3::from(f(&self.voxels[v as usize])).cast::<f64>())
                .sum()
        };
        let n = count_f64(leaves.len());
        self.centroid[h] = Voxel {
            xyz: to_f32s(sum(|v| v.xyz) / n),
            rgb: to_f32s(sum(|v| v.rgb) / n),
            normal: unit(sum(|v| v.normal)),
        };
    }
}

/// The normalized sum of `normals` in f64, `[0, 0, 0]` when it is zero.
fn unit_sum(normals: impl Iterator<Item = [f32; 3]>) -> [f32; 3] {
    unit(normals.map(|n| Vector3::from(n).cast::<f64>()).sum())
}

fn unit(v: Vector3<f64>) -> [f32; 3] {
    let norm = v.norm();
    to_f32s(if norm > 0.0 { v / norm } else { v })
}

fn to_f32s(v: Vector3<f64>) -> [f32; 3] {
    [to_f32(v[0]), to_f32(v[1]), to_f32(v[2])]
}

#[expect(clippy::cast_possible_truncation, reason = "f32 is the storage type")]
fn to_f32(x: f64) -> f32 {
    x as f32
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the round count is small; as PCL's static_cast<int>"
)]
fn to_i64(x: f32) -> i64 {
    x as i64
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "voxel and supervoxel counts are below the point count, which fits i32"
)]
fn index_u32(i: usize) -> u32 {
    i as u32
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "labels are below the point count, which fits i32"
)]
fn label_i32(l: usize) -> i32 {
    l as i32
}

#[expect(
    clippy::cast_precision_loss,
    reason = "counts fit u32, which f64 holds exactly"
)]
fn count_f64(n: usize) -> f64 {
    n as f64
}

#[expect(
    clippy::cast_precision_loss,
    reason = "a neighbor count compared with a threshold, as PCL compares int with float"
)]
fn count_f32(n: usize) -> f32 {
    n as f32
}
