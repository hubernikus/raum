// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/shape/{geometric_shapes,convex}.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal include/coal/shape/{geometric_shapes.h,details/convex.hxx} and src/shape/convex.cpp.
// The quickhull was written for rucoal to reproduce the output of coal's Qhull call; it holds no Qhull code.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! Convex polytopes: vertex neighbors, mass properties, and convex hull construction by
//! quickhull.
//!
//! The hull reproduces what a Qhull run with default facet merging returns: only the corners
//! of the hull are vertices, coplanar triangles merge into polygonal faces, and the `Qt`
//! option triangulates those faces again. Vertex order and the triangulation of coplanar faces
//! may differ from Qhull's.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use super::math::{Matrix3s, Triangle, Vec3s};
use super::narrowphase::support_functions::{ShapeSupportData, SupportOptions, get_convex_support};
use super::shape::{MassProperties, ShapeBase};
use crate::core::Error;

/// An invalid argument, with coal's message.
fn invalid(msg: &str) -> Error {
    Error::Value(msg.into())
}

/// Face of a convex polytope: vertex indices in counter-clockwise order seen from outside.
trait Polygon {
    /// Number of vertices.
    fn len(&self) -> usize;

    /// Index of vertex `i` in the polytope's points.
    fn vertex(&self, i: usize) -> usize;
}

impl Polygon for Triangle {
    fn len(&self) -> usize {
        3
    }

    fn vertex(&self, i: usize) -> usize {
        self[i]
    }
}

impl Polygon for Vec<usize> {
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    fn vertex(&self, i: usize) -> usize {
        self[i]
    }
}

/// Neighboring vertices of every vertex of a convex polytope, in one flat array: those of
/// vertex `i` are `indices[offsets[i]..offsets[i + 1]]`, read as `neighbors[i]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Neighbors {
    /// Start of each vertex's neighbors in `indices`, plus the total count at the end.
    pub(crate) offsets: Vec<u32>,
    /// Neighbor vertex indices of all vertices.
    pub(crate) indices: Vec<u32>,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "used by the carried-over rucoal tests; no public query needs it yet"
    )
)]
impl Neighbors {
    /// Number of vertices.
    pub(crate) fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
}

impl std::ops::Index<usize> for Neighbors {
    type Output = [u32];

    fn index(&self, i: usize) -> &[u32] {
        &self.indices[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

/// Support points along fixed directions with their vertex indices, which warm start the
/// support search of large convexes.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SupportWarmStartPolytope {
    /// Support points.
    pub(crate) points: Vec<Vec3s>,
    /// Vertex index of each support point.
    pub(crate) indices: Vec<i32>,
}

/// Convex polytope given by its vertices.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ConvexBase {
    /// Shape data.
    pub(crate) base: ShapeBase,
    /// Vertices, shared between clones.
    pub(crate) points: Option<Arc<Vec<Vec3s>>>,
    /// Number of vertices.
    pub(crate) num_points: u32,
    /// Unit outward face normals.
    pub(crate) normals: Option<Arc<Vec<Vec3s>>>,
    /// Face offsets: a point `x` is inside face `i` if `normals[i] . x + offsets[i] <= 0`.
    pub(crate) offsets: Option<Arc<Vec<f64>>>,
    /// Number of normals and offsets.
    pub(crate) num_normals_and_offsets: u32,
    /// Neighboring vertices of each vertex.
    pub(crate) neighbors: Option<Arc<Neighbors>>,
    /// Center of the vertices.
    pub(crate) center: Vec3s,
    /// Support warm starts; empty below [`ConvexBase::NUM_VERTICES_LARGE_CONVEX_THRESHOLD`]
    /// vertices.
    pub(crate) support_warm_starts: SupportWarmStartPolytope,
}

/// Convex polytope with explicit triangle faces.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Convex {
    /// Vertices, neighbors and face planes.
    pub(crate) base: ConvexBase,
    /// Faces, each listing its vertices counter-clockwise seen from outside.
    pub(crate) polygons: Option<Arc<Vec<Triangle>>>,
    /// Number of faces.
    pub(crate) num_polygons: u32,
}

/// Number of elements as the `u32` counts of the polytope fields.
fn count(n: usize) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| invalid("Too many points or polygons."))
}

/// The points of `convex`, empty if it has none.
fn points_of(convex: &ConvexBase) -> &[Vec3s] {
    convex.points.as_deref().map_or(&[], Vec::as_slice)
}

impl ConvexBase {
    /// Number of vertices above which the support search climbs the vertex neighbors.
    pub(crate) const NUM_VERTICES_LARGE_CONVEX_THRESHOLD: usize = 32;
    /// Number of support warm starts.
    pub(crate) const NUM_SUPPORT_WARM_STARTS: usize = 14;

    /// Sets the vertices, clears the face planes and recomputes the center.
    fn initialize(&mut self, points: Arc<Vec<Vec3s>>) -> Result<(), Error> {
        self.num_points = count(points.len())?;
        self.points = Some(points);
        self.num_normals_and_offsets = 0;
        self.normals = None;
        self.offsets = None;
        self.compute_center();
        Ok(())
    }

    /// Sets the center to the mean of the vertices (NaN without vertices).
    fn compute_center(&mut self) {
        let sum = points_of(self)
            .iter()
            .fold(Vec3s::zeros(), |acc, p| acc + p);
        self.center = sum / f64::from(self.num_points);
    }

    /// Convex hull of `points`.
    ///
    /// With `keep_triangles` the result keeps the hull triangles as polygons, otherwise it has
    /// no polygons and its `base` is the polytope. `qhull_command` defaults to `"Qt"` with
    /// `keep_triangles` and to `""` without. Of its options only `Qt` (triangulate merged
    /// faces) changes the result.
    ///
    /// # Errors
    /// [`Error::Value`] for fewer than 4 points, for points that span no volume ("Qhull
    /// failed"), for `keep_triangles` with non-triangular faces when the command lacks `Qt`,
    /// and for a vertex with 255 or more neighbors.
    pub(crate) fn convex_hull(
        points: &[Vec3s],
        keep_triangles: bool,
        qhull_command: Option<&str>,
    ) -> Result<Convex, Error> {
        if points.len() <= 3 {
            return Err(invalid(
                "You shouldn't use this function with less than 4 points.",
            ));
        }
        let command = qhull_command.unwrap_or(if keep_triangles { "Qt" } else { "" });
        let triangulate = command.split_whitespace().any(|option| option == "Qt");
        let hull = hull_faces(points, triangulate)?;

        if keep_triangles && hull.polygons.iter().any(|polygon| polygon.len() != 3) {
            return Err(invalid(
                "You requested to keep triangles so you must pass option \"Qt\" to qhull via the qhull command argument.",
            ));
        }

        let mut convex = Convex::default();
        let neighbors = neighbors_of(hull.vertices.len(), &hull.polygons)?;
        convex.base.initialize(Arc::new(hull.vertices))?;
        if keep_triangles {
            let mut triangles: Vec<Triangle> = hull
                .polygons
                .iter()
                .map(|t| Triangle::new(t[0], t[1], t[2]))
                .collect();
            for tri in &mut triangles {
                reorder_triangle(&convex.base, tri);
            }
            convex.num_polygons = count(triangles.len())?;
            convex.polygons = Some(Arc::new(triangles));
        }
        convex.base.set_planes(&hull.planes)?;
        convex.base.neighbors = Some(Arc::new(neighbors));
        convex.base.build_support_warm_start();
        Ok(convex)
    }

    /// Fills the support warm starts: the supports along the 6 axis directions and the
    /// 8 diagonals. Only convexes with at least 32 vertices get them.
    ///
    /// Each search may warm start from the entries found before it, so ties on flat
    /// faces resolve to the same vertex indices as a hill climb over the finished table.
    pub(crate) fn build_support_warm_start(&mut self) {
        if points_of(self).len() < Self::NUM_VERTICES_LARGE_CONVEX_THRESHOLD {
            return;
        }
        let mut dirs = [Vec3s::zeros(); Self::NUM_SUPPORT_WARM_STARTS];
        for i in 0..3 {
            dirs[2 * i][i] = 1.0;
            dirs[2 * i + 1][i] = -1.0;
        }
        let diagonals = [
            Vec3s::new(1.0, 1.0, 1.0),
            Vec3s::new(-1.0, 1.0, 1.0),
            Vec3s::new(-1.0, -1.0, 1.0),
            Vec3s::new(1.0, -1.0, 1.0),
        ];
        for (k, ei) in diagonals.iter().enumerate() {
            dirs[6 + 2 * k] = *ei;
            dirs[7 + 2 * k] = -ei;
        }
        let mut data = ShapeSupportData::default();
        let mut hint = 0;
        self.support_warm_starts.points.clear();
        self.support_warm_starts.indices.clear();
        for d in &dirs {
            let s =
                get_convex_support(self, d, &mut hint, &mut data, SupportOptions::NoSweptSphere);
            self.support_warm_starts.points.push(s);
            self.support_warm_starts.indices.push(hint);
        }
    }

    /// Stores face planes `n . x + offset = 0` with outward unit normals `n`.
    fn set_planes(&mut self, planes: &[(Vec3s, f64)]) -> Result<(), Error> {
        self.num_normals_and_offsets = count(planes.len())?;
        self.normals = Some(Arc::new(planes.iter().map(|p| p.0).collect()));
        self.offsets = Some(Arc::new(planes.iter().map(|p| p.1).collect()));
        Ok(())
    }
}

/// Swaps the first two vertices of `tri` if its normal points towards the center of `convex`.
fn reorder_triangle(convex: &ConvexBase, tri: &mut Triangle) {
    let pts = points_of(convex);
    let (p0, p1, p2) = (pts[tri[0]], pts[tri[1]], pts[tri[2]]);
    let barycentre_tri = (p0 + p1 + p2) / 3.0;
    let center_barycenter = barycentre_tri - convex.center;
    let n_tri = (p1 - p0).cross(&(p2 - p1));
    if center_barycenter.dot(&n_tri) < 0.0 {
        tri.set(tri[1], tri[0], tri[2]);
    }
}

/// Neighbors of each of `num_points` vertices: the vertices next to it along the boundary of
/// any polygon, in increasing order.
fn neighbors_of<P: Polygon>(num_points: usize, polygons: &[P]) -> Result<Neighbors, Error> {
    // Sorted, deduplicated (vertex, neighbor) keys replace a set per vertex: height field
    // queries build a small polytope per cell, where the sets' allocations dominated.
    let mut keys = Vec::with_capacity(2 * polygons.iter().map(Polygon::len).sum::<usize>());
    for polygon in polygons {
        let n = polygon.len();
        for j in 0..n {
            let i = if j == 0 { n - 1 } else { j - 1 };
            let k = if j == n - 1 { 0 } else { j + 1 };
            let (pi, pj, pk) = (polygon.vertex(i), polygon.vertex(j), polygon.vertex(k));
            if pi >= num_points || pj >= num_points || pk >= num_points {
                return Err(invalid("Polygon vertex index out of range."));
            }
            let pj = u64::from(count(pj)?) << 32;
            keys.push(pj | u64::from(count(pi)?));
            keys.push(pj | u64::from(count(pk)?));
        }
    }
    keys.sort_unstable();
    keys.dedup();
    let mut flat = Neighbors {
        offsets: Vec::with_capacity(num_points + 1),
        indices: Vec::with_capacity(keys.len()),
    };
    flat.offsets.push(0);
    let mut rest = keys.as_slice();
    for v in 0..count(num_points)? {
        let len = rest.partition_point(|key| key >> 32 == u64::from(v));
        if len >= usize::from(u8::MAX) {
            return Err(invalid("Too many neighbors."));
        }
        let (own, tail) = rest.split_at(len);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the low half is the neighbor"
        )]
        flat.indices.extend(own.iter().map(|key| *key as u32));
        flat.offsets.push(count(flat.indices.len())?);
        rest = tail;
    }
    Ok(flat)
}

impl Convex {
    /// Polytope with vertices `points` and faces `polygons`; computes the center and the
    /// neighbors.
    ///
    /// # Errors
    /// [`Error::Value`] if a polygon refers to a missing vertex or a vertex has 255 or more
    /// neighbors.
    pub(crate) fn new(
        points: Arc<Vec<Vec3s>>,
        polygons: Arc<Vec<Triangle>>,
    ) -> Result<Self, Error> {
        let neighbors = neighbors_of(points.len(), &polygons)?;
        let mut convex = Self::default();
        convex.base.initialize(points)?;
        convex.num_polygons = count(polygons.len())?;
        convex.polygons = Some(polygons);
        convex.base.neighbors = Some(Arc::new(neighbors));
        convex.base.build_support_warm_start();
        Ok(convex)
    }

    /// Calls `f(v1, v2, v3)` for each tetrahedron of the origin, a polygon edge `v1 v2` and
    /// the polygon center `v3`; false without vertices or polygons.
    fn for_each_tetrahedron(&self, mut f: impl FnMut(&Vec3s, &Vec3s, &Vec3s)) -> bool {
        let (Some(points), Some(polygons)) = (&self.base.points, &self.polygons) else {
            return false;
        };
        for polygon in polygons.iter().take(self.num_polygons as usize) {
            let n = polygon.len();
            let mut plane_center = Vec3s::zeros();
            for j in 0..n {
                plane_center += points[polygon.vertex(j)];
            }
            #[expect(clippy::cast_precision_loss, reason = "polygon sizes are tiny")]
            let size = n as f64;
            plane_center /= size;
            for j in 0..n {
                let v1 = &points[polygon.vertex(j)];
                let v2 = &points[polygon.vertex((j + 1) % n)];
                f(v1, v2, &plane_center);
            }
        }
        true
    }
}

/// Without vertices or polygons the volume, center of mass and inertia are zero.
impl MassProperties for Convex {
    /// Volume in cubic meters, 0 without vertices or polygons.
    fn compute_volume(&self) -> f64 {
        let mut vol = 0.0;
        self.for_each_tetrahedron(|v1, v2, v3| vol += v1.cross(v2).dot(v3));
        vol / 6.0
    }

    /// Center of mass of the solid polytope, zero without vertices or polygons.
    fn compute_com(&self) -> Vec3s {
        let mut com = Vec3s::zeros();
        let mut vol = 0.0;
        let filled = self.for_each_tetrahedron(|v1, v2, v3| {
            let d_six_vol = v1.cross(v2).dot(v3);
            vol += d_six_vol;
            com += (v1 + v2 + v3) * d_six_vol;
        });
        if filled { com / (vol * 4.0) } else { com }
    }

    /// Inertia matrix of the solid with unit density about the origin, by Blow and Binstock's
    /// tetrahedron decomposition; zero without vertices or polygons.
    fn compute_moment_of_inertia(&self) -> Matrix3s {
        let mut c = Matrix3s::zeros();
        let c_canonical = Matrix3s::new(
            1.0 / 60.0,
            1.0 / 120.0,
            1.0 / 120.0,
            1.0 / 120.0,
            1.0 / 60.0,
            1.0 / 120.0,
            1.0 / 120.0,
            1.0 / 120.0,
            1.0 / 60.0,
        );
        let filled = self.for_each_tetrahedron(|v1, v2, v3| {
            let a = Matrix3s::from_rows(&[v1.transpose(), v2.transpose(), v3.transpose()]);
            c += a.transpose() * c_canonical * a * v1.cross(v2).dot(v3);
        });
        if filled {
            Matrix3s::identity() * c.trace() - c
        } else {
            c
        }
    }
}

/// Hull corners, faces as loops of corner indices, and the plane of each face.
struct HullFaces {
    vertices: Vec<Vec3s>,
    polygons: Vec<Vec<usize>>,
    planes: Vec<(Vec3s, f64)>,
}

/// Triangle of the quickhull with its plane `n . x + offset = 0` and the points outside it.
struct Facet {
    v: [usize; 3],
    n: Vec3s,
    offset: f64,
    outside: Vec<usize>,
    alive: bool,
}

impl Facet {
    fn new(points: &[Vec3s], v: [usize; 3]) -> Self {
        let [p0, p1, p2] = v.map(|i| points[i]);
        let normal = (p1 - p0).cross(&(p2 - p0)).normalize();
        let offset = -normal.dot(&((p0 + p1 + p2) / 3.0));
        Self {
            v,
            n: normal,
            offset,
            outside: Vec::new(),
            alive: true,
        }
    }

    fn distance(&self, p: &Vec3s) -> f64 {
        self.n.dot(p) + self.offset
    }

    fn edges(&self) -> [(usize, usize); 3] {
        let [a, b, c] = self.v;
        [(a, b), (b, c), (c, a)]
    }
}

/// Union-find root of `i`.
fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// The candidate with the largest `metric`, and that value.
fn farthest(
    candidates: impl Iterator<Item = usize>,
    metric: impl Fn(usize) -> f64,
) -> (usize, f64) {
    candidates.fold((0, f64::NEG_INFINITY), |best, i| {
        let d = metric(i);
        if d > best.1 { (i, d) } else { best }
    })
}

/// Directed edge (a, b) -> facet having it in its counter-clockwise loop.
type EdgeOwner = HashMap<(usize, usize), usize>;

/// Initial simplex: the farthest pair of axis extremes, then the farthest points from their
/// line and from the plane of the three; an error if they span no volume.
fn initial_simplex(points: &[Vec3s], eps: f64) -> Result<[usize; 4], Error> {
    let qhull_failed = || invalid("Qhull failed");
    let mut extremes = Vec::with_capacity(6);
    for axis in 0..3 {
        extremes.push(farthest(0..points.len(), |i| -points[i][axis]).0);
        extremes.push(farthest(0..points.len(), |i| points[i][axis]).0);
    }
    let mut pair = (extremes[0], extremes[1], f64::NEG_INFINITY);
    for &i in &extremes {
        for &j in &extremes {
            let d = (points[i] - points[j]).norm();
            if d > pair.2 {
                pair = (i, j, d);
            }
        }
    }
    let (i0, i1, d01) = pair;
    if d01 <= eps {
        return Err(qhull_failed());
    }
    let axis = (points[i1] - points[i0]) / d01;
    let (i2, d2) = farthest(0..points.len(), |i| {
        (points[i] - points[i0]).cross(&axis).norm()
    });
    if d2 <= eps {
        return Err(qhull_failed());
    }
    let plane = Facet::new(points, [i0, i1, i2]);
    let (i3, d3) = farthest(0..points.len(), |i| plane.distance(&points[i]).abs());
    if d3 <= eps {
        return Err(qhull_failed());
    }
    Ok([i0, i1, i2, i3])
}

/// Quickhull triangles of `points`: the live facets and the edge owners.
fn quickhull(points: &[Vec3s], eps: f64) -> Result<(Vec<Facet>, EdgeOwner), Error> {
    let simplex = initial_simplex(points, eps)?;
    let [i0, i1, i2, i3] = simplex;
    let mut facets = Vec::new();
    let centroid = (points[i0] + points[i1] + points[i2] + points[i3]) / 4.0;
    for v in [[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]] {
        let mut facet = Facet::new(points, v);
        if facet.distance(&centroid) > 0.0 {
            facet = Facet::new(points, [v[1], v[0], v[2]]);
        }
        facets.push(facet);
    }
    let mut edge_owner = EdgeOwner::new();
    for (f, facet) in facets.iter().enumerate() {
        for e in facet.edges() {
            edge_owner.insert(e, f);
        }
    }
    let assign = |facets: &mut [Facet], candidates: &[usize], targets: &[usize]| {
        for &q in candidates {
            if let Some(&f) = targets
                .iter()
                .find(|&&f| facets[f].distance(&points[q]) > eps)
            {
                facets[f].outside.push(q);
            }
        }
    };
    let rest: Vec<usize> = (0..points.len()).filter(|i| !simplex.contains(i)).collect();
    assign(&mut facets, &rest, &[0, 1, 2, 3]);

    let mut pending: Vec<usize> = (0..4).collect();
    while let Some(f) = pending.pop() {
        if !facets[f].alive || facets[f].outside.is_empty() {
            continue;
        }
        let facet = &facets[f];
        let (p, _) = farthest(facet.outside.iter().copied(), |q| {
            facet.distance(&points[q])
        });

        let mut visible = vec![f];
        let mut is_visible: HashMap<usize, bool> = HashMap::from([(f, true)]);
        let mut horizon = Vec::new();
        let mut k = 0;
        while k < visible.len() {
            let g = visible[k];
            k += 1;
            for (a, b) in facets[g].edges() {
                let Some(&h) = edge_owner.get(&(b, a)) else {
                    continue;
                };
                let mut newly_seen = false;
                let seen = *is_visible.entry(h).or_insert_with(|| {
                    newly_seen = true;
                    facets[h].distance(&points[p]) > eps
                });
                if !seen {
                    horizon.push((a, b));
                } else if newly_seen {
                    visible.push(h);
                }
            }
        }

        let mut orphans = Vec::new();
        for &g in &visible {
            facets[g].alive = false;
            for e in facets[g].edges() {
                edge_owner.remove(&e);
            }
            orphans.append(&mut facets[g].outside);
        }
        let mut created = Vec::with_capacity(horizon.len());
        for (a, b) in horizon {
            let id = facets.len();
            let facet = Facet::new(points, [a, b, p]);
            for e in facet.edges() {
                edge_owner.insert(e, id);
            }
            facets.push(facet);
            created.push(id);
        }
        orphans.retain(|&q| q != p);
        assign(&mut facets, &orphans, &created);
        pending.extend(created);
    }
    Ok((facets, edge_owner))
}

/// Hull of `points` with coplanar triangles merged into polygonal faces and points inside
/// faces or edges dropped; `triangulate` fans the faces into triangles.
fn hull_faces(points: &[Vec3s], triangulate: bool) -> Result<HullFaces, Error> {
    // Qhull's default visibility and coplanarity distance in 3D: twice the rounding error of a
    // point-plane distance at the scale of the input.
    let max_abs = points.iter().fold(Vec3s::zeros(), |m, p| m.sup(&p.abs()));
    let max_dist_sum = (3.0_f64.sqrt() * max_abs.max()).min(max_abs.sum());
    let dist_round = f64::EPSILON * (3.0 * max_dist_sum * 1.01 + max_abs.max());
    let eps = 2.0 * dist_round;
    let (facets, edge_owner) = quickhull(points, eps)?;

    // Merge neighboring triangles that lie in each other's plane.
    let alive: Vec<usize> = (0..facets.len()).filter(|&f| facets[f].alive).collect();
    let mut parent: Vec<usize> = (0..facets.len()).collect();
    for &f in &alive {
        for (a, b) in facets[f].edges() {
            let Some(&g) = edge_owner.get(&(b, a)) else {
                continue;
            };
            let apex = |x: &Facet| x.v.into_iter().find(|v| *v != a && *v != b).unwrap_or(a);
            let (fa, ga) = (apex(&facets[f]), apex(&facets[g]));
            if facets[f].distance(&points[ga]).abs() <= eps
                && facets[g].distance(&points[fa]).abs() <= eps
            {
                let (rf, rg) = (find(&mut parent, f), find(&mut parent, g));
                parent[rf.max(rg)] = rf.min(rg);
            }
        }
    }
    let mut face_of: HashMap<usize, usize> = HashMap::new();
    let mut root_face: HashMap<usize, usize> = HashMap::new();
    for &f in &alive {
        let root = find(&mut parent, f);
        let next = root_face.len();
        face_of.insert(f, *root_face.entry(root).or_insert(next));
    }
    let num_faces = root_face.len();

    // Corners lie on three faces or more; other vertices sit inside an edge or a face.
    let mut faces_at: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    for &f in &alive {
        for v in facets[f].v {
            faces_at.entry(v).or_default().insert(face_of[&f]);
        }
    }
    let mut corners: Vec<usize> = faces_at
        .iter()
        .filter(|(_, at)| at.len() >= 3)
        .map(|(&v, _)| v)
        .collect();
    corners.sort_unstable();
    let new_index: HashMap<usize, usize> =
        corners.iter().enumerate().map(|(i, &v)| (v, i)).collect();

    let mut polygons = Vec::new();
    let mut planes = Vec::new();
    for face in 0..num_faces {
        let mut next = HashMap::new();
        let mut area_normal = Vec3s::zeros();
        let mut weighted_centre = Vec3s::zeros();
        for &f in alive.iter().filter(|f| face_of[f] == face) {
            let [a, b, c] = facets[f].v.map(|v| points[v]);
            let cross = (b - a).cross(&(c - a));
            area_normal += cross;
            weighted_centre += (a + b + c) / 3.0 * cross.norm();
            for (x, y) in facets[f].edges() {
                if edge_owner.get(&(y, x)).is_none_or(|g| face_of[g] != face) {
                    next.insert(x, y);
                }
            }
        }
        // Walk the boundary loop of the face, keeping its corners.
        let Some(&start) = next.keys().min() else {
            continue;
        };
        let mut loop_corners = Vec::new();
        let mut v = start;
        for _ in 0..next.len() {
            if let Some(&i) = new_index.get(&v) {
                loop_corners.push(i);
            }
            match next.get(&v) {
                Some(&w) if w != start => v = w,
                _ => break,
            }
        }
        if loop_corners.len() < 3 {
            continue;
        }
        let n = area_normal.normalize();
        let plane = (n, -n.dot(&(weighted_centre / area_normal.norm())));
        if triangulate {
            for k in 1..loop_corners.len() - 1 {
                polygons.push(vec![loop_corners[0], loop_corners[k], loop_corners[k + 1]]);
                planes.push(plane);
            }
        } else {
            polygons.push(loop_corners);
            planes.push(plane);
        }
    }
    Ok(HullFaces {
        vertices: corners.iter().map(|&v| points[v]).collect(),
        polygons,
        planes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> Vec<Vec3s> {
        let mut pts = Vec::new();
        for x in [-1.0, 1.0] {
            for y in [-1.0, 1.0] {
                for z in [-1.0, 1.0] {
                    pts.push(Vec3s::new(x, y, z));
                }
            }
        }
        pts
    }

    #[test]
    fn cube_hull_merges_faces() {
        let mut pts = cube();
        pts.extend([
            Vec3s::new(0.0, 0.0, 1.0),
            Vec3s::new(1.0, 0.0, 1.0),
            Vec3s::zeros(),
        ]);
        let hull = ConvexBase::convex_hull(&pts, false, None).unwrap();
        assert_eq!(hull.base.num_points, 8);
        assert_eq!(hull.base.num_normals_and_offsets, 6);
        assert!(hull.polygons.is_none());
        let nn = hull.base.neighbors.unwrap();
        assert_eq!(nn.len(), 8);
        assert!((0..nn.len()).all(|i| nn[i].len() == 3));
        let normals = hull.base.normals.unwrap();
        let offsets = hull.base.offsets.unwrap();
        for (n, d) in normals.iter().zip(offsets.iter()) {
            assert!((n.abs().max() - 1.0).abs() < 1e-15 && (d + 1.0).abs() < 1e-15);
        }
    }

    #[test]
    fn cube_hull_triangulated() {
        let hull = ConvexBase::convex_hull(&cube(), true, None).unwrap();
        assert_eq!((hull.base.num_points, hull.num_polygons), (8, 12));
        assert_eq!(hull.base.num_normals_and_offsets, 12);
        assert!((hull.compute_volume() - 8.0).abs() < 1e-14);
        assert!(hull.compute_com().norm() < 1e-15);
    }

    #[test]
    fn hull_errors_and_options() {
        let pts = cube();
        assert!(ConvexBase::convex_hull(&pts[..3], false, None).is_err());
        assert!(ConvexBase::convex_hull(&pts[..4], false, None).is_err());
        assert!(ConvexBase::convex_hull(&pts, true, Some("")).is_err());
        let simplex = [pts[0], pts[1], pts[2], pts[4]];
        let hull = ConvexBase::convex_hull(&simplex, true, Some("")).unwrap();
        assert_eq!(hull.num_polygons, 4);
        let triangulated = ConvexBase::convex_hull(&pts, false, Some("Qt")).unwrap();
        assert!(triangulated.polygons.is_none());
        assert_eq!(triangulated.base.num_normals_and_offsets, 12);
    }

    #[test]
    fn neighbors_sorted_unique_per_vertex() {
        let quads = [vec![0, 1, 2, 3], vec![3, 2, 1, 4]];
        let nn = neighbors_of(6, &quads).unwrap();
        assert_eq!(nn.len(), 6);
        let expected: [&[u32]; 6] = [&[1, 3], &[0, 2, 4], &[1, 3], &[0, 2, 4], &[1, 3], &[]];
        for (v, e) in expected.iter().enumerate() {
            assert_eq!(&nn[v], *e);
        }
        let fan = |n: usize| {
            (1..n)
                .map(|i| Triangle::new(0, i, i + 1))
                .collect::<Vec<_>>()
        };
        assert!(neighbors_of(256, &fan(254)).is_ok());
        assert!(neighbors_of(257, &fan(255)).is_err());
        assert!(neighbors_of(3, &[Triangle::new(0, 1, 3)]).is_err());
    }

    #[test]
    fn convex_from_polygons() {
        let pts = Arc::new(vec![Vec3s::zeros(), Vec3s::x(), Vec3s::y(), Vec3s::z()]);
        let tris = Arc::new(vec![
            Triangle::new(0, 2, 1),
            Triangle::new(0, 1, 3),
            Triangle::new(0, 3, 2),
            Triangle::new(1, 2, 3),
        ]);
        let c = Convex::new(pts.clone(), tris).unwrap();
        assert!((c.compute_volume() - 1.0 / 6.0).abs() < 1e-15);
        assert!((c.compute_com() - Vec3s::repeat(0.25)).norm() < 1e-15);
        assert_eq!(c.base.neighbors.as_deref().unwrap()[0], [1, 2, 3]);
        assert!(Convex::new(pts, Arc::new(vec![Triangle::new(0, 1, 7)])).is_err());
    }

    #[test]
    fn default_convex_is_empty() {
        let c = Convex::default();
        assert_eq!(c.compute_volume(), 0.0);
        assert_eq!(c.compute_com(), Vec3s::zeros());
        assert_eq!(c.compute_moment_of_inertia(), Matrix3s::zeros());
    }

    #[test]
    fn neighbors_match_one_set_per_vertex() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            usize::try_from(seed % u64::try_from(n).unwrap_or(1)).unwrap_or(0)
        };
        let expected = |num_points: usize, polygons: &[Vec<usize>]| {
            let mut sets = vec![BTreeSet::new(); num_points];
            for p in polygons {
                let n = p.len();
                for j in 0..n {
                    sets[p[j]].insert(u32::try_from(p[(j + n - 1) % n]).unwrap_or(u32::MAX));
                    sets[p[j]].insert(u32::try_from(p[(j + 1) % n]).unwrap_or(u32::MAX));
                }
            }
            sets
        };
        let check = |num_points: usize, polygons: &[Vec<usize>], nn: &Neighbors| {
            let sets = expected(num_points, polygons);
            assert_eq!(nn.len(), num_points);
            for (v, set) in sets.iter().enumerate() {
                assert_eq!(nn[v].iter().copied().collect::<BTreeSet<_>>(), *set);
                assert!(nn[v].is_sorted() && nn[v].len() == set.len());
            }
        };
        // Isolated vertices, repeated and degenerate faces, triangles and quadrilaterals.
        for num_points in [1, 2, 3, 7, 40] {
            for _ in 0..20 {
                let tris: Vec<Vec<usize>> = (0..next(30))
                    .map(|_| (0..3).map(|_| next(num_points)).collect())
                    .collect();
                let mut all = tris.clone();
                all.extend_from_within(..tris.len() / 2);
                let triangles: Vec<Triangle> = all
                    .iter()
                    .map(|t| Triangle::new(t[0], t[1], t[2]))
                    .collect();
                check(
                    num_points,
                    &all,
                    &neighbors_of(num_points, &triangles).unwrap(),
                );
                let quads: Vec<Vec<usize>> = (0..next(30))
                    .map(|_| (0..4).map(|_| next(num_points)).collect())
                    .collect();
                check(
                    num_points,
                    &quads,
                    &neighbors_of(num_points, &quads).unwrap(),
                );
            }
        }
        // Vertex indices that would overlap if the key packing were narrower.
        let wide = Triangle::new(70_000, 1, 65_536);
        let nn = neighbors_of(70_001, &[wide]).unwrap();
        check(70_001, &[vec![70_000, 1, 65_536]], &nn);
    }
}
