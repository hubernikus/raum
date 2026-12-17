//! Triangle meshes: vertices and triangles with named attributes, batched like point clouds.

use std::collections::{BTreeMap, HashMap};

use nalgebra::Vector3;

use crate::core::{
    Attribute, Buffer, Error, PointCloud, Result, Transform, check_attribute, gather,
    gather_attributes, rotate_attributes,
};

/// A triangle mesh or a batch of them.
///
/// The vertices are a [`PointCloud`]: positions `[V, 3]` in meters, named vertex attributes
/// and the vertex offsets of the batch.
/// The triangles `[F, 3]` hold indices into all vertices of the batch (packed, as `PyTorch3D`'s
/// `faces_packed`), counterclockwise seen from outside.
/// Mesh `b` holds the triangles `face_offsets[b]..face_offsets[b + 1]`, whose indices lie in
/// its vertex segment, and named face attributes have one row per triangle.
/// [`PointCloud::NORMALS`], [`PointCloud::COLORS`] and [`PointCloud::LABELS`] have the same
/// element type and shape for faces as for vertices.
///
/// Connectivity such as half-edges is derived from the triangles; it can be stored next to
/// them without changing this layout.
#[derive(Debug, Clone, PartialEq)]
pub struct TriangleMesh {
    vertices: PointCloud,
    triangles: Buffer<u32>,
    face_offsets: Vec<usize>,
    face_attributes: BTreeMap<String, Attribute>,
}

impl TriangleMesh {
    /// One mesh from its vertices and row-major triangles `[a0, b0, c0, a1, ...]`.
    ///
    /// # Errors
    /// As [`TriangleMesh::batched`]; [`Error::Offsets`] when `vertices` is a batch of more
    /// than one cloud.
    pub fn new(vertices: PointCloud, triangles: Vec<u32>) -> Result<Self> {
        let faces = triangles.len() / 3;
        Self::batched(vertices, triangles, vec![0, faces])
    }

    /// A batch from the vertices of every mesh (a batched [`PointCloud`]), the concatenated
    /// triangles with indices into all vertices, and `face_offsets[B + 1]`.
    ///
    /// # Errors
    /// [`Error::Shape`] when the number of indices is not a multiple of 3;
    /// [`Error::Offsets`] when the face offsets do not have one entry more than the vertex
    /// batch, do not start at 0, decrease, or do not end at the number of triangles;
    /// [`Error::Value`] when a triangle indexes a vertex outside its mesh, or there are more
    /// than `u32::MAX` vertices or triangles.
    pub fn batched(
        vertices: PointCloud,
        triangles: Vec<u32>,
        face_offsets: Vec<usize>,
    ) -> Result<Self> {
        if !triangles.len().is_multiple_of(3) {
            return Err(Error::Shape(format!(
                "{} triangle indices are not a multiple of 3",
                triangles.len()
            )));
        }
        let faces = triangles.len() / 3;
        if vertices.len() > u32::MAX as usize || faces > u32::MAX as usize {
            return Err(Error::Value(format!(
                "{} vertices and {faces} triangles exceed the u32 indices",
                vertices.len()
            )));
        }
        let vertex_offsets = vertices.offsets();
        if face_offsets.len() != vertex_offsets.len() {
            return Err(Error::Offsets(format!(
                "{} face offsets for {} vertex offsets",
                face_offsets.len(),
                vertex_offsets.len()
            )));
        }
        if face_offsets[0] != 0 {
            return Err(Error::Offsets("face offsets must start at 0".into()));
        }
        if face_offsets.windows(2).any(|w| w[0] > w[1]) {
            return Err(Error::Offsets("face offsets must not decrease".into()));
        }
        if face_offsets[face_offsets.len() - 1] != faces {
            return Err(Error::Offsets(format!(
                "face offsets must end at the {faces} triangles"
            )));
        }
        for b in 0..face_offsets.len() - 1 {
            let (lo, hi) = (vertex_offsets[b], vertex_offsets[b + 1]);
            let tris = &triangles[3 * face_offsets[b]..3 * face_offsets[b + 1]];
            if let Some(k) = tris
                .iter()
                .position(|&i| (i as usize) < lo || i as usize >= hi)
            {
                return Err(Error::Value(format!(
                    "triangle {} indexes vertex {}, outside the vertices {lo}..{hi} of mesh {b}",
                    face_offsets[b] + k / 3,
                    tris[k]
                )));
            }
        }
        Ok(Self {
            vertices,
            triangles: Buffer {
                data: triangles,
                shape: vec![faces, 3],
            },
            face_offsets,
            face_attributes: BTreeMap::new(),
        })
    }

    /// The vertices: positions, vertex attributes and vertex offsets.
    #[must_use]
    pub fn vertices(&self) -> &PointCloud {
        &self.vertices
    }

    /// The triangles, u32 `[F, 3]`.
    #[must_use]
    pub fn triangles(&self) -> &Buffer<u32> {
        &self.triangles
    }

    /// The number of triangles over all meshes.
    #[must_use]
    pub fn num_faces(&self) -> usize {
        self.triangles.rows()
    }

    /// The number of meshes in the batch.
    #[must_use]
    pub fn batch_size(&self) -> usize {
        self.face_offsets.len() - 1
    }

    /// The face offsets `[B + 1]`.
    #[must_use]
    pub fn face_offsets(&self) -> &[usize] {
        &self.face_offsets
    }

    /// The face attribute called `name`.
    #[must_use]
    pub fn face_attribute(&self, name: &str) -> Option<&Attribute> {
        self.face_attributes.get(name)
    }

    /// All face attributes, ordered by name.
    pub fn face_attributes(&self) -> impl Iterator<Item = (&str, &Attribute)> {
        self.face_attributes.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Sets the vertex attribute `name`; see [`PointCloud::set_attribute`].
    ///
    /// # Errors
    /// As [`PointCloud::set_attribute`].
    pub fn set_vertex_attribute(
        &mut self,
        name: impl Into<String>,
        value: Attribute,
    ) -> Result<()> {
        self.vertices.set_attribute(name, value)
    }

    /// Sets the face attribute `name`, replacing any previous one.
    ///
    /// # Errors
    /// As [`PointCloud::set_attribute`], with one row per triangle.
    pub fn set_face_attribute(&mut self, name: impl Into<String>, value: Attribute) -> Result<()> {
        let name = name.into();
        check_attribute(&name, &value, self.num_faces(), "faces")?;
        self.face_attributes.insert(name, value);
        Ok(())
    }

    /// Applies `tf` to the vertices as [`PointCloud::transform`] does, and rotates the face
    /// normals.
    pub fn transform(&mut self, tf: &Transform) {
        self.vertices.transform(tf);
        let r = tf.rotation.to_rotation_matrix().into_inner();
        rotate_attributes(&mut self.face_attributes, &r);
    }

    fn corners(&self, f: usize) -> [Vector3<f64>; 3] {
        let p = &self.vertices.positions().data;
        let t = &self.triangles.data[3 * f..3 * f + 3];
        [t[0], t[1], t[2]].map(|i| {
            let i = 3 * i as usize;
            Vector3::new(p[i], p[i + 1], p[i + 2]).cast::<f64>()
        })
    }

    /// `(b - a) x (c - a)`: twice the area, along the normal.
    fn cross(&self, f: usize) -> Vector3<f64> {
        let [a, b, c] = self.corners(f);
        (b - a).cross(&(c - a))
    }

    /// The unit normal of triangle `f`, `[0, 0, 0]` when it is degenerate.
    pub(crate) fn face_normal(&self, f: usize) -> [f32; 3] {
        unit(self.cross(f))
    }

    /// Sets the face attribute [`PointCloud::NORMALS`] to the unit normal of every triangle,
    /// computed in f64; degenerate triangles get `[0, 0, 0]`.
    ///
    /// `Open3D` gives them `[0, 0, 1]`; zero marks them, as `estimate_normals` marks points
    /// without a normal.
    pub fn compute_face_normals(&mut self) {
        let data = (0..self.num_faces())
            .flat_map(|f| self.face_normal(f))
            .collect();
        let normals = Buffer {
            data,
            shape: vec![self.num_faces(), 3],
        };
        self.face_attributes
            .insert(PointCloud::NORMALS.into(), Attribute::F32(normals));
    }

    /// Sets the vertex attribute [`PointCloud::NORMALS`] to the area-weighted mean of the
    /// normals of the triangles around each vertex, as `Open3D` computes it, in f64.
    /// Vertices without a triangle, or whose triangles cancel out or are degenerate, get
    /// `[0, 0, 0]` (`Open3D`: `[0, 0, 1]`).
    pub fn compute_vertex_normals(&mut self) {
        let n = self.vertices.len();
        let mut sum = vec![Vector3::<f64>::zeros(); n];
        for f in 0..self.num_faces() {
            let c = self.cross(f);
            for &i in &self.triangles.data[3 * f..3 * f + 3] {
                sum[i as usize] += c;
            }
        }
        let normals = Buffer {
            data: sum.into_iter().flat_map(unit).collect(),
            shape: vec![n, 3],
        };
        self.vertices
            .attributes
            .insert(PointCloud::NORMALS.into(), Attribute::F32(normals));
    }

    /// The axis-aligned bounds `(min, max)` of the vertices of every mesh, unreferenced ones
    /// included, as `Open3D` computes them; NaN coordinates are skipped. A mesh without
    /// vertices gives `min = +inf` and `max = -inf`.
    #[must_use]
    pub fn bounding_box(&self) -> Vec<([f32; 3], [f32; 3])> {
        let p = self.vertices.positions().data.as_chunks::<3>().0;
        self.vertices
            .offsets()
            .windows(2)
            .map(|w| {
                p[w[0]..w[1]].iter().fold(
                    ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
                    |(lo, hi), v| {
                        (
                            [0, 1, 2].map(|k| lo[k].min(v[k])),
                            [0, 1, 2].map(|k| hi[k].max(v[k])),
                        )
                    },
                )
            })
            .collect()
    }

    /// The surface area of every mesh in square meters, summed in f64.
    #[must_use]
    pub fn surface_area(&self) -> Vec<f64> {
        self.face_offsets
            .windows(2)
            .map(|w| (w[0]..w[1]).map(|f| 0.5 * self.cross(f).norm()).sum())
            .collect()
    }

    /// The enclosed volume of every mesh in cubic meters, summed in f64: positive when the
    /// triangles face outward (counterclockwise seen from outside), negative when inward.
    ///
    /// Signed as in trimesh; `Open3D` returns the absolute value. Self-intersections are not
    /// detected (`Open3D` checks them), so the volume of a self-intersecting mesh counts the
    /// overlap with its winding number.
    ///
    /// # Errors
    /// [`Error::Value`] when a mesh is not [watertight](TriangleMesh::is_watertight), naming
    /// the first such mesh.
    pub fn volume(&self) -> Result<Vec<f64>> {
        if let Some(b) = self.is_watertight().iter().position(|&w| !w) {
            return Err(Error::Value(format!(
                "mesh {b} is not watertight and consistently oriented, so it encloses no volume"
            )));
        }
        Ok(self
            .face_offsets
            .windows(2)
            .map(|w| {
                // Relative to a vertex of the mesh, so that a mesh far from the origin does
                // not lose digits to cancellation; the sum is the same for any reference.
                let Some(origin) = (w[0] < w[1]).then(|| self.corners(w[0])[0]) else {
                    return 0.0;
                };
                let six: f64 = (w[0]..w[1])
                    .map(|f| {
                        let [a, b, c] = self.corners(f).map(|v| v - origin);
                        a.dot(&b.cross(&c))
                    })
                    .sum();
                six / 6.0
            })
            .collect())
    }

    /// For every mesh, the number of triangles at each undirected edge, sorted by edge, and
    /// whether a directed edge occurs twice (two neighbors wound oppositely, or more than two
    /// triangles at the edge).
    fn edges(&self, b: usize) -> (Vec<usize>, bool) {
        let tris = &self.triangles.data[3 * self.face_offsets[b]..3 * self.face_offsets[b + 1]];
        let mut directed: Vec<(u32, u32)> = tris
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .collect();
        directed.sort_unstable();
        let repeated = directed.windows(2).any(|w| w[0] == w[1]);
        let mut undirected: Vec<_> = directed
            .iter()
            .map(|&(a, b)| (a.min(b), a.max(b)))
            .collect();
        undirected.sort_unstable();
        let counts = undirected.chunk_by(|a, b| a == b).map(<[_]>::len).collect();
        (counts, repeated)
    }

    /// Whether every edge of each mesh borders at most two triangles, and with
    /// `allow_boundary` false exactly two, as `Open3D`'s `IsEdgeManifold`.
    #[must_use]
    pub fn is_edge_manifold(&self, allow_boundary: bool) -> Vec<bool> {
        (0..self.batch_size())
            .map(|b| {
                let (counts, _) = self.edges(b);
                counts.iter().all(|&c| c == 2 || (allow_boundary && c == 1))
            })
            .collect()
    }

    /// Whether each mesh is closed and consistently oriented: every edge borders exactly two
    /// triangles that traverse it in opposite directions.
    ///
    /// This is what [`TriangleMesh::volume`] needs. trimesh's `is_watertight` does not check
    /// the orientation (that is its `is_winding_consistent`); `Open3D`'s `IsWatertight`
    /// checks the orientation only for the volume, and adds vertex-manifoldness and the
    /// absence of self-intersections. A mesh with a repeated index in a triangle is never
    /// watertight; a mesh without triangles is.
    #[must_use]
    pub fn is_watertight(&self) -> Vec<bool> {
        (0..self.batch_size())
            .map(|b| {
                let (counts, repeated) = self.edges(b);
                !repeated && counts.iter().all(|&c| c == 2)
            })
            .collect()
    }

    /// The mesh without vertices that repeat an earlier vertex of the same mesh at exactly
    /// the same position; triangles use the first one instead, and its attributes are kept,
    /// as in `Open3D`. `-0.0` equals `0.0`, and vertices with a NaN coordinate are never
    /// merged. Triangles that become degenerate are kept; see
    /// [`TriangleMesh::remove_degenerate_faces`].
    #[must_use]
    pub fn remove_duplicated_vertices(&self) -> Self {
        let p = self.vertices.positions().data.as_chunks::<3>().0;
        let mut first = vec![0_u32; p.len()];
        let mut keep = Vec::new();
        for w in self.vertices.offsets().windows(2) {
            let mut seen = HashMap::new();
            for (i, v) in (w[0]..w[1]).zip(&p[w[0]..w[1]]) {
                let i = index(i);
                first[i as usize] = if v.iter().any(|c| c.is_nan()) {
                    i
                } else {
                    // Adding 0.0 turns -0.0 into 0.0 and keeps every other value.
                    *seen.entry(v.map(|c| (c + 0.0).to_bits())).or_insert(i)
                };
                if first[i as usize] == i {
                    keep.push(i);
                }
            }
        }
        self.keep_vertices(&keep, &first)
    }

    /// The mesh without vertices that no triangle uses, in the same order.
    #[must_use]
    pub fn remove_unreferenced_vertices(&self) -> Self {
        let mut used = vec![false; self.vertices.len()];
        for &i in &self.triangles.data {
            used[i as usize] = true;
        }
        let keep: Vec<u32> = (0..used.len()).filter(|&i| used[i]).map(index).collect();
        let identity: Vec<u32> = (0..used.len()).map(index).collect();
        self.keep_vertices(&keep, &identity)
    }

    /// The mesh without triangles that repeat a vertex index, as in `Open3D`. Triangles of
    /// zero area with three distinct vertices are kept.
    #[must_use]
    pub fn remove_degenerate_faces(&self) -> Self {
        let keep: Vec<u32> = (0..self.num_faces())
            .filter(|&f| {
                let t = &self.triangles.data[3 * f..3 * f + 3];
                t[0] != t[1] && t[1] != t[2] && t[0] != t[2]
            })
            .map(index)
            .collect();
        Self {
            vertices: self.vertices.clone(),
            triangles: gather(&self.triangles, &keep),
            face_offsets: kept_offsets(&self.face_offsets, &keep),
            face_attributes: gather_attributes(&self.face_attributes, &keep),
        }
    }

    /// The mesh with the increasing vertices `keep`, where triangles use vertex `to[i]` in
    /// place of `i`; every `to[i]` must be kept.
    fn keep_vertices(&self, keep: &[u32], to: &[u32]) -> Self {
        let mut new = vec![0_u32; self.vertices.len()];
        for (n, &k) in keep.iter().enumerate() {
            new[k as usize] = index(n);
        }
        let v = &self.vertices;
        Self {
            vertices: PointCloud {
                positions: gather(&v.positions, keep),
                offsets: kept_offsets(&v.offsets, keep),
                attributes: gather_attributes(&v.attributes, keep),
            },
            triangles: Buffer {
                data: self
                    .triangles
                    .data
                    .iter()
                    .map(|&i| new[to[i as usize] as usize])
                    .collect(),
                shape: self.triangles.shape.clone(),
            },
            face_offsets: self.face_offsets.clone(),
            face_attributes: self.face_attributes.clone(),
        }
    }
}

/// The offsets of the increasing rows `keep` of the segments `offsets`.
fn kept_offsets(offsets: &[usize], keep: &[u32]) -> Vec<usize> {
    offsets
        .iter()
        .map(|&o| keep.partition_point(|&k| (k as usize) < o))
        .collect()
}

/// A vertex or face index, which fits u32 as [`TriangleMesh::batched`] checks.
fn index(i: usize) -> u32 {
    u32::try_from(i).unwrap_or(u32::MAX)
}

fn unit(v: Vector3<f64>) -> [f32; 3] {
    let n = v.norm();
    if n > 0.0 && n.is_finite() {
        (v / n).cast::<f32>().into()
    } else {
        [0.0; 3]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use nalgebra::{Translation3, UnitQuaternion};

    /// The cube `[0, side]³` with vertex `x + 2y + 4z` at the corner `(x, y, z) * side`, and
    /// 12 triangles facing outward.
    pub(crate) const CUBE: [u32; 36] = [
        0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6,
        1, 3, 5, 3, 7, 5,
    ];

    pub(crate) fn cube_positions(side: f32, shift: f32) -> Vec<f32> {
        (0..8_u8)
            .flat_map(|i| (0..3).map(move |k| f32::from((i >> k) & 1) * side + shift))
            .collect()
    }

    pub(crate) fn cube(side: f32) -> TriangleMesh {
        TriangleMesh::new(
            PointCloud::new(cube_positions(side, 0.0)).unwrap(),
            CUBE.into(),
        )
        .unwrap()
    }

    fn f32s(a: Option<&Attribute>) -> &[f32] {
        match a {
            Some(Attribute::F32(b)) => b.as_slice().unwrap(),
            other => panic!("{other:?}"),
        }
    }

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn construction_validates_triangles_and_offsets() {
        let two = PointCloud::batched(cube_positions(1.0, 0.0), vec![0, 4, 8]).unwrap();
        let m = TriangleMesh::batched(two.clone(), vec![0, 1, 2, 4, 5, 6], vec![0, 1, 2]).unwrap();
        assert_eq!((m.num_faces(), m.batch_size()), (2, 2));
        assert_eq!(m.triangles().shape(), &[2, 3]);
        let err = |r: Result<TriangleMesh>| r.unwrap_err();
        let pc = || PointCloud::new(cube_positions(1.0, 0.0)).unwrap();
        assert!(matches!(
            err(TriangleMesh::new(pc(), vec![0, 1])),
            Error::Shape(_)
        ));
        assert!(matches!(
            err(TriangleMesh::new(pc(), vec![0, 1, 8])),
            Error::Value(_)
        ));
        assert!(matches!(
            err(TriangleMesh::new(two.clone(), vec![])),
            Error::Offsets(_)
        ));
        // Triangle 1 belongs to mesh 0 but uses vertex 4 of mesh 1.
        let e = err(TriangleMesh::batched(
            two.clone(),
            vec![0, 1, 2, 1, 2, 4],
            vec![0, 2, 2],
        ));
        assert_eq!(
            e.to_string(),
            "invalid value: triangle 1 indexes vertex 4, outside the vertices 0..4 of mesh 0"
        );
        for offsets in [vec![1, 1, 2], vec![0, 2, 1], vec![0, 1, 1]] {
            assert!(matches!(
                err(TriangleMesh::batched(
                    two.clone(),
                    vec![0, 1, 2, 4, 5, 6],
                    offsets
                )),
                Error::Offsets(_)
            ));
        }
        let empty = TriangleMesh::new(PointCloud::new(vec![]).unwrap(), vec![]).unwrap();
        assert_eq!(empty.surface_area(), [0.0]);
        assert_eq!(empty.volume().unwrap(), [0.0]);
        assert_eq!(empty.is_watertight(), [true]);
        assert_eq!(
            empty.bounding_box(),
            [([f32::INFINITY; 3], [f32::NEG_INFINITY; 3])]
        );
    }

    #[test]
    fn face_attributes_need_one_row_per_triangle() {
        let mut m = cube(1.0);
        let labels = |n| Attribute::I32(Buffer::new(vec![1; n], vec![n]).unwrap());
        m.set_face_attribute(PointCloud::LABELS, labels(12))
            .unwrap();
        let e = m.set_face_attribute("part", labels(8)).unwrap_err();
        assert_eq!(
            e.to_string(),
            "invalid shape: attribute \"part\" has 8 rows for 12 faces"
        );
        let colors = Attribute::F32(Buffer::new(vec![0.0; 12], vec![12]).unwrap());
        assert!(matches!(
            m.set_face_attribute(PointCloud::COLORS, colors),
            Err(Error::Shape(_))
        ));
        assert!(matches!(
            m.set_vertex_attribute(PointCloud::LABELS, labels(12)),
            Err(Error::Shape(_))
        ));
        m.set_vertex_attribute(PointCloud::LABELS, labels(8))
            .unwrap();
        assert_eq!(
            m.face_attributes().map(|(k, _)| k).collect::<Vec<_>>(),
            ["labels"]
        );
    }

    #[test]
    fn cube_area_volume_and_closedness_are_exact() {
        let m = cube(2.0);
        assert_eq!(m.surface_area(), [24.0]);
        assert_eq!(m.volume().unwrap(), [8.0]);
        assert_eq!(m.is_watertight(), [true]);
        assert_eq!(m.is_edge_manifold(false), [true]);
        assert_eq!(m.bounding_box(), [([0.0; 3], [2.0; 3])]);

        // Far from the origin, where f32 still holds the corners exactly.
        let far_pos = cube_positions(2.0, 1e6);
        let far = TriangleMesh::new(PointCloud::new(far_pos).unwrap(), CUBE.into()).unwrap();
        assert_eq!(far.volume().unwrap(), [8.0]);
        assert_eq!(far.surface_area(), [24.0]);

        let flipped: Vec<u32> = CUBE.chunks(3).flat_map(|t| [t[0], t[2], t[1]]).collect();
        let inward = TriangleMesh::new(m.vertices().clone(), flipped).unwrap();
        assert_eq!(inward.volume().unwrap(), [-8.0]);

        let open = TriangleMesh::new(m.vertices().clone(), CUBE[3..].into()).unwrap();
        assert_eq!(open.is_watertight(), [false]);
        assert_eq!(open.is_edge_manifold(true), [true]);
        assert_eq!(open.is_edge_manifold(false), [false]);
        assert_eq!(open.surface_area(), [22.0]);
        assert!(matches!(open.volume(), Err(Error::Value(_))));

        // One triangle turned around: closed, but not consistently oriented.
        let mut mixed = CUBE;
        mixed.swap(1, 2);
        let mixed = TriangleMesh::new(m.vertices().clone(), mixed.into()).unwrap();
        assert_eq!(mixed.is_edge_manifold(false), [true]);
        assert_eq!(mixed.is_watertight(), [false]);

        // A third triangle on the edge 0-1.
        let fin = [CUBE.as_slice(), &[0, 1, 7]].concat();
        let fin = TriangleMesh::new(m.vertices().clone(), fin).unwrap();
        assert_eq!(fin.is_edge_manifold(true), [false]);
        assert_eq!(fin.is_watertight(), [false]);
    }

    #[test]
    fn tetrahedron_volume_and_area() {
        let pc = PointCloud::new(vec![0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.]).unwrap();
        let m = TriangleMesh::new(pc, vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]).unwrap();
        let v = m.volume().unwrap()[0];
        assert!((v - 1.0 / 6.0).abs() < 1e-15, "{v}");
        let a = m.surface_area()[0];
        assert!((a - (1.5 + 3_f64.sqrt() / 2.0)).abs() < 1e-15, "{a}");
    }

    #[test]
    fn batches_are_measured_per_mesh() {
        let mut pos = cube_positions(1.0, 0.0);
        pos.extend(cube_positions(2.0, 5.0));
        let pc = PointCloud::batched(pos, vec![0, 8, 8, 16]).unwrap();
        let tris: Vec<u32> = CUBE
            .iter()
            .copied()
            .chain(CUBE[3..].iter().map(|i| i + 8))
            .collect();
        let m = TriangleMesh::batched(pc, tris, vec![0, 12, 12, 23]).unwrap();
        assert_eq!(m.surface_area(), [6.0, 0.0, 22.0]);
        assert_eq!(m.is_watertight(), [true, true, false]);
        assert_eq!(m.is_edge_manifold(true), [true, true, true]);
        assert_eq!(
            m.volume().unwrap_err().to_string(),
            "invalid value: mesh 2 is not watertight and consistently oriented, so it encloses \
             no volume"
        );
        let inf = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        assert_eq!(
            m.bounding_box(),
            [([0.0; 3], [1.0; 3]), inf, ([5.0; 3], [7.0; 3])]
        );
    }

    #[test]
    fn normals_are_unit_area_weighted_and_zero_when_undefined() {
        // The cube plus an unused vertex 8 and a degenerate triangle on vertex 0.
        let mut pos = cube_positions(1.0, 0.0);
        pos.extend([9.0, 9.0, 9.0]);
        let tris = [CUBE.as_slice(), &[0, 0, 1]].concat();
        let mut m = TriangleMesh::new(PointCloud::new(pos).unwrap(), tris).unwrap();
        m.compute_face_normals();
        let faces = f32s(m.face_attribute(PointCloud::NORMALS));
        let axes = [
            [0., 0., -1.],
            [0., 0., 1.],
            [0., -1., 0.],
            [0., 1., 0.],
            [-1., 0., 0.],
            [1., 0., 0.],
        ];
        let want: Vec<f32> = axes
            .iter()
            .flat_map(|a| [*a, *a])
            .flatten()
            .chain([0.0; 3])
            .collect();
        assert_eq!(faces, want.as_slice());

        m.compute_vertex_normals();
        let n = f32s(m.vertices().attribute(PointCloud::NORMALS));
        let s = 1.0 / 3_f32.sqrt();
        assert!(close(&n[..3], &[-s, -s, -s], 1e-7), "{:?}", &n[..3]);
        // Vertex 1 has two triangles on each of -z and -y and one on +x.
        assert!(close(&n[3..6], &[1.0 / 3.0, -2.0 / 3.0, -2.0 / 3.0], 1e-7));
        assert_eq!(&n[24..], &[0.0; 3]);
        assert!(
            n[..24]
                .chunks(3)
                .all(|v| (v.iter().map(|c| c * c).sum::<f32>() - 1.0).abs() < 1e-6)
        );
    }

    #[test]
    fn transform_moves_vertices_and_rotates_face_normals() {
        let mut m = cube(1.0);
        m.compute_face_normals();
        m.compute_vertex_normals();
        let tf = Transform::from_parts(
            Translation3::new(1.0, 2.0, 3.0),
            UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f32::consts::FRAC_PI_2),
        );
        m.transform(&tf);
        let faces = f32s(m.face_attribute(PointCloud::NORMALS));
        // The +x face (triangle 10) now faces +y.
        assert!(close(&faces[30..33], &[0.0, 1.0, 0.0], 1e-7));
        let p = m.vertices().positions().as_slice().unwrap();
        assert!(close(&p[3..6], &[1.0, 3.0, 3.0], 1e-6));
        let v = m.volume().unwrap()[0];
        assert!((v - 1.0).abs() < 1e-6, "{v}");
    }

    #[test]
    fn duplicated_vertices_merge_within_each_mesh() {
        // A triangle soup of the cube, three vertices per triangle as STL stores it.
        let pos = cube_positions(1.0, 0.0);
        let soup: Vec<f32> = CUBE
            .iter()
            .flat_map(|&i| pos[3 * i as usize..3 * i as usize + 3].to_vec())
            .collect();
        let mut pc = PointCloud::new(soup).unwrap();
        let ids = Attribute::I32(Buffer::new((0..36).collect(), vec![36]).unwrap());
        pc.set_attribute("ids", ids).unwrap();
        let m = TriangleMesh::new(pc, (0..36).collect()).unwrap();
        assert_eq!(m.is_watertight(), [false]);
        let d = m.remove_duplicated_vertices();
        assert_eq!(d.vertices().len(), 8);
        assert_eq!(d.is_watertight(), [true]);
        assert_eq!(d.volume().unwrap(), [1.0]);
        // The first occurrence keeps its place and attributes: soup vertex 0 is corner 0,
        // 1 is corner 2, 2 is corner 1, 3 repeats corner 1, 4 repeats 2, 5 is corner 3.
        let Some(Attribute::I32(ids)) = d.vertices().attribute("ids") else {
            panic!()
        };
        assert_eq!(&ids.as_slice().unwrap()[..4], &[0, 1, 2, 5]);
        assert_eq!(&d.triangles().as_slice().unwrap()[..6], &[0, 1, 2, 2, 1, 3]);

        // -0.0 equals 0.0, NaN never merges, and equal vertices of different meshes stay.
        let nan = f32::NAN;
        let pos = vec![
            0.0, 0.0, 0.0, -0.0, 0.0, 0.0, nan, 0.0, 0.0, nan, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let pc = PointCloud::batched(pos, vec![0, 4, 5]).unwrap();
        let m = TriangleMesh::batched(pc, vec![0, 1, 2, 1, 2, 3], vec![0, 2, 2]).unwrap();
        let d = m.remove_duplicated_vertices();
        assert_eq!(d.vertices().offsets(), &[0, 3, 4]);
        assert_eq!(d.triangles().as_slice().unwrap(), &[0, 0, 1, 0, 1, 2]);
    }

    #[test]
    fn unreferenced_vertices_and_degenerate_faces_are_removed() {
        let pos: Vec<f32> = (0..18_u8).map(f32::from).collect();
        let pc = PointCloud::batched(pos, vec![0, 3, 6]).unwrap();
        // Mesh 0 skips vertex 1; mesh 1 has a degenerate triangle and skips vertex 3.
        let mut m =
            TriangleMesh::batched(pc, vec![0, 2, 2, 4, 5, 4, 4, 5, 4], vec![0, 1, 3]).unwrap();
        let labels = Attribute::I32(Buffer::new(vec![7, 8, 9], vec![3]).unwrap());
        m.set_face_attribute(PointCloud::LABELS, labels).unwrap();

        let u = m.remove_unreferenced_vertices();
        assert_eq!(u.vertices().offsets(), &[0, 2, 4]);
        assert_eq!(
            u.vertices().positions().as_slice().unwrap(),
            &[0., 1., 2., 6., 7., 8., 12., 13., 14., 15., 16., 17.]
        );
        assert_eq!(
            u.triangles().as_slice().unwrap(),
            &[0, 1, 1, 2, 3, 2, 2, 3, 2]
        );
        assert_eq!(u.face_offsets(), m.face_offsets());

        let d = m.remove_degenerate_faces();
        assert_eq!(d.num_faces(), 0);
        assert_eq!(d.face_offsets(), &[0, 0, 0]);
        let Some(Attribute::I32(l)) = d.face_attribute(PointCloud::LABELS) else {
            panic!()
        };
        assert_eq!(l.shape(), &[0]);
        assert_eq!(d.vertices(), m.vertices());
        let ok = TriangleMesh::batched(
            m.vertices().clone(),
            vec![0, 1, 2, 3, 4, 5, 5, 3, 3],
            vec![0, 1, 3],
        )
        .unwrap();
        let d = ok.remove_degenerate_faces();
        assert_eq!(d.face_offsets(), &[0, 1, 2]);
        assert_eq!(d.triangles().as_slice().unwrap(), &[0, 1, 2, 3, 4, 5]);
    }
}
