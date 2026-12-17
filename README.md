# raum

Robust Algorithms for Understanding and Modelling of 3D space.

A Rust library with Python bindings for point clouds, meshes, registration, segmentation, surface reconstruction and collision and distance queries.

## Status

Early development: usable, but the API may still change before 1.0.
These modules exist; everything else is planned.

- `core`: columnar point clouds, batches, rigid transforms.
- `mesh`: columnar triangle meshes with vertex and face attributes, normals, area, volume, closedness checks and cleanup.
- `io`: PLY, PCD, LAS and LAZ reading and writing; E57 reading; meshes as PLY, STL and OBJ.
- `spatial`: kd-tree search.
- `features`: normals, curvature, covariances, normal orientation.
- `filter`: voxel downsampling, outlier removal, cropping.
- `registration`: point-to-point, point-to-plane, GICP and VGICP ICP with robust kernels.
- `cluster`: DBSCAN, HDBSCAN, OPTICS, k-means, Gaussian mixtures and mean shift, matching scikit-learn.

## Python

```python
import numpy as np
import raum

pts = np.random.default_rng(0).random((1000, 3), dtype=np.float32)
cloud = raum.PointCloud(pts, normals=np.tile([0.0, 0.0, 1.0], (1000, 1)))
cloud.set_attribute("intensity", np.ones(1000))
cloud.transform(np.eye(4))

idx, d2 = raum.KdTree(cloud).knn(pts[:10], k=8)  # int64 [10, 8], float32 [10, 8]

batch = raum.PointCloud.from_clouds([cloud, cloud])  # batch.offsets == [0, 1000, 2000]

cloud.estimate_normals(knn=16)  # or radius=0.05, or both; also sets cloud.attribute("curvature")
cloud.orient_normals_towards_camera_location([0.0, 0.0, 2.0])  # [B, 3] for one per cloud of a batch
cloud.estimate_covariances(knn=20, plane_epsilon=1e-3)  # regularised for generalized ICP

from raum.registration import icp, preprocess_points

# Downsampled, with normals and covariances; method also point_to_point, point_to_plane, vgicp.
src, tgt = preprocess_points(pts, 0.05), preprocess_points(pts + 0.01, 0.05)
result = icp(src, tgt, max_correspondence_distance=0.1, method="gicp")
tf = result.transformation  # float64 [4, 4], maps the source onto the target

mesh = raum.io.read_mesh("part.stl")  # .ply, .stl, .obj; STL keeps 3 vertices per triangle
mesh = mesh.remove_duplicated_vertices()
mesh.compute_vertex_normals()
area, volume = mesh.surface_area(), mesh.volume()  # float64 [B], volume needs is_watertight()
```

Feature methods change the cloud in place, as in Open3D, and hold it exclusively while they run without the GIL.
Their names follow Open3D, with `orient_normals_to_align_with_direction` and `orient_normals_consistent_tangent_plane` too; the latter orients parts that no kNN edge joins independently, unlike Open3D.
Points with too few neighbours or a non-finite coordinate get the normal `[0, 0, 0]`, the curvature NaN and the identity covariance.

Array arguments take numpy arrays, anything `numpy.asarray` accepts, and CPU tensors with `__dlpack__` (torch, jax).
They are copied, so a cloud never aliases your arrays.
Results are numpy arrays that own memory allocated by raum; `torch.from_dlpack(idx)` shares it without a copy.
Getters such as `cloud.positions` return independent copies.
KdTree results and `offsets` are handed to numpy without a copy and are owned by Python; cloud data (positions, attributes) is always returned as a copy, because torch ignores read-only flags.
Bool arrays and dtypes numpy cannot import through DLPack (such as bfloat16) raise `TypeError`; finite values that overflow float32 raise `ValueError`, while inf and NaN pass through and mark invalid points.

## Build

`./dev.sh make ci` lints and tests the Rust crate and the Python package in the dev container (needs Docker).

`./dev.sh make bench` times raum against Open3D, small_gicp and scipy; see [python/benchmarks](python/benchmarks/README.md).

`make hooks` (on the host) enables a pre-push hook that runs the same gate on every pushed commit.
Skip it with `git push --no-verify` or `RAUM_SKIP_PRE_PUSH=1 git push`.

## License

Licensed under either of
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
