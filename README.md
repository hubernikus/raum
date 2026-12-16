# raum

Robust Algorithms for Understanding and Modelling of 3D space.

A Rust library with Python bindings for point clouds, meshes, registration, segmentation, surface reconstruction and collision and distance queries.

## Status

Early development, not yet usable.
The `core` module (columnar point clouds, batches, rigid transforms) exists; everything else is planned.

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
```

Array arguments take numpy arrays, anything `numpy.asarray` accepts, and CPU tensors with `__dlpack__` (torch, jax).
They are copied, so a cloud never aliases your arrays.
Results are numpy arrays that own memory allocated by raum; `torch.from_dlpack(idx)` shares it without a copy.
Getters such as `cloud.positions` return independent copies.

## Build

`./dev.sh make ci` lints and tests the Rust crate and the Python package in the dev container (needs Docker).

`make hooks` (on the host) enables a pre-push hook that runs the same gate on every pushed commit.
Skip it with `git push --no-verify` or `RAUM_SKIP_PRE_PUSH=1 git push`.

## License

Licensed under either of
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
