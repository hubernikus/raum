# raum

Robust Algorithms for Understanding and Modelling of 3D space.

A Rust library with Python bindings for point clouds, meshes, registration, segmentation, surface reconstruction and collision and distance queries.

## Status

Early development, not yet usable.
The `core` module (columnar point clouds, batches, rigid transforms) exists; everything else is planned.

## Build

`./dev.sh make ci` lints and tests the Rust crate and the Python package in the dev container (needs Docker).

`make hooks` (on the host) enables a pre-push hook that runs the same gate on every pushed commit.
Skip it with `git push --no-verify` or `RAUM_SKIP_PRE_PUSH=1 git push`.

## License

Licensed under either of
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
