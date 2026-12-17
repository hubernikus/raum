//! raum: Robust Algorithms for Understanding and Modelling of 3D space.

pub mod cluster;
pub mod core;
pub mod features;
pub mod filter;
pub mod io;
pub mod mesh;
pub mod registration;
pub mod segment;
pub mod spatial;

pub use crate::core::{
    Attribute, Buffer, Device, Error, PointCloud, Result, Transform, compose, transform_from_matrix,
};
pub use crate::mesh::TriangleMesh;
/// The linear algebra crate of [`Transform`], re-exported so callers use the same version.
pub use nalgebra;
