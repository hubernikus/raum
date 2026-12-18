// Derived from rucoal 0.1.2 (BSD-3-Clause), https://github.com/hubernikus/rucoal crates/rucoal/src/narrowphase/{mod,narrowphase_defaults}.rs,
// a port of coal 3.0.3 (BSD-3-Clause), https://github.com/coal-library/coal include/coal/narrowphase/narrowphase_defaults.h.
// Copyright (c) 2026, the rucoal authors.
// Copyright (c) 2008-2014, Willow Garage, Inc.; 2014-2016, Open Source Robotics Foundation; 2014-2023, CNRS; 2016-2020, Toyota Research Institute; 2018-2025, INRIA.

//! Distance and penetration between two shapes: closed forms, support functions, Minkowski
//! difference, GJK and EPA.

pub(crate) mod distance;
pub(crate) mod gjk;
pub(crate) mod gjk_solver;
pub(crate) mod intersect;
pub(crate) mod minkowski_difference;
pub(crate) mod support_functions;

/// Default maximum number of GJK iterations.
pub(crate) const GJK_DEFAULT_MAX_ITERATIONS: usize = 128;
/// Default GJK tolerance.
pub(crate) const GJK_DEFAULT_TOLERANCE: f64 = 1e-6;
/// Default maximum number of EPA iterations.
pub(crate) const EPA_DEFAULT_MAX_ITERATIONS: usize = 64;
/// Default EPA tolerance.
pub(crate) const EPA_DEFAULT_TOLERANCE: f64 = 1e-6;
