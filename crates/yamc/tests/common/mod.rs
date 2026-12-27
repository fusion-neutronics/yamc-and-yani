//! Shared test helpers for the integration tests.
//!
//! Anything used from more than one integration-test file belongs here.
//! Bench code under `benches/` cannot share this module (separate
//! compilation unit), so the same builders are duplicated there.

// A test binary of its own uses only some of these.
#![allow(dead_code)]

pub mod cell_geometries;
#[cfg(all(feature = "gpu", not(target_os = "macos")))]
pub mod gpu;
#[cfg(all(feature = "gpu", not(target_os = "macos")))]
pub mod gpu_twin;
#[cfg(feature = "mpi")]
pub mod mpi;
#[cfg(all(feature = "gpu", not(target_os = "macos")))]
pub mod relaunch;
pub mod replicas;
pub mod setup;
pub mod transmutation;
