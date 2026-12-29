//! Cross-cutting GPU primitives shared by neutron and photon transport.
//!
//! Split into always-compiled host data types (`rng`, `particle`,
//! `tallies` -- pure CPU, no cubecl) and the cubecl `#[cube]` helpers
//! (`polyfills`, `poly_solve`, `pcg32`, plus the `geometry`, and `sampling`
//! groups) which are gated out on macOS along with the rest
//! of the GPU path.

pub mod dispatch_slices;
pub mod particle;
pub mod rng;
pub mod tallies;

#[cfg(not(target_os = "macos"))]
pub mod launch;
#[cfg(not(target_os = "macos"))]
pub mod lost_particles;
#[cfg(not(target_os = "macos"))]
pub(crate) mod mesh_scoring;
#[cfg(not(target_os = "macos"))]
pub mod particle_bank;
#[cfg(not(target_os = "macos"))]
pub mod pcg32;
#[cfg(not(target_os = "macos"))]
pub mod poly_solve;
#[cfg(not(target_os = "macos"))]
pub mod polyfills;
#[cfg(not(target_os = "macos"))]
pub(crate) mod resume;
#[cfg(not(target_os = "macos"))]
pub mod scoring;
#[cfg(not(target_os = "macos"))]
pub mod sum_sq;
#[cfg(not(target_os = "macos"))]
pub mod urr;
#[cfg(not(target_os = "macos"))]
pub(crate) mod walk;
#[cfg(not(target_os = "macos"))]
pub(crate) mod weight_windows;

#[cfg(not(target_os = "macos"))]
pub mod geometry;
#[cfg(all(test, not(target_os = "macos")))]
mod probes;
#[cfg(not(target_os = "macos"))]
pub mod sampling;
