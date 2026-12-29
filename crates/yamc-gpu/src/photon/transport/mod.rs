//! The multi-cell photon transport kernel and the code that launches it.

mod collision;
mod cross_sections;
mod host;
mod kernel;
mod scoring;
mod tables;

pub use host::run_multi_cell_photon_transport;
pub use kernel::*;
