//! The multi-cell photon transport kernel and the code that launches it.

mod host;
mod kernel;

pub use host::run_multi_cell_photon_transport;
pub use kernel::*;
