//! Core Monte Carlo particle transport: geometry and cells, the transport
//! kernel, materials/source wiring, and the `Model` simulation driver.
pub mod coupled_xs;
pub mod data_uncertainty;
pub mod forward_importance;
pub mod geo;
pub mod geometry;
pub mod model;
pub mod mpi_context;
pub mod options;
pub mod overlap_check;
pub mod r2s;
pub mod shutdown_dose;
pub mod shutdown_dose_windows;
pub mod stochastic_volume;
pub mod surface_source;
pub mod track;
mod transport;
pub mod util;
pub mod variance_reduction;
pub mod ww_diagnose;
pub mod ww_maps;

// `Model::transmute`: the transport-coupled driver over `yani-transmute`.
// Nothing but an inherent impl, so the module itself stays private.
mod transmute;
pub use transmute::StepTallies;

pub use geo::*;
pub use geometry::backend::*;
pub use geometry::cell::*;
#[cfg(feature = "mesh")]
pub use geometry::mesh::MeshGeometry;
pub use geometry::*;

#[cfg(feature = "wasm")]
pub mod wasm {
    pub mod fetch_plan;
    // The fetcher itself calls the browser's `fetch`, which only exists on
    // wasm32. The plan it executes is the cfg-free module above, so the native
    // `--features wasm` build still compiles and tests everything with
    // arithmetic in it.
    #[cfg(target_arch = "wasm32")]
    pub mod fetch_wasm;
    pub mod simulation_wasm;
}

#[cfg(feature = "gpu")]
pub mod gpu;

pub use transport::debug as transport_debug;
pub use util::interpolate_linear;

#[cfg(feature = "wasm")]
use wasm_bindgen::prelude::*;

#[cfg(feature = "wasm")]
#[wasm_bindgen(start)]
pub fn wasm_start() {
    console_error_panic_hook::set_once();
}
