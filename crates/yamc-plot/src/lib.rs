//! The slice plots of yamc: the interactive HTML viewers of a geometry and of a
//! mesh tally, and the PNG of a geometry.
//!
//! Python's `plot()` methods and the page `model.to_html()` writes (through
//! `yamc::wasm::WasmSimulation`) share it, so it knows neither pyo3 nor wasm.

mod colors;
mod font5x7;
mod geometry;
mod mesh_engine;
mod png;
mod surfaces;
mod tally_html;
mod tally_plot;
mod viewer_html;

pub use geometry::PlotGeometry;
pub use mesh_engine::MeshEngine;
pub use png::{axis_unit_scale, render_png};
pub use surfaces::{browser_can_sample, build_surface_table};
pub use tally_html::{build_interactive_tally_html, InteractiveTallyParams, MeshMeta, ValueSlices};
pub use tally_plot::{SliceBins, TallyPlot, TallyPlotOptions};
pub use viewer_html::{
    build_interactive_html, ContourParams, InteractiveViewParams, PresampledGrid, SourceParams,
};
