//! Simulation runtime: the model, data config, results, and tracking.

use pyo3::prelude::*;

mod model;
mod results;
mod shutdown_dose;
mod surface_source;
mod track;
mod transmutation;

/// A particle count as an argument: a whole number of at least one, however
/// written (`1e6` as well as `1_000_000`), or `None`.
fn particle_count(value: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if value.is_none() {
        return Ok(None);
    }
    yani_python::args::whole_number(value, "total_particles", 1).map(Some)
}

pub use model::*;
pub use results::*;
pub use shutdown_dose::*;
pub use surface_source::*;
pub use track::*;
pub use transmutation::*;
