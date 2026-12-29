//! VTK-HDF files for ParaView, one writer per thing yamc can show there.
//!
//! - [`write_blocks`]: a voxelized geometry, cell or region, a cloud of
//!   sampled source points, or a geometry and its source together.
//! - [`write_tally`] and [`write_tally_result`]: a mesh tally.
//! - [`write_weight_windows`]: the windows, and what they did in a run.
//! - [`write_mesh_geometry`] and [`write_tally_mesh`]: triangles and tets.
//! - [`write_tracks`]: one polyline per particle.
//!
//! Positions are written in the length unit asked for, which the file records
//! as a `length_units` attribute. Data arrays do not change with it.

mod blocks;
mod file;
mod layout;
mod mesh;
mod tally;
mod tracks;
mod weight_windows;

pub use blocks::{write_blocks, Block};
pub use file::{Error, Result};
pub use mesh::{write_mesh_geometry, write_tally_mesh};
pub use tally::{write_tally, write_tally_result, ScoreKey, TallyArrays};
pub use tracks::write_tracks;
pub use weight_windows::write_weight_windows;

#[cfg(test)]
mod tests;
