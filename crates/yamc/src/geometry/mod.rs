//! Geometry: CSG `Geometry`/`Cell`, the CSG↔mesh backend, mesh geometry,
//! CSG↔yamc-geo conversion, and the cell-neighbour acceleration lists.

pub mod backend;
pub mod body;
pub mod cell;
pub mod conversion;
pub mod csg;
pub mod flux;
#[cfg(feature = "mesh")]
pub mod mesh;
pub mod neighbor_lists;
pub mod periodic;

// Preserve the historical `crate::geometry::Geometry` path.
pub use csg::*;
