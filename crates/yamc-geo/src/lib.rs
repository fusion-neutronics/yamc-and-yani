//! Shared geometry layer: cells, the geometry container, BVH acceleration,
//! bounding boxes, sampling grids, and the serializable forms plots embed.
pub mod birth;
pub mod bounding_box;
pub mod bvh;
pub mod cell;
pub mod geometry;
pub mod grid;
pub mod mesh;
pub mod region;
pub mod surface;

pub use bounding_box::BoundingBox;
pub use bvh::{Bvh, BvhNode};
pub use cell::GeoCell;
pub use geometry::CsgGeometry;
pub use grid::{Basis, Resolution, SliceGrid, VoxelGrid};
pub use mesh::{GeoMesh, GeoMeshVolume};
pub use region::{FlatRegion, HalfspaceType, Region, RegionExpr};
pub use surface::{
    quartic_real_roots, BoundaryType, ConeSheet, ConicalFrustum, Halfspace, Surface, SurfaceKind,
};

/// The length units plots and VTK-HDF files can be in, with the factor from cm.
const LENGTH_UNITS: [(&str, f64); 4] = [("mm", 10.0), ("cm", 1.0), ("m", 0.01), ("km", 1e-5)];

/// The factor from cm to `unit`, the value given for the argument `name`.
/// Refuses a unit it does not know rather than labelling cm values with it.
pub fn length_unit_scale(name: &str, unit: &str) -> Result<f64, String> {
    LENGTH_UNITS
        .iter()
        .find(|(known, _)| *known == unit)
        .map(|(_, scale)| *scale)
        .ok_or_else(|| format!("{name} must be one of 'mm', 'cm', 'm' or 'km', got {unit:?}"))
}
