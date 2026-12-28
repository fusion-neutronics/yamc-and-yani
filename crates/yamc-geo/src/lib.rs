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
