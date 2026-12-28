use serde::{Deserialize, Serialize};

use crate::region::Region;

/// Lightweight cell for geometry visualization -- no nuclear data dependencies.
///
/// This is the serializable counterpart of yamc's transport-ready `Cell`
/// (which carries `Arc<Material>`). A `GeoCell` only stores IDs and names.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoCell {
    /// Cell ID (-1 if unset)
    pub cell_id: i32,
    /// Material ID (-1 for void)
    pub material_id: i32,
    /// Optional cell name
    pub name: Option<String>,
    /// Optional material name
    pub material_name: Option<String>,
    /// Region defining the cell boundary
    pub region: Region,
}
