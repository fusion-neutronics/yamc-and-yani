use serde::{Deserialize, Serialize};

/// A single mesh volume with pre-expanded triangle vertex coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoMeshVolume {
    pub cell_id: i32,
    pub material_id: i32,
    pub material_name: Option<String>,
    /// Pre-expanded triangle vertex coordinates: each entry is `[[x0,y0,z0],[x1,y1,z1],[x2,y2,z2]]`
    pub triangles: Vec<[[f64; 3]; 3]>,
    /// Where volumes overlap, a point belongs to the highest rank (the
    /// overlaps recorded for a mesh made without imprinting); 0 otherwise.
    #[serde(default)]
    pub rank: u32,
}

/// Lightweight mesh geometry for visualization -- serializable, no BVH: the
/// browser's yamt engine builds its own from this.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoMesh {
    pub volumes: Vec<GeoMeshVolume>,
}
