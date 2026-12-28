use serde::{Deserialize, Serialize};

use crate::cell::GeoCell;

/// Lightweight CSG geometry for visualization -- serializable, no nuclear data deps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CsgGeometry {
    pub cells: Vec<GeoCell>,
}
