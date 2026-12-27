//! Particle species classifier used by reaction-product code to encode
//! "this reaction emits a Neutron / Photon". Extracted out of yamc's
//! runtime `Particle` struct so reaction data can stand on its own
//! without dragging in transport state.
//!
//! `Particle` (the runtime state) lives in yamc and re-imports this
//! enum so existing call sites keep resolving against
//! `yamc::particle::ParticleType`.

use serde::{Deserialize, Serialize};

/// Particle types for transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ParticleType {
    #[serde(rename = "neutron")]
    #[default]
    Neutron,
    #[serde(rename = "photon")]
    Photon,
}

impl ParticleType {
    /// The name this particle goes by everywhere a user sees one.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Neutron => "neutron",
            Self::Photon => "photon",
        }
    }
}

impl std::fmt::Display for ParticleType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ParticleType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "neutron" => Ok(Self::Neutron),
            "photon" => Ok(Self::Photon),
            other => Err(format!(
                "particle must be 'neutron' or 'photon' (got {other:?})"
            )),
        }
    }
}
