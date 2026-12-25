use yamc_particle::particle::ParticleType;

/// Information about a particle that was lost during transport.
///
/// A particle is "lost" when it crosses a surface but the new position
/// is not contained in any cell, which indicates a gap in the geometry
/// (CSG regions don't fully cover the space), or when it is inside a
/// cell that has no surface ahead of it, which usually means the outer
/// cell is unbounded and no vacuum boundary closes the geometry.
#[derive(Debug, Clone)]
pub struct LostParticle {
    /// Type of the lost particle (Neutron or Photon)
    pub particle_type: ParticleType,
    /// Position where the particle was lost [x, y, z] in cm
    pub position: [f64; 3],
    /// Direction the particle was traveling [u, v, w]
    pub direction: [f64; 3],
    /// Energy of the particle in eV
    pub energy: f64,
    /// Index of the last cell the particle was in (before crossing, or
    /// the cell it is in when no surface lay ahead)
    pub last_cell_index: Option<usize>,
    /// Cell ID of the last cell (user-facing ID)
    pub last_cell_id: Option<u32>,
    /// Name of the last cell
    pub last_cell_name: Option<String>,
    /// Surface ID of the surface that was crossed
    pub surface_id: Option<usize>,
}

impl LostParticle {
    /// What happened to this particle, with the source that replays it.
    pub fn diagnostic(&self) -> String {
        let (kind, source) = match self.particle_type {
            ParticleType::Neutron => ("Neutron", "NeutronSource"),
            ParticleType::Photon => ("Photon", "PhotonSource"),
        };
        let cell = match (&self.last_cell_name, self.last_cell_id) {
            (Some(name), Some(id)) => format!("\"{name}\" (ID: {id})"),
            (None, Some(id)) => format!("ID: {id}"),
            (Some(name), None) => format!("\"{name}\""),
            (None, None) => "unknown".to_string(),
        };
        let surface = match self.surface_id {
            Some(id) => format!("ID: {id}"),
            None => "unknown".to_string(),
        };
        // `{:?}` prints the shortest digits that read back as the same number.
        let [x, y, z] = self.position;
        let [u, v, w] = self.direction;
        let energy = self.energy;
        format!(
            "{kind} lost at ({x:?}, {y:?}, {z:?}) cm
  Last cell:       {cell}
  Surface crossed: {surface}
  To replay this particle:
    source = yamc.{source}(
        position=({x:?}, {y:?}, {z:?}),
        energy={energy:?},
        direction=yamc.sources.Monodirectional(({u:?}, {v:?}, {w:?})),
    )"
        )
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_names_the_cell_and_replays_every_digit() {
        let mut lost = LostParticle {
            particle_type: ParticleType::Photon,
            position: [0.1 + 0.2, 0.0, -5.0],
            direction: [0.0, 0.0, -1.0],
            energy: 1234567.891234,
            last_cell_index: Some(0),
            last_cell_id: Some(3),
            last_cell_name: Some("moderator".to_string()),
            surface_id: Some(10),
        };
        let text = lost.diagnostic();
        for expected in [
            "\"moderator\" (ID: 3)",
            "Surface crossed: ID: 10",
            "yamc.PhotonSource(",
            "position=(0.30000000000000004, 0.0, -5.0)",
            "energy=1234567.891234,",
        ] {
            assert!(text.contains(expected), "no {expected:?} in {text}");
        }

        lost.last_cell_name = None;
        assert!(lost.diagnostic().contains("Last cell:       ID: 3"));
        lost.last_cell_id = None;
        lost.surface_id = None;
        let text = lost.diagnostic();
        assert!(text.contains("Last cell:       unknown"));
        assert!(text.contains("Surface crossed: unknown"));
    }
}
