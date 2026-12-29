use crate::model::TransportSettings;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use yamc_particle::particle::ParticleType;

/// The source history a particle was lost in, and the run it was part of:
/// what replaying it needs beside the model.
#[derive(Debug, Clone)]
pub struct LostHistory {
    /// Its index in the whole run, counted from 0.
    pub index: u64,
    pub settings: Arc<TransportSettings>,
}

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
    /// The history it was lost in, for [`Model::track_lost_particle`](crate::model::Model::track_lost_particle).
    /// `None` when its history cannot be replayed: it was lost on the GPU, or
    /// in a run of a shutdown dose schedule's or activated regions' photons.
    pub history: Option<LostHistory>,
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
        let track = if self.history.is_some() {
            "
  To see its path from birth, find it in model.lost_particles:
    lost.track().to_vtkhdf(\"lost_particle.vtkhdf\")"
        } else {
            ""
        };
        format!(
            "{kind} lost at ({x:?}, {y:?}, {z:?}) cm
  Last cell:       {cell}
  Surface crossed: {surface}
  To replay this particle:
    source = yamc.{source}(
        position=({x:?}, {y:?}, {z:?}),
        energy={energy:?},
        direction=yamc.sources.Monodirectional(({u:?}, {v:?}, {w:?})),
    ){track}"
        )
    }
}

/// The particles a run lost (thread-safe).
pub(crate) struct LostParticles {
    count: AtomicUsize,
    collected: Mutex<Vec<LostParticle>>,
    /// The most a run may lose; one more stops it at the end of its chunk.
    max: usize,
    /// Print the first one.
    print: bool,
}

impl LostParticles {
    pub(crate) fn new(max: usize) -> Self {
        Self {
            count: AtomicUsize::new(0),
            collected: Mutex::default(),
            max,
            print: true,
        }
    }

    /// Keeps every particle a replayed history loses, and prints none: the
    /// run did.
    pub(crate) fn of_replay() -> Self {
        Self {
            print: false,
            ..Self::new(usize::MAX)
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.count.load(Relaxed)
    }

    pub(crate) fn too_many(&self) -> bool {
        self.count() > self.max
    }

    /// Count a lost particle and keep it, up to the one that stops the run.
    pub(crate) fn record(&self, lost: LostParticle) {
        let count = self.count.fetch_add(1, Relaxed) + 1;
        if count == 1 && self.print {
            yamc_nuclide::output::warn(lost.diagnostic());
        }
        if count <= self.max.saturating_add(1) {
            self.collected
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(lost);
        }
    }

    pub(crate) fn into_collected(self) -> Vec<LostParticle> {
        self.collected
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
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
            history: None,
        };
        let text = lost.diagnostic();
        assert!(!text.contains(".track()"), "{text}");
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
        lost.history = Some(LostHistory {
            index: 0,
            settings: Default::default(),
        });
        let text = lost.diagnostic();
        assert!(text.contains("Last cell:       unknown"));
        assert!(text.contains("Surface crossed: unknown"));
        assert!(text.contains("lost.track()"));
    }
}
