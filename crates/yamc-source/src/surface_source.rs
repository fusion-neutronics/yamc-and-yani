//! Particles a run saved as they crossed a surface, replayed as the source of
//! another run.
//!
//! The recording run stops each particle at its first crossing and saves it,
//! so what the two runs score adds up to what one run of the whole problem
//! scores, with nothing counted twice. The particles stay grouped by the
//! source history that made them: a replay starts all of a history's particles
//! as one history of its own. Particles one history sent through the surface
//! are correlated, and counting them as one keeps the replay's error bars
//! those of the first run's independent histories.

use serde::{Deserialize, Serialize};
use yamc_particle::{Particle, ParticleType};

/// A particle as it crossed a recorded surface, just beyond it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RecordedParticle {
    pub particle_type: ParticleType,
    pub position: [f64; 3],
    pub direction: [f64; 3],
    pub energy: f64,
    pub weight: f64,
    /// The unresolved-resonance band the particle holds at its energy, `None`
    /// when it holds none: it flies on in the same band.
    pub band: Option<f64>,
}

impl RecordedParticle {
    /// What a replay needs of `particle`.
    pub fn of(particle: &Particle) -> Self {
        let band = (particle.urr_energy == particle.energy)
            .then(|| yamc_particle::particle::urr_to_option(particle.urr_random))
            .flatten();
        Self {
            particle_type: particle.particle_type,
            position: particle.position,
            direction: particle.direction,
            energy: particle.energy,
            weight: particle.weight,
            band,
        }
    }

    /// The particle to transport.
    pub fn particle(&self) -> Particle {
        let mut p = Particle::new(self.position, self.direction, self.energy);
        p.particle_type = self.particle_type;
        p.weight = self.weight;
        if let Some(band) = self.band {
            p.urr_random = band;
            p.urr_energy = self.energy;
        }
        p
    }

    fn check(&self) -> Result<(), String> {
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        let norm = self.direction.iter().map(|u| u * u).sum::<f64>();
        if !finite(&self.position) {
            return Err(format!("position {:?} is not finite", self.position));
        }
        if norm.is_nan() || (norm - 1.0).abs() > 1e-6 {
            return Err(format!(
                "direction {:?} is not a unit vector",
                self.direction
            ));
        }
        if !(self.energy > 0.0 && self.energy.is_finite()) {
            return Err(format!("energy {} is not positive and finite", self.energy));
        }
        if !(self.weight > 0.0 && self.weight.is_finite()) {
            return Err(format!("weight {} is not positive and finite", self.weight));
        }
        Ok(())
    }
}

/// The particles that crossed a surface, by the source history they came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceSource {
    /// Every particle, in the order of the histories that made them.
    particles: Vec<RecordedParticle>,
    /// The histories that sent any, in increasing order.
    histories: Vec<u64>,
    /// Where each of `histories` starts in `particles`, and the end.
    starts: Vec<usize>,
    /// Source histories the recording run transported.
    source_particles: u64,
    /// How many times a replayed history starts each of its particles.
    replays: u32,
}

impl SurfaceSource {
    /// The source of `particles`, each with the history (of
    /// `source_particles`) it came from. The order of a history's own
    /// particles is kept.
    pub fn new(
        mut particles: Vec<(u64, RecordedParticle)>,
        source_particles: u64,
    ) -> Result<Self, String> {
        particles.sort_by_key(|(history, _)| *history);
        if let Some((history, _)) = particles.last()
            && *history >= source_particles
        {
            return Err(format!(
                "a recorded particle comes from history {history}, but the recording run \
                 had {source_particles}"
            ));
        }
        let (mut histories, mut starts) = (Vec::new(), Vec::new());
        for (i, (history, particle)) in particles.iter().enumerate() {
            particle
                .check()
                .map_err(|e| format!("recorded particle {i}: {e}"))?;
            if histories.last() != Some(history) {
                histories.push(*history);
                starts.push(i);
            }
        }
        starts.push(particles.len());
        Ok(Self {
            particles: particles.into_iter().map(|(_, p)| p).collect(),
            histories,
            starts,
            source_particles,
            replays: 1,
        })
    }

    /// This source starting each particle `replays` times, on random numbers
    /// of its own and with that share of its weight, within the one history.
    pub fn with_replays(mut self, replays: u32) -> Result<Self, String> {
        if replays == 0 {
            return Err("replays must be at least 1".to_string());
        }
        self.replays = replays;
        Ok(self)
    }

    /// This source turned by `rotation` (its rows) about the origin, then
    /// moved by `translation`.
    pub fn moved(mut self, rotation: [[f64; 3]; 3], translation: [f64; 3]) -> Result<Self, String> {
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        for i in 0..3 {
            for j in 0..3 {
                let expected = f64::from(u8::from(i == j));
                let off = dot(rotation[i], rotation[j]) - expected;
                if off.is_nan() || off.abs() > 1e-9 {
                    return Err(
                        "rotation must be a rotation matrix: rows of unit length at \
                                right angles"
                            .to_string(),
                    );
                }
            }
        }
        if !translation.iter().all(|t| t.is_finite()) {
            return Err(format!("translation {translation:?} is not finite"));
        }
        for p in &mut self.particles {
            let turned = rotation.map(|row| dot(row, p.position));
            p.position = [0, 1, 2].map(|i| turned[i] + translation[i]);
            p.direction = rotation.map(|row| dot(row, p.direction));
        }
        Ok(self)
    }

    /// The particles source history `history` sent through the surface; none
    /// for most histories of a deep problem.
    pub fn history(&self, history: u64) -> &[RecordedParticle] {
        match self.histories.binary_search(&history) {
            Ok(i) => &self.particles[self.starts[i]..self.starts[i + 1]],
            Err(_) => &[],
        }
    }

    /// Every particle with the history it came from, in order.
    pub fn iter(&self) -> impl Iterator<Item = (u64, &RecordedParticle)> {
        self.histories.iter().enumerate().flat_map(|(i, &history)| {
            self.particles[self.starts[i]..self.starts[i + 1]]
                .iter()
                .map(move |p| (history, p))
        })
    }

    pub fn particles(&self) -> &[RecordedParticle] {
        &self.particles
    }

    /// Histories of the recording run that sent a particle through.
    pub fn contributing_histories(&self) -> usize {
        self.histories.len()
    }

    pub fn source_particles(&self) -> u64 {
        self.source_particles
    }

    pub fn replays(&self) -> u32 {
        self.replays
    }

    /// Whether any particle is of `particle_type`.
    pub fn emits(&self, particle_type: ParticleType) -> bool {
        self.particles
            .iter()
            .any(|p| p.particle_type == particle_type)
    }

    /// Weight crossed per source particle of the recording run.
    pub fn weight_per_source_particle(&self) -> f64 {
        self.particles.iter().map(|p| p.weight).sum::<f64>() / self.source_particles as f64
    }

    /// One particle picked evenly, at its recorded weight: what the checks on
    /// a source and the generation of windows look at.
    ///
    /// # Panics
    /// If the source holds no particle, which a run refuses up front.
    pub fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> Particle {
        use rand::RngExt;
        let i = (rng.random::<f64>() * self.particles.len() as f64) as usize;
        self.particles[i.min(self.particles.len() - 1)].particle()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f64) -> RecordedParticle {
        RecordedParticle {
            particle_type: ParticleType::Neutron,
            position: [x, 0.0, 0.0],
            direction: [1.0, 0.0, 0.0],
            energy: 1e6,
            weight: 0.5,
            band: None,
        }
    }

    #[test]
    fn particles_are_grouped_by_history_in_order() {
        let s = SurfaceSource::new(vec![(7, at(1.0)), (2, at(2.0)), (7, at(3.0))], 10).unwrap();
        let xs = |h| -> Vec<f64> { s.history(h).iter().map(|p| p.position[0]).collect() };
        assert_eq!(xs(2), [2.0]);
        assert_eq!(xs(7), [1.0, 3.0]);
        assert!(xs(0).is_empty() && xs(9).is_empty());
        assert_eq!(s.contributing_histories(), 2);
        assert_eq!(s.iter().map(|(h, _)| h).collect::<Vec<_>>(), [2, 7, 7]);
        assert!((s.weight_per_source_particle() - 0.15).abs() < 1e-15);
    }

    #[test]
    fn a_history_beyond_the_run_and_a_bad_particle_are_refused() {
        assert!(SurfaceSource::new(vec![(10, at(0.0))], 10).is_err());
        let mut bad = at(0.0);
        bad.direction = [1.0, 1.0, 0.0];
        assert!(SurfaceSource::new(vec![(0, bad)], 1).is_err());
        assert!(SurfaceSource::new(vec![], 5)
            .unwrap()
            .with_replays(0)
            .is_err());
    }

    #[test]
    fn moving_turns_then_shifts() {
        let quarter = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let s = SurfaceSource::new(vec![(0, at(2.0))], 1)
            .unwrap()
            .moved(quarter, [0.0, 0.0, 5.0])
            .unwrap();
        assert_eq!(s.particles()[0].position, [0.0, 2.0, 5.0]);
        assert_eq!(s.particles()[0].direction, [0.0, 1.0, 0.0]);
        let stretched = [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(s.moved(stretched, [0.0; 3]).is_err());
    }

    #[test]
    fn a_held_resonance_band_is_kept() {
        let mut p = at(0.0).particle();
        assert_eq!(RecordedParticle::of(&p).band, None);
        p.urr_random = 0.25;
        p.urr_energy = p.energy;
        let back = RecordedParticle::of(&p).particle();
        assert_eq!((back.urr_random, back.urr_energy), (0.25, p.energy));
    }
}
