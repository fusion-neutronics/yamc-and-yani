use crate::distribution::energy::{Discrete, Histogram, Normal, Uniform};
use crate::distribution::spatial::{CylindricalRing, Point};
use crate::plasma::{FluxShell, NeutronPeak, TabulatedEnergy};
use crate::surface_source::SurfaceSource;
use rand::RngExt;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use yamc_particle::ParticleType;

/// Energy distribution for sources
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SourceEnergyDistribution {
    /// Discrete energy distribution with specific energies and probabilities
    Discrete(Discrete),
    /// Histogram (piecewise-constant) energy distribution over energy bins
    Histogram(Histogram),
    /// Uniform energy distribution with lower and upper bounds
    Uniform(Uniform),
    /// Normal (Gaussian) energy distribution with mean and standard deviation
    Normal(Normal),
    /// The slightly lopsided peak of D-T or D-D neutrons
    NeutronPeak(NeutronPeak),
    /// Probability density linear between tabulated energies, as of T-T neutrons
    Tabular(Arc<TabulatedEnergy>),
}

/// Spatial distribution for sources
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SourceSpatialDistribution {
    /// Point spatial distribution - fixed position in space
    Point(Point),
    /// Cylindrical independent distribution
    CylindricalRing(Box<CylindricalRing>),
    /// A radial shell of a tokamak or stellarator plasma
    FluxShell(Box<FluxShell>),
    /// Spread over the elements of a mesh by per-element strength
    Mesh(Box<crate::distribution::mesh::MeshDistribution>),
}

impl SourceEnergyDistribution {
    /// Refuse a distribution that reaches a zero or negative energy. The
    /// distributions themselves allow one, since a position may be drawn from
    /// them too.
    pub fn check(&self) -> Result<(), String> {
        let positive = |what: String, energy: f64| {
            if energy > 0.0 {
                Ok(())
            } else {
                Err(format!(
                    "{what} must be a positive energy in eV (got {energy})"
                ))
            }
        };
        match self {
            Self::Discrete(d) => d
                .energies()
                .iter()
                .enumerate()
                .try_for_each(|(i, &e)| positive(format!("Discrete energies[{i}]"), e)),
            Self::Normal(n) => positive("Normal mean".into(), n.mean_val()),
            Self::Uniform(u) if u.a() < 0.0 => Err(format!(
                "Uniform low cannot be a negative energy (got {})",
                u.a()
            )),
            // The others are always of energy, and check their own.
            Self::Uniform(_) | Self::Histogram(_) | Self::Tabular(_) | Self::NeutronPeak(_) => {
                Ok(())
            }
        }
    }

    /// The distribution as energy groups: `(boundaries, values)`, one value per
    /// group, rising in energy. A histogram is its own groups and a uniform is
    /// one. A table gets a group between each two of its energies. A line gets a
    /// group a millionth of its energy wide, over which no cross section changes,
    /// and a Gaussian or neutron peak gets groups a twentieth of its standard
    /// deviation wide out to six of them.
    pub fn groups(&self) -> (Vec<f64>, Vec<f64>) {
        match self {
            Self::Histogram(h) => (h.boundaries().to_vec(), h.probabilities().to_vec()),
            Self::Uniform(u) => (vec![u.a(), u.b()], vec![1.0]),
            Self::Tabular(t) => {
                let values = t.energies().windows(2).zip(t.density().windows(2));
                let values = values.map(|(e, p)| 0.5 * (p[0] + p[1]) * (e[1] - e[0]));
                (t.energies().to_vec(), values.collect())
            }
            Self::Normal(n) => {
                let (mean, sd) = (n.mean_val(), n.standard_deviation());
                peak_groups(mean, sd, |e| (-0.5 * ((e - mean) / sd).powi(2)).exp())
            }
            Self::NeutronPeak(p) => peak_groups(p.mean(), p.std_dev(), |e| p.density(e)),
            Self::Discrete(d) => {
                let mut lines: Vec<(f64, f64)> = d
                    .energies()
                    .iter()
                    .copied()
                    .zip(d.probabilities().iter().copied())
                    .collect();
                lines.sort_by(|a, b| a.0.total_cmp(&b.0));
                let (mut boundaries, mut values): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
                for (energy, p) in lines {
                    match boundaries.last() {
                        Some(&last) if last == energy => {
                            *values.last_mut().expect("a line before this one") += p;
                            continue;
                        }
                        Some(&last) if last >= energy * (1.0 - 1e-6) => {}
                        last => {
                            // The gap up to this line is an empty group.
                            if last.is_some() {
                                values.push(0.0);
                            }
                            boundaries.push(energy * (1.0 - 1e-6));
                        }
                    }
                    boundaries.push(energy);
                    values.push(p);
                }
                (boundaries, values)
            }
        }
    }

    pub fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        match self {
            SourceEnergyDistribution::Discrete(d) => d.sample(rng),
            SourceEnergyDistribution::Histogram(h) => h.sample(rng),
            SourceEnergyDistribution::Uniform(u) => u.sample(rng),
            SourceEnergyDistribution::Tabular(t) => t.sample(|| rng.random()),
            SourceEnergyDistribution::NeutronPeak(p) => p.sample(|| rng.random()),
            // A wide one reaches below zero: draw again.
            SourceEnergyDistribution::Normal(n) => std::iter::repeat_with(|| n.sample(rng))
                .take(64)
                .find(|&e| e > 0.0)
                .unwrap_or(n.mean_val()),
        }
    }

    /// The highest energy (eV) this emits, or the mean of a `Normal` or a
    /// `NeutronPeak`, which have none.
    pub fn max_energy(&self) -> f64 {
        match self {
            SourceEnergyDistribution::Discrete(d) => {
                d.energies().iter().copied().fold(0.0, f64::max)
            }
            SourceEnergyDistribution::Histogram(h) => h.boundaries()[h.boundaries().len() - 1],
            SourceEnergyDistribution::Uniform(u) => u.b(),
            SourceEnergyDistribution::Tabular(t) => t.energies()[t.energies().len() - 1],
            SourceEnergyDistribution::Normal(n) => n.mean_val(),
            SourceEnergyDistribution::NeutronPeak(p) => p.mean(),
        }
    }
}

/// Groups of equal width around a peak: `(boundaries, values)`, with the value
/// of each from the relative `density` at its middle.
fn peak_groups(mean: f64, sd: f64, density: impl Fn(f64) -> f64) -> (Vec<f64>, Vec<f64>) {
    let boundaries: Vec<f64> = (-120..=120)
        .map(|k| mean + sd * f64::from(k) / 20.0)
        .filter(|&e| e > 0.0)
        .collect();
    let middles = boundaries.windows(2).map(|w| 0.5 * (w[0] + w[1]));
    let values = middles.map(density).collect();
    (boundaries, values)
}

impl SourceSpatialDistribution {
    pub fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> [f64; 3] {
        match self {
            SourceSpatialDistribution::Point(p) => p.sample(rng),
            SourceSpatialDistribution::CylindricalRing(c) => c.sample(rng),
            SourceSpatialDistribution::FluxShell(s) => s.sample(|| rng.random()),
            SourceSpatialDistribution::Mesh(m) => m.sample(rng),
        }
    }
}

/// Why `strength` cannot weight a source, if it cannot: NaN, infinite or
/// negative. Zero is allowed, and such a source never emits.
///
/// Sources are picked by their cumulative strength, which a negative one makes
/// non-monotonic and a NaN one makes every comparison false, so either would
/// choose sources wrongly without a word.
pub fn check_strength(strength: f64) -> Result<(), String> {
    crate::distribution::check_finite("strength", strength)?;
    if strength < 0.0 {
        return Err(format!(
            "strength must not be negative (got {strength}); a source of strength 0 never emits"
        ));
    }
    Ok(())
}

/// A strength as a model file holds it, checked as [`check_strength`] checks
/// one given to a source.
fn checked_strength<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let strength = f64::deserialize(deserializer)?;
    check_strength(strength).map_err(serde::de::Error::custom)?;
    Ok(strength)
}

/// Source configuration: spatial, angular, and energy distributions plus strength.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Source {
    pub space: SourceSpatialDistribution,
    pub angle: crate::distribution::angular::AngularDistribution,
    pub energy: SourceEnergyDistribution,
    #[serde(deserialize_with = "checked_strength")]
    pub strength: f64,
}

impl Default for Source {
    fn default() -> Self {
        Self::new()
    }
}

impl Source {
    /// Create a source with the default neutron birth energy (14.06 MeV,
    /// D-T fusion). This default is only physically meaningful for neutrons;
    /// see [`Source::with_default_energy`] for the per-particle-type contract.
    pub fn new() -> Self {
        Self {
            space: SourceSpatialDistribution::Point(Point::default()),
            angle: crate::distribution::angular::AngularDistribution::Isotropic,
            energy: SourceEnergyDistribution::Discrete(
                Discrete::new(vec![14.06e6], vec![1.0]).unwrap(),
            ),
            strength: 1.0,
        }
    }

    /// Build a source for `particle_type`, applying a particle-appropriate
    /// energy default when `energy` is `None`.
    ///
    /// - Neutrons default to 14.06 MeV (D-T fusion birth energy) when no
    ///   energy is supplied, matching [`Source::new`].
    /// - Photons have no single canonical birth energy (decay gammas,
    ///   bremsstrahlung and characteristic X-rays span keV to MeV), so an
    ///   explicit energy is **required**: omitting it returns an error rather
    ///   than silently emitting a 14 MeV gamma.
    ///
    /// Spatial, angular and strength fields take the same defaults as
    /// [`Source::new`] and can be overridden after construction.
    pub fn with_default_energy(
        particle_type: ParticleType,
        energy: Option<SourceEnergyDistribution>,
    ) -> Result<Self, String> {
        let energy = match (particle_type, energy) {
            (_, Some(e)) => e,
            (ParticleType::Neutron, None) => {
                SourceEnergyDistribution::Discrete(Discrete::new(vec![14.06e6], vec![1.0]).unwrap())
            }
            (ParticleType::Photon, None) => {
                return Err(
                    "PhotonSource requires an explicit energy: photons have no default \
                     birth energy (pass e.g. energy=1e6 or sources.Discrete([1e6], [1.0]))"
                        .to_string(),
                );
            }
        };
        Ok(Self {
            space: SourceSpatialDistribution::Point(Point::default()),
            angle: crate::distribution::angular::AngularDistribution::Isotropic,
            energy,
            strength: 1.0,
        })
    }
}

/// Cumulative strengths of a source list, so picking a source is a binary
/// search rather than a walk.
///
/// A parametric plasma source is hundreds of sources (one per radial shell
/// per reaction), and a linear walk over them on every history costs
/// as much as transporting it. Build one of these once per run and hand it
/// to the sampler.
#[derive(Debug, Clone)]
pub struct SourceSelector {
    cumulative: Vec<f64>,
}

impl SourceSelector {
    /// Accumulate the strengths of `sources`, in list order.
    pub fn new(sources: &[ParticleSource]) -> Self {
        let mut cumulative = Vec::with_capacity(sources.len());
        let mut running = 0.0;
        for source in sources {
            running += source.strength();
            cumulative.push(running);
        }
        Self { cumulative }
    }

    /// Total strength of the source list.
    pub fn total(&self) -> f64 {
        self.cumulative.last().copied().unwrap_or(0.0)
    }

    /// Index of the first source whose cumulative strength reaches
    /// `threshold`, which the caller draws uniformly from `[0, total)`. A
    /// threshold past the total (only reachable by rounding) selects the last
    /// source.
    pub fn index_for(&self, threshold: f64) -> usize {
        let index = self.cumulative.partition_point(|&value| value < threshold);
        index.min(self.cumulative.len().saturating_sub(1))
    }
}

/// Birth positions (cm), energies (eV) and the index of the source each came
/// from, of `n` particles drawn from `sources`: each from a source picked by
/// strength with the selector transport uses. Without a `seed` each call
/// differs.
#[allow(clippy::type_complexity)]
pub fn sample_by_strength(
    sources: &[ParticleSource],
    n: usize,
    seed: Option<u64>,
) -> Result<(Vec<[f64; 3]>, Vec<f64>, Vec<u32>), String> {
    use rand::{RngExt, SeedableRng};
    let selector = SourceSelector::new(sources);
    let total = selector.total();
    if total.is_nan() || total <= 0.0 {
        return Err("the sources' strengths add up to zero, so none can be picked".to_string());
    }
    let mut rng = match seed {
        Some(seed) => rand::rngs::StdRng::seed_from_u64(seed),
        None => rand::rngs::StdRng::from_rng(&mut rand::rng()),
    };
    let mut positions = Vec::with_capacity(n);
    let mut energies = Vec::with_capacity(n);
    let mut source_ids = Vec::with_capacity(n);
    for _ in 0..n {
        let index = if sources.len() == 1 {
            0
        } else {
            selector.index_for(rng.random::<f64>() * total)
        };
        let particle = sources[index].sample(&mut rng);
        positions.push(particle.position);
        energies.push(particle.energy);
        source_ids.push(index as u32);
    }
    Ok((positions, energies, source_ids))
}

/// A particle source: distributions of one particle type, or the particles
/// another run recorded at a surface.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ParticleSource {
    Neutron(Source),
    Photon(Source),
    /// Whole histories of recorded particles, of either type. A run replays
    /// them history by history (see [`SurfaceSource`]); [`Self::sample`]
    /// draws single particles for the checks made before one.
    Recorded(std::sync::Arc<SurfaceSource>),
}

impl ParticleSource {
    /// Whether the source emits particles of `particle_type`.
    pub fn emits(&self, particle_type: ParticleType) -> bool {
        match self {
            ParticleSource::Neutron(_) => particle_type == ParticleType::Neutron,
            ParticleSource::Photon(_) => particle_type == ParticleType::Photon,
            ParticleSource::Recorded(r) => r.emits(particle_type),
        }
    }

    /// Whether the source emits particles of `particle_type` and no other.
    pub fn emits_only(&self, particle_type: ParticleType) -> bool {
        [ParticleType::Neutron, ParticleType::Photon]
            .into_iter()
            .all(|p| self.emits(p) == (p == particle_type))
    }

    /// The source's distributions; `None` for recorded particles.
    pub fn source(&self) -> Option<&Source> {
        match self {
            ParticleSource::Neutron(s) | ParticleSource::Photon(s) => Some(s),
            ParticleSource::Recorded(_) => None,
        }
    }

    pub fn source_mut(&mut self) -> Option<&mut Source> {
        match self {
            ParticleSource::Neutron(s) | ParticleSource::Photon(s) => Some(s),
            ParticleSource::Recorded(_) => None,
        }
    }

    /// The recorded particles, when that is what the source is.
    pub fn recorded(&self) -> Option<&std::sync::Arc<SurfaceSource>> {
        match self {
            ParticleSource::Recorded(r) => Some(r),
            _ => None,
        }
    }

    pub fn strength(&self) -> f64 {
        self.source().map_or(1.0, |s| s.strength)
    }

    pub fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> yamc_particle::Particle {
        match self {
            ParticleSource::Neutron(s) | ParticleSource::Photon(s) => {
                let position = s.space.sample(rng);
                self.sample_at(position, rng)
            }
            ParticleSource::Recorded(r) => r.sample(rng),
        }
    }

    /// A particle born at `position`, with this source's direction, energy
    /// and particle type: for a position drawn with knowledge of the
    /// geometry, as a mesh source limited to some cells is. Recorded
    /// particles keep their own positions.
    pub fn sample_at<R: rand::Rng + ?Sized>(
        &self,
        sampled_space: [f64; 3],
        rng: &mut R,
    ) -> yamc_particle::Particle {
        let (src, particle_type) = match self {
            ParticleSource::Neutron(s) => (s, ParticleType::Neutron),
            ParticleSource::Photon(s) => (s, ParticleType::Photon),
            ParticleSource::Recorded(r) => return r.sample(rng),
        };
        let sampled_angle = src.angle.sample(rng);
        let sampled_energy = src.energy.sample(rng);
        let mut particle =
            yamc_particle::Particle::new(sampled_space, sampled_angle, sampled_energy);
        particle.particle_type = particle_type;
        particle
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn discrete(energy: f64) -> SourceEnergyDistribution {
        SourceEnergyDistribution::Discrete(Discrete::new(vec![energy], vec![1.0]).unwrap())
    }

    #[test]
    fn neutron_default_energy_is_dt_birth_energy() {
        // Omitting the energy for a neutron keeps the 14.06 MeV D-T default.
        let src = Source::with_default_energy(ParticleType::Neutron, None).unwrap();
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(src.energy.sample(&mut rng), 14.06e6);
        // ... and matches the unchanged `Source::new` default.
        assert_eq!(src.energy, Source::new().energy);
    }

    #[test]
    fn photon_without_energy_is_rejected() {
        // A photon has no canonical birth energy: fail fast rather than
        // silently emitting the 14 MeV D-T neutron energy as a gamma.
        let err = Source::with_default_energy(ParticleType::Photon, None).unwrap_err();
        assert!(
            err.contains("PhotonSource requires an explicit energy"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn photon_with_explicit_energy_is_honoured() {
        let src = Source::with_default_energy(ParticleType::Photon, Some(discrete(1.0e6))).unwrap();
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(src.energy.sample(&mut rng), 1.0e6);
        // The 14.06 MeV neutron default must never leak into photon sources.
        assert_ne!(src.energy.sample(&mut rng), 14.06e6);
    }

    #[test]
    fn explicit_energy_overrides_neutron_default() {
        let src =
            Source::with_default_energy(ParticleType::Neutron, Some(discrete(2.0e6))).unwrap();
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(src.energy.sample(&mut rng), 2.0e6);
    }
}
