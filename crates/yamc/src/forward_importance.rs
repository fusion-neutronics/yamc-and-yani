//! The bins forward importances are estimated over (see
//! [`yamc_tallies::importance`]): per particle type, a window mesh and energy
//! groups, numbered one after another over the particle types. A shutdown
//! dose's fields are per particle type and geometry configuration.

use yamc_particle::particle::Particle;
use yamc_particle::ParticleType;

use crate::variance_reduction::WeightWindowBounds;

/// Importance bins: one window mesh and its energy groups per particle type,
/// the bins of the first type first. Only the windows' mesh and energy bins
/// are used, not their bounds.
#[derive(Debug, Clone)]
pub struct ImportanceBins {
    /// Each field, the number of its first bin, and the configuration it
    /// serves (`None`: every one).
    fields: Vec<(WeightWindowBounds, usize, Option<u16>)>,
    n_bins: usize,
}

impl ImportanceBins {
    /// Bins over each of `fields`' (group, voxel) bins, in order; at most
    /// one per particle type.
    pub fn new(fields: Vec<WeightWindowBounds>) -> Result<Self, String> {
        Self::by_configuration(fields.into_iter().map(|f| (f, None)).collect())
    }

    /// Bins over each of `fields`' (group, voxel) bins, in order, each
    /// field for its particle type in the configuration it names (`None`:
    /// in every one); at most one per particle type and configuration.
    pub fn by_configuration(
        fields: Vec<(WeightWindowBounds, Option<u16>)>,
    ) -> Result<Self, String> {
        let mut out: Vec<(WeightWindowBounds, usize, Option<u16>)> =
            Vec::with_capacity(fields.len());
        let mut offset = 0usize;
        for (i, (f, c)) in fields.into_iter().enumerate() {
            if out.iter().any(|(g, _, d)| {
                g.particle == f.particle && (*d == c || d.is_none() || c.is_none())
            }) {
                return Err(format!(
                    "importance bins: two fields for {:?} (field {i})",
                    f.particle
                ));
            }
            let n = f.n_groups() * f.num_voxels();
            out.push((f, offset, c));
            offset += n;
        }
        if offset > u32::MAX as usize {
            return Err("importance bins: more bins than a ledger can number".to_string());
        }
        Ok(Self {
            fields: out,
            n_bins: offset,
        })
    }

    /// Bins over all the particle types.
    pub fn n_bins(&self) -> usize {
        self.n_bins
    }

    /// The (first) field for `particle` and the number of its first bin.
    pub fn field(&self, particle: ParticleType) -> Option<(&WeightWindowBounds, usize)> {
        self.fields
            .iter()
            .find(|(f, _, _)| f.particle == particle)
            .map(|(f, o, _)| (f, *o))
    }

    /// The field `particle` is in (by its type and configuration) and the
    /// number of its first bin.
    #[inline]
    fn field_of(&self, particle: &Particle) -> Option<(&WeightWindowBounds, usize)> {
        self.fields
            .iter()
            .find(|(f, _, c)| {
                f.particle == particle.particle_type
                    && c.is_none_or(|c| c == particle.configuration)
            })
            .map(|(f, o, _)| (f, *o))
    }

    /// Each field, the number of its first bin, and its configuration.
    pub fn fields(&self) -> impl Iterator<Item = (&WeightWindowBounds, usize, Option<u16>)> {
        self.fields.iter().map(|(f, o, c)| (f, *o, *c))
    }

    /// The bin `particle` would be in at `position` with `energy`, `None`
    /// outside its field's mesh or energy groups.
    #[inline]
    fn locate_for(&self, particle: &Particle, position: [f64; 3], energy: f64) -> Option<u32> {
        let (f, offset) = self.field_of(particle)?;
        f.locate(position, energy).map(|b| (offset + b) as u32)
    }

    /// The distance to the first face between bins along `particle`'s
    /// flight, beyond [`Self::FACE_GAP`] and within `max_distance`; `None`
    /// when there is none, or the particle has no field.
    #[inline]
    pub fn next_face(&self, particle: &Particle, max_distance: f64) -> Option<f64> {
        let (f, _) = self.field_of(particle)?;
        let mut found = None;
        f.walk_faces(
            particle.position,
            particle.direction,
            particle.energy,
            max_distance,
            |face| {
                if face.distance > Self::FACE_GAP {
                    found = Some(face.distance);
                    false
                } else {
                    true
                }
            },
        );
        found
    }

    /// How far past a face a particle on it is looked up (see
    /// [`Self::locate_ahead`]), and how close a face must be to be the one
    /// the particle is on rather than the next (cm).
    pub const FACE_GAP: f64 = 1e-9;

    /// The bin a `particle` is in, or on a face the one it is heading into:
    /// looked up [`Self::FACE_GAP`] along its flight.
    #[inline]
    pub fn locate_ahead(&self, particle: &Particle) -> Option<u32> {
        let p = particle.position;
        let d = particle.direction;
        let g = Self::FACE_GAP;
        self.locate_for(
            particle,
            [p[0] + d[0] * g, p[1] + d[1] * g, p[2] + d[2] * g],
            particle.energy,
        )
    }

    /// Visit, in order, each bin `particle`'s flight of `distance` from where
    /// it is crosses into.
    #[inline]
    pub fn walk(&self, particle: &Particle, distance: f64, mut visit: impl FnMut(u32)) {
        let Some((f, offset)) = self.field_of(particle) else {
            return;
        };
        f.walk_faces(
            particle.position,
            particle.direction,
            particle.energy,
            distance,
            |face| {
                if let Some(bin) = face.entered {
                    visit((offset + bin) as u32);
                }
                true
            },
        );
    }

    /// Split a flat array over all the bins into one per field, in order.
    pub fn split<'a, T>(&self, all: &'a [T]) -> Vec<(ParticleType, &'a [T])> {
        let mut out = Vec::with_capacity(self.fields.len());
        for (i, (f, offset, _)) in self.fields.iter().enumerate() {
            let end = self
                .fields
                .get(i + 1)
                .map_or(self.n_bins, |(_, next, _)| *next);
            out.push((
                f.particle,
                &all[(*offset).min(all.len())..end.min(all.len())],
            ));
        }
        out
    }
}

/// Forward importances to estimate in a run: over `bins`, crediting the
/// scores of the tallies `credit` names (by tally index; `None` for one not
/// credited, else the slot its scores go to and a weight per tally bin).
#[derive(Debug, Clone)]
pub struct ImportanceRequest {
    /// The bins.
    pub bins: ImportanceBins,
    /// Per tally of the run, the slot its scores are credited to and the
    /// weight each bin's scores are credited with.
    pub credit: Vec<Option<(usize, Vec<f64>)>>,
    /// How many bins, from the first, to estimate the importances of by
    /// direction too, for windows that depend on direction (0 for none).
    pub direction_bins: usize,
}
