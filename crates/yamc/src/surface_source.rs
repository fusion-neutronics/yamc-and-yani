//! A surface source: the particles that enter a region in one run, kept as the
//! source of another.
//!
//! The first run observes. Each particle that crosses into the region, or is
//! born in it from the source, is recorded as it is there, with the history it
//! belongs to, and flies on unchanged. The second run starts history `g` from
//! everything the first run's history `g` recorded, so its means are per
//! source particle of the first run, and histories which recorded nothing
//! count as the zeros they are: its error bars are over independent histories
//! and include the first run's own noise.
//!
//! What a particle does on leaving the region again depends on what the first
//! run did with it. Where it flew on there, each of its later ways back in was
//! recorded as an entry of its own, so in the second run it ends on leaving:
//! following it would count it twice. Where the region starts at a vacuum
//! boundary of the first run's geometry it went no further, so the second run
//! follows it wherever it goes.

use std::collections::HashMap;
use std::io::{Cursor, Read, Seek, Write};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int8Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, Float64Array, Int8Array, RecordBatch, StringArray,
    UInt64Array,
};
use arrow_ipc::reader::FileReader;
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
use base64::Engine;
use sha2::{Digest, Sha256};

use crate::geo::{FlatRegion, Region, Surface};
use crate::mpi_context::MpiContext;
use crate::transport::SURFACE_TOLERANCE;
use yamc_particle::particle::{Particle, ParticleType, NO_URR};

/// The region particles are recorded entering, ready to be flown through.
#[derive(Debug, Clone)]
pub struct Zone {
    region: Region,
    flat: FlatRegion,
    surfaces: Vec<Arc<Surface>>,
}

impl Zone {
    pub(crate) fn new(region: Region) -> Result<Self, String> {
        let surfaces: Vec<_> = region
            .surfaces_with_sense()
            .into_iter()
            .map(|(s, _)| s)
            .collect();
        if let Some(s) = surfaces.iter().find(|s| s.is_free_form()) {
            return Err(format!(
                "a surface source's region cannot use a {} surface, whose crossings are \
                 searched for rather than solved: use planes, spheres, cylinders, cones, tori \
                 or quadrics",
                s.kind.name()
            ));
        }
        Ok(Self {
            flat: region.flatten(),
            region,
            surfaces,
        })
    }

    #[inline]
    pub(crate) fn contains(&self, p: [f64; 3]) -> bool {
        self.flat.contains((p[0], p[1], p[2]))
    }

    /// Distance to where a flight from `from` toward `direction` next goes in
    /// or out of the region, if it does within `limit`. Just past it
    /// (`SURFACE_TOLERANCE`) the flight is on the other side.
    pub(crate) fn next_crossing(
        &self,
        from: [f64; 3],
        direction: [f64; 3],
        limit: f64,
    ) -> Option<f64> {
        let inside = self.contains(from);
        let mut flown = 0.0;
        loop {
            let here = along(from, direction, flown);
            let next = self
                .surfaces
                .iter()
                .filter_map(|s| s.distance_to_surface(here, direction))
                .fold(f64::INFINITY, f64::min);
            let crossing = flown + next;
            if crossing > limit || crossing.is_nan() {
                return None;
            }
            flown = crossing + SURFACE_TOLERANCE;
            if self.contains(along(from, direction, flown)) != inside {
                return Some(crossing);
            }
        }
    }
}

#[inline]
fn along(p: [f64; 3], u: [f64; 3], d: f64) -> [f64; 3] {
    [p[0] + u[0] * d, p[1] + u[1] * d, p[2] + u[2] * d]
}

/// One particle as it entered the region.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crossing {
    /// The history of the first run it belongs to.
    pub history: u64,
    pub particle: ParticleType,
    pub position: [f64; 3],
    pub direction: [f64; 3],
    /// eV.
    pub energy: f64,
    pub weight: f64,
    /// The unresolved-resonance draw the particle holds at this energy, which
    /// the rest of its flight through the same material must keep; NaN for
    /// none.
    pub urr_random: f64,
    /// Whether the first run's particle ended here, on a vacuum boundary.
    pub leaked: bool,
}

impl Crossing {
    /// `particle` at `position`. Its history is stamped when that ends.
    pub(crate) fn of(particle: &Particle, position: [f64; 3]) -> Self {
        Self {
            history: 0,
            particle: particle.particle_type,
            position,
            direction: particle.direction,
            energy: particle.energy,
            weight: particle.weight,
            urr_random: if particle.urr_energy == particle.energy {
                particle.urr_random
            } else {
                NO_URR
            },
            leaked: false,
        }
    }

    fn born(&self) -> Particle {
        let mut p = Particle::new(self.position, self.direction, self.energy);
        p.particle_type = self.particle;
        p.weight = self.weight;
        if !self.urr_random.is_nan() {
            p.urr_random = self.urr_random;
            p.urr_energy = self.energy;
        }
        p
    }

    fn reals(&self) -> [f64; REALS.len()] {
        let ([x, y, z], [u, v, w]) = (self.position, self.direction);
        [x, y, z, u, v, w, self.energy, self.weight, self.urr_random]
    }

    fn from_parts(history: u64, particle: ParticleType, r: [f64; REALS.len()]) -> Self {
        Self {
            history,
            particle,
            position: [r[0], r[1], r[2]],
            direction: [r[3], r[4], r[5]],
            energy: r[6],
            weight: r[7],
            urr_random: r[8],
            leaked: false,
        }
    }
}

/// Record on `out` where a flight of `length` from `particle` enters `zone`.
pub(crate) fn record_entries(
    zone: &Zone,
    particle: &Particle,
    length: f64,
    out: &mut Vec<Crossing>,
) {
    let mut inside = zone.contains(particle.position);
    let mut flown = 0.0;
    while let Some(d) = zone.next_crossing(
        along(particle.position, particle.direction, flown),
        particle.direction,
        length - flown,
    ) {
        flown += d + SURFACE_TOLERANCE;
        inside = !inside;
        if inside {
            let at = along(particle.position, particle.direction, flown);
            out.push(Crossing::of(particle, at));
        }
    }
}

/// Record on `out` the entry of `particle` into `zone` where it leaks, at the
/// end of a flight of `length`.
pub(crate) fn record_leak(zone: &Zone, particle: &Particle, length: f64, out: &mut Vec<Crossing>) {
    let at = |d| along(particle.position, particle.direction, d);
    let beyond = at(length + SURFACE_TOLERANCE);
    if zone.contains(beyond) && !zone.contains(at(length - SURFACE_TOLERANCE)) {
        out.push(Crossing {
            leaked: true,
            ..Crossing::of(particle, beyond)
        });
    }
}

/// The particles that entered a region in one run, as the source of another.
#[derive(Debug, Clone)]
pub struct SurfaceSource {
    zone: Zone,
    /// In the order of the histories.
    crossings: Vec<Crossing>,
    meta: Meta,
    /// Of everything above: names this source, and salts the random numbers
    /// of the runs it starts, so they are none the first run used.
    digest: String,
    max_neutron_energy: f64,
    particles: Vec<ParticleType>,
}

/// What a surface source knows of the run that recorded it.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Meta {
    /// Histories run, those that recorded nothing included.
    histories: u64,
    /// The fingerprint of the first run's model.
    origin: String,
    /// `(seed, histories)` of the runs behind the source: the one that
    /// recorded it, then the one that recorded that one's source, and so on.
    runs: Vec<(u64, u64)>,
    /// Whether the first run transported photons.
    photons: bool,
    /// Whether the first run's particles ended where they entered.
    leaked: bool,
}

const REALS: [&str; 9] = [
    "x",
    "y",
    "z",
    "u",
    "v",
    "w",
    "energy",
    "weight",
    "urr_random",
];
const META_FORMAT: &str = "yamc_surface_source_format";
const META_REGION: &str = "region";
const META_RUN: &str = "run";
const FORMAT_VERSION: &str = "1";
/// Rows of one record batch.
const BATCH: usize = 1 << 20;

impl SurfaceSource {
    /// What the last run of `model` recorded entering `zone`.
    pub(crate) fn recorded(
        model: &crate::model::Model,
        zone: Zone,
        crossings: Vec<Crossing>,
        seed: u64,
        histories: u64,
    ) -> Result<Self, String> {
        let mut runs = vec![(seed, histories)];
        if let Some(s) = &model.surface_source {
            runs.extend(&s.meta.runs);
        }
        let leaked = crossings.first().is_some_and(|c| c.leaked);
        if crossings.iter().any(|c| c.leaked != leaked) {
            return Err(
                "the surface source's region starts at a vacuum boundary in one place and \
                 inside the geometry in another, so whether a particle that leaves it had \
                 its returns recorded differs between them: record a region that starts at \
                 one or the other"
                    .into(),
            );
        }
        let meta = Meta {
            leaked,
            histories,
            origin: model.fingerprint()?,
            runs,
            photons: model.has_photons(),
        };
        Self::new(zone, crossings, meta)
    }

    fn new(zone: Zone, crossings: Vec<Crossing>, meta: Meta) -> Result<Self, String> {
        let mut hash = Sha256::new();
        hash.update(json(&zone.region)?);
        hash.update(json(&meta)?);
        let mut max_neutron_energy = 0.0_f64;
        let mut seen = [false; 2];
        for c in &crossings {
            hash.update(c.history.to_le_bytes());
            hash.update([c.particle as u8]);
            for r in c.reals() {
                hash.update(r.to_le_bytes());
            }
            let neutron = c.particle == ParticleType::Neutron;
            seen[usize::from(!neutron)] = true;
            if neutron {
                max_neutron_energy = max_neutron_energy.max(c.energy);
            }
        }
        let particles = [ParticleType::Neutron, ParticleType::Photon]
            .into_iter()
            .zip(seen)
            .filter_map(|(p, seen)| seen.then_some(p))
            .collect();
        Ok(Self {
            zone,
            crossings,
            meta,
            digest: crate::variance_reduction::hex(&hash.finalize()),
            max_neutron_energy,
            particles,
        })
    }

    /// The region a run from this source follows particles in, or `None` for
    /// everywhere.
    pub(crate) fn confine(&self) -> Option<&Zone> {
        (!self.meta.leaked).then_some(&self.zone)
    }

    pub fn region(&self) -> &Region {
        &self.zone.region
    }

    pub fn crossings(&self) -> &[Crossing] {
        &self.crossings
    }

    /// Histories of the run that recorded this, which the means of a run
    /// started from it are per.
    pub fn histories(&self) -> u64 {
        self.meta.histories
    }

    /// `(seed, histories)` of the runs behind this source.
    pub fn runs(&self) -> &[(u64, u64)] {
        &self.meta.runs
    }

    /// The kinds of particle recorded, neutrons first.
    pub fn particles(&self) -> &[ParticleType] {
        &self.particles
    }

    pub fn emits(&self, particle: ParticleType) -> bool {
        self.particles.contains(&particle)
    }

    pub(crate) fn has_photon_transport(&self) -> bool {
        self.meta.photons
    }

    pub(crate) fn max_neutron_energy(&self) -> f64 {
        self.max_neutron_energy
    }

    /// The histories to run, and how often each replays its particles, for
    /// `total_particles` histories asked for. More than were recorded replay
    /// each history's particles with other random numbers, within the
    /// history: the recorded histories are all the independent ones there
    /// are.
    pub(crate) fn budget(&self, total_particles: Option<usize>) -> (usize, usize) {
        let recorded = self.meta.histories as usize;
        let asked = total_particles.unwrap_or(recorded);
        (asked.min(recorded), asked.div_ceil(recorded.max(1)).max(1))
    }

    /// The particles history `history` starts from, and the seed each walks
    /// with.
    pub(crate) fn births(
        &self,
        history: u64,
        replays: usize,
        seed: u32,
    ) -> impl Iterator<Item = (Particle, u32)> + '_ {
        let first = self.crossings.partition_point(|c| c.history < history);
        let n = self.crossings[first..].partition_point(|c| c.history == history);
        let mine = &self.crossings[first..first + n];
        let share = 1.0 / replays as f64;
        (0..replays)
            .flat_map(move |_| mine)
            .zip(0..)
            .map(move |(c, i)| {
                let mut p = c.born();
                p.weight *= share;
                (p, yamc_rng::secondary_seed(seed, i))
            })
    }

    /// A stream of this source's own from a history's seed.
    pub(crate) fn salted(&self, seed: u32) -> u32 {
        let salt = u32::from_str_radix(&self.digest[..8], 16).expect("the digest is hex");
        yamc_rng::secondary_seed(seed, salt)
    }

    /// One of the recorded particles, each as likely.
    pub fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> Particle {
        use rand::RngExt;
        self.crossings[rng.random_range(0..self.crossings.len())].born()
    }

    /// Every rank's recorded particles, on every rank, in the order of the
    /// histories.
    pub(crate) fn gather(mpi: &MpiContext, mut crossings: Vec<Crossing>) -> Vec<Crossing> {
        if mpi.size() > 1 {
            // The ranks gather blocks of one length: the longest rank's.
            let counts = mpi.gather_u64(&[crossings.len() as u64], 0);
            let ranks = mpi.size() as usize;
            let mut counts = counts.unwrap_or_else(|| vec![0; ranks]);
            mpi.broadcast_u64(&mut counts, 0);
            let block = counts.iter().copied().max().unwrap_or(0) as usize;
            let mut ints = Vec::with_capacity(2 * block);
            let mut reals = Vec::with_capacity(REALS.len() * block);
            for c in &crossings {
                let photon = u64::from(c.particle == ParticleType::Photon);
                ints.extend([c.history, photon + 2 * u64::from(c.leaked)]);
                reals.extend(c.reals());
            }
            ints.resize(2 * block, 0);
            reals.resize(REALS.len() * block, 0.0);
            let ints = mpi.gather_u64(&ints, 0);
            let reals = mpi.gather_f64(&reals, 0);
            let mut ints = ints.unwrap_or_else(|| vec![0; 2 * block * ranks]);
            let mut reals = reals.unwrap_or_else(|| vec![0.0; REALS.len() * block * ranks]);
            mpi.broadcast_u64(&mut ints, 0);
            mpi.broadcast_f64(&mut reals, 0);
            crossings = (0..ranks)
                .flat_map(|r| r * block..r * block + counts[r] as usize)
                .map(|i| {
                    let r = &reals[i * REALS.len()..(i + 1) * REALS.len()];
                    let kind = kind_of(ints[2 * i + 1] % 2 == 1);
                    Crossing {
                        leaked: ints[2 * i + 1] >= 2,
                        ..Crossing::from_parts(ints[2 * i], kind, r.try_into().expect("a row"))
                    }
                })
                .collect();
        }
        crossings.sort_by_key(|c| c.history);
        crossings
    }

    /// Write an Arrow IPC file: a row per particle, the region and the run in
    /// the schema's metadata.
    pub fn write_arrow<W: Write>(&self, out: W) -> Result<(), String> {
        let fail = |e| format!("cannot write the surface source: {e}");
        let kind = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        let mut fields = vec![
            Field::new("history", DataType::UInt64, false),
            Field::new("particle", kind, false),
        ];
        fields.extend(REALS.map(|n| Field::new(n, DataType::Float64, false)));
        let metadata = HashMap::from([
            (META_FORMAT.to_string(), FORMAT_VERSION.to_string()),
            (META_REGION.to_string(), json(&self.zone.region)?),
            (META_RUN.to_string(), json(&self.meta)?),
        ]);
        let schema = Arc::new(Schema::new_with_metadata(fields, metadata));
        let kinds: ArrayRef = Arc::new(StringArray::from(vec!["neutron", "photon"]));
        let mut writer = FileWriter::try_new(out, &schema).map_err(fail)?;
        for rows in self.crossings.chunks(BATCH) {
            let photon = |c: &Crossing| i8::from(c.particle == ParticleType::Photon);
            let keys = Int8Array::from_iter_values(rows.iter().map(photon));
            let kinds = DictionaryArray::<Int8Type>::try_new(keys, kinds.clone()).map_err(fail)?;
            let histories = UInt64Array::from_iter_values(rows.iter().map(|c| c.history));
            let mut columns: Vec<ArrayRef> = vec![Arc::new(histories), Arc::new(kinds)];
            columns.extend((0..REALS.len()).map(|i| {
                let column = rows.iter().map(|c| c.reals()[i]);
                Arc::new(Float64Array::from_iter_values(column)) as ArrayRef
            }));
            let batch = RecordBatch::try_new(schema.clone(), columns).map_err(fail)?;
            writer.write(&batch).map_err(fail)?;
        }
        writer.finish().map_err(fail)
    }

    pub fn to_arrow_bytes(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        self.write_arrow(&mut out)?;
        Ok(out)
    }

    /// Read what [`Self::write_arrow`] wrote.
    pub fn read_arrow<R: Read + Seek>(input: R) -> Result<Self, String> {
        let fail = |e| format!("cannot read the surface source: {e}");
        let reader = FileReader::try_new(input, None).map_err(fail)?;
        let schema = reader.schema();
        let entry = |key: &str| {
            schema.metadata().get(key).ok_or_else(|| {
                format!("not a yamc surface source: the Arrow file has no {key:?} metadata")
            })
        };
        let version = entry(META_FORMAT)?;
        if version != FORMAT_VERSION {
            return Err(format!(
                "surface source format {version} is not the {FORMAT_VERSION} this yamc reads: \
                 record it again"
            ));
        }
        let parse = |e| format!("the surface source's metadata does not parse: {e}");
        let region: Region = serde_json::from_str(entry(META_REGION)?).map_err(parse)?;
        let meta: Meta = serde_json::from_str(entry(META_RUN)?).map_err(parse)?;
        let mut crossings: Vec<Crossing> = Vec::new();
        for batch in reader {
            let batch = batch.map_err(fail)?;
            let column = |name: &str| {
                batch
                    .column_by_name(name)
                    .filter(|c| c.null_count() == 0)
                    .ok_or_else(|| format!("the surface source has no full column {name:?}"))
            };
            let mistyped = |name: &str| format!("the surface source's column {name:?} is mistyped");
            let histories = column("history")?
                .as_primitive_opt::<UInt64Type>()
                .ok_or_else(|| mistyped("history"))?;
            let kinds = column("particle")?
                .as_dictionary_opt::<Int8Type>()
                .and_then(|d| d.downcast_dict::<StringArray>())
                .ok_or_else(|| mistyped("particle"))?;
            let reals = REALS
                .iter()
                .map(|name| {
                    column(name)?
                        .as_primitive_opt::<Float64Type>()
                        .ok_or_else(|| mistyped(name))
                })
                .collect::<Result<Vec<_>, _>>()?;
            crossings.extend(kinds.into_iter().enumerate().map(|(i, kind)| {
                let kind = kind_of(kind == Some("photon"));
                let r = std::array::from_fn(|c| reals[c].value(i));
                Crossing {
                    leaked: meta.leaked,
                    ..Crossing::from_parts(histories.value(i), kind, r)
                }
            }));
        }
        if !crossings.is_sorted_by_key(|c| c.history)
            || crossings
                .last()
                .is_some_and(|c| c.history >= meta.histories)
        {
            return Err("the surface source's histories are out of order or range".into());
        }
        Self::new(Zone::new(region)?, crossings, meta)
    }

    pub fn from_arrow_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::read_arrow(Cursor::new(bytes))
    }
}

fn kind_of(photon: bool) -> ParticleType {
    if photon {
        ParticleType::Photon
    } else {
        ParticleType::Neutron
    }
}

fn json<T: serde::Serialize>(value: &T) -> Result<String, String> {
    serde_json::to_string(value).map_err(|e| format!("cannot serialize a surface source: {e}"))
}

/// In a model's JSON a surface source is its Arrow file, in base64. In a
/// fingerprint it is its region and the model that recorded it: runs of one
/// second model from separate first runs estimate the same thing, and combine.
impl serde::Serialize for SurfaceSource {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{Error, SerializeStruct};
        if crate::variance_reduction::skip_in_fingerprint(&()) {
            let mut out = s.serialize_struct("SurfaceSource", 2)?;
            out.serialize_field("region", &self.zone.region)?;
            out.serialize_field("origin", &self.meta.origin)?;
            return out.end();
        }
        let bytes = self.to_arrow_bytes().map_err(S::Error::custom)?;
        s.serialize_str(&base64::engine::general_purpose::STANDARD.encode(bytes))
    }
}

impl<'de> serde::Deserialize<'de> for SurfaceSource {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(String::deserialize(d)?)
            .map_err(D::Error::custom)?;
        Self::from_arrow_bytes(&bytes).map_err(D::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::HalfspaceType;

    fn ball(radius: f64) -> Region {
        let sphere = Surface::sphere(0.0, 0.0, 0.0, radius, Some(1), None);
        Region::new_from_halfspace(HalfspaceType::Below(Arc::new(sphere)))
    }

    fn source(crossings: Vec<Crossing>) -> SurfaceSource {
        let meta = Meta {
            histories: 10,
            origin: "first".into(),
            runs: vec![(1, 10)],
            photons: true,
            leaked: false,
        };
        SurfaceSource::new(Zone::new(ball(1.0)).unwrap(), crossings, meta).unwrap()
    }

    fn crossing(history: u64, particle: ParticleType) -> Crossing {
        let r = [
            0.1,
            0.2,
            0.3,
            0.0,
            0.6,
            0.8,
            1e6 + history as f64,
            0.5,
            NO_URR,
        ];
        Crossing::from_parts(history, particle, r)
    }

    #[test]
    fn a_flight_enters_a_hollow_region_twice() {
        let shell = ball(2.0).intersection(&ball(1.0).complement());
        let zone = Zone::new(shell).unwrap();
        let p = Particle::new([-5.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e6);
        let entries = |length| {
            let mut out = Vec::new();
            record_entries(&zone, &p, length, &mut out);
            out.iter().map(|c| c.position[0]).collect::<Vec<_>>()
        };
        let all = entries(100.0);
        assert_eq!(all.len(), 2);
        assert!((all[0] + 2.0).abs() < 1e-7 && (all[1] - 1.0).abs() < 1e-7);
        assert_eq!(entries(4.0).len(), 1);
        assert!(entries(2.9).is_empty());
    }

    #[test]
    fn a_flight_cut_anywhere_records_each_entry_once() {
        let zone = Zone::new(ball(1.0)).unwrap();
        for cut in [1.0, 4.0 - 1e-9, 4.0, 4.0 + 1e-9, 4.0 + 1e-8, 4.5, 6.0, 7.0] {
            let mut p = Particle::new([-5.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e6);
            let mut out = Vec::new();
            record_entries(&zone, &p, cut, &mut out);
            p.move_by(cut);
            record_entries(&zone, &p, 100.0, &mut out);
            assert_eq!(out.len(), 1, "cut at {cut}");
        }
    }

    #[test]
    fn arrow_and_json_keep_everything() {
        let s = source(vec![
            crossing(0, ParticleType::Neutron),
            crossing(3, ParticleType::Photon),
            crossing(3, ParticleType::Neutron),
        ]);
        let arrow = SurfaceSource::from_arrow_bytes(&s.to_arrow_bytes().unwrap()).unwrap();
        let json: SurfaceSource =
            serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        // The digest is over every field.
        assert_eq!(arrow.digest, s.digest);
        assert_eq!(json.digest, s.digest);
        assert_eq!(arrow.histories(), 10);
        assert!(arrow.emits(ParticleType::Photon));
        let unsorted = source(vec![
            crossing(3, ParticleType::Neutron),
            crossing(0, ParticleType::Neutron),
        ]);
        assert!(SurfaceSource::from_arrow_bytes(&unsorted.to_arrow_bytes().unwrap()).is_err());
        assert!(SurfaceSource::from_arrow_bytes(b"not arrow").is_err());
    }

    #[test]
    fn a_history_starts_from_its_own_particles_and_replays_keep_their_weight() {
        let s = source(vec![
            crossing(2, ParticleType::Neutron),
            crossing(5, ParticleType::Neutron),
            crossing(5, ParticleType::Photon),
        ]);
        assert_eq!(s.births(3, 1, 7).count(), 0);
        let births: Vec<_> = s.births(5, 4, 7).collect();
        assert_eq!(births.len(), 8);
        assert!((births.iter().map(|(p, _)| p.weight).sum::<f64>() - 1.0).abs() < 1e-12);
        let seeds: std::collections::HashSet<_> = births.iter().map(|(_, s)| s).collect();
        assert_eq!(seeds.len(), 8);
        assert_eq!(s.budget(None), (10, 1));
        assert_eq!(s.budget(Some(4)), (4, 1));
        assert_eq!(s.budget(Some(25)), (10, 3));
    }
}
