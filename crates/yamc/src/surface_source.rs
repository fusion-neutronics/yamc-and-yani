//! Splitting a deep problem at a surface: one run records the particles that
//! reach it, another starts from them.
//!
//! A run with [`TransportSettings::record_surfaces`] stops every particle at
//! its first crossing of one of those surfaces and keeps it
//! ([`Model::last_surface_source`]). A model whose source is that recording
//! replays it history by history, over the whole geometry: what the two runs
//! score adds up to the one-piece answer, in expectation, wherever the
//! surface is. Particles that come back through the surface belong to the
//! second run, which transports them like any other.
//!
//! Replay history `i` starts every particle recorded history `i` sent through,
//! so a tally's mean is per source particle of the recording run and its
//! standard error is that of the recording's independent histories. Starting
//! each particle several times ([`SurfaceSource::with_replays`]) lowers the
//! noise the second run adds, never the recording's own, and does so inside
//! the one history so that the error says as much.

use crate::geometry::backend::GeometryKind;
use crate::model::{Model, TrackingMode, TransportSettings};
use crate::mpi_context::MpiContext;
use std::borrow::Cow;
use std::sync::Arc;
use yamc_particle::ParticleType;
use yamc_source::surface_source::{RecordedParticle, SurfaceSource};

/// Numbers one recorded particle is flattened to.
const FIELDS: usize = 11;

/// `(history, particle)` as numbers, the history's bits first.
fn pack(history: u64, p: &RecordedParticle) -> [f64; FIELDS] {
    let [x, y, z] = p.position;
    let [u, v, w] = p.direction;
    [
        history as f64,
        f64::from(u8::from(p.particle_type == ParticleType::Photon)),
        x,
        y,
        z,
        u,
        v,
        w,
        p.energy,
        p.weight,
        p.band.unwrap_or(f64::NAN),
    ]
}

fn unpack(n: &[f64]) -> (u64, RecordedParticle) {
    let particle = RecordedParticle {
        particle_type: if n[1] == 0.0 {
            ParticleType::Neutron
        } else {
            ParticleType::Photon
        },
        position: [n[2], n[3], n[4]],
        direction: [n[5], n[6], n[7]],
        energy: n[8],
        weight: n[9],
        band: (!n[10].is_nan()).then_some(n[10]),
    };
    (n[0] as u64, particle)
}

/// Every number a recording holds, for its digest.
pub(crate) fn flatten(source: &SurfaceSource) -> impl Iterator<Item = f64> + '_ {
    source.iter().flat_map(|(h, p)| pack(h, p))
}

/// The highest energy of a recording's neutrons, 0 without any.
pub(crate) fn highest_neutron_energy(source: &SurfaceSource) -> f64 {
    source
        .particles()
        .iter()
        .filter(|p| p.particle_type == ParticleType::Neutron)
        .map(|p| p.energy)
        .fold(0.0, f64::max)
}

/// The recorded particles of every rank, on every rank.
pub(crate) fn gather(
    mpi_ctx: &MpiContext,
    local: Vec<(u64, RecordedParticle)>,
) -> Vec<(u64, RecordedParticle)> {
    let ranks = mpi_ctx.size() as usize;
    if ranks <= 1 {
        return local;
    }
    let mut counts = mpi_ctx
        .gather_u64(&[local.len() as u64], 0)
        .unwrap_or_else(|| vec![0; ranks]);
    mpi_ctx.broadcast_u64(&mut counts, 0);
    // The gather takes slices of one length: each rank's is padded to the
    // longest.
    let longest = counts.iter().copied().max().unwrap_or(0) as usize * FIELDS;
    if longest == 0 {
        return Vec::new();
    }
    let mut mine: Vec<f64> = local.iter().flat_map(|(h, p)| pack(*h, p)).collect();
    mine.resize(longest, 0.0);
    let mut all = mpi_ctx
        .gather_f64(&mine, 0)
        .unwrap_or_else(|| vec![0.0; longest * ranks]);
    mpi_ctx.broadcast_f64(&mut all, 0);
    all.chunks_exact(longest)
        .zip(&counts)
        .flat_map(|(rank, &n)| {
            rank.as_chunks::<FIELDS>()
                .0
                .iter()
                .take(n as usize)
                .map(|n| unpack(n))
                .collect::<Vec<_>>()
        })
        .collect()
}

impl Model {
    /// The recording the model replays, when that is its source.
    pub fn recorded_source(&self) -> Option<&Arc<SurfaceSource>> {
        self.sources.iter().find_map(|s| s.recorded())
    }

    /// `settings` with no more histories than the model's recording holds:
    /// all of them when no number is asked for.
    pub(crate) fn limited_to_recording<'s>(
        &self,
        settings: &'s TransportSettings,
    ) -> Result<Cow<'s, TransportSettings>, String> {
        let Some(recording) = self.recorded_source() else {
            return Ok(Cow::Borrowed(settings));
        };
        if self.sources.len() > 1 {
            return Err(
                "a recorded surface source must be the model's only source: its histories are \
                 those of the run that recorded it"
                    .to_string(),
            );
        }
        if recording.particles().is_empty() {
            return Err(format!(
                "the recorded surface source holds no particles: none of the {} source \
                 particles of the run that recorded it reached the surface",
                recording.source_particles()
            ));
        }
        let recorded = recording.source_particles();
        match settings.total_particles {
            // The passes of a weight window generation only need shapes, not
            // errors, and may go through the recording more than once.
            _ if self.generation_pass => Ok(Cow::Borrowed(settings)),
            Some(n) if n as u64 > recorded => Err(format!(
                "total_particles={n} is more than the {recorded} source particles of the run \
                 that recorded the surface source, and repeating them would make the errors \
                 too small. Use total_particles={recorded} or fewer with more replays \
                 (`SurfaceSource.with_replays`), or record more source particles"
            )),
            Some(_) => Ok(Cow::Borrowed(settings)),
            None => Ok(Cow::Owned(TransportSettings {
                total_particles: Some(recorded as usize),
                ..settings.clone()
            })),
        }
    }

    /// Refuse a recording, or a replay of one, that would not be right.
    pub(crate) fn check_surface_recording(
        &self,
        settings: &TransportSettings,
        shutdown_dose: bool,
    ) -> Result<(), String> {
        let replays = self.recorded_source().is_some();
        if replays && shutdown_dose {
            return Err(
                "simulate_decay_photons does not support a recorded surface source".to_string(),
            );
        }
        if replays && settings.data_uncertainty.is_some() {
            return Err(
                "data_uncertainty does not support a recorded surface source: the first run's \
                 part of the uncertainty is not in it"
                    .to_string(),
            );
        }
        let wanted = &settings.record_surfaces;
        if wanted.is_empty() {
            return Ok(());
        }
        let refuse = |why: &str| Err(format!("record_surfaces {why}"));
        if shutdown_dose || self.use_decay_photons {
            return refuse(
                "does not support shutdown dose runs or use_decay_photons: a recorded photon \
                 does not keep the radionuclide that emitted it",
            );
        }
        if settings.data_uncertainty.is_some() {
            return refuse("does not support data_uncertainty");
        }
        if self.tracking_mode != TrackingMode::Surface {
            return refuse(
                "needs tracking_mode='surface': delta tracking does not stop on surfaces",
            );
        }
        // Without the mesh feature CSG is the only geometry.
        #[cfg_attr(not(feature = "mesh"), allow(clippy::infallible_destructuring_match))]
        let csg = match &self.geometry {
            GeometryKind::Csg(csg) => csg,
            #[cfg(feature = "mesh")]
            GeometryKind::Mesh(_) => {
                return refuse("takes CSG surfaces, and this model's geometry is a mesh")
            }
        };
        let surfaces: Vec<_> = csg
            .cells
            .iter()
            .flat_map(|c| c.region.surfaces_with_sense())
            .map(|(s, _)| s)
            .collect();
        for id in wanted {
            let Some(surface) = surfaces.iter().find(|s| s.surface_id == Some(*id)) else {
                return refuse(&format!(
                    "names surface id {id}, but no cell in the geometry is bounded by it"
                ));
            };
            if surface.boundary != crate::geo::BoundaryType::Transmission {
                return refuse(&format!(
                    "names surface id {id}, whose boundary is {:?}: particles must be able to \
                     cross a recorded surface",
                    surface.boundary
                ));
            }
        }
        Ok(())
    }
}

/// Schema metadata key an Arrow file's recording is described under.
const SAVED_KEY: &str = "yamc_surface_source";

#[derive(serde::Serialize, serde::Deserialize)]
struct Saved {
    source_particles: u64,
    replays: u32,
}

const F64_COLUMNS: [&str; 9] = [
    "x",
    "y",
    "z",
    "u",
    "v",
    "w",
    "energy",
    "weight",
    "resonance_band",
];

/// The recording as an Arrow IPC file, one row per particle.
pub fn to_arrow_bytes(source: &SurfaceSource) -> Result<Vec<u8>, String> {
    use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    let saved = Saved {
        source_particles: source.source_particles(),
        replays: source.replays(),
    };
    let json = serde_json::to_string(&saved).map_err(|e| e.to_string())?;
    let mut fields = vec![
        Field::new("history", DataType::UInt64, false),
        Field::new("particle", DataType::Utf8, false),
    ];
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(source.iter().map(|(h, _)| h).collect::<UInt64Array>()),
        Arc::new(StringArray::from_iter_values(
            source.particles().iter().map(|p| match p.particle_type {
                ParticleType::Photon => "photon",
                _ => "neutron",
            }),
        )),
    ];
    for (i, name) in F64_COLUMNS.iter().enumerate() {
        fields.push(Field::new(*name, DataType::Float64, false));
        columns.push(Arc::new(
            source
                .particles()
                .iter()
                .map(|p| Some(pack(0, p)[i + 2]))
                .collect::<Float64Array>(),
        ));
    }
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        std::collections::HashMap::from([(SAVED_KEY.to_string(), json)]),
    ));
    let batch = RecordBatch::try_new(schema.clone(), columns).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    let mut writer =
        arrow_ipc::writer::FileWriter::try_new(&mut bytes, &schema).map_err(|e| e.to_string())?;
    writer.write(&batch).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    drop(writer);
    Ok(bytes)
}

/// Read a recording [`to_arrow_bytes`] wrote.
pub fn from_arrow_bytes(bytes: &[u8]) -> Result<SurfaceSource, String> {
    use arrow_array::{Array, Float64Array, StringArray, UInt64Array};
    let reader = arrow_ipc::reader::FileReader::try_new(std::io::Cursor::new(bytes), None)
        .map_err(|e| format!("not an Arrow IPC file: {e}"))?;
    let json = reader
        .schema()
        .metadata()
        .get(SAVED_KEY)
        .cloned()
        .ok_or("the Arrow file holds no surface source")?;
    let saved: Saved =
        serde_json::from_str(&json).map_err(|e| format!("unreadable surface source: {e}"))?;
    let mut particles = Vec::new();
    for batch in reader {
        let batch = batch.map_err(|e| e.to_string())?;
        let missing = |name: &str| format!("the surface source has no usable {name} column");
        let histories = batch
            .column_by_name("history")
            .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
            .ok_or_else(|| missing("history"))?;
        let types = batch
            .column_by_name("particle")
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
            .ok_or_else(|| missing("particle"))?;
        let numbers = F64_COLUMNS
            .iter()
            .map(|name| {
                batch
                    .column_by_name(name)
                    .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                    .ok_or_else(|| missing(name))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for row in 0..batch.num_rows() {
            let photon = match types.value(row) {
                "neutron" => 0.0,
                "photon" => 1.0,
                other => return Err(format!("the surface source holds a {other:?}")),
            };
            let mut n = [0.0; FIELDS];
            n[1] = photon;
            for (to, column) in n[2..].iter_mut().zip(&numbers) {
                *to = column.value(row);
            }
            particles.push((histories.value(row), unpack(&n).1));
        }
    }
    SurfaceSource::new(particles, saved.source_particles)?.with_replays(saved.replays)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recording_survives_its_arrow_file() {
        let p = |particle_type, band| RecordedParticle {
            particle_type,
            position: [1.0, -2.0, 0.1],
            direction: [0.0, 0.6, 0.8],
            energy: 2.5e4,
            weight: 0.3,
            band,
        };
        let source = SurfaceSource::new(
            vec![
                (3, p(ParticleType::Neutron, Some(0.7))),
                (9, p(ParticleType::Photon, None)),
            ],
            100,
        )
        .unwrap()
        .with_replays(4)
        .unwrap();
        assert_eq!(
            from_arrow_bytes(&to_arrow_bytes(&source).unwrap()).unwrap(),
            source
        );
        assert!(from_arrow_bytes(b"no").unwrap_err().contains("Arrow"));
    }
}
