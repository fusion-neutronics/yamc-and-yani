//! The model's tallies as the kernels score them: checked, split into one
//! single-score, single-nuclide entry each, and packed into flat buffers.

use std::sync::Arc;

use yamc_gpu::common::tallies::{
    efunc_table_len, per_mt_fixed_point_scales, windowed_fixed_point_scale, TalliesPack,
    TallyVarianceMode, DEFAULT_FIXED_POINT_SCALE, KERMA_FIXED_POINT_SCALE, MESH_CYLINDRICAL,
    MESH_NONE, MESH_RECT_ROWMAJOR, NOT_IN_TALLY, SCORE_CURRENT, SCORE_FLUX, SCORE_PER_MT,
    SCORE_TOTAL,
};
use yamc_gpu::neutron::transport::per_history_spill_cap;
use yamc_particle::particle::ParticleType;
use yamc_tallies::filter::Filter;
use yamc_tallies::mt::Mt;
use yamc_tallies::tally::{Score, Tally};

use super::error::GpuDispatchError;
use crate::geometry::backend::GeometryKind;
use crate::geometry::Geometry;
use crate::model::Model;

pub(super) fn csg_geometry(model: &Model) -> &Geometry {
    // `supported_geometry` already validated geometry is CSG; this
    // unwrap matches that invariant. Mesh geometry is rejected
    // earlier in the call chain.
    match &model.geometry {
        GeometryKind::Csg(g) => g,
        #[cfg(feature = "mesh")]
        GeometryKind::Mesh(_) => unreachable!("mesh geometry rejected by supported_geometry"),
    }
}

/// Validated entry per (tally, score, nuclide bin). We resolve the score
/// discriminant once, when validating, so the pack-build and writeback
/// paths don't have to re-match the score enum.
///
/// A tally carrying several scores or nuclide bins contributes one entry per
/// (score, nuclide bin), all consecutive, score-major, in the tally's order.
/// The kernel therefore never has to know about multi-score or per-nuclide
/// tallies: every pack entry is a single-score, single-nuclide tally of
/// exactly the shape it already handles. `score` is the OUTERMOST dimension of
/// the CPU's 7D bin layout, with a stride equal to the whole remaining block
/// (see [`Tally::get_bin_index_7d`]), so a tally's bin array is its scores'
/// blocks concatenated in score order, and each block is the sum of its
/// nuclide entries, which write disjoint bins.
#[derive(Debug)]
pub(super) struct ValidatedTally<'a> {
    pub(super) index: usize,
    pub(super) tally: &'a Tally,
    /// Which of `tally.scores` this entry carries, and hence which block of
    /// the tally's bin array it accumulates into.
    pub(super) score_index: usize,
    /// Which of the tally's nuclide bins this entry fills (0 for a tally with
    /// no `nuclides=`).
    pub(super) nuclide_index: usize,
    /// The nuclide of a `NuclideBin::Specific` bin, whose own macroscopic
    /// cross section the entry scores; `None` for the material total.
    nuclide: Option<&'a str>,
    /// An entry that contributes nothing on this pass: a specific nuclide's
    /// bin on the photon pass, since photon data is per element and the CPU
    /// scores nothing into it. Packed with no cell in the tally.
    scores_nothing: bool,
    pub(super) score_kind: u32,
    /// MT number for `SCORE_PER_MT` tallies. `None` for Flux / Total
    /// / Absorption / KERMA-shape tallies that route through the
    /// kernel's fast paths.
    score_mt: Option<i32>,
}

impl ValidatedTally<'_> {
    /// Bins in ONE score's block, i.e. what this entry accumulates: the CPU
    /// layout's stride for the score dimension. `Tally::num_bins()` counts
    /// every score, so a multi-score tally's array is `scores.len()` of these.
    pub(super) fn block_bins(&self) -> usize {
        self.tally.num_bins() / self.tally.scores.len()
    }
}

/// Check every tally against what the kernels score, and list its kernel
/// entries. Anything they would leave out of the answer is refused.
///
/// `expected_particle` is the species the pass transports: a tally filtered to
/// the other one is refused rather than left at zero.
pub(super) fn validate_tallies(
    tallies: &[Arc<Tally>],
    expected_particle: ParticleType,
) -> Result<Vec<ValidatedTally<'_>>, GpuDispatchError> {
    let mut out = Vec::with_capacity(tallies.len());
    for (idx, t) in tallies.iter().enumerate() {
        let t = t.as_ref();

        // Virtual-overlay tally: `multiply_density == false` means
        // "score this response everywhere, decoupled from the cell material".
        // The kernel always folds the cell material's macroscopic XS, so an
        // overlay tally that reached it came back as the plain cell-material
        // score with no diagnostic. Reject instead of silently answering a
        // different question.
        if !t.multiply_density {
            return Err(GpuDispatchError::OverlayTallyUnsupported { tally_index: idx });
        }
        if t.mesh_parts.is_some() {
            return Err(GpuDispatchError::MeshPartsUnsupported { tally_index: idx });
        }
        // The kernels read one energy-function table per tally, and a pass
        // transports one species. A curve per particle needs both.
        if t.get_energy_function_filter()
            .is_some_and(|ef| ef.is_particle_specific())
        {
            return Err(GpuDispatchError::ParticleEnergyFunctionUnsupported { tally_index: idx });
        }

        // Filters: a spatial binner is required -- a CellFilter, a
        // MaterialFilter and/or a MeshFilter, or a SurfaceFilter for a surface
        // current (which then stands alone: the CPU allows no cell, material or
        // mesh beside it). An optional EnergyFilter, an optional
        // EnergyFunctionFilter and an optional `ParticleType` filter matching
        // the pass are accepted (the last just gates on something already
        // true). Anything else -- a mismatched particle filter, an unstructured
        // mesh, a CosineFilter on a surface current, etc. -- rejects.
        let mut have_cell = false;
        let mut have_material = false;
        let mut have_mesh = false;
        let mut have_surface = false;
        let mut have_energy = false;
        let mut found_names: Vec<&'static str> = Vec::new();
        let mut all_filters_supported = true;
        for filter in &t.filters {
            found_names.push(filter.type_name());
            match filter {
                Filter::Cell(_) => have_cell = true,
                Filter::Energy(_) => have_energy = true,
                // Surface filter of a surface current: the spatial binner of
                // a crossing score, mapped onto the kernel's surface order by
                // `build_tallies_pack`.
                Filter::Surface(_) => have_surface = true,
                // Material filter. A cell's material is fixed for
                // the run, so the material bin is a function of the cell index
                // exactly like the cell bin: `build_tallies_pack` folds both
                // into the kernel's single spatial `cell_to_bin` dimension.
                Filter::Material(_) => have_material = true,
                // Energy-function filter (`energy_function=` /
                // `dose_coefficients=`). Deliberately NOT counted
                // as a spatial binner below: it is a multiplicative weight on
                // the score plus an out-of-range gate, contributing no bins
                // (`Filter::num_bins() == 1`). The kernel evaluates the
                // precomputed cubic spline the CPU already solved, so both
                // backends interpolate identically.
                Filter::EnergyFunction(_) => {}
                // A `ParticleType` filter matching the pass is accepted -- the
                // kernel already transports only that species, so it just gates
                // on something already true.
                Filter::ParticleType(pf) if pf.particle_type == expected_particle => {}
                // Structured-mesh tally filter. Rectangular and cylindrical
                // meshes are all scored by the kernel's per-kind voxel walk.
                Filter::Mesh(_) => {
                    have_mesh = true;
                }
                // N1S `parent_nuclides` filter: only meaningful on the photon
                // pass (decay photons carry a parent-nuclide tag; neutrons do
                // not). The pack builder maps the filter's resolved ids into a
                // per-tally parent-bin dimension; the photon kernel bins each
                // photon by its banked parent id. On a neutron tally it would
                // never match, so restrict it to the photon pass.
                Filter::ParentNuclide(_) if expected_particle == ParticleType::Photon => {
                    // Accepted; handled in build_tallies_pack.
                }
                _ => all_filters_supported = false,
            }
        }
        let cell_binned = have_cell || have_material || have_mesh;
        if !all_filters_supported || cell_binned == have_surface {
            return Err(GpuDispatchError::UnsupportedTallyFilters {
                tally_index: idx,
                found: found_names,
                particle: expected_particle,
            });
        }

        // Estimator: both track-length (default) and collision are
        // supported. The pack builder sets a per-tally `is_collision`
        // flag from `t.estimator`; the kernel scores `weight × score_xs
        // / Σ_t` once per real collision for collision tallies and the
        // per-step `track_length × score_xs × weight` otherwise. No
        // estimator is rejected here.
        // `have_energy` is informational; SCORE_PER_MT and the
        // cell-only path both work, with or without an EnergyFilter.
        let _ = have_energy;

        // Score: exactly one. Flux / total use kernel fast paths (σ_t
        // is computed every step anyway); anything else is a
        // `ReactionRate(mt)` and routes through SCORE_PER_MT with a
        // per-tally slot index into the dispatch's xs_score_per_mt
        // buffer.
        //
        // Absorption (MT 27) deliberately does NOT use the kernel's
        // derived σ_a fast path: that derives σ_a = σ_t − σ_e − Σσ_inel
        // − σ_f, a small residual of large terms, which diverges from
        // the CPU (~1.3×) via catastrophic cancellation plus a
        // different inelastic-MT set. Routing it through
        // SCORE_PER_MT(27) makes it read the same tabulated MT-27
        // reaction the CPU's macroscopic grid is built from, so it
        // matches like elastic / (n,γ) do. The kernel's SCORE_ABSORPTION
        // branch and the derived σ_a remain for the collision-physics
        // sampling (kill-vs-scatter-vs-fission), which is unaffected.
        if t.scores.is_empty() {
            return Err(GpuDispatchError::UnsupportedTallyScore {
                tally_index: idx,
                reason: "tally has no scores".to_string(),
            });
        }
        // A surface filter carries current scores and nothing else, and a
        // current needs a surface filter (as the CPU's tally validation has
        // it); checked here too so the kernel never sees a crossing score
        // without a surface map, or a track-length score with one.
        if let Some(score) = t
            .scores
            .iter()
            .find(|s| matches!(s, Score::Current(_)) != have_surface)
        {
            return Err(GpuDispatchError::UnsupportedTallyScore {
                tally_index: idx,
                reason: if have_surface {
                    format!("a SurfaceFilter tally scores surface currents only, got {score:?}")
                } else {
                    format!("{score:?} is scored on surfaces: give the tally a SurfaceFilter (surfaces=)")
                },
            });
        }
        // Energy filter, if present, must give at least one bin. Checked once
        // per tally, before the per-score expansion below.
        if let Some(ef) = t.filters.iter().find_map(|f| match f {
            Filter::Energy(ef) => Some(ef),
            _ => None,
        }) && ef.bins.len() < 2
        {
            return Err(GpuDispatchError::EnergyBinsTooFew { tally_index: idx });
        }
        // One entry per (score, nuclide bin), score-major, so the kernel only
        // ever sees single-score, single-nuclide tallies. A specific nuclide's
        // entry reads that nuclide's own macroscopic cross section through
        // the per-MT path (MT 1 for `total`). The tally validation has already
        // refused a specific nuclide on a score with no cross section (flux).
        let nuclide_bins: &[yamc_tallies::NuclideBin] = if t.nuclides.is_empty() {
            &[yamc_tallies::NuclideBin::Total]
        } else {
            &t.nuclides
        };
        for (score_index, score) in t.scores.iter().enumerate() {
            let (score_kind, score_mt) = classify_score(score, expected_particle, idx)?;
            for (nuclide_index, bin) in nuclide_bins.iter().enumerate() {
                let entry = match bin {
                    yamc_tallies::NuclideBin::Total => ValidatedTally {
                        index: idx,
                        tally: t,
                        score_index,
                        nuclide_index,
                        nuclide: None,
                        scores_nothing: false,
                        score_kind,
                        score_mt,
                    },
                    yamc_tallies::NuclideBin::Specific(name) => {
                        if expected_particle == ParticleType::Photon {
                            ValidatedTally {
                                index: idx,
                                tally: t,
                                score_index,
                                nuclide_index,
                                nuclide: Some(name.as_str()),
                                scores_nothing: true,
                                score_kind: SCORE_FLUX,
                                score_mt: None,
                            }
                        } else {
                            let Some(mt) = score.mt() else {
                                return Err(GpuDispatchError::UnsupportedTallyScore {
                                    tally_index: idx,
                                    reason: format!(
                                        "a per-nuclide bin needs a score with a cross section, \
                                         got {:?}",
                                        score
                                    ),
                                });
                            };
                            ValidatedTally {
                                index: idx,
                                tally: t,
                                score_index,
                                nuclide_index,
                                nuclide: Some(name.as_str()),
                                scores_nothing: false,
                                score_kind: SCORE_PER_MT,
                                score_mt: Some(mt.as_i32()),
                            }
                        }
                    }
                };
                out.push(entry);
            }
        }
    }
    Ok(out)
}

/// Resolve one score to its kernel discriminant and, for the per-MT path, its
/// ENDF MT. Split out of `validate_tallies` so a multi-score tally classifies
/// each score through exactly the same rules a single-score tally always did.
fn classify_score(
    score: &Score,
    expected_particle: ParticleType,
    idx: usize,
) -> Result<(u32, Option<i32>), GpuDispatchError> {
    Ok(match score {
        Score::Flux(_) => (SCORE_FLUX, None),
        // Surface current, either particle: scored at each crossing, with the
        // direction carried in `score_data` (see `build_tallies_pack`).
        Score::Current(_) => (SCORE_CURRENT, None),
        Score::ReactionRate(rr) if rr.mt == Mt::TOTAL => (SCORE_TOTAL, None),
        // Reaction-rate-by-MT is a neutron score. On the photon path a
        // specific MT is a category error -- a photon does not undergo a
        // neutron reaction -- so reject it rather than silently scoring
        // zero. `ReactionRate(TOTAL)` above stays allowed: it maps to the
        // photon total macroscopic XS via SCORE_TOTAL. For photons use
        // flux, heating, total, or the PhotonXS components.
        Score::ReactionRate(_) if expected_particle == ParticleType::Photon => {
            return Err(GpuDispatchError::UnsupportedTallyScore {
                tally_index: idx,
                reason: "reaction-rate-by-MT is a neutron score; for photons use \
                             flux, heating, total, or the PhotonXS components \
                             coherent/incoherent/photoelectric/pair"
                    .to_string(),
            });
        }
        Score::ReactionRate(rr) => (SCORE_PER_MT, Some(rr.mt.as_i32())),
        // KERMA-shape scores (heating, heating-local,
        // damage-energy) are macroscopic XS lookups by MT --
        // identical to per-MT reaction rates from the kernel's
        // perspective. Production scores (H1..He4) are the same
        // shape using the per-product MT (203..207).
        Score::Heating(_) => (SCORE_PER_MT, Some(Mt::HEATING.as_i32())),
        Score::HeatingLocal(_) => (SCORE_PER_MT, Some(Mt::HEATING_LOCAL.as_i32())),
        Score::DamageEnergy(_) => (SCORE_PER_MT, Some(Mt::DAMAGE_ENERGY.as_i32())),
        Score::Production(p) => (SCORE_PER_MT, Some(p.mt.as_i32())),
        // Photon component XS (coherent/incoherent/photoelectric/
        // pair). Routes through SCORE_PER_MT on the photon path;
        // the photon kernel switches on the MT to read from its
        // already-resident per-component XS arrays (no separate
        // xs_score_per_mt buffer needed -- see
        // `run_on_gpu_photon`). Rejected on the neutron path --
        // the neutron kernel has no machinery for photon MTs.
        Score::PhotonXS(p) if expected_particle == ParticleType::Photon => {
            (SCORE_PER_MT, Some(p.mt().as_i32()))
        }
        Score::Leakage(_) => {
            return Err(GpuDispatchError::UnsupportedTallyScore {
                tally_index: idx,
                reason: "the GPU path does not score leakage yet; run on the CPU".to_string(),
            });
        }
        other => {
            return Err(GpuDispatchError::UnsupportedTallyScore {
                tally_index: idx,
                reason: format!(
                    "expected Flux, ReactionRate, Heating, HeatingLocal, \
                         DamageEnergy, or Production; got {:?}",
                    other
                ),
            });
        }
    })
}

/// One row block of `xs_score_per_mt`: a score MT, and the nuclide whose
/// macroscopic cross section it holds (`None` for the whole material).
type ScoreSlot<'a> = (i32, Option<&'a str>);

/// Distinct score slots across all `SCORE_PER_MT` entries, sorted
/// ascending. The slot index of entry `v` is
/// `score_slots.binary_search(&(v.score_mt.unwrap(), v.nuclide)).unwrap()`.
/// Returned alongside the validated tallies so the dispatch can
/// build the matching `xs_score_per_mt` buffer once per launch.
fn collect_score_mts<'a>(validated: &[ValidatedTally<'a>]) -> Vec<ScoreSlot<'a>> {
    let mut s: Vec<ScoreSlot<'a>> = validated
        .iter()
        .filter(|v| !v.scores_nothing)
        .filter_map(|v| v.score_mt.map(|mt| (mt, v.nuclide)))
        .collect();
    s.sort_unstable();
    s.dedup();
    s
}

/// The MT of each score slot, in slot order: what
/// `per_mt_fixed_point_scales` reads to pick a KERMA-shape scale.
fn slot_mts(score_slots: &[ScoreSlot<'_>]) -> Vec<i32> {
    score_slots.iter().map(|&(mt, _)| mt).collect()
}

/// `Nuclide::urr_stream_key` of `name`, the key the kernel's `urr_meta`
/// carries for its slabs, from the first material that holds its data. A
/// nuclide no material holds has no slab, and gets a key that is still not the
/// whole-material `0`.
fn urr_stream_key(geometry: &Geometry, name: &str) -> u32 {
    geometry
        .materials
        .iter()
        .find_map(|m| m.nuclide_data.get(name))
        .map_or(u32::MAX, |n| n.urr_stream_key())
}

/// Translate the validated tallies into a flat `TalliesPack` for the
/// kernel. Builds the per-tally cell-bin map (every geom cell either
/// indexes into the tally's cell bins or is `NOT_IN_TALLY`), the
/// concatenated log-energy edges, and the output offsets so the
/// kernel can atomic-add into one flat buffer.
fn build_tallies_pack(
    validated: &[ValidatedTally<'_>],
    geometry: &Geometry,
    n_geom_cells: usize,
    score_slots: &[ScoreSlot<'_>],
    per_mt_scales: &[f64],
    windowed: bool,
) -> Result<TalliesPack, GpuDispatchError> {
    let n_tallies = validated.len();
    let mut score_kinds = Vec::with_capacity(n_tallies);
    let mut cell_to_bin = Vec::with_capacity(n_tallies * n_geom_cells);
    let mut n_cells_per_tally = Vec::with_capacity(n_tallies);
    let mut edges_offsets = Vec::with_capacity(n_tallies);
    let mut n_bins_per_tally = Vec::with_capacity(n_tallies);
    let mut log_edges: Vec<f64> = Vec::new();
    let mut out_offsets = Vec::with_capacity(n_tallies + 1);
    let mut score_data = Vec::with_capacity(n_tallies);
    let mut score_mt = Vec::with_capacity(n_tallies);
    let mut score_urr_key = Vec::with_capacity(n_tallies);
    let mut fixed_point_scales = Vec::with_capacity(n_tallies);
    let mut is_collision = Vec::with_capacity(n_tallies);
    // Surface currents score into the bin each names for the crossed surface,
    // over the kernel's deduplicated surface order. The map is built only when
    // some entry is a surface current (the kernels read it only then).
    let kernel_surfaces = super::translate::unique_surfaces(&geometry.cells);
    let any_surface = validated.iter().any(|v| v.score_kind == SCORE_CURRENT);
    let mut surface_to_bin: Vec<u32> = Vec::new();
    let mut n_parent_per_tally = Vec::with_capacity(n_tallies);
    let mut parent_offsets = Vec::with_capacity(n_tallies + 1);
    let mut parent_ids: Vec<u32> = Vec::new();
    let mut n_mesh_per_tally = Vec::with_capacity(n_tallies);
    let mut mesh_kind = Vec::with_capacity(n_tallies);
    let mut mesh_params_offsets = Vec::with_capacity(n_tallies + 1);
    let mut mesh_params: Vec<f64> = Vec::new();
    let mut efunc_offsets = Vec::with_capacity(n_tallies + 1);
    let mut efunc_params: Vec<f64> = Vec::new();
    out_offsets.push(0u32);
    parent_offsets.push(0u32);
    mesh_params_offsets.push(0u32);
    efunc_offsets.push(0u32);

    for v in validated {
        score_kinds.push(v.score_kind);
        let is_surface = v.score_kind == SCORE_CURRENT;
        // Estimator flag: 1 = collision estimator (score
        // `weight × score_xs / Σ_t` once per real collision),
        // 0 = track-length (per-step `d × score_xs × weight`),
        // 2 = surface current (scored per crossing; neither loop runs it).
        is_collision.push(if is_surface {
            yamc_gpu::common::tallies::ESTIMATOR_SURFACE
        } else {
            u32::from(v.tally.estimator == yamc_tallies::Estimator::Collision)
        });
        // Surface-bin map: this entry's bin for each kernel surface, or
        // NOT_IN_TALLY. Every id the filter names must bound some cell, as the
        // CPU's `SurfaceScoring::build` requires.
        let surface_filter = if is_surface {
            v.tally.get_surface_filter()
        } else {
            None
        };
        if let Some(sf) = surface_filter {
            for &id in &sf.surface_ids {
                if !kernel_surfaces
                    .iter()
                    .any(|surface| surface.surface_id == Some(id))
                {
                    return Err(GpuDispatchError::SurfaceNotInGeometry {
                        tally_index: v.index,
                        surface_id: id,
                    });
                }
            }
        }
        if any_surface {
            for surface in &kernel_surfaces {
                let bin = surface_filter
                    .zip(surface.surface_id)
                    .and_then(|(sf, id)| sf.get_bin(id));
                surface_to_bin.push(bin.map_or(NOT_IN_TALLY, |b| b as u32));
            }
        }
        // Per-tally auxiliary integer. SCORE_PER_MT carries the slot
        // index into `xs_score_per_mt`; everyone else gets 0 (ignored
        // by the kernel for non-PER_MT scores).
        let slot_index = v
            .score_mt
            .and_then(|mt| score_slots.binary_search(&(mt, v.nuclide)).ok());
        // A surface current carries which crossings count instead.
        let current_direction = match &v.tally.scores[v.score_index] {
            Score::Current(c) if is_surface => Some(match c.direction {
                yamc_tallies::CurrentDirection::Above => yamc_gpu::common::tallies::CURRENT_ABOVE,
                yamc_tallies::CurrentDirection::Below => yamc_gpu::common::tallies::CURRENT_BELOW,
                yamc_tallies::CurrentDirection::Net => yamc_gpu::common::tallies::CURRENT_NET,
            }),
            _ => None,
        };
        score_data.push(current_direction.unwrap_or(slot_index.unwrap_or(0) as u32));
        // Raw ENDF MT for the kernel's URR-window scoring fix. Only
        // SCORE_PER_MT tallies carry an MT (capture 102 / absorption 27
        // are the ones affected by URR self-shielding); other score
        // kinds get 0 and the kernel never substitutes.
        score_mt.push(v.score_mt.map_or(0, |mt| mt as u32));
        // A specific nuclide's entry carries its URR stream key, so inside its
        // tables the kernel adds its own band's change rather than swapping in
        // the material's band-sampled macro, as the CPU does.
        score_urr_key.push(v.nuclide.map_or(0, |name| urr_stream_key(geometry, name)));

        // Fixed-point scale. KERMA-shape MTs (heating 301,
        // heating-local 901, damage-energy 444) carry per-step
        // contributions of order 1e6–1e7 eV in actinides, so the
        // default 2^30 scale would overflow the u64 atomic
        // accumulator; use scale 1.0 for those. Other SCORE_PER_MT
        // reaction-rate tallies get a per-MT scale sized from their
        // expected magnitude: tiny high-threshold
        // channels (e.g. Fe56 MT111 `(n,2p)`) need a much larger
        // scale than `2^30` so their `~1e-11` per-collision
        // contribution survives the integer rounding instead of
        // truncating to 0. `per_mt_scales` is indexed by the same
        // slot as `score_mts`; when empty (no per-MT XS data, e.g.
        // the photon path) every per-MT tally falls back to the
        // default. Flux / total / absorption / elastic keep the
        // default scale.
        let scale = match v.score_mt {
            Some(301) | Some(901) | Some(444) => KERMA_FIXED_POINT_SCALE,
            Some(_) => slot_index
                .and_then(|slot| per_mt_scales.get(slot).copied())
                .unwrap_or(DEFAULT_FIXED_POINT_SCALE),
            None => DEFAULT_FIXED_POINT_SCALE,
        };
        fixed_point_scales.push(if windowed {
            windowed_fixed_point_scale(scale)
        } else {
            scale
        });

        // Spatial-bin map. The kernel has one spatial dimension per tally
        // (`cell_to_bin`, indexed by geometry cell), and BOTH the CellFilter
        // and the MaterialFilter are constant per geometry cell -- a cell's
        // material does not change during the run -- so the two are folded into
        // it as the product bin `cell_bin * n_material_bins + material_bin`
        // That product is exactly the CPU's flat stride for the
        // pair: `get_bin_index_7d` contributes
        // `cell_bin * stride_material + material_bin * stride_nuclide` with
        // `stride_material = n_material_bins * stride_nuclide`, so the
        // writeback (`accumulate_kernel_tally`) divides the spatial bin back
        // out and the kernel needs no material machinery of its own.
        //
        // A cell outside either filter is `NOT_IN_TALLY`, matching the CPU,
        // where a missing cell bin or material bin skips the score outright.
        // A tally with neither filter (e.g. a bare `Tally(mesh=...)`) is
        // spatially unfiltered: every geometry cell maps to bin 0, so the mesh
        // (voxel) dimension is the only spatial binner, matching the CPU's
        // num_cell_bins == 1.
        let cell_filter = v.tally.get_cell_filter();
        let material_filter = v.tally.get_material_filter();
        if let Some(cf) = cell_filter {
            for &id in &cf.cell_ids {
                if !geometry.cells.iter().any(|c| c.cell_id == Some(id)) {
                    return Err(GpuDispatchError::CellNotInGeometry {
                        tally_index: v.index,
                        cell_id: id,
                    });
                }
            }
        }
        // A material id the geometry never uses is NOT an error here: the CPU
        // simply leaves that bin at zero, and diverging would make the same
        // model legal on one backend and not the other.
        let n_material_bins = material_filter.map(|mf| mf.num_bins()).unwrap_or(1) as u32;
        let n_cell_bins = cell_filter.map(|cf| cf.cell_ids.len()).unwrap_or(1) as u32;
        for cell in &geometry.cells {
            let cell_bin = match cell_filter {
                Some(cf) => cell.cell_id.and_then(|id| cf.get_bin(id)),
                None => Some(0),
            };
            let material_bin = match material_filter {
                Some(mf) => {
                    let material_id = geometry
                        .material_for(cell)
                        .and_then(|m| m.get_material_id());
                    mf.get_bin(material_id)
                }
                None => Some(0),
            };
            let bin = match (cell_bin, material_bin) {
                // A surface current is in no cell: it scores at crossings only.
                (Some(c), Some(m)) if !v.scores_nothing && !is_surface => {
                    c as u32 * n_material_bins + m as u32
                }
                _ => NOT_IN_TALLY,
            };
            cell_to_bin.push(bin);
        }
        // The output block's spatial dimension: surface bins for a surface
        // current, else the folded cell x material bins.
        let n_cells = match surface_filter {
            Some(sf) => sf.surface_ids.len() as u32,
            None => n_cell_bins * n_material_bins,
        };
        n_cells_per_tally.push(n_cells);

        // Energy bins. Cell-only tallies collapse to one bin spanning
        // [-∞, +∞] so the kernel always accumulates into bin 0.
        edges_offsets.push(log_edges.len() as u32);
        let bin_edges: Vec<f64> = match v.tally.filters.iter().find_map(|f| match f {
            Filter::Energy(ef) => Some(ef),
            _ => None,
        }) {
            Some(ef) => ef.bins.iter().map(|e| e.ln()).collect(),
            None => vec![f64::NEG_INFINITY, f64::INFINITY],
        };
        let n_bins = (bin_edges.len() - 1) as u32;
        log_edges.extend(bin_edges);
        n_bins_per_tally.push(n_bins);

        // N1S `parent_nuclides` dimension. A tally without a parent filter
        // collapses to n_parent == 1 (parent_bin 0), byte-identical to a run
        // without the parent dimension. A parent-filtered photon tally gets one
        // bin per resolved id, in filter order; the kernel maps a photon's
        // banked parent id to a bin by linear scan over these ids (matching the
        // CPU `ParentNuclideFilter::get_bin`). The ids must be resolved against
        // the same registry N1S precompute used (see
        // `prepare_decay_photon_data_for_gpu`); an unresolved filter yields zero
        // ids and contributes nothing.
        let n_ids_pushed = match v.tally.get_parent_nuclide_filter() {
            Some(pnf) => {
                let ids = pnf.resolved_ids();
                for id in &ids {
                    parent_ids.push(id.get() as u32);
                }
                ids.len() as u32
            }
            None => 0,
        };
        // n_parent collapses to 1 when there is no filter (or an empty/
        // unresolved one), keeping the flat index byte-identical.
        let n_parent = n_ids_pushed.max(1);
        n_parent_per_tally.push(n_parent);
        let parent_prev = *parent_offsets.last().unwrap();
        parent_offsets.push(parent_prev + n_ids_pushed);

        // Mesh (voxel) dimension. A tally without a MeshFilter
        // collapses to n_mesh == 1 (voxel_bin 0), byte-identical to a run
        // without mesh support. A mesh tally carries the mesh's storage size
        // (num_bins) and a packed geometry descriptor the kernel walks per
        // step. Mesh is the innermost flat dimension (stride 1).
        let n_mesh = match v.tally.get_mesh_filter() {
            Some(mf) => build_mesh_descriptor(mf, &mut mesh_kind, &mut mesh_params),
            None => {
                mesh_kind.push(MESH_NONE);
                1
            }
        };
        n_mesh_per_tally.push(n_mesh);
        mesh_params_offsets.push(mesh_params.len() as u32);

        // Energy-function table (`energy_function=` / `dose_coefficients=`).
        // Note this adds NO factor to `out_offsets` below: the
        // filter reports `num_bins() == 1`, so it multiplies the value rather
        // than widening the output block. A tally without one leaves an empty
        // range, which is how the kernel detects its absence.
        //
        // The interval words are the ones `EnergyFunctionFilter::new` already
        // computed on the host, so the kernel applies the same rule rather
        // than re-deriving (or approximating) the fit.
        if let Some(ef) = v.tally.get_energy_function_filter() {
            let energies = ef.energy();
            let coeffs = ef.interval_coeffs();
            debug_assert_eq!(coeffs.len(), energies.len() - 1);
            efunc_params.reserve(efunc_table_len(energies.len()));
            efunc_params.push(energies.len() as f64);
            efunc_params.push(ef.interpolation().mode_word());
            efunc_params.extend_from_slice(energies);
            for c in coeffs {
                efunc_params.extend_from_slice(c);
            }
        }
        efunc_offsets.push(efunc_params.len() as u32);

        let prev = *out_offsets.last().unwrap();
        out_offsets.push(prev + n_cells * n_parent * n_bins * n_mesh);
    }

    Ok(TalliesPack {
        score_kinds,
        cell_to_bin,
        n_cells_per_tally,
        edges_offsets,
        n_bins_per_tally,
        log_edges,
        out_offsets,
        score_data,
        score_mt,
        score_urr_key,
        fixed_point_scales,
        is_collision,
        surface_to_bin,
        n_parent_per_tally,
        parent_offsets,
        parent_ids,
        n_mesh_per_tally,
        mesh_kind,
        mesh_params_offsets,
        mesh_params,
        efunc_offsets,
        efunc_params,
    })
}

/// Pack a mesh tally's geometry descriptor into `mesh_params` (all `f64`) and
/// push its kind discriminant, returning the mesh's storage size (voxel bin
/// count). Mirrors the CPU `MeshFilter` layout the kernel walks per step.
///
/// Rectangular and cylindrical meshes are both packed here and scored by the
/// kernel's matching per-kind voxel walk.
fn build_mesh_descriptor(
    mf: &yamc_tallies::MeshFilter,
    mesh_kind: &mut Vec<u32>,
    mesh_params: &mut Vec<f64>,
) -> u32 {
    match mf.kind() {
        yamc_tallies::MeshKind::Rectangular(m) => {
            mesh_kind.push(MESH_RECT_ROWMAJOR);
            let ll = m.lower_left();
            let ur = m.upper_right();
            let w = m.width();
            let shape = m.shape();
            // lower_left[3], upper_right[3], inv_width[3], width[3], shape[3]
            // (shape as f64). upper_right packed explicitly for bit-exact bounds.
            mesh_params.extend_from_slice(&ll);
            mesh_params.extend_from_slice(&ur);
            mesh_params.extend_from_slice(&[1.0 / w[0], 1.0 / w[1], 1.0 / w[2]]);
            mesh_params.extend_from_slice(&w);
            mesh_params.extend_from_slice(&[shape[0] as f64, shape[1] as f64, shape[2] as f64]);
            m.num_voxels() as u32
        }
        yamc_tallies::MeshKind::Cylindrical(m) => {
            mesh_kind.push(MESH_CYLINDRICAL);
            let o = m.origin();
            let r = m.r_grid();
            let phi = m.phi_grid();
            let z = m.z_grid();
            let shape = m.shape(); // [nr, nphi, nz]
            let full_phi = m.full_phi();
            // Header: origin[3], nr, nphi, nz, full_phi.
            mesh_params.extend_from_slice(&o);
            mesh_params.push(shape[0] as f64);
            mesh_params.push(shape[1] as f64);
            mesh_params.push(shape[2] as f64);
            mesh_params.push(if full_phi { 1.0 } else { 0.0 });
            // Grids: r, r^2, phi, z (r^2 recomputed to match the CPU's
            // precomputed r_grid_sq; IEEE multiply is deterministic).
            mesh_params.extend_from_slice(r);
            mesh_params.extend(r.iter().map(|x| x * x));
            mesh_params.extend_from_slice(phi);
            mesh_params.extend_from_slice(z);
            m.num_bins() as u32
        }
    }
}

/// Build the macroscopic per-MT score-XS buffer the kernel's
/// `SCORE_PER_MT` path indexes into. Layout is material-major:
/// `xs_score_per_mt[mat * n_score_mts * n_grid + slot * n_grid + ie]`.
/// A slot for the whole material sums every nuclide in it; a slot for one
/// nuclide holds only that nuclide's `N_n * sigma_n`, and zero in a material
/// without it. Empty slice returned if no tally needs per-MT scoring.
fn build_xs_score_per_mt(
    materials: &[Arc<yamc_materials::material::Material>],
    score_slots: &[ScoreSlot<'_>],
    log_energy_grid: &[f64],
    n_material_slots: usize,
) -> Result<Vec<f64>, GpuDispatchError> {
    if score_slots.is_empty() {
        return Ok(Vec::new());
    }
    // The kernel uses log-energy for indexing; the per-MT extractor
    // wants linear-energy. Convert once.
    let energy_grid: Vec<f64> = log_energy_grid.iter().map(|x| x.exp()).collect();

    let n_grid = energy_grid.len();
    let n_mts = score_slots.len();
    let mut out = Vec::with_capacity(materials.len() * n_mts * n_grid);
    // Slots grouped by nuclide (`None` = the whole material), so each group's
    // MTs are extracted in one pass over its nuclides.
    let mut groups: Vec<(Option<&str>, Vec<usize>)> = Vec::new();
    for (slot, &(_, nuclide)) in score_slots.iter().enumerate() {
        match groups.iter_mut().find(|(n, _)| *n == nuclide) {
            Some((_, slots)) => slots.push(slot),
            None => groups.push((nuclide, vec![slot])),
        }
    }

    for material in materials {
        let atoms_per_bcm = material
            .get_atoms_per_barn_cm()
            .unwrap_or_else(|e| panic!("{e}"));
        let mat_name = material
            .name
            .clone()
            .unwrap_or_else(|| format!("material_{:?}", material.get_material_id()));
        let mut weighted: Vec<(&yamc_nuclide::Nuclide, f64)> = Vec::new();
        let mut names: Vec<&str> = Vec::new();
        for (name, density) in &atoms_per_bcm {
            let Some(nuclide_arc) = material.nuclide_data.get(name) else {
                return Err(GpuDispatchError::Translate(
                    super::error::GpuTranslateError::NoLoadedTemperature {
                        nuclide: name.clone(),
                        material: mat_name.clone(),
                    },
                ));
            };
            weighted.push((nuclide_arc.as_ref(), *density));
            names.push(name.as_str());
        }
        let mut rows = vec![0.0_f64; n_mts * n_grid];
        for (nuclide, slots) in &groups {
            let (member_names, members): (Vec<&str>, Vec<(&yamc_nuclide::Nuclide, f64)>) =
                match nuclide {
                    None => (names.clone(), weighted.clone()),
                    Some(name) => names
                        .iter()
                        .zip(&weighted)
                        .filter(|(n, _)| **n == *name)
                        .map(|(n, w)| (*n, *w))
                        .unzip(),
                };
            if members.is_empty() {
                continue;
            }
            // Each member's thermal-table override, so an elastic or total
            // score sees a bound nuclide's bound cross section, as on the CPU.
            let thermal = super::translate::thermal_overrides(material, &member_names, &weighted);
            let mts: Vec<i32> = slots.iter().map(|&slot| score_slots[slot].0).collect();
            let xs = yamc_gpu::extract_score_xs_per_mt(
                &members,
                material.temperature(),
                &mts,
                &energy_grid,
                &thermal,
            )
            .map_err(|e| {
                GpuDispatchError::Translate(
                    super::error::GpuTranslateError::CellRegionUnsupported {
                        cell_id: None,
                        reason: format!("score-MT XS extraction for `{mat_name}`: {e}"),
                    },
                )
            })?;
            for (k, &slot) in slots.iter().enumerate() {
                rows[slot * n_grid..(slot + 1) * n_grid]
                    .copy_from_slice(&xs[k * n_grid..(k + 1) * n_grid]);
            }
        }
        out.extend(rows);
    }

    // Pad an all-zero score row per synthetic void material slot (a
    // void cell scores 0 for every reaction MT). `n_material_slots`
    // is the material-row count the kernel sees (real materials +
    // any void slot); `materials` covers only the real ones.
    debug_assert!(n_material_slots >= materials.len());
    let n_void = n_material_slots - materials.len();
    out.extend(std::iter::repeat_n(0.0, n_void * n_mts * n_grid));

    debug_assert_eq!(out.len(), n_material_slots * n_mts * n_grid);
    Ok(out)
}

/// Macroscopic total cross section per material on the SAME grid and in
/// the same material order as `xs_score_per_mt`, laid out
/// `[material × n_grid]`. This is the anchor `per_mt_fixed_point_scales`
/// divides each per-MT curve by.
///
/// Reuses `build_xs_score_per_mt` with the single score MT 1 (total), so
/// the totals come from exactly the same per-material nuclide + density
/// weighting and the same `total_xs_at` accounting the score curves do:
/// a per-MT curve and the total it is divided by are then guaranteed
/// consistent point for point. Returns an empty vec when there are no
/// per-MT tallies (nothing to scale).
fn build_sigma_t_score_grid(
    materials: &[Arc<yamc_materials::material::Material>],
    score_slots: &[ScoreSlot<'_>],
    log_energy_grid: &[f64],
    n_material_slots: usize,
) -> Result<Vec<f64>, GpuDispatchError> {
    if score_slots.is_empty() {
        return Ok(Vec::new());
    }
    build_xs_score_per_mt(
        materials,
        &[(MT_TOTAL, None)],
        log_energy_grid,
        n_material_slots,
    )
}

/// ENDF MT 1 -- the total cross section, used as the per-MT fixed-point
/// scale anchor.
const MT_TOTAL: i32 = 1;

/// `(neutron-only tallies, photon-only tallies, dual tallies)` from
/// [`classify_coupled_tallies`]. Dual tallies are scored by both passes.
pub(super) type CoupledTallyGroups = (Vec<Arc<Tally>>, Vec<Arc<Tally>>, Vec<Arc<Tally>>);

/// Does an unfiltered (all-particle) score need the photon pass added to the
/// neutron pass, or is the neutron pass already the all-particle answer?
///
/// Flux and total interact with both species; heating is the neutron + photon
/// sum. A specific reaction MT / production / damage-energy gets no photon
/// contribution, so the neutron-pass score already IS the all-particle total.
fn score_needs_photon_pass(score: &Score) -> bool {
    match score {
        Score::Flux(_) => true,
        Score::ReactionRate(rr) => rr.mt == Mt::TOTAL,
        // Unfiltered (all-particle) heating is the neutron + photon sum: the
        // neutron pass scores neutron heating, the photon sub-pass scores photon
        // heating (both with the per-estimator CPU convention -- track-length
        // KERMA, collision analog deposit), and the dual fold sums them.
        Score::Heating(_) | Score::HeatingLocal(_) => true,
        // Neutrons and photons both cross surfaces, and the CPU counts every
        // crossing into an unfiltered surface current, so it is the dual sum.
        Score::Current(_) => true,
        _ => false,
    }
}

/// Classify a coupled-run model's tallies into the neutron-pass set, the
/// photon-pass set, and the DUAL set (scored by BOTH passes and summed).
///
/// A tally's `ParticleType` filter selects which particles it scores. **A
/// tally with NO particle filter means ALL particles** -- in a coupled
/// neutron->photon run its flux / total-interaction rate is the SUM of the
/// neutron and photon contributions (the same total-particle quantity the
/// CPU reports). Such unfiltered Flux / total tallies go in `dual` and
/// are scored by the neutron kernel AND the photon sub-pass, then summed per
/// batch.
///
/// Routing:
/// - `ParticleType(Photon)` filter -> photon pass only.
/// - `ParticleType(Neutron)` filter -> neutron pass only.
/// - no particle filter (ALL particles):
///   - Flux or total `ReactionRate` -> `dual` (neutron + photon, summed).
///   - a specific reaction MT / production / damage-energy -> neutron pass
///     only: photons contribute zero to a neutron reaction channel, so the
///     single-pass neutron score already IS the all-particle total.
///   - Heating / HeatingLocal -> `dual` (neutron + photon, summed): the
///     all-particle total is the neutron heating (neutron pass) plus the photon
///     heating (photon sub-pass), the same neutron + photon sum the CPU coupled
///     path reports. Both passes score the heating tally with the per-estimator
///     CPU convention (track-length KERMA, collision analog deposit), so the
///     per-batch sum matches the CPU.
///
/// Each returned `Tally` is the same `Arc` from the model. The caller appends
/// `dual` to BOTH the neutron and photon pass lists, so dual tallies validate
/// against each particle type and are scored by each kernel.
pub(super) fn classify_coupled_tallies(
    tallies: &[Arc<Tally>],
) -> Result<CoupledTallyGroups, GpuDispatchError> {
    let mut neutron = Vec::new();
    let mut photon = Vec::new();
    let mut dual = Vec::new();
    for (idx, t) in tallies.iter().enumerate() {
        let is_photon = t.filters.iter().any(
            |f| matches!(f, Filter::ParticleType(pf) if pf.particle_type == ParticleType::Photon),
        );
        let is_neutron = t.filters.iter().any(
            |f| matches!(f, Filter::ParticleType(pf) if pf.particle_type == ParticleType::Neutron),
        );
        if is_photon {
            photon.push(Arc::clone(t));
        } else if is_neutron {
            neutron.push(Arc::clone(t));
        } else {
            // Unfiltered = ALL particles. The scores decide whether the
            // all-particle total actually needs the photon contribution.
            //
            // Routing is per TALLY (a dual tally is appended to BOTH pass lists
            // and its two contributions summed), so every score on one unfiltered
            // tally has to want the same answer. When they disagree -- e.g.
            // `[flux, (n,gamma)]`, where flux needs the photon pass and the
            // capture rate does not -- there is no single correct routing, and
            // guessing would silently drop the photon half of the flux or score
            // a neutron MT on the photon pass. Reject with the two ways out
            // The CPU has no such constraint: it scores each
            // particle into whichever scores apply as it goes.
            let mut want = t.scores.iter().map(score_needs_photon_pass);
            let first = want.next().unwrap_or(false);
            if !want.all(|w| w == first) {
                let names: Vec<String> =
                    t.scores.iter().map(|s| format!("{:?}", s.kind())).collect();
                return Err(GpuDispatchError::UnsupportedTallyScore {
                    tally_index: idx,
                    reason: format!(
                        "on a coupled (neutron + photon) run, an all-particle tally's scores \
                         must agree on whether the photon pass contributes, but this tally \
                         mixes both kinds ({}). Add a `particle=` filter to say which species \
                         you mean, or split it into one tally per kind",
                        names.join(", ")
                    ),
                });
            }
            if first {
                dual.push(Arc::clone(t));
            } else {
                neutron.push(Arc::clone(t));
            }
        }
    }
    Ok((neutron, photon, dual))
}

/// How many `validated` entries (and kernel pack entries) one tally becomes:
/// one per (score, nuclide bin). See [`ValidatedTally`].
pub(super) fn kernel_entries(tally: &Tally) -> usize {
    tally.scores.len() * tally.num_nuclide_bins()
}

/// The cross sections of the reactions `validated` scores by MT, on the
/// kernel's energy grid, and how finely each is counted.
pub(super) struct ReactionScores<'a> {
    slots: Vec<ScoreSlot<'a>>,
    /// Laid out as [`build_xs_score_per_mt`] says. Empty with no such score.
    pub(super) cross_sections: Vec<f64>,
    /// Fixed-point scale of each slot, from its largest share of the
    /// macroscopic total: a high-threshold reaction rate does not truncate to
    /// 0, and the integer accumulator stays inside the total tally's envelope.
    scales: Vec<f64>,
}

impl<'a> ReactionScores<'a> {
    pub(super) fn new(
        geometry: &Geometry,
        validated: &[ValidatedTally<'a>],
        log_energy_grid: &[f64],
        n_material_slots: usize,
    ) -> Result<Self, GpuDispatchError> {
        let slots = collect_score_mts(validated);
        let materials = &geometry.materials;
        let cross_sections =
            build_xs_score_per_mt(materials, &slots, log_energy_grid, n_material_slots)?;
        let totals =
            build_sigma_t_score_grid(materials, &slots, log_energy_grid, n_material_slots)?;
        let scales = per_mt_fixed_point_scales(
            &slot_mts(&slots),
            &cross_sections,
            &totals,
            n_material_slots,
            log_energy_grid.len(),
        );
        Ok(ReactionScores {
            slots,
            cross_sections,
            scales,
        })
    }
}

/// The tallies one kernel scores, packed for it.
pub(super) struct PassTallies {
    pub(super) pack: TalliesPack,
    /// The fixed-point scale of each flat bin.
    pub(super) bin_scales: Vec<f64>,
    /// Whether the kernel scores each event straight into the source's row
    /// rather than collecting a history's bins first, as a mesh tally needs:
    /// a history crosses more voxels than the collected list holds.
    pub(super) direct: bool,
}

impl PassTallies {
    /// `reactions` is `None` for the photon kernel, which switches on the MT
    /// itself to read the photon cross sections it already holds.
    pub(super) fn new(
        validated: &[ValidatedTally<'_>],
        geometry: &Geometry,
        n_cells: usize,
        reactions: Option<&ReactionScores<'_>>,
        windowed: bool,
    ) -> Result<Self, GpuDispatchError> {
        let (slots, scales) = reactions.map_or((&[][..], &[][..]), |r| (&r.slots, &r.scales));
        let mut pack = if validated.is_empty() {
            // The kernels bind no empty buffer; nothing reads this bin back.
            TalliesPack::dummy_single_bin(n_cells as u32)
        } else {
            build_tallies_pack(validated, geometry, n_cells, slots, scales, windowed)?
        };
        if reactions.is_none() {
            for (data, v) in pack.score_data.iter_mut().zip(validated) {
                // A surface current keeps its direction there.
                if v.score_kind != SCORE_CURRENT {
                    *data = v.score_mt.map_or(0, |mt| mt as u32);
                }
            }
        }
        let bin_scales = pack
            .out_offsets
            .windows(2)
            .zip(&pack.fixed_point_scales)
            .flat_map(|(w, &scale)| std::iter::repeat_n(scale, (w[1] - w[0]) as usize))
            .collect();
        Ok(PassTallies {
            direct: pack.mesh_kind.iter().any(|&k| k != MESH_NONE),
            bin_scales,
            pack,
        })
    }

    /// Flat bins over every entry.
    pub(super) fn bins(&self) -> usize {
        self.pack.total_out_len() as usize
    }

    /// Tally words one history takes on the device beyond the bins it keeps in
    /// registers. A `per_source` run has a word for every bin, however few
    /// steps a history may take; the kernel's own per-history sums only need
    /// one for each bin a history can reach.
    pub(super) fn words_per_history(&self, per_source: bool, max_steps: u32) -> usize {
        let steps = if per_source { u32::MAX } else { max_steps };
        per_history_spill_cap(self.bins(), steps, self.pack.n_tallies() as usize)
    }

    /// The variance mode that totals a launch per source particle, over
    /// `sources` of them. `source_idx[i]` is the one the launch's particle `i`
    /// descends from; `None` when they are the source particles themselves.
    pub(super) fn per_source<'i>(
        &self,
        sources: usize,
        source_idx: Option<&'i [u32]>,
    ) -> TallyVarianceMode<'i> {
        let (chunk_sources, total_bins) = (sources as u32, self.bins() as u32);
        if self.direct {
            TallyVarianceMode::PerSourceDirect {
                chunk_sources,
                total_bins,
                source_idx,
            }
        } else {
            TallyVarianceMode::PerSource {
                chunk_sources,
                total_bins,
                source_idx,
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests;
