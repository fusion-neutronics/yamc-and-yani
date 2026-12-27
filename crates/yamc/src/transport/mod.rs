//! Self-contained transport / collision free functions.
//!
//! These are the CPU transport-loop helpers extracted verbatim from
//! `model.rs`. They take no `&self` and form the bit-exact source of
//! truth that the GPU/WGSL kernels are hand-ported from, so they are
//! moved here unchanged (including their `#[inline(always)]` and
//! `#[cfg(...)]` attributes). `Model::run_internal` (which stays in
//! `model.rs`) calls into these via `use crate::transport::{...}`.

pub mod debug;

use crate::geo::BoundaryType;
use crate::geometry::backend::{BoundaryHit, GeometryKind, OnSurface};
use crate::geometry::neighbor_lists::NeighborLists;
use crate::track::{TrackEventType, Tracker};
use crate::util::fast_rng::FastRng;
use rand::RngExt;
use std::sync::Arc;
use yamc_element::photon::{
    isotropic_direction, ElementMicroXS, PhotonInteraction, MASS_ELECTRON_EV,
};
use yamc_materials::material::{CollisionData, MacroPhotonXS, Material, PhotonXsCache, UrrMacroXs};
use yamc_nuclide::nuclide::{Nuclide, ReactionType};
use yamc_nuclide::reaction::Reaction;
use yamc_nuclide::reaction_product::AngleEnergyDistribution;
use yamc_particle::particle::ParticleType;
use yamc_physics::gpu::flat::inelastic_flat::InelasticFlatCache;
use yamc_physics::neutron::interaction::rotate_direction_fast;
use yamc_physics::util::bank::ParticleBank;
use yamc_tallies::tally::Tally;
use yani_transmute::TransmutationTallies;

// Debug loggers live in `transport_debug.rs` (alongside the counters /
// env-var gating they share). `is_debug_elastic` / `log_elastic_scatter`
// are called unconditionally (each has a real and a no-op `#[cfg]` variant).
use crate::transport::debug::{is_debug_elastic, log_elastic_scatter};

// The `debug_collision`-tracing loggers are only *called* inside
// `#[cfg(feature = "debug_collision")]` blocks, so gate the import to
// match (otherwise it is unused in the default build).
#[cfg(feature = "debug_collision")]
use crate::transport::debug::{log_collision_distance, log_reaction_selection, log_scatter_result};

// Per-event diagnostic counters used by the photon collision handlers
// when `debug_diagnostics` is on; re-exported from `yamc_physics`.
#[cfg(feature = "debug_diagnostics")]
use yamc_physics::photon_diag;

// Atomic ordering + the global debug counters (which live in
// `transport_debug.rs`) are only referenced inside
// `#[cfg(feature = "debug_runtime")]` blocks.
#[cfg(feature = "debug_runtime")]
use crate::transport::debug::{
    TOTAL_ABSORPTION_REACTIONS, TOTAL_COLLISIONS, TOTAL_FISSION_REACTIONS,
    TOTAL_SCATTERING_REACTIONS, TOTAL_SCATTER_MT2, TOTAL_SCATTER_MT_OTHER,
};
#[cfg(feature = "debug_runtime")]
use std::sync::atomic::Ordering;

mod collision;
mod delta;
mod fission;
mod photon;
pub(crate) mod replica;
mod scatter;
pub(crate) mod scatter_aim;
mod scoring;
mod surface;
mod walk;
mod woodcock;

use crate::surface_source::Zone;
pub(crate) use delta::{cell_mean_chord, transport_particle_woodcock};
use fission::*;
pub(crate) use photon::*;
use scatter::*;
pub(crate) use scoring::*;
pub(crate) use surface::transport_particle;
pub(crate) use walk::Walk;
pub(crate) use woodcock::*;

/// Output of [`sample_distance_to_collision`]. `dist_collision` is
/// always set; `collision_data` is populated only for neutrons (and
/// only when the cell has material), `photon_macro_xs` only for
/// photons. The lifetime `'a` ties the borrowed nuclide-name and
/// nuclide references inside `CollisionData` to the material.
pub(crate) struct CollisionSampling<'a> {
    /// Neutron path: `(distance, nuclide_name, nuclide, urr_random,
    /// nuclide_id)`. `None` for photons or void cells.
    collision_data: Option<CollisionData<'a>>,
    /// Photon path: macroscopic photon XS used to score the photon
    /// track. `None` for neutrons or void cells.
    photon_macro_xs: Option<MacroPhotonXS>,
    /// Sampled distance to the next collision in cm. `f64::INFINITY`
    /// for void cells or vanishing total XS -- the surface-crossing
    /// path will then dominate.
    dist_collision: f64,
}

/// Read-only inputs shared across the transport entry points
/// ([`transport_particle`], [`transport_particle_woodcock`]) and the
/// neutron collision handler (`Walk::neutron_collision`). These are
/// the simulation-level borrows and model flags that are identical for
/// every particle history in a `Model::simulate` call, so they are
/// gathered once at the call site and threaded as a single `&TransportCtx`
/// rather than as a long positional argument list. Mirrors the borrowed
/// [`CollisionSampling`] pattern.
///
/// Per-history / per-step varying state (the particle, RNG, tracker,
/// neighbour lists, particle bank, Welford worker) is on [`Walk`] -- only
/// genuinely shared read-only inputs live here. The lifetime `'a` ties the
/// borrows to the `simulate` scope that builds the context.
pub(crate) struct TransportCtx<'a> {
    /// Geometry being transported through.
    pub(crate) geometry: &'a GeometryKind,
    /// Energy (eV) below which photons are killed.
    pub(crate) photon_cutoff_energy: f64,
    /// Whether secondary-photon production / photon transport is enabled.
    pub(crate) transport_secondary_photons: bool,
    /// Whether N1S decay-photon sampling is used in place of prompt
    /// photon-production data.
    pub(crate) use_decay_photons: bool,
    /// Energy (eV) below which free-gas thermal scattering is applied.
    pub(crate) free_gas_threshold: f64,
    /// Survival biasing (implicit capture): absorption is folded into a
    /// per-collision weight reduction instead of being a terminal event.
    pub(crate) survival_biasing: bool,
    /// Russian-roulette trigger weight (only consulted with
    /// `survival_biasing` on).
    pub(crate) weight_cutoff: f64,
    /// Weight assigned to roulette survivors.
    pub(crate) weight_survive: f64,
    /// Tallies scored over the transport.
    pub(crate) tallies: &'a [&'a Tally],
    /// Whether any of `tallies` reads the URR-perturbed macroscopic cross
    /// sections ([`Tally::reads_urr_xs`]). When none does, surface tracking
    /// and Woodcock's hybrid surface step skip computing them: inside a
    /// table's range that walks every nuclide of the material. Woodcock delta
    /// collisions compute them regardless, because the rejection reads their
    /// total.
    pub(crate) score_urr_xs: bool,
    /// Per-tally flag, parallel to `tallies`: eligible for TRUE
    /// track-length scoring along Woodcock flight segments
    /// instead of the delta-collision collision-density equivalent.
    /// All `false` (or empty) outside woodcock/hybrid modes.
    pub(crate) woodcock_tl_mesh_eligible: &'a [bool],
    /// Optional transmutation reaction-rate tallies.
    pub(crate) transmutation_tallies: Option<&'a TransmutationTallies>,
    /// Per-nuclide N1S decay-photon data, indexed by nuclide slot.
    pub(crate) decay_photon_nuclide_data:
        &'a [Vec<yamc_physics::photon::decay_photon_production::DecayPhotonNuclideData>],
    /// Running count of lost (geometry-gap) particles.
    pub(crate) lost_particle_count: &'a std::sync::atomic::AtomicUsize,
    /// Collected lost-particle records (capped at `max_lost`).
    pub(crate) lost_particles_collected:
        &'a std::sync::Mutex<Vec<crate::util::lost_particle::LostParticle>>,
    /// Maximum number of lost particles to collect before dropping.
    pub(crate) max_lost: usize,
    /// Weight-window maps (one per particle type at most) applied at
    /// collisions. Empty when no weight windows are configured. CPU-only
    /// (the GPU dispatch refuses weight windows).
    pub(crate) weight_windows: &'a [&'a crate::variance_reduction::WeightWindowBounds],
    /// Per-voxel counters of what each of `weight_windows` did, in the same
    /// order, when the run keeps weight-window maps.
    pub(crate) ww_maps: Option<&'a [crate::ww_maps::WeightWindowMapAccumulator]>,
    /// What a particle's weight counts for against `weight_windows`: the
    /// class factor of a shutdown dose's decay-photon copy (see
    /// [`crate::shutdown_dose_windows`]), 1 for everything else. The windows
    /// act as if the weight were this many times what it is.
    pub(crate) window_factor: f64,
    /// Whether `YAMC_DEBUG` first-particle tracing is enabled.
    pub(crate) debug: bool,
    /// Run-scoped cache of flattened per-(nuclide, MT) inelastic kinematics
    /// tables. Built lazily on the first collision that needs a
    /// given reaction and shared read-only across transport threads; the
    /// continuum inelastic arm samples from it on the shared PCG stream,
    /// byte-identically to the GPU. Created per `Model::simulate` call, so it
    /// never outlives the nuclide data its keys are addresses of.
    pub(crate) inelastic_flat_cache: &'a InelasticFlatCache,
    /// The nuclear-data replica draws, when the run carries replica weights.
    pub(crate) replica: Option<&'a replica::ReplicaContext>,
    /// The surfaces surface-current tallies score on, when any tally does.
    pub(crate) surface_scoring: Option<&'a SurfaceScoring>,
    /// The region whose entering particles the run records.
    pub(crate) capture: Option<&'a Zone>,
    /// The region a surface source's particles are followed in: one that
    /// leaves it ends there (see [`crate::surface_source`]).
    pub(crate) confine: Option<&'a Zone>,
    /// The bins forward importances are estimated over, on a pass that
    /// estimates them (see [`yamc_tallies::importance`]).
    pub(crate) importance: Option<&'a crate::forward_importance::ImportanceBins>,
    /// Scatter aiming for the photon windows that ask for it (see
    /// [`scatter_aim`]).
    pub(crate) photon_aim: Option<&'a scatter_aim::ScatterAimSetup>,
    /// The same for the neutron windows: their elastic scatters.
    pub(crate) neutron_aim: Option<&'a scatter_aim::ScatterAimSetup>,
    /// Whether a photon's window bin aims when a voxel around its own sees
    /// a target (see [`scatter_aim`]): in a run, not in a weight window
    /// generation's passes.
    pub(crate) photon_sight_from_neighbours: bool,
}

/// Sample the distance the particle will travel before its next
/// collision, plus the auxiliary data needed by downstream tally and
/// reaction-sampling code (the per-collision URR random, the chosen
/// interacting nuclide for neutrons, the macroscopic photon XS for
/// photons).
///
/// Photon path: pulls the photon macroscopic XS from the cell material
/// through `photon_xs` (reused when it already holds this material at this
/// energy, and left holding every element's microscopic XS for the
/// collision) and samples `-ln(ξ) / Σ_t`. Neutron path: defers to
/// [`Material::sample_collision_data`], which fuses the energy-grid
/// lookup, distance sample, interacting-nuclide pick, and URR random
/// into a single function for cache-locality reasons.
///
/// Called from the inner transport loop. Hot path: fires once per
/// particle step.
/// `#[inline(always)]` here (rather than just `#[inline]`) avoids a ~1%
/// slowdown when LLVM declines to inline the body --
/// the function returns a non-trivial struct, which raises its
/// inline-cost estimate above the default threshold.
#[inline(always)]
pub(crate) fn sample_distance_to_collision<'a>(
    particle: &yamc_particle::particle::Particle,
    cell_material: Option<&'a Arc<Material>>,
    photon_xs: &mut PhotonXsCache,
    rng: &mut FastRng,
) -> CollisionSampling<'a> {
    if particle.particle_type == ParticleType::Photon {
        match cell_material {
            Some(material_arc) => {
                let material = material_arc.as_ref();
                let xs = material.cached_photon_xs(particle.energy, photon_xs);
                let dist_collision = if xs.total > 0.0 {
                    -rng.random().ln() / xs.total
                } else {
                    f64::INFINITY
                };
                CollisionSampling {
                    collision_data: None,
                    photon_macro_xs: Some(xs),
                    dist_collision,
                }
            }
            None => CollisionSampling {
                collision_data: None,
                photon_macro_xs: None,
                dist_collision: f64::INFINITY,
            },
        }
    } else {
        // Neutron path. Reuse the cached URR random only if the energy
        // hasn't changed since it was sampled -- different energies
        // require independent URR samples to avoid spurious correlation.
        let cached_urr_random: Option<f64> = if particle.urr_energy == particle.energy {
            yamc_particle::particle::urr_to_option(particle.urr_random)
        } else {
            None
        };
        let collision_data = match cell_material {
            Some(material_arc) => {
                let material = material_arc.as_ref();
                material.sample_collision_data(particle.energy, cached_urr_random, rng)
            }
            None => None,
        };
        let dist_collision = collision_data
            .as_ref()
            .map(|(d, _, _, _, _)| *d)
            .unwrap_or(f64::INFINITY);
        CollisionSampling {
            collision_data,
            photon_macro_xs: None,
            dist_collision,
        }
    }
}

/// Resolve which cell currently contains `particle`. Uses the cached
/// `current_cell_index` first (set after the previous transport step),
/// then the learned neighbour list keyed by `previous_cell_index`, then
/// finally the geometry's BVH lookup. On a hit, caches the result on
/// the particle and returns `Some(idx)`. On a miss (geometry gap),
/// records a lost-particle event via [`handle_lost_particle`] and
/// returns `None` -- the caller is expected to treat that as
/// "particle is dead, continue to the next one".
///
/// Called from the inner transport loop. Hot path: this fires every
/// particle step that
/// crosses a surface (i.e. typically once per collision / surface
/// crossing). The `#[inline]` annotation lets LLVM merge the body back
/// into `simulate` so the function-call boundary is free at runtime.
#[inline(always)]
pub(crate) fn find_or_lose_cell(
    particle: &mut yamc_particle::particle::Particle,
    geometry: &GeometryKind,
    neighbor_lists: &mut NeighborLists,
    lost_particle_count: &std::sync::atomic::AtomicUsize,
    lost_particles_collected: &std::sync::Mutex<Vec<crate::util::lost_particle::LostParticle>>,
    max_lost: usize,
) -> Option<usize> {
    if particle.current_cell_index != yamc_particle::particle::NO_CELL {
        return Some(particle.current_cell_index as usize);
    }
    let pos = (
        particle.position[0],
        particle.position[1],
        particle.position[2],
    );
    let found = if particle.previous_cell_index != yamc_particle::particle::NO_CELL {
        // A host cell resolves to the member of a body holding the point,
        // in the particle's configuration.
        geometry.locate_cell(
            neighbor_lists,
            pos,
            particle.previous_cell_index as usize,
            particle.configuration as usize,
        )
    } else {
        geometry.find_cell_index_along_in(pos, particle.direction, particle.configuration as usize)
    };
    match found {
        Some(idx) => {
            particle.current_cell_index = idx as u32;
            Some(idx)
        }
        None => {
            handle_lost_particle(
                particle,
                geometry.cells(),
                lost_particle_count,
                lost_particles_collected,
                max_lost,
            );
            None
        }
    }
}

/// Record a lost-particle event when cell-finding fails for `particle`'s
/// position (geometry gap). Pushes a `LostParticle` to the per-batch list,
/// increments the atomic counter and kills the particle. The run stops at the
/// end of the chunk once the count passes `max_lost` ([`too_many_lost`]).
///
/// Extracted from the inner transport loop in `Model::simulate` as part
/// of the GPU-prep work -- the eventual WGSL kernel will need a
/// self-contained "transport one particle" entry-point with no closures
/// over outer scope, and this is the cold-path bookkeeping piece of that.
/// Cold path: only fires for geometries with cell-cover gaps, so the
/// extraction is zero CPU cost on healthy geometries.
#[inline(always)]
pub(crate) fn handle_lost_particle(
    particle: &mut yamc_particle::particle::Particle,
    cells: &[crate::geometry::cell::Cell],
    lost_particle_count: &std::sync::atomic::AtomicUsize,
    lost_particles_collected: &std::sync::Mutex<Vec<crate::util::lost_particle::LostParticle>>,
    max_lost: usize,
) {
    let prev_cell = yamc_particle::particle::cell_index_to_option(particle.previous_cell_index)
        .map(|idx| &cells[idx]);
    let lost = crate::util::lost_particle::LostParticle {
        particle_type: particle.particle_type,
        position: particle.position,
        direction: particle.direction,
        energy: particle.energy,
        last_cell_index: yamc_particle::particle::cell_index_to_option(
            particle.previous_cell_index,
        ),
        last_cell_id: prev_cell.and_then(|c| c.cell_id),
        last_cell_name: prev_cell.and_then(|c| c.name.clone()),
        surface_id: yamc_particle::particle::surface_id_to_option(particle.last_surface_id),
    };
    particle.alive = false;

    // The first one is printed; `Model::lost_particles` holds the rest, up to
    // the one that stops the run.
    let count = lost_particle_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if count == 1 {
        yamc_nuclide::output::warn(lost.diagnostic());
    }
    if count <= max_lost.saturating_add(1) {
        lost_particles_collected
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(lost);
    }
}

/// The error of a run that lost more than `max` particles.
pub(crate) fn too_many_lost(count: u64, max: usize) -> String {
    format!(
        "Maximum lost particles exceeded ({count} > {max}). Most often this means the \
         outermost surface of the geometry does not have `boundary='vacuum'` -- particles \
         that escape the geometry (or reach an unbounded cell with no surface ahead) have \
         nowhere to terminate, so they are flagged as lost. Set `boundary='vacuum'` on the \
         outer surface, fix any gaps between cells (`model.lost_particles` holds where each \
         particle was last located), or pass `max_lost_particles=` to `Model(...)` if \
         leakage is expected and acceptable."
    )
}

/// Record a particle that is inside `cell_index` but has nothing ahead
/// of it: `closest_boundary` found no surface along its direction. A
/// healthy geometry never gets here, since every ray eventually meets a
/// vacuum surface (a whole-model mesh without one gets a vacuum box from
/// the model before transport). It is how a missing vacuum boundary shows
/// up when the outermost cell is unbounded (an implicit complement or a
/// half-space void), and how a particle tracked in a mesh volume it is
/// not inside shows up. Goes through [`handle_lost_particle`] so it is
/// counted, printed and checked against `max_lost`, with the diagnostic
/// naming the cell the particle is in rather than the one it came from.
#[cold]
#[inline(never)]
fn handle_no_boundary_ahead(
    ctx: &TransportCtx,
    particle: &mut yamc_particle::particle::Particle,
    cell_index: usize,
) {
    particle.previous_cell_index = cell_index as u32;
    handle_lost_particle(
        particle,
        ctx.geometry.cells(),
        ctx.lost_particle_count,
        ctx.lost_particles_collected,
        ctx.max_lost,
    );
}

/// Spatial tracking verification: before accepting a
/// surface crossing, check that no surface FOREIGN to the current cell
/// intersects the open segment between the particle and the crossing.
/// The adjacency tracker resolves crossings against the current
/// volume's own surfaces only and never re-locates a particle in
/// space, so a mesh whose volumes overlap or self-intersect, or a
/// tracking state corrupted by an earlier mis-resolved crossing, is
/// otherwise transported through silently, producing confident wrong
/// tallies with zero lost particles. A blocked segment goes through
/// the normal lost-particle path (diagnostics, `model.lost_particles`,
/// `max_lost_particles` abort) and returns true so the caller skips
/// the bogus crossing.
///
/// Runs on every transmission crossing: the foreign-surface query is a
/// bounded any-hit BVH traversal (seeded at the crossing distance, so
/// it only ever visits the segment's neighbourhood) and is free at the
/// measured level on both flat and 1.5M-triangle curved meshes. CSG
/// geometries skip it entirely inside `crossing_blocked`.
#[inline(always)]
fn verify_crossing(
    ctx: &TransportCtx,
    particle: &mut yamc_particle::particle::Particle,
    cell_index: usize,
    dist_surface: f64,
) -> bool {
    if ctx.geometry.crossing_blocked(
        cell_index,
        particle.position,
        particle.direction,
        dist_surface,
        particle.configuration as usize,
    ) {
        handle_lost_particle(
            particle,
            ctx.geometry.cells(),
            ctx.lost_particle_count,
            ctx.lost_particles_collected,
            ctx.max_lost,
        );
        return true;
    }
    false
}

/// How far a transmission crossing moves the particle past the surface,
/// so that it lands strictly inside the cell it enters.
pub(crate) const SURFACE_TOLERANCE: f64 = 1e-8;

/// The surface `particle` has just crossed (and sits
/// [`SURFACE_TOLERANCE`] past), for its next boundary query.
#[inline(always)]
pub(crate) fn on_surface(particle: &yamc_particle::particle::Particle) -> Option<OnSurface> {
    yamc_particle::particle::surface_id_to_option(particle.on_surface_id).map(|surface_id| {
        OnSurface {
            surface_id,
            offset: SURFACE_TOLERANCE,
        }
    })
}

/// Handle a surface-crossing event: the particle has reached a cell
/// boundary before its sampled collision distance.
/// - A vacuum surface: the particle leaves the geometry (a leak).
/// - A reflective surface: the particle turns back into `cell`, mirrored in
///   the surface's normal where it meets it, and sits [`SURFACE_TOLERANCE`]
///   along its new direction, on the surface for its next boundary query.
/// - A periodic plane: the particle re-enters through the plane paired with
///   it, moved by the pair's [`Wrap`](crate::geometry::periodic::Wrap), and
///   sits `SURFACE_TOLERANCE` inside it.
/// - A transmission surface: the particle moves `SURFACE_TOLERANCE` past the
///   surface, and the `previous_cell_index` / `current_cell_index` hints are
///   set so the next [`find_or_lose_cell`] starts from the right place.
///
/// Hot path: fires at every boundary a particle reaches.
#[inline(always)]
pub(crate) fn handle_surface_crossing<T: Tracker>(
    particle: &mut yamc_particle::particle::Particle,
    geometry: &GeometryKind,
    cell_index: usize,
    cell: &crate::geometry::cell::Cell,
    boundary_hit: &BoundaryHit,
    end_position: [f64; 3],
    tracker: &mut T,
) -> Turn {
    match boundary_hit.boundary {
        BoundaryType::Vacuum => {
            tracker.record_termination(
                end_position,
                particle.direction,
                particle.energy,
                particle.weight,
                cell.cell_id,
                TrackEventType::Leak,
            );
            particle.alive = false;
            Turn::None
        }
        BoundaryType::Reflective => {
            tracker.record_surface_crossing(
                end_position,
                particle.direction,
                particle.energy,
                particle.weight,
                cell.cell_id,
            );
            particle.move_by(boundary_hit.distance);
            // Geometry construction gives every reflective surface an id
            // and keeps it off bodies, so it is one of this cell's own.
            let surface = cell
                .cached_surfaces
                .iter()
                .map(|(s, _)| s)
                .find(|s| s.surface_id == boundary_hit.surface_id)
                .expect("a reflective surface is one of its cell's surfaces");
            particle.direction = reflect(particle.direction, surface.normal(particle.position));
            let surface_id = yamc_particle::particle::surface_id_to_u32(boundary_hit.surface_id);
            particle.previous_cell_index = cell_index as u32;
            particle.last_surface_id = surface_id;
            particle.move_by(SURFACE_TOLERANCE);
            particle.on_surface_id = surface_id;
            // The particle stays in its cell, unless the cell holds bodies
            // (or is one's), where the point is located afresh.
            particle.current_cell_index = if cell.body_role.is_some() {
                yamc_particle::particle::NO_CELL
            } else {
                cell_index as u32
            };
            Turn::Reflected
        }
        BoundaryType::Periodic | BoundaryType::Stellarator => {
            tracker.record_surface_crossing(
                end_position,
                particle.direction,
                particle.energy,
                particle.weight,
                cell.cell_id,
            );
            particle.move_by(boundary_hit.distance);
            let from = boundary_hit
                .surface_id
                .expect("geometry construction gives every periodic plane an id");
            let wrap = geometry
                .wrap(from)
                .expect("geometry construction pairs every periodic plane");
            particle.position = wrap.apply(particle.position);
            particle.direction = wrap.turn(particle.direction);
            let to = yamc_particle::particle::surface_id_to_u32(Some(wrap.to));
            particle.last_surface_id = to;
            particle.move_by(SURFACE_TOLERANCE);
            particle.on_surface_id = to;
            // Far from where it left: located afresh.
            particle.previous_cell_index = yamc_particle::particle::NO_CELL;
            particle.current_cell_index = yamc_particle::particle::NO_CELL;
            Turn::Wrapped(wrap.to)
        }
        BoundaryType::Transmission => {
            tracker.record_surface_crossing(
                end_position,
                particle.direction,
                particle.energy,
                particle.weight,
                cell.cell_id,
            );
            particle.previous_cell_index = cell_index as u32;
            particle.last_surface_id =
                yamc_particle::particle::surface_id_to_u32(boundary_hit.surface_id);
            particle.move_by(boundary_hit.distance + SURFACE_TOLERANCE);
            particle.on_surface_id = particle.last_surface_id;
            // Use topology-based next cell if available (mesh geometry),
            // otherwise invalidate cache to trigger find_cell_index (CSG).
            particle.current_cell_index =
                yamc_particle::particle::cell_index_to_u32(boundary_hit.next_cell_index);
            Turn::None
        }
    }
}

/// How a boundary sent a particle back into the problem, if it did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Turn {
    /// It crossed into the next cell, or left the problem.
    None,
    /// A mirror turned it back into its cell.
    Reflected,
    /// It re-entered through this periodic plane.
    Wrapped(usize),
}

/// `direction` mirrored in a surface with unit `normal`, renormalised so
/// that round-off does not build up over many reflections.
#[inline]
pub(crate) fn reflect(direction: [f64; 3], normal: [f64; 3]) -> [f64; 3] {
    let dn = direction[0] * normal[0] + direction[1] * normal[1] + direction[2] * normal[2];
    let r = [0, 1, 2].map(|i| direction[i] - 2.0 * dn * normal[i]);
    let norm = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    r.map(|x| x / norm)
}

/// Turns (reflections and periodic moves) in a row without a collision after
/// which a particle is taken as lost: one in a void closed by mirrors or
/// periodic planes would otherwise fly forever.
pub(crate) const MAX_TURNS: u32 = 10_000;

/// The symbol of the element a photon collision hit, for its track event.
fn element_name(atomic_number: u32) -> &'static str {
    endf::data::ATOMIC_SYMBOL
        .get(atomic_number as usize)
        .copied()
        .unwrap_or("")
}

/// True when this scatter constituent is a DISCRETE inelastic level: its first
/// neutron product carries an uncorrelated angle-energy distribution whose
/// energy is `LevelInelastic` (closed-form-Q two-body). Such levels route through
/// `scatter_inelastic_level` on the shared PCG stream,
/// bit-identically to the GPU; continuum / correlated / Kalbach distributions
/// stay on the legacy tabulated FastRng path.
fn constituent_is_discrete_level(reaction: &Reaction) -> bool {
    use yamc_nuclide::reaction_product::{EnergyDistribution, ParticleType};
    reaction
        .products
        .iter()
        .find(|p| p.is_particle_type(&ParticleType::Neutron))
        .and_then(|p| p.distribution.first())
        .map(|d| {
            matches!(
                d,
                AngleEnergyDistribution::UncorrelatedAngleEnergy {
                    energy: Some(EnergyDistribution::LevelInelastic { .. }),
                    ..
                }
            )
        })
        .unwrap_or(false)
}

/// Weight-window split copies `bank`'s history may still make: what is left of
/// the budget on the copies it holds, and of the limit on those it makes.
pub(crate) fn ww_split_budget_left(bank: &ParticleBank) -> u64 {
    let limits = bank.split_limits();
    let held = limits.held.saturating_sub(bank.ww_budget_used());
    let made = limits.made.saturating_sub(bank.ww_splits());
    held.min(made) as u64
}

/// Aim a photon emitted evenly over directions where it is born (a prompt
/// photon of an even emission, a N1S decay photon, a shutdown dose run's
/// decay-photon copy): at the tally regions in sight (see [`emit_aimed`]),
/// else into its window bin's direction lobe more often. Unchanged where
/// neither applies.
pub(crate) fn aim_even_emission(
    ctx: &TransportCtx,
    photon: &mut yamc_particle::particle::Particle,
    rng: &mut FastRng,
) {
    if ctx.photon_aim.is_some() && emit_aimed(ctx, photon, rng) {
        return;
    }
    if biases_emission(ctx, yamc_particle::particle::ParticleType::Photon) {
        emit_toward_lobe(ctx, photon, rng)
    }
}

/// Whether `particle`s emitted evenly over directions (prompt photons of a
/// product emitted isotropically) are sent into their window bin's
/// direction lobe more often: when that particle's windows have lobes. A
/// source's particles are not: sent into the lobe of their birth bin, they
/// lost 4x on the photon offset duct of the benchmark suite with lobes of
/// a fixed share and an unbounded raise, and with measured shares and the
/// twofold bound they lost 12% on the neutron offset duct and gained 4% to
/// 46% on the others, the windows of one generation from the next ranging
/// from 0.6 to 2.3.
#[inline]
fn biases_emission(ctx: &TransportCtx, particle: yamc_particle::particle::ParticleType) -> bool {
    ctx.weight_windows
        .iter()
        .any(|w| w.particle == particle && w.direction_lobes.is_some())
}

/// Aim a photon emitted evenly over directions at the tally regions in
/// sight, as a scatter is aimed (see [`scatter_aim`]): one of several even
/// directions, and one heading at a region, kept by importance, the weight
/// multiplied to match. Returns false, drawing nothing, where its bin does
/// not aim.
fn emit_aimed(
    ctx: &TransportCtx,
    photon: &mut yamc_particle::particle::Particle,
    rng: &mut FastRng,
) -> bool {
    let Some(aim) = ctx.photon_aim.and_then(|a| {
        a.for_collision(
            ctx.weight_windows,
            ctx.geometry,
            photon,
            ctx.photon_sight_from_neighbours,
        )
    }) else {
        return false;
    };
    let energy = photon.energy;
    // Even emission: the cosine's density is 1/2, drawn in one trial.
    let trial_density = |_mu: f64| (0.5, energy);
    let aimed = aim.resample(
        photon,
        0.0,
        rng,
        |rng| (rng.random_range(-1.0..1.0), energy, 1),
        Some(&scatter_aim::Toward {
            trial_density: &trial_density,
            balanced: false,
        }),
    );
    let [ux, uy, uz] = photon.direction;
    photon.direction =
        yamc_physics::neutron::interaction::rotate_direction_fast(ux, uy, uz, aimed.mu, aimed.phi);
    photon.weight *= aimed.factor;
    photon.streaming = aimed.streams;
    true
}

/// Aim the two annihilation photons a pair production banked last (since the
/// bank held `banked` particles) at the tally regions in sight, as an even
/// emission is aimed (see [`scatter_aim::ScatterAim::resample_pair`]): the
/// axis they share kept by the two photons' importance, both weights
/// multiplied to match. Unchanged where their bin does not aim.
fn aim_annihilation(
    ctx: &TransportCtx,
    particle_bank: &mut ParticleBank,
    banked: usize,
    rng: &mut FastRng,
) {
    let secondaries = particle_bank.banked_since_mut(banked);
    let n = secondaries.len();
    if n < 2 {
        return;
    }
    let (first, second) = secondaries[n - 2..].split_at_mut(1);
    let (photon, other) = (&mut first[0], &mut second[0]);
    debug_assert!(
        photon.energy == other.energy && (0..3).all(|a| photon.direction[a] == -other.direction[a]),
        "the last two photons a pair production banks are its annihilation pair"
    );
    let Some(aim) = ctx.photon_aim.and_then(|a| {
        a.for_collision(
            ctx.weight_windows,
            ctx.geometry,
            photon,
            ctx.photon_sight_from_neighbours,
        )
    }) else {
        return;
    };
    let aimed = aim.resample_pair(photon, rng);
    let [ux, uy, uz] = photon.direction;
    let dir =
        yamc_physics::neutron::interaction::rotate_direction_fast(ux, uy, uz, aimed.mu, aimed.phi);
    photon.direction = dir;
    other.direction = [-dir[0], -dir[1], -dir[2]];
    photon.weight *= aimed.factor;
    other.weight *= aimed.factor;
    photon.streaming = aimed.streams;
    other.streaming = aimed.streams_back;
}

/// Scatter the neutron `particle` elastically off `nuclide`, as
/// `scatter_elastic` does from `xi3`, aimed at the tally regions in sight
/// where its window set asks for it and its bin aims (see [`scatter_aim`]):
/// several outcomes of `scatter_elastic`, the first from `xi3`, and off a
/// nuclide at rest one heading at a region drawn by the exact lab density
/// (see [`scatter::elastic_at_rest_density`]), one kept by importance, the
/// weight multiplied to match, and the replica ratios moved by the kept
/// CM cosine (`replica::apply_elastic_angle`). Always returns `true`.
#[allow(clippy::too_many_arguments)]
fn scatter_elastic_aimed(
    ctx: &TransportCtx,
    particle: &mut yamc_particle::particle::Particle,
    nuclide: &Nuclide,
    material: &Material,
    elastic: &Reaction,
    slot: Option<u32>,
    nuclide_name: &str,
    particle_idx: usize,
    xi3: f64,
    pcg: &mut u64,
    rng: &mut FastRng,
) -> bool {
    let free_gas_threshold = ctx.free_gas_threshold;
    let e0 = particle.energy;
    let Some(aim) = ctx.neutron_aim.and_then(|a| {
        a.for_collision(
            ctx.weight_windows,
            ctx.geometry,
            particle,
            ctx.photon_sight_from_neighbours,
        )
    }) else {
        let mu_cm = scatter_elastic(
            particle,
            nuclide,
            material,
            elastic,
            free_gas_threshold,
            particle_idx,
            xi3,
            pcg,
        );
        if let Some(c) = mu_cm {
            replica::apply_elastic_angle(ctx.replica, particle, slot, nuclide_name, e0, c);
        }
        return true;
    };
    // The candidates are drawn on a copy, without the replica state.
    let replica = particle.replica.take();
    let mut probe = particle.clone();
    particle.replica = replica;
    let u0 = particle.direction;
    let mut first = Some(xi3);
    // Each candidate's outcome and the CM cosine it drew, for the replica
    // weights of the one kept.
    let mut drawn: Vec<(f64, f64, Option<f64>)> = Vec::new();
    let density =
        scatter::elastic_at_rest_density(nuclide, material, elastic, free_gas_threshold, e0);
    // Exact, so weighed by the balance heuristic: at high energy the
    // density is sharply forward, as a coherent photon scatter's is.
    let toward = density.as_ref().map(|d| scatter_aim::Toward {
        trial_density: d,
        balanced: true,
    });
    let aimed = aim.resample(
        particle,
        0.0,
        rng,
        |_rng| {
            probe.energy = e0;
            probe.direction = u0;
            let xi3 = first.take().unwrap_or_else(|| yamc_rng::next_xi(pcg));
            let mu_cm = scatter_elastic(
                &mut probe,
                nuclide,
                material,
                elastic,
                free_gas_threshold,
                particle_idx,
                xi3,
                pcg,
            );
            // The scatter is even in azimuth about `u0`, even off a moving
            // target, so its cosine and energy are the outcome.
            let d = probe.direction;
            let mu = (d[0] * u0[0] + d[1] * u0[1] + d[2] * u0[2]).clamp(-1.0, 1.0);
            if ctx.replica.is_some() {
                drawn.push((mu, probe.energy, mu_cm));
            }
            (mu, probe.energy, 1)
        },
        toward.as_ref(),
    );
    // The kept outcome's CM cosine: a candidate's own, or, for one drawn
    // toward a region off a nuclide at rest, the cosine its energy gives,
    // `c = ((A + 1)^2 E' / E - A^2 - 1) / (2A)`.
    let mu_cm = match drawn
        .iter()
        .find(|&&(mu, e, _)| mu == aimed.mu && e == aimed.energy)
    {
        Some(&(_, _, c)) => c,
        None => density.as_ref().and(nuclide.atomic_weight_ratio).map(|a| {
            let s = (a + 1.0) * (a + 1.0) * aimed.energy / e0;
            ((s - a * a - 1.0) / (2.0 * a)).clamp(-1.0, 1.0)
        }),
    };
    if let Some(c) = mu_cm {
        replica::apply_elastic_angle(ctx.replica, particle, slot, nuclide_name, e0, c);
    }
    particle.direction = rotate_direction_fast(u0[0], u0[1], u0[2], aimed.mu, aimed.phi);
    particle.energy = aimed.energy;
    particle.weight *= aimed.factor;
    // An elastic scatter banks nothing, so the flag is set at once.
    particle.streaming = aimed.streams;
    true
}

/// Send a particle emitted evenly over directions into its window bin's
/// direction lobe more often: a direction drawn in proportion to the lobe's
/// importance, the weight divided by it. Unchanged where the bin has no
/// lobe.
#[inline]
fn emit_toward_lobe(
    ctx: &TransportCtx,
    particle: &mut yamc_particle::particle::Particle,
    rng: &mut FastRng,
) {
    let Some(ww) = ctx
        .weight_windows
        .iter()
        .find(|w| w.particle == particle.particle_type)
    else {
        return;
    };
    let Some(lobe) = ww
        .locate(particle.position, particle.energy)
        .and_then(|bin| ww.lobe(bin))
    else {
        return;
    };
    let direction = lobe.sample(rng);
    particle.weight /= lobe.importance(direction);
    particle.direction = direction;
}

/// Forward importance: enter `particle` into the importance bin it is in
/// now, at the start of each step (its birth, after a collision changed its
/// energy, after a window check stopped its flight at a face), and make its
/// latest entry the one its scores are credited to. On a run tracing score
/// origins instead, make the track's origin the one its scores are credited
/// to. No-op otherwise.
#[inline]
pub(crate) fn importance_here(
    ctx: &TransportCtx,
    particle: &mut yamc_particle::particle::Particle,
    welford_worker: &mut yamc_tallies::welford::WelfordWorkerState,
) {
    if let Some(origins) = welford_worker.origins.as_deref_mut() {
        // A run tracing score origins estimates no importances: the entry
        // holds the track's origin.
        origins.current = particle.importance_entry;
        return;
    }
    let (Some(bins), Some(state)) = (ctx.importance, welford_worker.importance.as_deref_mut())
    else {
        return;
    };
    state.current = particle.importance_entry;
    if let Some(bin) = bins.locate_ahead(particle) {
        particle.importance_entry = state.enter_toward(
            particle.importance_entry,
            bin,
            particle.direction,
            particle.weight * ctx.window_factor,
        );
    }
}

/// Forward importance: enter `particle` into each importance bin its flight
/// of `distance` from where it is crosses into. Called after the flight's
/// track-length scores, which go to the bin the flight started in.
#[inline]
pub(crate) fn importance_flight(
    ctx: &TransportCtx,
    particle: &mut yamc_particle::particle::Particle,
    welford_worker: &mut yamc_tallies::welford::WelfordWorkerState,
    distance: f64,
) {
    let (Some(bins), Some(state)) = (ctx.importance, welford_worker.importance.as_deref_mut())
    else {
        return;
    };
    let mut entry = particle.importance_entry;
    // The weight as the windows count it: a decay-photon copy's ledger holds
    // what its weight is worth to the dose.
    let weight = particle.weight * ctx.window_factor;
    let direction = particle.direction;
    bins.walk(particle, distance, |bin| {
        entry = state.enter_toward(entry, bin, direction, weight);
    });
    particle.importance_entry = entry;
}

/// Forward importance: the secondaries banked since `start` that a
/// reaction built afresh (photons) take the ledger entry `parent` had, as
/// split copies and cloned secondaries do by cloning. On a run tracing
/// score origins, they take its origin the same way.
#[inline]
pub(crate) fn importance_inherit(
    ctx: &TransportCtx,
    parent: u32,
    bank: &mut yamc_physics::util::bank::ParticleBank,
    start: usize,
) {
    if ctx.importance.is_none()
        && !ctx
            .ww_maps
            .and_then(|m| m.first())
            .is_some_and(|a| a.traces_origins())
    {
        return;
    }
    for secondary in bank.banked_since_mut(start) {
        if secondary.importance_entry == yamc_particle::NO_IMPORTANCE_ENTRY {
            secondary.importance_entry = parent;
        }
    }
}

/// Apply a mesh weight window to a post-collision particle: split it when
/// its weight exceeds the local `upper` bound, roulette it when at or below
/// `lower` or below `weight_floor`. Weight is conserved (a split
/// makes N copies at `w/N`; roulette conserves in expectation), so tally
/// means are unchanged. A particle outside the mesh/energy binning or in a
/// sentinel voxel is left untouched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_weight_window<T: Tracker>(
    weight_windows: &[&crate::variance_reduction::WeightWindowBounds],
    ww_maps: Option<&[crate::ww_maps::WeightWindowMapAccumulator]>,
    factor: f64,
    particle: &mut yamc_particle::particle::Particle,
    cell: &crate::geometry::cell::Cell,
    rng: &mut FastRng,
    particle_bank: &mut ParticleBank,
    tracker: &mut T,
) {
    let Some(index) = weight_windows
        .iter()
        .position(|w| w.particle == particle.particle_type)
    else {
        return;
    };
    let ww = weight_windows[index];
    if !ww.checks_collisions() {
        return;
    }
    // The window's map, when the run keeps one, and the bin this particle is
    // in. A particle outside the mesh or the energy binning has no bin.
    let map = ww_maps.and_then(|maps| maps.get(index));
    let bin = ww.locate(particle.position, particle.energy);
    apply_window_at(
        ww,
        map,
        bin,
        factor,
        particle,
        cell,
        rng,
        particle_bank,
        tracker,
    );
}

/// The first voxel face along this flight, within `max_distance`, where the
/// particle's window checks at crossings would act; with the index of its
/// window in `ctx.weight_windows`. `None` when its windows check only at
/// collisions, or nothing along the flight needs a check.
#[inline]
pub(crate) fn next_crossing_check(
    ctx: &TransportCtx,
    particle: &yamc_particle::particle::Particle,
    max_distance: f64,
    split: bool,
) -> Option<(usize, crate::variance_reduction::CrossingCheck)> {
    if ctx.weight_windows.is_empty() {
        return None;
    }
    let index = ctx
        .weight_windows
        .iter()
        .position(|w| w.particle == particle.particle_type)?;
    let ww = ctx.weight_windows[index];
    if !ww
        .checks_for(crate::options::TrackingMode::Surface)
        .at_crossings()
    {
        return None;
    }
    ww.next_crossing_check(
        particle.position,
        particle.direction,
        particle.energy,
        particle.weight * ctx.window_factor,
        max_distance,
        split,
    )
    .map(|check| (index, check))
}

/// Check the window of a particle starting a flight in material on the cell
/// surface it has just crossed, where its windows check at crossings: the
/// split its flight through a void, or a check at a voxel face on that
/// surface, put off (see `WindowChecks`), as a crossing check would make it.
#[allow(clippy::too_many_arguments)]
fn check_after_surface_crossing<T: Tracker>(
    ctx: &TransportCtx,
    particle: &mut yamc_particle::particle::Particle,
    cell: &crate::geometry::cell::Cell,
    rng: &mut FastRng,
    particle_bank: &mut ParticleBank,
    tracker: &mut T,
) {
    if ctx.weight_windows.is_empty() || on_surface(particle).is_none() {
        return;
    }
    let Some(index) = ctx
        .weight_windows
        .iter()
        .position(|w| w.particle == particle.particle_type)
    else {
        return;
    };
    let ww = ctx.weight_windows[index];
    if !ww
        .checks_for(crate::options::TrackingMode::Surface)
        .at_crossings()
    {
        return;
    }
    let Some(bin) = ww.locate(particle.position, particle.energy).filter(|&b| {
        ww.crossing_acts(
            b,
            particle.position,
            particle.direction,
            particle.weight * ctx.window_factor,
            true,
        )
    }) else {
        return;
    };
    particle_bank.record_ww_crossing();
    let map = ctx.ww_maps.and_then(|maps| maps.get(index));
    if let Some(map) = map {
        map.add(crate::ww_maps::MapField::CrossingChecks, bin, 1);
    }
    apply_window_at(
        ww,
        map,
        Some(bin),
        ctx.window_factor,
        particle,
        cell,
        rng,
        particle_bank,
        tracker,
    );
}

/// With weight-window maps on, count the window faces this flight crosses,
/// within `distance`, into a voxel whose window the particle is more than
/// `max_split` times above, where no check is made: the windows check only
/// at collisions there, or their crossing factor lets the weight through.
#[inline]
pub(crate) fn count_unchecked_crossings(
    ctx: &TransportCtx,
    particle: &yamc_particle::particle::Particle,
    distance: f64,
) {
    let Some(maps) = ctx.ww_maps else {
        return;
    };
    let Some(index) = ctx
        .weight_windows
        .iter()
        .position(|w| w.particle == particle.particle_type)
    else {
        return;
    };
    let ww = ctx.weight_windows[index];
    let limit = ww.max_split as f64;
    if ww.checks_for(crate::options::TrackingMode::Surface).entry && ww.crossing_factor <= limit {
        // Entry checks act on every such crossing.
        return;
    }
    let Some(map) = maps.get(index) else {
        return;
    };
    let w = particle.weight * ctx.window_factor;
    ww.walk_faces(
        particle.position,
        particle.direction,
        particle.energy,
        distance,
        |face| {
            let at =
                [0, 1, 2].map(|i| particle.position[i] + particle.direction[i] * face.distance);
            if let Some(bin) = face.entered
                && ww
                    .bounds_toward(bin, at, particle.direction)
                    .is_some_and(|(_, upper)| w > upper * limit)
            {
                map.add(crate::ww_maps::MapField::UncheckedHeavyCrossings, bin, 1);
            }
            true
        },
    );
}

/// Apply the window checks a voxel crossing asks for, the particle now at
/// the face: the window of the voxel left, then that of the voxel entered,
/// each only where it acts on the weight the particle has by then, and
/// splitting only with `split` (not in a void, see `WindowChecks`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_crossing_check<T: Tracker>(
    ctx: &TransportCtx,
    index: usize,
    check: crate::variance_reduction::CrossingCheck,
    split: bool,
    particle: &mut yamc_particle::particle::Particle,
    cell: &crate::geometry::cell::Cell,
    rng: &mut FastRng,
    particle_bank: &mut ParticleBank,
    tracker: &mut T,
) {
    let ww = ctx.weight_windows[index];
    let map = ctx.ww_maps.and_then(|maps| maps.get(index));
    let checks = ww.checks_for(crate::options::TrackingMode::Surface);
    for (enabled, bin) in [(checks.exit, check.left), (checks.entry, check.entered)] {
        let Some(bin) = bin.filter(|_| enabled) else {
            continue;
        };
        if !particle.alive
            || !ww.crossing_acts(
                bin,
                particle.position,
                particle.direction,
                particle.weight * ctx.window_factor,
                split,
            )
        {
            continue;
        }
        particle_bank.record_ww_crossing();
        if let Some(map) = map {
            map.add(crate::ww_maps::MapField::CrossingChecks, bin, 1);
        }
        apply_window_at(
            ww,
            map,
            Some(bin),
            ctx.window_factor,
            particle,
            cell,
            rng,
            particle_bank,
            tracker,
        );
    }
}

/// Apply `ww` to `particle` as if it were in window bin `bin` (`None`
/// outside the mesh or the energy bins): split it above the window, roulette
/// it at or below it or below the weight floor, and count what happened.
/// The window acts as if the weight were `factor` times what it is (see
/// `TransportCtx::window_factor`); the weight floor on the weight itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_window_at<T: Tracker>(
    ww: &crate::variance_reduction::WeightWindowBounds,
    map: Option<&crate::ww_maps::WeightWindowMapAccumulator>,
    bin: Option<usize>,
    factor: f64,
    particle: &mut yamc_particle::particle::Particle,
    cell: &crate::geometry::cell::Cell,
    rng: &mut FastRng,
    particle_bank: &mut ParticleBank,
    tracker: &mut T,
) {
    use crate::ww_maps::{log_distance_outside, MapField, Side};
    let Some((lower, upper)) =
        bin.and_then(|b| ww.bounds_toward(b, particle.position, particle.direction))
    else {
        particle_bank.record_ww_no_window();
        if let (Some(map), Some(bin)) = (map, bin) {
            map.add(MapField::NoWindow, bin, 1);
        }
        return;
    };
    // A weight counting `factor` times itself meets the window divided by it.
    let (lower, upper) = (lower / factor, upper / factor);
    // `bounds_at` returned a window, so the bin is known.
    let bin = bin.unwrap_or_default();
    let w = particle.weight;
    // Whether the floor reaches above this window, where it overrides it.
    // Below the window, a weight under the floor is one the window would
    // roulette anyway: the floor's roulette then stands for the window's
    // (in one step, where the window's would raise the weight at most
    // max_split times) and is counted as the window's.
    let floor_above_window = ww.weight_floor > lower;
    // A photon an aimed scatter sent streaming toward a tally region is not
    // rouletted until its next collision: the windows cannot see where it
    // heads. Above its window it splits as any other, so one crossing
    // material on its way is not carried to the region whole.
    if particle.streaming && w <= upper {
        return;
    }
    if let Some(map) = map {
        map.add(MapField::Checks, bin, 1);
        // The weight floor plays before the window, so where it is above the
        // window only a weight above it reaches the window's split or
        // roulette.
        if let Some((side, efolds)) = (w >= ww.weight_floor || !floor_above_window)
            .then(|| log_distance_outside(w, lower, upper))
            .flatten()
        {
            let field = match side {
                Side::Above => MapField::AboveWindow,
                Side::Below => MapField::BelowWindow,
            };
            map.add(field, bin, 1);
            map.add_log_distance(bin, side, efolds);
        }
    }
    // Absolute weight floor: a roulette with the floor as the survival weight,
    // so the weight is kept in expectation. Killing outright here would bias
    // low every tally such particles would have reached, whenever a floor
    // reaches into the windows.
    if w < ww.weight_floor {
        let xi: f64 = rng.random();
        let survived = weight_cutoff_roulette(w, ww.weight_floor, xi);
        if floor_above_window {
            particle_bank.record_ww_floor_roulette(survived.is_some());
        } else {
            particle_bank.record_ww_roulette(survived.is_some());
        }
        if let Some(map) = map {
            let field = match (floor_above_window, survived.is_some()) {
                (true, _) => MapField::WeightFloorEvents,
                (false, true) => MapField::RouletteSurvivals,
                (false, false) => MapField::RouletteKills,
            };
            map.add(field, bin, 1);
        }
        match survived {
            Some(surviving_weight) => {
                particle.weight = surviving_weight;
                if let Some(origin) = map.and_then(|m| m.origin(bin)) {
                    particle.importance_entry = origin;
                }
            }
            None => {
                tracker.record_termination(
                    particle.position,
                    particle.direction,
                    particle.energy,
                    w,
                    cell.cell_id,
                    TrackEventType::RussianRoulette,
                );
                particle.alive = false;
                particle.weight = 0.0;
            }
        }
        return;
    }
    if w > upper {
        // Split into n = min(ceil(w/upper), max_split) equal-weight copies, but
        // bound the copy count by the per-history split budget still available.
        // Weight is conserved across exactly the copies created (each w/n), and
        // when the budget is spent the particle is left intact (weight w, no
        // split). Nothing is ever discarded, so tallies stay unbiased; the
        // budget only caps how far a deep, heavily-splitting history grows the
        // population. (A hard per-history particle cap that dropped queued
        // split particles would destroy their weight and bias DeGVR flux low.)
        let needed = (w / upper).ceil();
        let n_target = (needed as u64).clamp(1, ww.max_split as u64);
        let n = n_target.min(1 + ww_split_budget_left(particle_bank)); // total copies including the original
        if n >= 2 {
            let split_weight = w / n as f64;
            particle.weight = split_weight;
            for _ in 1..n {
                let mut child = particle.clone();
                child.weight = split_weight;
                particle_bank.bank_secondary(child);
            }
        }
        particle_bank.record_ww_split(
            (n - 1) as usize,
            (n_target - n) as usize,
            needed > ww.max_split as f64,
        );
        if let Some(map) = map {
            if n >= 2 {
                map.add(MapField::SplitEvents, bin, 1);
                map.add(MapField::SplitCopies, bin, n - 1);
            }
            map.add(MapField::SplitsCutShort, bin, n_target - n);
        }
    } else if w <= lower {
        // Roulette toward survival_factor * lower, clamped so a very
        // low-weight particle is boosted by at most max_split in one event.
        let survive_weight = (w * ww.max_split as f64).min(ww.survival_factor * lower);
        let xi: f64 = rng.random();
        match weight_cutoff_roulette(w, survive_weight, xi) {
            Some(surviving_weight) => {
                particle.weight = surviving_weight;
                particle_bank.record_ww_roulette(true);
                if let Some(map) = map {
                    map.add(MapField::RouletteSurvivals, bin, 1);
                    if let Some(origin) = map.origin(bin) {
                        particle.importance_entry = origin;
                    }
                }
            }
            None => {
                tracker.record_termination(
                    particle.position,
                    particle.direction,
                    particle.energy,
                    w,
                    cell.cell_id,
                    TrackEventType::RussianRoulette,
                );
                particle.alive = false;
                particle.weight = 0.0;
                particle_bank.record_ww_roulette(false);
                if let Some(map) = map {
                    map.add(MapField::RouletteKills, bin, 1);
                }
            }
        }
    } else {
        // lower < w <= upper: the particle is in its window.
        particle_bank.record_ww_in_window();
        if let Some(map) = map {
            map.add(MapField::InWindow, bin, 1);
        }
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use yamc_particle::particle::Particle;
    use yamc_physics::util::bank::{
        SplitLimits, WW_SPLIT_BUDGET_PER_HISTORY, WW_SPLIT_COPIES_PER_HISTORY,
    };

    #[test]
    fn reflect_mirrors_the_normal_component_and_keeps_a_unit_direction() {
        let s = 1.0 / 3.0_f64.sqrt();
        let r = reflect([s, s, s], [-1.0, 0.0, 0.0]);
        assert_eq!(r, [-s, s, s]);
        // A sphere's normal at (3, 4, 0): the radial component flips.
        let n = crate::geo::Surface::new_sphere(0.0, 0.0, 0.0, 5.0, Some(1), None)
            .normal([3.0, 4.0, 0.0]);
        let r = reflect([0.6, 0.8, 0.0], n);
        assert!((r[0] + 0.6).abs() < 1e-9 && (r[1] + 0.8).abs() < 1e-9 && r[2].abs() < 1e-9);
        let d = [0.3, -0.5, (1.0_f64 - 0.34).sqrt()];
        let r = reflect(d, [0.0, 0.6, 0.8]);
        assert!((r.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-15);
    }
    use yamc_tallies::welford::WelfordWorkerState;
    use yamc_tallies::{Estimator, FluxScore, Score};

    // --- photon collision helpers ----------------------------------------

    #[test]
    fn bank_fluorescence_collect_auger_splits_photons_and_electrons() {
        // Relaxation cascade: one fluorescent photon above the cutoff, one
        // below, plus an Auger electron and a zero-energy electron.
        let particle = Particle::new([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], 1.0e6);
        let mut bank = ParticleBank::new();
        let cutoff = 1000.0;
        let secondaries = vec![
            (5000.0, [1.0, 0.0, 0.0], true),  // photon > cutoff  -> banked
            (500.0, [0.0, 1.0, 0.0], true),   // photon < cutoff  -> dropped
            (3000.0, [0.0, 0.0, 1.0], false), // Auger electron   -> collected
            (0.0, [0.0, -1.0, 0.0], false),   // zero-energy e-   -> dropped
        ];

        let mut auger = yamc_element::photon::AugerElectrons::new();
        let banked = bank_fluorescence_collect_auger(
            &secondaries,
            &particle,
            cutoff,
            &mut bank,
            false,
            &mut auger,
        );

        // Only the above-cutoff photon contributes banked energy + a particle.
        assert_eq!(banked, 5000.0);
        assert_eq!(bank.len(), 1);
        let secondary = bank.pop_particle().unwrap();
        assert_eq!(secondary.particle_type, ParticleType::Photon);
        assert_eq!(secondary.energy, 5000.0);
        assert_eq!(secondary.position, particle.position);
        assert_eq!(secondary.weight, particle.weight);

        // Only the positive-energy electron is collected for downstream TTB.
        assert_eq!(auger.len(), 1);
        assert_eq!(auger[0].0, 3000.0);
        assert_eq!(auger[0].1, [0.0, 0.0, 1.0]);
    }

    /// A streaming photon is not rouletted below its window but splits
    /// above it, as a photon that is not streaming does.
    #[test]
    fn a_streaming_photon_splits_above_its_window_but_is_not_rouletted() {
        let ww = crate::variance_reduction::WeightWindowBounds {
            mesh: yamc_tallies::RegularRectangularMesh::new([0.0; 3], [1.0; 3], [1, 1, 1]),
            particle: ParticleType::Photon,
            energy_bins: None,
            lower_bounds: vec![0.1],
            upper_bounds: vec![0.5],
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 1e-38,
            checks: None,
            crossing_factor: crate::variance_reduction::DEFAULT_CROSSING_FACTOR,
            interpolated: false,
            scatter_aim: true,
            direction_lobes: None,
        };
        let cell = make_cell(1);
        let mut rng = crate::util::fast_rng::FastRng::new(7);
        let check = |weight: f64, streaming: bool, rng: &mut crate::util::fast_rng::FastRng| {
            let mut photon = Particle::new([0.5; 3], [0.0, 0.0, 1.0], 1.0e6);
            photon.particle_type = ParticleType::Photon;
            photon.weight = weight;
            photon.streaming = streaming;
            let mut bank = ParticleBank::new();
            apply_window_at(
                &ww,
                None,
                Some(0),
                1.0,
                &mut photon,
                &cell,
                rng,
                &mut bank,
                &mut crate::track::NoOpTracker,
            );
            (photon, bank.len())
        };
        // Below the window: rouletted unless streaming.
        let mut killed = 0;
        for _ in 0..200 {
            let (photon, copies) = check(1e-3, true, &mut rng);
            assert!(photon.alive && photon.weight == 1e-3 && copies == 0);
            killed += usize::from(!check(1e-3, false, &mut rng).0.alive);
        }
        assert!(killed > 150, "{killed} of 200 rouletted");
        // Above the window: split either way, the weight kept.
        for streaming in [true, false] {
            let (photon, copies) = check(2.0, streaming, &mut rng);
            assert_eq!(copies, 3, "streaming {streaming}");
            assert!((photon.weight * 4.0 - 2.0).abs() < 1e-12);
        }
    }

    #[test]
    fn weight_cutoff_roulette_survives_below_threshold_and_kills_above() {
        // Survival probability = weight / weight_survive = 0.1 / 1.0 = 0.1.
        assert_eq!(weight_cutoff_roulette(0.1, 1.0, 0.05), Some(1.0)); // xi < p -> survive at weight_survive
        assert_eq!(weight_cutoff_roulette(0.1, 1.0, 0.5), None); // xi >= p -> killed
                                                                 // xi exactly at the threshold is killed (strict `<`).
        assert_eq!(weight_cutoff_roulette(0.1, 1.0, 0.1), None);
        // A weight already at weight_survive always survives (p = 1.0 > any xi < 1).
        assert_eq!(weight_cutoff_roulette(1.0, 1.0, 0.999), Some(1.0));
    }

    #[test]
    fn bank_fluorescence_collect_auger_at_cutoff_is_banked() {
        // Photons exactly at the cutoff are banked (>= comparison).
        let particle = Particle::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0e6);
        let mut bank = ParticleBank::new();
        // A stale entry: the call must clear the buffer it is handed.
        let mut auger = yamc_element::photon::AugerElectrons::new();
        auger.push((2000.0, [0.0, 0.0, 1.0]));
        let banked = bank_fluorescence_collect_auger(
            &[(1000.0, [1.0, 0.0, 0.0], true)],
            &particle,
            1000.0,
            &mut bank,
            false,
            &mut auger,
        );
        assert_eq!(banked, 1000.0);
        assert_eq!(bank.len(), 1);
        assert!(auger.is_empty());
    }

    // --- shared fixtures -------------------------------------------------

    /// Build a minimal void (no-data) material. `calculate_photon_xs`
    /// returns `total = 0.0` for it (empty `cached_elements`), and
    /// `lookup_xs_by_mt` returns 0.0 -- exactly what the void-branch tests
    /// of the sampling/scoring helpers need.
    fn empty_material() -> Material {
        Material::new(std::collections::HashMap::new(), "atom", "sum", None).unwrap()
    }

    /// Build a trivial spherical cell with the given id. The scoring
    /// helpers only read `cell.cell_id`, so the region content is
    /// irrelevant -- any valid region works.
    fn make_cell(cell_id: u32) -> crate::geometry::cell::Cell {
        use crate::geo::Surface;
        use crate::geo::{HalfspaceType, Region};
        let sphere = Surface::new_sphere(0.0, 0.0, 0.0, 1.0, Some(1), None);
        let region = Region::new_from_halfspace(HalfspaceType::Below(Arc::new(sphere)));
        crate::geometry::cell::Cell::new(Some(cell_id), region, None, None)
    }

    /// Build a single-score flux tally with the requested estimator and no
    /// filters. Such a tally has exactly one bin
    /// (bin 0) and scores `weight * track_length` (track-length) or
    /// `weight / Sigma_t` (collision) into it.
    fn flux_tally(estimator: Estimator) -> Tally {
        let mut t = Tally::new();
        t.scores = vec![Score::Flux(FluxScore)];
        t.estimator = estimator;
        t
    }

    /// Read the contribution scored into bin 0 of tally 0 for the current
    /// (not-yet-finished) history. Returns 0.0 if nothing was scored.
    fn bin0(welford: &WelfordWorkerState) -> f64 {
        welford.tallies[0]
            .scratch_map
            .get(&0u32)
            .copied()
            .unwrap_or(0.0)
    }

    // --- cell_mean_chord -------------------------------------------------
    //
    // Implements the isotropic mean chord of the bbox, 4V / S, with
    //   V = a*b*c,  S = 2(ab + bc + ca).
    // Unbounded -> INFINITY; zero-surface (degenerate) -> 0.

    #[test]
    fn cell_mean_chord_unit_cube() {
        // a=b=c=1: V=1, S=6 -> 4*1/6 = 2/3.
        let bbox = crate::geo::BoundingBox::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        let chord = cell_mean_chord(&bbox);
        assert!((chord - 2.0 / 3.0).abs() < 1e-15, "got {chord}");
    }

    #[test]
    fn cell_mean_chord_cuboid() {
        // a=2, b=3, c=4: V=24, S=2(6+12+8)=52 -> 4*24/52 = 96/52 = 24/13.
        let bbox = crate::geo::BoundingBox::new([0.0, 0.0, 0.0], [2.0, 3.0, 4.0]);
        let chord = cell_mean_chord(&bbox);
        assert!((chord - 24.0 / 13.0).abs() < 1e-15, "got {chord}");
    }

    #[test]
    fn cell_mean_chord_offset_box_uses_widths_only() {
        // Translating the box must not change the chord (depends on widths,
        // not absolute position): widths 2x3x4 again -> 24/13.
        let bbox = crate::geo::BoundingBox::new([-5.0, 10.0, 7.0], [-3.0, 13.0, 11.0]);
        let chord = cell_mean_chord(&bbox);
        assert!((chord - 24.0 / 13.0).abs() < 1e-15, "got {chord}");
    }

    #[test]
    fn cell_mean_chord_unbounded_is_infinite() {
        let bbox =
            crate::geo::BoundingBox::new([f64::NEG_INFINITY, 0.0, 0.0], [f64::INFINITY, 1.0, 1.0]);
        assert_eq!(cell_mean_chord(&bbox), f64::INFINITY);
    }

    #[test]
    fn cell_mean_chord_degenerate_zero_surface() {
        // A box with two zero widths has zero surface area -> 0 (the
        // surface <= 0 guard), not NaN from a 0/0 division.
        let bbox = crate::geo::BoundingBox::new([0.0, 0.0, 0.0], [5.0, 0.0, 0.0]);
        assert_eq!(cell_mean_chord(&bbox), 0.0);
    }

    // --- sample_distance_to_collision -----------------------------------
    //
    // Photon path: -ln(xi)/Sigma_t when Sigma_t > 0, else INFINITY.
    // Neutron path: defers to Material::sample_collision_data.
    // Void cell (no material): always INFINITY. The Sigma_t > 0 branch
    // needs a material carrying loaded photon-element data (heavy on-disk
    // fixtures), so it is exercised by the data-backed integration tests in
    // crates/yamc/tests/, not here; the deterministic control-flow branches
    // (void, zero-XS) are unit-tested below.

    #[test]
    fn sample_distance_void_photon_is_infinite() {
        let mut p = Particle::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0e6);
        p.particle_type = ParticleType::Photon;
        let mut rng = FastRng::new(1);
        let out = sample_distance_to_collision(&p, None, &mut PhotonXsCache::default(), &mut rng);
        assert_eq!(out.dist_collision, f64::INFINITY);
        assert!(out.photon_macro_xs.is_none());
        assert!(out.collision_data.is_none());
    }

    #[test]
    fn sample_distance_void_neutron_is_infinite() {
        let p = Particle::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0e6);
        let mut rng = FastRng::new(1);
        let out = sample_distance_to_collision(&p, None, &mut PhotonXsCache::default(), &mut rng);
        assert_eq!(out.dist_collision, f64::INFINITY);
        assert!(out.collision_data.is_none());
        assert!(out.photon_macro_xs.is_none());
    }

    #[test]
    fn sample_distance_photon_zero_xs_is_infinite() {
        // A material with no element data has total photon XS == 0, so the
        // `xs.total > 0.0` guard fails and the distance is INFINITY (rather
        // than -ln(xi)/0 = +/-inf/NaN). The returned `photon_macro_xs` is
        // still Some (the zero-valued lookup), which downstream code relies
        // on for the photon branch.
        let mat = Arc::new(empty_material());
        let mut p = Particle::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0e6);
        p.particle_type = ParticleType::Photon;
        let mut rng = FastRng::new(42);
        let out =
            sample_distance_to_collision(&p, Some(&mat), &mut PhotonXsCache::default(), &mut rng);
        assert_eq!(out.dist_collision, f64::INFINITY);
        let xs = out.photon_macro_xs.expect("photon path returns Some(xs)");
        assert_eq!(xs.total, 0.0);
    }

    // Note: the neutron path with a material present defers to
    // Material::sample_collision_data, which requires a built neutron XS
    // cache (loaded nuclear data). That branch is covered by the
    // data-backed integration tests; the void (None material) neutron path
    // above already pins the in-isolation INFINITY behavior.

    // --- score_track_length_segment -------------------------------------
    //
    // For a flux-only TrackLength tally with no filters, each segment of
    // length `dist` contributes `weight * dist` to bin 0. The returned
    // end position is `position + direction * dist`.

    #[test]
    fn score_track_length_flux_contribution() {
        let cell = make_cell(1);
        let tally = flux_tally(Estimator::TrackLength);
        let tallies = [&tally];
        let mut welford = WelfordWorkerState::new(&[tally.num_bins()]);

        let mut p = Particle::new([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], 1.0e6);
        p.weight = 0.5;
        let dist = 4.0;

        let end = score_track_length_segment(
            &p,
            &cell,
            None, // void cell: flux scoring needs no material data
            None,
            dist,
            None,
            &tallies,
            None,
            &mut welford,
            None,
        );

        // flux = weight * dist = 0.5 * 4.0 = 2.0
        assert!(
            (bin0(&welford) - 2.0).abs() < 1e-12,
            "got {}",
            bin0(&welford)
        );
        // end position = start + dir * dist along +x.
        assert!((end[0] - 5.0).abs() < 1e-12);
        assert_eq!(end[1], 2.0);
        assert_eq!(end[2], 3.0);
    }

    #[test]
    fn score_track_length_skips_collision_estimator_tally() {
        // A Collision-estimator tally must NOT be scored by the
        // track-length helper (it scores at collision sites instead).
        let cell = make_cell(1);
        let tally = flux_tally(Estimator::Collision);
        let tallies = [&tally];
        let mut welford = WelfordWorkerState::new(&[tally.num_bins()]);

        let p = Particle::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0e6);
        let _ = score_track_length_segment(
            &p,
            &cell,
            None,
            None,
            4.0,
            None,
            &tallies,
            None,
            &mut welford,
            None,
        );
        assert_eq!(bin0(&welford), 0.0);
    }

    // --- score_collision_event ------------------------------------------
    //
    // For a flux-only Collision-estimator tally, a neutron collision with
    // total XS Sigma_t contributes the unbiased estimator weight / Sigma_t
    // to bin 0. Sigma_t comes from the URR struct when supplied.

    #[test]
    fn score_collision_flux_contribution() {
        let cell = make_cell(1);
        let mat = empty_material();
        let tally = flux_tally(Estimator::Collision);
        let tallies = [&tally];
        let mut welford = WelfordWorkerState::new(&[tally.num_bins()]);

        let mut p = Particle::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0e6);
        p.weight = 2.0;
        // Supply Sigma_t via the URR struct so we don't depend on loaded
        // nuclear data: total = 4.0 -> flux = weight / Sigma_t = 2 / 4 = 0.5.
        let urr = UrrMacroXs {
            total: 4.0,
            elastic: 0.0,
            fission: 0.0,
            capture: 0.0,
            absorption: 0.0,
            random: 0.5,
        };

        score_collision_event(
            &p,
            &cell,
            &mat,
            None,
            Some(&urr),
            None,
            &tallies,
            &mut welford,
            None,
            1.0,
        );

        assert!(
            (bin0(&welford) - 0.5).abs() < 1e-12,
            "got {}",
            bin0(&welford)
        );
    }

    #[test]
    fn score_collision_skips_track_length_tally() {
        // A TrackLength-estimator tally must be ignored by the
        // collision-event helper.
        let cell = make_cell(1);
        let mat = empty_material();
        let tally = flux_tally(Estimator::TrackLength);
        let tallies = [&tally];
        let mut welford = WelfordWorkerState::new(&[tally.num_bins()]);

        let p = Particle::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0e6);
        let urr = UrrMacroXs {
            total: 4.0,
            elastic: 0.0,
            fission: 0.0,
            capture: 0.0,
            absorption: 0.0,
            random: 0.5,
        };
        score_collision_event(
            &p,
            &cell,
            &mat,
            None,
            Some(&urr),
            None,
            &tallies,
            &mut welford,
            None,
            1.0,
        );
        assert_eq!(bin0(&welford), 0.0);
    }

    #[test]
    fn score_collision_zero_xs_no_contribution() {
        // Sigma_t <= 0 (no URR, empty material -> MT-1 lookup is 0) must
        // score nothing, never dividing by zero.
        let cell = make_cell(1);
        let mat = empty_material();
        let tally = flux_tally(Estimator::Collision);
        let tallies = [&tally];
        let mut welford = WelfordWorkerState::new(&[tally.num_bins()]);

        let p = Particle::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0e6);
        score_collision_event(
            &p,
            &cell,
            &mat,
            None,
            None,
            None,
            &tallies,
            &mut welford,
            None,
            1.0,
        );
        assert_eq!(bin0(&welford), 0.0);
    }

    // --- score_woodcock_flight_estimator --------------------------------
    //
    // The delta-tracking flux estimator scores weight / Sigma_maj into each
    // TrackLength tally at every delta-collision (the collision-density
    // estimator with total_xs = Sigma_maj). Collision-estimator tallies are
    // ignored (they score at real collisions).

    #[test]
    fn woodcock_flux_contribution() {
        let cell = make_cell(1);
        let tally = flux_tally(Estimator::TrackLength);
        let tallies = [&tally];
        let mut welford = WelfordWorkerState::new(&[tally.num_bins()]);

        let mut p = Particle::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0e6);
        p.weight = 3.0;
        let sigma_maj = 6.0; // flux = weight / Sigma_maj = 3 / 6 = 0.5

        score_woodcock_flight_estimator(
            &p,
            &cell,
            None, // flux scoring needs no material data
            None,
            sigma_maj,
            None,
            None,
            &tallies,
            &[false],
            None,
            &mut welford,
            None,
            1.0,
        );

        assert!(
            (bin0(&welford) - 0.5).abs() < 1e-12,
            "got {}",
            bin0(&welford)
        );
    }

    #[test]
    fn woodcock_skips_collision_estimator_tally() {
        // A Collision-estimator tally must not be scored by the Woodcock
        // flight estimator.
        let cell = make_cell(1);
        let tally = flux_tally(Estimator::Collision);
        let tallies = [&tally];
        let mut welford = WelfordWorkerState::new(&[tally.num_bins()]);

        let p = Particle::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0e6);
        score_woodcock_flight_estimator(
            &p,
            &cell,
            None,
            None,
            6.0,
            None,
            None,
            &tallies,
            &[false],
            None,
            &mut welford,
            None,
            1.0,
        );
        assert_eq!(bin0(&welford), 0.0);
    }

    // --- true track-length mesh scoring under Woodcock -----

    /// Single-score flux tally on a 2x1x1 mesh over [0,10]^3 (bin
    /// boundary at x=5) with the requested estimator and extra filters.
    fn mesh_flux_tally(
        estimator: Estimator,
        extra_filters: Vec<yamc_tallies::filter::Filter>,
    ) -> Tally {
        use yamc_tallies::filter::mesh::MeshFilter;
        use yamc_tallies::mesh::RegularRectangularMesh;
        let mesh = RegularRectangularMesh::new([0.0, 0.0, 0.0], [10.0, 10.0, 10.0], [2, 1, 1]);
        let mut t = Tally::new();
        t.scores = vec![Score::Flux(FluxScore)];
        t.estimator = estimator;
        t.filters = vec![yamc_tallies::filter::Filter::Mesh(MeshFilter::new(mesh))];
        t.filters.extend(extra_filters);
        t
    }

    #[test]
    fn mesh_track_length_eligibility() {
        use yamc_tallies::filter::Filter;
        use yamc_tallies::tally::{Mt, ReactionRateScore};
        use yamc_tallies::CellFilter;

        // The one shape that qualifies: TrackLength + mesh + flux-only.
        assert!(woodcock_mesh_track_length_eligible(&mesh_flux_tally(
            Estimator::TrackLength,
            vec![]
        )));
        // Collision estimator: scores at real collisions, untouched.
        assert!(!woodcock_mesh_track_length_eligible(&mesh_flux_tally(
            Estimator::Collision,
            vec![]
        )));
        // No mesh filter: cell tallies keep the flight estimator.
        assert!(!woodcock_mesh_track_length_eligible(&flux_tally(
            Estimator::TrackLength
        )));
        // Cell filter: the segment spans unidentified cells.
        assert!(!woodcock_mesh_track_length_eligible(&mesh_flux_tally(
            Estimator::TrackLength,
            vec![Filter::Cell(CellFilter::from_id(1))]
        )));
        // XS-weighted score: needs the local material, ineligible.
        let mut rxrate = mesh_flux_tally(Estimator::TrackLength, vec![]);
        rxrate.scores = vec![Score::ReactionRate(ReactionRateScore::from_mt(Mt::new(
            105,
        )))];
        assert!(!woodcock_mesh_track_length_eligible(&rxrate));
    }

    #[test]
    fn mesh_segment_scoring_apportions_track_length() {
        // Flight from x=1 to x=7 (length 6) across the bin boundary at
        // x=5: bin 0 gets 4/6 of the track length, bin 1 gets 2/6,
        // each times weight.
        let tally = mesh_flux_tally(Estimator::TrackLength, vec![]);
        let tallies = [&tally];
        let eligible = [true];
        let mut welford = WelfordWorkerState::new(&[tally.num_bins()]);

        let mut p = Particle::new([1.0, 5.0, 5.0], [1.0, 0.0, 0.0], 1.0e6);
        p.weight = 2.0;
        p.move_by(6.0); // last_position = (1,5,5), position = (7,5,5)

        score_woodcock_mesh_track_length(&p, p.position, 6.0, &tallies, &eligible, &mut welford);

        let bin = |idx: u32| -> f64 {
            welford.tallies[0]
                .scratch_map
                .get(&idx)
                .copied()
                .unwrap_or(0.0)
        };
        assert!((bin(0) - 8.0).abs() < 1e-12, "bin 0 got {}", bin(0));
        assert!((bin(1) - 4.0).abs() < 1e-12, "bin 1 got {}", bin(1));
    }

    #[test]
    fn mesh_segment_scoring_skips_ineligible() {
        // With the eligibility flag false, the segment scorer must not
        // touch the tally (it is scored by the flight estimator instead).
        let tally = mesh_flux_tally(Estimator::TrackLength, vec![]);
        let tallies = [&tally];
        let mut welford = WelfordWorkerState::new(&[tally.num_bins()]);

        let mut p = Particle::new([1.0, 5.0, 5.0], [1.0, 0.0, 0.0], 1.0e6);
        p.move_by(6.0);
        score_woodcock_mesh_track_length(&p, p.position, 6.0, &tallies, &[false], &mut welford);
        assert_eq!(bin0(&welford), 0.0);
    }

    // --- woodcock_flight_exit -------------------------------

    use crate::geo::{HalfspaceType, Region, RegionExpr};
    use crate::geometry::Geometry;

    /// Vacuum sphere of the given radius at the origin (void cell).
    fn vacuum_sphere_geometry(radius: f64) -> GeometryKind {
        let sphere = Arc::new(crate::geo::Surface::new_sphere(
            0.0,
            0.0,
            0.0,
            radius,
            Some(1),
            None,
        ));
        let mut sphere = (*sphere).clone();
        sphere.boundary = crate::geo::BoundaryType::Vacuum;
        let sphere = Arc::new(sphere);
        let region = Region::new_from_halfspace(HalfspaceType::Below(sphere));
        let cell = crate::geometry::cell::Cell::new(Some(1), region, None, None);
        GeometryKind::Csg(Geometry::new(vec![cell], Vec::new()).unwrap())
    }

    /// Two vacuum-bounded boxes: A spans x[-2,2] y[-6,6] z[-1,1]; B spans
    /// x[4,8] y[-1,1] z[-1,1]. B's infinite y=+-1 planes slice through A.
    fn disjoint_boxes_geometry() -> GeometryKind {
        fn plane(a: f64, b: f64, c: f64, d: f64, id: usize) -> Arc<crate::geo::Surface> {
            Arc::new(crate::geo::Surface {
                surface_id: Some(id),
                kind: crate::geo::SurfaceKind::Plane { a, b, c, d },
                boundary: crate::geo::BoundaryType::Vacuum,
                name: None,
            })
        }
        fn boxed(
            id_base: usize,
            x: (f64, f64),
            y: (f64, f64),
            z: (f64, f64),
        ) -> (crate::geometry::cell::Cell, Vec<Arc<crate::geo::Surface>>) {
            let xs = (
                plane(1.0, 0.0, 0.0, x.0, id_base),
                plane(1.0, 0.0, 0.0, x.1, id_base + 1),
            );
            let ys = (
                plane(0.0, 1.0, 0.0, y.0, id_base + 2),
                plane(0.0, 1.0, 0.0, y.1, id_base + 3),
            );
            let zs = (
                plane(0.0, 0.0, 1.0, z.0, id_base + 4),
                plane(0.0, 0.0, 1.0, z.1, id_base + 5),
            );
            let expr = RegionExpr::Intersection(
                Box::new(RegionExpr::Intersection(
                    Box::new(RegionExpr::Intersection(
                        Box::new(RegionExpr::Halfspace(HalfspaceType::Above(xs.0.clone()))),
                        Box::new(RegionExpr::Halfspace(HalfspaceType::Below(xs.1.clone()))),
                    )),
                    Box::new(RegionExpr::Intersection(
                        Box::new(RegionExpr::Halfspace(HalfspaceType::Above(ys.0.clone()))),
                        Box::new(RegionExpr::Halfspace(HalfspaceType::Below(ys.1.clone()))),
                    )),
                )),
                Box::new(RegionExpr::Intersection(
                    Box::new(RegionExpr::Halfspace(HalfspaceType::Above(zs.0.clone()))),
                    Box::new(RegionExpr::Halfspace(HalfspaceType::Below(zs.1.clone()))),
                )),
            );
            let cell =
                crate::geometry::cell::Cell::new(Some(id_base as u32), Region { expr }, None, None);
            (cell, vec![xs.0, xs.1, ys.0, ys.1, zs.0, zs.1])
        }
        let (cell_a, _) = boxed(10, (-2.0, 2.0), (-6.0, 6.0), (-1.0, 1.0));
        let (cell_b, _) = boxed(20, (4.0, 8.0), (-1.0, 1.0), (-1.0, 1.0));
        GeometryKind::Csg(Geometry::new(vec![cell_a, cell_b], Vec::new()).unwrap())
    }

    fn run_exit(
        geometry: &GeometryKind,
        start: [f64; 3],
        direction: [f64; 3],
        d_flight: f64,
    ) -> Option<f64> {
        let mut nl = NeighborLists::new(geometry.num_cells());
        let cell_idx = geometry
            .cells()
            .iter()
            .position(|c| c.region.contains((start[0], start[1], start[2])))
            .expect("start must be inside a cell");
        woodcock_flight_exit(
            geometry,
            &mut nl,
            geometry.vacuum_surfaces(),
            cell_idx,
            start,
            direction,
            d_flight,
        )
    }

    #[test]
    fn flight_exit_found_at_boundary() {
        let g = vacuum_sphere_geometry(3.0);
        let exit = run_exit(&g, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0)
            .expect("flight past the boundary must report the exit");
        assert!((exit - 3.0).abs() < 1e-6, "exit at {exit}, expected 3.0");
    }

    #[test]
    fn flight_shorter_than_boundary_is_none() {
        let g = vacuum_sphere_geometry(3.0);
        assert_eq!(run_exit(&g, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0), None);
    }

    #[test]
    fn in_geometry_crossing_is_skipped() {
        // +y flight from (0,-3,0) inside box A crosses box B's infinite
        // y=-1 and y=+1 plane extensions while still inside A; the true
        // exit is A's y=6 face.
        let g = disjoint_boxes_geometry();
        let exit =
            run_exit(&g, [0.0, -3.0, 0.0], [0.0, 1.0, 0.0], 100.0).expect("must exit at y=6");
        assert!((exit - 9.0).abs() < 1e-6, "exit at {exit}, expected 9.0");
    }

    #[test]
    fn first_true_exit_wins_over_later_body() {
        // +x flight from inside A: exits A at x=2 even though body B
        // (and its far side) lie further along the ray.
        let g = disjoint_boxes_geometry();
        let exit = run_exit(&g, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 100.0).expect("must exit at x=2");
        assert!((exit - 2.0).abs() < 1e-6, "exit at {exit}, expected 2.0");
    }

    #[test]
    fn start_near_boundary_terminates() {
        // Born within 1e-8 of the boundary, flying outward: the helper
        // must return promptly (no loop) with a tiny or skipped exit.
        let g = vacuum_sphere_geometry(3.0);
        let exit = run_exit(&g, [3.0 - 5e-9, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0);
        if let Some(d) = exit {
            assert!(d < 1e-6, "exit distance {d} should be tiny");
        }
    }

    #[test]
    fn apply_weight_window_counts_each_outcome() {
        use crate::track::NoOpTracker;
        use crate::variance_reduction::WeightWindowBounds;
        use yamc_particle::ParticleType;
        use yamc_tallies::mesh::RegularRectangularMesh;
        // One voxel over [0, 10]^3 with the window [1, 5].
        let ww = WeightWindowBounds {
            mesh: RegularRectangularMesh::new([0.0; 3], [10.0; 3], [1, 1, 1]),
            particle: ParticleType::Neutron,
            energy_bins: None,
            lower_bounds: vec![1.0],
            upper_bounds: vec![5.0],
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 0.01,
            checks: None,
            crossing_factor: crate::variance_reduction::DEFAULT_CROSSING_FACTOR,
            interpolated: false,
            scatter_aim: true,
            direction_lobes: None,
        };
        let windows = [&ww];
        let cell = make_cell(1);
        let mut rng = FastRng::new(7);
        let mut tracker = NoOpTracker::new();
        let mut bank = ParticleBank::new();
        let mut hit = |weight: f64, position: [f64; 3], bank: &mut ParticleBank| {
            let mut p = Particle::new(position, [1.0, 0.0, 0.0], 1.0e6);
            p.weight = weight;
            apply_weight_window(
                &windows,
                None,
                1.0,
                &mut p,
                &cell,
                &mut rng,
                bank,
                &mut tracker,
            );
            p
        };
        let inside = [5.0, 5.0, 5.0];
        hit(20.0, inside, &mut bank); // 4 copies of 5: 3 split copies
        hit(100.0, inside, &mut bank); // needs 20, capped at max_split: 9 copies
        hit(3.0, inside, &mut bank); // in its window
        hit(0.5, inside, &mut bank); // below it: roulette
                                     // Below the floor, which is below the window: the floor's roulette,
                                     // counted as the window's. Survives (p = 0.99).
        let floored = hit(0.0099, inside, &mut bank);
        hit(3.0, [50.0, 5.0, 5.0], &mut bank); // outside the mesh: no window
        bank.finish_history(6);
        let c = bank.ww_counts();
        assert_eq!(c.histories, 1);
        assert_eq!(c.particles, 6);
        assert_eq!(c.checks, 5);
        assert_eq!(c.no_window, 1);
        assert_eq!((c.split_events, c.split_copies), (2, 12));
        assert_eq!(c.splits_capped_at_max_split, 1);
        assert_eq!(c.roulette_kills + c.roulette_survivals, 2);
        assert_eq!(c.weight_floor_roulettes, 0);
        assert_eq!(c.weight_floor_kills, 0);
        assert!(floored.alive);
        assert_eq!(floored.weight, 0.01); // the floor is the survivor weight
        assert_eq!(c.max_split_copies_per_history, 12);
        assert_eq!((c.histories_at_split_budget, c.splits_cut_short), (0, 0));

        // A history that runs into the split budget: 9 copies a split, so the
        // split that would pass the budget makes the copies that fit and is
        // refused the rest, and one more check after that makes no split.
        bank.clear();
        let splits = WW_SPLIT_BUDGET_PER_HISTORY / 9;
        for _ in 0..splits + 2 {
            hit(100.0, inside, &mut bank);
        }
        bank.finish_history(1);
        let c = bank.ww_counts();
        let made = WW_SPLIT_BUDGET_PER_HISTORY as u64;
        let asked = 9 * (splits as u64 + 2);
        assert_eq!(c.histories, 2);
        assert_eq!(c.histories_at_split_budget, 1);
        assert_eq!(c.splits_cut_short, asked - made);
        assert_eq!(c.max_split_copies_per_history, made);
        // The check after the budget ran out split nothing, so it is not
        // counted as a split capped at max_split.
        assert_eq!(c.split_events, splits as u64 + 3);
        assert_eq!(c.splits_capped_at_max_split, splits as u64 + 2);

        // Roulette kills give budget back: a history that has made the whole
        // budget's copies and then lost some to roulette splits again, as far
        // as the kills allow.
        bank.clear();
        for _ in 0..splits + 2 {
            hit(100.0, inside, &mut bank);
        }
        assert_eq!(bank.ww_budget_used(), WW_SPLIT_BUDGET_PER_HISTORY);
        for _ in 0..5 {
            bank.record_ww_roulette(false);
        }
        hit(100.0, inside, &mut bank);
        assert_eq!(bank.ww_splits(), WW_SPLIT_BUDGET_PER_HISTORY + 5);
        assert_eq!(bank.ww_budget_used(), WW_SPLIT_BUDGET_PER_HISTORY);
        bank.finish_history(1);
        let c = bank.ww_counts();
        assert_eq!(c.max_split_copies_per_history, made + 5);

        // But not without end: where roulette kills every copy a split makes,
        // the copies held never reach the budget, and the limit on the copies
        // made stops the splitting. The particle it refuses keeps its weight.
        let mut churning = ParticleBank::new();
        for _ in 0..WW_SPLIT_COPIES_PER_HISTORY / 9 + 2 {
            hit(100.0, inside, &mut churning);
            while churning.pop_particle().is_some() {
                churning.record_ww_roulette(false);
            }
        }
        assert!(churning.ww_budget_used() < WW_SPLIT_BUDGET_PER_HISTORY);
        assert_eq!(churning.ww_splits(), WW_SPLIT_COPIES_PER_HISTORY);
        assert_eq!(hit(100.0, inside, &mut churning).weight, 100.0);
        churning.finish_history(1);
        assert_eq!(churning.ww_counts().histories_at_split_budget, 1);

        // A bank with tighter limits stops at those, on every history.
        let limits = SplitLimits { held: 20, made: 50 };
        let mut limited = ParticleBank::new().with_split_limits(limits);
        for _ in 0..2 {
            limited.clear();
            for _ in 0..5 {
                hit(100.0, inside, &mut limited);
            }
            assert_eq!(limited.ww_splits(), limits.held);
            for _ in 0..10 {
                while limited.pop_particle().is_some() {
                    limited.record_ww_roulette(false);
                }
                hit(100.0, inside, &mut limited);
            }
            assert_eq!(limited.ww_splits(), limits.made);
            assert_eq!(hit(100.0, inside, &mut limited).weight, 100.0);
        }

        // Merging adds the counts and keeps the larger maxima.
        let mut total = c;
        total.merge(&c);
        assert_eq!(total.histories, 6);
        assert_eq!(total.max_split_copies_per_history, made + 5);
    }

    #[test]
    fn floor_roulettes_count_where_the_floor_is_above_the_window() {
        use crate::track::NoOpTracker;
        use crate::variance_reduction::WeightWindowBounds;
        use yamc_particle::ParticleType;
        use yamc_tallies::mesh::RegularRectangularMesh;
        // The window [0.001, 0.005] under a floor of 0.01.
        let ww = WeightWindowBounds {
            mesh: RegularRectangularMesh::new([0.0; 3], [10.0; 3], [1, 1, 1]),
            particle: ParticleType::Neutron,
            energy_bins: None,
            lower_bounds: vec![0.001],
            upper_bounds: vec![0.005],
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 0.01,
            checks: None,
            crossing_factor: crate::variance_reduction::DEFAULT_CROSSING_FACTOR,
            interpolated: false,
            scatter_aim: true,
            direction_lobes: None,
        };
        let windows = [&ww];
        let cell = make_cell(1);
        let mut rng = FastRng::new(7);
        let mut tracker = NoOpTracker::new();
        let mut bank = ParticleBank::new();
        // In its window, but below the floor: the floor overrides the window.
        let mut p = Particle::new([5.0; 3], [1.0, 0.0, 0.0], 1.0e6);
        p.weight = 0.003;
        apply_weight_window(
            &windows,
            None,
            1.0,
            &mut p,
            &cell,
            &mut rng,
            &mut bank,
            &mut tracker,
        );
        bank.finish_history(1);
        let c = bank.ww_counts();
        assert_eq!(c.weight_floor_roulettes, 1);
        assert_eq!(c.roulette_kills + c.roulette_survivals, 0);
        assert!(p.weight == 0.0 || p.weight == 0.01);
    }
}
