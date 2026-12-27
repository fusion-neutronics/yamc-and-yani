//! Tally scoring helpers: track-length segment, collision-event, and the
//! Woodcock flight (collision-density) estimator.
//!
//! Real collision scores use the arrival likelihood before the sampled
//! reaction updates it. The collision density's total cross-section ratio
//! cancels the estimator's inverse-total ratio; only the score response's
//! own ratio remains. Photon analog heating carries its inherited ratio.

use super::replica::{ReplicaContext, ReplicaSegment};
use super::*;
use yamc_tallies::tally::{ScoreEvent, Track};
use yamc_tallies::welford::WelfordWorkerState;

/// The event of `particle` where it is, in cell `cell_id` filled with `material`.
#[inline(always)]
pub(super) fn event_at<'a>(
    particle: &yamc_particle::particle::Particle,
    cell_id: Option<u32>,
    material: Option<&'a Material>,
    material_id: Option<u32>,
    urr_xs: Option<&'a UrrMacroXs>,
    photon_xs: Option<&'a yamc_materials::MacroPhotonXS>,
) -> ScoreEvent<'a> {
    ScoreEvent {
        particle_type: particle.particle_type,
        energy: particle.energy,
        weight: particle.weight,
        position: particle.position,
        cell_id,
        material,
        material_id,
        urr_xs,
        photon_xs,
        parent_nuclide: particle.parent_nuclide,
    }
}

/// Store what `score` contributes to tally `tally_idx` in the worker's
/// history, and the replicas' share of it where the tally has them: each
/// score's factors at `replica`, for a particle of energy `energy`.
#[inline(always)]
fn score_into(
    worker: &mut WelfordWorkerState,
    tally_idx: usize,
    tally: &Tally,
    replica: Option<&ReplicaSegment>,
    energy: f64,
    score: impl FnOnce(&mut dyn FnMut(usize, f64)),
) {
    let Some(replica) = replica.filter(|_| worker.has_replicas(tally_idx)) else {
        return score(&mut |bin, value| worker.add_contribution(tally_idx, bin, value));
    };
    let factors: Vec<Vec<f64>> = tally
        .scores
        .iter()
        .map(|score| replica.factors_for(score, energy))
        .collect();
    score(&mut |bin, value| {
        worker.add_contribution(tally_idx, bin, value);
        let factors = &factors[tally.score_index_of_bin(bin)];
        worker.add_replica_contribution(tally_idx, bin, value, factors);
    });
}

/// Score a single straight-line transport segment of length `dist` into
/// every per-history tally and the optional transmutation tally. Returns
/// the segment's end position so the caller can pass it to a tracker
/// (surface-crossing event) without recomputing.
///
/// Shared by the surface-crossing and the collision branches of the
/// inner transport loop. `#[inline(always)]` keeps the call-site free.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_track_length_segment(
    particle: &yamc_particle::particle::Particle,
    cell: &crate::geometry::cell::Cell,
    cell_material: Option<&Arc<Material>>,
    material_id: Option<u32>,
    dist: f64,
    urr_macro_xs: Option<&UrrMacroXs>,
    tallies: &[&Tally],
    transmutation_tallies: Option<&TransmutationTallies>,
    welford_worker: &mut WelfordWorkerState,
    replica: Option<&ReplicaSegment>,
) -> [f64; 3] {
    let material_ref = cell_material.map(|m| m.as_ref());
    let end_position = [
        particle.position[0] + particle.direction[0] * dist,
        particle.position[1] + particle.direction[1] * dist,
        particle.position[2] + particle.direction[2] * dist,
    ];
    let mut event = event_at(
        particle,
        cell.cell_id,
        material_ref,
        material_id,
        urr_macro_xs,
        None,
    );
    event.position = end_position;
    let track = Track {
        length: dist,
        start: particle.position,
        direction: particle.direction,
    };
    for (tally_idx, tally) in tallies.iter().enumerate() {
        // Only track-length tallies score here: collision tallies at
        // collision sites, surface tallies at surface crossings.
        if tally.estimator != yamc_tallies::Estimator::TrackLength || tally.is_leakage_tally() {
            continue;
        }
        // The replica factors of a segment: the ratio and the mean survival
        // along it, times the score's own Σ'_x / Σ_x.
        score_into(
            welford_worker,
            tally_idx,
            tally,
            replica,
            particle.energy,
            |out| tally.score_track_length(out, &event, &track),
        );
    }
    // Transmutation reaction rates are neutron rates: a photon's track in
    // the same material is not neutron flux.
    if let (Some(dep_tallies), Some(mat_ref), yamc_particle::ParticleType::Neutron) =
        (transmutation_tallies, material_ref, particle.particle_type)
        && let Some(split) = dep_tallies.region_split()
    {
        // Regions that are parts of cells (cell-under-mesh R2S): the flight
        // is scored into each one it crosses, with its length there.
        let urr_random = yamc_particle::particle::urr_to_option(particle.urr_random);
        split.segment(
            cell.cell_id,
            particle.position,
            end_position,
            particle.direction,
            &mut |region, start, fraction| {
                let score = dist * particle.weight * fraction;
                match replica.filter(|_| dep_tallies.replicas().is_some()) {
                    // The ratio integrated over this piece of the flight alone.
                    Some(seg) => dep_tallies.score_with_replicas(
                        region,
                        particle.energy,
                        score,
                        mat_ref,
                        urr_random,
                        &seg.piece_factors(start, fraction),
                        seg.context(),
                    ),
                    None => dep_tallies.score(region, particle.energy, score, mat_ref, urr_random),
                }
            },
        );
    } else if let (
        Some(dep_tallies),
        Some(mat_id),
        Some(mat_ref),
        yamc_particle::ParticleType::Neutron,
    ) = (
        transmutation_tallies,
        material_id,
        material_ref,
        particle.particle_type,
    ) {
        // Weighted track length: under survival biasing (and any future
        // weighted technique) the particle carries weight < 1, and the
        // transmutation rates must see it. Analog weight is 1, so this is
        // bit-identical for analog runs.
        // The band the flight was drawn against, which the ordinary tallies
        // beside it read too: the rates take the self-shielding it carries.
        let urr_random = yamc_particle::particle::urr_to_option(particle.urr_random);
        match replica.filter(|_| dep_tallies.replicas().is_some()) {
            // Every replica's score too, under the segment's replica factors.
            Some(seg) => dep_tallies.score_with_replicas(
                mat_id,
                particle.energy,
                dist * particle.weight,
                mat_ref,
                urr_random,
                seg.track_factors(),
                seg.context(),
            ),
            None => dep_tallies.score(
                mat_id,
                particle.energy,
                dist * particle.weight,
                mat_ref,
                urr_random,
            ),
        }
    }
    end_position
}

/// Score all tallies that opted into `Estimator::Collision` at the
/// current particle position. Called once per neutron collision, right
/// after `particle.move_by(dist_collision)` lands the particle at the
/// collision site. The total macroscopic cross section `total_xs`
/// (Σ_t) is the URR-modified value if URR is active, else the smooth
/// material lookup; it's the same Σ_t the distance was sampled against,
/// so `weight / total_xs` is the unbiased collision-estimator flux
/// contribution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_collision_event(
    particle: &yamc_particle::particle::Particle,
    cell: &crate::geometry::cell::Cell,
    material: &Material,
    material_id: Option<u32>,
    urr_macro_xs: Option<&UrrMacroXs>,
    photon_macro_xs: Option<&yamc_materials::MacroPhotonXS>,
    tallies: &[&Tally],
    welford_worker: &mut WelfordWorkerState,
    replica: Option<&ReplicaContext>,
    density_factor: f64,
) {
    // Quick pre-check: avoid the lookup if no tally needs it.
    if !tallies
        .iter()
        .any(|t| t.estimator == yamc_tallies::Estimator::Collision)
    {
        return;
    }
    // Per-particle-type Σ_t: neutrons use the (URR-modified) MT-1 total
    // from the neutron table; photons use the macroscopic photon total.
    // Photons don't have neutron MT 1 in their XS table: `lookup_xs_by_mt(1,
    // ...)` would return 0 and silently drop every collision-estimator
    // contribution.
    let total_xs = density_factor
        * match particle.particle_type {
            yamc_particle::ParticleType::Photon => photon_macro_xs.map_or(0.0, |x| x.total),
            _ => match urr_macro_xs {
                Some(u) => u.total,
                None => material.lookup_xs_by_mt(1, particle.energy),
            },
        };
    if total_xs <= 0.0 {
        return;
    }
    let point =
        replica.and_then(|context| ReplicaSegment::at_point(context, particle, cell.material_idx));
    let event = event_at(
        particle,
        cell.cell_id,
        Some(material),
        material_id,
        urr_macro_xs,
        photon_macro_xs,
    );
    for (tally_idx, tally) in tallies.iter().enumerate() {
        if tally.estimator != yamc_tallies::Estimator::Collision || tally.is_leakage_tally() {
            continue;
        }
        score_into(
            welford_worker,
            tally_idx,
            tally,
            point.as_ref(),
            particle.energy,
            |out| tally.score_collision(out, &event, total_xs, density_factor),
        );
    }
}

/// Score one photon collision's heat into the photon heating tallies:
/// `heat_score` (the analog `E_in - E_out - banked photons`, weighted) into
/// the collision-estimator ones, and `bremsstrahlung_score` (the
/// thick-target bremsstrahlung banked, weighted) out of the track-length
/// ones.
///
/// A track-length tally scores the heating coefficient along the flight,
/// which deposits every electron's and positron's kinetic energy at the
/// collision. Transport also banks their bremsstrahlung, which is tracked
/// and scored again where it is absorbed: in tungsten at 6 MeV that counted
/// 12% more energy than the source emitted. Taking off what was
/// banked, at the collision that banked it, makes the expected deposit the
/// coefficient less the bremsstrahlung, for every channel and lepton
/// spectrum alike, and leaves nothing to take off when the electrons
/// deposit locally.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_photon_heat_event(
    particle: &yamc_particle::particle::Particle,
    cell: &crate::geometry::cell::Cell,
    material: &Material,
    material_id: Option<u32>,
    incoming_weight: f64,
    incoming_energy: f64,
    heat_score: f64,
    bremsstrahlung_score: f64,
    tallies: &[&Tally],
    welford_worker: &mut WelfordWorkerState,
    replica: Option<&ReplicaContext>,
) {
    let point =
        replica.and_then(|context| ReplicaSegment::at_point(context, particle, cell.material_idx));
    let mut event = event_at(
        particle,
        cell.cell_id,
        Some(material),
        material_id,
        None,
        None,
    );
    event.weight = incoming_weight;
    event.energy = incoming_energy;
    for (tally_idx, tally) in tallies.iter().enumerate() {
        let heat_score = match tally.estimator {
            yamc_tallies::Estimator::Collision => heat_score,
            yamc_tallies::Estimator::TrackLength if bremsstrahlung_score != 0.0 => {
                -bremsstrahlung_score
            }
            _ => continue,
        };
        if heat_score == 0.0 {
            continue;
        }
        score_into(
            welford_worker,
            tally_idx,
            tally,
            point.as_ref(),
            incoming_energy,
            |out| tally.score_photon_heat(out, &event, heat_score),
        );
    }
}

/// Woodcock (delta-tracking) flux estimator for `Estimator::TrackLength`
/// tallies, evaluated at one delta-collision.
///
/// Delta tracking never computes boundary crossings, so the classical
/// track-length estimator (weight x path-length-in-cell) is unavailable
/// -- there is no boundary distance to integrate against. The unbiased
/// equivalent is the collision-density estimator evaluated at every
/// delta-collision, real OR virtual: each one contributes
/// `weight x response / Sigma_maj`, where the response is the score's
/// cross section (1 for flux, Sigma_x for a reaction rate). The number
/// of delta-collisions along a path is Poisson with mean
/// `Sigma_maj x path`, so the expectation reproduces the track-length
/// integral -- with no boundary distance, and attributing each
/// contribution to the cell / mesh voxel that actually contains the
/// delta-collision point. Cross-cell flights, escapes (the post-flight
/// point is outside, so nothing is scored), and void-region flux are
/// therefore all handled exactly, with none of the bias of attributing a
/// whole flight segment to a single cell.
///
/// Implemented by reusing [`Tally::score_collision`] with
/// `total_xs = Sigma_maj`. Only fires for TrackLength tallies;
/// Collision-estimator tallies score at real collisions via
/// [`score_collision_event`]. Tallies eligible per
/// [`woodcock_mesh_track_length_eligible`] are skipped here too: they
/// are scored with the true track-length estimator along each flight
/// segment via `score_woodcock_mesh_track_length` instead, so this
/// collision-density path covers only the remaining ineligible class.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_woodcock_flight_estimator(
    particle: &yamc_particle::particle::Particle,
    cell: &crate::geometry::cell::Cell,
    cell_material: Option<&Arc<Material>>,
    material_id: Option<u32>,
    sigma_maj: f64,
    urr_macro_xs: Option<&UrrMacroXs>,
    photon_macro_xs: Option<&yamc_materials::MacroPhotonXS>,
    tallies: &[&Tally],
    tl_mesh_eligible: &[bool],
    transmutation_tallies: Option<&TransmutationTallies>,
    welford_worker: &mut WelfordWorkerState,
    replica: Option<&ReplicaSegment>,
    density_factor: f64,
) {
    let material_ref = cell_material.map(|m| m.as_ref());
    let event = event_at(
        particle,
        cell.cell_id,
        material_ref,
        material_id,
        urr_macro_xs,
        photon_macro_xs,
    );
    // Zipped (not indexed) so this per-delta-collision loop carries no
    // bounds check on the eligibility slice.
    for (tally_idx, (tally, &mesh_eligible)) in tallies.iter().zip(tl_mesh_eligible).enumerate() {
        if tally.estimator != yamc_tallies::Estimator::TrackLength {
            continue;
        }
        if mesh_eligible {
            // Scored with the TRUE track-length estimator along the
            // full flight segment instead.
            continue;
        }
        score_into(
            welford_worker,
            tally_idx,
            tally,
            replica,
            particle.energy,
            |out| tally.score_collision(out, &event, sigma_maj, density_factor),
        );
    }
    // Transmutation reaction rates: the delta-tracking equivalent of a
    // track-length contribution is `weight / Sigma_maj` per
    // delta-collision (weighted for survival biasing; analog weight is
    // 1, so analog runs are bit-identical).
    if let (Some(dep), Some(mref), yamc_particle::ParticleType::Neutron) =
        (transmutation_tallies, material_ref, particle.particle_type)
        && let Some(split) = dep.region_split()
    {
        // Regions that are parts of cells: the region the collision is in.
        if let Some(region) = split.point(cell.cell_id, particle.position) {
            let urr_random = yamc_particle::particle::urr_to_option(particle.urr_random);
            let weighted = particle.weight / sigma_maj;
            match replica.filter(|_| dep.replicas().is_some()) {
                Some(point) => dep.score_with_replicas(
                    region,
                    particle.energy,
                    weighted,
                    mref,
                    urr_random,
                    point.track_factors(),
                    point.context(),
                ),
                None => dep.score(region, particle.energy, weighted, mref, urr_random),
            }
        }
    } else if let (Some(dep), Some(mid), Some(mref), yamc_particle::ParticleType::Neutron) = (
        transmutation_tallies,
        material_id,
        material_ref,
        particle.particle_type,
    ) {
        let weighted = particle.weight / sigma_maj;
        let urr_random = yamc_particle::particle::urr_to_option(particle.urr_random);
        match replica.filter(|_| dep.replicas().is_some()) {
            Some(point) => dep.score_with_replicas(
                mid,
                particle.energy,
                weighted,
                mref,
                urr_random,
                point.track_factors(),
                point.context(),
            ),
            None => dep.score(mid, particle.energy, weighted, mref, urr_random),
        }
    }
}

/// The surfaces that surface-current tallies score on, looked up by the id a
/// boundary crossing reports. Built once per run, and only when some tally
/// scores surfaces, so the crossing hot path pays one `None` check otherwise.
pub(crate) struct SurfaceScoring {
    surfaces: std::collections::HashMap<usize, Arc<crate::geo::Surface>>,
}

impl SurfaceScoring {
    /// Collect the surfaces the surface tallies name, or `None` when no tally
    /// scores surfaces. A surface id that is not in the geometry, or a mesh
    /// geometry (whose crossings are triangles, not the user's surfaces), is
    /// refused here, before any transport.
    pub(crate) fn build(
        geometry: &GeometryKind,
        tallies: &[&Tally],
    ) -> Result<Option<Self>, String> {
        let wanted: std::collections::BTreeSet<usize> = tallies
            .iter()
            .filter_map(|t| t.get_surface_filter())
            .flat_map(|f| f.surface_ids.iter().copied())
            .collect();
        if wanted.is_empty() {
            return Ok(None);
        }
        // Without the mesh feature CSG is the only geometry, so the match
        // cannot fail; it is still the one written for both builds.
        #[cfg_attr(not(feature = "mesh"), allow(clippy::infallible_destructuring_match))]
        let csg = match geometry {
            GeometryKind::Csg(csg) => csg,
            #[cfg(feature = "mesh")]
            GeometryKind::Mesh(_) => {
                return Err(
                    "surface tallies score on CSG surfaces; this model's geometry is a \
                            mesh, so tally a cell instead, or build the boundary as a CSG surface"
                        .to_string(),
                );
            }
        };
        let mut surfaces = std::collections::HashMap::new();
        for cell in &csg.cells {
            for (surface, _sense) in cell.region.surfaces_with_sense() {
                if let Some(id) = surface.surface_id
                    && wanted.contains(&id)
                {
                    surfaces.entry(id).or_insert(surface);
                }
            }
        }
        if let Some(missing) = wanted.iter().find(|id| !surfaces.contains_key(id)) {
            return Err(format!(
                "a surface tally names surface id {missing}, but no cell in the geometry is \
                 bounded by it"
            ));
        }
        Ok(Some(Self { surfaces }))
    }

    /// Score a crossing into every surface tally, if the crossed surface is
    /// one they name. `point` is where the particle meets the surface.
    #[inline]
    pub(crate) fn score_crossing(
        &self,
        particle: &yamc_particle::particle::Particle,
        surface_id: Option<usize>,
        point: [f64; 3],
        tallies: &[&Tally],
        welford_worker: &mut WelfordWorkerState,
    ) {
        let Some(id) = surface_id else { return };
        let Some(surface) = self.surfaces.get(&id) else {
            return;
        };
        let normal = surface.normal(point);
        let d = particle.direction;
        let mu = (d[0] * normal[0] + d[1] * normal[1] + d[2] * normal[2]).clamp(-1.0, 1.0);
        let event = event_at(particle, None, None, None, None, None);
        for (tally_idx, tally) in tallies.iter().enumerate() {
            if tally.is_surface_tally() {
                tally.score_surface_crossing(
                    &mut |bin, value| welford_worker.add_contribution(tally_idx, bin, value),
                    &event,
                    id,
                    mu,
                );
            }
        }
    }
}

/// Score a particle leaving the geometry through a vacuum boundary into
/// every leakage tally, with the weight and energy it leaves with, binned by
/// the cell `cell_index` it leaves from and that cell's material. Replicas
/// take the particle's own likelihood ratios: a leak has no cross section.
#[inline]
pub(crate) fn score_leak(
    particle: &yamc_particle::particle::Particle,
    geometry: &GeometryKind,
    cell_index: usize,
    tallies: &[&Tally],
    welford_worker: &mut WelfordWorkerState,
    replica: Option<&ReplicaContext>,
) {
    let cell = &geometry.cells()[cell_index];
    let material_id = geometry
        .material_for(cell)
        .and_then(|m| m.get_material_id());
    let point =
        replica.and_then(|context| ReplicaSegment::at_point(context, particle, cell.material_idx));
    let event = event_at(particle, cell.cell_id, None, material_id, None, None);
    for (tally_idx, tally) in tallies.iter().enumerate() {
        if tally.is_leakage_tally() {
            score_into(
                welford_worker,
                tally_idx,
                tally,
                point.as_ref(),
                particle.energy,
                |out| tally.score_leakage(out, &event),
            );
        }
    }
}
