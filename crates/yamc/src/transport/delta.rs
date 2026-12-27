//! Delta (Woodcock) tracking, and hybrid tracking's surface steps.

use super::walk::{Place, Walk};
use super::*;
use yamc_materials::Majorant;

/// Hybrid-dispatch budget for Woodcock tracking, in units of expected
/// fictitious collisions per cell crossing. A cell is surface-tracked
/// (rather than delta-tracked) when the expected number of fictitious
/// collisions to cross it,
///
///   `(Σ_global - Σ_local) · mean_chord(cell)`,
///
/// exceeds this budget -- i.e. when Woodcock would churn more than ~1
/// rejection's worth of work that one boundary computation would avoid.
/// This is *cells-per-mean-free-path aware*: a large low-density cell
/// (big chord, like a plasma chamber or air region) is surface-tracked,
/// while a *small* low-density cell (thin shell in a finely diced model)
/// stays on Woodcock -- preserving the boundary-skipping win that pure
/// efficiency thresholding would throw away. Dense cells
/// (Σ_local ≈ Σ_global) have ~0 expected fictitious collisions and stay
/// on Woodcock regardless of size. 1.0 ≈ "surface-track once Woodcock
/// averages more than one fictitious collision crossing the cell".
const WOODCOCK_FICTITIOUS_BUDGET: f64 = 1.0;

/// Mean chord length of a cell, estimated from its region bounding box
/// (4V/S, the isotropic mean chord of the box). Used only by the hybrid
/// dispatch heuristic, so the bbox over-approximation of the cell is
/// fine. An unbounded cell (infinite bbox) returns `f64::INFINITY`,
/// which makes the hybrid always surface-track it (correct: an unbounded
/// cell is effectively infinite chord, so Woodcock would churn).
pub(crate) fn cell_mean_chord(bbox: &crate::geo::BoundingBox) -> f64 {
    let [a, b, c] = bbox.width();
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return f64::INFINITY;
    }
    let surface = 2.0 * (a * b + b * c + c * a);
    if surface <= 0.0 {
        return 0.0;
    }
    4.0 * (a * b * c) / surface
}

/// Woodcock (delta) tracking transport for neutrons + photons. Serves
/// both `TrackingMode::Woodcock` (pure, `hybrid = false`) and
/// `TrackingMode::Hybrid` (`hybrid = true`, the per-cell surface
/// fallback below).
///
/// In the pure path this implementation does **not** call
/// `closest_boundary` in the hot loop. The particle moves the full
/// sampled flight distance and the new cell is found via
/// `find_or_lose_cell` at the post-flight position. That is where the
/// algorithmic win over surface tracking lives.
///
/// To make rejection valid across cell crossings inside a flight, the
/// majorant is `GlobalMajorant` (max Σ_t over all materials in the
/// model). `LocalMajorant`'s per-material bound is unsafe here because
/// a flight crossing from a light material into a dense one could
/// produce Σ_t(new) / Σ_maj(old) > 1.
///
/// Both particle types share the flight/relocate machinery; only the
/// majorant, the cross-section the rejection samples against, and the
/// collision physics differ:
/// - **Neutrons** use `majorant` (the neutron `GlobalMajorant`), sample
///   URR if applicable, and run `Walk::neutron_collision` (which
///   banks secondary photons when `transport_secondary_photons` / `use_decay_photons`
///   are set -- coupled and N1S photons then transport through this same
///   loop).
/// - **Photons** use `photon_majorant` (a `GlobalPhotonMajorant`), are
///   killed below `photon_cutoff_energy`, reject against
///   `calculate_photon_xs().total`, and run `handle_photon_collision`
///   plus analog heating scoring -- mirroring the surface path.
///
/// Per-step algorithm:
/// 1. Sample `d_flight = -ln(ξ) / Σ_maj(E)` at the current position.
/// 2. Score track-length over `[pos, pos + d_flight·direction]`.
/// 3. `particle.move_by(d_flight)`. No boundary check.
/// 4. Relocate at the new position. `None` → lost particle (no vacuum exit was crossed).
/// 5. If the new cell is vacuum, loop (purely fictitious step).
/// 6. Otherwise, accept the collision with probability `Σ_t / Σ_maj`;
///    on accept score collision-estimator tallies and run the
///    type-specific collision handler.
/// 7. Loop continues with `cell_index` set to the post-flight cell.
///
/// When `hybrid` is set, a cell whose expected fictitious-collision count
/// to cross exceeds the budget is instead surface-stepped against its
/// local cross section (one `closest_boundary`, no rejection loop). This
/// keeps voids/large low-density regions from churning the rejection
/// loop while leaving dense cells on the pure path. `cell_mean_chords` is
/// only consulted in this branch, so it may be empty when `hybrid` is
/// false.
pub(crate) fn transport_particle_woodcock<T: Tracker>(
    walk: Walk<'_, T>,
    majorant: &dyn Majorant,
    photon_majorant: Option<&dyn Majorant>,
    cell_mean_chords: &[f64],
    hybrid: bool,
) {
    let any_tl_mesh = walk.ctx.woodcock_tl_mesh_eligible.iter().any(|&b| b);
    let mut delta = DeltaWalk {
        walk,
        majorant,
        photon_majorant,
        cell_mean_chords,
        hybrid,
        any_tl_mesh,
    };
    // The cell is looked up once before the loop. Each step then hands on the
    // cell it ended in, avoiding a second lookup per step.
    let mut cell = delta.walk.locate();
    while let Some(index) = cell.filter(|_| delta.walk.particle.alive) {
        cell = delta.step(index);
    }
}

struct DeltaWalk<'w, T> {
    walk: Walk<'w, T>,
    majorant: &'w dyn Majorant,
    photon_majorant: Option<&'w dyn Majorant>,
    /// Each cell's mean chord, read only when `hybrid`.
    cell_mean_chords: &'w [f64],
    hybrid: bool,
    /// Any tally taking the true track-length path along flight segments? When
    /// none does, the per-flight scoring is skipped entirely, keeping analog
    /// Woodcock bit-identical.
    any_tl_mesh: bool,
}

/// Where a delta flight landed: the cell, and its material and density factor
/// at that point.
struct Landing<'w> {
    at: Place<'w>,
    density_factor: f64,
}

impl<'w, T: Tracker> DeltaWalk<'w, T> {
    /// One step from cell `index`; the cell it ends in, or `None` once the
    /// particle is dead or lost.
    #[inline(always)]
    fn step(&mut self, index: usize) -> Option<usize> {
        // Kill low-energy photons before sampling a flight, matching the
        // surface-tracking path.
        if self.walk.cut_off() {
            return None;
        }
        let here = self.walk.place(index);
        importance_here(self.walk.ctx, self.walk.particle, self.walk.stats);
        let sigma_maj = self.sigma_maj(&here);
        if sigma_maj <= 0.0 {
            // No material with this particle's physics anywhere in the
            // model -- no collisions are possible. Kill the particle to
            // avoid an infinite-flight non-terminating loop.
            self.walk.kill();
            return None;
        }
        if self.hybrid && self.churns(&here, sigma_maj) {
            return self.surface_step(&here);
        }
        let landing = self.fly(&here, sigma_maj)?;
        if self.walk.is_photon() {
            self.photon_event(&landing, sigma_maj);
        } else {
            self.neutron_event(&landing, sigma_maj);
        }
        Some(landing.at.index)
    }

    /// The global (space-uniform) majorant for this particle type. No
    /// pre-flight URR sampling is needed: the neutron majorant is already
    /// URR-worst-case, and the Woodcock flux estimator scores at the
    /// *post*-flight delta-collision (where URR is re-sampled), not over the
    /// pre-flight segment.
    #[inline]
    fn sigma_maj(&self, here: &Place) -> f64 {
        let majorant = if self.walk.is_photon() {
            // `photon_majorant` is `Some` whenever photons can appear
            // (validated at simulate_transport start).
            self.photon_majorant
                .expect("photon majorant must be built when photons transport under Woodcock")
        } else {
            self.majorant
        };
        majorant.sigma_max(here.material_id, self.walk.particle.energy)
    }

    /// Hybrid dispatch: whether crossing this cell by delta tracking would
    /// cost more than the one boundary computation that avoids it.
    ///
    /// Pure Woodcock samples flights against the GLOBAL majorant (set by the
    /// densest material in the model). In a void or low-density cell that
    /// majorant is far above the local Σ_t, so most delta-collisions are
    /// fictitious. Such a cell is surface-tracked: the flight is sampled
    /// against the LOCAL cross section and stops at the boundary. See
    /// [`WOODCOCK_FICTITIOUS_BUDGET`] for the rule. Σ_local uses the cheap
    /// smooth total XS (not the per-step-expensive URR worst-case
    /// `total_xs_majorant`); the decision is a heuristic and only needs a rough
    /// cross section. A cell with per-tet fields has no single local Σ_t to
    /// surface-step against, so it always takes the Woodcock step.
    #[inline]
    fn churns(&mut self, here: &Place, sigma_maj: f64) -> bool {
        let w = &mut self.walk;
        if w.ctx.geometry.cell_has_tet_fields(here.index) {
            return false;
        }
        let energy = w.particle.energy;
        let sigma_local = match here.material {
            None => 0.0,
            Some(m) if w.is_photon() => m.cached_photon_xs(energy, w.photon_xs).total,
            Some(m) => m.lookup_xs_by_mt(1, energy),
        };
        let mean_chord = self
            .cell_mean_chords
            .get(here.index)
            .copied()
            .unwrap_or(f64::INFINITY);
        (sigma_maj - sigma_local).max(0.0) * mean_chord > WOODCOCK_FICTITIOUS_BUDGET
    }

    /// A hybrid step: fly against the local cross section to the boundary or
    /// the collision, as surface tracking does, so the replica factors along it
    /// are surface tracking's too.
    fn surface_step(&mut self, here: &Place<'w>) -> Option<usize> {
        let w = &mut self.walk;
        let ctx = w.ctx;
        // Infinite for a void cell, so it always crosses.
        let sampling = sample_distance_to_collision(w.particle, here.material, w.photon_xs, w.rng);
        let dist_collision = sampling.dist_collision;
        if let Some((_, _, _, band, _)) = &sampling.collision_data {
            w.hold_band(*band);
        }
        let urr = w.urr_to_score(here);
        let boundary = ctx.geometry.closest_boundary_within(
            here.index,
            w.particle.position,
            w.particle.direction,
            on_surface(w.particle),
            dist_collision,
            w.particle.configuration as usize,
        );
        // While importances are estimated, the flight stops at the next face
        // between importance bins short of the boundary and the collision, as
        // surface tracking's does.
        let stop = ctx
            .importance
            .and_then(|bins| bins.next_face(w.particle, dist_collision))
            .filter(|&d| {
                boundary
                    .as_ref()
                    .is_none_or(|h| d < h.distance - SURFACE_TOLERANCE)
            });
        if let Some(stop) = stop {
            w.fly(here, stop, urr.as_ref());
            w.particle.move_by(stop);
            return Some(here.index);
        }
        match boundary {
            Some(hit) if hit.distance < dist_collision => {
                if !w.cross_boundary(here, hit, urr.as_ref()) {
                    return Some(here.index);
                }
            }
            Some(_) => w.collide_in_cell(here, sampling, urr.as_ref()),
            // No surface ahead: lost, mirroring surface tracking.
            None => handle_no_boundary_ahead(ctx, w.particle, here.index),
        }
        if !w.particle.alive {
            return None; // leaked / collided into death / killed
        }
        // Relocate for the next step (a crossing invalidated the cell cache; a
        // collision left it valid -- either way this is an O(1) cached lookup
        // or a neighbour search).
        w.locate()
    }

    /// Fly the full distance sampled against the majorant, with no boundary
    /// check beyond the vacuum-exit truncation; where it lands, or `None` if
    /// the particle leaked or was lost on the way. This is the structural
    /// difference from surface tracking.
    #[inline(always)]
    fn fly(&mut self, here: &Place<'w>, sigma_maj: f64) -> Option<Landing<'w>> {
        let w = &mut self.walk;
        let ctx = w.ctx;
        let xi: f64 = w.rng.random();
        let distance = -xi.ln() / sigma_maj;
        // Truncate the flight at the first TRUE vacuum exit: without this,
        // a flight crosses vacuum boundaries unchecked and can land in a
        // disjoint body across out-of-geometry space, where surface tracking
        // would have killed it at the boundary -- the modes would disagree
        // on means, gaps would attenuate as exp(-sigma_maj*d), and the mesh
        // scorer would deposit into gap voxels. Crossings whose far side is
        // still inside the geometry are skipped by the helper, so flights
        // never false-kill on another body's surface extensions. No RNG is
        // drawn: non-leaking histories are bit-identical.
        if let Some(exit) = woodcock_flight_exit(
            ctx.geometry,
            w.neighbors,
            ctx.geometry.vacuum_surfaces(),
            here.index,
            w.particle.position,
            w.particle.direction,
            distance,
        ) {
            self.leak(here, exit);
            return None;
        }
        // While importances are estimated, the bins the flight crosses are
        // entered first, so that what the particle scores at the
        // delta-collision is credited to the bin it lands in (a true
        // track-length mesh tally's segment, to that bin too).
        w.cross_importance_bins(distance);
        w.particle.move_by(distance);

        // Locate the post-flight cell starting from the pre-flight one (CSG:
        // its learned neighbours, then a full scan; mesh: its volume, then
        // every volume). `None` here means a lost particle: true vacuum exits
        // are caught above, so this only fires when the geometry has a gap or
        // lacks a vacuum boundary, or in numerical corner cases (a mesh flight
        // from a point that is not a number, say). The delta-collision is
        // outside the geometry, so the flight estimator scores nothing --
        // exactly the behaviour that keeps it unbiased on leakage.
        let [x, y, z] = w.particle.position;
        let configuration = w.particle.configuration as usize;
        let landed = ctx
            .geometry
            .locate_cell(w.neighbors, (x, y, z), here.index, configuration);
        let Some(index) = landed else {
            self.lose_flight(here, distance);
            return None;
        };
        // The whole flight segment lies inside the geometry, so apportion it
        // across the crossed mesh voxels with the DDA. Material-independent by
        // eligibility, hence shared by photons and neutrons.
        self.score_mesh_track(self.walk.particle.position, distance);
        let w = &mut self.walk;
        w.particle.previous_cell_index = here.index as u32;
        w.particle.current_cell_index = index as u32;
        // The material at the delta-collision point and its density factor:
        // the cell's own and 1, unless the tet there carries per-tet fields
        // (the local cross sections are then `f · Σ` of the tet's material,
        // at one of the two library temperatures bracketing the tet's).
        let (material, density_factor) =
            ctx.geometry
                .material_at(index, w.particle.position, || w.rng.random());
        Some(Landing {
            at: Place {
                index,
                cell: &ctx.geometry.cells()[index],
                material,
                material_id: material.and_then(|m| m.get_material_id()),
            },
            density_factor,
        })
    }

    /// Leak out of the geometry `exit` along the flight.
    fn leak(&mut self, here: &Place, exit: f64) {
        self.walk.cross_importance_bins(exit);
        self.walk.particle.move_by(exit);
        if exit > 0.0 {
            self.score_mesh_track(self.walk.particle.position, exit);
        }
        let w = &mut self.walk;
        // The flight may have crossed into other cells before the exit: the
        // cell left is the one just short of it.
        if w.ctx.tallies.iter().any(|t| t.is_leakage_tally()) {
            let back =
                |i: usize| w.particle.position[i] - w.particle.direction[i] * SURFACE_TOLERANCE;
            let short_of_exit = (back(0), back(1), back(2));
            let configuration = w.particle.configuration as usize;
            let from = w
                .ctx
                .geometry
                .locate_cell(w.neighbors, short_of_exit, here.index, configuration)
                .unwrap_or(here.index);
            w.leak_from(from);
        }
        // Mirror handle_surface_crossing's vacuum branch: a clean leak with
        // the live weight.
        w.record_end(here.cell, TrackEventType::Leak);
        w.particle.alive = false;
    }

    /// Lose a particle whose flight landed in no cell without crossing a
    /// vacuum surface: the geometry does not cover the space the flight
    /// reached. Surface tracking reports the same particle once it crosses into
    /// the uncovered space.
    #[cold]
    fn lose_flight(&mut self, here: &Place, distance: f64) {
        // True track-length mesh tallies still see the in-geometry part of the
        // flight: clip the segment at the geometry exit and score it before
        // the kill (surface tracking scores the same partial segment on its
        // way out). Skipping it would systematically under-score
        // escape-adjacent mesh voxels.
        if self.any_tl_mesh {
            let w = &mut self.walk;
            let (from, direction) = (w.particle.last_position, w.particle.direction);
            let clipped = distance_to_geometry_exit(
                w.ctx.geometry,
                w.neighbors,
                here.index,
                from,
                direction,
                distance,
            );
            if clipped > 0.0 {
                let end = [0, 1, 2].map(|i| from[i] + direction[i] * clipped);
                self.score_mesh_track(end, clipped);
            }
        }
        self.walk.particle.previous_cell_index = here.index as u32;
        self.walk.lose();
    }

    /// Score the flight of `length` ending at `end` with the true track-length
    /// mesh tallies.
    #[inline]
    fn score_mesh_track(&mut self, end: [f64; 3], length: f64) {
        if self.any_tl_mesh {
            score_woodcock_mesh_track_length(
                self.walk.particle,
                end,
                length,
                self.walk.ctx.tallies,
                self.walk.ctx.woodcock_tl_mesh_eligible,
                self.walk.stats,
            );
        }
    }

    /// Delta-tracking flux estimator (TrackLength tallies) at the
    /// delta-collision point -- scored for vacuum and material cells alike,
    /// since flux is nonzero in voids too. Every replica's flights are drawn
    /// against the same Σ_maj, so the delta collisions' density is
    /// replica-independent and the estimator scores each replica with the ratio
    /// the particle arrived with. (A photon's ratios do not move along its
    /// flights or at its collisions, as photon data carries no covariance, so
    /// it scores with the ratios it was born with.)
    #[inline]
    fn score_flight_estimator(
        &mut self,
        landing: &Landing,
        sigma_maj: f64,
        urr: Option<&UrrMacroXs>,
        photon_xs: Option<&MacroPhotonXS>,
    ) {
        let w = &mut self.walk;
        let at = &landing.at;
        let point = w
            .ctx
            .replica
            .and_then(|r| replica::ReplicaSegment::at_point(r, w.particle, at.cell.material_idx));
        score_woodcock_flight_estimator(
            w.particle,
            at.cell,
            at.material,
            at.material_id,
            sigma_maj,
            urr,
            photon_xs,
            w.ctx.tallies,
            w.ctx.woodcock_tl_mesh_eligible,
            w.ctx.transmutation_tallies,
            w.stats,
            point.as_ref(),
            landing.density_factor,
        );
    }

    /// Score a photon where its flight landed and, unless the event is
    /// fictitious, collide it there.
    #[inline(always)]
    fn photon_event(&mut self, landing: &Landing<'w>, sigma_maj: f64) {
        let w = &mut self.walk;
        let energy = w.particle.energy;
        let material = landing.at.material;
        let xs = material.map(|m| m.cached_photon_xs(energy, w.photon_xs));
        self.score_flight_estimator(landing, sigma_maj, None, xs.as_ref());
        // Vacuum at the landing point -- purely fictitious.
        let (Some(material), Some(xs)) = (material, xs) else {
            return;
        };
        let p_real = (landing.density_factor * xs.total / sigma_maj).clamp(0.0, 1.0);
        let xi: f64 = self.walk.rng.random();
        if xi < p_real {
            self.walk
                .photon_collision(&landing.at, material, &xs, landing.density_factor);
        }
    }

    /// Score a neutron where its flight landed and, unless the event is
    /// fictitious, collide it there.
    #[inline(always)]
    fn neutron_event(&mut self, landing: &Landing<'w>, sigma_maj: f64) {
        let at = &landing.at;
        let band = self.walk.landing_band(at);
        let energy = self.walk.particle.energy;
        // Computed whatever the tallies read: its total is also the
        // rejection's Σ_t below.
        let urr = at
            .material
            .zip(band)
            .and_then(|(m, band)| m.compute_urr_macro_xs(energy, band));
        self.score_flight_estimator(landing, sigma_maj, urr.as_ref(), None);
        // Vacuum at the landing point -- purely fictitious.
        let Some(material) = at.material else {
            return;
        };
        // Σ_t at the new position: the held band's total the tallies above
        // were scored with, else the smooth total. `Material::total_xs_with_urr`
        // would compute exactly this a second time, and draws nothing when the
        // band is held, as it always is inside a table's range here.
        let sigma_t = landing.density_factor
            * match &urr {
                Some(urr) => urr.total,
                None => material.lookup_xs_by_mt(1, energy),
            };
        let p_real = (sigma_t / sigma_maj).clamp(0.0, 1.0);
        let w = &mut self.walk;
        let xi: f64 = w.rng.random();
        if xi >= p_real {
            // Fictitious. Each replica would have rejected it with its own
            // probability, which its ratio carries.
            if let Some(r) = w.ctx.replica {
                r.apply_virtual(w.particle, at.cell.material_idx, sigma_maj, sigma_t);
            }
            return;
        }
        // Sample reaction data with the URR band active for the new cell so
        // the sampled nuclide is consistent with the rejection denominator.
        let collision_data = material.sample_collision_data(energy, band, w.rng);
        w.score_collision(at, material, urr.as_ref(), None, landing.density_factor);
        w.neutron_collision(at.cell, material, collision_data);
    }
}

impl<'w, T: Tracker> Walk<'w, T> {
    /// The URR probability-table band at the landing point, if its material has
    /// one in range.
    ///
    /// The band MUST be held across all delta-collisions at a given energy, not
    /// re-sampled at each one. A "real flight" spans many virtual collisions at
    /// constant energy (only a real collision changes the energy), and the
    /// free-flight distance to the next real collision is governed by the
    /// band's Σ_t. Re-sampling the band every delta-collision makes that
    /// distance track the *mean* URR cross section, which destroys resonance
    /// self-shielding and biases the flux low (survival exp(-⟨Σ⟩·x) instead of
    /// the self-shielded Σ_b·p_b·exp(-Σ_b·x)). Reusing the cached band --
    /// exactly as surface tracking does per flight -- makes the penetration
    /// correlate with the sampled cross section, so Woodcock reproduces the
    /// self-shielded flux. The cache is keyed on the energy it was sampled at;
    /// a real collision changes the energy and forces a fresh band on the next
    /// flight. Outside a table's range any held band is left intact, so it
    /// survives a void / non-URR excursion at the same energy.
    #[inline]
    fn landing_band(&mut self, at: &Place) -> Option<f64> {
        if !at
            .material
            .is_some_and(|m| m.has_urr_in_range(self.particle.energy))
        {
            return None;
        }
        let held = if self.particle.urr_energy == self.particle.energy {
            yamc_particle::particle::urr_to_option(self.particle.urr_random)
        } else {
            None
        };
        let band = held.unwrap_or_else(|| self.rng.random());
        self.hold_band(Some(band));
        Some(band)
    }

    /// Cross the boundary of a surface-stepped cell -- no collision this step.
    /// `false` if the crossing was not a real one and the particle is still in
    /// the cell.
    fn cross_boundary(
        &mut self,
        here: &Place,
        mut hit: BoundaryHit,
        urr: Option<&UrrMacroXs>,
    ) -> bool {
        let geometry = self.ctx.geometry;
        if verify_crossing(self.ctx, self.particle, here.index, hit.distance) {
            return false;
        }
        geometry.resolve_crossing(
            here.index,
            &mut hit,
            self.particle.position,
            self.particle.direction,
            self.particle.configuration as usize,
        );
        let end_position = self.fly(here, hit.distance, urr);
        self.cross_importance_bins(hit.distance);
        if hit.boundary == BoundaryType::Vacuum {
            self.leak_from(here.index);
        }
        // Hybrid tracking refuses reflective and periodic surfaces up front.
        handle_surface_crossing(
            self.particle,
            geometry,
            here.index,
            here.cell,
            &hit,
            end_position,
            self.tracker,
        );
        true
    }

    /// Fly to a collision in a surface-stepped cell and collide.
    fn collide_in_cell(
        &mut self,
        here: &Place,
        sampling: CollisionSampling,
        urr: Option<&UrrMacroXs>,
    ) {
        self.fly(here, sampling.dist_collision, urr);
        self.cross_importance_bins(sampling.dist_collision);
        self.particle.move_by(sampling.dist_collision);
        let material = here
            .material
            .expect("a finite collision distance implies a material cell");
        if self.is_photon() {
            let xs = sampling
                .photon_macro_xs
                .expect("photon collision distance implies photon XS");
            self.photon_collision(here, material, &xs, 1.0);
        } else {
            self.score_collision(here, material, urr, None, 1.0);
            self.neutron_collision(here.cell, material, sampling.collision_data);
        }
    }

    /// A real photon collision under delta or hybrid tracking: the
    /// collision-estimator scores, the physics, analog heating and the track.
    /// (Surface tracking's own also aims scatters.)
    fn photon_collision(
        &mut self,
        here: &Place,
        material: &Material,
        macro_xs: &MacroPhotonXS,
        density_factor: f64,
    ) {
        // Photons have no URR.
        self.score_collision(here, material, None, Some(macro_xs), density_factor);
        let incoming_energy = self.particle.energy;
        let incoming_weight = self.particle.weight;
        let banked = self.bank.len();
        let entry = self.particle.importance_entry;
        let outcome = handle_photon_collision(
            self.particle,
            material,
            macro_xs,
            self.photon_xs,
            self.bank,
            self.ctx.photon_cutoff_energy,
            None,
            self.rng,
        );
        replica::inherit_replicas(self.particle, self.bank, banked);
        self.score_photon_heat(here, material, incoming_energy, incoming_weight, &outcome);
        self.record_collision(
            here.cell,
            incoming_energy,
            outcome.mt,
            element_name(outcome.atomic_number),
        );
        self.check_window(here.cell);
        self.inherit_importance(entry, banked);
    }
}

#[cfg(test)]
mod tests {
    use super::super::walk::fixture::{sphere, walk_in};
    use super::*;
    use yamc_particle::particle::Particle;

    #[test]
    fn a_resonance_band_is_held_until_the_energy_changes() {
        let geometry = sphere(&["U235"], BoundaryType::Vacuum);
        let mut neutron = Particle::new([0.0; 3], [0.0, 0.0, 1.0], 1e4);
        let test = |mut walk: Walk<crate::track::NoOpTracker>| {
            let here = walk.place(0);
            let band = walk.landing_band(&here);
            assert!(band.is_some());
            assert_eq!(walk.landing_band(&here), band);
            // Through a void, and back in at the same energy.
            let void = Place {
                material: None,
                ..here
            };
            assert_eq!(walk.landing_band(&void), None);
            assert_eq!(walk.landing_band(&here), band);
            walk.particle.energy = 1.1e4;
            let redrawn = walk.landing_band(&here);
            assert!(redrawn.is_some() && redrawn != band);
        };
        assert_eq!(walk_in(&geometry, &mut neutron, |_| {}, test), 0);
    }
}
