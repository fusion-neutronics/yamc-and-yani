//! Surface tracking: a flight ends at the next cell surface, window face or
//! collision, whichever comes first.

use super::walk::{Place, Walk};
use super::*;
use crate::surface_source::{record_leak, Crossing};
use crate::variance_reduction::CrossingCheck;
use yamc_materials::material::SmoothFlight;

/// Transport a particle surface by surface until it dies: a collision ends
/// it, it leaks through a vacuum boundary, it falls below the photon cutoff,
/// or it is lost.
///
/// `#[inline(always)]` because plain `#[inline]` is unreliable on a hot call
/// site.
#[inline(always)]
pub(crate) fn transport_particle<T: Tracker>(walk: Walk<'_, T>) {
    let mut surface = SurfaceWalk {
        urr_totals: Vec::new(),
        turns: 0,
        parted: walk.bank.ww_splits(),
        walk,
    };
    while surface.walk.particle.alive {
        surface.step();
    }
}

struct SurfaceWalk<'w, T> {
    walk: Walk<'w, T>,
    /// Each nuclide's URR-perturbed total from the current flight, which the
    /// nuclide selection at its collision reads rather than recomputes.
    urr_totals: Vec<f64>,
    /// Turns since the last collision (see `MAX_TURNS`).
    turns: u32,
    /// The history's split copies as of this walk's last collision: copies
    /// split off since then are still where their parent is, heading its way,
    /// and if it reaches a void before colliding, so do they (see
    /// `WeightWindowCounts::split_copies_into_void`).
    parted: usize,
}

/// A flight's sampled distance to collision, and what sampling it found.
struct Flight<'w> {
    /// Set when the flight was drawn on the shared PCG stream; the struck
    /// nuclide is then still to be selected.
    smooth: Option<SmoothFlight>,
    sampling: CollisionSampling<'w>,
}

impl<'w, T: Tracker> SurfaceWalk<'w, T> {
    /// One flight, to whichever comes first of the next surface, the next
    /// window or importance face that stops it, and the next collision.
    #[inline(always)]
    fn step(&mut self) {
        // Out of a surface source's region through a cell's surface.
        if let Some(zone) = self.walk.ctx.confine
            && !zone.contains(self.walk.particle.position)
        {
            self.walk.kill();
            return;
        }
        let Some(index) = self.walk.locate() else {
            return;
        };
        let here = self.walk.place(index);
        let ctx = self.walk.ctx;
        importance_here(ctx, self.walk.particle, self.walk.stats);
        if self.walk.cut_off() {
            return;
        }
        let flight = self.sample_flight(&here);
        let dist_collision = flight.sampling.dist_collision;
        let urr = self.walk.urr_to_score(&here);
        if ctx.debug && self.walk.particle_idx == 0 {
            self.print_flight(&here, dist_collision);
        }

        // A particle that has just crossed a cell surface into material is
        // checked for the split the crossing put off. The first window-voxel
        // face before the collision where the windows check at crossings and
        // would act, when they do; in a void only to roulette (see
        // `WindowChecks`).
        let in_void = here.material.is_none();
        let w = &mut self.walk;
        if in_void {
            let splits = w.bank.ww_splits();
            if splits > self.parted {
                w.bank.record_split_copies_into_void(splits - self.parted);
                self.parted = splits;
            }
        } else {
            check_after_surface_crossing(ctx, w.particle, here.cell, w.rng, w.bank, w.tracker);
            // Rouletted away there, it ends here: flown on, it would collide
            // with weight zero and bank secondaries of weight zero.
            if !w.particle.alive {
                return;
            }
        }
        let crossing = next_crossing_check(ctx, w.particle, dist_collision, !in_void);
        let dist_crossing = crossing.map_or(f64::INFINITY, |(_, c)| c.distance);
        // While importances are estimated, a flight stops at each face
        // between importance bins, so that every track-length score lies in
        // one bin and goes to that bin's entry (the next step enters the bin
        // it stopped on the face of; see `importance_here`). A flight through
        // a void, where no window check stops it, would otherwise credit all
        // it scores to the bin it started in.
        let importance_stop = ctx.importance.and_then(|bins| {
            bins.next_face(w.particle, dist_collision.min(dist_crossing))
                .filter(|&d| d < dist_crossing)
        });

        let Some(hit) = ctx.geometry.closest_boundary_within(
            here.index,
            w.particle.position,
            w.particle.direction,
            on_surface(w.particle),
            dist_collision,
            w.particle.configuration as usize,
        ) else {
            // No surface ahead: no vacuum boundary closes the geometry in
            // this direction, or the particle is in a mesh volume it is not
            // inside. Report it as lost rather than ending it silently.
            handle_no_boundary_ahead(ctx, w.particle, here.index);
            return;
        };
        let dist_surface = hit.distance;
        // A window face on a cell surface (or within the surface tolerance of
        // one) is checked as part of the surface crossing: stopping a hair
        // short of the surface would leave the particle on it without the
        // crossing's bookkeeping.
        let crossing_on_surface = dist_crossing <= dist_surface + SURFACE_TOLERANCE
            && dist_crossing >= dist_surface - SURFACE_TOLERANCE;
        // Where the flight leaves a surface source's region, before anything
        // else happens to it. A way out on the cell's surface is taken with
        // the crossing, which the next step then ends.
        let way_out = ctx.confine.and_then(|zone| {
            let limit = (dist_surface - SURFACE_TOLERANCE)
                .min(dist_collision)
                .min(dist_crossing)
                .min(importance_stop.unwrap_or(f64::INFINITY));
            zone.next_crossing(w.particle.position, w.particle.direction, limit)
        });
        if let Some(out) = way_out {
            count_unchecked_crossings(ctx, w.particle, out);
            w.fly(&here, out, urr.as_ref());
            w.cross_importance_bins(out);
            w.particle.move_by(out);
            w.record_end(here.cell, TrackEventType::Leak);
            w.kill();
        } else if let Some(stop) =
            importance_stop.filter(|&d| d < dist_surface - SURFACE_TOLERANCE && d < dist_collision)
        {
            count_unchecked_crossings(ctx, w.particle, stop);
            w.record_entries(stop);
            w.fly(&here, stop, urr.as_ref());
            w.particle.move_by(stop);
        } else if dist_surface < dist_collision
            && (dist_surface <= dist_crossing || crossing_on_surface)
        {
            let check = crossing.filter(|_| crossing_on_surface);
            self.cross_surface(&here, hit, urr.as_ref(), check);
        } else if let Some((window, check)) =
            crossing.filter(|_| dist_crossing < dist_collision && !crossing_on_surface)
        {
            // (A face on a surface the collision comes before is left for a
            // later flight: stopping on the surface would lose it.)
            // A window check at a voxel face, before the collision: fly to
            // the face, check, and sample the rest of the flight afresh from
            // there on the next step (flights are memoryless).
            count_unchecked_crossings(ctx, w.particle, dist_crossing);
            w.record_entries(dist_crossing);
            w.fly(&here, dist_crossing, urr.as_ref());
            w.cross_importance_bins(dist_crossing);
            w.particle.move_by(dist_crossing);
            apply_crossing_check(
                ctx, window, check, !in_void, w.particle, here.cell, w.rng, w.bank, w.tracker,
            );
        } else {
            self.collide(&here, flight, urr.as_ref());
        }
    }

    /// Draw the distance to the next collision in the cell's material.
    ///
    /// Free-flight on the shared PCG stream. For a neutron in a fast-XS
    /// material -- the config whose reaction-type split runs on PCG (see
    /// `Walk::neutron_collision`) -- draw the flight `xi1` from PCG so the
    /// per-step schedule matches the GPU kernel, whose first per-step sample is
    /// the flight. The struck nuclide is selected only if the collision wins
    /// the surface min (see [`Self::collide`]), so the per-step PCG draws line
    /// up with the GPU: `xi1` every step, `xi_n` only on a real collision.
    /// `smooth_flight` takes a PCG draw only when its preconditions hold; any
    /// other config falls through to legacy fused FastRng sampling with the PCG
    /// stream untouched.
    #[inline(always)]
    fn sample_flight(&mut self, here: &Place<'w>) -> Flight<'w> {
        let w = &mut self.walk;
        let neutron = w.particle.particle_type == ParticleType::Neutron;
        let smooth = here.material.filter(|_| neutron).and_then(|m| {
            // A band held at THIS energy is reused, so a crossing does not
            // redraw it; at a new energy `smooth_flight` draws one before the
            // flight, matching the kernel's per-step order.
            let held = if w.particle.urr_energy == w.particle.energy {
                yamc_particle::particle::urr_to_option(w.particle.urr_random)
            } else {
                None
            };
            m.smooth_flight(w.particle.energy, held, w.pcg, &mut self.urr_totals)
        });
        let sampling = match &smooth {
            Some(sf) => {
                // The collision's nuclide selection, reaction split and tally
                // scoring reuse the band.
                w.hold_band(sf.urr_random);
                CollisionSampling {
                    collision_data: None,
                    photon_macro_xs: None,
                    dist_collision: sf.distance,
                }
            }
            None => sample_distance_to_collision(w.particle, here.material, w.photon_xs, w.rng),
        };
        if neutron {
            #[cfg(feature = "debug_collision")]
            log_flight(
                w.particle_idx,
                w.particle.energy,
                here,
                smooth.as_ref(),
                &sampling,
            );
            if let Some((_, _, _, band, _)) = &sampling.collision_data {
                w.hold_band(*band);
            }
        }
        Flight { smooth, sampling }
    }

    #[cold]
    fn print_flight(&self, here: &Place, dist_collision: f64) {
        let pos = self.walk.particle.position;
        let r = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
        eprintln!(
            "[DEBUG] P0: r={r:.4}, cell_idx={}, has_mat={}, dist_coll={dist_collision:.4}",
            here.index,
            here.material.is_some(),
        );
    }

    /// Fly to the cell's surface and through it, or back from it. `check` is
    /// the window check at a voxel face on the surface.
    #[inline(always)]
    fn cross_surface(
        &mut self,
        here: &Place<'w>,
        mut hit: BoundaryHit,
        urr: Option<&UrrMacroXs>,
        check: Option<(usize, CrossingCheck)>,
    ) {
        let w = &mut self.walk;
        let ctx = w.ctx;
        let distance = hit.distance;
        count_unchecked_crossings(ctx, w.particle, distance);
        if verify_crossing(ctx, w.particle, here.index, distance) {
            return;
        }
        ctx.geometry.resolve_crossing(
            here.index,
            &mut hit,
            w.particle.position,
            w.particle.direction,
            w.particle.configuration as usize,
        );
        // A particle that crosses goes just past the surface. One turned back
        // or stopped there does not reach it.
        if hit.boundary == BoundaryType::Transmission {
            w.record_entries(distance + SURFACE_TOLERANCE);
        } else {
            w.record_entries(distance - SURFACE_TOLERANCE);
        }
        if let Some(zone) = ctx.capture
            && hit.boundary == BoundaryType::Vacuum
        {
            record_leak(zone, w.particle, distance, w.crossings);
        }
        let end_position = w.fly(here, distance, urr);
        w.cross_importance_bins(distance);
        if let Some(scoring) = ctx.surface_scoring {
            scoring.score_crossing(
                w.particle,
                hit.surface_id,
                end_position,
                ctx.tallies,
                w.stats,
            );
        }
        if hit.boundary == BoundaryType::Vacuum {
            w.leak_from(here.index);
        }
        let turn = handle_surface_crossing(
            w.particle,
            ctx.geometry,
            here.index,
            here.cell,
            &hit,
            end_position,
            w.tracker,
        );
        if turn != Turn::None {
            self.turned_back(turn, &hit, end_position);
        // A turned particle does not enter the bin beyond a window face on
        // the surface, so it is not checked as entering it.
        } else if let Some((window, check)) = check
            && w.particle.alive
        {
            // Only roulette here: the cell entered may be a void, and a split
            // is made as the next flight starts in material (see
            // `check_after_surface_crossing`).
            apply_crossing_check(
                ctx, window, check, false, w.particle, here.cell, w.rng, w.bank, w.tracker,
            );
        }
    }

    /// Score a mirrored or wrapped particle's way back in, and lose one that
    /// only ever turns.
    fn turned_back(&mut self, turn: Turn, hit: &BoundaryHit, end_position: [f64; 3]) {
        let w = &mut self.walk;
        // A particle wrapped into the region whose entries are recorded
        // enters it without crossing its surface.
        if let (Turn::Wrapped(_), Some(zone)) = (turn, w.ctx.capture)
            && !zone.contains(end_position)
            && zone.contains(w.particle.position)
        {
            w.crossings
                .push(Crossing::of(w.particle, w.particle.position));
        }
        // The particle coming back in crosses a surface too: the mirror again
        // (so its net current is zero), or the periodic plane it re-enters
        // through.
        if let Some(scoring) = w.ctx.surface_scoring {
            let (surface_id, point) = match turn {
                Turn::Wrapped(to) => (Some(to), w.particle.position),
                _ => (hit.surface_id, end_position),
            };
            scoring.score_crossing(w.particle, surface_id, point, w.ctx.tallies, w.stats);
        }
        self.turns += 1;
        if self.turns > MAX_TURNS {
            w.lose();
        }
    }

    /// Fly to the collision and collide.
    #[inline(always)]
    fn collide(&mut self, here: &Place<'w>, flight: Flight<'w>, urr: Option<&UrrMacroXs>) {
        let CollisionSampling {
            collision_data,
            photon_macro_xs,
            dist_collision,
        } = flight.sampling;
        let w = &mut self.walk;
        count_unchecked_crossings(w.ctx, w.particle, dist_collision);
        w.record_entries(dist_collision);
        w.fly(here, dist_collision, urr);
        w.cross_importance_bins(dist_collision);
        w.particle.move_by(dist_collision);
        self.turns = 0;
        let material = here.material.unwrap().as_ref();
        // Copies split off before this collision part from it here.
        self.parted = w.bank.ww_splits();
        // A photon an aimed scatter sent streaming has arrived.
        w.particle.streaming = false;
        #[cfg(feature = "debug_diagnostics")]
        crate::transport::debug::BATCH_COLLISIONS
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if w.is_photon() {
            let xs = photon_macro_xs.expect("photon collision distance implies photon XS");
            w.photon_collision(here, material, &xs, 1.0);
            return;
        }
        w.score_collision(here, material, urr, None, 1.0);
        // On the smooth PCG path the flight (`xi1`) was drawn earlier but the
        // struck nuclide was deferred to here -- a real collision -- so `xi_n`
        // is consumed in the same per-step position as the GPU (nuclide-select
        // only on collision). `select_nuclide_smooth` draws nothing for a
        // single-nuclide material. Other configs already carry
        // `collision_data` from the legacy fused sampler.
        let collision_data = match flight.smooth {
            Some(sf) => material
                .select_nuclide_smooth(
                    sf.i_grid,
                    sf.f,
                    sf.urr_random.map(|_| self.urr_totals.as_slice()),
                    w.pcg,
                )
                .map(|(name, nuclide, id)| (sf.distance, name, nuclide, None, id)),
            None => collision_data,
        };
        w.neutron_collision(here.cell, material, collision_data);
    }
}

/// Log the total a flight was sampled against. The smooth path carries it; the
/// fused sampler returns only the distance, so its total is looked up again, as
/// the band's total when it drew one.
#[cfg(feature = "debug_collision")]
fn log_flight(
    particle_idx: usize,
    energy: f64,
    here: &Place,
    smooth: Option<&SmoothFlight>,
    sampling: &CollisionSampling,
) {
    let sampled = match (smooth, &sampling.collision_data, here.material) {
        (Some(sf), _, _) => Some((sf.sigma_t, sf.distance, sf.urr_random)),
        (None, Some((dist, _, _, urr_rand, _)), Some(m)) => {
            let sigma_t = urr_rand
                .and_then(|band| m.compute_urr_macro_xs(energy, band))
                .map_or_else(|| m.lookup_xs_by_mt(1, energy), |xs| xs.total);
            Some((sigma_t, *dist, *urr_rand))
        }
        _ => None,
    };
    if let Some((sigma_t, dist, urr_rand)) = sampled {
        log_collision_distance(particle_idx, energy, sigma_t, dist, urr_rand);
    }
}

#[cfg(test)]
mod tests {
    use super::super::walk::fixture::{sphere, walk_in};
    use super::*;
    use yamc_particle::particle::Particle;

    #[test]
    fn a_particle_shut_in_a_void_by_mirrors_is_lost_after_too_many_turns() {
        let geometry = sphere(&[], BoundaryType::Reflective);
        let mut neutron = Particle::new([0.0; 3], [0.0, 0.0, 1.0], 1e6);
        let test = |walk: Walk<crate::track::NoOpTracker>| {
            let mut surface = SurfaceWalk {
                urr_totals: Vec::new(),
                turns: 0,
                parted: 0,
                walk,
            };
            surface.step();
            assert_eq!(surface.turns, 1);
            assert!((surface.walk.particle.position[2] - 10.0).abs() < 1e-6);
            assert!(surface.walk.particle.direction[2] < 0.0);
            surface.turns = MAX_TURNS;
            surface.step();
            assert!(!surface.walk.particle.alive);
        };
        assert_eq!(walk_in(&geometry, &mut neutron, |_| {}, test), 1);
    }
}
