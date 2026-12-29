//! One particle's walk: the state every step reads and moves ([`Walk`]), and
//! the pieces surface tracking ([`super::surface`]) and delta tracking
//! ([`super::delta`]) share.

use super::*;
use crate::geometry::cell::Cell;
use crate::util::lost_particle::{LostHistory, LostParticle};
use yamc_particle::particle::Particle;
use yamc_tallies::welford::WelfordWorkerState;

/// A particle's walk, from where it is popped from the bank to where it dies.
pub(crate) struct Walk<'w, T> {
    pub(crate) ctx: &'w TransportCtx<'w>,
    pub(crate) particle: &'w mut Particle,
    pub(crate) rng: &'w mut FastRng,
    /// Per-particle 64-bit PCG state for the steps on the shared GPU/CPU
    /// collision path; steps not on the shared path draw from `rng`.
    pub(crate) pcg: &'w mut u64,
    pub(crate) tracker: &'w mut T,
    pub(crate) neighbors: &'w mut NeighborLists,
    pub(crate) bank: &'w mut ParticleBank,
    /// The history's index in the whole run.
    pub(crate) history: u64,
    /// The history's place in its chunk, for the debug output.
    pub(crate) particle_idx: usize,
    pub(crate) stats: &'w mut WelfordWorkerState,
    /// A photon's cross sections at its current energy in its current
    /// material, which its collision and any return to the material at the
    /// same energy read rather than recompute. One per worker thread, so it
    /// is allocated once, and a photon starting at the energy and in the
    /// material of the last one finds them ready.
    pub(crate) photon_xs: &'w mut PhotonXsCache,
}

/// The cell a particle is in, and what fills it.
#[derive(Clone, Copy)]
pub(super) struct Place<'w> {
    pub(super) index: usize,
    pub(super) cell: &'w Cell,
    /// `None` in a void.
    pub(super) material: Option<&'w Arc<Material>>,
    pub(super) material_id: Option<u32>,
}

impl<'w, T: Tracker> Walk<'w, T> {
    #[inline]
    pub(super) fn is_photon(&self) -> bool {
        self.particle.particle_type == ParticleType::Photon
    }

    /// End the walk without scoring or recording it.
    #[inline]
    pub(super) fn kill(&mut self) {
        self.particle.alive = false;
        self.particle.weight = 0.0;
    }

    /// Kill a photon below the energy cutoff; whether it was.
    #[inline]
    pub(super) fn cut_off(&mut self) -> bool {
        let cut = self.is_photon() && self.particle.energy < self.ctx.photon_cutoff_energy;
        if cut {
            self.kill();
        }
        cut
    }

    /// The cell the particle is in, or `None` once it is lost.
    #[inline(always)]
    pub(super) fn locate(&mut self) -> Option<usize> {
        let found = find_cell(self.particle, self.ctx.geometry, self.neighbors);
        if found.is_none() {
            self.lose();
        }
        found
    }

    /// Kill the particle as lost, and keep where it was and how to replay it.
    /// Only a geometry with gaps gets here. The run stops at the end of its
    /// chunk once too many are lost ([`too_many_lost`]).
    #[cold]
    #[inline(never)]
    pub(super) fn lose(&mut self) {
        let last = yamc_particle::particle::cell_index_to_option(self.particle.previous_cell_index);
        let cell = last.map(|i| &self.ctx.geometry.cells()[i]);
        self.tracker.record_termination(
            self.particle.position,
            self.particle.direction,
            self.particle.energy,
            self.particle.weight,
            cell.and_then(|c| c.cell_id),
            TrackEventType::Lost,
        );
        self.particle.alive = false;
        self.ctx.lost.record(LostParticle {
            particle_type: self.particle.particle_type,
            position: self.particle.position,
            direction: self.particle.direction,
            energy: self.particle.energy,
            last_cell_index: last,
            last_cell_id: cell.and_then(|c| c.cell_id),
            last_cell_name: cell.and_then(|c| c.name.clone()),
            surface_id: yamc_particle::particle::surface_id_to_option(
                self.particle.last_surface_id,
            ),
            history: self.ctx.replay_settings.map(|settings| LostHistory {
                index: self.history,
                settings: Arc::clone(settings),
            }),
        });
    }

    /// Lose a particle inside the cell `index` with no surface ahead of it. A
    /// healthy geometry never gets here, since every ray eventually meets a
    /// vacuum surface (a whole-model mesh without one gets a vacuum box
    /// before transport). It is how a missing vacuum boundary shows up when
    /// the outermost cell is unbounded, and how a particle tracked in a mesh
    /// volume it is not inside does. The cell reported is the one it is in,
    /// not the one it came from.
    #[cold]
    pub(super) fn lose_in(&mut self, index: usize) {
        self.particle.previous_cell_index = index as u32;
        self.lose();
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
    pub(super) fn lose_blocked(&mut self, index: usize, distance: f64) -> bool {
        let blocked = self.ctx.geometry.crossing_blocked(
            index,
            self.particle.position,
            self.particle.direction,
            distance,
            self.particle.configuration as usize,
        );
        if blocked {
            self.lose();
        }
        blocked
    }

    #[inline]
    pub(super) fn place(&self, index: usize) -> Place<'w> {
        let geometry = self.ctx.geometry;
        let cell = &geometry.cells()[index];
        let material = geometry.material_for(cell);
        Place {
            index,
            cell,
            material,
            material_id: material.and_then(|m| m.get_material_id()),
        }
    }

    /// Keep the URR band a flight was sampled against, for correlated reaction
    /// sampling. Only a flight that sampled one updates it; otherwise any held
    /// band is LEFT intact, so it survives a void / non-URR excursion at the
    /// same energy. The band is redrawn only when the energy changes: a neutron
    /// that backscatters through a void and re-enters the same material at the
    /// same energy must reuse its band, not redraw. The `urr_energy == energy`
    /// guard on the next lookup invalidates the held band as soon as a
    /// collision changes the energy.
    #[inline]
    pub(super) fn hold_band(&mut self, band: Option<f64>) {
        if band.is_some() {
            self.particle.urr_random = yamc_particle::particle::urr_from_option(band);
            self.particle.urr_energy = self.particle.energy;
        }
    }

    /// The URR-modified macroscopic cross sections the tallies score a neutron
    /// with, when a tally reads them.
    #[inline]
    pub(super) fn urr_to_score(&self, here: &Place) -> Option<UrrMacroXs> {
        if self.particle.particle_type == ParticleType::Neutron
            && self.ctx.score_urr_xs
            && !self.particle.urr_random.is_nan()
        {
            here.material.and_then(|m| {
                m.compute_urr_macro_xs(self.particle.energy, self.particle.urr_random)
            })
        } else {
            None
        }
    }

    /// Score the track of a flight of `distance` in one cell, and move each
    /// nuclear-data replica's ratio along it; where the flight ends. The
    /// particle itself is left where it is.
    #[inline(always)]
    pub(super) fn fly(
        &mut self,
        here: &Place,
        distance: f64,
        urr: Option<&UrrMacroXs>,
    ) -> [f64; 3] {
        let segment = self.ctx.replica.and_then(|r| {
            replica::ReplicaSegment::new(r, self.particle, here.cell.material_idx, distance)
        });
        let end_position = score_track_length_segment(
            self.particle,
            here.cell,
            here.material,
            here.material_id,
            distance,
            urr,
            self.ctx.tallies,
            self.ctx.transmutation_tallies,
            self.stats,
            segment.as_ref(),
        );
        if let Some(segment) = &segment {
            segment.apply(self.particle);
        }
        end_position
    }

    /// Enter the importance bins a flight of `distance` crosses, while
    /// importances are estimated.
    #[inline]
    pub(super) fn cross_importance_bins(&mut self, distance: f64) {
        importance_flight(self.ctx, self.particle, self.stats, distance);
    }

    /// Score the particle's leak from cell `from`.
    #[inline]
    pub(super) fn leak_from(&mut self, from: usize) {
        score_leak(
            self.particle,
            self.ctx.geometry,
            from,
            self.ctx.tallies,
            self.stats,
            self.ctx.replica,
        );
    }

    /// Score the collision-estimator tallies at the collision site, before any
    /// reaction sampling changes the particle. A no-op when no tally opted into
    /// `Estimator::Collision`.
    #[inline(always)]
    pub(super) fn score_collision(
        &mut self,
        here: &Place,
        material: &Material,
        urr: Option<&UrrMacroXs>,
        photon_xs: Option<&MacroPhotonXS>,
        density_factor: f64,
    ) {
        score_collision_event(
            self.particle,
            here.cell,
            material,
            here.material_id,
            urr,
            photon_xs,
            self.ctx.tallies,
            self.stats,
            self.ctx.replica,
            density_factor,
        );
    }

    /// Score photon heating with the analog collision estimator:
    /// `heat = (E_in - E_out - banked photon energy) * weight`. Electron and
    /// positron kinetic energy deposits locally (coupled neutron-photon
    /// local-deposition convention; see `handle_photon_collision`), so only
    /// banked photons are subtracted. The score can be negative (no clamping).
    /// A track-length heating tally takes the bremsstrahlung off instead; see
    /// [`score_photon_heat_event`].
    #[inline]
    pub(super) fn score_photon_heat(
        &mut self,
        here: &Place,
        material: &Material,
        incoming_energy: f64,
        incoming_weight: f64,
        outcome: &photon::PhotonCollision,
    ) {
        // The outgoing energy is 0 if the photon was absorbed.
        let heat = (incoming_energy - self.particle.energy - outcome.banked) * incoming_weight;
        let bremsstrahlung = outcome.bremsstrahlung * incoming_weight;
        if heat != 0.0 || bremsstrahlung != 0.0 {
            score_photon_heat_event(
                self.particle,
                here.cell,
                material,
                here.material_id,
                incoming_weight,
                incoming_energy,
                heat,
                bremsstrahlung,
                self.ctx.tallies,
                self.stats,
                self.ctx.replica,
            );
        }
    }

    /// Record a collision on the particle's track.
    #[inline]
    pub(super) fn record_collision(
        &mut self,
        cell: &Cell,
        incoming_energy: f64,
        mt: i32,
        target: &str,
    ) {
        self.tracker.record_collision(
            self.particle.position,
            self.particle.direction,
            incoming_energy,
            self.particle.energy,
            self.particle.weight,
            cell.cell_id,
            mt,
            target,
            // Which distributions were sampled is not captured.
            None,
            None,
        );
    }

    /// End the particle's track here.
    #[inline]
    pub(super) fn record_end(&mut self, cell: &Cell, how: TrackEventType) {
        self.tracker.record_termination(
            self.particle.position,
            self.particle.direction,
            self.particle.energy,
            self.particle.weight,
            cell.cell_id,
            how,
        );
    }

    /// Weight-window check after a collision the particle survived: split a
    /// high weight and roulette a low one toward the per-voxel target band.
    /// Independent of survival biasing; composes after it. Applies to every
    /// particle at its collision, matched by type inside
    /// `apply_weight_window`. The GPU neutron kernel plays the same check at
    /// its collisions.
    #[inline]
    pub(super) fn check_window(&mut self, cell: &Cell) {
        if self.particle.alive && !self.ctx.weight_windows.is_empty() {
            apply_weight_window(
                self.ctx.weight_windows,
                self.ctx.ww_maps,
                self.ctx.window_factor,
                self.particle,
                cell,
                self.rng,
                self.bank,
                self.tracker,
            );
        }
    }

    /// Collide a photon: score the collision estimators, run the physics, its
    /// scatter aimed where the run aims them, hand its secondaries the photon's
    /// replica ratios and score origin, then score the heating, record the
    /// track and play the photon's window.
    pub(super) fn photon_collision(
        &mut self,
        here: &Place,
        material: &Material,
        macro_xs: &MacroPhotonXS,
        density_factor: f64,
    ) {
        // Photons have no URR.
        self.score_collision(here, material, None, Some(macro_xs), density_factor);
        let ctx = self.ctx;
        let incoming_energy = self.particle.energy;
        let incoming_weight = self.particle.weight;
        let banked = self.bank.len();
        let aim = ctx.photon_aim.and_then(|a| {
            a.for_collision(
                ctx.weight_windows,
                ctx.geometry,
                self.particle,
                ctx.photon_sight_from_neighbours,
            )
        });
        let outcome = handle_photon_collision(
            self.particle,
            material,
            macro_xs,
            self.photon_xs,
            self.bank,
            ctx.photon_cutoff_energy,
            aim.as_ref(),
            self.rng,
        );
        // Set after the collision's secondaries are banked, so they do not
        // inherit it.
        self.particle.streaming = outcome.streams;
        if outcome.mt == photon::PAIR_PRODUCTION_MT {
            aim_annihilation(ctx, self.bank, banked, self.rng);
        }
        replica::inherit_replicas(self.particle, self.bank, banked);
        // Before the window below, whose roulette can move the origin.
        self.inherit_importance(self.particle.importance_entry, banked);
        // The outcome's scores take an aimed scatter's factor.
        let weight = incoming_weight * outcome.weight_factor;
        self.score_photon_heat(here, material, incoming_energy, weight, &outcome);
        self.record_collision(
            here.cell,
            incoming_energy,
            outcome.mt,
            element_name(outcome.atomic_number),
        );
        self.check_window(here.cell);
    }

    /// Give what was banked from `banked` on the importance entry `parent` its
    /// parent collided with, which a window played at the collision may move.
    #[inline]
    pub(super) fn inherit_importance(&mut self, parent: u32, banked: usize) {
        importance_inherit(self.ctx, parent, self.bank, banked);
    }
}

/// A walk to call the stages on, one at a time.
#[cfg(test)]
pub(super) mod fixture {
    use super::*;
    use crate::geo::{HalfspaceType, Region, Surface};
    use crate::geometry::Geometry;
    use rand::SeedableRng;
    use std::collections::HashMap;

    /// A sphere of radius 10 at the origin, holding `nuclides` in equal atom
    /// fractions or a void, inside `boundary`.
    pub(in crate::transport) fn sphere(nuclides: &[&str], boundary: BoundaryType) -> GeometryKind {
        let sphere = Surface::sphere(0.0, 0.0, 0.0, 10.0, Some(1), Some(boundary));
        let region = Region::new_from_halfspace(HalfspaceType::Below(Arc::new(sphere)));
        let mut materials = Vec::new();
        if !nuclides.is_empty() {
            let fractions = nuclides.iter().map(|&n| (n.into(), 1.0)).collect();
            let mut m = Material::new(fractions, "atom", "g/cm3", Some(1.0)).unwrap();
            m.set_temperature("294");
            let path = |n: &&str| (n.to_string(), format!("tests/{n}.arrow"));
            let paths: HashMap<_, _> = nuclides.iter().map(path).collect();
            m.read_nuclear_data(&paths, None).unwrap();
            m.calculate_macroscopic_xs(&vec![1], true);
            materials.push(Arc::new(m));
        }
        let slot = (!nuclides.is_empty()).then_some(0);
        let cell = Cell::new(Some(1), region, None, slot);
        GeometryKind::Csg(Geometry::new(vec![cell], materials).unwrap())
    }

    /// Run `test` on the walk of `particle` in `geometry`, its context changed
    /// by `set`, and return how many particles were lost.
    pub(in crate::transport) fn walk_in(
        geometry: &GeometryKind,
        particle: &mut Particle,
        set: impl FnOnce(&mut TransportCtx),
        test: impl FnOnce(Walk<crate::track::NoOpTracker>),
    ) -> usize {
        let lost = crate::util::lost_particle::LostParticles::new(10);
        let inelastic = InelasticFlatCache::default();
        let mut ctx = TransportCtx {
            geometry,
            photon_cutoff_energy: 1e3,
            transport_secondary_photons: false,
            use_decay_photons: false,
            free_gas_threshold: 400.0,
            survival_biasing: false,
            weight_cutoff: 0.25,
            weight_survive: 1.0,
            tallies: &[],
            score_urr_xs: false,
            woodcock_tl_mesh_eligible: &[],
            weight_windows: &[],
            ww_maps: None,
            window_factor: 1.0,
            transmutation_tallies: None,
            decay_photon_nuclide_data: &[],
            lost: &lost,
            replay_settings: None,
            debug: false,
            inelastic_flat_cache: &inelastic,
            replica: None,
            surface_scoring: None,
            record_surfaces: &[],
            importance: None,
            photon_aim: None,
            neutron_aim: None,
            photon_sight_from_neighbours: false,
        };
        set(&mut ctx);
        test(Walk {
            ctx: &ctx,
            particle,
            rng: &mut FastRng::seed_from_u64(1),
            pcg: &mut 0x853c_49e6_748f_ea9b,
            tracker: &mut crate::track::NoOpTracker,
            neighbors: &mut NeighborLists::new(geometry.cells().len()),
            bank: &mut ParticleBank::new(),
            history: 0,
            particle_idx: 0,
            stats: &mut WelfordWorkerState::new(&[]),
            photon_xs: &mut PhotonXsCache::default(),
        });
        lost.count()
    }
}
