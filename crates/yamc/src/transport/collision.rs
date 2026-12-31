//! A neutron's collision, stage by stage: select the reaction, sample the
//! secondary photons, discount the captured weight, run the reaction, record
//! it, then roulette or split the survivor.

use super::walk::Walk;
use super::*;
use crate::geometry::cell::Cell;
use yamc_nuclide::nuclide_registry::NuclideId;
use yamc_particle::particle::Particle;
use yamc_physics::photon::photon_production::{
    sample_secondary_photons, CollisionChannels, PhotonRedirect,
};
use yamc_rng::next_xi;

/// What a neutron hit.
struct Struck<'a> {
    cell: &'a Cell,
    material: &'a Material,
    nuclide: &'a Nuclide,
    name: &'a str,
    id: Option<NuclideId>,
}

/// The reaction selected for a collision, and what selecting it fixed.
struct Selection {
    reaction: ReactionType,
    /// The scatter sub-channel and angle seed (see [`AnalogSplit`]).
    split: Option<AnalogSplit>,
    /// Angle seed for an analog FISSION collision: the same `xi3` the split
    /// drew, which the GPU kernel's fission branch reuses as the continuing
    /// progeny's isotropic cosine instead of drawing again. `None` on the
    /// legacy no-fast-grid selection, which makes no split draw -- the fission
    /// arm then draws its own, as the elastic arm does.
    fission_xi: Option<f64>,
    capture: Option<ImplicitCapture>,
    /// The collision's channels against the smooth cross sections, where a
    /// probability-table band or a thermal table moved them: the secondary
    /// photons read it.
    channels: Option<CollisionChannels>,
}

/// A survival-biased collision's fractions of the total cross section.
struct ImplicitCapture {
    /// The surviving weight fraction.
    scatter: f64,
    /// The fraction the banked fission progeny are scaled by.
    fission: f64,
}

/// Outcome of the reaction-type split for a scatter: which sub-channel `xi2`
/// selected and the shared angle seed `xi3`. Unset when the legacy FastRng path
/// handled selection, which happens when the nuclide has no `fast_xs` grid. URR
/// bands and multi-nuclide materials take the split: it runs against the struck
/// nuclide's partials, and nuclide selection is on the shared stream too.
struct AnalogSplit {
    /// `xi2` landed in the elastic sub-range (route to `scatter_elastic`);
    /// otherwise the inelastic/other-scatter sub-range (draw `xi_mt`).
    is_elastic: bool,
    /// Angle seed drawn once at the split, mirroring the GPU twin's `xi3`.
    xi3: f64,
}

impl<T: Tracker> Walk<'_, T> {
    /// Collide a neutron in `cell`'s `material` at its current position.
    pub(super) fn neutron_collision(
        &mut self,
        cell: &Cell,
        material: &Material,
        collision_data: Option<CollisionData>,
    ) {
        let Some((_, name, nuclide, _, id)) = collision_data else {
            // Use slower method to get nuclide name for error message
            let name = material.sample_interacting_nuclide_neutron(self.particle.energy, self.rng);
            panic!("Nuclide {name} not found in material data");
        };
        let struck = Struck {
            cell,
            material,
            nuclide,
            name,
            id,
        };
        let banked = self.bank.len();
        let entry = self.particle.importance_entry;
        self.collide_with(&struck);
        self.inherit_importance(entry, banked);
    }

    fn collide_with(&mut self, struck: &Struck) {
        let incoming_energy = self.particle.energy;
        let Some(selection) = self.select_reaction(struck) else {
            panic!(
                "No valid reaction found for nuclide {} at energy {incoming_energy}",
                struck.name
            );
        };
        #[cfg(feature = "debug_collision")]
        log_reaction_selection(
            self.particle_idx,
            incoming_energy,
            &selection.reaction,
            struck.name,
        );
        #[cfg(feature = "debug_runtime")]
        TOTAL_COLLISIONS.fetch_add(1, Ordering::Relaxed);

        // The photons come BEFORE the capture and the reaction, so that they
        // are sampled from the neutron's incoming state and full weight.
        if self.ctx.transport_secondary_photons {
            let born = self.bank.len();
            self.bank_photons(struck, selection.channels.as_ref());
            self.window_photons_at_birth(struck.cell, born);
        }
        if let Some(capture) = &selection.capture {
            self.capture_implicitly(struck, capture);
        }
        let mt = match selection.reaction {
            ReactionType::Scattering => {
                #[cfg(feature = "debug_runtime")]
                TOTAL_SCATTERING_REACTIONS.fetch_add(1, Ordering::Relaxed);
                let scattered = match selection.split {
                    Some(split) if split.is_elastic => {
                        Some(self.scatter_elastic(struck, split.xi3))
                    }
                    Some(split) => self.scatter_inelastic(struck, split.xi3),
                    None => self.scatter_legacy(struck),
                };
                // A scatter with no outgoing neutron ends the history there.
                let Some(mt) = scattered else {
                    return;
                };
                mt
            }
            ReactionType::Fission => self.fission(struck, selection.fission_xi),
            ReactionType::Absorption => self.absorb(struck),
        };
        self.record_collision(struck.cell, incoming_energy, mt, struck.name);
        #[cfg(feature = "debug_history")]
        self.debug_history(incoming_energy, mt, struck.name);
        self.roulette_low_weight(struck.cell);
        self.check_window(struck.cell);
    }

    /// Select the collision's reaction type.
    ///
    /// Both the analog and the survival-biased split run on the shared PCG
    /// stream. `xi2` partitions the *struck* nuclide's (sigma_e, sigma_a,
    /// sigma_i, sigma_f) -- the GPU twin's branch on the selected nuclide's
    /// partials (yamc-gpu `transport::twin`) -- then `xi3` seeds the scatter angle and a
    /// per-MT `xi_mt` (drawn in [`Self::scatter_inelastic`]) selects the
    /// constituent. URR rides the band the flight sampled against, which
    /// `reaction_partials` applies.
    ///
    /// Under survival biasing the denominator is the SCATTER cross section
    /// rather than the total, so the survivor always scatters and the weight
    /// carries the capture-and-fission fraction away. Fission progeny are banked
    /// from the pre-discount weight. The order (fission sites first, then
    /// `wgt -= wgt * absorption/total` with fission inside `absorption`, then
    /// the survivor scatters) is also what the GPU kernel runs whenever its
    /// fission bank is on; with the bank off the kernel keeps its legacy
    /// weight-multiply fission analog alongside scatter, which coincides with
    /// this for a non-fissile nuclide since its `sigma_sf` collapses to
    /// `sigma_e + sigma_i`.
    fn select_reaction(&mut self, struck: &Struck) -> Option<Selection> {
        let energy = self.particle.energy;
        let temperature = struck.material.temperature();
        let band = yamc_particle::particle::urr_to_option(self.particle.urr_random);
        let Some(mut p) = struck
            .nuclide
            .reaction_partials(energy, temperature, band, self.rng)
        else {
            // No fast_xs grid: fall back to the legacy selection (which
            // carries the slow path). `elastic_reaction` /
            // `sample_inelastic_scatter_reaction` are then never reached
            // without `fast_xs`, so their fast-path lookups are safe.
            return struck
                .nuclide
                .sample_reaction_type(energy, temperature, band, self.rng)
                .map(|reaction| Selection {
                    reaction,
                    split: None,
                    fission_xi: None,
                    capture: None,
                    channels: None,
                });
        };
        // A bound nuclide below its thermal table's energy_max: the elastic
        // partial is the bound one, the same algebra the material's cross
        // sections use, so the partials sum to the total the flight was
        // sampled against.
        let free_elastic = p.sigma_e;
        let bound = struck
            .material
            .bound_elastic_xs(struck.name, energy, p.sigma_e);
        if let Some(bound_el) = bound {
            p.sigma_e = bound_el;
        }
        // The secondary photons are tabulated on the free-atom, smooth cross
        // sections; a collision sampled from a probability-table band or a
        // bound elastic carries them over the total it was sampled from.
        let channels = p
            .smooth
            .or_else(|| bound.map(|_| [free_elastic, p.sigma_a, p.sigma_i, p.sigma_f]))
            .map(|smooth| {
                CollisionChannels::new([p.sigma_e, p.sigma_a, p.sigma_i, p.sigma_f], smooth)
            });
        // Analog: the denominator is the full total, mirroring the twin
        // (sel_denom == sigma_t). Survival biasing narrows it to the scatter
        // cross section, which makes the absorption and fission arms
        // unreachable -- the survivor always scatters.
        let sigma_t = p.sigma_e + p.sigma_a + p.sigma_i + p.sigma_f;
        let sigma_scatter = p.sigma_e + p.sigma_i;
        let survival = self.ctx.survival_biasing && sigma_scatter > 0.0;
        let denom = if survival { sigma_scatter } else { sigma_t };
        let mut selection = Selection {
            reaction: ReactionType::Absorption,
            split: None,
            fission_xi: None,
            capture: survival.then_some(ImplicitCapture {
                scatter: sigma_scatter / sigma_t,
                fission: p.sigma_f / sigma_t,
            }),
            channels,
        };
        let xi2 = next_xi(self.pcg);
        if xi2 >= (p.sigma_e + p.sigma_i + p.sigma_f) / denom {
            return Some(selection);
        }
        // Angle seed: one draw for every non-absorption channel, mirroring the
        // GPU twin's single `xi3`. Consumed by the scatter branches as the
        // CM/level angle seed and by the fission branch as the continuing
        // progeny's isotropic cosine, exactly as the GPU twin consumes it.
        let xi3 = next_xi(self.pcg);
        if xi2 < sigma_scatter / denom {
            selection.reaction = ReactionType::Scattering;
            selection.split = Some(AnalogSplit {
                is_elastic: xi2 < p.sigma_e / denom,
                xi3,
            });
        } else {
            selection.reaction = ReactionType::Fission;
            selection.fission_xi = Some(xi3);
        }
        Some(selection)
    }

    /// Bank the collision's secondary photons: prompt ones from the nuclear
    /// data, or decay ones in N1S mode.
    fn bank_photons(&mut self, struck: &Struck, channels: Option<&CollisionChannels>) {
        let ctx = self.ctx;
        let particle = &*self.particle;
        let energy = particle.energy;
        let nuclide = struck.nuclide;
        let Some(temp_idx) = nuclide.get_temp_idx(struck.material.temperature()) else {
            return;
        };
        let Some(fast_grid) = nuclide.fast_xs.get(temp_idx) else {
            return;
        };
        // With replica weights a photon starts from its neutron's ratios
        // before this collision, times its own reaction's `σ'_mt / σ_mt`: the
        // photon's production density is `N y σ_mt` per unit path, which
        // replica `k` scales by that ratio (the yield `y` carries no
        // covariance). Photon data has none either, so it carries those ratios
        // unchanged to every photon tally and photon heating score.
        let parent_replica = ctx.replica.zip(particle.replica.as_deref());
        let inherit = |photon: &mut Particle, mt: i32| {
            if let Some((r, parent)) = parent_replica {
                let mut state: Box<[f64]> = parent.into();
                let slot = struck.cell.material_idx;
                replica::apply_reaction(r, &mut state, slot, struck.name, mt, energy);
                photon.replica = Some(state);
            }
        };
        // Photons emitted evenly (decay photons, and prompt ones of a product
        // emitted isotropically) are aimed at the tally regions in sight, else
        // sent into their window bin's direction lobe more often.
        let mut aim =
            |photon: &mut Particle, rng: &mut FastRng| aim_even_emission(ctx, photon, rng);
        let redirect: Option<PhotonRedirect<'_, FastRng>> = (ctx.photon_aim.is_some()
            || biases_emission(ctx, ParticleType::Photon))
        .then_some(&mut aim);
        let (i_grid, f) = fast_grid.lookup_grid_index(energy);
        if ctx.use_decay_photons {
            // N1S mode: use precomputed decay photon data (photon yields were
            // replaced with decay data at setup time). The id comes from
            // `Material.sample_collision_data`; indexing by it avoids a
            // String-keyed HashMap lookup.
            let decay = struck
                .id
                .and_then(|id| ctx.decay_photon_nuclide_data.get(id.get() as usize - 1))
                .and_then(|temperatures| temperatures.get(temp_idx));
            if let Some(decay) = decay {
                let (total_xs, _, _, _) = fast_grid.lookup(energy);
                yamc_physics::photon::decay_photon_production::sample_decay_photons(
                    particle, decay, i_grid, f, total_xs, channels, self.bank, self.rng, inherit,
                    redirect,
                );
            }
            return;
        }
        let photon_prod_xs = fast_grid.lookup_photon_prod(i_grid, f);
        if photon_prod_xs > 0.0 {
            let (total_xs, _, _, _) = fast_grid.lookup(energy);
            sample_secondary_photons(
                particle,
                energy,
                particle.direction,
                nuclide,
                fast_grid,
                i_grid,
                f,
                total_xs,
                photon_prod_xs,
                channels,
                self.bank,
                self.rng,
                inherit,
                redirect,
            );
        }
    }

    /// Play the photon window on each photon banked from `first` on.
    ///
    /// Photons are born with their neutron's weight, which the photon windows
    /// may put far outside their band where they are born: play the window at
    /// birth, as at a collision, rather than let it fly, too heavy or too
    /// light, until its first check. Split copies are banked after them, inside
    /// the window. A photon rouletted here never starts a track, so the
    /// neutron's track, the one being recorded, must not get its termination.
    fn window_photons_at_birth(&mut self, cell: &Cell, first: usize) {
        let born = self.bank.len();
        if born == first || self.ctx.weight_windows.is_empty() {
            return;
        }
        let mut rouletted = false;
        for i in first..born {
            let mut photon = self.bank.banked_since_mut(i)[0].clone();
            apply_weight_window(
                self.ctx.weight_windows,
                self.ctx.ww_maps,
                1.0,
                &mut photon,
                cell,
                self.rng,
                self.bank,
                &mut crate::track::NoOpTracker,
            );
            rouletted |= !photon.alive;
            self.bank.banked_since_mut(i)[0] = photon;
        }
        if rouletted {
            self.bank.drop_dead_since(first);
        }
    }

    /// Implicit capture: take the captured weight off the survivor, after the
    /// collision estimator and the secondary photons both saw it whole.
    /// Fission progeny are banked from that same pre-discount weight, scaled by
    /// the nuclide's fission fraction, because with survival biasing on fission
    /// never "happens" to the survivor -- it is part of the absorbed weight.
    fn capture_implicitly(&mut self, struck: &Struck, capture: &ImplicitCapture) {
        if capture.fission > 0.0 {
            // Every progeny is banked here (the survivor scatters instead of
            // continuing as a fission neutron), so there is no continuing walk
            // to hand the split's angle seed to -- that seed belongs to the
            // scatter. Draw the batch's first isotropic cosine here instead.
            let mu_xi = next_xi(self.pcg);
            let energy = self.particle.energy;
            let (_, neutrons) = sample_fission_event(
                struck.nuclide,
                struck.material.temperature(),
                self.particle,
                capture.fission,
                mu_xi,
                self.pcg,
                self.rng,
            );
            let produced = neutrons.len();
            for mut neutron in neutrons {
                // The progeny's density is `N ν σ_f` per unit path, so each
                // replica's ratio takes `σ'_f / σ_f` from the survivor's
                // before this collision; the survivor, which scatters, takes
                // its scatter's own factor.
                if let (Some(r), Some(state)) = (self.ctx.replica, neutron.replica.as_mut()) {
                    let slot = struck.cell.material_idx;
                    replica::apply_reaction(r, state, slot, struck.name, 18, energy);
                    replica::apply_nubar(r, state, slot, struck.name, energy);
                }
                self.bank.bank_secondary(neutron);
            }
            charge_fission_progeny(self.bank, produced, struck.material, struck.name);
        }
        self.particle.weight *= capture.scatter;
    }

    /// Move each replica's ratio by its probability of reaction `mt` here.
    fn apply_replicas(&mut self, struck: &Struck, mt: i32) {
        let slot = struck.cell.material_idx;
        replica::apply_collision(self.ctx.replica, self.particle, slot, struck.name, mt);
    }

    /// Scatter elastically on `elastic`, from the angle seed `xi3`; whether the
    /// neutron goes on.
    fn scatter_on(&mut self, struck: &Struck, elastic: &Reaction, xi3: f64) -> bool {
        scatter_elastic_aimed(
            self.ctx,
            self.particle,
            struck.nuclide,
            struck.material,
            elastic,
            struck.cell.material_idx,
            struck.name,
            self.particle_idx,
            xi3,
            self.pcg,
            self.rng,
        )
    }

    /// The split's elastic scatter; its MT.
    fn scatter_elastic(&mut self, struck: &Struck, xi3: f64) -> i32 {
        let elastic = struck
            .nuclide
            .elastic_reaction(struck.material.temperature())
            .expect("elastic reaction present when sigma_e > 0");
        self.apply_replicas(struck, 2);
        // Always true (the free-gas sampler handles the degenerate CM-speed
        // case internally), so there is no early end to check.
        self.scatter_on(struck, elastic, xi3);
        2
    }

    /// The split's scatter other than elastic; its MT, or `None` if no neutron
    /// came out.
    fn scatter_inelastic(&mut self, struck: &Struck, xi3: f64) -> Option<i32> {
        // Per-MT inelastic constituent draw (mirrors the GPU twin's `xi_mt`),
        // then route to the kinematics.
        let xi_mt = next_xi(self.pcg);
        let nuclide = struck.nuclide;
        let constituent = nuclide
            .sample_inelastic_scatter_reaction(
                self.particle.energy,
                struck.material.temperature(),
                xi_mt,
            )
            .expect("non-elastic constituent present when sigma_i > 0");
        let mt = constituent.mt_number;
        self.apply_replicas(struck, mt);
        let flat = self.ctx.inelastic_flat_cache;
        let proceed = match mt {
            // Discrete levels: closed-form-Q on the shared PCG stream,
            // bit-identical to the GPU. `xi3` is the angle seed drawn at the
            // reaction-type split, as the GPU does.
            50..=91 | 875..=890 if constituent_is_discrete_level(constituent) => {
                scatter_inelastic_level(
                    self.particle,
                    nuclide,
                    constituent,
                    self.particle_idx,
                    self.bank,
                    xi3,
                    self.pcg,
                )
            }
            // Continuum (e.g. MT 91) / other tabulated levels: the shared
            // per-law samplers on the PCG stream, reading the same flattened
            // tables the GPU packs into its buffers, so these collisions are
            // bit-identical to the GPU twin too. `None` means the flat layer
            // does not recognise this reaction's outgoing-energy law, so the
            // legacy FastRng sampler (which covers more laws) still handles it.
            50..=91 | 875..=890 => scatter_by_law(
                self.particle,
                nuclide,
                constituent,
                self.particle_idx,
                self.bank,
                xi3,
                self.pcg,
                flat,
            )
            .unwrap_or_else(|| {
                scatter_by_products(
                    self.particle,
                    nuclide,
                    constituent,
                    self.particle_idx,
                    self.bank,
                    self.rng,
                )
            }),
            // (n,xn) / (n,n'x): MT 5 / 16 / 17 / 22 / 28 / ... on the shared
            // flat samplers and the PCG stream, reading the same tables the
            // GPU packs into its per-MT buffers, so these collisions are
            // bit-identical to the GPU twin. `None` means the flat layer does
            // not recognise this reaction's outgoing-energy law (or it emits
            // no neutron), so the legacy FastRng `scatter_by_products` still
            // handles it. Either way this arm always proceeds.
            _ => {
                #[cfg(feature = "debug_runtime")]
                TOTAL_SCATTER_MT_OTHER.fetch_add(1, Ordering::Relaxed);
                let emitted = scatter_by_law(
                    self.particle,
                    nuclide,
                    constituent,
                    self.particle_idx,
                    self.bank,
                    xi3,
                    self.pcg,
                    flat,
                )
                .unwrap_or_else(|| {
                    scatter_by_products(
                        self.particle,
                        nuclide,
                        constituent,
                        self.particle_idx,
                        self.bank,
                        self.rng,
                    )
                });
                // Some reactions, such as MT 5 (n,misc), give no neutron at some
                // energies.
                self.particle.alive &= emitted;
                true
            }
        };
        proceed.then_some(mt)
    }

    /// A scatter the legacy selection chose: pick the constituent from FastRng
    /// and route by MT. Its MT, or `None` if no neutron came out.
    fn scatter_legacy(&mut self, struck: &Struck) -> Option<i32> {
        let constituent = struck.nuclide.sample_scattering_constituent(
            self.particle.energy,
            struck.material.temperature(),
            self.rng,
        );
        let mt = constituent.mt_number;
        self.apply_replicas(struck, mt);
        let proceed = match mt {
            2 => {
                // The first draw of the elastic arm's PCG schedule.
                let xi3 = next_xi(self.pcg);
                self.scatter_on(struck, constituent, xi3)
            }
            50..=91 | 875..=890 => scatter_by_products(
                self.particle,
                struck.nuclide,
                constituent,
                self.particle_idx,
                self.bank,
                self.rng,
            ),
            _ => {
                #[cfg(feature = "debug_runtime")]
                TOTAL_SCATTER_MT_OTHER.fetch_add(1, Ordering::Relaxed);
                self.particle.alive &= scatter_by_products(
                    self.particle,
                    struck.nuclide,
                    constituent,
                    self.particle_idx,
                    self.bank,
                    self.rng,
                );
                true
            }
        };
        proceed.then_some(mt)
    }

    /// Analog fission: the first progeny goes on as this particle and the rest
    /// are banked. The fission's MT.
    fn fission(&mut self, struck: &Struck, angle_xi: Option<f64>) -> i32 {
        #[cfg(feature = "debug_runtime")]
        TOTAL_FISSION_REACTIONS.fetch_add(1, Ordering::Relaxed);
        // The continuing progeny's isotropic cosine (see
        // `Selection::fission_xi`).
        let mu_xi = angle_xi.unwrap_or_else(|| next_xi(self.pcg));
        // Before the neutrons are banked, so they inherit it.
        self.apply_replicas(struck, 18);
        if let (Some(r), Some(state)) = (self.ctx.replica, self.particle.replica.as_mut()) {
            let slot = struck.cell.material_idx;
            replica::apply_nubar(r, state, slot, struck.name, self.particle.energy);
        }
        let (mt, neutrons) = sample_fission_event(
            struck.nuclide,
            struck.material.temperature(),
            self.particle,
            1.0,
            mu_xi,
            self.pcg,
            self.rng,
        );
        let produced = neutrons.len();
        let mut neutrons = neutrons.into_iter();
        if let Some(first) = neutrons.next() {
            self.particle.energy = first.energy;
            self.particle.direction = first.direction;
        } else {
            self.particle.alive = false;
        }
        for neutron in neutrons {
            self.bank.bank_secondary(neutron);
        }
        charge_fission_progeny(self.bank, produced, struck.material, struck.name);
        mt
    }

    /// Analog absorption; its MT.
    fn absorb(&mut self, struck: &Struck) -> i32 {
        #[cfg(feature = "debug_runtime")]
        TOTAL_ABSORPTION_REACTIONS.fetch_add(1, Ordering::Relaxed);
        let constituent = struck.nuclide.sample_absorption_constituent(
            self.particle.energy,
            struck.material.temperature(),
            self.rng,
        );
        self.record_end(struck.cell, TrackEventType::Absorption);
        self.particle.alive = false;
        constituent.mt_number
    }

    /// Weight-cutoff Russian roulette: cull low-weight survivors so implicit
    /// capture does not accumulate near-zero-weight histories. Survival
    /// probability weight / weight_survive keeps the expected weight unchanged;
    /// survivors continue at weight_survive. Exactly one draw per roulette, on
    /// the shared PCG stream and in the kernel's position (last thing in the
    /// collision, only below the cutoff), so a survival-biased history stays in
    /// lockstep with the GPU.
    fn roulette_low_weight(&mut self, cell: &Cell) {
        let ctx = self.ctx;
        let weight = self.particle.weight;
        if !(ctx.survival_biasing && self.particle.alive && weight < ctx.weight_cutoff) {
            return;
        }
        match weight_cutoff_roulette(weight, ctx.weight_survive, next_xi(self.pcg)) {
            Some(surviving_weight) => self.particle.weight = surviving_weight,
            None => {
                self.record_end(cell, TrackEventType::RussianRoulette);
                self.kill();
            }
        }
    }

    /// Record the collision, and print the history of the first 20 particles
    /// to enter 2000-4300 eV after many collisions, which helps identify how
    /// particles accumulate in this range.
    #[cfg(feature = "debug_history")]
    fn debug_history(&mut self, incoming_energy: f64, mt: i32, nuclide_name: &str) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static DEBUG_HISTORY_COUNT: AtomicUsize = AtomicUsize::new(0);
        let particle = &mut *self.particle;
        particle.record_collision(incoming_energy, particle.energy, mt, nuclide_name);
        if (2000.0..=4300.0).contains(&particle.energy)
            && particle.history.len() >= 5
            && DEBUG_HISTORY_COUNT.fetch_add(1, Ordering::Relaxed) < 20
        {
            eprintln!(
                "\n*** PARTICLE IN PROBLEMATIC RANGE (2000-4300 eV) WITH {} COLLISIONS, weight={} ***",
                particle.history.len(),
                particle.weight
            );
            particle.print_history();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::walk::fixture::{sphere, walk_in};
    use super::*;

    /// Run `test` on a neutron of `energy` that has hit `name`.
    fn hit(
        name: &str,
        energy: f64,
        survival_biasing: bool,
        test: impl FnOnce(&mut Walk<crate::track::NoOpTracker>, &Struck),
    ) {
        let geometry = sphere(&[name], BoundaryType::Vacuum);
        let mut neutron = Particle::new([0.0; 3], [0.0, 0.0, 1.0], energy);
        let set = |ctx: &mut TransportCtx| ctx.survival_biasing = survival_biasing;
        walk_in(&geometry, &mut neutron, set, |mut walk| {
            let here = walk.place(0);
            let material = here.material.unwrap();
            let struck = Struck {
                cell: here.cell,
                material,
                nuclide: &material.nuclide_data[name],
                name,
                id: None,
            };
            test(&mut walk, &struck);
        });
    }

    /// The struck nuclide's scatter and fission fractions of its total.
    fn fractions(walk: &mut Walk<crate::track::NoOpTracker>, struck: &Struck) -> (f64, f64) {
        let temperature = struck.material.temperature();
        let energy = walk.particle.energy;
        let p = struck
            .nuclide
            .reaction_partials(energy, temperature, None, walk.rng)
            .unwrap();
        let total = p.sigma_e + p.sigma_a + p.sigma_i + p.sigma_f;
        ((p.sigma_e + p.sigma_i) / total, p.sigma_f / total)
    }

    #[test]
    fn analog_reactions_come_up_as_often_as_their_cross_sections() {
        hit("U235", 1e6, false, |walk, struck| {
            let (scatter, fission) = fractions(walk, struck);
            let n = 100_000;
            let (mut scatters, mut fissions) = (0, 0);
            for _ in 0..n {
                let s = walk.select_reaction(struck).unwrap();
                assert!(s.capture.is_none());
                match s.reaction {
                    ReactionType::Scattering => scatters += 1,
                    ReactionType::Fission => fissions += 1,
                    ReactionType::Absorption => {}
                }
            }
            for (got, p) in [(scatters, scatter), (fissions, fission)] {
                let sd = (n as f64 * p * (1.0 - p)).sqrt();
                assert!((got as f64 - n as f64 * p).abs() < 5.0 * sd, "{got} at {p}");
            }
        });
    }

    #[test]
    fn a_survivor_always_scatters_and_leaves_its_fission_neutrons_banked() {
        hit("U235", 1e6, true, |walk, struck| {
            let (scatter, fission) = fractions(walk, struck);
            for _ in 0..200 {
                let s = walk.select_reaction(struck).unwrap();
                assert!(matches!(s.reaction, ReactionType::Scattering));
                let capture = s.capture.unwrap();
                assert!((capture.scatter - scatter).abs() < 1e-12);
                assert!((capture.fission - fission).abs() < 1e-12);
                walk.particle.weight = 2.0;
                walk.capture_implicitly(struck, &capture);
                assert!((walk.particle.weight - 2.0 * scatter).abs() < 1e-12);
                assert!(walk.particle.alive);
            }
            // About 2.5 neutrons a fission, each time at the fission fraction.
            let banked = walk.bank.len() as f64 / 200.0;
            assert!((banked / fission / 2.5 - 1.0).abs() < 0.25, "{banked}");
        });
    }

    #[test]
    fn the_weight_cutoff_keeps_the_expected_weight() {
        hit("Li6", 1e6, true, |walk, struck| {
            let n = 100_000;
            let mut kept = 0.0;
            for _ in 0..n {
                walk.particle.alive = true;
                walk.particle.weight = 0.2;
                walk.roulette_low_weight(struck.cell);
                assert_eq!(walk.particle.alive, walk.particle.weight == 1.0);
                kept += walk.particle.weight;
            }
            assert!((kept / n as f64 - 0.2).abs() < 0.007, "{kept}");
            // At the cutoff there is no roulette.
            walk.particle.alive = true;
            walk.particle.weight = 0.25;
            walk.roulette_low_weight(struck.cell);
            assert_eq!(walk.particle.weight, 0.25);
        });
    }
}
