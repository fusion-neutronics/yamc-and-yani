//! The transport kernel in plain Rust, stage for stage and draw for draw, so
//! the `cpu_gpu_equivalence_*` tests can hold the kernel to it.
//!
//! [`driver`] runs every history and sums what they tally. [`transport_one_particle`]
//! is one history, in the stages of the kernel's loop: find the cell
//! ([`History::find_cell`]), apply the weight window, read the cross sections
//! ([`cross_sections`]), fly to the next collision or surface, score
//! ([`scoring`]), then collide ([`fission`], [`scattering`]) or cross.

pub(super) mod cross_sections;
mod driver;
mod fission;
mod scattering;
pub(super) mod scoring;

use self::cross_sections::{struck_nuclide, CrossSections};
use self::fission::{fission_channel, stochastic_round};
use self::scattering::{deflect, scatter_elastically};
use self::scoring::ScoreTables;
use super::roulette::weight_cutoff_roulette_cpu;
use super::{TransportInputs, BOUNDARY_VACUUM, FISSION_WEIGHT_CAP, REGION_CROSS_EPS};
use crate::common::geometry::bvh_cell_finding::{bvh_find_cell_at_point, CELL_NOT_FOUND};
use crate::common::geometry::cell_surfaces::cell_surfaces;
use crate::common::geometry::surface_distance::surface_distance_cpu;
use crate::common::lost_particles::LostParticleRecord;
use crate::common::pcg32::draw_uniform_cpu;
use crate::common::rng::{expand_seed, secondary_seed};
use crate::neutron::variance_reduction::{
    next_window_stop, window_action, VarianceReductionInputs, WindowAction, WindowCheck, VR_WW_ON,
};
use yamc_geo::birth::birth_step;

pub use driver::run_multi_cell_transport_cpu;

/// The order a history transports its queued secondaries in.
///
/// The kernel's is [`Lifo`](PendDrain::Lifo), as the production CPU bank's
/// (`yamc_physics::util::bank::ParticleBank`) is. Each secondary has its own
/// stream, so the order cannot change what is tallied, and yamc's
/// `matched_stream_diff::secondary_drain_order_is_unobservable` runs the twin
/// both ways to show it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendDrain {
    /// Oldest queued secondary first.
    Fifo,
    /// Newest queued secondary first.
    Lifo,
}

/// How many (n,xn) secondaries a walk of the kernel holds in registers. It
/// spills any more to the device particle bank, which the host drains in a
/// later pass.
///
/// Four covers an (n,4n) plus a nested (n,2n) without spilling. Because the
/// queue is a stack whose slots are RECLAIMED on pop, the depth needed is the
/// emission tree's DFS depth, not its size: every (n,xn) is endothermic and
/// splits what is left of the incident energy between its products, so the
/// chain bottoms out against the reaction threshold after a handful of levels.
pub const PEND_SLOTS: usize = 4;

/// [`PEND_SLOTS`] as the `u32` the kernel's counter is typed as.
pub const PEND_SLOTS_U32: u32 = PEND_SLOTS as u32;

/// One neutron collision, for the matched-stream comparison with the
/// production CPU, whose track capture records the same
/// (`TrackEvent::{energy_in, energy_out, reaction_mt}`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionRecord {
    /// Transport step index at which the collision occurred.
    pub step: u32,
    /// Neutron energy entering the collision (eV).
    pub energy_in: f64,
    /// Neutron energy leaving the collision (eV); `energy_in` for an
    /// absorption.
    pub energy_out: f64,
    /// ENDF-style reaction code: `2` elastic, `18` fission, `51 + slot`
    /// inelastic (MT 51..91), `102` absorption. The twin picks the reaction
    /// class and not which absorption it is, so all are `102`.
    pub reaction: i32,
}

/// What one run of the twin adds to its [`TransportInputs`].
struct TwinRun<'a> {
    inputs: &'a TransportInputs,
    bvh_aabbs: &'a [f64],
    bvh_meta: &'a [u32],
    bvh_prims: &'a [u32],
    bvh_unb: &'a [u32],
    /// Each cell's surfaces (see `cell_surfaces`).
    cell_surfaces: &'a [u32],
    scores: ScoreTables<'a>,
    max_steps: u32,
    pend_drain: PendDrain,
    vr: &'a VarianceReductionInputs,
    /// Whether a fission makes separate progeny rather than weight.
    fission_bank_enabled: bool,
}

/// What a history leaves beside its tallies.
struct ParticleOutcome {
    alive: u32,
    n_steps: u32,
    final_energy: f64,
    /// Where the history ended up in no cell, if it did.
    lost: Option<LostParticleRecord>,
    /// (n,xn) secondaries queued while [`PEND_SLOTS`] others were, which the
    /// kernel would have spilled.
    n_spilled: u32,
    /// The most of the kernel's [`PEND_SLOTS`] registers in use at once.
    max_pend_depth: u32,
    /// The most (n,xn) secondaries queued at once, spilled ones included.
    peak_pend_depth: u32,
}

/// The particle being transported.
#[derive(Clone, Copy)]
pub(super) struct Walk {
    position: [f64; 3],
    direction: [f64; 3],
    energy: f64,
    weight: f64,
    alive: bool,
    /// The seed of its stream, from which its secondaries' are made.
    seed: u32,
    /// How many secondaries it has made.
    n_secondaries: u32,
    /// Where its stream is.
    state: u64,
    /// The unresolved-resonance band it holds, with the energy it was drawn
    /// at: one draw per ENERGY, not per step, so an isotope keeps one resonance
    /// realisation from one collision to the next.
    urr_band: Option<(f64, f64)>,
    /// The surface it has just crossed (and sits [`REGION_CROSS_EPS`] past),
    /// `u32::MAX` for none.
    on_surface: u32,
}

impl Walk {
    pub(super) fn new(
        position: [f64; 3],
        direction: [f64; 3],
        energy: f64,
        weight: f64,
        seed: u32,
        on_surface: u32,
    ) -> Self {
        Walk {
            position,
            direction,
            energy,
            weight,
            alive: true,
            seed,
            n_secondaries: 0,
            state: expand_seed(seed),
            urr_band: None,
            on_surface,
        }
    }

    fn draw(&mut self) -> f64 {
        let (xi, state) = draw_uniform_cpu(self.state);
        self.state = state;
        xi
    }

    fn advance(&mut self, distance: f64) {
        for (x, d) in self.position.iter_mut().zip(self.direction) {
            *x += d * distance;
        }
    }

    /// A particle made where this one is and with its weight. Its stream is
    /// fixed by its place in the emission tree, not by when it is transported.
    fn secondary(&mut self, direction: [f64; 3], energy: f64, on_surface: u32) -> Walk {
        let seed = secondary_seed(self.seed, self.n_secondaries);
        self.n_secondaries += 1;
        Walk::new(
            self.position,
            direction,
            energy,
            self.weight,
            seed,
            on_surface,
        )
    }
}

/// One history: the particle being transported and those waiting.
struct History<'a> {
    run: &'a TwinRun<'a>,
    walk: Walk,
    /// The waiting secondaries, and whether each is an (n,xn) one. The kernel
    /// sends some of them to the device bank for the host to run later; here
    /// all run in this history, which tallies the same.
    queue: Vec<(Walk, bool)>,
    /// The (n,xn) ones in `queue`.
    n_nxn: u32,
    n_spilled: u32,
    max_pend_depth: u32,
    peak_pend_depth: u32,
    /// Copies the weight windows made, less those their roulette killed.
    ww_splits: u32,
    /// The window check due once the next step has found its cell.
    ww_due: Option<WindowCheck>,
    /// The cell of the last step, for the lost-particle record.
    last_cell: Option<usize>,
    lost: Option<LostParticleRecord>,
}

/// Transport source particle `i` and all it makes, scoring into `tally_acc` and
/// recording each collision in `trace`.
fn transport_one_particle(
    run: &TwinRun<'_>,
    i: usize,
    tally_acc: &mut [u64],
    mut trace: Option<&mut Vec<CollisionRecord>>,
) -> ParticleOutcome {
    let inputs = run.inputs;
    let mut history = History {
        run,
        walk: Walk::new(
            inputs.positions.as_chunks::<3>().0[i],
            inputs.directions.as_chunks::<3>().0[i],
            inputs.energies[i],
            inputs.weights[i],
            inputs.seeds[i],
            u32::MAX,
        ),
        queue: Vec::new(),
        n_nxn: 0,
        n_spilled: 0,
        max_pend_depth: 0,
        peak_pend_depth: 0,
        ww_splits: 0,
        ww_due: None,
        last_cell: None,
        lost: None,
    };

    let mut step = 0u32;
    let mut n_steps = 0u32;
    // Whether any particle of this history ran out of steps.
    let mut truncated = false;
    while (history.walk.alive && step < run.max_steps) || !history.queue.is_empty() {
        if !history.walk.alive || step >= run.max_steps {
            truncated |= history.walk.alive;
            history.next_secondary();
            step = 0;
        }
        let collision = history.step(tally_acc);
        if let (Some(t), Some((energy_in, reaction))) = (trace.as_mut(), collision) {
            t.push(CollisionRecord {
                step,
                energy_in,
                energy_out: history.walk.energy,
                reaction,
            });
        }
        step += 1;
        n_steps = step;
    }

    ParticleOutcome {
        alive: (truncated || history.walk.alive) as u32,
        n_steps,
        final_energy: history.walk.energy,
        lost: history.lost,
        n_spilled: history.n_spilled,
        max_pend_depth: history.max_pend_depth,
        peak_pend_depth: history.peak_pend_depth,
    }
}

impl History<'_> {
    /// Take up a queued secondary.
    fn next_secondary(&mut self) {
        let next = match self.run.pend_drain {
            PendDrain::Fifo => Some(self.queue.remove(0)),
            PendDrain::Lifo => self.queue.pop(),
        };
        let (walk, nxn) = next.expect("the loop condition guarantees a queued secondary");
        self.n_nxn -= nxn as u32;
        self.walk = walk;
        self.ww_due = None;
    }

    /// Queue an (n,xn) secondary, noting how deep the kernel's registers and
    /// its bank would be.
    fn queue_nxn(&mut self, direction: [f64; 3], energy: f64) {
        self.n_nxn += 1;
        self.peak_pend_depth = self.peak_pend_depth.max(self.n_nxn);
        if self.n_nxn > PEND_SLOTS_U32 {
            self.n_spilled += 1;
        } else {
            self.max_pend_depth = self.max_pend_depth.max(self.n_nxn);
        }
        let secondary = self.walk.secondary(direction, energy, u32::MAX);
        self.queue.push((secondary, true));
    }

    /// One pass of the kernel's loop. A collision gives the energy it came in
    /// with and its reaction, for the trace.
    fn step(&mut self, tally_acc: &mut [u64]) -> Option<(f64, i32)> {
        let cell = self.find_cell();
        let window = self.ww_due.take();
        let Some(cell) = cell else {
            self.lost = Some(LostParticleRecord {
                position: self.walk.position,
                direction: self.walk.direction,
                energy: self.walk.energy,
                last_cell_index: self.last_cell,
            });
            self.walk.alive = false;
            return None;
        };
        if let Some(check) = window {
            self.apply_window(check, cell);
            if !self.walk.alive {
                return None;
            }
        }
        self.last_cell = Some(cell);

        let run = self.run;
        let material = run.inputs.geometry.cell_to_material[cell] as usize;
        let xs = CrossSections::at(run.inputs, material, &mut self.walk);

        // Fly to the first of a collision, a surface and a window's stop.
        let to_collision = -self.walk.draw().ln() / xs.total;
        let (to_surface, surface) = self.nearest_surface(cell);
        let mut collides = to_collision < to_surface;
        let mut distance = if collides { to_collision } else { to_surface };
        let window_stop = self.window_stop(distance, to_surface, xs.total);
        if let Some((d, check)) = window_stop {
            distance = d;
            collides = false;
            self.ww_due = Some(check);
        }

        run.scores
            .track_length(cell, &xs.scored(), &self.walk, distance, tally_acc);
        self.walk.advance(distance);
        self.walk.on_surface = u32::MAX;

        if collides {
            let energy_in = self.walk.energy;
            run.scores
                .collision(cell, &xs.scored(), &self.walk, tally_acc);
            let reaction = self.collide(&xs);
            return Some((energy_in, reaction));
        }
        if window_stop.is_none() {
            run.scores.surface_crossing(
                &run.inputs.geometry,
                surface,
                xs.log_e,
                &self.walk,
                tally_acc,
            );
            self.cross(surface);
        }
        None
    }

    /// The cell the particle is in. One that has been in none yet is looked for
    /// a birth step along its flight first.
    fn find_cell(&self) -> Option<usize> {
        let geometry = &self.run.inputs.geometry;
        let at = |[x, y, z]: [f64; 3]| {
            let cell = bvh_find_cell_at_point(
                x,
                y,
                z,
                self.run.bvh_aabbs,
                self.run.bvh_meta,
                self.run.bvh_prims,
                self.run.bvh_unb,
                &geometry.cell_aabbs,
                &geometry.region_program,
                &geometry.surface_types,
                &geometry.surface_params,
            );
            (cell != CELL_NOT_FOUND).then_some(cell as usize)
        };
        let Walk {
            position,
            direction,
            ..
        } = self.walk;
        let born = self.last_cell.is_none().then(|| {
            let s = birth_step(position, direction);
            at([0, 1, 2].map(|k| position[k] + s * direction[k]))
        });
        born.flatten().or_else(|| at(position))
    }

    /// Split or roulette the particle by its weight window. The queue has no
    /// bound, so a copy is never kept with its parent as the kernel does when
    /// the device bank has no room; the two agree on runs whose copies fit.
    fn apply_window(&mut self, check: WindowCheck, cell: usize) {
        let vr = self.run.vr;
        if vr.params[VR_WW_ON] == 0.0 {
            return;
        }
        let inputs = self.run.inputs;
        let material = inputs.geometry.cell_to_material[cell] as usize;
        let split = !cross_sections::is_void(inputs, material);
        let check = match check {
            WindowCheck::Collision => check,
            WindowCheck::Stop { bin, .. } => WindowCheck::Stop { bin, split },
            WindowCheck::Surface { .. } => WindowCheck::Surface { split },
        };
        let walk = &mut self.walk;
        match window_action(
            &vr.params,
            check,
            walk.position,
            walk.direction,
            walk.energy,
            walk.weight,
            self.ww_splits,
        ) {
            WindowAction::Leave => {}
            WindowAction::Roulette(survive) => {
                let xi = walk.draw();
                walk.weight = weight_cutoff_roulette_cpu(walk.weight, survive, xi);
                if walk.weight == 0.0 {
                    walk.alive = false;
                    self.ww_splits = self.ww_splits.saturating_sub(1);
                }
            }
            WindowAction::Split(n) => {
                walk.weight /= n as f64;
                self.ww_splits += n - 1;
                for _ in 1..n {
                    let copy = walk.secondary(walk.direction, walk.energy, walk.on_surface);
                    self.queue.push((copy, false));
                }
            }
        }
    }

    /// How far the nearest of the cell's surfaces is, and which it is.
    fn nearest_surface(&self, cell: usize) -> (f64, usize) {
        let geometry = &self.run.inputs.geometry;
        let ([x, y, z], [u, v, w]) = (self.walk.position, self.walk.direction);
        let mut nearest = (1e30_f64, 0);
        for &s in cell_surfaces(self.run.cell_surfaces, geometry.n_cells(), cell) {
            let hit = surface_distance_cpu(
                &geometry.surface_types,
                &geometry.surface_params,
                s,
                self.walk.on_surface == s,
                x,
                y,
                z,
                u,
                v,
                w,
            );
            if hit < nearest.0 {
                nearest = (hit, s as usize);
            }
        }
        nearest
    }

    /// Where the weight windows stop a flight of `distance`, if they do.
    fn window_stop(
        &self,
        distance: f64,
        to_surface: f64,
        sigma_t: f64,
    ) -> Option<(f64, WindowCheck)> {
        let vr = self.run.vr;
        if vr.params[VR_WW_ON] == 0.0 {
            return None;
        }
        let (d, bin) = next_window_stop(
            &vr.params,
            self.walk.position,
            self.walk.direction,
            self.walk.energy,
            self.walk.weight,
            distance,
            sigma_t > 0.0,
        )?;
        // Whether it may split follows from the cell the next step finds.
        (d < to_surface - REGION_CROSS_EPS).then_some((d, WindowCheck::Stop { bin, split: true }))
    }

    /// Collide with a nuclide of the material, and give the reaction.
    ///
    /// With survival biasing (implicit capture) and the fission bank on, the
    /// fission sites come first, from the weight before it is discounted and
    /// scaled by the fission probability; then the weight is discounted by the
    /// absorption, fission included, and the survivor always scatters. With the
    /// bank off a fission stays analog beside the scatter.
    fn collide(&mut self, xs: &CrossSections) -> i32 {
        let run = self.run;
        let inputs = run.inputs;
        let struck = struck_nuclide(inputs, xs, &mut self.walk);
        let sigma = struck.sigma;
        let xi_reaction = self.walk.draw();

        let survival = run.vr.survival_enabled();
        let total = sigma.total();
        let scatter = sigma.elastic + sigma.inelastic;
        let mut survives = scatter + sigma.fission;
        let mut denominator = total;
        if survival && run.fission_bank_enabled && scatter > 0.0 {
            if sigma.fission > 0.0 {
                let nu = struck.nu_bar * (sigma.fission / total);
                let n = stochastic_round(nu, self.walk.draw());
                let fission = fission_channel(inputs, xs, &struck, &mut self.walk);
                self.queue_fission(&fission, n);
            }
            denominator = scatter;
            self.walk.weight *= scatter / total;
            survives = scatter;
        } else if survival && survives > 0.0 {
            denominator = survives;
            self.walk.weight *= survives / total;
        }

        let mut reaction = 102;
        if xi_reaction >= survives / denominator {
            self.walk.alive = false;
        } else {
            let xi_angle = self.walk.draw();
            // The cosine to turn by; `None` when the direction is set already.
            let mu = if xi_reaction < sigma.elastic / denominator {
                reaction = 2;
                scatter_elastically(inputs, xs.material, &struck, &mut self.walk, xi_angle)
            } else if xi_reaction < scatter / denominator {
                let (slot, mu) = self.scatter_inelastically(xs, &struck, xi_angle);
                reaction = 51 + slot as i32;
                Some(mu)
            } else {
                reaction = 18;
                self.fission(xs, &struck);
                Some(1.0 - 2.0 * xi_angle)
            };
            // Drawn even when unused, as the production CPU does.
            let xi_azimuth = self.walk.draw();
            if let Some(mu) = mu {
                self.walk.direction = deflect(self.walk.direction, mu, xi_azimuth);
            }
        }

        let walk = &mut self.walk;
        if survival && walk.alive && walk.weight < run.vr.weight_cutoff() {
            let xi = walk.draw();
            walk.weight = weight_cutoff_roulette_cpu(walk.weight, run.vr.weight_survive(), xi);
            walk.alive = walk.weight != 0.0;
        }
        if walk.alive {
            self.ww_due = Some(WindowCheck::Collision);
        }
        reaction
    }

    /// Leave through a vacuum surface, or step a hair past a transmitting one so
    /// the next cell found is the one being entered.
    fn cross(&mut self, surface: usize) {
        if self.run.inputs.geometry.surface_boundaries[surface] == BOUNDARY_VACUUM {
            self.walk.alive = false;
        } else {
            self.walk.advance(REGION_CROSS_EPS);
            self.walk.on_surface = surface as u32;
            self.ww_due = Some(WindowCheck::Surface { split: true });
        }
    }

    /// Turn the particle into the neutrons of a fission: one goes on as the
    /// particle, and the rest are queued with its weight. Without the bank the
    /// one carries the weight of all, up to [`FISSION_WEIGHT_CAP`].
    fn fission(&mut self, xs: &CrossSections, struck: &cross_sections::Struck) {
        let inputs = self.run.inputs;
        let fission = fission_channel(inputs, xs, struck, &mut self.walk);
        self.walk.energy = fission.energy(inputs, &mut self.walk.state);
        if self.run.fission_bank_enabled {
            let n = stochastic_round(struck.nu_bar, self.walk.draw());
            self.walk.alive = n > 0;
            self.queue_fission(&fission, n.saturating_sub(1));
        } else {
            self.walk.weight *= struck.nu_bar;
            self.walk.alive = self.walk.weight <= FISSION_WEIGHT_CAP;
        }
    }
}
