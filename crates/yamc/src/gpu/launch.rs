//! The GPU launch paths: which kernels a model's sources need, and the loop
//! that launches them until the run's stop conditions are met.
//!
//! A run is a sequence of chunks of source particles. Each chunk's launches
//! fold into the run's [`TallyAccumulator`]s as one variance sample per source
//! particle, so the statistics are the CPU's per-history ones and do not
//! depend on how the histories are chunked.
//!
//! - [`run_neutron`]: neutron sources, no photons.
//! - [`run_photon`]: photon sources.
//! - [`run_neutron_photon`]: neutrons whose secondary or decay photons are
//!   transported too, alone or beside photon sources.
//!
//! A chunk in which every history finishes inside its own thread takes the
//! kernel's own per-history sums. Anything else -- fission progeny and
//! overflowed (n,xn) secondaries relaunched from the device bank, photons a
//! neutron made, mesh tallies, histories split by weight windows -- is totalled
//! per source particle on the host first ([`SourceTotals`]).

use std::sync::Arc;
use std::time::{Duration, Instant};

use yamc_gpu::common::launch::LaunchResult;
use yamc_gpu::common::lost_particles::{LostParticleResult, LOST_RECORD_CAPACITY};
use yamc_gpu::common::particle_bank::{BANK_F64_STRIDE, BANK_U32_STRIDE, PTYPE_NEUTRON};
use yamc_gpu::common::tallies::TallyVarianceMode;
use yamc_gpu::neutron::fission_bank_inputs::FissionBankInputs;
use yamc_gpu::neutron::transport::{
    run_multi_cell_transport, CoupledPhotonInputs, DecayPhotonInputs, MultiCellResult,
};
use yamc_gpu::neutron::transport_inputs::TransportInputs;
use yamc_gpu::neutron::variance_reduction::VarianceReductionInputs;
use yamc_gpu::photon::from_bank::drain_bank_to_photon_source;
use yamc_gpu::photon::transport::run_multi_cell_photon_transport;
use yamc_gpu::photon::transport_inputs::{PhotonSource, PhotonTransportInputs};
use yamc_gpu::GpuContext;
use yamc_particle::particle::ParticleType;
use yamc_tallies::tally::Tally;

use super::accumulate::{convergence_met, SourceTotals, TallyAccumulator};
use super::dispatch::GpuRunResult;
use super::error::GpuDispatchError;
use super::photon_production::{build_coupled_photon_inputs, build_decay_photon_inputs};
use super::tallies::{
    classify_coupled_tallies, csg_geometry, kernel_entries, validate_tallies, PassTallies,
    ReactionScores, ValidatedTally,
};
use super::translate::{sample_initial_particles_for_chunk, translate_for_gpu};
use super::translate_photon::{sample_photon_source, translate_photon_for_gpu};
use super::variance_reduction::{photon_vr_inputs, vr_inputs, windowed};
use crate::model::{Model, TransportSettings};
use crate::mpi_context::MpiContext;
use crate::util::lost_particle::LostParticle;

/// Device-bank slots per launched neutron where the bank takes fission progeny
/// or secondary photons.
///
/// One fission banks at most `ceil(nu_bar) - 1 <= 4` progeny, and a history
/// banks at most one photon per real collision, of which a 14 MeV history in
/// iron makes a handful. An overflow is an error, never a silent drop.
const BANK_SLOTS_PER_NEUTRON: usize = 8;

/// Device-bank slots per source neutron where the bank only takes (n,xn)
/// secondaries that overflow a thread's in-thread pending stack.
///
/// The measured need is small but not zero: `nxn_spill_depth_is_sufficient`
/// (`crates/yamc/tests/matched_stream_diff.rs`) runs the CPU twin over Be9 at 8
/// and 2 mean free paths, Pb208 with (n,2n) and (n,3n) open, Fe56 and W184 at
/// 14 MeV, prints each fixture's spill rate and depth histogram, and asserts
/// only that the rate stays below one history in a thousand. `gpu_nxn_spill`
/// exercises a fixture that does spill (thick Be9 at 19.9 MeV, about one
/// history in 4000).
const SPILL_SLOTS_PER_SOURCE: usize = 1;

/// The same under weight windows, whose split copies make (n,xn) secondaries
/// of their own, so a history of many copies may spill more of them.
const SPILL_SLOTS_PER_SOURCE_WINDOWED: usize = 16;

/// Generations of banked neutrons a chunk may run. A sub-critical
/// fixed-source fission chain shrinks by ~k_eff each generation, so a few dozen
/// empty the bank for the most reactive spheres in scope (Pu239 / U235 at
/// 14 MeV). A chain still going after this many is an error, not a truncation.
const MAX_BANK_GENERATIONS: usize = 50;

/// Size of the one-shot particle sample the neutron translation takes. Every
/// chunk samples its own source particles over it, so it never affects results.
const INITIAL_TRANSLATE_SAMPLE: usize = 1;

/// The most histories one launch takes: its seed band and its sampled source
/// particles, so it is part of the RNG key and fixed.
const MAX_LAUNCH_HISTORIES: usize = 100_000;

/// Words of per-history tally state one launch may hold: 512 MB of `u64`, which
/// also keeps every index into them inside `u32`.
const LAUNCH_TALLY_WORDS: usize = 64 * 1024 * 1024;

/// Route `model` to the kernels its sources and settings need.
pub(super) fn run(
    model: &mut Model,
    device: Option<&str>,
    settings: &TransportSettings,
) -> Result<GpuRunResult, GpuDispatchError> {
    let emits = |p| model.sources.iter().any(|s| s.emits(p));
    let (neutrons, photons) = (emits(ParticleType::Neutron), emits(ParticleType::Photon));
    if photons && !neutrons {
        return run_photon(model, device, settings);
    }
    // A photon source beside a neutron source, or a neutron source whose
    // secondary photons are asked for. N1S (`use_decay_photons`) routes here
    // whatever `transport_secondary_photons` says, so it never falls through
    // to the neutron-only path, which would silently drop every decay photon.
    if photons || model.transport_secondary_photons || model.use_decay_photons {
        return run_neutron_photon(model, device, settings);
    }
    run_neutron(model, device, settings)
}

// ------------------------------ The launch loop ------------------------------

/// What a run gathers across its launches besides its tallies.
struct Run<'m> {
    model: &'m Model,
    ctx: GpuContext,
    mpi: MpiContext,
    result: GpuRunResult,
}

impl<'m> Run<'m> {
    /// `kind` names a path beyond the plain one in the `verbose.summary` line.
    fn new(model: &'m Model, ctx: GpuContext, kind: &str, n_cells: usize) -> Self {
        if model.verbose.summary {
            println!("GPU{kind}: {}", ctx.adapter_info());
        }
        Run {
            model,
            ctx,
            mpi: MpiContext::init(),
            result: GpuRunResult {
                n_cells,
                ..GpuRunResult::default()
            },
        }
    }

    /// Launch chunks of at most `chunk` source particles until the particle
    /// cap, the time budget or the convergence targets stop the run, then
    /// write `tallies` back. `launch` runs one chunk to the end of its last
    /// descendant and folds it into `tallies`; the stop conditions are only
    /// checked between chunks, so no source particle is left half counted.
    fn drive<'a, const N: usize>(
        mut self,
        settings: &TransportSettings,
        kind: &str,
        chunk: usize,
        mut tallies: [TallyAccumulator<'a>; N],
        mut launch: impl FnMut(
            &mut Self,
            &mut [TallyAccumulator<'a>; N],
            Chunk,
        ) -> Result<(), GpuDispatchError>,
    ) -> Result<GpuRunResult, GpuDispatchError> {
        let mut histories = 0;
        let mut schedule = LaunchSchedule::new(
            settings,
            chunk,
            self.mpi.rank() as usize,
            self.mpi.size() as usize,
        );
        let report = self.mpi.is_root() && self.model.verbose.summary;
        while let Some(next) = schedule.next() {
            launch(&mut self, &mut tallies, next)?;
            histories += next.sources as u64;
            // One line per launch rather than a total: a launch that grows past
            // the driver's watchdog looks like a fast run in any aggregate.
            if report {
                println!(
                    "GPU {kind} launch {}: {} histories in {:.3} s",
                    next.index,
                    next.sources,
                    schedule.launch_elapsed().as_secs_f64()
                );
            }
            if schedule.hit_time_budget() {
                break;
            }
            if convergence_met(&tallies, self.model, &self.mpi) {
                if report {
                    println!(
                        "Convergence targets satisfied after {histories} particles; \
                         stopping early."
                    );
                }
                break;
            }
        }
        self.result.n_particles = histories as usize;
        for tally in &tallies {
            self.result.n_particles = tally.finalize(histories, &self.mpi) as usize;
        }
        Ok(self.result)
    }

    /// Take one neutron launch's losses and spills into the run, failing on a
    /// lost-particle count past the cap or a truncated history.
    fn keep_neutrons(&mut self, launch: &MultiCellResult) -> Result<(), GpuDispatchError> {
        self.record_lost(&launch.lost, ParticleType::Neutron)?;
        self.result.n_spilled_secondaries += launch.n_spilled_secondaries;
        fail_if_truncated(&launch.alive, self.model.gpu_max_steps_per_particle)
    }

    /// [`Self::keep_neutrons`] for a photon launch.
    fn keep_photons(&mut self, launch: &LaunchResult) -> Result<(), GpuDispatchError> {
        self.record_lost(&launch.lost, ParticleType::Photon)?;
        fail_if_truncated(&launch.alive, self.model.gpu_max_steps_per_particle)
    }

    /// Keep the diagnostics of a launch of SOURCE particles; relaunched
    /// descendants have none.
    fn keep_histories(&mut self, alive: &[u32], n_steps: &[u32], final_energies: &[f64]) {
        self.result.alive.extend_from_slice(alive);
        self.result.n_steps.extend_from_slice(n_steps);
        self.result.final_energies.extend_from_slice(final_energies);
    }

    /// Fold one launch's lost particles in. The kernels count every history
    /// that ended in no cell and keep diagnostics for the first
    /// [`LOST_RECORD_CAPACITY`] of them; those become the same `LostParticle`
    /// values, and print the same diagnostic, as on the CPU.
    ///
    /// The CPU aborts at the particle that crosses `max_lost_particles`; the
    /// GPU can only check between launches, so it may report a count past it.
    fn record_lost(
        &mut self,
        lost: &LostParticleResult,
        particle_type: ParticleType,
    ) -> Result<(), GpuDispatchError> {
        if lost.count == 0 {
            return Ok(());
        }
        self.result.lost_count += lost.count;
        let kept = &mut self.result.lost;
        let cells = &csg_geometry(self.model).cells;
        for r in lost
            .records
            .iter()
            .take(LOST_RECORD_CAPACITY.saturating_sub(kept.len()))
        {
            let cell = r.last_cell_index.and_then(|i| cells.get(i));
            let record = LostParticle {
                particle_type,
                position: r.position,
                direction: r.direction,
                energy: r.energy,
                last_cell_index: r.last_cell_index,
                last_cell_id: cell.and_then(|c| c.cell_id),
                last_cell_name: cell.and_then(|c| c.name.clone()),
                // The loss is detected at the next cell-find rather than at the
                // crossing, so the crossed surface is not known.
                surface_id: None,
                history: None,
            };
            if kept.is_empty() {
                yamc_nuclide::output::warn(record.diagnostic());
            }
            kept.push(record);
        }
        if self.result.lost_count > self.model.max_lost_particles as u64 {
            return Err(GpuDispatchError::MaxLostParticlesExceeded {
                count: self.result.lost_count,
                max: self.model.max_lost_particles,
                records: self.result.lost.clone(),
            });
        }
        Ok(())
    }
}

/// Fail the run when a launch truncated histories at the
/// `gpu_max_steps_per_particle` cap. A particle still `alive` at loop exit hit
/// the cap before it leaked or was absorbed, so its remaining track length
/// was never scored and every tally it touched is under-counted relative to
/// the CPU, which runs every history to completion and ignores the cap.
///
/// Checked after every launch rather than once at the end, so a run that
/// truncates fails at its first chunk instead of after the whole budget.
/// A truncated flux is not a valid answer to the question asked, so it is an
/// error at every verbosity. The default
/// cap is high enough that this does not fire for normal physics; when it
/// does, the remedy is a higher cap or the CPU.
fn fail_if_truncated(alive: &[u32], max_steps: u32) -> Result<(), GpuDispatchError> {
    let truncated = alive.iter().filter(|&&a| a == 1).count();
    if truncated > 0 {
        return Err(GpuDispatchError::HistoriesTruncated {
            truncated,
            launched: alive.len(),
            max_steps,
        });
    }
    Ok(())
}

/// How many histories one launch takes when each needs `words_per_history` of
/// the launch's tally memory. It depends on the tallies alone, never on
/// `total_particles`, which keeps that out of the RNG key.
///
/// It is not bounded by how long the launch runs. One dispatch of long
/// histories can run past the driver's watchdog (10 s for amdgpu on the
/// development APU; a 35 cm H2 sphere at 14 MeV does, at 80,000 histories), so
/// each launch is dispatched in slices sized to their measured run time
/// (`yamc_gpu::common::dispatch_slices`), which leaves the result unchanged, and
/// the chunk only answers to memory. Capping the chunk at a worst-case step
/// budget instead, `1e8 / gpu_max_steps_per_particle` histories or 1,000 at the
/// default cap, would cost most of the GPU's throughput on every model (an iron
/// sphere runs at 6,100 particles/s with it against 123,000 at 50,000).
///
/// `YAMC_GPU_LAUNCH_CHUNK` sets it, within the memory, for tuning and for exercising the
/// multi-chunk path in tests.
fn launch_chunk_size(words_per_history: usize) -> usize {
    let most = LAUNCH_TALLY_WORDS
        .checked_div(words_per_history)
        .map_or(usize::MAX, |n| n.max(1));
    std::env::var("YAMC_GPU_LAUNCH_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(MAX_LAUNCH_HISTORIES, |chunk| chunk.max(1))
        .min(most)
}

/// One step of the launch loop: `sources` source particles, the `index`th
/// chunk of the whole run across every MPI rank.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Chunk {
    index: usize,
    sources: usize,
}

/// Hands out the chunks of a run and holds its particle cap and time budget.
///
/// The GPU can only stop between launches, so a `max_runtime` overshoot of up
/// to one chunk is expected.
struct LaunchSchedule {
    cap: Option<usize>,
    budget_secs: Option<f64>,
    chunk: usize,
    next_index: usize,
    /// Ranks sharing the run: rank `r` takes chunks `r, r + size, ...`.
    ///
    /// Splitting the run BY CHUNK is what keeps it MPI-stable: a chunk's index
    /// is its seed band, so the ranks replay exactly the serial run's chunks
    /// between them. Splitting a chunk would change its RNG key.
    stride: usize,
    start: Instant,
    launch_start: Instant,
}

impl LaunchSchedule {
    fn new(settings: &TransportSettings, chunk: usize, rank: usize, size: usize) -> Self {
        let stride = size.max(1);
        LaunchSchedule {
            cap: settings.total_particles,
            budget_secs: settings.max_runtime,
            chunk: chunk.max(1),
            next_index: rank.min(stride - 1),
            stride,
            start: Instant::now(),
            launch_start: Instant::now(),
        }
    }

    /// The next chunk, or `None` once the particle cap is reached.
    fn next(&mut self) -> Option<Chunk> {
        let index = self.next_index;
        let sources = match self.cap {
            Some(total) => self.chunk.min(total.saturating_sub(index * self.chunk)),
            None => self.chunk,
        };
        if sources == 0 {
            return None;
        }
        self.next_index += self.stride;
        self.launch_start = Instant::now();
        Some(Chunk { index, sources })
    }

    /// Wall time since [`Self::next`] handed out its last chunk.
    fn launch_elapsed(&self) -> Duration {
        self.launch_start.elapsed()
    }

    fn hit_time_budget(&self) -> bool {
        self.budget_secs
            .is_some_and(|b| self.start.elapsed().as_secs_f64() >= b)
    }
}

// ------------------------------ The two passes ------------------------------

/// Which photons the neutron kernel makes.
enum PhotonYield<'a> {
    None,
    /// Prompt photons, one product sampled per collision.
    Prompt,
    /// N1S: the photons its products' decays emit, instead of the prompt ones.
    Decay(
        &'a [Vec<yamc_physics::photon::decay_photon_production::DecayPhotonNuclideData>],
        &'a yamc_nuclide::nuclide_registry::NuclideRegistry,
    ),
}

/// Neutrons to launch, one entry each (three for positions and directions).
#[derive(Debug, Default, PartialEq)]
struct Neutrons {
    seeds: Vec<u32>,
    energies: Vec<f64>,
    positions: Vec<f64>,
    directions: Vec<f64>,
    weights: Vec<f64>,
}

/// The neutron kernel with everything it reads but its variance mode.
struct NeutronPass<'a> {
    inputs: TransportInputs,
    tallies: PassTallies,
    reactions: ReactionScores<'a>,
    vr: VarianceReductionInputs,
    prompt: CoupledPhotonInputs,
    decay: DecayPhotonInputs,
    fission_bank: FissionBankInputs,
    /// Whether the bank it leaves holds photons.
    makes_photons: bool,
    /// The most neutrons a relaunch from the bank takes.
    chunk: usize,
}

impl<'a> NeutronPass<'a> {
    fn new(
        model: &Model,
        inputs: TransportInputs,
        validated: &'a [ValidatedTally<'a>],
        windowed: bool,
        photons: PhotonYield<'_>,
    ) -> Result<Self, GpuDispatchError> {
        let geometry = csg_geometry(model);
        // One more than the geometry's materials when it has a void cell, whose
        // synthetic slot every per-material table needs a row for.
        let n_slots = inputs.target_mass_per_material.len();
        let grid = &inputs.log_energy_grid;
        let reactions = ReactionScores::new(geometry, validated, grid, n_slots)?;
        let tallies = PassTallies::new(
            validated,
            geometry,
            inputs.geometry.n_cells(),
            Some(&reactions),
            windowed,
        )?;
        let makes_photons = !matches!(photons, PhotonYield::None);
        // A gate that is off leaves the transport what it is without it.
        let mut prompt = CoupledPhotonInputs::coupled_off(n_slots, grid.len());
        let mut decay = DecayPhotonInputs::decay_off(n_slots, grid.len());
        match photons {
            PhotonYield::None => {}
            PhotonYield::Prompt => prompt = build_coupled_photon_inputs(geometry, grid, n_slots)?,
            PhotonYield::Decay(data, registry) => {
                decay = build_decay_photon_inputs(geometry, data, registry, grid, n_slots)?
            }
        }
        Ok(NeutronPass {
            tallies,
            reactions,
            vr: vr_inputs(model),
            prompt,
            decay,
            fission_bank: FissionBankInputs::off(),
            makes_photons,
            chunk: 0,
            inputs,
        })
    }

    fn set_source(&mut self, neutrons: Neutrons) {
        self.inputs.seeds = neutrons.seeds;
        self.inputs.energies = neutrons.energies;
        self.inputs.positions = neutrons.positions;
        self.inputs.directions = neutrons.directions;
        self.inputs.weights = neutrons.weights;
    }

    /// Launch the neutrons set by [`Self::set_source`], with `slots` places in
    /// the device bank for each.
    fn launch(
        &self,
        run: &Run<'_>,
        slots: usize,
        variance: TallyVarianceMode<'_>,
    ) -> Result<MultiCellResult, GpuDispatchError> {
        let capacity = self.inputs.seeds.len().saturating_mul(slots).max(1);
        let out = run_multi_cell_transport(
            &run.ctx,
            &self.inputs,
            &self.tallies.pack,
            &self.reactions.cross_sections,
            &self.vr,
            &self.prompt,
            &self.decay,
            &self.fission_bank,
            capacity,
            run.model.gpu_max_steps_per_particle,
            variance,
        );
        if out.photon_bank.overflow > 0 {
            return Err(GpuDispatchError::BankOverflow {
                overflow: out.photon_bank.overflow,
                count: out.photon_bank.count,
                capacity,
            });
        }
        Ok(out)
    }

    /// Transport every neutron banked by `first`, a launch already in `run` and
    /// `totals`, and by its relaunches, until none is left. Returns the bank of
    /// photons they all made, empty when the kernel makes none.
    ///
    /// Two producers bank neutrons: fission, and an (n,xn) reaction whose
    /// thread already held [`yamc_gpu::neutron::transport::PEND_SLOTS`]
    /// secondaries. Each record carries the index of the SOURCE neutron it
    /// descends from, and every relaunch adds to `totals` under it, so a source
    /// neutron is one variance sample however many launches its cascade took.
    fn drain(
        &mut self,
        run: &mut Run<'_>,
        first: &mut MultiCellResult,
        totals: &mut SourceTotals,
    ) -> Result<Bank, GpuDispatchError> {
        let mut bank = Bank::take(first);
        let mut pending = bank.neutrons();
        let mut generations = 0;
        let mut left_in_generation = pending.len();
        while pending.len() > 0 {
            if generations == MAX_BANK_GENERATIONS {
                return Err(GpuDispatchError::BankNotDrained {
                    pending: pending.len(),
                    generations,
                });
            }
            // Stop at the end of the generation, so the count of them is right.
            let n = left_in_generation.min(self.chunk);
            let (neutrons, source_idx) = pending.take_first(n);
            self.set_source(neutrons);
            let mut out = self.launch(
                run,
                BANK_SLOTS_PER_NEUTRON,
                self.tallies.per_source(totals.sources(), Some(&source_idx)),
            )?;
            run.keep_neutrons(&out)?;
            run.result.n_bank_relaunched += n as u64;
            totals.add(&self.tallies, &out.src_acc);
            let banked = Bank::take(&mut out);
            pending.append(&banked.neutrons());
            if self.makes_photons {
                bank.append(&banked);
            }
            left_in_generation -= n;
            if left_in_generation == 0 {
                generations += 1;
                left_in_generation = pending.len();
            }
        }
        Ok(bank)
    }
}

/// The photon kernel with everything it reads but its source.
struct PhotonPass {
    inputs: PhotonTransportInputs,
    tallies: PassTallies,
    vr: VarianceReductionInputs,
}

impl PhotonPass {
    fn new(
        model: &Model,
        inputs: PhotonTransportInputs,
        validated: &[ValidatedTally<'_>],
        windowed: bool,
    ) -> Result<Self, GpuDispatchError> {
        let vr = photon_vr_inputs(model);
        let mut tallies = PassTallies::new(
            validated,
            csg_geometry(model),
            inputs.geometry.n_cells(),
            None,
            windowed,
        )?;
        // Each split copy of a photon has a step budget of its own, so the
        // kernel's touched-bin list, sized for one history's steps, cannot hold
        // a windowed history's bins.
        tallies.direct |= vr.weight_windows_enabled();
        Ok(PhotonPass {
            inputs,
            tallies,
            vr,
        })
    }

    /// Transport `source` and take its losses into `run`. `banked` photons
    /// came from the neutron kernel.
    fn launch(
        &self,
        run: &mut Run<'_>,
        source: &PhotonSource,
        banked: bool,
        variance: TallyVarianceMode<'_>,
    ) -> Result<LaunchResult, GpuDispatchError> {
        let out = run_multi_cell_photon_transport(
            &run.ctx,
            source,
            &self.inputs,
            &self.tallies.pack,
            run.model.gpu_max_steps_per_particle,
            &self.vr,
            banked,
            variance,
        );
        run.keep_photons(&out)?;
        Ok(out)
    }

    /// Transport the photons in `bank`, at most `chunk` records a launch, each
    /// into the sample of the source neutron it descends from.
    fn drain(
        &self,
        run: &mut Run<'_>,
        bank: &Bank,
        chunk: usize,
        totals: &mut SourceTotals,
    ) -> Result<(), GpuDispatchError> {
        for start in (0..bank.len()).step_by(chunk) {
            let n = chunk.min(bank.len() - start);
            let source = drain_bank_to_photon_source(
                &bank.f64s[start * BANK_F64_STRIDE..],
                &bank.u32s[start * BANK_U32_STRIDE..],
                n,
                Some(&bank.source[start..start + n]),
            );
            if source.seeds.is_empty() {
                continue;
            }
            let variance = self
                .tallies
                .per_source(totals.sources(), Some(&source.source_indices));
            let out = self.launch(run, &source, true, variance)?;
            totals.add(&self.tallies, &out.src_acc);
        }
        Ok(())
    }
}

/// A chunk's source neutrons, drawn from `model`'s sources. `chunk` is the
/// size of a full one, so a history's seed does not depend on how many follow.
fn sample_neutrons(model: &Model, at: Chunk, chunk: usize, seed: u64) -> Neutrons {
    let (seeds, energies, positions, directions) =
        sample_initial_particles_for_chunk(model, at.sources, at.index, chunk, seed);
    Neutrons {
        seeds,
        energies,
        positions,
        directions,
        weights: vec![1.0; at.sources],
    }
}

/// Particles read back from the device bank (`yamc_gpu::common::particle_bank`
/// has the record layout). `source[i]` is the index in the chunk of the source
/// particle record `i` descends from.
#[derive(Default)]
struct Bank {
    f64s: Vec<f64>,
    u32s: Vec<u32>,
    source: Vec<u32>,
}

impl Bank {
    /// The live records of `launch`'s bank, taken out of it.
    fn take(launch: &mut MultiCellResult) -> Self {
        let mut bank = Bank {
            f64s: std::mem::take(&mut launch.photon_bank.bank_f64),
            u32s: std::mem::take(&mut launch.photon_bank.bank_u32),
            source: std::mem::take(&mut launch.bank_source_idx),
        };
        let live = (launch.photon_bank.count as usize)
            .min(bank.f64s.len() / BANK_F64_STRIDE)
            .min(bank.u32s.len() / BANK_U32_STRIDE)
            .min(bank.source.len());
        bank.f64s.truncate(live * BANK_F64_STRIDE);
        bank.u32s.truncate(live * BANK_U32_STRIDE);
        bank.source.truncate(live);
        bank
    }

    fn len(&self) -> usize {
        self.source.len()
    }

    fn append(&mut self, other: &Bank) {
        self.f64s.extend_from_slice(&other.f64s);
        self.u32s.extend_from_slice(&other.u32s);
        self.source.extend_from_slice(&other.source);
    }

    /// The neutron records, in bank order.
    fn neutrons(&self) -> Bank {
        let mut out = Bank::default();
        for (i, &source) in self.source.iter().enumerate() {
            let words = &self.u32s[i * BANK_U32_STRIDE..(i + 1) * BANK_U32_STRIDE];
            if words[0] == PTYPE_NEUTRON {
                out.f64s
                    .extend_from_slice(&self.f64s[i * BANK_F64_STRIDE..(i + 1) * BANK_F64_STRIDE]);
                out.u32s.extend_from_slice(words);
                out.source.push(source);
            }
        }
        out
    }

    /// Take the first `n` records out as neutrons to launch, with the source
    /// index of each. A record is relaunched once, with its banked seed and at
    /// its banked weight, as the CPU does with its own bank.
    fn take_first(&mut self, n: usize) -> (Neutrons, Vec<u32>) {
        let mut out = Neutrons::default();
        for r in self
            .f64s
            .drain(..n * BANK_F64_STRIDE)
            .as_slice()
            .chunks(BANK_F64_STRIDE)
        {
            out.energies.push(r[0]);
            out.positions.extend_from_slice(&r[1..4]);
            out.directions.extend_from_slice(&r[4..7]);
            out.weights.push(r[7]);
        }
        out.seeds = self
            .u32s
            .drain(..n * BANK_U32_STRIDE)
            .skip(2)
            .step_by(BANK_U32_STRIDE)
            .collect();
        (out, self.source.drain(..n).collect())
    }
}

// ------------------------------ The three paths ------------------------------

/// Neutron sources, no photons.
fn run_neutron(
    model: &Model,
    device: Option<&str>,
    settings: &TransportSettings,
) -> Result<GpuRunResult, GpuDispatchError> {
    let validated = validate_tallies(&model.tallies, ParticleType::Neutron)?;
    let inputs = translate_for_gpu(model, INITIAL_TRANSLATE_SAMPLE, settings.seed)?;
    let fissile = model.gpu_fission_bank && inputs.xs_fission_per_material.iter().any(|&x| x > 0.0);
    let windows = windowed(model, Some(ParticleType::Neutron));
    let mut pass = NeutronPass::new(model, inputs, &validated, windows, PhotonYield::None)?;
    // Banked fission progeny finish in later launches, a mesh tally scores each
    // voxel crossing straight into the source's row, and a history split by
    // weight windows spills often: all are totalled per source neutron.
    // Otherwise the kernel's own per-history sums do, or nothing at all when
    // there are no tallies.
    let per_source = fissile || (!validated.is_empty() && (pass.tallies.direct || windows));
    let bins = pass.tallies.bins();
    let max_steps = model.gpu_max_steps_per_particle;
    let (kind, slots, words) = if fissile {
        pass.fission_bank = FissionBankInputs::on();
        ("neutron fissile", BANK_SLOTS_PER_NEUTRON, bins)
    } else {
        let slots = if windows {
            SPILL_SLOTS_PER_SOURCE_WINDOWED
        } else {
            SPILL_SLOTS_PER_SOURCE
        };
        let words = pass.tallies.words_per_history(per_source, max_steps);
        ("neutron", slots, words)
    };
    let chunk = launch_chunk_size(words);
    pass.chunk = chunk;

    let ctx = GpuContext::with_device(device)?;
    ctx.check_neutron_driver()?;
    let run = Run::new(model, ctx, "", pass.inputs.geometry.n_cells());
    let tallies = [TallyAccumulator::new(&validated)];
    run.drive(settings, kind, chunk, tallies, |run, [tallies], at| {
        pass.set_source(sample_neutrons(model, at, chunk, settings.seed));
        let mut out = pass.launch(
            run,
            slots,
            if per_source {
                pass.tallies.per_source(at.sources, None)
            } else if validated.is_empty() {
                TallyVarianceMode::PerStep
            } else {
                TallyVarianceMode::PerHistory
            },
        )?;
        // A history that spilled to the bank finishes in a later launch, which
        // `PerHistory` would count as a second sample: the mean would stay
        // right and the standard deviation would not. Redo the launch per
        // source neutron. It is a pure function of its seeds, so the redo
        // reproduces it and the first attempt is dropped. Fewer than one
        // history in a thousand spills (`nxn_spill_depth_is_sufficient`).
        let redo = !per_source && !validated.is_empty() && out.photon_bank.count > 0;
        if redo {
            out = pass.launch(run, slots, pass.tallies.per_source(at.sources, None))?;
        }
        run.keep_neutrons(&out)?;
        run.keep_histories(&out.alive, &out.n_steps, &out.final_energies);
        if per_source || redo {
            let mut totals = SourceTotals::new(&pass.tallies, at.sources);
            totals.add(&pass.tallies, &out.src_acc);
            pass.drain(run, &mut out, &mut totals)?;
            tallies.add_sources(&[(&totals, 0)]);
        } else {
            tallies.add_histories(&out.tally_outputs, &out.tally_sum_sq, &out.hist_tally_total);
        }
        Ok(())
    })
}

/// Photon sources. A source photon's whole cascade runs in its own thread, so
/// nothing is relaunched.
fn run_photon(
    model: &Model,
    device: Option<&str>,
    settings: &TransportSettings,
) -> Result<GpuRunResult, GpuDispatchError> {
    let validated = validate_tallies(&model.tallies, ParticleType::Photon)?;
    let inputs = translate_photon_for_gpu(model)?;
    let n_cells = inputs.geometry.n_cells();
    let windows = windowed(model, Some(ParticleType::Photon));
    let pass = PhotonPass::new(model, inputs, &validated, windows)?;
    let per_source = !validated.is_empty() && pass.tallies.direct;
    let chunk = launch_chunk_size(
        pass.tallies
            .words_per_history(per_source, model.gpu_max_steps_per_particle),
    );

    let run = Run::new(model, GpuContext::with_device(device)?, "", n_cells);
    let tallies = [TallyAccumulator::new(&validated)];
    run.drive(settings, "photon", chunk, tallies, |run, [tallies], at| {
        let variance = if per_source {
            pass.tallies.per_source(at.sources, None)
        } else if validated.is_empty() {
            TallyVarianceMode::PerStep
        } else {
            TallyVarianceMode::PerHistory
        };
        let source = sample_photon_source(model, at.sources, at.index, chunk, settings.seed);
        let out = pass.launch(run, &source, false, variance)?;
        run.keep_histories(&out.alive, &out.n_steps, &out.final_energies);
        if per_source {
            let mut totals = SourceTotals::new(&pass.tallies, at.sources);
            totals.add(&pass.tallies, &out.src_acc);
            tallies.add_sources(&[(&totals, 0)]);
        } else {
            tallies.add_histories(&out.tally_outputs, &out.tally_sum_sq, &out.hist_tally_total);
        }
        Ok(())
    })
}

/// The sources of a run that mixes neutron and photon ones, split by species.
struct MixedSources {
    neutron: Model,
    photon: Model,
    /// The neutron sources' share of the total strength.
    neutron_share: f64,
}

impl MixedSources {
    /// `None` when `model` has no photon source.
    fn of(model: &Model) -> Result<Option<Self>, GpuDispatchError> {
        let only = |p: ParticleType| {
            let mut m = model.clone();
            m.sources.retain(|s| s.emits(p));
            let strength: f64 = m.sources.iter().map(|s| s.strength()).sum();
            (m, strength)
        };
        let (photon, photon_strength) = only(ParticleType::Photon);
        if photon.sources.is_empty() {
            return Ok(None);
        }
        if model.use_decay_photons {
            return Err(GpuDispatchError::MixedSourceWithSecondariesUnsupported);
        }
        let (neutron, neutron_strength) = only(ParticleType::Neutron);
        let total = neutron_strength + photon_strength;
        if total <= 0.0 {
            return Err(super::error::GpuTranslateError::NoParticles.into());
        }
        Ok(Some(MixedSources {
            neutron,
            photon,
            neutron_share: neutron_strength / total,
        }))
    }

    /// How many of `n` source particles are neutrons.
    fn neutrons(&self, n: usize) -> usize {
        (((n as f64) * self.neutron_share).round() as usize).min(n)
    }
}

/// Neutron sources whose secondary photons (or, for N1S, decay photons) are
/// transported too, with any photon sources beside them.
///
/// The neutron kernel banks the photons it makes and the photon kernel
/// transports them. Every source particle, neutron or photon, is one variance
/// sample: a chunk's first samples are its source neutrons, whose photons
/// inherit their index through the bank, and the rest its source photons. A
/// tally filtered to one species folds from that species' pass; an unfiltered
/// one is the SUM of a source's two passes, added before squaring, so that
/// what they share is kept.
///
/// A mixed source's chunk is split between the species in proportion to
/// source strength, where the CPU draws each history's source at random; both
/// tally per source particle.
fn run_neutron_photon(
    model: &mut Model,
    device: Option<&str>,
    settings: &TransportSettings,
) -> Result<GpuRunResult, GpuDispatchError> {
    let mixed = MixedSources::of(model)?;
    let (neutron_only, photon_only, both) = classify_coupled_tallies(&model.tallies)?;
    let join = |own: &[Arc<Tally>]| -> Vec<Arc<Tally>> { [own, &both[..]].concat() };
    // Where a pass's own entries end and the shared ones begin.
    let own_entries = |own: &[Arc<Tally>]| own.iter().map(|t| kernel_entries(t)).sum::<usize>();
    let (n_own, p_own) = (own_entries(&neutron_only), own_entries(&photon_only));
    let (neutron_tallies, photon_tallies) = (join(&neutron_only), join(&photon_only));
    let validated_n = validate_tallies(&neutron_tallies, ParticleType::Neutron)?;
    let validated_p = validate_tallies(&photon_tallies, ParticleType::Photon)?;

    // Before anything borrows the model: this replaces its materials.
    let decay = if model.use_decay_photons {
        Some(
            model
                .prepare_decay_photon_data_for_gpu()
                .map_err(GpuDispatchError::PhotonDataPrep)?,
        )
    } else {
        None
    };
    let model = &*model;
    let (neutron_model, photon_model) = mixed
        .as_ref()
        .map_or((model, model), |m| (&m.neutron, &m.photon));
    // Perturbed, so the two species' samplers draw from separate streams.
    let photon_seed = settings.seed ^ 0x5DEE_CE66_D1F5_3A1B;

    let windows = windowed(model, None);
    let mut neutrons = NeutronPass::new(
        model,
        translate_for_gpu(neutron_model, INITIAL_TRANSLATE_SAMPLE, settings.seed)?,
        &validated_n,
        windows,
        decay
            .as_ref()
            .map_or(PhotonYield::Prompt, |(data, registry)| {
                PhotonYield::Decay(data, registry)
            }),
    )?;
    let photons = PhotonPass::new(
        model,
        translate_photon_for_gpu(photon_model)?,
        &validated_p,
        windows,
    )?;

    let chunk = launch_chunk_size(neutrons.tallies.bins().max(photons.tallies.bins()));
    // A full mixed chunk holds some of each species.
    let (chunk, chunk_n) = match &mixed {
        Some(m) => (
            chunk.max(2),
            m.neutrons(chunk.max(2)).clamp(1, chunk.max(2) - 1),
        ),
        None => (chunk, chunk),
    };
    neutrons.chunk = chunk;

    let (label, kind) = if mixed.is_some() {
        (" (mixed neutron+photon source)", "mixed")
    } else {
        (" (coupled n->photon)", "coupled")
    };
    let ctx = GpuContext::with_device(device)?;
    ctx.check_neutron_driver()?;
    let run = Run::new(model, ctx, label, neutrons.inputs.geometry.n_cells());
    let tallies = [
        TallyAccumulator::new(&validated_n[..n_own]),
        TallyAccumulator::new(&validated_p[..p_own]),
        TallyAccumulator::new(&validated_n[n_own..]),
    ];
    run.drive(settings, kind, chunk, tallies, |run, tallies, at| {
        let n = match &mixed {
            Some(_) if at.sources == chunk => chunk_n,
            Some(m) => m.neutrons(at.sources),
            None => at.sources,
        };
        let mut neutron_totals = SourceTotals::new(&neutrons.tallies, at.sources);
        let mut photon_totals = SourceTotals::new(&photons.tallies, at.sources);
        if n > 0 {
            let source = Chunk { sources: n, ..at };
            neutrons.set_source(sample_neutrons(
                neutron_model,
                source,
                chunk_n,
                settings.seed,
            ));
            let mut out = neutrons.launch(
                run,
                BANK_SLOTS_PER_NEUTRON,
                neutrons.tallies.per_source(at.sources, None),
            )?;
            run.keep_neutrons(&out)?;
            run.keep_histories(&out.alive, &out.n_steps, &out.final_energies);
            neutron_totals.add(&neutrons.tallies, &out.src_acc);
            let bank = neutrons.drain(run, &mut out, &mut neutron_totals)?;
            photons.drain(run, &bank, chunk, &mut photon_totals)?;
        }
        if n < at.sources {
            let mut source = sample_photon_source(
                photon_model,
                at.sources - n,
                at.index,
                chunk - chunk_n,
                photon_seed,
            );
            // Keep the kernels' streams apart as well as the samplers'.
            for seed in &mut source.seeds {
                *seed = seed.wrapping_add(0x9E37_79B9);
            }
            source.source_indices = (n as u32..at.sources as u32).collect();
            let variance = photons
                .tallies
                .per_source(at.sources, Some(&source.source_indices));
            let out = photons.launch(run, &source, false, variance)?;
            run.keep_histories(&out.alive, &out.n_steps, &out.final_energies);
            photon_totals.add(&photons.tallies, &out.src_acc);
        }
        let [neutron, photon, both] = tallies;
        neutron.add_sources(&[(&neutron_totals, 0)]);
        photon.add_sources(&[(&photon_totals, 0)]);
        both.add_sources(&[(&neutron_totals, n_own), (&photon_totals, p_own)]);
        Ok(())
    })
}

#[cfg(test)]
mod tests;
