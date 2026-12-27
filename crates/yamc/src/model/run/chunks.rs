//! The chunks of a run: how many histories each holds ([`ChunkSchedule`]),
//! the loop that transports them, and what it checks between two of them to
//! decide whether to stop.

use super::history::{if_activation, Histories, HistoryId, HistorySetup, HistoryWorker};
use super::*;
use yamc_source::surface_source::RecordedParticle;

/// Why a run failed.
pub(super) enum RunError {
    Refused(String),
    /// This rank's lost particles, when they or another rank's went past the
    /// limit.
    TooManyLost(u64),
}

impl From<String> for RunError {
    fn from(message: String) -> Self {
        Self::Refused(message)
    }
}

/// The sizes of a run's chunks.
///
/// Chunk shape never affects results: every tally uses per-history Welford
/// statistics, and a history's seed is keyed to its place in the whole run.
/// A capped run front-loads its chunks (boundaries at 100, 1_000, 10_000, ...
/// particles, then ~10 evenly-spaced ones to the end), so ETA, tallies and
/// progress appear almost immediately on a large run and then at a steady
/// cadence. Sizes come lazily, bounded by `MAX_PARTICLES_PER_CPU_CHUNK`, from
/// the total alone, so every MPI rank computes the same ones. An uncapped run
/// has no finite count: its sizes grow until `max_runtime` or convergence
/// ends it.
pub(super) struct ChunkSchedule {
    total: Option<usize>,
    max_runtime: Option<f64>,
    until_converged: bool,
    /// Chunks of a capped run, 0 for an uncapped one.
    pub(super) n_chunks: usize,
    /// Chunks handed out.
    given: usize,
    /// Histories in the chunks handed out, over every rank.
    pub(super) done: u64,
}

impl ChunkSchedule {
    pub(super) fn new(settings: &TransportSettings, until_converged: bool) -> Self {
        Self {
            total: settings.total_particles,
            max_runtime: settings.max_runtime,
            until_converged,
            n_chunks: settings.total_particles.map_or(0, derive_chunk_count),
            given: 0,
            done: 0,
        }
    }

    /// The next chunk's index, first history and size, or `None` when a
    /// capped run has had them all.
    fn next(
        &mut self,
        mpi_ctx: &MpiContext,
        timer: &crate::util::timer::Timer,
    ) -> Option<(usize, u64, usize)> {
        let size = match self.total {
            Some(_) if self.given >= self.n_chunks => return None,
            Some(total) => derive_chunk_size(total, self.n_chunks, self.given),
            None => {
                let size = uncapped_chunk_size(self.done, self.until_converged);
                match self.max_runtime {
                    // Each rank reads its own clock, so the root decides and
                    // every rank takes its size.
                    Some(budget) => {
                        let mut sized =
                            [
                                budgeted_chunk_size(size, self.done, timer.elapsed_secs(), budget)
                                    as u64,
                            ];
                        mpi_ctx.broadcast_u64(&mut sized, 0);
                        sized[0] as usize
                    }
                    None => size,
                }
            }
        };
        let chunk = (self.given, self.done, size);
        self.given += 1;
        self.done = self.done.wrapping_add(size as u64);
        Some(chunk)
    }
}

/// What the chunk loop leaves.
pub(super) struct ChunksDone {
    pub(super) tracks: TrackStorage,
    /// What the weight windows did, summed over this rank's chunks.
    pub(super) ww_counts: WeightWindowCounts,
    /// Per tally, its aggregate statistics at each checkpoint.
    pub(super) convergence_history: Vec<Vec<yamc_tallies::ConvergencePoint>>,
    pub(super) stop_reason: StopReason,
    /// Histories run over every rank: the request on a normal run, fewer
    /// after an early stop.
    pub(super) particles_run: u64,
    /// The particles this rank stopped at the recorded surfaces, each with
    /// its history.
    pub(super) recorded: Vec<(u64, RecordedParticle)>,
}

/// The run's progress on stdout.
///
/// A real terminal gets a multi-line ANSI panel redrawn in place; a Jupyter
/// kernel (captured stdout, not a TTY, but renders `\r` in place -- detected
/// via the JPY_PARENT_PID env var the kernel sets) gets a single
/// carriage-return-updated line; everything else (pipes, files, CI) gets plain
/// appended lines, clean and grep-able. Both panel modes run the heartbeat so
/// progress/ETA stay live between chunk boundaries.
struct Progress<'a> {
    verbose: &'a Verbose,
    is_root: bool,
    /// Histories asked for; 0 for an uncapped run, whose lines then show a
    /// running count with no percentage or ETA.
    total: usize,
    panel: Arc<Mutex<LivePanel>>,
    panel_active: bool,
    jupyter: bool,
    /// The last tenth of the total a plain-mode line was printed for.
    last_bucket: i64,
    /// When to print the next plain-mode line of an uncapped run.
    next_status: f64,
    heartbeat: HeartbeatGuard,
}

impl<'a> Progress<'a> {
    fn start(
        verbose: &'a Verbose,
        mpi_ctx: &MpiContext,
        total: usize,
        histories_begun: &Arc<Vec<CachePadded<AtomicU64>>>,
        elapsed: f64,
    ) -> Self {
        let is_root = mpi_ctx.is_root();
        let is_tty = std::io::stdout().is_terminal();
        let in_jupyter = !is_tty && std::env::var_os("JPY_PARENT_PID").is_some();
        let wanted = is_root && (verbose.shows_progress() || verbose.tally_stream);
        let jupyter = wanted && in_jupyter;
        let panel_active = wanted && (is_tty || in_jupyter);
        let panel = Arc::new(Mutex::new(LivePanel::default()));
        let heartbeat = if panel_active {
            start_heartbeat(
                &panel,
                histories_begun,
                total as u64,
                mpi_ctx.size().max(1) as u64,
                elapsed,
                verbose,
                jupyter,
            )
        } else {
            HeartbeatGuard::idle()
        };
        Self {
            verbose,
            is_root,
            total,
            panel,
            panel_active,
            jupyter,
            last_bucket: -1,
            next_status: 0.0,
            heartbeat,
        }
    }

    /// Show the tallies' lines at a checkpoint: at once, or handed back for
    /// the panel.
    fn tally_lines(&self, lines: Vec<String>) -> Vec<String> {
        if !self.is_root || !self.verbose.tally_stream {
            return Vec::new();
        }
        if self.panel_active {
            return lines;
        }
        for line in lines {
            println!("{line}");
        }
        Vec::new()
    }

    /// The plain-mode line of an uncapped run with a stop condition.
    ///
    /// A capped run prints a line per chunk and a run with no stop condition
    /// prints from its convergence checkpoints; a run that stops on
    /// max_runtime or convergence targets would otherwise print nothing until
    /// it ends when stdout is not a terminal (a log file, nohup, CI). Same
    /// doubling schedule as the until-converged line, with the time left of
    /// max_runtime and the targets' projection.
    fn uncapped_line(
        &mut self,
        done: u64,
        max_runtime: Option<f64>,
        targets_ratio: Option<f64>,
        elapsed: f64,
    ) {
        if self.is_root && !self.panel_active && self.verbose.eta && elapsed >= self.next_status {
            println!(
                "Progress: {done} particles  elapsed {}{}",
                format_secs(elapsed),
                stop_condition_eta(max_runtime, targets_ratio, elapsed)
            );
            let _ = std::io::stdout().flush();
            self.next_status = (elapsed * 2.0).max(elapsed + 1.0).min(elapsed + 60.0);
        }
    }

    /// Redraw the panel at a chunk boundary with a fresh tally snapshot (the
    /// heartbeat shows its age), under the panel lock so this and the
    /// heartbeat never fight over the cursor. `done` is the global count: the
    /// per-rank counter would undercount under MPI.
    fn chunk_end(
        &self,
        done: u64,
        elapsed: f64,
        convergence: Option<(yamc_tallies::ConvergenceStatus, usize)>,
        tally_lines: Vec<String>,
    ) {
        if self.panel_active {
            let total = self.total as u64;
            let mut p = self.panel.lock().unwrap_or_else(|e| e.into_inner());
            p.convergence = convergence;
            if self.verbose.tally_stream {
                p.tally_values = tally_lines;
                p.checkpoint_elapsed_secs = elapsed;
            }
            render_live_panel(
                &mut p,
                if total == 0 { done } else { done.min(total) },
                total,
                elapsed,
                self.verbose.progress,
                self.verbose.eta,
                self.verbose.tally_stream,
                self.jupyter,
            );
        } else if self.is_root && !self.verbose.is_silent() {
            // Plain non-TTY (pipe / CI / file): flush so the appended
            // progress + tally lines stream out progressively instead of
            // being block-buffered to the end of the run.
            let _ = std::io::stdout().flush();
        }
    }

    /// Stop the heartbeat and end the progress lines before the summary.
    /// Jupyter's single `\r` line needs a trailing newline; the plain lines
    /// are printed at chunks' starts, so a capped run's last one is printed
    /// here, with the real count, below 100% after an early stop.
    fn finish(self, done: u64, n_chunks: usize) {
        drop(self.heartbeat);
        if self.jupyter {
            println!();
        } else if self.is_root
            && !self.panel_active
            && self.verbose.shows_progress()
            && n_chunks > 0
        {
            let total = self.total;
            let done = (done as usize).min(total);
            let pct = done.saturating_mul(100).checked_div(total).unwrap_or(100);
            println!("Progress: {done}/{total} particles ({pct}%)");
            let _ = std::io::stdout().flush();
        }
    }
}

impl Model {
    /// Transport the run's histories chunk by chunk until it has them all or
    /// a stop condition trips.
    pub(super) fn run_chunks<T: Tracker + Clone>(
        &self,
        run: &RunRequest,
        mpi_ctx: &MpiContext,
        pool: Option<&rayon::ThreadPool>,
        setup: &HistorySetup,
        selection: &HistorySelection,
        timer: &crate::util::timer::Timer,
    ) -> Result<ChunksDone, RunError> {
        let settings = run.settings;
        let is_root = mpi_ctx.is_root();
        let mut schedule = ChunkSchedule::new(settings, run.until_converged);
        let mut progress = Progress::start(
            &self.verbose,
            mpi_ctx,
            settings.total_particles.unwrap_or(0),
            &setup.histories_begun,
            timer.elapsed_secs(),
        );
        let mut monitor = run.until_converged.then(|| {
            UntilConverged::new(
                settings.convergence,
                &self.verbose,
                is_root,
                progress.panel_active,
            )
        });
        if run.until_converged && is_root && self.verbose.summary {
            println!(
                "No stop condition set: running until every scored bin passes the {} \
                 statistical checks ({}).",
                settings.convergence.name(),
                settings.convergence.n_checks()
            );
        }
        let histories = setup.histories();
        let mut tracks = TrackStorage::new();
        let mut ww_counts = WeightWindowCounts::default();
        let mut recorded = Vec::new();
        let mut convergence_history = vec![Vec::new(); setup.tallies.len()];
        let mut stop_reason = StopReason::TotalParticles;

        while let Some((chunk, first_history, size)) = schedule.next(mpi_ctx, timer) {
            // In panel mode the progress line is redrawn in place at the
            // chunk's end. An uncapped run has no total to show a fraction
            // of; its checkpoint lines report the count instead.
            if is_root && !progress.panel_active && progress.total > 0 {
                self.print_chunk_start(
                    chunk,
                    first_history as usize,
                    progress.total,
                    timer.elapsed_secs(),
                    &mut progress.last_bucket,
                );
            }
            // Per chunk, since their sizes vary.
            let (local_particles, offset) = mpi_decompose(size, mpi_ctx.rank(), mpi_ctx.size());
            #[cfg(feature = "debug_diagnostics")]
            let diagnostics = ChunkDiagnostics::start(setup);
            let run_chunk = || {
                self.run_chunk::<T>(
                    &histories,
                    selection,
                    chunk,
                    first_history,
                    offset..offset + local_particles,
                )
            };
            let (chunk_tracks, chunk_counts, chunk_recorded) = match pool {
                Some(pool) => pool.install(run_chunk),
                None => run_chunk(),
            };
            // Every rank stops together, so none waits for one that has.
            if mpi_ctx.any_rank_true(histories.too_many_lost()) {
                return Err(RunError::TooManyLost(histories.lost_count() as u64));
            }
            ww_counts.merge(&chunk_counts);
            recorded.extend(chunk_recorded);
            tracks.tracks.extend(chunk_tracks.tracks);
            #[cfg(feature = "debug_diagnostics")]
            if is_root {
                diagnostics.print(setup, chunk, local_particles);
            }
            if let Some(tallies) = if_activation(run.transmutation.as_deref()) {
                // Pass the real per-chunk source-particle count so the tally
                // normalizes by the true total, not the CPU chunk count, and
                // this rank's share, which its chunk sums are over.
                tallies.accumulate_batch(size, local_particles);
            }

            let mut tally_lines = Vec::new();
            // How many times the histories so far the convergence targets
            // need, for the plain-mode progress line (root only).
            let mut targets_ratio = None;
            if !setup.tallies.is_empty() {
                let stop;
                (stop, targets_ratio, tally_lines) = self.checkpoint(
                    mpi_ctx,
                    setup,
                    &mut convergence_history,
                    monitor.as_mut(),
                    &mut progress,
                    schedule.done,
                    timer.elapsed_secs(),
                );
                if let Some(reason) = stop {
                    stop_reason = reason;
                    break;
                }
            }
            if self.out_of_time(mpi_ctx, settings.max_runtime, schedule.done, timer) {
                stop_reason = StopReason::MaxRuntime;
                break;
            }
            let elapsed = timer.elapsed_secs();
            if settings.total_particles.is_none() && !run.until_converged {
                progress.uncapped_line(schedule.done, settings.max_runtime, targets_ratio, elapsed);
            }
            progress.chunk_end(
                schedule.done,
                elapsed,
                monitor.as_ref().and_then(|m| m.state),
                tally_lines,
            );
        }
        progress.finish(schedule.done, schedule.n_chunks);
        Ok(ChunksDone {
            tracks,
            ww_counts,
            convergence_history,
            stop_reason,
            particles_run: schedule.done,
            recorded,
        })
    }

    /// Transport the histories `in_chunk` of one chunk over the rayon pool,
    /// each thread carrying its [`HistoryWorker`] from one to the next.
    fn run_chunk<T: Tracker + Clone>(
        &self,
        histories: &Histories,
        selection: &HistorySelection,
        chunk: usize,
        first_history: u64,
        in_chunk: std::ops::Range<usize>,
    ) -> (
        TrackStorage,
        WeightWindowCounts,
        Vec<(u64, RecordedParticle)>,
    ) {
        in_chunk
            .into_par_iter()
            .fold(
                || HistoryWorker::<T>::new(self, selection.clone()),
                |mut worker, in_chunk| {
                    // Too many are lost: the run stops at the end of this
                    // chunk, so the rest of it is skipped.
                    if !histories.too_many_lost() {
                        let id = HistoryId {
                            chunk,
                            global: first_history.wrapping_add(in_chunk as u64),
                            in_chunk,
                        };
                        histories.run(id, &mut worker);
                    }
                    worker
                },
            )
            .map(|worker| {
                (
                    worker.tracker.into_storage(),
                    worker.bank.ww_counts(),
                    worker.recorded,
                )
            })
            .reduce(
                || {
                    (
                        TrackStorage::new(),
                        WeightWindowCounts::default(),
                        Vec::new(),
                    )
                },
                |(mut a, mut wa, mut ra), (b, wb, rb)| {
                    a.tracks.extend(b.tracks);
                    wa.merge(&wb);
                    ra.extend(rb);
                    (a, wa, ra)
                },
            )
    }

    /// Add the tallies' statistics so far to their convergence history and
    /// judge them: why the run stops here, if it does, the convergence
    /// targets' projection, and the tallies' lines for the panel.
    ///
    /// The per-worker aggregates are a handful of scalars and a small
    /// histogram each, off the per-event hot path, and the workers are idle
    /// between chunks, so their locks are uncontended.
    #[allow(clippy::too_many_arguments)]
    fn checkpoint(
        &self,
        mpi_ctx: &MpiContext,
        setup: &HistorySetup,
        convergence_history: &mut [Vec<yamc_tallies::ConvergencePoint>],
        monitor: Option<&mut UntilConverged>,
        progress: &mut Progress,
        done: u64,
        elapsed: f64,
    ) -> (Option<StopReason>, Option<f64>, Vec<String>) {
        let (tallies, workers) = (&setup.tallies, &setup.workers);
        // The run's history point is all the ranks' histories: under MPI each
        // rank's aggregate is its own share, so every rank folds them (in
        // rank order, on root, then broadcast) and records the same point.
        let (local_aggs, local_pdfs) = rank_aggregates(workers, tallies.len());
        let (run_aggs, tail_slopes) =
            fold_aggregates_across_ranks(mpi_ctx, &local_aggs, &local_pdfs);
        let lines = progress.tally_lines(record_checkpoint(
            tallies,
            &run_aggs,
            &tail_slopes,
            elapsed,
            convergence_history,
        ));
        let (targets_met, targets_ratio) =
            self.check_convergence_targets(mpi_ctx, tallies, workers, &local_aggs);
        let stop = if targets_met {
            if mpi_ctx.is_root() && self.verbose.summary {
                println!("Convergence targets satisfied after {done} particles; stopping early.");
            }
            Some(StopReason::ConvergenceTargets)
        } else {
            // With no stop condition, the run goes on until the checks pass.
            monitor
                .is_some_and(|m| m.checkpoint(workers, tallies, elapsed, &mut progress.next_status))
                .then_some(StopReason::StatisticalChecks)
        };
        (stop, targets_ratio, lines)
    }

    /// Whether the run has used up its `max_runtime`, checked once each chunk
    /// is accumulated, so the statistics are valid for the histories done.
    ///
    /// Under MPI the decision is COLLECTIVE: every rank checks its own elapsed
    /// time, then `any_rank_true` OR-reduces across ranks (any rank over
    /// budget => all stop) and broadcasts the one stop bit, so ranks stop at
    /// the SAME checkpoint and never desync the collectives after the loop.
    /// Every rank must reach it in lockstep, so it runs at every checkpoint
    /// when a budget is set, and is skipped entirely when it isn't.
    fn out_of_time(
        &self,
        mpi_ctx: &MpiContext,
        max_runtime: Option<f64>,
        done: u64,
        timer: &crate::util::timer::Timer,
    ) -> bool {
        let Some(budget) = max_runtime else {
            return false;
        };
        let stop =
            mpi_ctx.any_rank_true(runtime_budget_exhausted(max_runtime, timer.elapsed_secs()));
        if stop && mpi_ctx.is_root() && self.verbose.summary {
            println!("Max runtime ({budget:.3}s) reached after {done} particles; stopping early.");
        }
        stop
    }
}

/// One chunk's counters, printed at its end.
#[cfg(feature = "debug_diagnostics")]
struct ChunkDiagnostics {
    start: std::time::Instant,
}

#[cfg(feature = "debug_diagnostics")]
impl ChunkDiagnostics {
    /// Zero the counters so the report counts this chunk alone.
    fn start(setup: &HistorySetup) -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        setup.walks.store(0, Relaxed);
        crate::transport::debug::BATCH_COLLISIONS.store(0, Relaxed);
        Self {
            start: std::time::Instant::now(),
        }
    }

    fn print(&self, setup: &HistorySetup, chunk: usize, histories: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let walks = setup.walks.load(Relaxed);
        println!(
            "  Batch {} done in {:.3}s | particles: {walks} ({:.1}/source) | collisions: {} | N1S: {} | fluor: {} | TTB: {} | PE: {}",
            chunk + 1,
            self.start.elapsed().as_secs_f64(),
            walks as f64 / histories as f64,
            crate::transport::debug::BATCH_COLLISIONS.load(Relaxed),
            photon_diag::DECAY_PHOTONS.load(Relaxed),
            photon_diag::FLUORESCENCE_TOTAL.load(Relaxed),
            photon_diag::TTB_TOTAL.load(Relaxed),
            photon_diag::PE_TOTAL.load(Relaxed),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chunks `settings` gives, up to `limit` of them.
    fn chunks(settings: &TransportSettings, limit: usize) -> Vec<(usize, u64, usize)> {
        let mut schedule = ChunkSchedule::new(settings, false);
        let (mpi_ctx, timer) = (MpiContext::init(), crate::util::timer::Timer::start());
        std::iter::from_fn(|| schedule.next(&mpi_ctx, &timer))
            .take(limit)
            .collect()
    }

    #[test]
    fn a_capped_run_hands_out_its_histories_once_each() {
        let mut settings = TransportSettings {
            total_particles: Some(123_457),
            ..Default::default()
        };
        let mut next = (0, 0);
        for (chunk, first, size) in chunks(&settings, usize::MAX) {
            assert_eq!((chunk, first), next);
            next = (chunk + 1, first + size as u64);
        }
        assert_eq!(next.1, 123_457);
        // Without a cap they go on until something stops the run.
        settings.total_particles = None;
        assert_eq!(chunks(&settings, 40).len(), 40);
    }
}
