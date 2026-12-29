//! Folding launches into the run's tallies.
//!
//! Every path ends in the same place: per bin, the sum and the sum of squares
//! of what each source particle scored, from which the mean and the CPU's
//! per-history variance follow at the end ([`TallyAccumulator`]).

use yamc_tallies::tally::Tally;
use yamc_tallies::welford::{AggMoments, ScorePdf, WelfordTallyStats};

use yamc_gpu::common::tallies::SCORE_CURRENT;

use super::tallies::{kernel_entries, PassTallies, ValidatedTally};
use crate::model::Model;
use crate::mpi_context::MpiContext;

/// What each source particle of a chunk scored in every flat bin of one pass,
/// in physical units, added up over the launches its history took.
pub(super) struct SourceTotals {
    sources: usize,
    /// Flat bins of each entry, as [`TalliesPack::out_offsets`] gives them.
    ///
    /// [`TalliesPack::out_offsets`]: yamc_gpu::common::tallies::TalliesPack::out_offsets
    out_offsets: Vec<u32>,
    bins: usize,
    /// `[sources x bins]`.
    totals: Vec<f64>,
}

impl SourceTotals {
    pub(super) fn new(tallies: &PassTallies, sources: usize) -> Self {
        SourceTotals {
            sources,
            out_offsets: tallies.pack.out_offsets.clone(),
            bins: tallies.bins(),
            totals: vec![0.0; sources * tallies.bins()],
        }
    }

    pub(super) fn sources(&self) -> usize {
        self.sources
    }

    /// Add one launch of `tallies`' pass: its fixed-point `[sources x bins]`
    /// words.
    pub(super) fn add(&mut self, tallies: &PassTallies, src_acc: &[u64]) {
        for (row, words) in self
            .totals
            .chunks_exact_mut(self.bins)
            .zip(src_acc.chunks_exact(self.bins))
        {
            for ((total, &word), scale) in row.iter_mut().zip(words).zip(&tallies.bin_scales) {
                *total += (word as i64 as f64) / scale;
            }
        }
    }

    /// What source particle `source` scored in the bins of `entries`.
    fn entries(&self, source: usize, entries: std::ops::Range<usize>) -> &[f64] {
        let at = |entry: usize| source * self.bins + self.out_offsets[entry] as usize;
        &self.totals[at(entries.start)..at(entries.end)]
    }

    fn entry(&self, source: usize, entry: usize) -> &[f64] {
        self.entries(source, entry..entry + 1)
    }
}

/// The running sums of some of a run's tallies.
///
/// The per-bin sums do not give the variance of a tally's TOTAL, which the
/// convergence targets are defined on: one history scores several bins, so
/// `sum_h (sum_b x_hb)^2 != sum_b sum_h x_hb^2`. `aggregates` therefore folds
/// each source particle's total too, the sample the CPU folds into its own
/// `AggMoments`.
pub(super) struct TallyAccumulator<'a> {
    entries: &'a [ValidatedTally<'a>],
    /// Per entry, over the bins of its score's block.
    sum: Vec<Vec<f64>>,
    sum_sq: Vec<Vec<f64>>,
    /// The entries of each tally: one per score and nuclide bin.
    groups: Vec<std::ops::Range<usize>>,
    aggregates: Vec<AggMoments>,
}

impl<'a> TallyAccumulator<'a> {
    pub(super) fn new(entries: &'a [ValidatedTally<'a>]) -> Self {
        let zeros: Vec<Vec<f64>> = entries.iter().map(|v| vec![0.0; v.block_bins()]).collect();
        let mut groups = Vec::new();
        let mut start = 0;
        while start < entries.len() {
            let end = start + kernel_entries(entries[start].tally);
            groups.push(start..end);
            start = end;
        }
        TallyAccumulator {
            entries,
            sum: zeros.clone(),
            sum_sq: zeros,
            aggregates: vec![AggMoments::ZERO; groups.len()],
            groups,
        }
    }

    /// Fold a launch whose kernel summed each history itself: per entry, the
    /// sum and sum of squares over its histories, and in `totals` the
    /// `[histories x entries]` total of each.
    pub(super) fn add_histories(
        &mut self,
        sums: &[Vec<f64>],
        sums_sq: &[Vec<f64>],
        totals: &[f64],
    ) {
        for (e, v) in self.entries.iter().enumerate() {
            accumulate_kernel_tally(v, &sums[e], &mut self.sum[e]);
            accumulate_kernel_tally(v, &sums_sq[e], &mut self.sum_sq[e]);
        }
        for row in totals.chunks_exact(self.entries.len().max(1)) {
            for (group, aggregate) in self.groups.iter().zip(&mut self.aggregates) {
                aggregate.update(row[group.clone()].iter().sum());
            }
        }
    }

    /// Fold a chunk, one sample per source particle: the sum of what it scored
    /// in each pass of `passes`, where entry `e` here is that pass's entry
    /// `first + e`. A tally of both neutrons and photons gives the two passes,
    /// added before squaring so what they share is kept.
    pub(super) fn add_sources(&mut self, passes: &[(&SourceTotals, usize)]) {
        let sources = passes[0].0.sources;
        for (e, v) in self.entries.iter().enumerate() {
            let mut sum = Vec::new();
            let mut sum_sq = Vec::new();
            let mut sample = Vec::new();
            for source in 0..sources {
                sample.clear();
                for (pass, first) in passes {
                    let row = pass.entry(source, first + e);
                    sample.resize(row.len(), 0.0);
                    for (x, y) in sample.iter_mut().zip(row) {
                        *x += y;
                    }
                }
                sum.resize(sample.len(), 0.0);
                sum_sq.resize(sample.len(), 0.0);
                for ((sum, sum_sq), x) in sum.iter_mut().zip(&mut sum_sq).zip(&sample) {
                    *sum += x;
                    *sum_sq += x * x;
                }
            }
            accumulate_kernel_tally(v, &sum, &mut self.sum[e]);
            accumulate_kernel_tally(v, &sum_sq, &mut self.sum_sq[e]);
        }
        for source in 0..sources {
            for (group, aggregate) in self.groups.iter().zip(&mut self.aggregates) {
                let total = |(pass, first): &(&SourceTotals, usize)| -> f64 {
                    let entries = first + group.start..first + group.end;
                    pass.entries(source, entries).iter().sum()
                };
                aggregate.update(passes.iter().map(total).sum());
            }
        }
    }

    /// Write the tallies back as the CPU's per-history statistics over the
    /// `n` source particles of every MPI rank, and return how many those are.
    ///
    /// Each rank ran a disjoint set of chunks, so its sums and its count are a
    /// share: they are added up before any mean is taken.
    pub(super) fn finalize(&self, n: u64, mpi: &MpiContext) -> u64 {
        let aggregates = self.aggregates_across_ranks(mpi);
        let (sum, sum_sq, n) = sum_across_ranks(&self.sum, &self.sum_sq, n, mpi);
        for (group, &agg) in self.groups.iter().zip(&aggregates) {
            let entries = group.clone();
            install(
                self.entries[group.start].tally,
                &sum[entries.clone()],
                &sum_sq[entries],
                n,
                agg,
            );
        }
        n
    }

    /// The moments combined across MPI ranks (every rank ran a disjoint subset
    /// of the launch chunks), identical on every rank: gathered to
    /// root, folded with the exact pairwise combine, and broadcast back.
    /// Single-process, a copy.
    fn aggregates_across_ranks(&self, mpi_ctx: &MpiContext) -> Vec<AggMoments> {
        let size = mpi_ctx.size().max(1) as usize;
        if size <= 1 {
            return self.aggregates.clone();
        }
        let n_groups = self.aggregates.len();
        let mut packed: Vec<f64> = Vec::with_capacity(n_groups * 5);
        for a in &self.aggregates {
            packed.extend_from_slice(&[a.n as f64, a.mean, a.m2, a.m3, a.m4]);
        }
        let mut folded_packed = vec![0.0f64; n_groups * 5];
        if let Some(g) = mpi_ctx.gather_f64(&packed, 0) {
            let mut folded = vec![AggMoments::ZERO; n_groups];
            for r in 0..size {
                for (t, slot) in folded.iter_mut().enumerate() {
                    let off = (r * n_groups + t) * 5;
                    slot.combine(&AggMoments {
                        n: g[off] as u64,
                        mean: g[off + 1],
                        m2: g[off + 2],
                        m3: g[off + 3],
                        m4: g[off + 4],
                    });
                }
            }
            for (t, a) in folded.iter().enumerate() {
                folded_packed[t * 5..t * 5 + 5]
                    .copy_from_slice(&[a.n as f64, a.mean, a.m2, a.m3, a.m4]);
            }
        }
        mpi_ctx.broadcast_f64(&mut folded_packed, 0);
        (0..n_groups)
            .map(|t| AggMoments {
                n: folded_packed[t * 5] as u64,
                mean: folded_packed[t * 5 + 1],
                m2: folded_packed[t * 5 + 2],
                m3: folded_packed[t * 5 + 3],
                m4: folded_packed[t * 5 + 4],
            })
            .collect()
    }
}

/// Whether every convergence target on `model` is met by the moments so far,
/// decided on the rank-combined ones so that a borderline target cannot stop
/// one rank and not another. `false` with no targets or no tallies.
pub(super) fn convergence_met(
    accumulators: &[TallyAccumulator<'_>],
    model: &Model,
    mpi: &MpiContext,
) -> bool {
    let tallies: Vec<&Tally> = accumulators
        .iter()
        .flat_map(|a| a.groups.iter().map(|g| a.entries[g.start].tally))
        .collect();
    if model.convergence_targets.is_empty() || tallies.is_empty() {
        return false;
    }
    let aggregates: Vec<AggMoments> = accumulators
        .iter()
        .flat_map(|a| a.aggregates_across_ranks(mpi))
        .collect();
    crate::model::convergence_targets_met(&aggregates, &tallies, &model.convergence_targets, &[])
}

/// Add one launch's flat kernel tally output for tally `v` into a per-tally-bin
/// accumulator, mapping the kernel's `spatial -> parent -> energy -> mesh`
/// stride order (mesh innermost) to the tally's 7D bin index.
///
/// The kernel's spatial dimension carries the cell and material bins folded
/// together as `cell_bin * n_material_bins + material_bin` (see
/// `build_tallies_pack`), so it is divided back out here. A tally
/// without a `CellFilter` has one cell bin, without a `MaterialFilter` one
/// material bin and without a `MeshFilter` one mesh bin, so all three collapse
/// to the pre-mesh `cell -> parent -> energy` mapping (byte-identical). Does
/// NOT normalise: the batch-free per-history / per-source path accumulates the
/// raw per-history `sum` (and `sum_sq`) across launches and divides by the true
/// history count once, at finalize.
fn accumulate_kernel_tally(v: &ValidatedTally<'_>, out: &[f64], acc: &mut [f64]) {
    // A surface current's block is `surface bin -> energy` (no parent, mesh
    // or cosine dimension: the cosine filter is refused up front), onto the
    // CPU's surface layout `score -> surface -> cosine -> energy`.
    if v.score_kind == SCORE_CURRENT {
        let n_surfaces = v.tally.num_surface_bins();
        let n_bins = out.len().checked_div(n_surfaces).unwrap_or(0);
        for surface_bin in 0..n_surfaces {
            for energy_bin in 0..n_bins {
                let tally_bin_idx = v
                    .tally
                    .get_surface_bin_index(0, surface_bin, 0, energy_bin)
                    .expect("surface bin index in range -- bin counts validated up front");
                acc[tally_bin_idx] += out[surface_bin * n_bins + energy_bin];
            }
        }
        return;
    }
    let n_cells = v
        .tally
        .get_cell_filter()
        .map(|cf| cf.cell_ids.len())
        .unwrap_or(1);
    let n_materials = v.tally.num_material_bins();
    let n_spatial = n_cells * n_materials;
    let n_parent = v.tally.num_parent_nuclide_bins().max(1);
    let n_mesh = v.tally.get_mesh_filter().map(|m| m.num_bins()).unwrap_or(1);
    // out block = n_spatial * n_parent * n_bins * n_mesh; recover n_bins (energy).
    let n_bins = out
        .len()
        .checked_div(n_spatial * n_parent * n_mesh)
        .unwrap_or(0);
    for spatial_bin in 0..n_spatial {
        let tally_cell_bin = spatial_bin / n_materials;
        let material_bin = spatial_bin % n_materials;
        for parent_bin in 0..n_parent {
            for energy_bin in 0..n_bins {
                for mesh_bin in 0..n_mesh {
                    let kernel_idx = ((spatial_bin * n_parent + parent_bin) * n_bins + energy_bin)
                        * n_mesh
                        + mesh_bin;
                    let tally_bin_idx = v
                        .tally
                        .get_bin_index_7d(
                            0,
                            tally_cell_bin,
                            material_bin,
                            v.nuclide_index,
                            parent_bin,
                            energy_bin,
                            mesh_bin,
                        )
                        .expect("bin index in range -- bin counts validated up front");
                    acc[tally_bin_idx] += out[kernel_idx];
                }
            }
        }
    }
}

/// Per-entry sums and sums of squares, and the history count, added up over the
/// MPI ranks. Reduced to root and broadcast back in one buffer, so every rank
/// holds the same bits.
fn sum_across_ranks(
    sum: &[Vec<f64>],
    sum_sq: &[Vec<f64>],
    n: u64,
    mpi: &MpiContext,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, u64) {
    let mut packed: Vec<f64> = sum.iter().chain(sum_sq).flatten().copied().collect();
    packed.push(n as f64);
    mpi.reduce_sum_f64(&mut packed, 0);
    mpi.broadcast_f64(&mut packed, 0);
    let mut words = packed.into_iter();
    let mut unpack = |like: &[Vec<f64>]| -> Vec<Vec<f64>> {
        like.iter()
            .map(|v| words.by_ref().take(v.len()).collect())
            .collect()
    };
    let (sum, sum_sq) = (unpack(sum), unpack(sum_sq));
    (sum, sum_sq, words.next().map_or(n, |n| n as u64))
}

/// Install one tally's statistics over `n` histories: per bin `mean = sum / n`
/// and `m2 = sum_sq - sum^2 / n`.
///
/// `sum` and `sum_sq` have one entry per (score, nuclide bin), score-major. A
/// score's block is the sum of its nuclide entries, which fill disjoint bins,
/// and the score is the outermost dimension of the CPU's bin layout, so the
/// blocks in score order ARE the tally's bins.
fn install(tally: &Tally, sum: &[Vec<f64>], sum_sq: &[Vec<f64>], n: u64, agg: AggMoments) {
    let blocks = |entries: &[Vec<f64>]| -> Vec<f64> {
        entries
            .chunks(tally.num_nuclide_bins())
            .flat_map(|score| {
                let mut block = score[0].clone();
                for entry in &score[1..] {
                    for (a, b) in block.iter_mut().zip(entry) {
                        *a += b;
                    }
                }
                block
            })
            .collect()
    };
    let (sum, sum_sq) = (blocks(sum), blocks(sum_sq));
    let count = n.max(1) as f64;
    // Rounding can leave a bin with no variance just below zero.
    let m2 = sum
        .iter()
        .zip(&sum_sq)
        .map(|(s, sq)| (sq - s * s / count).max(0.0))
        .collect();
    tally.install_finalized(WelfordTallyStats {
        mean: sum.iter().map(|s| s / count).collect(),
        m2,
        // The GPU keeps no per-bin higher moments, no sums over a voxel's
        // bins, no covariance (refused before dispatch) and no replica
        // weights (as is a data-uncertainty run).
        m3: Vec::new(),
        m4: Vec::new(),
        n_histories: n,
        agg,
        score_pdf: ScorePdf::default(),
        comoment: None,
        mesh_sums: None,
        replicas: None,
    });
}

#[cfg(test)]
mod tests;
