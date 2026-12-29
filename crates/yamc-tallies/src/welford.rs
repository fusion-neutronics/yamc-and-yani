//! Per-history Welford with per-worker accumulator + lazy zero-fold
//! at read time.
//!
//! # Data flow
//!
//! For each rayon worker, per simulation:
//!
//! 1. [`WelfordWorkerState::new`] allocates a per-worker (n_touched,
//!    mean, M2) array per tally plus an empty sparse scratch hash map.
//! 2. During a history, scoring writes contributions to
//!    [`WelfordWorkerState::add_contribution`] which sums them into
//!    `scratch_map: FxHashMap<bin_idx, value>` -- only the bins
//!    actually touched in the current history are kept resident.
//! 3. [`WelfordWorkerState::finish_history`] is called at the end of
//!    each source particle's history (after all secondaries die).
//!    Iterates the sparse map, applies one Welford update per touched
//!    bin to the worker's `welford` state, clears the map.
//! 4. After the rayon `par_iter().fold(...)` produces N_workers
//!    [`WelfordWorkerState`]s, [`WelfordWorkerState::combine`] is
//!    invoked pairwise in the `.reduce()` step. Per-bin Chen
//!    pairwise combine; per-tally n_histories sums.
//! 5. The final combined state is converted to global
//!    [`WelfordGlobalStats`] via [`WelfordWorkerState::finalize`] --
//!    this is where lazy zero-fold happens: for each bin with
//!    `n_touched < n_histories`, fold in `(n_histories - n_touched)`
//!    implicit zero samples via closed-form Chen.
//!
//! # Correctness
//!
//! Lazy zero-fold at finalize is mathematically equivalent to eager
//! fold-zeros at history-end + Chen pairwise combine. The "fold K
//! zero samples" closed form is:
//!
//! ```text
//! new_n    = K
//! new_mean = mean * n_touched / K
//! new_M2   = M2 + mean² * n_touched * (K - n_touched) / K
//! ```
//!
//! ...applied per bin at finalize, where `K = n_histories`.
//!
//! # Memory
//!
//! Per-worker peak: `Σ_tallies (welford_bytes + scratch_map_bytes)`.
//! Welford is dense -- `num_bins × 40 bytes` (the AoS `WelfordBin`,
//! 24 before it kept each bin's third and fourth moments).
//! The scratch map grows to ~the number of bins touched in the
//! currently-in-progress history (typical: a few hundred entries
//! ≲ 8 KB per tally). For a 1M-bin mesh tally on 32 workers this
//! is ~1.3 GB of welford + negligible scratch; the previous dense
//! scratch implementation added another ~288 MB on top.

use crate::mesh_sums::{MeshSumAxes, MeshSumWorker, MeshSums};

/// Welford state per bin: count of histories that touched the bin,
/// running mean, and running sums of the second, third and fourth central
/// moments (the last two for the bin's variance of the variance). AoS layout
/// (vs separate Vecs) keeps a bin update at history-end fold to one cache
/// line or two, not one per field (each `WelfordBin` is 40 bytes, alignment
/// padded from 36).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct WelfordBin {
    pub n_touched: u32,
    pub mean: f64,
    pub m2: f64,
    pub m3: f64,
    pub m4: f64,
}

impl WelfordBin {
    pub const ZERO: WelfordBin = WelfordBin {
        n_touched: 0,
        mean: 0.0,
        m2: 0.0,
        m3: 0.0,
        m4: 0.0,
    };

    /// The bin's moments over the histories that touched it.
    pub fn moments(&self) -> AggMoments {
        AggMoments {
            n: self.n_touched as u64,
            mean: self.mean,
            m2: self.m2,
            m3: self.m3,
            m4: self.m4,
        }
    }

    /// `M2` over `n` histories, those that left the bin untouched scoring zero.
    fn zero_folded_m2(&self, n: u64) -> f64 {
        if self.n_touched == 0 {
            return 0.0;
        }
        let (touched, n) = (self.n_touched as f64, n as f64);
        self.m2 + self.mean * self.mean * touched * (n - touched) / n
    }

    /// Fold in one history's score.
    #[inline]
    pub fn update(&mut self, x: f64) {
        // Higher-order Welford for M3/M4 first: both read the old M2 (and M4
        // the old M3), as in `AggMoments::update`.
        let n = (self.n_touched + 1) as f64;
        let delta_n = (x - self.mean) / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = (x - self.mean) * delta_n * (n - 1.0);
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.n_touched += 1;
        let delta = x - self.mean;
        self.mean += delta / n;
        self.m2 += delta * (x - self.mean);
    }
}

/// `[M3, M4]` of the union of two sets, from each one's count, mean and
/// central moments: the higher-order half of [`AggMoments::combine`], for
/// callers that merge the count, mean and `M2` their own way.
pub fn merged_higher(mut a: AggMoments, b: &AggMoments) -> [f64; 2] {
    a.combine(b);
    [a.m3, a.m4]
}

/// Chen pairwise combine of `b`'s per-bin Welford state into `a`, treating
/// each side's `n_touched` as its sample count.
pub fn combine_bins(a: &mut [WelfordBin], b: &[WelfordBin]) {
    for (wa, wb) in a.iter_mut().zip(b) {
        let n_a = wa.n_touched as f64;
        let n_b = wb.n_touched as f64;
        let n_ab = n_a + n_b;
        if n_ab == 0.0 {
            continue;
        }
        // M3/M4 from both sides before this side's mean and M2 change.
        [wa.m3, wa.m4] = merged_higher(wa.moments(), &wb.moments());
        let delta = wb.mean - wa.mean;
        wa.mean += delta * n_b / n_ab;
        wa.m2 += wb.m2 + delta * delta * n_a * n_b / n_ab;
        wa.n_touched += wb.n_touched;
    }
}

/// Relative error at quantile `q` over the bins that have scored, from raw
/// (not zero-folded) per-bin state after `n_histories` histories. Each bin is
/// zero-folded up to `n_histories` first, as [`WelfordWorkerState::finalize`]
/// does. Infinite when no bin has scored or fewer than two histories ran, so a
/// convergence target on it is never met before it can be estimated.
pub fn bin_relative_error_quantile(bins: &[WelfordBin], n_histories: u64, q: f64) -> f64 {
    if n_histories < 2 {
        return f64::INFINITY;
    }
    let n = n_histories as f64;
    let errors: Vec<f64> = bins
        .iter()
        .filter(|w| w.n_touched > 0)
        .map(|w| {
            let nt = w.n_touched as f64;
            let mean = w.mean * nt / n;
            let m2 = w.zero_folded_m2(n_histories);
            let std = (m2 / ((n - 1.0) * n)).max(0.0).sqrt();
            if mean != 0.0 {
                std / mean.abs()
            } else {
                f64::INFINITY
            }
        })
        .collect();
    relative_error_quantile(errors, q)
}

/// Quantile `q` of the relative errors of the scored bins: the smallest error
/// at least a fraction `q` of them reach. Infinite when no bin has scored.
pub fn relative_error_quantile(mut errors: Vec<f64>, q: f64) -> f64 {
    if errors.is_empty() {
        return f64::INFINITY;
    }
    let k = ((q * errors.len() as f64).ceil() as usize).clamp(1, errors.len()) - 1;
    *errors.select_nth_unstable_by(k, f64::total_cmp).1
}

/// Running central moments (count, mean, M2, M3, M4) of a single scalar
/// series, updated one sample at a time with the numerically-stable
/// higher-order recurrence. Tracked per tally for the per-history *total*
/// score, so tally-level variance-of-the-variance, skewness and kurtosis
/// can be derived without any per-bin cost. `M2`/`M3`/`M4` are the summed
/// central powers (not divided by n), matching the per-bin `m2` convention.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct AggMoments {
    pub n: u64,
    pub mean: f64,
    pub m2: f64,
    pub m3: f64,
    pub m4: f64,
}

impl AggMoments {
    pub const ZERO: AggMoments = AggMoments {
        n: 0,
        mean: 0.0,
        m2: 0.0,
        m3: 0.0,
        m4: 0.0,
    };

    /// Fold one sample in (higher-order Welford). Order matters: M4 reads the
    /// old M2/M3, M3 reads the old M2, then M2 last.
    #[inline]
    pub fn update(&mut self, x: f64) {
        let n1 = self.n as f64;
        self.n += 1;
        let n = self.n as f64;
        let delta = x - self.mean;
        let delta_n = delta / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * n1;
        self.mean += delta_n;
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;
    }

    /// Closed-form pairwise merge of another set into this one (parallel
    /// higher-order combine). Exact in real arithmetic for any split.
    pub fn combine(&mut self, b: &AggMoments) {
        if b.n == 0 {
            return;
        }
        if self.n == 0 {
            *self = *b;
            return;
        }
        let na = self.n as f64;
        let nb = b.n as f64;
        let n = na + nb;
        let delta = b.mean - self.mean;
        let delta2 = delta * delta;
        let delta3 = delta2 * delta;
        let delta4 = delta2 * delta2;
        let m4 = self.m4
            + b.m4
            + delta4 * na * nb * (na * na - na * nb + nb * nb) / (n * n * n)
            + 6.0 * delta2 * (na * na * b.m2 + nb * nb * self.m2) / (n * n)
            + 4.0 * delta * (na * b.m3 - nb * self.m3) / n;
        let m3 = self.m3
            + b.m3
            + delta3 * na * nb * (na - nb) / (n * n)
            + 3.0 * delta * (na * b.m2 - nb * self.m2) / n;
        let m2 = self.m2 + b.m2 + delta2 * na * nb / n;
        self.mean += delta * nb / n;
        self.m2 = m2;
        self.m3 = m3;
        self.m4 = m4;
        self.n += b.n;
    }

    /// Relative variance of the variance: `M4 / M2² − 1/n`. A sensitive
    /// reliability metric -- large values flag that the estimated error is
    /// itself unreliable. 0 when undefined (n < 2 or no spread).
    pub fn variance_of_variance(&self) -> f64 {
        if self.n < 2 || self.m2 <= 0.0 {
            return 0.0;
        }
        let n = self.n as f64;
        (self.m4 / (self.m2 * self.m2) - 1.0 / n).max(0.0)
    }

    /// Population skewness `√n · M3 / M2^{3/2}`. 0 when undefined.
    pub fn skewness(&self) -> f64 {
        if self.n < 2 || self.m2 <= 0.0 {
            return 0.0;
        }
        let n = self.n as f64;
        n.sqrt() * self.m3 / self.m2.powf(1.5)
    }

    /// Population excess kurtosis `n · M4 / M2² − 3`. 0 when undefined.
    pub fn excess_kurtosis(&self) -> f64 {
        if self.n < 2 || self.m2 <= 0.0 {
            return 0.0;
        }
        let n = self.n as f64;
        n * self.m4 / (self.m2 * self.m2) - 3.0
    }
}

/// Lowest magnitude (decimal exponent) tracked by the empirical score PDF.
pub const PDF_LOG_MIN: f64 = -30.0;
/// Highest magnitude (decimal exponent) tracked by the empirical score PDF.
pub const PDF_LOG_MAX: f64 = 30.0;
/// Log-spaced bins per decade of magnitude.
pub const PDF_BINS_PER_DECADE: usize = 4;
/// Total fixed bin count of the empirical score PDF.
pub const PDF_NBINS: usize = ((PDF_LOG_MAX - PDF_LOG_MIN) as usize) * PDF_BINS_PER_DECADE;

/// Empirical probability density of the per-history *total* score, in raw
/// form: a fixed log-spaced histogram of `|total score|`. The bin layout is
/// fixed (constants above) so independent runs combine by summing counts.
/// Bin `i` spans `|x|` in `[10^(LOG_MIN + i/BPD), 10^(LOG_MIN + (i+1)/BPD))`.
/// Number of largest history scores retained for the Hill tail-index fit.
pub const PDF_TAIL_K: usize = 201;

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ScorePdf {
    /// Per-bin counts (length [`PDF_NBINS`]); empty when no sampling
    /// occurred (e.g. the GPU path installs no per-history state).
    pub counts: Vec<u64>,
    /// Histories whose total score was exactly zero (or non-finite).
    pub zero: u64,
    /// The [`PDF_TAIL_K`] largest positive history scores seen, kept sorted
    /// ascending. Used for a Hill tail-index estimate of the PDF tail slope
    /// (far more robust than a histogram fit). Not exposed; about 1.6 KiB
    /// per tally, not per tally bin.
    pub top: Vec<f64>,
}

impl ScorePdf {
    pub fn new() -> Self {
        Self {
            counts: vec![0; PDF_NBINS],
            zero: 0,
            top: Vec::with_capacity(PDF_TAIL_K + 1),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// Record one per-history total score into the histogram and the
    /// top-K tail buffer.
    #[inline]
    pub fn record(&mut self, x: f64) {
        let a = x.abs();
        if a == 0.0 || !a.is_finite() {
            self.zero += 1;
            return;
        }
        let pos = (a.log10() - PDF_LOG_MIN) * PDF_BINS_PER_DECADE as f64;
        let idx = if pos < 0.0 {
            0
        } else {
            (pos as usize).min(PDF_NBINS - 1)
        };
        self.counts[idx] += 1;
        self.push_top(a);
    }

    /// Insert `a` into the ascending top-K buffer (smallest first).
    #[inline]
    fn push_top(&mut self, a: f64) {
        push_top(&mut self.top, a);
    }

    /// Sum another histogram (same fixed layout) into this one and merge the
    /// tail buffers.
    pub fn combine(&mut self, other: &ScorePdf) {
        if other.counts.is_empty() {
            return;
        }
        if self.counts.is_empty() {
            self.counts = other.counts.clone();
            self.zero += other.zero;
            self.top = other.top.clone();
            return;
        }
        for (a, b) in self.counts.iter_mut().zip(other.counts.iter()) {
            *a += *b;
        }
        self.zero += other.zero;
        merge_top(&mut self.top, &other.top);
    }

    /// Lower magnitude edge of bin `i`.
    pub fn bin_lower_edge(i: usize) -> f64 {
        10f64.powf(PDF_LOG_MIN + i as f64 / PDF_BINS_PER_DECADE as f64)
    }

    /// Slope `s` of the large-score PDF tail (`f(x) ∝ x^{-s}`), estimated
    /// with the Hill tail-index estimator over the [`PDF_TAIL_K`] largest
    /// history scores. The tally's variance is well-defined only when
    /// `s > 3`; a light/bounded tail returns a large slope (capped at 10).
    /// Returns 0.0 ("not estimable") when there are too few distinct large
    /// samples to fit.
    pub fn tail_slope(&self) -> f64 {
        hill_tail_slope(&self.top)
    }
}

/// Insert `a` into an ascending buffer of the [`PDF_TAIL_K`] largest scores.
#[inline]
pub fn push_top(top: &mut Vec<f64>, a: f64) {
    if top.len() < PDF_TAIL_K {
        let pos = top.partition_point(|&v| v < a);
        top.insert(pos, a);
    } else if a > top[0] {
        top.remove(0);
        let pos = top.partition_point(|&v| v < a);
        top.insert(pos, a);
    }
}

/// Merge another ascending top-K buffer into `top`, keeping the K largest.
pub fn merge_top(top: &mut Vec<f64>, other: &[f64]) {
    if other.is_empty() {
        return;
    }
    top.extend_from_slice(other);
    top.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = top.len();
    if n > PDF_TAIL_K {
        top.drain(0..n - PDF_TAIL_K);
    }
}

/// Slope `s` of the large-score PDF tail (`f(x) ∝ x^{-s}`) by the Hill
/// tail-index estimator over an ascending top-K buffer (see
/// [`ScorePdf::tail_slope`]). 0.0 when not estimable, capped at 10.
pub fn hill_tail_slope(t: &[f64]) -> f64 {
    if t.len() < 5 {
        return 0.0;
    }
    // Threshold = smallest of the retained top-K (ascending buffer).
    let thresh = t[0];
    if thresh <= 0.0 {
        return 0.0;
    }
    // Hill estimator of the CDF tail index: alpha = (k-1) / Σ ln(x_i / u).
    let mut sum = 0.0;
    let mut count = 0.0;
    for &x in &t[1..] {
        if x > 0.0 {
            sum += (x / thresh).ln();
            count += 1.0;
        }
    }
    if count < 1.0 || sum <= 0.0 {
        // All retained values nearly equal -> extremely light tail.
        return 10.0;
    }
    let alpha = count / sum;
    // PDF tail exponent f(x) ∝ x^{-(alpha+1)}.
    let s = alpha + 1.0;
    if !s.is_finite() || s <= 0.0 {
        return 0.0;
    }
    s.min(10.0)
}

/// The principal modes of the nuclear-data draws a run's control variate is
/// built on: per mode, the variance of a draw's coordinate on it and the
/// nuclide it belongs to, and per replica, that replica's coordinates.
///
/// Mode coordinates have mean zero and no correlation with each other, and
/// their variances are exact (see `yani_transmute::covariance_sample::Modes`),
/// so the linear predictor `Σ_k D_k ξ_k` of a score has variance
/// `Σ_k λ_k D_k²` with no sampling error from the replicas.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplicaModes {
    /// `λ_k` per mode.
    pub variance: Vec<f64>,
    /// The nuclide each mode belongs to.
    pub nuclides: Vec<String>,
    /// Row-major `replicas × modes`: replica `r`'s coordinate `ξ_rk`.
    pub coordinates: Vec<f64>,
}

impl ReplicaModes {
    /// Modes in all.
    pub fn len(&self) -> usize {
        self.variance.len()
    }

    pub fn is_empty(&self) -> bool {
        self.variance.is_empty()
    }
}

/// Per-bin sums over histories of each nuclear-data replica's score, for a
/// tally run with correlated replica weights.
///
/// Every history is transported once with the nominal cross sections and
/// carries one weight ratio per replica; replica `r`'s score in a bin is the
/// nominal score times that ratio. The sums kept per bin are, over histories
/// `h`, `Σ x_hr` and `Σ x_hr²` for each replica, and `Σ x̄_h` and `Σ x̄_h²` for
/// the replica-average score `x̄_h = mean_r x_hr`. Those are exactly what the
/// shared-history variance deconvolution needs (see
/// [`ReplicaSums::nuclear_data_variance`]), and they add across workers,
/// ranks and runs of the same draws.
///
/// With [`ReplicaModes`], each history also carries its score's derivative
/// along every mode, `a_hk`, and the sums add `Σ a_hk` and `Σ a_hk²` per mode
/// and the same four sums as the replicas' for the linear predictor of each
/// replica, `ℓ_hr = y_h + Σ_k a_hk ξ_rk` (`y_h` the nominal score), the
/// control variate.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplicaSums {
    /// Replicas per bin.
    pub replicas: usize,
    /// The seed the replicas' draws came from: sums of two different sets of
    /// draws do not add.
    pub seed: u64,
    /// The control variate's modes, when the run carried them.
    pub modes: Option<std::sync::Arc<ReplicaModes>>,
    /// Row-major `bins × width`: `Σx_1..Σx_R, Σx_1²..Σx_R², Σx̄, Σx̄²`, then
    /// with modes `Σa_1..Σa_K, Σa_1²..Σa_K²` and
    /// `Σℓ_1..Σℓ_R, Σℓ_1²..Σℓ_R², Σℓ̄, Σℓ̄²`.
    pub sums: Vec<f64>,
}

/// The deconvolved spread of `R` replica columns of one bin's sums, laid out
/// `Σx_1..Σx_R, Σx_1²..Σx_R², Σx̄, Σx̄²`: `(S² - noise, noise)`.
fn deconvolved_spread(row: &[f64], r: usize, h: f64) -> (f64, f64) {
    let rf = r as f64;
    let means: Vec<f64> = (0..r).map(|k| row[k] / h).collect();
    let grand = means.iter().sum::<f64>() / rf;
    let spread = means.iter().map(|m| (m - grand).powi(2)).sum::<f64>() / (rf - 1.0);
    let var = |s1: f64, s2: f64| ((s2 - s1 * s1 / h) / (h - 1.0)).max(0.0);
    let replica_var: f64 = (0..r).map(|k| var(row[k], row[r + k])).sum();
    let mean_var = var(row[2 * r], row[2 * r + 1]);
    let noise = (replica_var - rf * mean_var) / (h * (rf - 1.0));
    (spread - noise, noise)
}

impl ReplicaSums {
    pub fn new(
        replicas: usize,
        seed: u64,
        modes: Option<std::sync::Arc<ReplicaModes>>,
        bins: usize,
    ) -> Self {
        let modes = modes.filter(|m| !m.is_empty());
        let mut out = Self {
            replicas,
            seed,
            modes,
            sums: Vec::new(),
        };
        out.sums = vec![0.0; bins * out.width()];
        out
    }

    /// Modes the control variate carries, zero without one.
    pub fn n_modes(&self) -> usize {
        self.modes.as_ref().map_or(0, |m| m.len())
    }

    fn width(&self) -> usize {
        let (r, k) = (self.replicas, self.n_modes());
        if k == 0 {
            2 * r + 2
        } else {
            2 * r + 2 + 2 * k + 2 * r + 2
        }
    }

    /// Bins covered.
    pub fn bins(&self) -> usize {
        self.sums.len() / self.width().max(1)
    }

    /// Fold one history's scores for one bin: the `R` replicas' scores, then
    /// with modes the `K` derivatives along them, and the nominal score.
    pub fn record(&mut self, bin: usize, scores: &[f64], nominal: f64) {
        let (r, k, w) = (self.replicas, self.n_modes(), self.width());
        let row = &mut self.sums[bin * w..(bin + 1) * w];
        fold_replicas(&mut row[..2 * r + 2], &scores[..r]);
        let Some(modes) = self.modes.as_ref() else {
            return;
        };
        let a = &scores[r..r + k];
        let (derivatives, linear) = row[2 * r + 2..].split_at_mut(2 * k);
        for (i, &x) in a.iter().enumerate() {
            derivatives[i] += x;
            derivatives[k + i] += x * x;
        }
        let predicted: Vec<f64> = modes
            .coordinates
            .chunks_exact(k)
            .map(|xi| nominal + xi.iter().zip(a).map(|(x, d)| x * d).sum::<f64>())
            .collect();
        fold_replicas(linear, &predicted);
    }

    /// Add another set of sums of the same draws.
    pub fn add(&mut self, other: &ReplicaSums) -> Result<(), String> {
        if self.replicas != other.replicas
            || self.seed != other.seed
            || self.modes != other.modes
            || self.sums.len() != other.sums.len()
        {
            return Err(format!(
                "cannot combine nuclear-data replicas of different draws \
                 ({} replicas, {} modes, seed {} against {} replicas, {} modes, seed {})",
                self.replicas,
                self.n_modes(),
                self.seed,
                other.replicas,
                other.n_modes(),
                other.seed
            ));
        }
        for (a, b) in self.sums.iter_mut().zip(&other.sums) {
            *a += b;
        }
        Ok(())
    }

    fn row(&self, bin: usize) -> &[f64] {
        let w = self.width();
        &self.sums[bin * w..(bin + 1) * w]
    }

    /// Per mode of one bin, the derivative estimate `D̂_k` and its Monte Carlo
    /// variance `s²(a_k) / H`.
    fn derivatives(&self, bin: usize, h: f64) -> Vec<(f64, f64)> {
        let (r, k) = (self.replicas, self.n_modes());
        let d = &self.row(bin)[2 * r + 2..2 * r + 2 + 2 * k];
        (0..k)
            .map(|i| {
                let (s1, s2) = (d[i], d[k + i]);
                let var = ((s2 - s1 * s1 / h) / (h - 1.0)).max(0.0);
                (s1 / h, var / h)
            })
            .collect()
    }

    /// Per bin, the average over replicas of each replica's mean score over
    /// `histories`: the expected score over the nuclear-data uncertainty.
    ///
    /// With modes, the replicas' linear predictors, whose expectation is the
    /// nominal score exactly, are subtracted as a control variate, which
    /// leaves only the nonlinear part to the replicas' sampling.
    pub fn replica_mean(&self, histories: u64) -> Vec<f64> {
        let (r, h) = (self.replicas, histories.max(1) as f64);
        (0..self.bins())
            .map(|b| {
                let mean = self.row(b)[2 * r] / h;
                match self.modes.as_ref() {
                    None => mean,
                    Some(modes) => {
                        let k = modes.len();
                        let shift: f64 = self
                            .derivatives(b, h)
                            .iter()
                            .enumerate()
                            .map(|(i, (d, _))| {
                                let centre =
                                    (0..r).map(|q| modes.coordinates[q * k + i]).sum::<f64>()
                                        / r as f64;
                                d * centre
                            })
                            .sum();
                        mean - shift
                    }
                }
            })
            .collect()
    }

    /// Per bin, the nuclear-data variance of the score with the Monte Carlo
    /// noise of the shared histories deconvolved, and the noise removed.
    ///
    /// Without modes, the spread of the replica means over replicas, `S²`,
    /// has expectation `Var_ND + noise`, the noise being the Monte Carlo
    /// variance of each replica's deviation from the replica average. With
    /// every replica scored on the same histories that is
    ///
    /// ```text
    /// noise = (Σ_r s²(x_r) - R s²(x̄)) / (H (R - 1))
    /// ```
    ///
    /// with `s²` the per-history sample variance, which the sums give
    /// exactly. `S² - noise` is then unbiased for `Var_ND` (Clements, Geraci,
    /// Olson, Palmer, JQSRT 319 (2024) 108958, adapted to shared histories).
    ///
    /// With modes, the replicas' linear predictors `ℓ_r` are a control
    /// variate whose variance over draws is known exactly:
    ///
    /// ```text
    /// Var_ND = Σ_k λ_k D_k² + [S²(x) - S²(ℓ)]
    /// ```
    ///
    /// each term with its own noise deconvolved (`D̂_k²` by `s²(a_k) / H`).
    /// The bracket has expectation `Var_ND - Σ_k λ_k D_k²` for any response,
    /// so the estimate stays unbiased however nonlinear the response is,
    /// while its sampling error over the draws shrinks to that of the
    /// response's nonlinear part, and of whatever the kept modes miss.
    ///
    /// The estimate can come out negative where noise swamps it; it is
    /// returned as it is, for the caller to flag.
    pub fn nuclear_data_variance(&self, histories: u64) -> Vec<(f64, f64)> {
        let r = self.replicas;
        let h = histories as f64;
        if r < 2 || histories < 2 {
            return vec![(0.0, 0.0); self.bins()];
        }
        (0..self.bins())
            .map(|b| {
                let row = self.row(b);
                let (replicas, noise) = deconvolved_spread(&row[..2 * r + 2], r, h);
                let Some(modes) = self.modes.as_ref() else {
                    return (replicas, noise);
                };
                let k = modes.len();
                let (linear, linear_noise) = self.linear_terms(b, h);
                let (predicted, predicted_noise) =
                    deconvolved_spread(&row[2 * r + 2 + 2 * k..], r, h);
                (
                    linear + replicas - predicted,
                    linear_noise + noise - predicted_noise,
                )
            })
            .collect()
    }

    /// One bin's `Σ_k λ_k D̂_k²` with its noise deconvolved, and that noise.
    fn linear_terms(&self, bin: usize, h: f64) -> (f64, f64) {
        let Some(modes) = self.modes.as_ref() else {
            return (0.0, 0.0);
        };
        self.derivatives(bin, h)
            .iter()
            .zip(&modes.variance)
            .fold((0.0, 0.0), |(v, n), ((d, var), l)| {
                (v + l * (d * d - var), n + l * var)
            })
    }

    /// Per bin, the first-order nuclear-data variance `Σ_k λ_k D_k²` over the
    /// kept modes, noise deconvolved, when the run carried modes.
    pub fn linear_variance(&self, histories: u64) -> Option<Vec<f64>> {
        self.modes.as_ref()?;
        let h = histories as f64;
        if histories < 2 {
            return Some(vec![0.0; self.bins()]);
        }
        Some(
            (0..self.bins())
                .map(|b| self.linear_terms(b, h).0)
                .collect(),
        )
    }

    /// Per nuclide, per bin, its share of [`Self::linear_variance`]. Modes
    /// belong to one nuclide each and are uncorrelated, so the shares add up
    /// to the first-order variance exactly.
    pub fn linear_variance_by_nuclide(
        &self,
        histories: u64,
    ) -> Option<std::collections::BTreeMap<String, Vec<f64>>> {
        let modes = self.modes.as_ref()?;
        let h = histories as f64;
        let mut out: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        for name in &modes.nuclides {
            out.entry(name.clone())
                .or_insert_with(|| vec![0.0; self.bins()]);
        }
        if histories < 2 {
            return Some(out);
        }
        for b in 0..self.bins() {
            for ((d, var), (l, name)) in self
                .derivatives(b, h)
                .iter()
                .zip(modes.variance.iter().zip(&modes.nuclides))
            {
                out.get_mut(name).expect("every mode's nuclide")[b] += l * (d * d - var);
            }
        }
        Some(out)
    }

    /// Per bin, the Monte Carlo standard error of one replica's mean, averaged
    /// over replicas: how converged each replica is, for comparison with the
    /// nuclear-data standard deviation.
    pub fn replica_standard_error(&self, histories: u64) -> Vec<f64> {
        let r = self.replicas;
        let h = histories as f64;
        if histories < 2 {
            return vec![0.0; self.bins()];
        }
        (0..self.bins())
            .map(|b| {
                let row = self.row(b);
                let v: f64 = (0..r)
                    .map(|k| ((row[r + k] - row[k] * row[k] / h) / (h - 1.0)).max(0.0))
                    .sum::<f64>()
                    / r as f64;
                (v / h).sqrt()
            })
            .collect()
    }
}

/// Fold one history's `R` scores into sums laid out `Σx_1..Σx_R,
/// Σx_1²..Σx_R², Σx̄, Σx̄²`.
fn fold_replicas(row: &mut [f64], scores: &[f64]) {
    let r = scores.len();
    let mut mean = 0.0;
    for (k, &x) in scores.iter().enumerate() {
        row[k] += x;
        row[r + k] += x * x;
        mean += x;
    }
    mean /= r as f64;
    row[2 * r] += mean;
    row[2 * r + 1] += mean * mean;
}

/// Classes a history's scores are tagged with, folded onto rows before their
/// statistics are taken, so the statistics are those of the folded quantity,
/// exactly.
///
/// A tally with a class fold keeps `rows x width` bins, `width` being its own
/// number of bins. Each score is made by a particle of some class `k` (see
/// [`WelfordWorkerState::class`]); a score without a class is dropped. At the
/// end of a history, row `r`, bin `u` of the history's folded score is
/// `sum_k coeffs[k][r] * x_k(u)`, `x_k(u)` the history's raw score of class `k`
/// in bin `u`. A mean of a folded quantity is the folded mean, but its
/// variance is not the folded variance, because the classes one history
/// scores are correlated; folding each history first makes it so.
///
/// The raw sums of each class (`sum over histories of x_k(u)`) are kept too,
/// shared by every worker, since any other linear map of the means (a share
/// per class, say) can be taken from them afterwards. Only the classes that
/// score get them.
///
/// Nuclear-data replica scores are folded the same way, each replica with
/// coefficients of its own when it has them ([`Self::with_replica_coeffs`]),
/// and the control variate's mode derivatives with the nominal ones.
///
/// Used by the shutdown dose, whose classes are (irradiation, observed
/// configuration, parent radionuclide), whose rows are schedule steps and
/// whose coefficients are time correction factors.
#[derive(Debug)]
pub struct ClassFold {
    width: usize,
    rows: usize,
    /// Per class, its nonzero `(row, coefficient)` pairs.
    coeffs: std::sync::Arc<Vec<Vec<(u32, f64)>>>,
    /// Per replica, per class, its `(row, coefficient)` pairs, when the
    /// replicas fold with coefficients of their own.
    replica_coeffs: Option<std::sync::Arc<ReplicaCoeffs>>,
    /// Class -> its raw per-bin sums over every worker's histories so far.
    sums: std::sync::Mutex<rustc_hash::FxHashMap<u32, Vec<f64>>>,
    /// The folded bins' Welford state (`rows x width`), shared by every
    /// worker in stripes of [`FOLD_STRIPE`] bins under a lock each, rather
    /// than one dense copy per worker: a history touches few bins, so
    /// the workers seldom wait on each other. Each bin takes the same
    /// sequence of updates a worker's own copy would, so a one-thread run
    /// is unchanged to the bit.
    bins: Vec<std::sync::Mutex<Vec<WelfordBin>>>,
}

/// Folded bins per lock of [`ClassFold`]'s shared Welford state.
const FOLD_STRIPE: usize = 1024;

/// Raw class sums a worker holds before handing them to the shared ones: a
/// bound on that memory, and on how often a worker takes the lock.
const CLASS_SUMS_PENDING: usize = 1 << 16;

/// Per replica, per class, its nonzero `(row, coefficient)` pairs.
pub type ReplicaCoeffs = Vec<Vec<Vec<(u32, f64)>>>;

impl ClassFold {
    /// A fold of a tally of `width` bins onto `rows` rows, `coeffs[k]` being
    /// class `k`'s nonzero `(row, coefficient)` pairs.
    pub fn new(
        width: usize,
        rows: usize,
        coeffs: std::sync::Arc<Vec<Vec<(u32, f64)>>>,
    ) -> Result<Self, String> {
        if width == 0 || rows == 0 {
            return Err(format!(
                "a class fold needs bins and rows, got {width} bins and {rows} rows"
            ));
        }
        if rows
            .checked_mul(width)
            .is_none_or(|n| n > u32::MAX as usize)
        {
            return Err(format!(
                "{rows} rows of {width} bins is more than a tally can hold \
                 ({} bins at most)",
                u32::MAX
            ));
        }
        if coeffs.len() >= u32::MAX as usize {
            return Err(format!("{} classes are too many", coeffs.len()));
        }
        for (k, c) in coeffs.iter().enumerate() {
            if let Some(&(r, v)) = c
                .iter()
                .find(|(r, v)| *r as usize >= rows || !v.is_finite())
            {
                return Err(format!(
                    "class {k} has coefficient {v} on row {r}; coefficients must be \
                     finite and on one of the {rows} rows"
                ));
            }
        }
        let out = rows * width;
        Ok(Self {
            width,
            rows,
            coeffs,
            replica_coeffs: None,
            sums: Default::default(),
            bins: (0..out.div_ceil(FOLD_STRIPE))
                .map(|i| {
                    let n = FOLD_STRIPE.min(out - i * FOLD_STRIPE);
                    std::sync::Mutex::new(vec![WelfordBin::ZERO; n])
                })
                .collect(),
        })
    }

    /// Fold replica `r`'s scores with `coeffs[r]` (laid out as the nominal
    /// coefficients) rather than the nominal ones.
    pub fn with_replica_coeffs(
        mut self,
        coeffs: std::sync::Arc<ReplicaCoeffs>,
    ) -> Result<Self, String> {
        if let Some(c) = coeffs.iter().find(|c| c.len() != self.coeffs.len()) {
            return Err(format!(
                "replica coefficients for {} classes, the fold has {}",
                c.len(),
                self.coeffs.len()
            ));
        }
        self.replica_coeffs = Some(coeffs);
        Ok(self)
    }

    /// Apply one history's folded scores, `(bin, score)` sorted by bin, to
    /// the shared Welford state, taking each stripe's lock once.
    fn update(&self, scores: &[(u32, f64)]) {
        for run in scores.chunk_by(|a, b| a.0 as usize / FOLD_STRIPE == b.0 as usize / FOLD_STRIPE)
        {
            let stripe = run[0].0 as usize / FOLD_STRIPE;
            let mut bins = self.bins[stripe].lock().unwrap_or_else(|p| p.into_inner());
            for &(b, x) in run {
                bins[b as usize % FOLD_STRIPE].update(x);
            }
        }
    }

    /// The folded bins' Welford state over every worker's histories, taken
    /// out (the fold is left at zero for its next run). Call once every
    /// worker has finished.
    pub fn take_bins(&self) -> Vec<WelfordBin> {
        let mut out = Vec::with_capacity(self.out_bins());
        for stripe in &self.bins {
            let mut bins = stripe.lock().unwrap_or_else(|p| p.into_inner());
            out.extend_from_slice(&bins);
            bins.fill(WelfordBin::ZERO);
        }
        out
    }

    /// Bins after the fold: `rows` blocks of the tally's bins.
    pub fn out_bins(&self) -> usize {
        self.rows * self.width
    }

    /// Whether class `k` contributes to any row.
    #[inline]
    pub fn scores(&self, k: u32) -> bool {
        self.coeffs.get(k as usize).is_some_and(|c| !c.is_empty())
    }

    /// The raw per-bin sums of every class that scored, by class, taken out.
    /// Call once every worker has handed its sums over (a worker does when
    /// it is combined or finalized).
    pub fn take_sums(&self) -> Vec<(u32, Vec<f64>)> {
        let mut sums: Vec<(u32, Vec<f64>)> =
            std::mem::take(&mut *self.sums.lock().unwrap_or_else(|p| p.into_inner()))
                .into_iter()
                .collect();
        sums.sort_unstable_by_key(|s| s.0);
        sums
    }

    /// Add a worker's pending raw sums, keyed `class * width + bin`.
    fn absorb(&self, pending: &mut rustc_hash::FxHashMap<u64, f64>) {
        if pending.is_empty() {
            return;
        }
        let w = self.width as u64;
        let mut sums = self.sums.lock().unwrap_or_else(|p| p.into_inner());
        for (key, x) in pending.drain() {
            let k = (key / w) as u32;
            sums.entry(k).or_insert_with(|| vec![0.0; self.width])[(key % w) as usize] += x;
        }
    }
}

/// A tally's class fold and the worker's own state of it.
#[derive(Debug)]
pub struct FoldState {
    pub fold: std::sync::Arc<ClassFold>,
    /// The current history's raw scores, keyed `class * width + bin`.
    scratch: rustc_hash::FxHashMap<u64, f64>,
    /// The current history's raw replica scores, keyed as `scratch`.
    replica_scratch: rustc_hash::FxHashMap<u64, Vec<f64>>,
    /// Raw sums of this worker's histories not yet handed to the fold.
    pending: rustc_hash::FxHashMap<u64, f64>,
    /// The current history's folded scores, sorted by bin for
    /// [`ClassFold::update`].
    folded: Vec<(u32, f64)>,
}

/// Per-tally state for one rayon worker: Welford accumulator + per-
/// history sparse scratch.
///
/// Scratch is a hash map (`FxHashMap<bin_idx, summed_value>`) rather
/// than three dense Vecs (`scratch`, `scratch_touched`, `touched_bins`)
/// because on a 1M-bin tally the dense form occupies ~9 MB per worker
/// and every per-event `add_contribution` is a random touch into that
/// 9 MB -- guaranteed L3 miss when the welford state (32 MB / worker)
/// also lives nearby. The sparse map holds only the ~100–500 bins
/// actually touched in the current history (≲ 8 KB), so per-event
/// reads/writes stay in L1.
#[derive(Debug)]
pub struct WelfordTallyWorker {
    /// Per-bin (n_touched, mean, M2) Welford state. Dense -- must allow
    /// O(1) random access at fold time and is what `combine` /
    /// `finalize` consume.
    pub welford: Vec<WelfordBin>,
    /// Per-history sparse scratch: `bin_idx -> sum_of_contributions`
    /// for bins touched in the currently-in-progress history. Cleared
    /// at the end of each history. FxHash is used because keys are
    /// already-uniform u32 indices -- no need to pay SipHash's overhead.
    pub scratch_map: rustc_hash::FxHashMap<u32, f64>,
    /// Moments of this tally's per-history *total* score (sum over all
    /// bins). Updated once per history from the scratch walk -- a handful
    /// of scalars, no per-bin cost. Drives the tally-level reliability
    /// metrics.
    pub agg: AggMoments,
    /// Empirical PDF of the per-history total score (raw histogram).
    pub score_pdf: ScorePdf,
    /// Raw per-history products `sum_h x_hi x_hj`, packed upper triangle,
    /// when the tally asked for its covariance ([`crate::Tally::covariance`]).
    ///
    /// Raw sums rather than Welford co-moments: a co-moment update touches
    /// every pair of bins every history, including the untouched ones whose
    /// deviation from the running mean is not zero, so it cannot be sparse.
    /// Raw products change only where a history scored, add across workers,
    /// runs and ranks, and give the covariance once, at the end.
    pub comoment: Option<Vec<f64>>,
    /// Each voxel's sums over energy and parent bins, on a mesh tally with
    /// several of either.
    pub mesh_sums: Option<MeshSumWorker>,
    /// Nuclear-data replica sums, and the current history's per-replica
    /// scratch, when the run carries correlated replica weights.
    pub replicas: Option<(ReplicaSums, rustc_hash::FxHashMap<u32, Vec<f64>>)>,
    /// A class fold applied to each history's scores before the Welford
    /// walk; then `welford` holds the folded bins. See [`ClassFold`].
    pub fold: Option<FoldState>,
    /// Per-bin ascending buffer of the [`PDF_TAIL_K`] largest scores, for
    /// a per-bin tail slope. Empty until a bin is first scored.
    pub top: Option<Vec<Vec<f64>>>,
}

/// Offset of row `r`'s diagonal in a packed upper triangle of size `n`.
#[inline]
pub(crate) fn packed_row(r: usize, n: usize) -> usize {
    r * n - r * r.saturating_sub(1) / 2
}

impl WelfordTallyWorker {
    pub fn new(num_bins: usize) -> Self {
        Self {
            welford: vec![WelfordBin::ZERO; num_bins],
            // Capacity hint: enough to avoid most rehashes during a
            // single history. 256 entries × 12 B ≈ 3 KB; cheap, well
            // within L1.
            scratch_map: rustc_hash::FxHashMap::with_capacity_and_hasher(256, Default::default()),
            agg: AggMoments::ZERO,
            score_pdf: ScorePdf::new(),
            comoment: None,
            mesh_sums: None,
            replicas: None,
            fold: None,
            top: None,
        }
    }

    /// Bin `b`'s moments over the histories that touched it.
    pub fn bin_moments(&self, b: usize) -> AggMoments {
        self.welford[b].moments()
    }
}

/// Per-rayon-worker accumulator state. Lives in the worker's fold
/// closure, gets combined pairwise in `.reduce()` after the fold
/// completes.
#[derive(Debug)]
pub struct WelfordWorkerState {
    /// One per tally (indexed by tally position in the model's
    /// `tallies` list). Order is preserved from the input.
    pub tallies: Vec<WelfordTallyWorker>,
    /// Total source histories processed by this worker. Increments
    /// once per `finish_history`. After combine, this is the sum
    /// across all workers folded in.
    pub n_histories: u64,
    /// Forward importance estimation, on the passes that ask for it: the
    /// scores of some tallies are credited to the window bins the scoring
    /// track and its ancestors entered (see [`crate::importance`]).
    pub importance: Option<Box<crate::importance::ImportanceState>>,
    /// Where scores come from, on a run that traces it: each score credited
    /// to the window bin in which the scoring track's weight was last raised
    /// by roulette (see [`crate::origins`]).
    pub origins: Option<Box<crate::origins::OriginState>>,
    /// The class of the particle being transported, which a class-folded
    /// tally scores under (see [`ClassFold`]); [`NO_CLASS`] when it has none,
    /// and then such a tally drops its scores. Other tallies ignore it.
    pub class: u32,
}

/// [`WelfordWorkerState::class`] of a particle without a class.
pub const NO_CLASS: u32 = u32::MAX;

impl WelfordWorkerState {
    /// Allocate a fresh per-worker state, sized by per-tally bin counts.
    pub fn new(tally_num_bins: &[usize]) -> Self {
        Self {
            tallies: tally_num_bins
                .iter()
                .copied()
                .map(WelfordTallyWorker::new)
                .collect(),
            n_histories: 0,
            importance: None,
            origins: None,
            class: NO_CLASS,
        }
    }

    /// Trace where each tally's scores come from (see [`crate::origins`]).
    pub fn with_origins(mut self) -> Self {
        self.origins = Some(Box::new(crate::origins::OriginState::new(
            self.tallies.len(),
        )));
        self
    }

    /// Estimate forward importances (see [`crate::importance`]).
    pub fn with_importance(mut self, state: crate::importance::ImportanceState) -> Self {
        self.importance = Some(Box::new(state));
        self
    }

    /// Accumulate per-history products for the tallies flagged in `flags`,
    /// parallel to the tallies this state was built for. See
    /// [`WelfordTallyWorker::comoment`].
    pub fn with_covariance(mut self, flags: &[bool]) -> Self {
        for (t, &on) in self.tallies.iter_mut().zip(flags) {
            if on {
                let n = t.welford.len();
                t.comoment = Some(vec![0.0; packed_row(n, n)]);
            }
        }
        self
    }

    /// Follow each voxel's sums over energy and parent bins of the tallies
    /// given axes, parallel to the tallies this state was built for. A
    /// class-folded tally keeps none: its bins are laid out by the fold.
    pub fn with_mesh_sums(mut self, axes: &[Option<MeshSumAxes>]) -> Self {
        for (t, axes) in self.tallies.iter_mut().zip(axes) {
            t.mesh_sums = axes
                .filter(|_| t.fold.is_none())
                .map(|axes| MeshSumWorker::new(axes, t.welford.len()));
        }
        self
    }

    /// Keep nuclear-data replica sums, `replicas` per bin from draws seeded
    /// by `seed`, for the tallies flagged in `flags`. See [`ReplicaSums`].
    pub fn with_replicas(
        mut self,
        flags: &[bool],
        replicas: usize,
        seed: u64,
        modes: Option<std::sync::Arc<ReplicaModes>>,
    ) -> Self {
        for (t, &on) in self.tallies.iter_mut().zip(flags) {
            if on {
                t.replicas = Some((
                    ReplicaSums::new(replicas, seed, modes.clone(), t.welford.len()),
                    rustc_hash::FxHashMap::default(),
                ));
            }
        }
        self
    }

    /// Fold each history's scores of the tallies given a fold, by class,
    /// before taking their statistics (see [`ClassFold`]); `welford` then
    /// holds the folded bins, and replica sums are kept over them. Not
    /// combinable with covariance.
    pub fn with_class_folds(
        mut self,
        folds: &[Option<std::sync::Arc<ClassFold>>],
    ) -> Result<Self, String> {
        for (t, fold) in self.tallies.iter_mut().zip(folds) {
            let Some(fold) = fold else { continue };
            if t.welford.len() != fold.width {
                return Err(format!(
                    "a class fold of {} bins was given to a tally of {}",
                    fold.width,
                    t.welford.len()
                ));
            }
            if t.comoment.is_some() {
                return Err("a folded tally keeps no covariance".into());
            }
            if let Some((sums, _)) = t.replicas.as_mut() {
                if let Some(c) = fold
                    .replica_coeffs
                    .as_ref()
                    .filter(|c| c.len() != sums.replicas)
                {
                    return Err(format!(
                        "a class fold with coefficients for {} replicas was given to a tally \
                         of {}",
                        c.len(),
                        sums.replicas
                    ));
                }
                *sums = ReplicaSums::new(
                    sums.replicas,
                    sums.seed,
                    sums.modes.clone(),
                    fold.out_bins(),
                );
            }
            // The folded bins live in the fold, shared by every worker.
            t.welford = Vec::new();
            t.fold = Some(FoldState {
                fold: fold.clone(),
                scratch: Default::default(),
                replica_scratch: Default::default(),
                pending: Default::default(),
                folded: Vec::new(),
            });
        }
        Ok(self)
    }

    /// Hand every class fold this worker's raw class sums.
    pub fn hand_over_class_sums(&mut self) {
        for t in self.tallies.iter_mut() {
            if let Some(f) = t.fold.as_mut() {
                f.fold.absorb(&mut f.pending);
            }
        }
    }

    /// Keep each bin's largest scores, for the tail slope a run stopping on
    /// convergence checks at the strict level. Call after
    /// [`Self::with_class_folds`], which resizes the bins.
    pub fn with_bin_tails(mut self) -> Self {
        for t in self.tallies.iter_mut() {
            let n = t
                .fold
                .as_ref()
                .map_or(t.welford.len(), |f| f.fold.out_bins());
            t.top = Some(vec![Vec::new(); n]);
        }
        self
    }

    /// Whether `tally_idx` keeps replica sums.
    #[inline]
    pub fn has_replicas(&self, tally_idx: usize) -> bool {
        self.tallies[tally_idx].replicas.is_some()
    }

    /// Add a contribution to every replica of a bin in the current history:
    /// replica `k` gets `value * factors[k]`, and with modes, after the `R`
    /// replicas, the derivative along mode `k` gets `value * factors[R + k]`.
    /// A tally without replica sums ignores it.
    #[inline]
    pub fn add_replica_contribution(
        &mut self,
        tally_idx: usize,
        bin_idx: usize,
        value: f64,
        factors: &[f64],
    ) {
        let class = self.class;
        let t = &mut self.tallies[tally_idx];
        let Some((sums, scratch)) = t.replicas.as_mut() else {
            return;
        };
        let n = sums.replicas + sums.n_modes();
        let slot = match t.fold.as_mut() {
            None => scratch
                .entry(bin_idx as u32)
                .or_insert_with(|| vec![0.0; n]),
            Some(_) if class == NO_CLASS => return,
            Some(f) => f
                .replica_scratch
                .entry(class as u64 * f.fold.width as u64 + bin_idx as u64)
                .or_insert_with(|| vec![0.0; n]),
        };
        for (s, f) in slot.iter_mut().zip(factors) {
            *s += value * f;
        }
    }

    /// Add a per-step contribution to a bin in the currently-in-progress
    /// history. Hot path -- kept inline. `scratch_map.entry(...)` is one
    /// hash lookup against the L1-resident sparse-touched-bins map; on
    /// first touch in this history it inserts a `0.0` slot, on
    /// subsequent touches it returns the existing slot.
    ///
    /// Signed contributions that cancel back to zero mid-history are
    /// fine: the slot stays in `scratch_map` until `finish_history`
    /// drains it, so the bin still contributes one Welford update at
    /// history-end (with `value = 0.0`), exactly as the dense-array
    /// implementation did before.
    #[inline]
    pub fn add_contribution(&mut self, tally_idx: usize, bin_idx: usize, value: f64) {
        let class = self.class;
        let t = &mut self.tallies[tally_idx];
        match t.fold.as_mut() {
            None => {
                *t.scratch_map.entry(bin_idx as u32).or_insert(0.0) += value;
                if let Some(origins) = self.origins.as_deref_mut() {
                    origins.score(tally_idx, value);
                }
            }
            // A class-folded tally scores a particle under its class, and
            // nothing of a particle without one.
            Some(_) if class == NO_CLASS => return,
            Some(f) => {
                let key = class as u64 * f.fold.width as u64 + bin_idx as u64;
                *f.scratch.entry(key).or_insert(0.0) += value;
            }
        }
        if let Some(importance) = self.importance.as_deref_mut() {
            importance.score(tally_idx, bin_idx, class, value);
        }
    }

    /// Called when a source history finishes (after all secondaries
    /// die). Walks the sparse `scratch_map` and applies the per-bin
    /// Welford update for each touched bin, then clears the map.
    ///
    /// Iteration order is whatever the hash map gives us -- Welford
    /// updates are independent across slots, so order doesn't change
    /// the result.
    pub fn finish_history(&mut self) {
        self.n_histories += 1;
        if let Some(importance) = self.importance.as_deref_mut() {
            importance.finish_history();
        }
        if let Some(origins) = self.origins.as_deref_mut() {
            origins.finish_history();
        }
        for t in self.tallies.iter_mut() {
            // Fold the history's raw class scores onto the rows, keeping
            // their raw sums, and walk the folded bins below instead.
            if let Some(f) = t.fold.as_mut() {
                let w = f.fold.width as u64;
                for (&key, &x) in f.scratch.iter() {
                    let (k, u) = ((key / w) as usize, (key % w) as usize);
                    for &(row, c) in &f.fold.coeffs[k] {
                        let out = (row as usize * f.fold.width + u) as u32;
                        *t.scratch_map.entry(out).or_insert(0.0) += c * x;
                    }
                    *f.pending.entry(key).or_insert(0.0) += x;
                }
                f.scratch.clear();
                // Each replica with its own coefficients, the mode
                // derivatives with the nominal ones.
                if let Some((sums, out)) = t.replicas.as_mut() {
                    let (r, n) = (sums.replicas, sums.replicas + sums.n_modes());
                    for (&key, xs) in f.replica_scratch.iter() {
                        let (k, u) = ((key / w) as usize, (key % w) as usize);
                        let nominal = &f.fold.coeffs[k];
                        for j in 0..n {
                            let coeffs = match &f.fold.replica_coeffs {
                                Some(c) if j < r => &c[j][k],
                                _ => nominal,
                            };
                            for &(row, c) in coeffs {
                                let bin = (row as usize * f.fold.width + u) as u32;
                                out.entry(bin).or_insert_with(|| vec![0.0; n])[j] += c * xs[j];
                            }
                        }
                    }
                    f.replica_scratch.clear();
                }
                if f.pending.len() >= CLASS_SUMS_PENDING {
                    f.fold.absorb(&mut f.pending);
                }
            }
            // Sum the per-history total score while doing the per-bin Welford
            // walk we already do -- so the tally-level moments / PDF cost one
            // add per touched bin plus a constant per history, never touching
            // the per-event hot path. Untouched tallies record a zero sample.
            // The history's sparse vector into the products, before the
            // scratch is drained below. Sorted so each pair is visited once,
            // with the row the lower index.
            if let Some(p) = t.comoment.as_mut() {
                let n = t.welford.len();
                let mut entries: Vec<(usize, f64)> = t
                    .scratch_map
                    .iter()
                    .map(|(&b, &x)| (b as usize, x))
                    .collect();
                entries.sort_unstable_by_key(|e| e.0);
                for (a, &(i, xi)) in entries.iter().enumerate() {
                    let row = packed_row(i, n);
                    for &(j, xj) in &entries[a..] {
                        p[row + (j - i)] += xi * xj;
                    }
                }
            }
            if let Some(sums) = t.mesh_sums.as_mut() {
                sums.record(&t.scratch_map);
            }
            // The replicas fold first: the control variate's linear predictor
            // starts from the bin's nominal score, which the scratch holds.
            if let Some((sums, scratch)) = t.replicas.as_mut() {
                for (&bin, scores) in scratch.iter() {
                    let nominal = t.scratch_map.get(&bin).copied().unwrap_or(0.0);
                    sums.record(bin as usize, scores, nominal);
                }
                scratch.clear();
            }
            let mut total = 0.0;
            for (&bin_u32, &x) in t.scratch_map.iter() {
                let b = bin_u32 as usize;
                match t.fold.as_mut() {
                    Some(f) => f.folded.push((bin_u32, x)),
                    None => t.welford[b].update(x),
                }
                if let Some(top) = t.top.as_mut() {
                    let a = x.abs();
                    if a > 0.0 && a.is_finite() {
                        push_top(&mut top[b], a);
                    }
                }
                total += x;
            }
            if let Some(f) = t.fold.as_mut() {
                f.folded.sort_unstable_by_key(|e| e.0);
                f.fold.update(&f.folded);
                f.folded.clear();
            }
            t.scratch_map.clear();
            t.agg.update(total);
            t.score_pdf.record(total);
        }
    }

    /// Chen pairwise combine of two worker states. The result has
    /// `n_histories = a.n_histories + b.n_histories`; per-bin Welford
    /// state is combined treating each side's `n_touched[bin]` as the
    /// local sample count (Chen handles unequal n per bin correctly).
    /// Used in the rayon `.reduce()` step.
    pub fn combine(mut self, other: WelfordWorkerState) -> WelfordWorkerState {
        debug_assert_eq!(
            self.tallies.len(),
            other.tallies.len(),
            "worker state shapes must match"
        );
        for (a, mut b) in self.tallies.iter_mut().zip(other.tallies) {
            debug_assert_eq!(
                a.welford.len(),
                b.welford.len(),
                "per-tally bin counts must match"
            );
            combine_bins(&mut a.welford, &b.welford);
            if let (Some(a), Some(b)) = (a.mesh_sums.as_mut(), b.mesh_sums.as_ref()) {
                combine_bins(&mut a.welford, &b.welford);
            }
            a.agg.combine(&b.agg);
            a.score_pdf.combine(&b.score_pdf);
            // Only a run's convergence checkpoints read these, never its
            // combined result.
            a.top = None;
            if let (Some(pa), Some(pb)) = (a.comoment.as_mut(), b.comoment.as_ref()) {
                for (x, y) in pa.iter_mut().zip(pb) {
                    *x += y;
                }
            }
            if let (Some((ra, _)), Some((rb, _))) = (a.replicas.as_mut(), b.replicas.as_ref()) {
                ra.add(rb).expect("workers of one run share their draws");
            }
            // Class sums live in the shared fold: hand both workers' over.
            for f in [a.fold.as_mut(), b.fold.as_mut()].into_iter().flatten() {
                f.fold.absorb(&mut f.pending);
            }
        }
        self.n_histories += other.n_histories;
        if let (Some(a), Some(b)) = (self.importance.as_deref_mut(), other.importance.as_deref()) {
            a.tally.merge(&b.tally);
        }
        if let (Some(a), Some(b)) = (self.origins.as_deref_mut(), other.origins.as_deref()) {
            a.tally.merge(&b.tally);
        }
        self
    }

    /// Apply lazy zero-fold to produce the global Welford state.
    /// For each bin with `n_touched < n_histories`, Chen-combine in
    /// `(n_histories - n_touched, 0, 0)` to bring the bin's effective
    /// sample count up to `n_histories`. Returns the global stats.
    pub fn finalize(mut self) -> WelfordGlobalStats {
        self.hand_over_class_sums();
        let n_hist = self.n_histories;
        let n_hist_f = n_hist as f64;
        let per_tally: Vec<WelfordTallyStats> = self
            .tallies
            .into_iter()
            .map(|mut t| {
                if let Some(f) = &t.fold {
                    t.welford = f.fold.take_bins();
                }
                let mut mean: Vec<f64> = t.welford.iter().map(|w| w.mean).collect();
                let mut m2: Vec<f64> = t.welford.iter().map(|w| w.m2).collect();
                let mut m3: Vec<f64> = t.welford.iter().map(|w| w.m3).collect();
                let mut m4: Vec<f64> = t.welford.iter().map(|w| w.m4).collect();
                let agg = t.agg;
                let score_pdf = t.score_pdf;
                let comoment = t.comoment;
                let replicas = t.replicas.map(|(sums, _)| sums);
                let mesh_sums = t.mesh_sums.map(|sums| MeshSums {
                    axes: sums.axes,
                    m2: sums
                        .welford
                        .iter()
                        .map(|w| w.zero_folded_m2(n_hist))
                        .collect(),
                });
                if n_hist == 0 {
                    return WelfordTallyStats {
                        mean,
                        m2,
                        m3,
                        m4,
                        n_histories: 0,
                        agg,
                        score_pdf,
                        comoment,
                        mesh_sums,
                        replicas,
                    };
                }
                for i in 0..mean.len() {
                    let n_touched = t.welford[i].n_touched as f64;
                    if n_touched == 0.0 {
                        // Bin never touched; mean and m2 stay 0; new_n = K.
                        continue;
                    }
                    if n_touched as u64 == n_hist {
                        // No zero-fold needed; bin was touched every history.
                        continue;
                    }
                    let k_zeros = n_hist_f - n_touched;
                    let mean_orig = mean[i];
                    // M3/M4 from the moments before the fold below.
                    [m3[i], m4[i]] = merged_higher(
                        AggMoments {
                            n: t.welford[i].n_touched as u64,
                            mean: mean_orig,
                            m2: m2[i],
                            m3: m3[i],
                            m4: m4[i],
                        },
                        &AggMoments {
                            n: n_hist - t.welford[i].n_touched as u64,
                            ..AggMoments::ZERO
                        },
                    );
                    // Chen combine of (n_touched, mean, m2) with (k_zeros, 0, 0).
                    mean[i] = mean_orig * n_touched / n_hist_f;
                    m2[i] += mean_orig * mean_orig * n_touched * k_zeros / n_hist_f;
                }
                WelfordTallyStats {
                    mean,
                    m2,
                    m3,
                    m4,
                    n_histories: n_hist,
                    agg,
                    score_pdf,
                    comoment,
                    mesh_sums,
                    replicas,
                }
            })
            .collect();
        WelfordGlobalStats { per_tally }
    }
}

/// Final global Welford stats per tally, after lazy zero-fold.
/// Consumed by the tally's `get_mean` / `get_standard_deviation` / etc. when
/// `welford` is enabled.
#[derive(Debug, Clone)]
pub struct WelfordGlobalStats {
    pub per_tally: Vec<WelfordTallyStats>,
}

#[derive(Debug, Clone)]
pub struct WelfordTallyStats {
    /// Per-bin Welford mean. After finalize, this is the global
    /// per-history score-mean for the bin, treating untouched
    /// histories as contributing zero.
    pub mean: Vec<f64>,
    /// Per-bin Welford sum of squared deviations.
    pub m2: Vec<f64>,
    /// Per-bin third and fourth central moment sums, beside `m2`: the merge
    /// state behind each bin's variance of the variance. Empty when the
    /// producing path kept no per-history moments (GPU runs), and after
    /// combining with such a result.
    pub m3: Vec<f64>,
    pub m4: Vec<f64>,
    /// Total source histories processed (uniform across all bins).
    pub n_histories: u64,
    /// Moments of the per-history total score (sum over bins). Drives the
    /// tally-level variance-of-the-variance / skewness / kurtosis. `ZERO`
    /// when no per-history sampling occurred (e.g. GPU runs).
    pub agg: AggMoments,
    /// Raw empirical PDF of the per-history total score. Empty when no
    /// per-history sampling occurred.
    pub score_pdf: ScorePdf,
    /// Raw per-history products, packed upper triangle, when the tally asked
    /// for its covariance. They sum across runs and ranks.
    pub comoment: Option<Vec<f64>>,
    /// The spread of each voxel's sums over energy and parent bins. `None` when
    /// there is nothing to sum or the producing path kept none (GPU runs).
    pub mesh_sums: Option<MeshSums>,
    /// Nuclear-data replica sums, when the run carried replica weights. They
    /// sum across runs and ranks of the same draws.
    pub replicas: Option<ReplicaSums>,
}

impl WelfordTallyStats {
    /// Chen pairwise combine with another finalized per-tally stats.
    ///
    /// After [`WelfordWorkerState::finalize`]'s lazy zero-fold every
    /// bin's effective sample count equals `n_histories` on each side,
    /// so the per-bin merge uses the scalar history counts. The result
    /// is the statistics of the pooled histories "as if one run":
    /// exact in real arithmetic, deterministic for a given operand
    /// order. Used for cross-run [`combine_results`](crate::combine)
    /// merging and for the MPI rank reduction.
    pub fn combine(&mut self, other: &WelfordTallyStats) -> Result<(), String> {
        if self.mean.len() != other.mean.len() {
            return Err(format!(
                "cannot combine Welford stats with different bin counts ({} vs {})",
                self.mean.len(),
                other.mean.len()
            ));
        }
        if other.n_histories == 0 {
            return Ok(());
        }
        if self.n_histories == 0 {
            self.mean.clone_from(&other.mean);
            self.m2.clone_from(&other.m2);
            self.m3.clone_from(&other.m3);
            self.m4.clone_from(&other.m4);
            self.n_histories = other.n_histories;
            self.agg = other.agg;
            self.score_pdf = other.score_pdf.clone();
            self.comoment.clone_from(&other.comoment);
            self.mesh_sums.clone_from(&other.mesh_sums);
            self.replicas.clone_from(&other.replicas);
            return Ok(());
        }
        match (self.replicas.as_mut(), other.replicas.as_ref()) {
            (Some(a), Some(b)) => a.add(b)?,
            (None, None) => {}
            _ => {
                return Err(
                    "cannot combine a tally carrying nuclear-data replicas with one that does not"
                        .to_string(),
                );
            }
        }
        match (self.comoment.as_mut(), other.comoment.as_ref()) {
            (Some(a), Some(b)) => {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
            }
            (None, None) => {}
            _ => {
                return Err(
                    "cannot combine a tally carrying a covariance with one that does not"
                        .to_string(),
                );
            }
        }
        let n_a = self.n_histories as f64;
        let n_b = other.n_histories as f64;
        let n_ab = n_a + n_b;
        // The voxels' sums, before the bins' means they are taken from merge.
        // They survive only when both sides kept them.
        self.mesh_sums = match (self.mesh_sums.take(), &other.mesh_sums) {
            (Some(mut a), Some(b)) if a.axes == b.axes => {
                let means = a
                    .axes
                    .means(&self.mean)
                    .into_iter()
                    .zip(b.axes.means(&other.mean));
                for ((m2, other), (mean, other_mean)) in a.m2.iter_mut().zip(&b.m2).zip(means) {
                    *m2 += other + (other_mean - mean).powi(2) * n_a * n_b / n_ab;
                }
                Some(a)
            }
            _ => None,
        };
        // Per-bin higher moments survive only when both sides kept them.
        let bins = self.mean.len();
        let higher = [&self.m3, &self.m4, &other.m3, &other.m4]
            .iter()
            .all(|v| v.len() == bins);
        if !higher {
            self.m3.clear();
            self.m4.clear();
        }
        for i in 0..bins {
            if higher {
                let side = |s: &WelfordTallyStats| AggMoments {
                    n: s.n_histories,
                    mean: s.mean[i],
                    m2: s.m2[i],
                    m3: s.m3[i],
                    m4: s.m4[i],
                };
                [self.m3[i], self.m4[i]] = merged_higher(side(self), &side(other));
            }
            let delta = other.mean[i] - self.mean[i];
            self.mean[i] += delta * n_b / n_ab;
            self.m2[i] += other.m2[i] + delta * delta * n_a * n_b / n_ab;
        }
        self.agg.combine(&other.agg);
        self.score_pdf.combine(&other.score_pdf);
        self.n_histories += other.n_histories;
        Ok(())
    }

    /// Covariance of the bin means, `n x n` row-major, from the raw products:
    /// `(P_ij - n mu_i mu_j) / ((n - 1) n)`. `None` when the tally did not ask
    /// for it; zeros below two histories.
    pub fn covariance_of_mean(&self) -> Option<Vec<f64>> {
        let p = self.comoment.as_ref()?;
        let k = self.mean.len();
        let mut out = vec![0.0; k * k];
        if self.n_histories <= 1 {
            return Some(out);
        }
        let n = self.n_histories as f64;
        for i in 0..k {
            let row = packed_row(i, k);
            for j in i..k {
                let c = (p[row + (j - i)] - n * self.mean[i] * self.mean[j]) / ((n - 1.0) * n);
                out[i * k + j] = c;
                out[j * k + i] = c;
            }
        }
        Some(out)
    }

    /// Relative variance of the variance of each bin, `M4 / M2² - 1/n`, as
    /// [`crate::result::TallyResult::variance_of_variance`] gives it. Empty
    /// when no per-bin moments were kept (GPU runs).
    pub fn variance_of_variance(&self) -> Vec<f64> {
        if self.m2.len() != self.mean.len() || self.m4.len() != self.mean.len() {
            return Vec::new();
        }
        self.m2
            .iter()
            .zip(&self.m4)
            .map(|(&m2, &m4)| {
                AggMoments {
                    n: self.n_histories,
                    m2,
                    m4,
                    ..AggMoments::ZERO
                }
                .variance_of_variance()
            })
            .collect()
    }

    /// Standard error of the mean per bin: `sqrt(m2 / ((n-1) * n))`.
    /// One history has no spread to estimate it from, so it is NaN there, and
    /// zero before any.
    pub fn std_err(&self) -> Vec<f64> {
        if self.n_histories <= 1 {
            let undefined = if self.n_histories == 1 { f64::NAN } else { 0.0 };
            return vec![undefined; self.mean.len()];
        }
        let n = self.n_histories as f64;
        self.m2
            .iter()
            .map(|&m| (m / ((n - 1.0) * n)).max(0.0).sqrt())
            .collect()
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-bin quantile zero-folds each bin to the history count, so it
    /// agrees with the relative errors `finalize` would report, and ignores
    /// bins that never scored.
    #[test]
    fn bin_relative_error_quantile_matches_finalized_bins() {
        let mut w = WelfordWorkerState::new(&[4]);
        // Bin 0 every history, bin 1 every other, bin 2 once, bin 3 never.
        for h in 0..10 {
            w.add_contribution(0, 0, 1.0 + h as f64);
            if h % 2 == 0 {
                w.add_contribution(0, 1, 2.0);
            }
            if h == 3 {
                w.add_contribution(0, 2, 5.0);
            }
            w.finish_history();
        }
        let bins = w.tallies[0].welford.clone();
        let stats = w.finalize();
        let t = &stats.per_tally[0];
        let n = t.n_histories as f64;
        let mut want: Vec<f64> = (0..3)
            .map(|i| (t.m2[i] / ((n - 1.0) * n)).sqrt() / t.mean[i])
            .collect();
        want.sort_by(f64::total_cmp);
        let got = |q| bin_relative_error_quantile(&bins, 10, q);
        assert!((got(1.0) - want[2]).abs() < 1e-12);
        assert!((got(0.5) - want[1]).abs() < 1e-12);
        assert!((got(0.01) - want[0]).abs() < 1e-12);
        // A bin scored once in N histories has relative error an error of about 1.
        assert!((want[2] - 1.0).abs() < 0.1);
        assert!(bin_relative_error_quantile(&bins, 1, 0.95).is_infinite());
        assert!(bin_relative_error_quantile(&[WelfordBin::ZERO; 3], 10, 0.95).is_infinite());
    }

    /// A class fold's statistics are those of the folded per-history
    /// quantity, including the correlation between the classes one history
    /// scores, which folding the raw means and variances afterwards would
    /// lose; its raw class sums add up over workers; and a score without a
    /// class is dropped.
    #[test]
    fn class_fold_takes_statistics_of_the_mapped_history() {
        // A tally of 2 bins, 2 classes, 2 rows:
        // row 0 = 1*class0 + 3*class1, row 1 = 2*class0 (class1 absent).
        let coeffs = std::sync::Arc::new(vec![vec![(0, 1.0), (1, 2.0)], vec![(0, 3.0)]]);
        let fold = std::sync::Arc::new(ClassFold::new(2, 2, coeffs).unwrap());
        assert_eq!(fold.out_bins(), 4);
        assert!(fold.scores(0) && fold.scores(1) && !fold.scores(2));
        let worker = || {
            WelfordWorkerState::new(&[2])
                .with_class_folds(&[Some(fold.clone())])
                .unwrap()
        };
        // Three histories, each scoring both classes in bin 0, with
        // anti-correlated scores, and class 0 in bin 1.
        let hist = [(1.0, 2.0, 5.0), (2.0, 1.0, 0.0), (3.0, 0.0, 1.0)];
        let run = |w: &mut WelfordWorkerState, hs: &[(f64, f64, f64)]| {
            for &(a, b, c) in hs {
                w.class = 0;
                w.add_contribution(0, 0, a);
                w.add_contribution(0, 1, c);
                w.class = 1;
                w.add_contribution(0, 0, b);
                w.class = NO_CLASS;
                w.add_contribution(0, 1, 100.0);
                w.finish_history();
            }
        };
        let (mut a, mut b) = (worker(), worker());
        run(&mut a, &hist[..1]);
        run(&mut b, &hist[1..]);
        let t = &a.combine(b).finalize().per_tally[0];
        assert_eq!(
            fold.take_sums(),
            vec![(0, vec![6.0, 6.0]), (1, vec![3.0, 0.0])]
        );
        // Per-history folded values, by hand: [row 0 bins 0, 1; row 1 bins 0, 1].
        let folded: Vec<[f64; 4]> = hist
            .iter()
            .map(|&(a, b, c)| [a + 3.0 * b, c, 2.0 * a, 2.0 * c])
            .collect();
        for bin in 0..4 {
            let xs: Vec<f64> = folded.iter().map(|h| h[bin]).collect();
            let mean = xs.iter().sum::<f64>() / 3.0;
            let m2: f64 = xs.iter().map(|x| (x - mean).powi(2)).sum();
            assert!((t.mean[bin] - mean).abs() < 1e-12, "bin {bin}");
            assert!((t.m2[bin] - m2).abs() < 1e-12, "bin {bin}");
        }
    }

    /// A fold's bins are shared rather than held per worker, and on
    /// one worker they take the same updates the worker's own would: an
    /// identity fold reproduces the unfolded tally to the bit, over more
    /// bins than one stripe of the shared state.
    #[test]
    fn a_fold_is_shared_and_one_worker_matches_its_own_bins_to_the_bit() {
        let n = 3 * FOLD_STRIPE + 7;
        let fold = std::sync::Arc::new(
            ClassFold::new(n, 1, std::sync::Arc::new(vec![vec![(0, 1.0)]])).unwrap(),
        );
        let mut folded = WelfordWorkerState::new(&[n])
            .with_class_folds(&[Some(fold.clone())])
            .unwrap();
        assert!(folded.tallies[0].welford.is_empty(), "no per-worker bins");
        let mut plain = WelfordWorkerState::new(&[n]);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        folded.class = 0;
        for _ in 0..200 {
            for _ in 0..50 {
                let (b, x) = ((draw() % n as u64) as usize, (draw() >> 11) as f64 * 1e-9);
                folded.add_contribution(0, b, x);
                plain.add_contribution(0, b, x);
            }
            folded.finish_history();
            plain.finish_history();
        }
        let (f, p) = (folded.finalize(), plain.finalize());
        let (f, p) = (&f.per_tally[0], &p.per_tally[0]);
        for (a, b) in [
            (&f.mean, &p.mean),
            (&f.m2, &p.m2),
            (&f.m3, &p.m3),
            (&f.m4, &p.m4),
        ] {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        assert_eq!(f.agg.mean.to_bits(), p.agg.mean.to_bits());
        // Taken out: the fold is left at zero for its next run.
        assert!(fold.take_bins().iter().all(|w| w.n_touched == 0));
    }

    /// Replica scores fold as the nominal ones do, each replica with its own
    /// coefficients, and keep their sums over the folded bins; a replica
    /// score without a class is dropped.
    #[test]
    fn class_fold_folds_each_replica_with_its_own_coefficients() {
        // row 0 = 1*class0 + 3*class1, row 1 = 2*class0; replica 1 doubles
        // class 0's coefficients.
        let nominal = vec![vec![(0, 1.0), (1, 2.0)], vec![(0, 3.0)]];
        let doubled = vec![vec![(0, 2.0), (1, 4.0)], vec![(0, 3.0)]];
        let fold = std::sync::Arc::new(
            ClassFold::new(1, 2, std::sync::Arc::new(nominal.clone()))
                .unwrap()
                .with_replica_coeffs(std::sync::Arc::new(vec![nominal, doubled]))
                .unwrap(),
        );
        let mut w = WelfordWorkerState::new(&[1])
            .with_replicas(&[true], 2, 7, None)
            .with_class_folds(&[Some(fold)])
            .unwrap();
        // Per history: class 0 scores a with replica factors (1, f), class 1
        // scores b with (1, g).
        let hist = [
            (1.0, 2.0, 1.5, 0.5),
            (2.0, 1.0, 0.8, 1.2),
            (0.5, 3.0, 1.1, 0.9),
        ];
        for &(a, b, f, g) in &hist {
            w.class = 0;
            w.add_contribution(0, 0, a);
            w.add_replica_contribution(0, 0, a, &[1.0, f]);
            w.class = 1;
            w.add_contribution(0, 0, b);
            w.add_replica_contribution(0, 0, b, &[1.0, g]);
            w.class = NO_CLASS;
            w.add_replica_contribution(0, 0, 100.0, &[1.0, 1.0]);
            w.finish_history();
        }
        let t = &w.finalize().per_tally[0];
        let r = t.replicas.as_ref().expect("replica sums kept");
        assert_eq!(r.bins(), 2);
        type History = (f64, f64, f64, f64);
        let sum = |h: &dyn Fn(&History) -> f64| hist.iter().map(h).sum::<f64>();
        let expected = [
            // row 0: replica 0 nominal, replica 1 doubled class 0
            [
                sum(&|h| h.0 + 3.0 * h.1),
                sum(&|h| 2.0 * h.0 * h.2 + 3.0 * h.1 * h.3),
            ],
            // row 1
            [sum(&|h| 2.0 * h.0), sum(&|h| 4.0 * h.0 * h.2)],
        ];
        for (b, e) in expected.iter().enumerate() {
            for (k, v) in e.iter().enumerate() {
                assert!((r.row(b)[k] - v).abs() < 1e-12, "row {b} replica {k}");
            }
        }
        // Replica 0 folds as the nominal does.
        for (b, m) in t.mean.iter().enumerate() {
            assert!((r.row(b)[0] / 3.0 - m).abs() < 1e-12);
        }
    }

    #[test]
    fn class_fold_shape_errors() {
        let coeffs = |c: Vec<Vec<(u32, f64)>>| std::sync::Arc::new(c);
        assert!(ClassFold::new(0, 1, coeffs(vec![])).is_err());
        assert!(ClassFold::new(2, 2, coeffs(vec![vec![(2, 1.0)]])).is_err());
        assert!(ClassFold::new(2, 2, coeffs(vec![vec![(0, f64::NAN)]])).is_err());
        assert!(ClassFold::new(1 << 20, 1 << 13, coeffs(vec![])).is_err());
        let fold = std::sync::Arc::new(ClassFold::new(4, 2, coeffs(vec![vec![(0, 1.0)]])).unwrap());
        assert!(WelfordWorkerState::new(&[3])
            .with_class_folds(&[Some(fold)])
            .is_err());
    }

    /// One worker, fixed per-history per-bin scores, all bins touched
    /// every history. After finalize, mean and std_err should match
    /// a direct hand calculation.
    #[test]
    fn single_worker_all_bins_touched() {
        let mut w = WelfordWorkerState::new(&[3]);
        // 3 histories, 3 bins. history i, bin j: value = (i+1) * (j+1)
        for i in 0..3 {
            for j in 0..3 {
                w.add_contribution(0, j, (i + 1) as f64 * (j + 1) as f64);
            }
            w.finish_history();
        }
        let global = w.finalize();
        let t = &global.per_tally[0];
        assert_eq!(t.n_histories, 3);
        // Mean per bin = average of (1*(j+1), 2*(j+1), 3*(j+1)) = 2*(j+1)
        for (j, &mean) in t.mean[..3].iter().enumerate() {
            let expected = 2.0 * (j + 1) as f64;
            assert!((mean - expected).abs() < 1e-12);
        }
    }

    /// Single worker, sparse pattern: only bin 0 is touched, and
    /// only in 2 out of 3 histories. After finalize the bin's mean
    /// should be scaled down by the "fold-in" of the third (zero) history.
    #[test]
    fn lazy_zero_fold_handles_untouched_history() {
        let mut w = WelfordWorkerState::new(&[2]);
        // history 0: bin 0 = 10
        w.add_contribution(0, 0, 10.0);
        w.finish_history();
        // history 1: bin 0 = 14
        w.add_contribution(0, 0, 14.0);
        w.finish_history();
        // history 2: nothing scored (zero sample for both bins)
        w.finish_history();

        let global = w.finalize();
        let t = &global.per_tally[0];
        assert_eq!(t.n_histories, 3);
        // True mean over 3 histories: (10 + 14 + 0) / 3 = 8.0
        assert!((t.mean[0] - 8.0).abs() < 1e-12);
        assert!((t.mean[1] - 0.0).abs() < 1e-12);
    }

    /// Mid-history contributions that cancel to zero (e.g. signed
    /// photon-heating scores) must not double-record the bin in
    /// `touched_bins`. A `scratch[bin] == 0.0` first-touch sentinel would
    /// break when an accumulated value happens to be zero between
    /// contributions.
    #[test]
    fn cancelling_contributions_do_not_double_count() {
        let mut w = WelfordWorkerState::new(&[1]);
        // bin 0: +5, then -5 (sum = 0), then +3 (sum = 3). The sparse
        // scratch must hold exactly one entry for bin 0, regardless of
        // whether intermediate sums cancel to zero.
        w.add_contribution(0, 0, 5.0);
        w.add_contribution(0, 0, -5.0);
        w.add_contribution(0, 0, 3.0);
        assert_eq!(
            w.tallies[0].scratch_map.len(),
            1,
            "cancelling contributions caused duplicate scratch_map entry"
        );
        w.finish_history();
        // n_touched should be 1 (one history saw this bin), not 2.
        let stats = w.finalize();
        assert_eq!(stats.per_tally[0].n_histories, 1);
        // Mean = 3.0 / 1 = 3.0.
        assert!((stats.per_tally[0].mean[0] - 3.0).abs() < 1e-12);
    }

    /// Real two-pass variance guard at the estimator level: push known
    /// per-history samples (with one sparse bin so the lazy zero-fold
    /// runs) through `finalize`, then check the finalized `mean` and
    /// `std_err()` against a genuinely independent two-pass computation
    /// over the full per-bin sample vectors (pass 1: mean = Σx/N;
    /// pass 2: M2 = Σ(x−mean)²). This does not reuse the online `m2`,
    /// so it actually validates the estimator rather than confirming
    /// floating-point associativity.
    /// Per-bin M3/M4, kept in every run, equal the two-pass moments of each
    /// bin's zero-padded sample: across two workers' histories, the lazy zero
    /// fold, and a cross-run combine of two halves.
    #[test]
    fn per_bin_higher_moments_match_two_pass() {
        // Bin 0 scored every history, bin 1 sparsely, bin 2 never.
        let scores: Vec<[f64; 3]> = (0..40)
            .map(|h| {
                let x = h as f64;
                let sparse = if h % 3 == 0 {
                    (x * 0.7).sin().abs() * 9.0 + 0.5
                } else {
                    0.0
                };
                [1.0 + (x * 1.3).cos().powi(2) * 4.0, sparse, 0.0]
            })
            .collect();
        let run = |hs: &[[f64; 3]]| {
            // Two workers, then their combine, as a run's reduce does.
            let mut a = WelfordWorkerState::new(&[3]);
            let mut b = WelfordWorkerState::new(&[3]);
            for (h, row) in hs.iter().enumerate() {
                let w = if h % 2 == 0 { &mut a } else { &mut b };
                for (bin, &x) in row.iter().enumerate() {
                    if x != 0.0 {
                        w.add_contribution(0, bin, x);
                    }
                }
                w.finish_history();
            }
            a.combine(b).finalize().per_tally.remove(0)
        };
        let two_pass = |hs: &[[f64; 3]], bin: usize| {
            let mut m = AggMoments::ZERO;
            for row in hs {
                m.update(row[bin]);
            }
            m
        };
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1e-12);
        let whole = run(&scores);
        let mut halves = run(&scores[..17]);
        halves.combine(&run(&scores[17..])).unwrap();
        for stats in [&whole, &halves] {
            for bin in 0..3 {
                let r = two_pass(&scores, bin);
                assert!(close(stats.m2[bin], r.m2), "bin {bin} m2");
                assert!(
                    close(stats.m3[bin], r.m3),
                    "bin {bin} m3 {} vs {}",
                    stats.m3[bin],
                    r.m3
                );
                assert!(
                    close(stats.m4[bin], r.m4),
                    "bin {bin} m4 {} vs {}",
                    stats.m4[bin],
                    r.m4
                );
            }
        }
    }

    /// Combining with a result that kept no per-bin higher moments (a GPU
    /// run) leaves none, rather than moments of part of the histories.
    #[test]
    fn combining_without_higher_moments_drops_them() {
        let mut w = WelfordWorkerState::new(&[1]);
        for x in [1.0, 2.0, 4.0] {
            w.add_contribution(0, 0, x);
            w.finish_history();
        }
        let mut cpu = w.finalize().per_tally.remove(0);
        assert_eq!(cpu.m3.len(), 1);
        let mut gpu = cpu.clone();
        gpu.m3.clear();
        gpu.m4.clear();
        cpu.combine(&gpu).unwrap();
        assert!(cpu.m3.is_empty() && cpu.m4.is_empty());
    }

    #[test]
    fn finalize_std_err_matches_two_pass() {
        // bin 0 touched every history; bin 1 sparse (untouched in
        // histories 1 and 3 -> implicit zeros).
        let histories: [&[(usize, f64)]; 5] = [
            &[(0, 2.0), (1, 7.0)],
            &[(0, 4.0)],
            &[(0, 1.0), (1, 3.0)],
            &[(0, 3.0)],
            &[(0, 5.0), (1, 5.0)],
        ];
        let n = histories.len();
        let num_bins = 2;

        // Full per-bin sample vectors (one per history; zero where untouched).
        let mut samples = vec![vec![0.0_f64; n]; num_bins];
        for (h, contribs) in histories.iter().enumerate() {
            for &(bin, v) in contribs.iter() {
                samples[bin][h] += v;
            }
        }

        let mut w = WelfordWorkerState::new(&[num_bins]);
        for contribs in histories.iter() {
            for &(bin, v) in contribs.iter() {
                w.add_contribution(0, bin, v);
            }
            w.finish_history();
        }
        let t = &w.finalize().per_tally[0];
        let std_err = t.std_err();

        let nf = n as f64;
        for bin in 0..num_bins {
            let s = &samples[bin];
            let mean_ref = s.iter().sum::<f64>() / nf;
            let m2_ref: f64 = s.iter().map(|&x| (x - mean_ref) * (x - mean_ref)).sum();
            let std_err_ref = (m2_ref / ((nf - 1.0) * nf)).sqrt();
            assert!(
                (t.mean[bin] - mean_ref).abs() < 1e-12,
                "bin {bin} mean: {} vs two-pass {mean_ref}",
                t.mean[bin]
            );
            assert!(
                (std_err[bin] - std_err_ref).abs()
                    < 1e-12 * std_err_ref.abs().max(std_err[bin].abs()).max(1e-18),
                "bin {bin} std_err: {} vs two-pass {std_err_ref}",
                std_err[bin]
            );
        }
    }

    /// Two workers, each processes half the histories, then combined
    /// and finalized. Result should match a single-worker run of the
    /// same data.
    #[test]
    fn two_worker_combine_matches_single_worker() {
        let make = |histories: &[(usize, f64)]| {
            let mut w = WelfordWorkerState::new(&[1]);
            for &(_, x) in histories {
                w.add_contribution(0, 0, x);
                w.finish_history();
            }
            w
        };
        // Single-worker reference
        let single = make(&[(0, 1.0), (0, 2.0), (0, 3.0), (0, 4.0), (0, 5.0)]).finalize();
        // Two workers: split 3+2
        let a = make(&[(0, 1.0), (0, 2.0), (0, 3.0)]);
        let b = make(&[(0, 4.0), (0, 5.0)]);
        let combined = a.combine(b).finalize();

        let ts = &single.per_tally[0];
        let tc = &combined.per_tally[0];
        assert_eq!(tc.n_histories, ts.n_histories);
        assert!((tc.mean[0] - ts.mean[0]).abs() < 1e-12);
        assert!((tc.m2[0] - ts.m2[0]).abs() < 1e-12);
    }

    /// Higher-order Welford moments match a direct two-pass computation.
    #[test]
    fn agg_moments_match_two_pass() {
        let xs = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0];
        let mut a = AggMoments::ZERO;
        for &x in &xs {
            a.update(x);
        }
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let m2: f64 = xs.iter().map(|&x| (x - mean).powi(2)).sum();
        let m3: f64 = xs.iter().map(|&x| (x - mean).powi(3)).sum();
        let m4: f64 = xs.iter().map(|&x| (x - mean).powi(4)).sum();
        assert_eq!(a.n, 7);
        assert!((a.mean - mean).abs() < 1e-9);
        assert!((a.m2 - m2).abs() < 1e-6 * m2.abs().max(1.0));
        assert!((a.m3 - m3).abs() < 1e-6 * m3.abs().max(1.0));
        assert!((a.m4 - m4).abs() < 1e-6 * m4.abs().max(1.0));
    }

    /// Parallel combine of two `AggMoments` matches a single accumulation.
    #[test]
    fn agg_combine_matches_single() {
        let xs = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0];
        let mut single = AggMoments::ZERO;
        for &x in &xs {
            single.update(x);
        }
        let mut a = AggMoments::ZERO;
        for &x in &xs[..3] {
            a.update(x);
        }
        let mut b = AggMoments::ZERO;
        for &x in &xs[3..] {
            b.update(x);
        }
        a.combine(&b);
        assert_eq!(a.n, single.n);
        assert!((a.mean - single.mean).abs() < 1e-9);
        assert!((a.m2 - single.m2).abs() < 1e-6 * single.m2.abs());
        assert!((a.m3 - single.m3).abs() < 1e-6 * single.m3.abs().max(1.0));
        assert!((a.m4 - single.m4).abs() < 1e-6 * single.m4.abs());
    }

    /// The empirical-PDF histogram records magnitudes and zeros, and two
    /// histograms with the same layout sum on combine.
    #[test]
    fn score_pdf_records_and_combines() {
        let mut p = ScorePdf::new();
        p.record(1.0);
        p.record(10.0);
        p.record(0.0);
        assert_eq!(p.zero, 1);
        assert_eq!(p.counts.iter().sum::<u64>(), 2);
        // 1.0 → log10 0 → bin (0 - (-30))*4 = 120; 10.0 → bin 124.
        assert_eq!(p.counts[120], 1);
        assert_eq!(p.counts[124], 1);
        let mut q = ScorePdf::new();
        q.record(1.0);
        p.combine(&q);
        assert_eq!(p.counts.iter().sum::<u64>(), 3);
        assert_eq!(p.counts[120], 2);
    }

    /// A light/bounded tail (clustered large scores) yields a high slope.
    #[test]
    fn tail_slope_light_tail_is_high() {
        let mut p = ScorePdf::new();
        for _ in 0..200 {
            p.record(5.0);
        }
        assert!(p.tail_slope() >= 9.0, "got {}", p.tail_slope());
    }

    /// A heavy (power-law) tail yields a low slope (< 3, variance ill-defined).
    #[test]
    fn tail_slope_heavy_tail_is_low() {
        let mut p = ScorePdf::new();
        for i in 0..30 {
            p.record(2f64.powi(i));
        }
        let s = p.tail_slope();
        assert!(s > 0.0 && s < 3.0, "got {s}");
    }

    /// The covariance of the bin means from the raw products matches a
    /// two-pass covariance over the full per-history vectors, zeros of the
    /// histories that did not touch a bin included, whether the histories
    /// ran on one worker or were split over two.
    #[test]
    fn covariance_matches_two_pass_and_combines() {
        let histories: [&[(usize, f64)]; 6] = [
            &[(0, 2.0), (1, 7.0)],
            &[(0, 4.0), (2, 1.0)],
            &[(1, 3.0)],
            &[],
            &[(0, 5.0), (1, 5.0), (2, 2.0)],
            &[(2, 4.0)],
        ];
        let bins = 3;
        let run = |hs: &[&[(usize, f64)]]| {
            let mut w = WelfordWorkerState::new(&[bins]).with_covariance(&[true]);
            for h in hs {
                for &(b, v) in h.iter() {
                    w.add_contribution(0, b, v);
                }
                w.finish_history();
            }
            w
        };
        let single = run(&histories).finalize();
        let split = run(&histories[..2])
            .combine(run(&histories[2..]))
            .finalize();

        let n = histories.len() as f64;
        let x: Vec<Vec<f64>> = histories
            .iter()
            .map(|h| {
                let mut v = vec![0.0; bins];
                for &(b, val) in h.iter() {
                    v[b] += val;
                }
                v
            })
            .collect();
        let mean: Vec<f64> = (0..bins)
            .map(|i| x.iter().map(|r| r[i]).sum::<f64>() / n)
            .collect();
        for stats in [&single.per_tally[0], &split.per_tally[0]] {
            let cov = stats.covariance_of_mean().expect("asked for");
            for i in 0..bins {
                for j in 0..bins {
                    let two_pass = x
                        .iter()
                        .map(|r| (r[i] - mean[i]) * (r[j] - mean[j]))
                        .sum::<f64>()
                        / (n - 1.0)
                        / n;
                    assert!(
                        (cov[i * bins + j] - two_pass).abs() < 1e-12,
                        "cov[{i}][{j}] = {} vs {two_pass}",
                        cov[i * bins + j]
                    );
                }
                // The diagonal is the per-bin standard error squared.
                let se = stats.std_err()[i];
                assert!((cov[i * bins + i] - se * se).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn no_covariance_unless_asked() {
        let mut w = WelfordWorkerState::new(&[2]);
        w.add_contribution(0, 0, 1.0);
        w.finish_history();
        assert!(w.finalize().per_tally[0].covariance_of_mean().is_none());
    }
}

#[cfg(test)]
mod replica_sums_tests {
    use super::*;

    /// A tiny deterministic normal generator for synthetic scores.
    struct Normals(u64);
    impl Normals {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn next(&mut self) -> f64 {
            let (u1, u2) = (self.uniform(), self.uniform());
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }

    /// Noise shared by every replica in a history cancels from the
    /// replicas' deviations, so the deconvolved variance is the spread of the
    /// replica offsets exactly.
    #[test]
    fn noise_shared_by_every_replica_cancels_exactly() {
        let offsets = [1.0, 1.1, 0.9, 1.05];
        let mut sums = ReplicaSums::new(offsets.len(), 0, None, 1);
        let mut g = Normals(7);
        let h = 500u64;
        for _ in 0..h {
            let noise = g.next();
            let scores: Vec<f64> = offsets.iter().map(|m| m + noise).collect();
            sums.record(0, &scores, 0.0);
        }
        let mean = offsets.iter().sum::<f64>() / 4.0;
        let spread = offsets.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / 3.0;
        let (var, noise) = sums.nuclear_data_variance(h)[0];
        assert!(noise.abs() < 1e-12, "shared noise left {noise}");
        assert!((var - spread).abs() < 1e-12, "{var} against {spread}");
    }

    /// With noise independent per replica, the deconvolved variance is
    /// unbiased: averaged over many trials it recovers the offsets' spread,
    /// where the raw spread of the replica means does not.
    #[test]
    fn independent_noise_is_deconvolved_without_bias() {
        let offsets = [1.0, 1.2, 0.8, 1.1, 0.9, 1.0, 1.15, 0.85];
        let r = offsets.len();
        let mean = offsets.iter().sum::<f64>() / r as f64;
        let spread = offsets.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / (r - 1) as f64;
        let mut g = Normals(11);
        let (h, trials) = (40u64, 4000);
        let (mut deconvolved, mut raw) = (0.0, 0.0);
        for _ in 0..trials {
            let mut sums = ReplicaSums::new(r, 0, None, 1);
            for _ in 0..h {
                let scores: Vec<f64> = offsets.iter().map(|m| m + g.next()).collect();
                sums.record(0, &scores, 0.0);
            }
            let (var, noise) = sums.nuclear_data_variance(h)[0];
            deconvolved += var;
            raw += var + noise;
        }
        deconvolved /= trials as f64;
        raw /= trials as f64;
        assert!(
            (deconvolved / spread - 1.0).abs() < 0.05,
            "deconvolved {deconvolved} against {spread}"
        );
        assert!(
            raw > 1.5 * spread,
            "the raw spread {raw} should carry the noise"
        );
    }

    /// Synthetic histories of a response `Y(ξ) = Q + Σ_k D_k ξ_k + c (ξ_0² -
    /// λ_0)` on `R` replicas: each history scores the nominal `Q` plus noise,
    /// its derivative along each mode is `D_k` plus noise, and its replica
    /// scores are those of the response at the replica's coordinates plus
    /// the same history noise. Returns the sums and the true variance.
    fn synthetic(
        g: &mut Normals,
        lambda: &[f64],
        d: &[f64],
        c: f64,
        replicas: usize,
        histories: u64,
    ) -> (ReplicaSums, f64) {
        let k = lambda.len();
        let coordinates: Vec<f64> = (0..replicas * k)
            .map(|i| g.next() * lambda[i % k].sqrt())
            .collect();
        let modes = std::sync::Arc::new(ReplicaModes {
            variance: lambda.to_vec(),
            nuclides: (0..k).map(|i| format!("N{}", i % 2)).collect(),
            coordinates: coordinates.clone(),
        });
        let mut sums = ReplicaSums::new(replicas, 0, Some(modes), 1);
        for _ in 0..histories {
            let nominal = 1.0 + 0.3 * g.next();
            let a: Vec<f64> = d.iter().map(|d| d + 0.3 * g.next()).collect();
            let mut scores: Vec<f64> = coordinates
                .chunks_exact(k)
                .map(|xi| {
                    nominal
                        + xi.iter().zip(&a).map(|(x, a)| x * a).sum::<f64>()
                        + c * (xi[0] * xi[0] - lambda[0])
                })
                .collect();
            scores.extend(&a);
            sums.record(0, &scores, nominal);
        }
        let truth = lambda.iter().zip(d).map(|(l, d)| l * d * d).sum::<f64>()
            + c * c * 2.0 * lambda[0] * lambda[0];
        (sums, truth)
    }

    /// A linear response is its own control variate: the replicas' spread
    /// and their predictors' cancel history by history, and what is left is
    /// the first-order variance, whose only error is the derivatives' noise.
    #[test]
    fn a_linear_response_is_carried_by_its_modes_alone() {
        let (lambda, d) = ([0.04, 0.01, 0.0025], [1.0, -2.0, 3.0]);
        let mut g = Normals(3);
        let (sums, truth) = synthetic(&mut g, &lambda, &d, 0.0, 8, 2000);
        let (var, _) = sums.nuclear_data_variance(2000)[0];
        let linear = sums.linear_variance(2000).unwrap()[0];
        assert!(
            (var - linear).abs() < 1e-12 * truth,
            "{var} against {linear}"
        );
        assert!((var / truth - 1.0).abs() < 0.05, "{var} against {truth}");
        let shares = sums.linear_variance_by_nuclide(2000).unwrap();
        let total: f64 = shares.values().map(|v| v[0]).sum();
        assert!((total - linear).abs() < 1e-12 * truth);
    }

    /// `trials` independent sets of draws and histories of a response with
    /// nonlinear coefficient `c`: the control-variate estimates, the
    /// replica-only estimates, and the true variance.
    fn trials(c: f64, seed: u64) -> (Vec<f64>, Vec<f64>, f64) {
        let (lambda, d) = ([0.04, 0.01, 0.0025], [1.0, -2.0, 3.0]);
        let (replicas, histories) = (16, 400u64);
        let mut g = Normals(seed);
        let (mut cv, mut plain, mut truth) = (Vec::new(), Vec::new(), 0.0);
        for _ in 0..1500 {
            let (sums, t) = synthetic(&mut g, &lambda, &d, c, replicas, histories);
            truth = t;
            cv.push(sums.nuclear_data_variance(histories)[0].0);
            let row = &sums.sums[..2 * replicas + 2];
            plain.push(deconvolved_spread(row, replicas, histories as f64).0);
        }
        (cv, plain, truth)
    }

    fn mean(v: &[f64]) -> f64 {
        v.iter().sum::<f64>() / v.len() as f64
    }

    fn sd(v: &[f64]) -> f64 {
        let m = mean(v);
        (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
    }

    /// However nonlinear the response, here an eighth of its variance, the
    /// estimate stays unbiased.
    #[test]
    fn the_control_variate_is_unbiased_for_a_nonlinear_response() {
        let (cv, plain, truth) = trials(2.0, 5);
        assert!(
            (mean(&cv) / truth - 1.0).abs() < 0.03,
            "{} against {truth}",
            mean(&cv)
        );
        assert!(
            (mean(&plain) / truth - 1.0).abs() < 0.05,
            "{} against {truth}",
            mean(&plain)
        );
    }

    /// For a nearly linear response, as cross-section perturbations of a few
    /// percent give, the estimate's spread over independent draws is a small
    /// fraction of the replicas' alone.
    #[test]
    fn the_control_variate_is_far_tighter_for_a_nearly_linear_response() {
        let (cv, plain, truth) = trials(0.3, 7);
        assert!(
            (mean(&cv) / truth - 1.0).abs() < 0.03,
            "{} against {truth}",
            mean(&cv)
        );
        assert!(
            sd(&cv) < 0.3 * sd(&plain),
            "control variate spread {} against the replicas' {}",
            sd(&cv),
            sd(&plain)
        );
    }

    /// The replicas' mean with the predictors subtracted is unbiased for the
    /// response's expectation, `Q`, here.
    #[test]
    fn the_replica_mean_keeps_its_expectation() {
        let (lambda, d) = ([0.04, 0.01], [1.0, -2.0]);
        let (replicas, histories, trials) = (8, 200u64, 2000);
        let mut g = Normals(9);
        let mut total = 0.0;
        for _ in 0..trials {
            let (sums, _) = synthetic(&mut g, &lambda, &d, 0.5, replicas, histories);
            total += sums.replica_mean(histories)[0];
        }
        let mean = total / trials as f64;
        assert!((mean - 1.0).abs() < 2e-3, "replica mean {mean}");
    }

    /// Sums of one set of draws add; sums of another refuse to.
    #[test]
    fn sums_of_the_same_draws_add_and_of_others_do_not() {
        let mut a = ReplicaSums::new(2, 5, None, 1);
        a.record(0, &[1.0, 2.0], 0.0);
        let mut b = ReplicaSums::new(2, 5, None, 1);
        b.record(0, &[3.0, 4.0], 0.0);
        a.add(&b).expect("same draws");
        assert_eq!(a.sums[0], 4.0);
        assert!(a.add(&ReplicaSums::new(2, 6, None, 1)).is_err());
        assert!(a.add(&ReplicaSums::new(3, 5, None, 1)).is_err());
    }
}
