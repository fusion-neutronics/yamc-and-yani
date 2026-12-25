//! Forward importance estimation: how much a target's tally a particle in each
//! weight-window bin goes on to score, per unit of its weight.
//!
//! The weight-window generator idea of MCNP. During a pass, each particle
//! track carries a ledger of the window bins it entered, with its weight on
//! entry. A score the target's tally gets from a track is credited to every
//! bin on that track's ledger and on its ancestors' (a split copy, and a
//! photon a neutron made, inherit their parent's ledger). At the end of the
//! pass, a bin's importance is the score credited to it over the weight that
//! entered it: the expected future score per unit weight there.
//!
//! The ledger of one history is a tree: each entry a node pointing at the
//! entry before it on the same track, or at the parent's entry it inherited.
//! A score is added to the scoring track's latest node only, and at the end
//! of the history each node, visited latest first, passes its total up to the
//! node before it. Every node then holds the score of everything that
//! followed it, at a cost of one add per score and one per node, however
//! long the chains.
//!
//! The importances serve where no adjoint is available: the neutron windows
//! of a coupled problem whose target is a photon dose (the neutrons' worth is
//! the photons they make), and energy-dependent windows, whose shape across
//! energies forward fluxes alone do not give.

/// No ledger entry: a particle that entered no bin yet, or a run without
/// forward importance estimation.
pub const NO_ENTRY: u32 = u32::MAX;

/// Targets whose scores are kept apart, so a pass can weigh them against
/// each other once it has measured them (the neutron and the photon flux in
/// a coupled problem's target cells).
pub const SLOTS: usize = 2;

#[derive(Debug, Clone, Copy)]
struct Entry {
    /// The flat bin over all the run's windows (see [`ImportanceTally`]).
    bin: u32,
    /// The unit direction the track headed in from the entry on, on a pass
    /// that estimates importances by direction; zero otherwise.
    direction: [f32; 3],
    /// Whether the entry is one into its bin, which its bin's sums count;
    /// false for a track that turned within the bin, which only its bin's
    /// sums by direction count.
    into_bin: bool,
    /// The entry before this one on the track, or the parent's it inherited.
    previous: u32,
    /// The weight that entered.
    weight: f64,
    /// Score credited to this entry and, after [`HistoryLedger::finish`],
    /// to everything that followed it, per slot.
    score: [f64; SLOTS],
    /// Whether the entry counts towards its bin's entries (see
    /// [`HistoryLedger::uncounted`]); inherited from the entry before it.
    counted: bool,
}

/// The bin of a ledger node that is no bin's entry (see
/// [`HistoryLedger::uncounted`]).
const NO_BIN: u32 = u32::MAX;

/// The most entries one history's ledger holds (about 235 MB of them).
///
/// A ledger keeps an entry for every bin each of its history's tracks
/// enters, until the history ends. Split budgets bound the copies a history
/// holds at once, not those it makes: on a density-ramp generation for a
/// 5 m aluminium rod, a history whose splitting and roulette churned through
/// over a million copies, each crossing hundreds of bins, held a ledger of
/// about 30 GB, and the kernel killed the run. Past this many entries a
/// track enters no new bin: its scores go to its latest entry, so every
/// entry before it still receives them, and only the bins entered after go
/// without that history's share of weight and score.
pub const MAX_LEDGER_ENTRIES: usize = 1 << 22;

/// One history's ledger, kept by a transport thread and reused from history
/// to history.
#[derive(Debug, Clone)]
pub struct HistoryLedger {
    entries: Vec<Entry>,
    /// The most entries it holds ([`MAX_LEDGER_ENTRIES`]).
    limit: usize,
}

impl Default for HistoryLedger {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            limit: MAX_LEDGER_ENTRIES,
        }
    }
}

impl HistoryLedger {
    /// A ledger that holds at most `limit` entries.
    #[cfg(test)]
    fn with_limit(limit: usize) -> Self {
        Self {
            entries: Vec::new(),
            limit,
        }
    }

    /// Record that a track whose latest entry is `previous` (or
    /// [`NO_ENTRY`]) entered `bin` with `weight`; returns the new entry,
    /// which the track carries from here on.
    #[inline]
    pub fn enter(&mut self, previous: u32, bin: u32, weight: f64) -> u32 {
        self.enter_toward(previous, bin, [0.0; 3], true, weight)
    }

    /// Record that a track whose latest entry is `previous` entered `bin`
    /// heading in unit `direction` with `weight` (`into_bin` false: it was
    /// in `bin` already and turned to `direction`); returns the new entry,
    /// or `previous` when the ledger is full (see [`MAX_LEDGER_ENTRIES`]).
    #[inline]
    pub fn enter_toward(
        &mut self,
        previous: u32,
        bin: u32,
        direction: [f32; 3],
        into_bin: bool,
        weight: f64,
    ) -> u32 {
        if self.entries.len() >= self.limit {
            return previous;
        }
        let counted = self
            .entries
            .get(previous as usize)
            .is_none_or(|e| e.counted);
        let id = self.entries.len() as u32;
        self.entries.push(Entry {
            bin,
            direction,
            into_bin,
            previous,
            weight,
            score: [0.0; SLOTS],
            counted,
        });
        id
    }

    /// Start a track after `previous` whose entries add their weight and
    /// score to their bins but not to the bins' entry counts: another copy
    /// of a particle whose first copy is counted, so a bin is judged by the
    /// particles that entered it, not by their copies. Returns the node the
    /// track carries as its latest entry; it is no bin's entry and passes
    /// its scores on to `previous`. A full ledger (see
    /// [`MAX_LEDGER_ENTRIES`]) returns `previous` itself.
    pub fn uncounted(&mut self, previous: u32) -> u32 {
        if self.entries.len() >= self.limit {
            return previous;
        }
        let id = self.entries.len() as u32;
        self.entries.push(Entry {
            bin: NO_BIN,
            direction: [0.0; 3],
            into_bin: false,
            previous,
            weight: 0.0,
            score: [0.0; SLOTS],
            counted: false,
        });
        id
    }

    /// The bin of entry `entry`, `None` for [`NO_ENTRY`].
    #[inline]
    pub fn bin_of(&self, entry: u32) -> Option<u32> {
        self.entries.get(entry as usize).map(|e| e.bin)
    }

    /// The bin and direction of entry `entry`, `None` for [`NO_ENTRY`].
    #[inline]
    fn bin_and_direction_of(&self, entry: u32) -> Option<(u32, [f32; 3])> {
        self.entries
            .get(entry as usize)
            .map(|e| (e.bin, e.direction))
    }

    /// Credit `score` to slot `slot` of the track whose latest entry is
    /// `entry`.
    #[inline]
    pub fn credit(&mut self, entry: u32, slot: usize, score: f64) {
        if let Some(e) = self.entries.get_mut(entry as usize) {
            e.score[slot.min(SLOTS - 1)] += score;
        }
    }

    /// End the history: pass each entry's score up to the entry before it,
    /// latest first, and add every entry's weight and accumulated score to
    /// `tally`. Leaves the ledger empty for the next history.
    pub fn finish(&mut self, tally: &mut ImportanceTally) {
        for i in (0..self.entries.len()).rev() {
            let Entry {
                bin,
                direction,
                into_bin,
                previous,
                weight,
                score,
                counted,
            } = self.entries[i];
            if into_bin {
                tally.add(bin as usize, weight, score, counted);
            }
            if direction != [0.0; 3] {
                tally.add_toward(bin as usize, direction, weight, score, counted);
            }
            if let Some(p) = self.entries.get_mut(previous as usize) {
                for (a, b) in p.score.iter_mut().zip(score) {
                    *a += b;
                }
            }
        }
        self.entries.clear();
    }
}

/// Weight entering, and score credited, per bin: one per transport thread,
/// summed over threads at the end of a pass.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImportanceTally {
    /// Weight that entered each bin.
    pub weight: Vec<f64>,
    /// Score credited to each bin, per slot.
    pub score: [Vec<f64>; SLOTS],
    /// Entries of each bin, to tell an estimate from few entries.
    pub entries: Vec<u64>,
    /// Entries of each bin that went on to score: an importance credited by
    /// a few scores is mostly noise however many entries it had.
    pub scored: Vec<u64>,
    /// On a pass estimating importances by direction, each bin's sums by
    /// direction, over the entries into it and the turns within it.
    pub by_direction: Option<Box<DirectionTally>>,
}

/// An [`ImportanceTally`]'s sums by direction, per bin: over the entries
/// into it and the turns within it, of their score times their direction,
/// their score and their score times their direction's outer product, and
/// of their weight times their direction and their weight. The scores' say
/// which way the importance-weighted population heads, and how widely; the
/// weights' which way the population itself heads; their ratio is how the
/// importance depends on direction.
/// Sums a [`DirectionTally`] keeps per bin. The scores' second moment
/// separates how much of a bin's importance its lobe carries from how
/// narrow the lobe is, which their first moment alone cannot (see
/// `DirectionLobe::fit` in the `yamc` crate).
pub const DIRECTION_SUMS: usize = 14;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct DirectionTally {
    /// Per bin: score times direction (3), score (summed over the slots),
    /// weight times direction (3), weight, score times the direction's outer
    /// product (6: xx, yy, zz, xy, xz, yz). See [`DIRECTION_SUMS`].
    pub sums: Vec<[f64; DIRECTION_SUMS]>,
    /// Entries and turns, per bin.
    pub entries: Vec<u64>,
    /// Entries and turns that went on to score, per bin.
    pub scored: Vec<u64>,
}

impl DirectionTally {
    fn new(n: usize) -> Self {
        Self {
            sums: vec![[0.0; DIRECTION_SUMS]; n],
            entries: vec![0; n],
            scored: vec![0; n],
        }
    }

    fn merge(&mut self, other: &DirectionTally) {
        for (a, b) in self.sums.iter_mut().zip(&other.sums) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
        for (a, b) in self.entries.iter_mut().zip(&other.entries) {
            *a += b;
        }
        for (a, b) in self.scored.iter_mut().zip(&other.scored) {
            *a += b;
        }
    }
}

impl ImportanceTally {
    /// An empty tally over `n_bins` bins.
    pub fn new(n_bins: usize) -> Self {
        Self {
            weight: vec![0.0; n_bins],
            score: std::array::from_fn(|_| vec![0.0; n_bins]),
            entries: vec![0; n_bins],
            scored: vec![0; n_bins],
            by_direction: None,
        }
    }

    /// Also keep the sums by direction (see [`DirectionTally`]) for the
    /// first `n` bins: a pass that fits lobes in some of its fields puts
    /// those first, and the rest cost neither memory nor time.
    pub fn with_directions(mut self, n: usize) -> Self {
        self.by_direction = Some(Box::new(DirectionTally::new(n.min(self.weight.len()))));
        self
    }

    #[inline]
    fn add_toward(
        &mut self,
        bin: usize,
        direction: [f32; 3],
        weight: f64,
        score: [f64; SLOTS],
        counted: bool,
    ) {
        let Some(d) = self.by_direction.as_deref_mut() else {
            return;
        };
        if bin < d.sums.len() {
            let s: f64 = score.iter().sum();
            let [x, y, z] = direction.map(f64::from);
            let e = &mut d.sums[bin];
            e[0] += s * x;
            e[1] += s * y;
            e[2] += s * z;
            e[3] += s;
            e[4] += weight * x;
            e[5] += weight * y;
            e[6] += weight * z;
            e[7] += weight;
            e[8] += s * x * x;
            e[9] += s * y * y;
            e[10] += s * z * z;
            e[11] += s * x * y;
            e[12] += s * x * z;
            e[13] += s * y * z;
            if counted {
                d.entries[bin] += 1;
                if s != 0.0 {
                    d.scored[bin] += 1;
                }
            }
        }
    }

    #[inline]
    fn add(&mut self, bin: usize, weight: f64, score: [f64; SLOTS], counted: bool) {
        if bin < self.weight.len() {
            self.weight[bin] += weight;
            for (s, v) in self.score.iter_mut().zip(score) {
                s[bin] += v;
            }
            if counted {
                self.entries[bin] += 1;
                if score.iter().any(|&v| v != 0.0) {
                    self.scored[bin] += 1;
                }
            }
        }
    }

    /// Add another thread's tally.
    pub fn merge(&mut self, other: &ImportanceTally) {
        for (a, b) in self.weight.iter_mut().zip(&other.weight) {
            *a += b;
        }
        for (sa, sb) in self.score.iter_mut().zip(&other.score) {
            for (a, b) in sa.iter_mut().zip(sb) {
                *a += b;
            }
        }
        for (a, b) in self.entries.iter_mut().zip(&other.entries) {
            *a += b;
        }
        for (a, b) in self.scored.iter_mut().zip(&other.scored) {
            *a += b;
        }
        match (
            self.by_direction.as_deref_mut(),
            other.by_direction.as_deref(),
        ) {
            (Some(a), Some(b)) => a.merge(b),
            (None, Some(b)) => self.by_direction = Some(Box::new(b.clone())),
            _ => {}
        }
    }

    /// Each bin's importance: the slots' scores, each times its entry of
    /// `slot_weights`, per unit weight entering; 0 where nothing entered or
    /// nothing scored.
    pub fn importance(&self, slot_weights: [f64; SLOTS]) -> Vec<f64> {
        (0..self.weight.len())
            .map(|b| {
                let s: f64 = (0..SLOTS).map(|k| self.score[k][b] * slot_weights[k]).sum();
                let w = self.weight[b];
                if w > 0.0 && s > 0.0 {
                    s / w
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// How the scores of class-folded tallies (a shutdown dose run, see
/// [`crate::welford::ClassFold`]) are credited: a score of class `k` in bin
/// `b` of tally `t` counts for what it adds to the folded rows, each row's
/// bin weighted: the sum over `(row, c)` in `coeffs[k]` of
/// `c * weight[t][row * width + b]`, where `width` is the tally's bins before the fold.
#[derive(Debug, Clone)]
pub struct ClassCredit {
    /// Per class, its nonzero `(row, coefficient)` pairs (the fold's).
    pub coeffs: std::sync::Arc<Vec<Vec<(u32, f64)>>>,
    /// Per tally, `None` when its scores are not credited, else its width
    /// and one weight per folded bin (`rows * width`, row-major).
    pub tallies: Vec<Option<(usize, Vec<f64>)>>,
}

impl ClassCredit {
    /// What a score of class `class` in bin `bin` of tally `tally` is
    /// credited per unit.
    #[inline]
    pub fn weight(&self, tally: usize, bin: usize, class: u32) -> f64 {
        let (Some(Some((width, weights))), Some(rows)) =
            (self.tallies.get(tally), self.coeffs.get(class as usize))
        else {
            return 0.0;
        };
        rows.iter()
            .map(|&(row, c)| {
                c * weights
                    .get(row as usize * width + bin)
                    .copied()
                    .unwrap_or(0.0)
            })
            .sum()
    }
}

/// What a transport thread keeps for forward importance estimation, beside
/// its tally scores: the history's ledger, the thread's importance tally, the
/// latest ledger entry of the track being transported, and which tallies'
/// scores are credited, with what weight per bin.
#[derive(Debug, Clone, Default)]
pub struct ImportanceState {
    ledger: HistoryLedger,
    /// The thread's sums over its histories.
    pub tally: ImportanceTally,
    /// The latest entry of the track being transported, which its scores go
    /// to.
    pub current: u32,
    /// Per tally (by its index in the run's tallies), `None` when its scores
    /// are not credited, else the slot they go to and one weight per tally
    /// bin a score is multiplied by before it is credited.
    credit: Vec<Option<(usize, Vec<f64>)>>,
    /// How a classed score is credited instead, on a pass over class-folded
    /// tallies; to slot 0.
    class_credit: Option<std::sync::Arc<ClassCredit>>,
    /// How many bins, from the first, the pass estimates importances of by
    /// direction too (0 for none).
    directions: usize,
}

impl ImportanceState {
    /// Estimate importances over `n_bins` bins for the scores of the
    /// tallies `credit` weights (see `Self::credit`).
    pub fn new(n_bins: usize, credit: Vec<Option<(usize, Vec<f64>)>>) -> Self {
        Self {
            ledger: HistoryLedger::default(),
            tally: ImportanceTally::new(n_bins),
            current: NO_ENTRY,
            credit,
            class_credit: None,
            directions: 0,
        }
    }

    /// Estimate importances by direction too in the first `n` bins (see
    /// [`ImportanceTally::by_direction`]).
    pub fn with_directions(mut self, n: usize) -> Self {
        self.tally = std::mem::take(&mut self.tally).with_directions(n);
        self.directions = self.tally.by_direction.as_ref().map_or(0, |d| d.sums.len());
        self
    }

    /// Whether the pass estimates importances by direction.
    #[inline]
    pub fn by_direction(&self) -> bool {
        self.directions > 0
    }

    /// Credit the scores made under a class by `credit` (see
    /// [`ClassCredit`]); scores without a class keep [`Self::new`]'s.
    pub fn with_class_credit(mut self, credit: std::sync::Arc<ClassCredit>) -> Self {
        self.class_credit = Some(credit);
        self
    }

    /// Credit a score `value` to tally `tally_idx`'s bin `bin_idx` to the
    /// current track, weighted, when that tally is credited. A score made
    /// under class `class` (not [`crate::welford::NO_CLASS`]) is weighted by
    /// the class credit, when the state has one.
    #[inline]
    pub fn score(&mut self, tally_idx: usize, bin_idx: usize, class: u32, value: f64) {
        if self.current == NO_ENTRY {
            return;
        }
        if class != crate::welford::NO_CLASS
            && let Some(cc) = self.class_credit.as_deref()
        {
            let w = cc.weight(tally_idx, bin_idx, class);
            if w != 0.0 {
                self.ledger.credit(self.current, 0, value * w);
            }
            return;
        }
        if let Some(Some((slot, weights))) = self.credit.get(tally_idx) {
            let w = weights.get(bin_idx).copied().unwrap_or(0.0);
            if w != 0.0 {
                self.ledger.credit(self.current, *slot, value * w);
            }
        }
    }

    /// The current track entered `bin` with `weight`, unless its latest
    /// entry is in `bin` already; returns its latest entry either way,
    /// which becomes the current one.
    #[inline]
    pub fn enter(&mut self, latest: u32, bin: u32, weight: f64) -> u32 {
        let entry = if self.ledger.bin_of(latest) == Some(bin) {
            latest
        } else {
            self.ledger.enter(latest, bin, weight)
        };
        self.current = entry;
        entry
    }

    /// The current track, heading in `direction`, is in `bin` with
    /// `weight`: a new entry when it entered `bin`, or turned to another
    /// direction within it, in a bin whose importance is estimated by
    /// direction (otherwise as [`Self::enter`]); returns its latest entry,
    /// which becomes the current one.
    #[inline]
    pub fn enter_toward(&mut self, latest: u32, bin: u32, direction: [f64; 3], weight: f64) -> u32 {
        // A bin without sums by direction is entered once, whichever way
        // the track turns in it.
        if bin as usize >= self.directions {
            return self.enter(latest, bin, weight);
        }
        let direction = direction.map(|c| c as f32);
        let entry = match self.ledger.bin_and_direction_of(latest) {
            Some((b, d)) if b == bin && d == direction => latest,
            Some((b, _)) if b == bin => self
                .ledger
                .enter_toward(latest, bin, direction, false, weight),
            _ => self
                .ledger
                .enter_toward(latest, bin, direction, true, weight),
        };
        self.current = entry;
        entry
    }

    /// A latest entry for another copy of the track whose latest entry is
    /// `latest`, whose entries do not count towards their bins' entries
    /// (see [`HistoryLedger::uncounted`]).
    pub fn uncounted(&mut self, latest: u32) -> u32 {
        self.ledger.uncounted(latest)
    }

    /// End the history (see [`HistoryLedger::finish`]).
    pub fn finish_history(&mut self) {
        self.ledger.finish(&mut self.tally);
        self.current = NO_ENTRY;
    }
}

#[cfg(test)]
mod tests {
    use super::{HistoryLedger, ImportanceState, ImportanceTally, NO_ENTRY};

    #[test]
    fn a_full_ledger_credits_its_latest_entry_and_grows_no_further() {
        let mut ledger = HistoryLedger::with_limit(2);
        let a = ledger.enter(NO_ENTRY, 0, 1.0);
        let b = ledger.enter(a, 1, 0.5);
        // Full: entering bin 2 keeps the track on its latest entry, and a
        // copy of it shares that entry.
        assert_eq!(ledger.enter(b, 2, 0.25), b);
        assert_eq!(ledger.uncounted(b), b);
        ledger.credit(b, 0, 4.0);
        let mut tally = ImportanceTally::new(3);
        ledger.finish(&mut tally);
        // Every entry before the cap still gets the score; bin 2 gets
        // nothing from this history.
        assert_eq!(tally.score[0], vec![4.0, 4.0, 0.0]);
        assert_eq!(tally.weight, vec![1.0, 0.5, 0.0]);
        assert_eq!(tally.entries, vec![1, 1, 0]);
    }

    #[test]
    fn a_state_credits_only_its_tallies_and_enters_each_bin_once() {
        // Tally 0 is not credited; tally 1's bin 1 counts double.
        let mut s = ImportanceState::new(3, vec![None, Some((0, vec![1.0, 2.0]))]);
        let a = s.enter(NO_ENTRY, 0, 1.0);
        // A collision in the same bin is not a new entry.
        assert_eq!(s.enter(a, 0, 0.5), a);
        let b = s.enter(a, 2, 0.5);
        s.score(0, 0, crate::welford::NO_CLASS, 10.0);
        s.score(1, 1, crate::welford::NO_CLASS, 3.0);
        s.finish_history();
        assert_eq!(s.tally.score[0], vec![6.0, 0.0, 6.0]);
        assert_eq!(s.tally.weight, vec![1.0, 0.0, 0.5]);
        assert_ne!(a, b);
        assert_eq!(s.current, NO_ENTRY);
    }

    #[test]
    fn a_classed_score_is_credited_what_it_adds_to_the_weighted_rows() {
        use super::ClassCredit;
        use std::sync::Arc;
        // Two rows of a two-bin tally. Class 0 adds 2x to row 0 and 3x to
        // row 1; class 1 nothing.
        let credit = Arc::new(ClassCredit {
            coeffs: Arc::new(vec![vec![(0, 2.0), (1, 3.0)], vec![]]),
            tallies: vec![Some((2, vec![1.0, 10.0, 100.0, 1000.0]))],
        });
        assert_eq!(credit.weight(0, 1, 0), 2.0 * 10.0 + 3.0 * 1000.0);
        assert_eq!(credit.weight(0, 0, 1), 0.0);
        let mut s =
            ImportanceState::new(1, vec![Some((1, vec![5.0, 5.0]))]).with_class_credit(credit);
        let a = s.enter(NO_ENTRY, 0, 1.0);
        s.score(0, 0, 0, 1.0);
        s.score(0, 0, 1, 1.0);
        // Without a class, the plain credit, to its slot.
        s.score(0, 1, crate::welford::NO_CLASS, 1.0);
        s.finish_history();
        assert_eq!(a, 0);
        assert_eq!(s.tally.score[0], vec![2.0 + 300.0]);
        assert_eq!(s.tally.score[1], vec![5.0]);
    }

    #[test]
    fn scores_reach_every_entry_before_them_and_no_other() {
        let mut ledger = HistoryLedger::default();
        let mut tally = ImportanceTally::new(4);
        // A neutron enters bins 0 then 1, makes a photon there, enters 2.
        let n0 = ledger.enter(NO_ENTRY, 0, 1.0);
        let n1 = ledger.enter(n0, 1, 1.0);
        let photon = n1;
        let n2 = ledger.enter(n1, 2, 1.0);
        // The neutron scores 1 in bin 2; the photon, split into two halves
        // in bin 3, scores 4 from one half.
        ledger.credit(n2, 0, 1.0);
        let p3a = ledger.enter(photon, 3, 0.5);
        let _p3b = ledger.enter(photon, 3, 0.5);
        ledger.credit(p3a, 1, 4.0);
        ledger.finish(&mut tally);
        // Bin 0 and 1 precede both scores; bin 2 only the neutron's; bin 3
        // the photon's, over the weight of both halves. Each slot apart.
        assert_eq!(tally.score[0], vec![1.0, 1.0, 1.0, 0.0]);
        assert_eq!(tally.score[1], vec![4.0, 4.0, 0.0, 4.0]);
        assert_eq!(tally.weight, vec![1.0, 1.0, 1.0, 1.0]);
        assert_eq!(tally.entries, vec![1, 1, 1, 2]);
        // Of bin 3's two entries, only one half went on to score.
        assert_eq!(tally.scored, vec![1, 1, 1, 1]);
        assert_eq!(tally.importance([1.0, 1.0]), vec![5.0, 5.0, 1.0, 4.0]);
        assert_eq!(tally.importance([1.0, 0.5]), vec![3.0, 3.0, 1.0, 2.0]);
        // The ledger starts the next history empty.
        let m = ledger.enter(NO_ENTRY, 0, 2.0);
        assert_eq!(m, 0);
        ledger.finish(&mut tally);
        assert_eq!(tally.weight[0], 3.0);
        assert_eq!(tally.importance([1.0, 1.0])[0], 5.0 / 3.0);
    }

    #[test]
    fn an_uncounted_copy_adds_its_weight_and_score_but_no_entries() {
        let mut s = ImportanceState::new(2, vec![Some((0, vec![1.0]))]);
        // A neutron in bin 0 makes a photon followed as two copies of half
        // its weight, each entering bin 1; only the second scores.
        let n = s.enter(NO_ENTRY, 0, 1.0);
        let first = s.enter(n, 1, 0.5);
        let branch = s.uncounted(n);
        let second = s.enter(branch, 1, 0.5);
        assert_ne!(first, second);
        s.score(0, 0, crate::welford::NO_CLASS, 4.0);
        // A later entry of the uncounted copy stays uncounted.
        s.enter(second, 0, 0.5);
        s.finish_history();
        assert_eq!(s.tally.weight, vec![1.5, 1.0]);
        assert_eq!(s.tally.score[0], vec![4.0, 4.0]);
        // Bin 1 was entered by one photon, bin 0 by the neutron alone.
        assert_eq!(s.tally.entries, vec![1, 1]);
        assert_eq!(s.tally.scored, vec![1, 0]);
    }

    #[test]
    fn threads_add_up() {
        let mut a = ImportanceTally::new(2);
        let mut b = ImportanceTally::new(2);
        let mut ledger = HistoryLedger::default();
        let e = ledger.enter(NO_ENTRY, 1, 2.0);
        ledger.credit(e, 0, 3.0);
        ledger.finish(&mut a);
        let e = ledger.enter(NO_ENTRY, 1, 1.0);
        ledger.credit(e, 0, 0.0);
        ledger.finish(&mut b);
        a.merge(&b);
        assert_eq!(a.weight, vec![0.0, 3.0]);
        assert_eq!(a.importance([1.0, 1.0]), vec![0.0, 1.0]);
    }
}
