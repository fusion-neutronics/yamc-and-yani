//! Where a run's large scores come from: each tally's score in each history,
//! split by the weight-window bin in which the scoring particle's weight was
//! last raised by roulette.
//!
//! A weight window plays roulette with a particle lighter than the window
//! and gives a survivor the window's weight. Where the window is right for
//! the particles there, that is cheap and harmless. Where it is right on
//! average but far too high for a few of them (those that head down a duct,
//! or reach a detector by a path the rest do not take), the few that survive
//! carry a weight far above what their path is worth, and the tally they
//! reach is a lottery: rare, large scores carry its mean and its error.
//!
//! A run that traces origins gives each track the bin of its latest roulette
//! survival (a split copy and a secondary take their parent's), credits each
//! score to the scoring track's origin, and at the end of each history adds,
//! per tally and origin, the history's score `s_o` from that origin and
//! `s_o * S`, where `S` is the history's whole score in the tally (over its
//! bins). Over the run, the second sums partition the tally's raw second
//! moment, `sum S^2`, among the origins, and the first its mean. An origin
//! with a much larger share of the second moment than of the mean is where
//! the lottery is drawn.

use rustc_hash::FxHashMap;

/// No origin: a track whose weight no roulette raised (a source particle and
/// what it made, before any survival).
pub const NO_ORIGIN: u32 = u32::MAX;

/// Per tally and origin, the run's sums.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OriginTally {
    /// Per tally (by its index in the run's tallies), per origin: the summed
    /// score from that origin, and the summed product of that score with
    /// the history's whole score in the tally.
    pub by_tally: Vec<FxHashMap<u32, [f64; 2]>>,
}

impl OriginTally {
    /// Empty sums for `n_tallies` tallies.
    pub fn new(n_tallies: usize) -> Self {
        Self {
            by_tally: vec![FxHashMap::default(); n_tallies],
        }
    }

    /// Add another thread's (or rank's) sums.
    pub fn merge(&mut self, other: &OriginTally) {
        if self.by_tally.len() < other.by_tally.len() {
            self.by_tally
                .resize_with(other.by_tally.len(), FxHashMap::default);
        }
        for (a, b) in self.by_tally.iter_mut().zip(&other.by_tally) {
            for (&origin, &[m1, m2]) in b {
                let e = a.entry(origin).or_insert([0.0; 2]);
                e[0] += m1;
                e[1] += m2;
            }
        }
    }

    /// The sums as flat `[tally, origin, first, second]` quadruples, for
    /// sending between MPI ranks; [`Self::from_flat`] reads them back.
    pub fn to_flat(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for (t, m) in self.by_tally.iter().enumerate() {
            for (&origin, &[m1, m2]) in m {
                out.extend([t as f64, origin as f64, m1, m2]);
            }
        }
        out
    }

    /// Add the quadruples of [`Self::to_flat`]; a quadruple whose tally is
    /// not finite (padding) is skipped.
    pub fn add_flat(&mut self, flat: &[f64]) {
        for q in flat.as_chunks::<4>().0 {
            if !q[0].is_finite() {
                continue;
            }
            let t = q[0] as usize;
            if t >= self.by_tally.len() {
                self.by_tally.resize_with(t + 1, FxHashMap::default);
            }
            let e = self.by_tally[t].entry(q[1] as u32).or_insert([0.0; 2]);
            e[0] += q[2];
            e[1] += q[3];
        }
    }
}

/// What a transport thread keeps to trace origins: the current track's
/// origin, the history's scores by tally and origin, and the thread's sums.
#[derive(Debug, Clone, Default)]
pub struct OriginState {
    /// The origin of the track being transported, which its scores go to.
    pub current: u32,
    /// This history's scores, keyed `tally << 32 | origin`.
    scratch: FxHashMap<u64, f64>,
    /// Per tally, this history's whole score (filled at its end).
    totals: Vec<f64>,
    /// The thread's sums over its histories.
    pub tally: OriginTally,
}

impl OriginState {
    /// Trace the origins of the scores of `n_tallies` tallies.
    pub fn new(n_tallies: usize) -> Self {
        Self {
            current: NO_ORIGIN,
            scratch: FxHashMap::default(),
            totals: vec![0.0; n_tallies],
            tally: OriginTally::new(n_tallies),
        }
    }

    /// Credit a score `value` to tally `tally_idx` from the current track.
    #[inline]
    pub fn score(&mut self, tally_idx: usize, value: f64) {
        let key = ((tally_idx as u64) << 32) | self.current as u64;
        *self.scratch.entry(key).or_insert(0.0) += value;
    }

    /// End the history: add each origin's score, and its product with the
    /// history's whole score in the tally, to the sums.
    pub fn finish_history(&mut self) {
        for (&key, &s) in &self.scratch {
            if let Some(t) = self.totals.get_mut((key >> 32) as usize) {
                *t += s;
            }
        }
        for (&key, &s) in &self.scratch {
            let t = (key >> 32) as usize;
            let total = self.totals.get(t).copied().unwrap_or(0.0);
            if let Some(m) = self.tally.by_tally.get_mut(t) {
                let e = m.entry(key as u32).or_insert([0.0; 2]);
                e[0] += s;
                e[1] += s * total;
            }
        }
        self.scratch.clear();
        self.totals.iter_mut().for_each(|t| *t = 0.0);
        self.current = NO_ORIGIN;
    }
}

#[cfg(test)]
mod tests {
    use super::{OriginState, OriginTally, NO_ORIGIN};

    #[test]
    fn the_origins_partition_each_tallys_second_moment() {
        let mut s = OriginState::new(2);
        // History 1: an unrouletted track scores 1 in tally 0, then a
        // survivor of bin 7 scores 3 there and 2 in tally 1.
        s.score(0, 1.0);
        s.current = 7;
        s.score(0, 3.0);
        s.score(1, 2.0);
        s.finish_history();
        assert_eq!(s.current, NO_ORIGIN);
        // History 2: only the unrouletted track, 2 in tally 0.
        s.score(0, 2.0);
        s.finish_history();
        let t0 = &s.tally.by_tally[0];
        // Tally 0's second moment, 4^2 + 2^2 = 20: 1*4 + 2*2 from no origin,
        // 3*4 from bin 7.
        assert_eq!(t0[&NO_ORIGIN], [3.0, 8.0]);
        assert_eq!(t0[&7], [3.0, 12.0]);
        assert_eq!(s.tally.by_tally[1][&7], [2.0, 4.0]);
        // Through the flat form and back, and merged.
        let mut back = OriginTally::new(0);
        back.add_flat(&s.tally.to_flat());
        back.add_flat(&[f64::NAN, 0.0, 0.0, 0.0]);
        assert_eq!(back, s.tally);
        back.merge(&s.tally);
        assert_eq!(back.by_tally[0][&7], [6.0, 24.0]);
    }
}
