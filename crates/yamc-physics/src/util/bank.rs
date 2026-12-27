// Particle banking system
//
// Handles secondary particle queuing from multi-neutron reactions (n,2n), (n,3n), etc.
// May extend to eigenvalue/criticality work if that is added later.

use yamc_particle::particle::Particle;
use yamc_rng::secondary_seed;

/// Default capacity for the particle bank.
pub const DEFAULT_CAPACITY: usize = 1000;

/// Particles each lineage of a history may transport, beyond the particles
/// that start lineages, before the history is taken not to drain (see
/// [`ParticleBank::past_drain_ceiling`]).
pub const MAX_PARTICLES_PER_LINEAGE: usize = 50_000;

/// Per-history budget on weight-window split copies. Splitting stops once a
/// source history holds this many more copies than weight-window roulette has
/// killed (see [`ParticleBank::ww_budget_used`]), leaving further particles
/// intact (their weight conserved) rather than growing the population without
/// bound. Counting the copies held, not every copy made, lets a history that
/// splits on the way in and is rouletted on the way back keep splitting where
/// it is still too heavy. This caps the cost of a deep, heavily-splitting history while
/// keeping tallies unbiased: unlike a hard per-history particle cap (which
/// dropped still-queued split particles and destroyed their weight, biasing
/// DeGVR flux low), the budget never discards a particle -- the bank always
/// drains -- it only limits how many extra copies deep penetration spawns.
pub const WW_SPLIT_BUDGET_PER_HISTORY: usize = 10_000;

/// Most weight-window split copies one source history makes in all. The copies
/// it holds do not bound the copies it makes: where splitting and roulette keep
/// pace, a history makes copies without end inside the budget above, and one
/// thread can fly it for an hour while the others wait at the end of the run.
/// Past this it splits no more, as past the budget: its particles go on whole.
/// Above what histories were seen to make under windows that follow the flux
/// (at most 44,000 in the cases of `tools/vr_suite` and 600,000 in 71,000
/// histories of its full-density tokamak), and at most minutes of one thread.
pub const WW_SPLIT_COPIES_PER_HISTORY: usize = 1_000_000;

/// How far weight windows may split one source history: past either limit its
/// particles go on whole, so no limit biases a tally.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitLimits {
    /// Split copies a history may hold (see [`WW_SPLIT_BUDGET_PER_HISTORY`]).
    pub held: usize,
    /// Split copies a history may make in all (see
    /// [`WW_SPLIT_COPIES_PER_HISTORY`]).
    pub made: usize,
}

impl Default for SplitLimits {
    fn default() -> Self {
        SplitLimits {
            held: WW_SPLIT_BUDGET_PER_HISTORY,
            made: WW_SPLIT_COPIES_PER_HISTORY,
        }
    }
}

/// What the weight windows did over a run: summed over histories by
/// [`ParticleBank::finish_history`] and over threads (and MPI ranks) by
/// [`WeightWindowCounts::merge`]. Window counts cover collisions of particle
/// types that have a window.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WeightWindowCounts {
    /// Source histories.
    pub histories: u64,
    /// Particles transported: sources, secondaries and split copies.
    pub particles: u64,
    /// The most particles one history transported.
    pub max_particles_per_history: u64,
    /// Collisions at which a window was checked, and voxel crossings at which
    /// one was (see `crossing_checks`).
    pub checks: u64,
    /// The checks made between collisions, when the windows check at
    /// crossings: as particles crossed a window voxel face, and between faces
    /// where blended windows fall steeply.
    #[serde(default)]
    pub crossing_checks: u64,
    /// Collisions outside the window's mesh or energy bins, or in a voxel
    /// without a window, where the windows do nothing.
    pub no_window: u64,
    /// Splits, and the copies they added.
    pub split_events: u64,
    pub split_copies: u64,
    /// The most split copies one history made.
    pub max_split_copies_per_history: u64,
    /// Split copies that reached a void before parting from the particle
    /// they were split from, under surface tracking. A split makes copies at
    /// one point heading one way; each parts from the others at its own first
    /// collision, and those that reach a void first cross it together,
    /// scoring alike there: one particle's worth of variance at the tracking
    /// cost of all of them. Estimated from the split particle itself, whose
    /// next flight is a sample of each copy's: when it reaches a void before
    /// colliding, the split's copies are counted, which counts the expected
    /// number of copies that do.
    #[serde(default)]
    pub split_copies_into_void: u64,
    /// Splits that needed more than `max_split` copies, which leave the
    /// copies above their window: a window that drops steeply between
    /// neighbouring voxels, or one set far below the source weight.
    pub splits_capped_at_max_split: u64,
    /// The per-history split budget the run used (split copies per history).
    pub split_budget: u64,
    /// Histories in which the per-history split budget refused copies, and
    /// the copies it refused.
    pub histories_at_split_budget: u64,
    pub splits_cut_short: u64,
    /// Roulette games lost and won.
    pub roulette_kills: u64,
    pub roulette_survivals: u64,
    /// Roulettes played below a weight floor above the particle's window, and
    /// the particles they killed. Below a floor that is below the window, the
    /// floor's roulette stands for the window's and counts as one.
    pub weight_floor_roulettes: u64,
    pub weight_floor_kills: u64,
}

impl WeightWindowCounts {
    /// Add another run, thread or rank's counts to these.
    pub fn merge(&mut self, other: &Self) {
        self.histories += other.histories;
        self.particles += other.particles;
        self.max_particles_per_history = self
            .max_particles_per_history
            .max(other.max_particles_per_history);
        self.checks += other.checks;
        self.crossing_checks += other.crossing_checks;
        self.no_window += other.no_window;
        self.split_events += other.split_events;
        self.split_copies += other.split_copies;
        self.max_split_copies_per_history = self
            .max_split_copies_per_history
            .max(other.max_split_copies_per_history);
        self.split_copies_into_void += other.split_copies_into_void;
        self.splits_capped_at_max_split += other.splits_capped_at_max_split;
        self.split_budget = self.split_budget.max(other.split_budget);
        self.histories_at_split_budget += other.histories_at_split_budget;
        self.splits_cut_short += other.splits_cut_short;
        self.roulette_kills += other.roulette_kills;
        self.roulette_survivals += other.roulette_survivals;
        self.weight_floor_roulettes += other.weight_floor_roulettes;
        self.weight_floor_kills += other.weight_floor_kills;
    }
}

/// Per-history bank of secondary particles produced during transport
/// (e.g. from (n,2n)/(n,3n) and secondary-photon production).
///
/// Internally a `Vec` used as a stack (LIFO).
///
/// # Why the order does not matter
///
/// Every banked particle carries the 32-bit seed of its OWN collision stream,
/// derived at BANK time from `(the seed of the walk that banked it, its ordinal
/// among that walk's secondaries)` via
/// [`secondary_seed`]. The transport loop
/// re-seeds its PCG from that value when the particle is popped, instead of
/// letting the secondary continue whatever state the parent happened to leave
/// behind. What a secondary samples is therefore a function of its position in
/// the emission tree alone, not of when it was scheduled, so this stack order
/// and the GPU kernel's in-thread FIFO produce the same physics.
pub struct ParticleBank {
    /// Stack of particles to be transported (primary + secondaries)
    stack: Vec<Particle>,
    /// Parallel to [`stack`](Self::stack): the identity-derived collision seed
    /// of each banked particle. Kept beside the particles rather than on
    /// `Particle` so the hot, widely-cloned particle struct stays unchanged.
    seeds: Vec<u32>,
    /// Seed of the walk currently being transported, i.e. of the particle the
    /// last [`pop_particle`](Self::pop_particle) returned. Parent half of the
    /// key every [`bank_secondary`](Self::bank_secondary) derives from.
    walk_seed: u32,
    /// How many secondaries the current walk has banked, i.e. the ordinal the
    /// next [`bank_secondary`](Self::bank_secondary) will use. Reset on every
    /// pop, so each walk numbers its own secondaries from 0.
    walk_secondaries: u32,
    /// Geometry configuration of the walk currently being transported (see
    /// `Particle::configuration`). Every secondary it banks is stamped with
    /// it, so the physics that makes secondaries need not know about
    /// configurations.
    walk_configuration: u16,
    /// Cumulative count of weight-window split copies created during the
    /// current history. Used to bound splitting to a per-history budget so a
    /// deep, heavily-splitting history cannot explode the population; reset by
    /// [`ParticleBank::clear`] at the start of each history.
    ww_splits: usize,
    /// Split copies the current history holds against its split budget: each
    /// copy made adds one, and each particle that weight-window roulette kills
    /// gives one back (never below zero). So a history that splits on the way
    /// in and is rouletted on the way back can still split where it arrives
    /// too heavy, while the population the windows add stays bounded. Reset by
    /// [`ParticleBank::clear`].
    ww_budget_used: usize,
    /// How far the windows may split each history. Not reset by
    /// [`ParticleBank::clear`].
    split_limits: SplitLimits,
    /// Cumulative count of fission neutrons produced during the current
    /// history, across every generation of its chain. Unlike
    /// [`ww_splits`](Self::ww_splits) it bounds nothing: the guard against a
    /// supercritical geometry being transported forever is on the LIVE bank
    /// depth, and this is the diagnostic that names the cause when
    /// that guard, or the drain ceiling behind it, fires. Reset by
    /// [`ParticleBank::clear`].
    fission_progeny: usize,
    /// Lineages started during the current history beside its source and its
    /// split copies: a shutdown dose run's later irradiation stages' source
    /// neutrons and its decay-photon copies. Reset by [`ParticleBank::clear`].
    extra_lineages: usize,
    /// Split copies the per-history budget refused during the current history.
    /// Reset by [`ParticleBank::clear`].
    ww_cut: usize,
    /// Particles the current history stopped at a recorded surface, in the
    /// order they reached it. Reset by [`ParticleBank::clear`].
    recorded: Vec<Particle>,
    /// Weight-window counts of the finished histories this bank has run. Not
    /// reset by [`ParticleBank::clear`]: the bank is reused across a thread's
    /// histories, and these are read once, at the end of the batch.
    ww_counts: WeightWindowCounts,
}

/// The push / pop / seed accessors are `#[inline]`: they sit on the
/// per-walk path of the transport loop in another crate, and without LTO a
/// cross-crate call to them is not inlined. Once they carried the
/// secondary-seed bookkeeping as well as the `Vec` op, that call overhead
/// measured as ~3.5% of CPU transport throughput on an (n,2n)-heavy model
/// (Li6 core + Be9 shell at 14 MeV); with `#[inline]` that overhead is gone.
impl ParticleBank {
    /// Create a new empty particle bank
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_CAPACITY)
    }

    /// Create a particle bank with an initial capacity
    pub fn with_capacity(capacity: usize) -> Self {
        ParticleBank {
            stack: Vec::with_capacity(capacity),
            seeds: Vec::with_capacity(capacity),
            walk_seed: 0,
            walk_secondaries: 0,
            walk_configuration: 0,
            ww_splits: 0,
            ww_budget_used: 0,
            split_limits: SplitLimits::default(),
            fission_progeny: 0,
            extra_lineages: 0,
            ww_cut: 0,
            recorded: Vec::new(),
            ww_counts: WeightWindowCounts::default(),
        }
    }

    /// This bank with `limits` on how far the windows may split a history.
    pub fn with_split_limits(mut self, limits: SplitLimits) -> Self {
        self.split_limits = limits;
        self
    }

    /// How far the windows may split each history.
    #[inline]
    pub fn split_limits(&self) -> SplitLimits {
        self.split_limits
    }

    /// Weight-window split copies created so far this history.
    pub fn ww_splits(&self) -> usize {
        self.ww_splits
    }

    /// Split copies this history holds against its split budget: the copies
    /// made, less the particles weight-window roulette has killed.
    #[inline]
    pub fn ww_budget_used(&self) -> usize {
        self.ww_budget_used
    }

    /// Record a weight-window check that split a particle into `copies` extra
    /// copies, that the split budget refused `refused` more, and whether the
    /// split needed more copies than `max_split` allows (counted only when it
    /// made copies).
    #[inline]
    pub fn record_ww_split(&mut self, copies: usize, refused: usize, capped: bool) {
        self.ww_counts.checks += 1;
        if copies > 0 {
            self.ww_splits += copies;
            self.ww_budget_used += copies;
            self.ww_counts.split_events += 1;
            self.ww_counts.split_copies += copies as u64;
            if capped {
                self.ww_counts.splits_capped_at_max_split += 1;
            }
        }
        self.ww_cut += refused;
        self.ww_counts.splits_cut_short += refused as u64;
    }

    /// Record that `copies` split copies reached a void before parting from
    /// the particle they were split from (see
    /// [`WeightWindowCounts::split_copies_into_void`]).
    #[inline]
    pub fn record_split_copies_into_void(&mut self, copies: usize) {
        self.ww_counts.split_copies_into_void += copies as u64;
    }

    /// Record a weight-window check that played roulette.
    #[inline]
    pub fn record_ww_roulette(&mut self, survived: bool) {
        self.ww_counts.checks += 1;
        if survived {
            self.ww_counts.roulette_survivals += 1;
        } else {
            self.ww_counts.roulette_kills += 1;
            self.ww_budget_used = self.ww_budget_used.saturating_sub(1);
        }
    }

    /// Record a weight-window check that played roulette below the weight floor.
    #[inline]
    pub fn record_ww_floor_roulette(&mut self, survived: bool) {
        self.ww_counts.checks += 1;
        self.ww_counts.weight_floor_roulettes += 1;
        if !survived {
            self.ww_counts.weight_floor_kills += 1;
            self.ww_budget_used = self.ww_budget_used.saturating_sub(1);
        }
    }

    /// Count the check about to be recorded as one made at a voxel crossing.
    #[inline]
    pub fn record_ww_crossing(&mut self) {
        self.ww_counts.crossing_checks += 1;
    }

    /// Record a weight-window check that left the particle alone.
    #[inline]
    pub fn record_ww_in_window(&mut self) {
        self.ww_counts.checks += 1;
    }

    /// Record a collision of a windowed particle type where no window applies.
    #[inline]
    pub fn record_ww_no_window(&mut self) {
        self.ww_counts.no_window += 1;
    }

    /// Close the current history, which transported `particles` particles, into
    /// [`ww_counts`](Self::ww_counts).
    pub fn finish_history(&mut self, particles: u64) {
        let c = &mut self.ww_counts;
        c.histories += 1;
        c.particles += particles;
        c.max_particles_per_history = c.max_particles_per_history.max(particles);
        c.max_split_copies_per_history = c.max_split_copies_per_history.max(self.ww_splits as u64);
        if self.ww_cut > 0 {
            c.histories_at_split_budget += 1;
        }
    }

    /// Weight-window counts of the histories this bank has finished.
    pub fn ww_counts(&self) -> WeightWindowCounts {
        self.ww_counts
    }

    /// Record that a fission event produced `n` neutrons this history, and
    /// return the history's running total across every generation of its chain.
    ///
    /// Counts the neutrons the event SAMPLED, not the ones that ended up on the
    /// stack: the analog fission arm continues the walk as the first of them
    /// rather than banking it, and that neutron multiplies exactly like its
    /// siblings.
    #[inline]
    pub fn record_fission_progeny(&mut self, n: usize) -> usize {
        self.fission_progeny += n;
        self.fission_progeny
    }

    /// Fission neutrons produced so far this history.
    pub fn fission_progeny(&self) -> usize {
        self.fission_progeny
    }

    /// Record `n` more lineages started this history beside its source and
    /// its split copies (see `extra_lineages`).
    #[inline]
    pub fn record_extra_lineages(&mut self, n: usize) {
        self.extra_lineages += n;
    }

    /// Bank another particle of a source that starts several in one history (a
    /// recorded surface source's), on the collision stream of `seed`. It is
    /// a source particle like the first, so it has a split budget of its own.
    pub fn add_next_source_particle(&mut self, particle: Particle, seed: u32) {
        self.ww_budget_used = 0;
        self.extra_lineages += 1;
        self.add_source_particle(particle, seed);
    }

    /// Keep `particle`, which has reached a recorded surface.
    #[inline]
    pub fn record(&mut self, particle: Particle) {
        self.recorded.push(particle);
    }

    /// The particles the current history stopped at a recorded surface.
    pub fn recorded(&self) -> &[Particle] {
        &self.recorded
    }

    /// Lineages started so far this history beside its source and its split
    /// copies.
    pub fn extra_lineages(&self) -> usize {
        self.extra_lineages
    }

    /// Whether a history that has popped `processed` particles has outgrown
    /// its allowance: [`MAX_PARTICLES_PER_LINEAGE`] particles that do not
    /// start a lineage for each lineage it holds (the source, each split copy
    /// and each extra lineage), pooled, so one runaway lineage can use it
    /// all. A lineage start made but not yet processed is subtracted too, so
    /// a queued one only delays the ceiling.
    pub fn past_drain_ceiling(&self, processed: usize) -> bool {
        let starts = self.ww_splits + self.extra_lineages;
        processed.saturating_sub(starts) > MAX_PARTICLES_PER_LINEAGE * (1 + starts)
    }

    /// Add a primary particle to the bank, on the history's own collision
    /// stream. `seed` is the source particle's identity seed, i.e.
    /// `yamc_rng::history_seed(base_seed, global_index)`; it
    /// roots the whole history's secondary-seed tree.
    ///
    /// This also opens the source particle's walk, so a caller that banks
    /// secondaries without popping first (the photon-production unit tests do)
    /// still keys them on the source seed rather than on nothing.
    #[inline]
    pub fn add_source_particle(&mut self, particle: Particle, seed: u32) {
        self.walk_configuration = particle.configuration;
        self.stack.push(particle);
        self.seeds.push(seed);
        self.walk_seed = seed;
        self.walk_secondaries = 0;
    }

    /// Bank a secondary particle from a reaction (e.g., from n,2n or n,3n).
    ///
    /// The secondary's collision stream is derived HERE, from the banking
    /// walk's seed and the secondary's ordinal within that walk, so it does not
    /// depend on when the secondary is later popped. The secondary takes
    /// the banking walk's geometry configuration.
    #[inline]
    pub fn bank_secondary(&mut self, mut particle: Particle) {
        particle.configuration = self.walk_configuration;
        let seed = secondary_seed(self.walk_seed, self.walk_secondaries);
        self.walk_secondaries += 1;
        self.stack.push(particle);
        self.seeds.push(seed);
    }

    /// Get the next particle from the bank for transport. Returns `None` if the
    /// bank is empty.
    ///
    /// This BEGINS A NEW WALK: the popped particle's own collision seed becomes
    /// [`walk_seed`](Self::walk_seed) (which the caller re-seeds its PCG from),
    /// and secondaries banked from now on are keyed on it and numbered from 0.
    ///
    /// The seed is read back through [`walk_seed`](Self::walk_seed) rather than
    /// returned alongside the particle: the bank already owns that state (it is
    /// the key `bank_secondary` derives from), and keeping this signature avoids
    /// moving the ~140-byte `Particle` through a tuple at every call site,
    /// including the photon-production ones that do not care about the seed.
    #[inline]
    pub fn pop_particle(&mut self) -> Option<Particle> {
        let particle = self.stack.pop()?;
        self.walk_seed = self
            .seeds
            .pop()
            .expect("bank seed stack must stay parallel to the particle stack");
        self.walk_secondaries = 0;
        self.walk_configuration = particle.configuration;
        Some(particle)
    }

    /// Collision seed of the walk the last [`pop_particle`](Self::pop_particle)
    /// started, i.e. the 32-bit value that particle's PCG must be seeded from.
    /// Before any pop this is the seed the source particle was
    /// added with, or 0 for a bank used without one.
    #[inline]
    pub fn walk_seed(&self) -> u32 {
        self.walk_seed
    }

    /// Check if the bank is empty
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    /// Get the number of particles in the bank
    #[inline]
    pub fn len(&self) -> usize {
        self.stack.len()
    }

    /// The particles banked since the bank held `start` of them, to adjust
    /// in place before any is popped: a reaction's secondaries, given what
    /// the reaction alone knows about them (the transport's nuclear-data
    /// replica ratios, for one).
    #[inline]
    pub fn banked_since_mut(&mut self, start: usize) -> &mut [Particle] {
        let start = start.min(self.stack.len());
        &mut self.stack[start..]
    }

    /// Drop the particles banked since the bank held `start` of them that are
    /// no longer alive (a weight window rouletted them at birth, say), with
    /// their seeds, keeping the rest in order.
    pub fn drop_dead_since(&mut self, start: usize) {
        let start = start.min(self.stack.len());
        let mut kept = start;
        for i in start..self.stack.len() {
            if self.stack[i].alive {
                self.stack.swap(kept, i);
                self.seeds.swap(kept, i);
                kept += 1;
            }
        }
        self.stack.truncate(kept);
        self.seeds.truncate(kept);
    }

    /// Clear all particles from the bank and reset the per-history split,
    /// fission-progeny and lineage counts and the secondary-seed bookkeeping. The run's
    /// weight-window counts are kept.
    pub fn clear(&mut self) {
        self.stack.clear();
        self.seeds.clear();
        self.walk_seed = 0;
        self.walk_secondaries = 0;
        self.walk_configuration = 0;
        self.ww_splits = 0;
        self.ww_budget_used = 0;
        self.ww_cut = 0;
        self.recorded.clear();
        self.fission_progeny = 0;
        self.extra_lineages = 0;
    }

    /// Reserve capacity for additional particles
    pub fn reserve(&mut self, additional: usize) {
        self.stack.reserve(additional);
        self.seeds.reserve(additional);
    }
}

impl Default for ParticleBank {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_lineages_widen_the_drain_ceiling() {
        let mut bank = ParticleBank::new();
        let cap = MAX_PARTICLES_PER_LINEAGE;
        // A lone source: the fixed ceiling, which a runaway chain trips.
        assert!(!bank.past_drain_ceiling(cap));
        assert!(bank.past_drain_ceiling(cap + 1));
        // A shutdown dose history of 10 views x 10,000 decay photons, each
        // making a few secondaries: an ordinary history, not a runaway one.
        bank.record_extra_lineages(100_000);
        assert!(!bank.past_drain_ceiling(100_000 * 4));
        assert!(bank.past_drain_ceiling(100_000 + cap * 100_001 + 1));
        // The count is per history.
        bank.clear();
        assert_eq!(bank.extra_lineages(), 0);
        assert!(bank.past_drain_ceiling(cap + 1));
    }

    #[test]
    fn roulette_kills_give_split_budget_back() {
        let mut bank = ParticleBank::new();
        bank.record_ww_split(9, 0, false);
        bank.record_ww_split(4, 0, false);
        bank.record_ww_roulette(false);
        bank.record_ww_roulette(true);
        bank.record_ww_floor_roulette(false);
        // 13 copies made, 2 particles killed: 11 held. Survivors give nothing back.
        assert_eq!(bank.ww_splits(), 13);
        assert_eq!(bank.ww_budget_used(), 11);
        // Kills past every copy made leave the count at zero, banking no credit.
        for _ in 0..20 {
            bank.record_ww_roulette(false);
        }
        assert_eq!(bank.ww_budget_used(), 0);
        bank.record_ww_split(3, 0, false);
        assert_eq!(bank.ww_budget_used(), 3);
        // Both counts are per history.
        bank.clear();
        assert_eq!((bank.ww_splits(), bank.ww_budget_used()), (0, 0));
    }
}
