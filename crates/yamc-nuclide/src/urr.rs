//! URR (Unresolved Resonance Range) Probability Tables
//!
//! Implements probability table sampling for the unresolved resonance range,
//! as described in the ENDF-6 Formats Manual (BNL-90365-2009 Rev.2, Section 2.3).
//! See also: Levitt, Nucl. Sci. Eng. 49, 450-457, 1972.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::nuclide::FastXSGrid;

/// Derive an independent per-nuclide URR probability-table random in `[0, 1)`
/// from a per-collision base seed and the nuclide's `ZA` identifier
/// (`Z * 1000 + A`).
///
/// In the unresolved resonance range each nuclide's cross section is an
/// independent draw from its own probability table, because different
/// isotopes' resonance structures are statistically uncorrelated. A single
/// shared random across a material's nuclides forces their sampled cross
/// sections to move together, inflating the variance of the macroscopic
/// `Sigma_t` and over-transmitting neutrons through multi-isotope materials.
///
/// There is one base seed
/// per collision (redrawn only when the energy changes, so the band is stable
/// across a flight), decorrelated per nuclide by mixing in `za`. Because the
/// key is the nuclide's intrinsic `ZA`, the flight and the follow-up reaction
/// sample on the *struck* nuclide derive the identical random, keeping the
/// within-collision self-shielding correlation that distance and reaction
/// sampling rely on.
///
/// A mono-isotopic material collapses to a single hashed draw, statistically
/// equivalent to using the base seed directly.
#[inline]
pub fn urr_nuclide_random(base_seed: f64, za: u32) -> f64 {
    // SplitMix64 finalizer over (base entropy XOR za*golden). Bijective, so
    // distinct (base, za) map to distinct outputs; strong avalanche makes
    // adjacent za (e.g. 74182 / 74183 / 74184) decorrelate.
    let mut z = base_seed
        .to_bits()
        .wrapping_add((za as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Top 53 bits -> uniform [0, 1).
    (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Interpolation type for URR probability tables
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UrrInterpolation {
    /// Linear-linear interpolation
    #[default]
    LinLin,
    /// Log-log interpolation (most common for URR)
    LogLog,
}

/// Cross-section set for a single probability table entry
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct UrrXsSet {
    pub total: f64,
    pub elastic: f64,
    pub fission: f64,
    pub n_gamma: f64, // capture
    pub heating: f64,
}

/// URR probability table data for a single temperature
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UrrData {
    /// Interpolation type (lin-lin or log-log)
    pub interp: UrrInterpolation,

    /// The format's inelastic competition flag, ILF: below 0 for no inelastic
    /// scattering, the MT number that has it, or 0 for the smooth balance.
    pub inelastic_flag: i32,

    /// The format's other absorption flag, IOA, which has the same meanings for
    /// absorption other than (n, gamma).
    pub absorption_flag: i32,

    /// If true, table values are relative factors to multiply by smooth XS
    pub multiply_smooth: bool,

    /// Energy grid points where URR tables are defined
    pub energy: Vec<f64>,

    /// Cumulative probability distribution values
    /// Shape: [n_energy, n_cdf]
    /// Stored as `Vec<Vec<f64>>` where outer vec is energy, inner is CDF values
    pub cdf_values: Vec<Vec<f64>>,

    /// Cross-section values corresponding to CDF points
    /// Shape: [n_energy, n_cdf]
    pub xs_values: Vec<Vec<UrrXsSet>>,

    /// The smooth cross sections an absolute table (`multiply_smooth` false)
    /// was evaluated against, set only on a copy whose smooth cross sections
    /// have been perturbed. Each band channel then moves by its smooth
    /// channel's relative change, `band' = band * smooth' / smooth`, which is
    /// what a factor table does by construction, so the two kinds of table
    /// respond to a perturbation alike. `None` reads the table as stored.
    #[serde(skip)]
    pub nominal_smooth: Option<Arc<FastXSGrid>>,
}

/// One nuclide's cross sections at one energy by channel, in barns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UrrPartials {
    pub elastic: f64,
    /// Neutron-emitting non-elastic scattering.
    pub inelastic: f64,
    /// Disappearance: absorption less fission.
    pub capture: f64,
    pub fission: f64,
}

impl UrrPartials {
    pub fn total(&self) -> f64 {
        self.elastic + self.inelastic + self.capture + self.fission
    }
}

/// One nuclide's probability-table band at one energy, beside the smooth
/// cross sections it was drawn against, all microscopic, in barns.
///
/// The band has four channels, each scaling one of the transport lookup's
/// smooth partials: elastic (MT 2), the neutron-emitting non-elastic
/// channels, disappearance (absorption less fission) and fission. The
/// non-elastic channel is the smooth value itself when the table carries
/// it, and absent from the band otherwise.
#[derive(Debug, Clone, Copy)]
pub struct UrrBand {
    /// Smooth total, `elastic + inelastic + capture + fission`.
    pub smooth_total: f64,
    pub smooth_elastic: f64,
    /// Smooth neutron-emitting non-elastic scattering.
    pub smooth_inelastic: f64,
    /// Smooth disappearance: absorption less fission.
    pub smooth_capture: f64,
    pub smooth_fission: f64,
    /// Whether the band carries the non-elastic channel.
    pub inelastic_in_table: bool,
    /// The band's total, `elastic + inelastic + capture + fission`.
    pub total: f64,
    pub elastic: f64,
    pub capture: f64,
    pub fission: f64,
}

impl UrrBand {
    /// The band's non-elastic scattering: the smooth value where the table
    /// carries it, else none.
    pub fn inelastic(&self) -> f64 {
        if self.inelastic_in_table {
            self.smooth_inelastic
        } else {
            0.0
        }
    }
}

impl UrrData {
    /// Create empty URR data
    pub fn new() -> Self {
        Self {
            interp: UrrInterpolation::LinLin,
            inelastic_flag: -1,
            absorption_flag: 0,
            multiply_smooth: false,
            energy: Vec::new(),
            cdf_values: Vec::new(),
            xs_values: Vec::new(),
            nominal_smooth: None,
        }
    }

    /// How far each smooth channel (elastic, disappearance, fission) at `e`
    /// has moved from [`Self::nominal_smooth`], as `now / nominal`: all ones
    /// without a nominal, and one for a channel that is nominally zero.
    fn absolute_scale(&self, e: f64, smooth: &UrrPartials) -> [f64; 3] {
        let Some(nominal) = &self.nominal_smooth else {
            return [1.0; 3];
        };
        let (_, nominal_capture, _, nominal_fission) = nominal.lookup(e);
        let (i, f) = nominal.lookup_grid_index(e);
        let nominal_elastic = nominal
            .elastic_idx
            .map(|k| nominal.scatter_xs_interp(i, f, k))
            .unwrap_or(0.0);
        let ratio = |now: f64, was: f64| if was > 0.0 { now / was } else { 1.0 };
        [
            ratio(smooth.elastic, nominal_elastic),
            ratio(smooth.capture, nominal_capture),
            ratio(smooth.fission, nominal_fission),
        ]
    }

    /// Whether inelastic scattering is open among the tables. Its cross section
    /// is then the smooth one, whichever way the flag says to find it.
    pub fn has_inelastic(&self) -> bool {
        self.inelastic_flag >= 0
    }

    /// Check if energy is within URR bounds
    #[inline]
    pub fn energy_in_bounds(&self, e: f64) -> bool {
        if self.energy.is_empty() {
            return false;
        }
        e > self.energy[0] && e < *self.energy.last().unwrap()
    }

    /// Largest `elastic + n_gamma + fission` value across the
    /// probability-table CDF at the bracketing energy grid points
    /// around `energy`. Used to construct Woodcock majorants -- the
    /// returned value is the worst-case URR-sampled per-nuclide
    /// microscopic Σ_t (or factor, if `multiply_smooth` is true)
    /// for this nuclide at this energy. Iterating both bracketing
    /// energy points is intentional and slightly over-bounds the
    /// interpolated max -- safe for a majorant.
    ///
    /// Returns 0 if `energy` is outside the URR range or the table
    /// is empty.
    pub fn max_total_in_table(&self, energy: f64) -> f64 {
        if self.energy.is_empty() || !self.energy_in_bounds(energy) {
            return 0.0;
        }
        let i_energy = self.find_energy_index(energy);
        let i_next = (i_energy + 1).min(self.energy.len() - 1);
        let mut max_total = 0.0_f64;
        for i_e in [i_energy, i_next] {
            for xs_set in &self.xs_values[i_e] {
                // Per `sample()`, the URR total is recomputed from
                // partials, not read from the `.total` field. We
                // mirror that: max of `elastic + n_gamma + fission`,
                // each clamped non-negative. Inelastic is added by
                // the caller from smooth XS (it's not modified by
                // URR).
                let t = xs_set.elastic.max(0.0) + xs_set.n_gamma.max(0.0) + xs_set.fission.max(0.0);
                if t > max_total {
                    max_total = t;
                }
            }
        }
        max_total
    }

    /// The tabulated energy at or below `e`, the first one if none is.
    fn find_energy_index(&self, e: f64) -> usize {
        self.energy
            .partition_point(|&tabulated| tabulated <= e)
            .saturating_sub(1)
    }

    /// Find the probability-table band for a random number at a given
    /// incident-energy index.
    ///
    /// `cdf[k]` is the cumulative probability up to and including band `k`, so the
    /// band containing `r` is the FIRST entry strictly greater than `r`:
    /// `r < cdf[0]` selects band 0, and `r` in `[cdf[k-1], cdf[k])` selects band
    /// `k`: a plain upper bound, with no `+1` band offset.
    fn find_cdf_index(&self, i_energy: usize, r: f64) -> usize {
        let cdf = &self.cdf_values[i_energy];
        cdf.partition_point(|&sum| sum <= r).min(cdf.len() - 1)
    }

    /// The cross sections at `energy` in the band that the random number `r`
    /// falls in, `smooth` being those there without a table. `smooth` itself
    /// outside the energies of the tables.
    ///
    /// The band is picked at the energies either side by the same `r`, and each
    /// channel interpolated between them by the table's own law (the UNR block
    /// of the ACE format, LA-UR-19-29016, section 4.3.18). The table holds
    /// either factors on the smooth cross sections or cross sections. Its total
    /// is not used, so the channels always sum to the total.
    pub fn sample(&self, energy: f64, r: f64, smooth: UrrPartials) -> UrrPartials {
        if !self.energy_in_bounds(energy) {
            return smooth;
        }
        let i = self.find_energy_index(energy);
        let (low, high) = (self.energy[i], self.energy[i + 1]);
        let below = &self.xs_values[i][self.find_cdf_index(i, r)];
        let above = &self.xs_values[i + 1][self.find_cdf_index(i + 1, r)];
        let log = self.interp == UrrInterpolation::LogLog;
        let fraction = if log {
            (energy / low).ln() / (high / low).ln()
        } else {
            (energy - low) / (high - low)
        };
        let between = |below: f64, above: f64| {
            if log && below > 0.0 && above > 0.0 {
                return ((1.0 - fraction) * below.ln() + fraction * above.ln()).exp();
            }
            // Some tables (Cd106 is one) have negative values in their extreme
            // bands.
            ((1.0 - fraction) * below + fraction * above).max(0.0)
        };

        let [elastic, capture, fission] = if self.multiply_smooth {
            [smooth.elastic, smooth.capture, smooth.fission]
        } else {
            // A perturbed copy moves each band by its smooth channel's change.
            self.absolute_scale(energy, &smooth)
        };
        UrrPartials {
            elastic: between(below.elastic, above.elastic) * elastic,
            inelastic: if self.has_inelastic() {
                smooth.inelastic
            } else {
                0.0
            },
            capture: between(below.n_gamma, above.n_gamma) * capture,
            fission: between(below.fission, above.fission) * fission,
        }
    }
}

impl Default for UrrData {
    fn default() -> Self {
        Self::new()
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// `urr_nuclide_random` must be a deterministic function of (base, za) in
    /// `[0, 1)`, and produce statistically independent streams for the distinct
    /// ZAs of a real multi-isotope material. Correlated per-nuclide
    /// draws are exactly what this decorrelation prevents.
    #[test]
    fn test_urr_nuclide_random_decorrelated_and_deterministic() {
        // Natural W isotopes.
        let zas: [u32; 5] = [74180, 74182, 74183, 74184, 74186];

        // Deterministic + in range.
        let base = 0.123_456_789;
        for &za in &zas {
            let a = urr_nuclide_random(base, za);
            let b = urr_nuclide_random(base, za);
            assert_eq!(a, b, "must be deterministic in (base, za)");
            assert!((0.0..1.0).contains(&a), "must be a uniform in [0,1): {a}");
        }
        // Distinct za -> distinct band random for the same base.
        for i in 0..zas.len() {
            for j in (i + 1)..zas.len() {
                assert_ne!(
                    urr_nuclide_random(base, zas[i]),
                    urr_nuclide_random(base, zas[j]),
                    "distinct ZAs must not collide onto the same random"
                );
            }
        }

        // Pairwise correlation ~0 over many base seeds, and each marginal ~U(0,1).
        let m = 200_000usize;
        let n = zas.len();
        let mut sum = vec![0.0f64; n];
        let mut sumsq = vec![0.0f64; n];
        let mut cross = vec![vec![0.0f64; n]; n];
        // simple SplitMix64 base-seed generator (Math.random-free, deterministic)
        let mut s: u64 = 0x1234_5678_9abc_def0;
        let mut next_base = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
        };
        for _ in 0..m {
            let base = next_base();
            let r: Vec<f64> = zas.iter().map(|&za| urr_nuclide_random(base, za)).collect();
            for i in 0..n {
                sum[i] += r[i];
                sumsq[i] += r[i] * r[i];
                for j in 0..n {
                    cross[i][j] += r[i] * r[j];
                }
            }
        }
        let mf = m as f64;
        for i in 0..n {
            let mi = sum[i] / mf;
            let vi = sumsq[i] / mf - mi * mi;
            assert!((mi - 0.5).abs() < 0.01, "marginal mean off: {mi}");
            assert!((vi - 1.0 / 12.0).abs() < 0.005, "marginal var off: {vi}");
            for j in (i + 1)..n {
                let mj = sum[j] / mf;
                let vj = sumsq[j] / mf - mj * mj;
                let corr = (cross[i][j] / mf - mi * mj) / (vi.sqrt() * vj.sqrt());
                assert!(
                    corr.abs() < 0.02,
                    "ZAs {} and {} correlated: corr={corr}",
                    zas[i],
                    zas[j]
                );
            }
        }
    }

    #[test]
    fn test_energy_in_bounds() {
        let mut urr = UrrData::new();
        urr.energy = vec![1000.0, 5000.0, 10000.0];

        assert!(!urr.energy_in_bounds(500.0)); // Below range
        assert!(urr.energy_in_bounds(2000.0)); // In range
        assert!(urr.energy_in_bounds(7000.0)); // In range
        assert!(!urr.energy_in_bounds(10000.0)); // At upper bound (exclusive)
        assert!(!urr.energy_in_bounds(15000.0)); // Above range
    }

    #[test]
    fn test_find_energy_index() {
        let mut urr = UrrData::new();
        urr.energy = vec![1000.0, 5000.0, 10000.0, 20000.0];

        assert_eq!(urr.find_energy_index(500.0), 0);
        assert_eq!(urr.find_energy_index(1000.0), 0);
        assert_eq!(urr.find_energy_index(3000.0), 0);
        assert_eq!(urr.find_energy_index(5000.0), 1);
        assert_eq!(urr.find_energy_index(7000.0), 1);
        assert_eq!(urr.find_energy_index(15000.0), 2);
    }

    /// Regression test: `find_cdf_index` must return the band that
    /// CONTAINS `r` -- i.e. `r ∈ [cdf[i-1], cdf[i])` selects band `i`.
    /// An off-by-one (returning band `i + 1`) systematically biases the
    /// URR sample to higher cross sections, inflating reaction rates by
    /// ~10–20% on isotopes with URR tables (Fe55, Fe58 in ENDF/B-VIII.1).
    #[test]
    fn test_find_cdf_index_returns_the_band_containing_r() {
        let mut urr = UrrData::new();
        urr.energy = vec![1.0e5];
        urr.cdf_values = vec![vec![0.10, 0.30, 0.60, 1.00]];
        urr.xs_values = vec![vec![
            UrrXsSet {
                total: 0.0,
                elastic: 0.0,
                fission: 0.0,
                n_gamma: 0.0,
                heating: 0.0,
            };
            4
        ]];

        // r before any cdf entry → band 0
        assert_eq!(urr.find_cdf_index(0, 0.05), 0);
        // r at lower edge of band 0 → band 0
        assert_eq!(urr.find_cdf_index(0, 0.0), 0);
        // r ∈ [0.10, 0.30) → band 1
        assert_eq!(urr.find_cdf_index(0, 0.10), 1);
        assert_eq!(urr.find_cdf_index(0, 0.20), 1);
        // r ∈ [0.30, 0.60) → band 2
        assert_eq!(urr.find_cdf_index(0, 0.30), 2);
        assert_eq!(urr.find_cdf_index(0, 0.45), 2);
        // r ∈ [0.60, 1.00) → band 3
        assert_eq!(urr.find_cdf_index(0, 0.60), 3);
        assert_eq!(urr.find_cdf_index(0, 0.99), 3);
        // r at/above the last cdf clamp to last band (defensive -- r should be < 1).
        assert_eq!(urr.find_cdf_index(0, 1.0), 3);
    }

    /// Regression test: probability-table sampling must preserve the
    /// table's mean cross-section. An off-by-one in the band lookup
    /// biases the empirical mean upward by ~20–30% on representative URR tables;
    /// here we use a contrived 4-band table whose CDF-weighted means are
    /// exactly known and check the stratified sample reproduces them.
    #[test]
    fn test_find_cdf_index_preserves_table_mean() {
        let mut urr = UrrData::new();
        urr.energy = vec![1.0e5];
        urr.cdf_values = vec![vec![0.25, 0.50, 0.75, 1.00]]; // four equal-prob bands
        urr.xs_values = vec![vec![
            UrrXsSet {
                total: 1.0,
                elastic: 0.5,
                fission: 0.0,
                n_gamma: 0.1,
                heating: 0.0,
            },
            UrrXsSet {
                total: 2.0,
                elastic: 1.0,
                fission: 0.0,
                n_gamma: 0.2,
                heating: 0.0,
            },
            UrrXsSet {
                total: 3.0,
                elastic: 1.5,
                fission: 0.0,
                n_gamma: 0.3,
                heating: 0.0,
            },
            UrrXsSet {
                total: 4.0,
                elastic: 2.0,
                fission: 0.0,
                n_gamma: 0.4,
                heating: 0.0,
            },
        ]];

        // Stratified sample: one r in each band's interior.
        let rs = [0.125, 0.375, 0.625, 0.875];
        let mean_total: f64 = rs
            .iter()
            .map(|&r| urr.xs_values[0][urr.find_cdf_index(0, r)].total)
            .sum::<f64>()
            / 4.0;
        let mean_elastic: f64 = rs
            .iter()
            .map(|&r| urr.xs_values[0][urr.find_cdf_index(0, r)].elastic)
            .sum::<f64>()
            / 4.0;
        let mean_capture: f64 = rs
            .iter()
            .map(|&r| urr.xs_values[0][urr.find_cdf_index(0, r)].n_gamma)
            .sum::<f64>()
            / 4.0;

        // Expected = simple arithmetic mean of band values for equal-prob bands.
        assert!(
            (mean_total - 2.5).abs() < 1e-12,
            "URR total bias: got {mean_total}, expected 2.5"
        );
        assert!(
            (mean_elastic - 1.25).abs() < 1e-12,
            "URR elastic bias: got {mean_elastic}, expected 1.25"
        );
        assert!(
            (mean_capture - 0.25).abs() < 1e-12,
            "URR capture bias: got {mean_capture}, expected 0.25"
        );
    }

    /// Two energies, two bands each, every channel different.
    fn table(interp: UrrInterpolation, multiply_smooth: bool, inelastic_flag: i32) -> UrrData {
        let set = |elastic, n_gamma, fission| UrrXsSet {
            // Never read: the channels make the total.
            total: f64::NAN,
            elastic,
            fission,
            n_gamma,
            heating: 0.0,
        };
        UrrData {
            interp,
            inelastic_flag,
            multiply_smooth,
            energy: vec![1.0e3, 4.0e3],
            cdf_values: vec![vec![0.5, 1.0], vec![0.25, 1.0]],
            xs_values: vec![
                vec![set(1.0, 2.0, -3.0), set(4.0, 0.0, 9.0)],
                vec![set(7.0, 7.0, 7.0), set(16.0, 8.0, 1.0)],
            ],
            ..UrrData::new()
        }
    }

    const SMOOTH: UrrPartials = UrrPartials {
        elastic: 10.0,
        inelastic: 0.5,
        capture: 2.0,
        fission: 3.0,
    };

    /// The same random number is in the first band below and the second above.
    /// 2 keV is a third of the way linearly and half way in the logarithm.
    #[test]
    fn a_band_is_interpolated_by_the_tables_own_law() {
        let close = |got: UrrPartials, elastic: f64, capture: f64, fission: f64| {
            for (got, want) in [
                (got.elastic, elastic),
                (got.capture, capture),
                (got.fission, fission),
            ] {
                assert!((got - want).abs() < 1e-12, "{got} against {want}");
            }
        };
        let linear = table(UrrInterpolation::LinLin, false, -1);
        // Fission is -3 below and 1 above, so negative at 2 keV: no fission.
        close(linear.sample(2.0e3, 0.3, SMOOTH), 6.0, 4.0, 0.0);
        let log = table(UrrInterpolation::LogLog, false, -1);
        // Geometric means, and linear for fission, which is negative below.
        close(log.sample(2.0e3, 0.3, SMOOTH), 4.0, 4.0, 0.0);
        // The upper band of each: linear where one end is zero.
        close(log.sample(2.0e3, 0.8, SMOOTH), 8.0, 4.0, 3.0);
        let factors = table(UrrInterpolation::LogLog, true, -1);
        close(factors.sample(2.0e3, 0.8, SMOOTH), 80.0, 8.0, 9.0);
    }

    #[test]
    fn inelastic_scattering_is_smooth_unless_the_flag_rules_it_out() {
        for (flag, inelastic) in [(-1, 0.0), (0, 0.5), (4, 0.5), (51, 0.5)] {
            let urr = table(UrrInterpolation::LinLin, true, flag);
            let got = urr.sample(2.0e3, 0.3, SMOOTH);
            assert_eq!(got.inelastic, inelastic, "flag {flag}");
            let channels = got.elastic + got.inelastic + got.capture + got.fission;
            assert_eq!(got.total(), channels);
        }
    }

    #[test]
    fn the_smooth_cross_sections_stand_outside_the_tables() {
        let urr = table(UrrInterpolation::LinLin, true, -1);
        for energy in [1.0, 1.0e3, 4.0e3, 1.0e6] {
            assert_eq!(urr.sample(energy, 0.3, SMOOTH), SMOOTH);
        }
        assert_eq!(UrrData::new().sample(2.0e3, 0.3, SMOOTH), SMOOTH);
    }
}
