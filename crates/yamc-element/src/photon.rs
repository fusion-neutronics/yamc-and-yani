// Photon interaction data structures and global element cache

use once_cell::sync::Lazy;
use rand::RngExt;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use yamc_nuclide::reaction_product::Tabulated1D;

use crate::compton::ComptonElectrons;
use crate::relaxation::{Emitted, Transitions};

// ============================================================================
// SUBSHELL DESIGNATORS
// ============================================================================

/// Subshell designator strings.
/// Index 0 is "K", index 1 is "L1", etc. Used for mapping file designators
/// to 1-based subshell indices.
pub const SUBSHELLS: &[&str] = &[
    "K", "L1", "L2", "L3", "M1", "M2", "M3", "M4", "M5", "N1", "N2", "N3", "N4", "N5", "N6", "N7",
    "O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "O9", "P1", "P2", "P3", "P4", "P5", "P6", "P7",
    "P8", "P9", "P10", "P11", "Q1", "Q2", "Q3",
];

// ============================================================================
// MICRO CROSS SECTION CACHE (per-element, per-particle scratch)
// ============================================================================

/// Cached microscopic cross sections for a single element at a given energy.
/// Used during transport to avoid repeated interpolation.
#[derive(Debug, Clone, Copy)]
pub struct ElementMicroXS {
    pub total: f64,
    pub coherent: f64,
    pub incoherent: f64,
    pub photoelectric: f64,
    pub pair_production: f64,
    pub heating: f64,
    pub last_energy: f64,
    pub index_grid: usize,
    pub interp_factor: f64,
}

/// Mean fraction of the incident photon energy transferred to the
/// Compton electron: sigma_tr / sigma_KN with the standard closed forms
/// (Attix, "Introduction to Radiological Physics", ch. 7; Hubbell 1977).
///
/// The closed forms subtract terms of order `1/alpha^2` and `1/alpha^3`, so
/// below a few keV they lose every digit to cancellation (negative at 5 eV,
/// above 1 at 1 eV). Below `alpha = 0.05` (25.5 keV) the Taylor series of the
/// same ratio is used instead: through `alpha^16` it is exact to rounding
/// there, where the closed forms still carry a few parts in 1e12, and 3e-10
/// at 5 keV. Verified against the exact ratio, evaluated at 30 digits, from
/// 1 eV to 14 MeV.
///
/// `alpha` = E / (m_e c^2).
pub(crate) fn compton_energy_transfer_fraction(alpha: f64) -> f64 {
    if alpha <= 0.0 {
        return 0.0;
    }
    let a = alpha;
    if a < 5e-2 {
        // sigma_tr / sigma_KN expanded about alpha = 0, through alpha^16.
        const SERIES: [f64; 16] = [
            1.0,
            -11.0 / 5.0,
            51.0 / 10.0,
            -3931.0 / 350.0,
            327.0 / 14.0,
            -163003.0 / 3500.0,
            317431.0 / 3500.0,
            -708934627.0 / 4042500.0,
            2754861551.0 / 8085000.0,
            -10656823921.0 / 15925000.0,
            698438773133.0 / 525525000.0,
            -32632293557561.0 / 12262250000.0,
            196841926715419.0 / 36786750000.0,
            -101007390366440867.0 / 9380621250000.0,
            81204735144925583.0 / 3752248500000.0,
            -1985962270743595015241.0 / 45746162962500000.0,
        ];
        return a * SERIES.iter().rev().fold(0.0, |acc, c| acc * a + c);
    }
    let one_2a = 1.0 + 2.0 * a;
    let l = (2.0 * a).ln_1p();
    let sigma_kn = (1.0 + a) / (a * a) * (2.0 * (1.0 + a) / one_2a - l / a) + l / (2.0 * a)
        - (1.0 + 3.0 * a) / (one_2a * one_2a);
    let sigma_tr = 2.0 * (1.0 + a) * (1.0 + a) / (a * a * one_2a)
        - (1.0 + 3.0 * a) / (one_2a * one_2a)
        - (1.0 + a) * (2.0 * a * a - 2.0 * a - 1.0) / (a * a * one_2a * one_2a)
        - 4.0 * a * a / (3.0 * one_2a * one_2a * one_2a)
        - ((1.0 + a) / (a * a * a) - 1.0 / (2.0 * a) + 1.0 / (2.0 * a * a * a)) * l;
    if sigma_kn > 1e-30 {
        sigma_tr / sigma_kn
    } else {
        0.0
    }
}

/// The mean fraction of the photon energy a Compton scatter transfers to the
/// electron, at each point of the ln(E) grid `ln_energy`, for the
/// distribution [`PhotonInteraction::compton_angle`] samples, without Doppler
/// broadening: Klein-Nishina times the incoherent scattering function
/// `form_factor` `S(x, Z)`,
///
/// ```text
/// f(E) = ∫ (dσ_KN/dμ) S(x) (1 - E'/E) dμ / ∫ (dσ_KN/dμ) S(x) dμ
/// ```
///
/// with `x = (m_e c^2 / hc) α sqrt((1 - μ)/2)`. Integrated in
/// `u = sqrt((1 - μ)/2)`, in which `x` is linear, by three-point Gauss-Legendre
/// on segments geometric from `u = 1e-7` to 1, which resolves the rise of `S`
/// at small momentum transfer at any energy. Where `S` is zero everywhere the
/// free-electron fraction is returned.
pub fn bound_compton_transfer_fractions(ln_energy: &[f64], form_factor: &Tabulated1D) -> Vec<f64> {
    const SEGMENTS: usize = 120;
    const U_MIN: f64 = 1e-7;
    let nodes = [-(0.6_f64).sqrt(), 0.0, (0.6_f64).sqrt()];
    let weights = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];
    let mut edges = Vec::with_capacity(SEGMENTS + 2);
    edges.push(0.0);
    for k in 0..=SEGMENTS {
        edges.push(U_MIN * (1.0 / U_MIN).powf(k as f64 / SEGMENTS as f64));
    }
    ln_energy
        .iter()
        .map(|&ln_e| {
            let alpha = ln_e.exp() / MASS_ELECTRON_EV;
            let x_max = MASS_ELECTRON_EV / PLANCK_C * alpha;
            let (mut transferred, mut total) = (0.0, 0.0);
            for w in edges.windows(2) {
                let (lo, hi) = (w[0], w[1]);
                let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
                for (t, g) in nodes.iter().zip(weights) {
                    let u = mid + half * t;
                    let mu = 1.0 - 2.0 * u * u;
                    let rho = 1.0 / (1.0 + alpha * (1.0 - mu));
                    // dσ_KN/dμ up to a constant, times dμ/du = 4u.
                    let kn = rho * rho * (rho + 1.0 / rho - (1.0 - mu * mu)) * 4.0 * u;
                    let weight = g * half * kn * form_factor.evaluate(x_max * u).max(0.0);
                    total += weight;
                    transferred += weight * (1.0 - rho);
                }
            }
            if total > 0.0 {
                transferred / total
            } else {
                compton_energy_transfer_fraction(alpha)
            }
        })
        .collect()
}

/// Expected radiative (fluorescence) photon energy emitted per initial vacancy
/// in each subshell, in eV, index-aligned with `shells`.
///
/// This is the expected value (by linearity of expectation over the branching
/// relaxation cascade) of the fluorescence photon energy that
/// [`PhotonInteraction::atomic_relaxation`] banks and transports for a vacancy
/// in shell `s`. It deliberately mirrors that function's behaviour EXACTLY so
/// the deterministic photon-KERMA coefficient equals the expected value of the
/// analog per-collision deposit:
/// - a radiative transition contributes its photon `energy` this step, plus the
///   cascade of the vacancy the electron that filled it leaves;
/// - a non-radiative (Auger) transition contributes no photon this step, plus
///   the cascades of the two vacancies it opens;
/// - a shell with no transitions emits its full `binding_energy` as a
///   fluorescence photon.
///
/// Transitions point to less-bound shells (a DAG), so the memoized recursion
/// terminates; a `visiting` guard keeps it safe against malformed data.
///
/// The caller must pass only shells for an element that actually has
/// atomic-relaxation data; when it does not, `atomic_relaxation` banks nothing
/// and the coefficient correction must be zero (handled at the call site).
pub(crate) fn compute_subshell_radiative_energy(shells: &[ElectronSubshell]) -> Vec<f64> {
    fn radiative_energy(
        s: usize,
        shells: &[ElectronSubshell],
        memo: &mut [Option<f64>],
        visiting: &mut [bool],
    ) -> f64 {
        if let Some(v) = memo[s] {
            return v;
        }
        if visiting[s] {
            // Cyclic transition data (should not happen): stop recursing.
            return 0.0;
        }
        visiting[s] = true;

        let shell = &shells[s];
        let value = if shell.transitions.list().is_empty() {
            shell.binding_energy
        } else {
            let mut expected = 0.0;
            for t in shell.transitions.list() {
                let (photon, second) = match t.emits {
                    Emitted::Photon => (t.energy, None),
                    Emitted::Electron(from) => (0.0, from),
                };
                let mut step = photon;
                for opened in t.from.into_iter().chain(second) {
                    step += radiative_energy(opened as usize, shells, memo, visiting);
                }
                expected += t.probability * step;
            }
            expected
        };

        visiting[s] = false;
        memo[s] = Some(value);
        value
    }

    let n = shells.len();
    let mut memo = vec![None; n];
    let mut visiting = vec![false; n];
    (0..n)
        .map(|s| radiative_energy(s, shells, &mut memo, &mut visiting))
        .collect()
}

impl Default for ElementMicroXS {
    fn default() -> Self {
        Self {
            total: 0.0,
            coherent: 0.0,
            incoherent: 0.0,
            photoelectric: 0.0,
            pair_production: 0.0,
            heating: 0.0,
            last_energy: 0.0,
            index_grid: 0,
            interp_factor: 0.0,
        }
    }
}

/// Narrows the binary search of a sorted ln(E) grid to a few points: the
/// grid's span is cut into [`LnGridIndex::BINS`] equal bins, and each bin
/// records which grid points fall in it, so a value's place in the grid is
/// searched for among its own bin's points only. A photon library grid holds
/// thousands of points, and the full search took a dozen dependent loads per
/// element per lookup.
///
/// The bin of a value is a non-decreasing function of it, the same one for
/// the grid points and the values looked up, so every point in a lower bin is
/// below the value and every point in a higher one above it: the answer is
/// exactly the full search's.
#[derive(Debug, Clone, Default)]
pub struct LnGridIndex {
    lo: f64,
    inv_width: f64,
    /// `starts[b]` is the number of grid points in the bins below `b`, with
    /// `BINS + 1` entries (the last is the grid's length). Empty when the
    /// grid has fewer than two distinct points: the full search is used.
    starts: Vec<u32>,
}

impl LnGridIndex {
    /// Bins across the grid's span: about one point per bin on a photon grid.
    pub const BINS: usize = 4096;

    /// The index of `grid`, which must be sorted ascending.
    pub fn new(grid: &[f64]) -> Self {
        let (Some(&lo), Some(&hi)) = (grid.first(), grid.last()) else {
            return Self::default();
        };
        if lo.partial_cmp(&hi) != Some(std::cmp::Ordering::Less) || grid.len() >= u32::MAX as usize
        {
            return Self::default();
        }
        let mut index = Self {
            lo,
            inv_width: Self::BINS as f64 / (hi - lo),
            starts: Vec::new(),
        };
        let mut counts = vec![0_u32; Self::BINS];
        for &e in grid {
            counts[index.bin(e)] += 1;
        }
        let mut starts = Vec::with_capacity(Self::BINS + 1);
        let mut below = 0;
        for count in counts {
            starts.push(below);
            below += count;
        }
        starts.push(below);
        index.starts = starts;
        index
    }

    /// The bin of `x`: non-decreasing in `x`; NaN and values below the grid
    /// in bin 0, values above it in the last bin.
    #[inline]
    fn bin(&self, x: f64) -> usize {
        (((x - self.lo) * self.inv_width) as usize).min(Self::BINS - 1)
    }

    /// `grid.partition_point(|&e| e <= x)`, the number of grid points at or
    /// below `x`, for the grid this index was built from (the full search
    /// when it was not, as far as the length tells).
    #[inline]
    pub fn partition_point(&self, grid: &[f64], x: f64) -> usize {
        if self.starts.last().map(|&n| n as usize) != Some(grid.len()) {
            return grid.partition_point(|&e| e <= x);
        }
        let b = self.bin(x);
        let (start, end) = (self.starts[b] as usize, self.starts[b + 1] as usize);
        start + grid[start..end].partition_point(|&e| e <= x)
    }
}

// ============================================================================
// ELECTRON SUBSHELL DATA
// ============================================================================

/// Data for a single electron subshell of an element.
/// Contains binding energy, cross sections, and transition data.
#[derive(Debug, Clone)]
pub struct ElectronSubshell {
    /// SUBSHELL designator index (1-based: 1 = "K", 2 = "L1", ...).
    pub index_subshell: i32,
    /// Binding energy in eV.
    pub binding_energy: f64,
    /// Number of electrons in this subshell.
    pub num_electrons: f64,
    /// Index in the energy grid where the subshell XS becomes nonzero.
    pub threshold: usize,
    /// ln(sigma) values from the threshold index onwards.
    /// Length = energy.len() - threshold.
    pub cross_section: Vec<f64>,
    /// The ways a vacancy in this subshell is filled.
    pub transitions: Transitions,
}

/// The photoelectric cross sections of an element's shells, laid out for looking
/// them all up at one energy.
#[derive(Debug, Clone, Default)]
pub struct ShellCrossSections {
    /// The energy grid point each shell opens at.
    opens_at: Vec<u32>,
    /// ln(sigma) of each shell at each point of the energy grid, by point and then
    /// by shell. Only what is at or above a shell's opening is read.
    ln_xs: Vec<f64>,
}

impl ShellCrossSections {
    /// Those of `shells`, over an energy grid of `n_energy` points.
    pub fn new(shells: &[ElectronSubshell], n_energy: usize) -> Self {
        let mut ln_xs = vec![crate::photon_log::LOG_ZERO; shells.len() * n_energy];
        for (i, shell) in shells.iter().enumerate() {
            let rows = ln_xs.chunks_mut(shells.len()).skip(shell.threshold);
            for (row, &value) in rows.zip(&shell.cross_section) {
                row[i] = value;
            }
        }
        ShellCrossSections {
            opens_at: shells.iter().map(|shell| shell.threshold as u32).collect(),
            ln_xs,
        }
    }

    /// Each open shell and its cross section in barns, at the part `across` of the
    /// way from point `i` of the energy grid to the next. A shell that opens at the
    /// next point is closed until there.
    #[inline]
    pub fn open_at(&self, i: usize, across: f64) -> impl Iterator<Item = (usize, f64)> + '_ {
        let open = self.ln_open_at(i, across);
        open.map(|(shell, ln_xs)| (shell, crate::fast_exp::exp(ln_xs)))
    }

    /// [`Self::open_at`], with the logarithms of the cross sections.
    #[inline]
    fn ln_open_at(&self, i: usize, across: f64) -> impl Iterator<Item = (usize, f64)> + '_ {
        let n = self.opens_at.len();
        let low = &self.ln_xs[i * n..][..n];
        let high = &self.ln_xs[(i + 1) * n..][..n];
        let open = self.opens_at.iter().map(move |&point| point as usize <= i);
        let shells = open.zip(low.iter().zip(high)).enumerate();
        shells
            .filter(|(_, (is_open, _))| *is_open)
            .map(move |(shell, (_, (low, high)))| (shell, low + across * (high - low)))
    }
}

// ============================================================================
// PHOTON INTERACTION (main element data)
// ============================================================================

/// Complete photon interaction data for a single element.
///
/// All cross sections and the energy grid are stored in log form:
/// - `energy[i] = ln(E_i)`
/// - `xs[i] = ln(sigma_i)` if sigma > exp(-499), else -900.0
#[derive(Debug, Clone)]
pub struct PhotonInteraction {
    /// Element name (e.g., "Fe").
    pub name: String,
    /// Index in the global ELEMENTS vector.
    pub index: usize,
    /// Atomic number Z.
    pub atomic_number: u32,

    // ------------------------------------------------------------------
    // Energy grid stored as ln(E) in eV
    // ------------------------------------------------------------------
    pub energy: Vec<f64>,
    /// The lookup into `energy` (see [`LnGridIndex`]); rebuild it with
    /// [`LnGridIndex::new`] if `energy` changes.
    pub energy_index: LnGridIndex,

    // ------------------------------------------------------------------
    // Cross sections stored as ln(sigma) in barns
    // Values below exp(-499) are stored as -900.0
    // ------------------------------------------------------------------
    pub coherent_xs: Vec<f64>,
    pub incoherent_xs: Vec<f64>,
    pub photoelectric_total_xs: Vec<f64>,
    pub pair_production_total_xs: Vec<f64>,
    pub pair_production_nuclear_xs: Vec<f64>,
    pub pair_production_electron_xs: Vec<f64>,

    // ------------------------------------------------------------------
    // Form factors (Tabulated1D from reaction_product)
    // ------------------------------------------------------------------
    /// Integrated coherent scattering form factor F(x, Z).
    pub coherent_int_form_factor: Tabulated1D,
    /// Per point of `coherent_int_form_factor`, the integrals from 0 of
    /// t dF and t^2 dF (t = x^2), built on first use by
    /// [`Self::rayleigh_density`].
    pub coherent_moments: std::sync::OnceLock<Vec<[f64; 2]>>,
    /// Incoherent scattering factor S(x, Z).
    pub incoherent_form_factor: Tabulated1D,

    /// The electrons a Compton scatter can hit, by subshell and momentum. Empty
    /// without Compton profiles.
    pub compton: ComptonElectrons,

    // ------------------------------------------------------------------
    // Subshell data
    // ------------------------------------------------------------------
    /// Electron subshell data (photoelectric subshells with XS and transitions).
    pub shells: Vec<ElectronSubshell>,

    /// The photoelectric cross section of each of `shells`.
    pub shell_cross_sections: ShellCrossSections,

    /// Expected radiative (fluorescence) photon energy emitted per initial
    /// vacancy in each subshell, in eV, index-aligned with `shells`. This is the expected value (over the atomic
    /// relaxation cascade) of the fluorescence photon energy that
    /// [`PhotonInteraction::atomic_relaxation`] banks and transports as separate
    /// photons. Subtracting `sum_s sigma_PE_s(E) * subshell_radiative_energy[s]`
    /// from the full-energy photoelectric heating term yields the energy actually
    /// transferred to local charged particles (photoelectron + Auger), matching
    /// the NIST mu_tr convention and avoiding a double-count of the
    /// separately-transported fluorescence energy. Empty (or all-zero) when the
    /// element has no atomic-relaxation data. See
    /// `compute_subshell_radiative_energy`.
    pub subshell_radiative_energy: Vec<f64>,

    /// Expected radiative (fluorescence) photon energy emitted per Compton
    /// scatter, in eV: the mean of `subshell_radiative_energy` over the electrons of
    /// the atom. A scatter leaves a vacancy where its electron was, whose cascade is
    /// transported as photons of their own, so this part of the energy is not
    /// deposited locally (the Compton analogue of `subshell_radiative_energy`).
    ///
    /// It counts every electron, also those a photon has too little energy to free.
    /// That changes the heating coefficient by less than 0.1%, because photons of so
    /// little energy are nearly all absorbed. Zero without profiles or relaxation data.
    pub compton_radiative_energy: f64,

    /// Mean fraction of the photon energy a Compton scatter transfers, per
    /// point of `energy`, over the distribution transport samples it from:
    /// Klein-Nishina times the incoherent scattering function `S(x, Z)`
    /// ([`bound_compton_transfer_fractions`]). `S` removes the forward
    /// scatters, which transfer the least, so this is above the free-electron
    /// fraction, by several percent in light elements at tens of keV. Empty
    /// falls back to the free-electron fraction.
    pub compton_transfer_fraction: Vec<f64>,

    /// Whether atomic relaxation (transition) data is present.
    pub has_atomic_relaxation: bool,

    // ------------------------------------------------------------------
    // Bremsstrahlung data (for TTB electron treatment)
    // ------------------------------------------------------------------
    /// Scaled bremsstrahlung DCS: `dcs[i_e][i_k]` where i_e indexes electron
    /// energy and i_k indexes reduced photon energy (k = E_photon / E_electron).
    pub dcs: Vec<Vec<f64>>,
    /// Per-shell ionization energies in eV (from bremsstrahlung group).
    pub ionization_energy: Vec<f64>,
    /// Per-shell electron counts (negative values indicate conduction electrons).
    pub n_electrons: Vec<f64>,
    /// Mean excitation energy I in eV (attribute from bremsstrahlung group).
    pub mean_excitation_energy: f64,
    /// TTB electron energy grid in eV (from the Arrow data, same for all elements).
    pub ttb_electron_energy: Vec<f64>,
    /// TTB reduced photon energy grid k = E_photon / E_electron (same for all elements).
    pub ttb_photon_energy: Vec<f64>,
}

// ============================================================================
// PHYSICAL CONSTANTS
// ============================================================================

/// Electron mass energy equivalent in eV/c^2.
pub const MASS_ELECTRON_EV: f64 = 0.51099895000e6;

/// Inverse fine structure constant (dimensionless).
pub const FINE_STRUCTURE: f64 = 137.035999084;

/// Planck's constant times c in eV-Angstroms.
pub(crate) const PLANCK_C: f64 = 1.2398419839593942e4;

/// The particles one atomic relaxation cascade emits, `(energy, direction,
/// is_photon)`. Held inline up to 16, about the longest cascade of a heavy
/// atom's K vacancy, so a collision that relaxes an atom does not allocate.
pub type RelaxationProducts = smallvec::SmallVec<[(f64, [f64; 3], bool); 16]>;

// ============================================================================
// PHYSICS: helper functions
// ============================================================================

/// Generate an isotropic random unit direction vector.
/// Returns `[ux, uy, uz]`.
pub fn isotropic_direction<R: rand::Rng + ?Sized>(rng: &mut R) -> [f64; 3] {
    let mu: f64 = rng.random_range(-1.0..1.0);
    let phi: f64 = rng.random_range(0.0..std::f64::consts::TAU);
    let sin_theta = (1.0 - mu * mu).sqrt();
    [sin_theta * phi.cos(), sin_theta * phi.sin(), mu]
}

// ============================================================================
// PHYSICS: Klein-Nishina sampling (free function)
// ============================================================================

/// The Klein-Nishina density of the scattering cosine `mu` of a photon
/// with `alpha` = E / m_e c^2: what [`KleinNishina`] samples.
pub fn klein_nishina_density(alpha: f64, mu: f64) -> f64 {
    let shape = |mu: f64| {
        let r = 1.0 / (1.0 + alpha * (1.0 - mu));
        r * r * (r + 1.0 / r - 1.0 + mu * mu)
    };
    shape(mu) / klein_nishina_norm(alpha)
}

/// The integral of the Klein-Nishina shape `r^2 (r + 1/r - sin^2)` over
/// the cosine, `r` the outgoing over incoming energy: the cross section
/// over pi r_e^2. Closed form from alpha = 0.1, where its cancellation
/// costs a few units in the fourteenth digit; below, 16-point
/// Gauss-Legendre, exact to rounding there (the shape's poles sit at
/// cosines of 11 and beyond).
pub fn klein_nishina_norm(alpha: f64) -> f64 {
    if alpha >= 0.1 {
        let b = 1.0 + 2.0 * alpha;
        let l = b.ln();
        2.0 * ((1.0 + alpha) / (alpha * alpha) * (2.0 * (1.0 + alpha) / b - l / alpha)
            + l / (2.0 * alpha)
            - (1.0 + 3.0 * alpha) / (b * b))
    } else {
        const X: [f64; 8] = [
            0.095_012_509_837_637_44,
            0.281_603_550_779_258_9,
            0.458_016_777_657_227_4,
            0.617_876_244_402_643_7,
            0.755_404_408_355_003,
            0.865_631_202_387_831_7,
            0.944_575_023_073_232_6,
            0.989_400_934_991_649_9,
        ];
        const W: [f64; 8] = [
            0.189_450_610_455_068_5,
            0.182_603_415_044_923_6,
            0.169_156_519_395_002_5,
            0.149_595_988_816_576_7,
            0.124_628_971_255_533_9,
            0.095_158_511_682_492_78,
            0.062_253_523_938_647_89,
            0.027_152_459_411_754_09,
        ];
        let shape = |mu: f64| {
            let r = 1.0 / (1.0 + alpha * (1.0 - mu));
            r * r * (r + 1.0 / r - 1.0 + mu * mu)
        };
        X.iter()
            .zip(W)
            .map(|(&x, w)| w * (shape(x) + shape(-x)))
            .sum()
    }
}

/// The Klein-Nishina distribution of a photon scattered by a free electron at
/// rest, for one incident energy.
///
/// With `r = E'/E`, `x = 1/r` and `most = 1 + 2 alpha`, the largest `x`, the
/// density of `r` is `1/r + r - (1 - mu^2)`, which is the sum of
///
/// * `1 + mu^2`, at most 2. An even `r` is kept with half of it.
/// * `(1 - r)^2 / r`, which in `x` is `(x - 1)^2 / x^3`. It is `1/sqrt(x)` times
///   `(x - 1)^2 / x^2.5`, whose largest value is at `x = 5`. An even `sqrt(x)` is
///   kept with the ratio of the latter to that value.
///
/// The first part is nearly all of it at low energy and the second grows with
/// energy. A try is kept with a chance of 0.67 at low energy, 0.72 at 1 MeV and
/// 0.77 at 14 MeV.
#[derive(Debug, Clone, Copy)]
pub struct KleinNishina {
    alpha: f64,
    root_most: f64,
    /// The bound of the second part's ratio.
    bound: f64,
    /// The integral of the first part's bound, and of both.
    first: f64,
    both: f64,
}

impl KleinNishina {
    /// The distribution for a photon with `alpha` = E / m_e c^2.
    pub fn new(alpha: f64) -> Self {
        // (x - 1)^2 / x^2.5 at x = 5.
        const LARGEST: f64 = 0.286_216_701_119_973_07;
        let most = 1.0 + 2.0 * alpha;
        let root_most = most.sqrt();
        let bound = if most < 5.0 {
            let lost = 2.0 * alpha / most;
            lost * lost / root_most
        } else {
            LARGEST
        };
        let first = 4.0 * alpha / most;
        KleinNishina {
            alpha,
            root_most,
            bound,
            first,
            both: first + 4.0 * alpha * bound / (root_most + 1.0),
        }
    }

    /// Draw the outgoing energy over the electron rest mass and the cosine of the
    /// scattering angle.
    pub fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> (f64, f64) {
        loop {
            let pick = rng.random::<f64>() * self.both;
            let xi: f64 = rng.random();
            // `lost` is 1 - mu, from x = 1 + alpha (1 - mu). What is left of `pick`
            // is as good as a new number.
            if pick < self.first {
                let u = pick / self.first;
                let lost = 2.0 * u / (1.0 + 2.0 * self.alpha * (1.0 - u));
                let mu = 1.0 - lost;
                if 2.0 * xi < 1.0 + mu * mu {
                    return (self.alpha / (1.0 + self.alpha * lost), mu);
                }
            } else {
                let u = (pick - self.first) / (self.both - self.first);
                // sqrt(x) - 1, then x - 1.
                let root = 2.0 * self.alpha * u / (self.root_most + 1.0);
                let grown = root * (2.0 + root);
                let x = 1.0 + grown;
                let ratio = grown / x;
                if xi * self.bound * (1.0 + root) < ratio * ratio {
                    return (self.alpha / x, 1.0 - (grown / self.alpha).min(2.0));
                }
            }
        }
    }
}

// ============================================================================
// PHYSICS: microscopic cross-section calculation
// ============================================================================

impl PhotonInteraction {
    /// Compute microscopic cross sections at the given energy via log-log interpolation.
    ///
    /// Finds the energy's place on the ln(E) grid, then interpolates linearly
    /// in log space. Photoelectric XS is summed over subshells (not from a
    /// stored total).
    pub fn calculate_xs(&self, energy: f64) -> ElementMicroXS {
        self.calculate_xs_ln(energy, energy.ln())
    }

    /// The interval of the energy grid that `log_e` is in, by its lower point, and
    /// how far across it is, from 0 to 1. An energy beyond the grid is given by the
    /// interval at that end, carried on.
    #[inline]
    fn place(&self, log_e: f64) -> (usize, f64) {
        let below = self.energy_index.partition_point(&self.energy, log_e);
        let i = below.clamp(1, self.energy.len() - 1) - 1;
        let width = self.energy[i + 1] - self.energy[i];
        let across = if width > 0.0 {
            (log_e - self.energy[i]) / width
        } else {
            0.0
        };
        (i, across)
    }

    /// [`calculate_xs`](Self::calculate_xs) with `log_e = energy.ln()` given,
    /// so the elements of a material share one logarithm.
    #[inline]
    pub fn calculate_xs_ln(&self, energy: f64, log_e: f64) -> ElementMicroXS {
        use crate::fast_exp::exp;
        let n_grid = self.energy.len();
        let (i_grid, f) = self.place(log_e);
        // Between two points a cross section is a power of the energy.
        let at = |ln_xs: &[f64]| exp(ln_xs[i_grid] + f * (ln_xs[i_grid + 1] - ln_xs[i_grid]));
        let coherent = at(&self.coherent_xs);
        let incoherent = at(&self.incoherent_xs);
        let pair_production = at(&self.pair_production_total_xs);

        // The photoelectric cross section is the sum over the shells that are open.
        // The same pass sums the energy that leaves as fluorescence photons, which
        // are transported, rather than as local charged-particle KE (used by the
        // heating coefficient below).
        let mut photoelectric = 0.0;
        let mut photoelectric_radiative_deficit = 0.0;
        for (shell, xs) in self.shell_cross_sections.open_at(i_grid, f) {
            photoelectric += xs;
            if let Some(radiated) = self.subshell_radiative_energy.get(shell) {
                photoelectric_radiative_deficit += xs * radiated;
            }
        }

        // Heating KERMA (eV·barn): average energy deposited locally in charged
        // particles per unit flux.  Since yamc does not transport electrons or
        // positrons, all charged-particle kinetic energy is deposited locally.
        //
        // Computed from the components rather than read from a table. There was
        // a `heating_xs` column for an NJOY HEATR / ACE KERMA, but nothing could
        // ever fill it: the converter reads ENDF only, where MF=23 has no
        // MT 525. It was empty in all 261 published elements across endf-b8.1, fendl-3.2d
        // and jendl-5.0, so this expression is what every run has always used.
        let heating = {
            // Compton (incoherent): average electron recoil energy from the
            // Klein-Nishina formula.  α = E / (m_e c²).
            // Average scattered photon energy:
            //   <E'> / E = [1 + α(α-2-2/α)·ln(1+2α) + 2α/(1+2α)
            //               + α²(1+2α)/(2(1+2α)²) ]  ... complex.
            // Instead, use the exact Klein-Nishina energy-transfer coefficient:
            //   σ_tr = σ_KN * f(α),  where f(α) gives the fraction of energy
            //   transferred to the electron.
            let alpha = energy / MASS_ELECTRON_EV;

            // Average fractional energy transfer to the electron over the
            // scatters transport makes: Klein-Nishina with the incoherent
            // scattering function, matching the bound cross section
            // `incoherent` it multiplies. The free-electron Klein-Nishina mean
            // paired with the bound cross section under-counts, since S(x, Z)
            // removes the forward scatters that transfer least.
            let compton_frac = if self.compton_transfer_fraction.len() == n_grid {
                self.compton_transfer_fraction[i_grid]
                    + f * (self.compton_transfer_fraction[i_grid + 1]
                        - self.compton_transfer_fraction[i_grid])
            } else {
                compton_energy_transfer_fraction(alpha)
            };

            // Subtract the fluorescence banked when the Compton event ionizes a
            // bound shell (which then relaxes, its photons being transported),
            // so this coefficient equals the expected local charged-particle
            // deposit `E*f_KN - R_compton` per event rather than double-counting
            // that separately-transported fluorescence. Mirrors the photoelectric
            // correction above; `compton_radiative_energy` is 0 without relaxation
            // data.
            let compton_radiative_deficit = incoherent * self.compton_radiative_energy;
            let compton_heating =
                (energy * compton_frac * incoherent - compton_radiative_deficit).max(0.0);

            // Photoelectric: energy transferred to LOCAL charged particles
            // (photoelectron + Auger electrons). The fluorescence x-rays emitted
            // during atomic relaxation are banked and transported as separate
            // photons, so their energy (`photoelectric_radiative_deficit`) is
            // subtracted here to avoid double-counting it (once at the absorption
            // site, again when the fluorescence photon is later reabsorbed). This
            // is the NIST mu_tr (E - banked-photon-energy) convention and
            // makes this track-length KERMA coefficient equal the expected value
            // of the analog per-collision deposit. The deficit is zero when the
            // element carries no atomic-relaxation data (nothing is banked).
            let photo_heating = (energy * photoelectric - photoelectric_radiative_deficit).max(0.0);

            // Pair production: kinetic energy of e+/e− pair.
            let pair_heating = (energy - 2.0 * MASS_ELECTRON_EV).max(0.0) * pair_production;

            // Coherent: zero (elastic, no energy transfer).
            compton_heating + photo_heating + pair_heating
        };

        // Total = sum of all components
        let total = coherent + incoherent + photoelectric + pair_production;

        ElementMicroXS {
            total,
            coherent,
            incoherent,
            photoelectric,
            pair_production,
            heating,
            last_energy: energy,
            index_grid: i_grid,
            interp_factor: f,
        }
    }

    /// The cosine of a Rayleigh (coherent) scatter of a photon with `alpha` =
    /// E / m_e c^2, which keeps its energy.
    ///
    /// Its density in the squared momentum transfer `t = x^2`, with
    /// `x = E / (h c) sqrt((1 - mu) / 2)`, is the squared form factor times
    /// `1 + mu^2`. The table holds the integral of the first, so an even part of it
    /// up to the largest `t` gives a `t`, which is kept with `(1 + mu^2) / 2`.
    pub fn rayleigh_scatter<R: rand::Rng + ?Sized>(&self, alpha: f64, rng: &mut R) -> f64 {
        let Tabulated1D::Tabulated1D { x: t, y: f, .. } = &self.coherent_int_form_factor;
        let t_max = (MASS_ELECTRON_EV / PLANCK_C * alpha).powi(2);
        let f_max = self.coherent_int_form_factor.evaluate(t_max);
        loop {
            let drawn = rng.random::<f64>() * f_max;
            let high = f.partition_point(|&f| f <= drawn).clamp(1, f.len() - 1);
            let low = high - 1;
            let mut drawn_t = t[low];
            if f[high] > f[low] {
                drawn_t += (drawn - f[low]) / (f[high] - f[low]) * (t[high] - t[low]);
            }
            let mu = (1.0 - 2.0 * drawn_t / t_max).max(-1.0);
            if 2.0 * rng.random::<f64>() < 1.0 + mu * mu {
                return mu;
            }
        }
    }

    /// The density of the cosine [`Self::rayleigh_scatter`] draws at `alpha`,
    /// exactly as it draws it: x^2 = t from the integrated form factor up to
    /// t_max = (alpha m_e c^2 / hc)^2 (linear between the table's points,
    /// so dF/dt is constant between them), mu = 1 - 2 t / t_max, kept with
    /// probability (1 + mu^2) / 2. The acceptance probability normalises
    /// it: with c = dF/dt, the integral of c (1 - 2t/t_max + 2t^2/t_max^2)
    /// dt to t_max over F(t_max), from the cumulative moments of dF.
    pub fn rayleigh_density(&self, alpha: f64, mu: f64) -> f64 {
        let Tabulated1D::Tabulated1D { x, y, .. } = &self.coherent_int_form_factor;
        let n = x.len();
        let t_max = (MASS_ELECTRON_EV / PLANCK_C * alpha).powi(2);
        if n < 2 || t_max.is_nan() || t_max <= 0.0 || !(-1.0..=1.0).contains(&mu) {
            return 0.0;
        }
        let moments = self.coherent_moments.get_or_init(|| {
            let mut out = Vec::with_capacity(n);
            let (mut m1, mut m2) = (0.0, 0.0);
            out.push([0.0, 0.0]);
            for j in 0..n - 1 {
                let (a, b) = (x[j], x[j + 1]);
                let c = if b > a {
                    (y[j + 1] - y[j]) / (b - a)
                } else {
                    0.0
                };
                m1 += c * (b * b - a * a) / 2.0;
                m2 += c * (b * b * b - a * a * a) / 3.0;
                out.push([m1, m2]);
            }
            out
        });
        // The bin holding `t`, with its slope, and the zeroth, first and
        // second moments of dF from 0 to `t`.
        let upto = |t: f64| {
            let i = x.partition_point(|&v| v <= t).saturating_sub(1).min(n - 2);
            let (a, b) = (x[i], x[i + 1]);
            let c = if b > a {
                (y[i + 1] - y[i]) / (b - a)
            } else {
                0.0
            };
            let s = t.clamp(a, b);
            let m0 = y[i] + c * (s - a);
            let m1 = moments[i][0] + c * (s * s - a * a) / 2.0;
            let m2 = moments[i][1] + c * (s * s * s - a * a * a) / 3.0;
            (c, m0, m1, m2)
        };
        let (_, m0, m1, m2) = upto(t_max);
        let kept = m0 - 2.0 * m1 / t_max + 2.0 * m2 / (t_max * t_max);
        if kept.is_nan() || kept <= 0.0 {
            return 0.0;
        }
        let t = 0.5 * (1.0 - mu) * t_max;
        let (c, ..) = upto(t);
        c * 0.5 * t_max * 0.5 * (1.0 + mu * mu) / kept
    }

    /// The cosine a Compton scatter turns the photon through, and the energy it would
    /// then have off an electron at rest, over the electron rest mass: Klein-Nishina
    /// with rejection on the incoherent scattering factor S(x, Z). The motion of a
    /// bound electron shifts that energy: see [`Self::compton_doppler`].
    ///
    /// Returns `(alpha_out, mu, trials)`, `trials` the number of Klein-Nishina draws
    /// it took. That is independent of the cosine kept and averages to the inverse of
    /// the acceptance probability, so it turns [`Self::compton_trial_density`] into
    /// the density of the cosine without the acceptance probability being known.
    pub fn compton_angle<R: rand::Rng + ?Sized>(&self, alpha: f64, rng: &mut R) -> (f64, f64, u32) {
        let free = KleinNishina::new(alpha);
        // The most momentum a scatter can transfer, and the form factor there: zero
        // for an element without a table, whose electrons scatter as free ones.
        let x_max = MASS_ELECTRON_EV / PLANCK_C * alpha;
        let s_max = self.incoherent_form_factor.evaluate(x_max);
        let mut trials = 0u32;
        loop {
            trials = trials.saturating_add(1);
            let (alpha_out, mu) = free.sample(rng);
            if s_max <= 0.0 {
                return (alpha_out, mu, trials);
            }
            let x = x_max * (0.5 * (1.0 - mu)).sqrt();
            if rng.random::<f64>() * s_max < self.incoherent_form_factor.evaluate(x) {
                return (alpha_out, mu, trials);
            }
        }
    }

    /// The density in the cosine `mu` of a Klein-Nishina trial of
    /// [`Self::compton_angle`]'s loop times the probability the trial is
    /// kept: the cosine's density times the loop's acceptance probability.
    pub fn compton_trial_density(&self, alpha: f64, mu: f64) -> f64 {
        let x_max = MASS_ELECTRON_EV / PLANCK_C * alpha;
        let s_max = self.incoherent_form_factor.evaluate(x_max);
        let free = klein_nishina_density(alpha, mu);
        if s_max <= 0.0 {
            return free;
        }
        let x = x_max * (0.5 * (1.0 - mu)).sqrt();
        free * self.incoherent_form_factor.evaluate(x) / s_max
    }

    // ====================================================================
    // Photoelectric Effect and Pair Production
    // ====================================================================

    /// Each shell that is open at the energy whose logarithm is `log_e`, and the
    /// logarithm of its photoelectric cross section in barns.
    pub fn ln_shell_cross_sections(&self, log_e: f64) -> impl Iterator<Item = (usize, f64)> + '_ {
        let (i, across) = self.place(log_e);
        self.shell_cross_sections.ln_open_at(i, across)
    }

    /// The shell that absorbs a photon, given the cross sections at its energy:
    /// each open shell by its share of them.
    pub fn sample_photoelectric_subshell<R: rand::Rng + ?Sized>(
        &self,
        micro_xs: &ElementMicroXS,
        rng: &mut R,
    ) -> usize {
        let mut left = rng.random::<f64>() * micro_xs.photoelectric;
        let mut absorbs = 0;
        let (i, across) = (micro_xs.index_grid, micro_xs.interp_factor);
        for (shell, xs) in self.shell_cross_sections.open_at(i, across) {
            absorbs = shell;
            left -= xs;
            if left < 0.0 {
                break;
            }
        }
        absorbs
    }
}

// ============================================================================
// GLOBAL ELEMENT CACHE
// ============================================================================

#[derive(Default)]
struct ElementCache {
    by_source: HashMap<(String, String), usize>,
    by_name: HashMap<String, usize>,
}

static ELEMENT_MAP: Lazy<RwLock<ElementCache>> = Lazy::new(|| RwLock::new(ElementCache::default()));

/// Global storage for loaded photon element data.
static ELEMENTS: Lazy<RwLock<Vec<Arc<PhotonInteraction>>>> = Lazy::new(|| RwLock::new(Vec::new()));

/// Global TTB electron energy grid (eV). Set once, when the first element with
/// bremsstrahlung data loads.
static TTB_E_GRID: Lazy<RwLock<Option<Vec<f64>>>> = Lazy::new(|| RwLock::new(None));

/// Global TTB reduced photon energy grid (k = E_photon / E_electron).
/// Shared across all elements (same grid from bremsstrahlung/photon_energy).
static TTB_K_GRID: Lazy<RwLock<Option<Vec<f64>>>> = Lazy::new(|| RwLock::new(None));

/// Lowest Z worth warning about when photon data carries no atomic relaxation.
///
/// Below this the K edge sits under the default 1 keV `photon_cutoff_energy`, so
/// a fluorescence photon could not be transported even if the data described
/// one, and the absence is unobservable rather than a gap. Sodium is the first
/// element whose K binding energy clears 1 keV (1.07 keV; neon is 0.87). Light
/// elements legitimately ship without relaxation -- the Be and Li fixtures both
/// do -- which is why this is not an unconditional warning.
const LOWEST_Z_NEEDING_RELAXATION: u32 = 11;

/// The warning to print when photon data arrives without atomic relaxation, or
/// `None` when its absence is expected.
///
/// With no relaxation tables the photoelectric path emits no fluorescence and no
/// Auger electrons: the absorption just deposits locally, on both CPU and GPU.
/// That is a real fidelity difference and it is otherwise silent, which is how
/// it went unnoticed that the published fendl-3.2d photon set carries none while
/// the local `Fe.arrow` test fixture does. The tests passed with relaxation and
/// every downloaded element ran without it.
///
/// Split from the printing so the decision can be tested at any (Z, flag)
/// without a fixture: no fixture is both heavy enough to warn about and missing
/// relaxation, which is precisely the combination that reaches users.
fn relaxation_warning(
    name: &str,
    resolved_path: &str,
    z: u32,
    has_relaxation: bool,
) -> Option<String> {
    if has_relaxation || z < LOWEST_Z_NEEDING_RELAXATION {
        return None;
    }
    Some(format!(
        "photon data for {name} (Z={z}) carries no atomic-relaxation tables, so \
         photoelectric absorption will deposit locally and emit no fluorescence or Auger \
         electrons. Loaded from {resolved_path}. Another library may carry them; endf-b8.1 does."
    ))
}

/// Load an element from an Arrow directory, or return a cached copy if already loaded.
///
/// # Arguments
/// * `name` - Element name (e.g., "Fe"). Cached together with its resolved source.
/// * `path` - Path to the Arrow directory containing photon data for this element.
///
/// # Returns
/// An `Arc<PhotonInteraction>` that can be shared across threads.
pub fn get_or_load_element(
    name: &str,
    path: &str,
) -> Result<Arc<PhotonInteraction>, Box<dyn std::error::Error>> {
    // Resolve keywords / URLs / parent directories to a concrete Arrow directory,
    // mirroring the nuclide loader (see `nuclide.rs::load_nuclide_for_python`). This
    // is what makes `material.read_nuclear_data("endf-b8.1")` autodownload the
    // element-level photon Arrow section set (e.g. Fe.arrow/) on first use.
    let resolved_path = yamc_nuclide::url_cache::resolve_data_path(
        path,
        Some(name),
        yamc_nuclide::url_cache::DataKind::Photon,
        // Photon data has no transmutation path, so it is always fetched whole.
        &yamc_nuclide::LoadScope::full(),
    )?;
    let key = (name.to_string(), resolved_path.clone());

    {
        let map = ELEMENT_MAP
            .read()
            .map_err(|e| format!("ELEMENT_MAP read lock poisoned: {e}"))?;
        if let Some(&idx) = map.by_source.get(&key) {
            let elems = ELEMENTS
                .read()
                .map_err(|e| format!("ELEMENTS read lock poisoned: {e}"))?;
            if let Some(elem) = elems.get(idx) {
                return Ok(Arc::clone(elem));
            }
        }
    }

    // Slow path: load from Arrow directory
    let p = std::path::Path::new(&resolved_path);
    let mut interaction = crate::photon_arrow::read_photon_interaction_from_arrow(p)?;

    if let Some(message) = relaxation_warning(
        name,
        &resolved_path,
        interaction.atomic_number,
        interaction.has_atomic_relaxation,
    ) {
        yamc_nuclide::output::warn(message);
    }

    // Assign index and register in the global store. Lock ORDER matters:
    // every reader takes ELEMENT_MAP before ELEMENTS (the fast path above,
    // `get_element_by_name`), so the writer must acquire them in the same
    // order. Taking ELEMENTS first and then ELEMENT_MAP is an ABBA
    // inversion that deadlocks whenever a registering thread races a
    // fast-path reader: the writer holds ELEMENTS and waits on ELEMENT_MAP
    // while the reader holds ELEMENT_MAP and waits on ELEMENTS. It hangs
    // multi-threaded test runs about half the time.
    let mut map = ELEMENT_MAP
        .write()
        .map_err(|e| format!("ELEMENT_MAP write lock poisoned: {e}"))?;

    // Double-check under the write lock: another thread may have loaded and
    // registered the same element while this one was reading the Arrow
    // directory. Without this, the loser registered a duplicate entry and
    // re-pointed the map at it.
    if let Some(&idx) = map.by_source.get(&key) {
        let elems = ELEMENTS
            .read()
            .map_err(|e| format!("ELEMENTS read lock poisoned: {e}"))?;
        if let Some(elem) = elems.get(idx) {
            return Ok(Arc::clone(elem));
        }
    }

    let mut elems = ELEMENTS
        .write()
        .map_err(|e| format!("ELEMENTS write lock poisoned: {e}"))?;
    let index = elems.len();
    interaction.index = index;
    interaction.name = name.to_string();

    let arc = Arc::new(interaction);
    elems.push(Arc::clone(&arc));

    map.by_source.insert(key, index);
    map.by_name.insert(name.to_string(), index);

    Ok(arc)
}

/// Retrieve a cached element by its global index.
pub fn get_element_by_index(index: usize) -> Option<Arc<PhotonInteraction>> {
    let elems = ELEMENTS.read().ok()?;
    elems.get(index).cloned()
}

/// Retrieve the most recently registered source for a cached element by name.
pub fn get_element_by_name(name: &str) -> Option<Arc<PhotonInteraction>> {
    let map = ELEMENT_MAP.read().ok()?;
    let &idx = map.by_name.get(name)?;
    let elems = ELEMENTS.read().ok()?;
    elems.get(idx).cloned()
}

thread_local! {
    /// Whether a read on this thread may publish the shared grids below.
    static SHARED_GRIDS_SUPPRESSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Stops reads on this thread from publishing the shared grids, until dropped.
///
/// The two grids below are process-wide and first-write-wins, so the FIRST
/// element read in a process decides the TTB grids that every later element
/// load and every photon collision then uses.
/// That is right for a simulation, where one library is loaded and shared, and
/// wrong for anything that reads a directory to LOOK at it: a candidate
/// conversion held to one side would install its grids over the library's, and
/// a same-length grid with different values does it silently.
///
/// So an inspecting reader takes one of these first. Reading is unaffected:
/// nothing in the read path reads these back, they are consumed later by
/// transport.
///
/// Thread-local rather than global because the suppression belongs to one call,
/// and a simulation loading elements on other threads must be unaffected.
pub struct SharedGridsSuppressed(bool);

impl SharedGridsSuppressed {
    /// Suppress publication for this thread. Nests correctly.
    pub fn new() -> Self {
        Self(SHARED_GRIDS_SUPPRESSED.with(|f| f.replace(true)))
    }
}

impl Default for SharedGridsSuppressed {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SharedGridsSuppressed {
    fn drop(&mut self) {
        SHARED_GRIDS_SUPPRESSED.with(|f| f.set(self.0));
    }
}

fn shared_grids_suppressed() -> bool {
    SHARED_GRIDS_SUPPRESSED.with(|f| f.get())
}

/// Set the shared TTB electron energy grid (eV).
/// Called once during the first element load that has bremsstrahlung data.
pub fn set_ttb_e_grid(grid: Vec<f64>) {
    if shared_grids_suppressed() {
        return;
    }
    if let Ok(mut stored) = TTB_E_GRID.write()
        && stored.is_none()
    {
        *stored = Some(grid);
    }
}

/// Get a clone of the shared TTB electron energy grid (eV).
pub fn ttb_e_grid() -> Vec<f64> {
    TTB_E_GRID
        .read()
        .ok()
        .and_then(|opt| opt.clone())
        .unwrap_or_default()
}

/// Set the shared TTB reduced photon energy grid.
/// Called once during the first element load that has bremsstrahlung data.
pub fn set_ttb_k_grid(grid: Vec<f64>) {
    if shared_grids_suppressed() {
        return;
    }
    if let Ok(mut stored) = TTB_K_GRID.write()
        && stored.is_none()
    {
        *stored = Some(grid);
    }
}

/// Get a clone of the shared TTB reduced photon energy grid.
pub fn ttb_k_grid() -> Vec<f64> {
    TTB_K_GRID
        .read()
        .ok()
        .and_then(|opt| opt.clone())
        .unwrap_or_default()
}

/// Clear TTB grids (for testing).
pub fn clear_ttb_grids() {
    if let Ok(mut g) = TTB_E_GRID.write() {
        *g = None;
    }
    if let Ok(mut g) = TTB_K_GRID.write() {
        *g = None;
    }
}

// ============================================================================
// TESTS
// ============================================================================

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relaxation::Transition;

    /// The Klein-Nishina density integrates to one over the cosine, on
    /// either branch of its normalisation.
    #[test]
    fn klein_nishina_density_is_normalised() {
        let shape = |alpha: f64, mu: f64| {
            let r = 1.0 / (1.0 + alpha * (1.0 - mu));
            r * r * (r + 1.0 / r - 1.0 + mu * mu)
        };
        for alpha in [1e-4_f64, 0.002, 0.03, 0.0999, 0.1, 0.17, 1.0, 5.0, 40.0] {
            // Composite Simpson in u = ln(1 + alpha (1 - mu)), which spreads
            // the forward peak.
            let n = 200_000;
            let top = (2.0 * alpha).ln_1p();
            let mut sum = 0.0;
            for k in 0..=n {
                let u = top * k as f64 / n as f64;
                let xm1 = u.exp_m1();
                let mu = 1.0 - xm1 / alpha;
                let w = if k == 0 || k == n {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                sum += w * shape(alpha, mu) * (1.0 + xm1) / alpha;
            }
            let integral = sum * top / n as f64 / 3.0;
            let norm = klein_nishina_norm(alpha);
            assert!(
                (norm / integral - 1.0).abs() < 1e-12,
                "alpha {alpha}: {norm} vs {integral}"
            );
            let d = klein_nishina_density(alpha, 0.3) * norm / shape(alpha, 0.3);
            assert!((d - 1.0).abs() < 1e-14);
        }
    }

    /// Resolve a path under `crates/yamc/tests/` from this crate.
    /// The Fe.arrow / similar photon test fixtures live there
    /// (shared with the yamc transport tests). `CARGO_MANIFEST_DIR`
    /// points at `crates/yamc-element/`, so we step up and across.
    fn yamc_test_path(rel: &str) -> String {
        format!("{}/../yamc/tests/{}", env!("CARGO_MANIFEST_DIR"), rel)
    }

    /// The index finds exactly the full binary search's partition point, on
    /// a grid with a dense cluster, repeated points (absorption edges) and a
    /// long sparse stretch, for values on, between, below and above its
    /// points; and falls back to the full search for a grid it was not built
    /// from.
    #[test]
    fn ln_grid_index_matches_the_full_search() {
        let mut grid: Vec<f64> = (0..3000).map(|i| (i as f64 * 1e-4).ln_1p()).collect();
        grid.extend([1.0, 1.0, 1.0, 2.5, 2.5]);
        grid.extend((0..50).map(|i| 3.0 + i as f64 * 0.37));
        grid.sort_by(f64::total_cmp);
        let index = LnGridIndex::new(&grid);
        let mut probes: Vec<f64> = grid.clone();
        probes.extend(grid.windows(2).map(|w| 0.5 * (w[0] + w[1])));
        probes.extend(grid.iter().map(|&e| f64::from_bits(e.to_bits() + 1)));
        probes.extend(
            grid.iter()
                .map(|&e| f64::from_bits(e.to_bits().saturating_sub(1))),
        );
        probes.extend([-1.0, -1e300, 1e300, 25.0, f64::INFINITY, f64::NEG_INFINITY]);
        for x in probes {
            assert_eq!(
                index.partition_point(&grid, x),
                grid.partition_point(|&e| e <= x),
                "x = {x}"
            );
        }
        let other = &grid[..100];
        assert_eq!(
            index.partition_point(other, 0.5),
            other.partition_point(|&e| e <= 0.5)
        );
        let empty = LnGridIndex::new(&[]);
        assert_eq!(
            empty.partition_point(&grid, 0.5),
            grid.partition_point(|&e| e <= 0.5)
        );
    }

    #[test]
    fn test_element_micro_xs_default() {
        let xs = ElementMicroXS::default();
        assert_eq!(xs.total, 0.0);
        assert_eq!(xs.coherent, 0.0);
        assert_eq!(xs.incoherent, 0.0);
        assert_eq!(xs.photoelectric, 0.0);
        assert_eq!(xs.pair_production, 0.0);
        assert_eq!(xs.heating, 0.0);
        assert_eq!(xs.last_energy, 0.0);
        assert_eq!(xs.index_grid, 0);
        assert_eq!(xs.interp_factor, 0.0);
    }

    #[test]
    fn test_subshells_count() {
        assert_eq!(SUBSHELLS.len(), 39);
        assert_eq!(SUBSHELLS[0], "K");
        assert_eq!(SUBSHELLS[38], "Q3");
    }

    #[test]
    fn test_load_fe_from_arrow() {
        // Load Fe photon data from the test Arrow directory
        let path = yamc_test_path("Fe.arrow");
        let path = path.as_str();
        let result = get_or_load_element("Fe", path);
        assert!(
            result.is_ok(),
            "Failed to load Fe.arrow: {:?}",
            result.err()
        );

        let fe = result.unwrap();
        assert_eq!(fe.name, "Fe");
        assert_eq!(fe.atomic_number, 26);

        // Energy grid should be non-empty and in log form
        assert!(!fe.energy.is_empty(), "Energy grid should not be empty");
        // ln(E) values: the minimum photon energy is ~1 eV so ln(1) = 0
        // and the maximum is ~100 GeV so ln(1e11) ~ 25.3
        assert!(
            fe.energy[0] < fe.energy[fe.energy.len() - 1],
            "Energy grid should be monotonically increasing"
        );

        // Cross sections should have same length as energy grid
        let n = fe.energy.len();
        assert_eq!(fe.coherent_xs.len(), n);
        assert_eq!(fe.incoherent_xs.len(), n);
        assert_eq!(fe.photoelectric_total_xs.len(), n);
        assert_eq!(fe.pair_production_total_xs.len(), n);
        assert_eq!(fe.pair_production_nuclear_xs.len(), n);
        assert_eq!(fe.pair_production_electron_xs.len(), n);

        // Coherent XS should have reasonable log values (not all -900)
        let non_trivial = fe.coherent_xs.iter().filter(|&&v| v > -900.0).count();
        assert!(
            non_trivial > 0,
            "Coherent XS should have some non-zero values"
        );

        // Form factors should have data
        match &fe.coherent_int_form_factor {
            Tabulated1D::Tabulated1D { x, y, .. } => {
                assert!(!x.is_empty(), "Coherent form factor x should not be empty");
                assert!(!y.is_empty(), "Coherent form factor y should not be empty");
            }
        }
        match &fe.incoherent_form_factor {
            Tabulated1D::Tabulated1D { x, y, .. } => {
                assert!(
                    !x.is_empty(),
                    "Incoherent form factor x should not be empty"
                );
                assert!(
                    !y.is_empty(),
                    "Incoherent form factor y should not be empty"
                );
            }
        }

        // Subshells: Fe (Z=26) should have several subshells
        assert!(!fe.shells.is_empty(), "Fe should have electron subshells");
        // K shell should be present
        let k_shell = fe.shells.iter().find(|s| s.index_subshell == 1);
        assert!(k_shell.is_some(), "Fe should have a K shell");
        let k = k_shell.unwrap();
        assert!(
            k.binding_energy > 7000.0,
            "Fe K-shell binding energy should be > 7 keV, got {}",
            k.binding_energy
        );
        assert!(k.num_electrons > 0.0, "K shell should have electrons");

        // Compton profiles: all 26 electrons, each subshell leaving its vacancy in
        // the relaxation data.
        let electrons: f64 = fe.compton.shells().iter().map(|s| s.electrons).sum();
        assert!((electrons - 26.0).abs() < 1e-9, "{electrons} electrons");
        for shell in fe.compton.shells() {
            let vacancy = shell.vacancy.expect("the relaxation data have it");
            assert_eq!(shell.binding_energy, fe.shells[vacancy].binding_energy);
        }

        // Every shell is closed up to the point it opens at, and has its own cross
        // section from there on.
        for i in 0..n - 1 {
            let open: Vec<(usize, f64)> = fe.shell_cross_sections.open_at(i, 0.0).collect();
            let want = fe
                .shells
                .iter()
                .enumerate()
                .filter(|(_, s)| s.threshold <= i);
            assert_eq!(open.len(), want.clone().count(), "at point {i}");
            for ((shell, xs), (want_shell, s)) in open.into_iter().zip(want) {
                assert_eq!(shell, want_shell);
                assert_eq!(xs, crate::fast_exp::exp(s.cross_section[i - s.threshold]));
            }
        }

        // Test caching: loading again should return the same data
        let fe2 = get_or_load_element("Fe", path).unwrap();
        assert_eq!(fe2.atomic_number, fe.atomic_number);
        assert_eq!(fe2.energy.len(), fe.energy.len());

        // Test lookup by name and index
        let fe_by_name = get_element_by_name("Fe");
        assert!(fe_by_name.is_some());
        assert_eq!(fe_by_name.unwrap().atomic_number, 26);

        let fe_by_idx = get_element_by_index(fe.index);
        assert!(fe_by_idx.is_some());
        assert_eq!(fe_by_idx.unwrap().atomic_number, 26);
    }

    #[test]
    fn test_calculate_xs_fe() {
        let path = yamc_test_path("Fe.arrow");
        let path = path.as_str();
        let fe = get_or_load_element("Fe", path).unwrap();

        // Test at 100 keV -- well above all thresholds
        let xs_100kev = fe.calculate_xs(100_000.0);
        assert!(
            xs_100kev.total > 0.0,
            "Total XS should be positive at 100 keV"
        );
        assert!(xs_100kev.coherent > 0.0, "Coherent XS should be positive");
        assert!(
            xs_100kev.incoherent > 0.0,
            "Incoherent XS should be positive"
        );
        assert!(
            xs_100kev.photoelectric > 0.0,
            "Photoelectric XS should be positive"
        );
        // Heating KERMA should be positive at 100 keV
        assert!(
            xs_100kev.heating > 0.0,
            "Heating KERMA should be positive at 100 keV"
        );
        // Pair production threshold is ~1.022 MeV, so should be ~0 at 100 keV
        assert!(
            xs_100kev.pair_production < 1e-10,
            "Pair production should be ~0 at 100 keV, got {}",
            xs_100kev.pair_production
        );
        // Total = sum of components
        let sum = xs_100kev.coherent
            + xs_100kev.incoherent
            + xs_100kev.photoelectric
            + xs_100kev.pair_production;
        assert!(
            (xs_100kev.total - sum).abs() / sum < 1e-10,
            "Total should equal sum of components"
        );

        // Test at 10 MeV -- above pair production threshold
        let xs_10mev = fe.calculate_xs(10_000_000.0);
        assert!(xs_10mev.total > 0.0);
        assert!(
            xs_10mev.pair_production > 0.0,
            "Pair production should be positive at 10 MeV"
        );

        // At low energy (1 keV), photoelectric should dominate
        let xs_1kev = fe.calculate_xs(1_000.0);
        assert!(xs_1kev.total > 0.0);
        assert!(
            xs_1kev.photoelectric > xs_1kev.coherent,
            "Photoelectric should dominate at 1 keV"
        );
        assert!(
            xs_1kev.photoelectric > xs_1kev.incoherent,
            "Photoelectric should exceed incoherent at 1 keV"
        );

        // Grid index and interp factor should be sensible
        assert!(xs_100kev.index_grid < fe.energy.len() - 1);
        assert!(xs_100kev.interp_factor >= 0.0 && xs_100kev.interp_factor <= 1.0);
    }

    /// Samples against the exact cumulative distribution of `r = E'/E`, by the
    /// largest distance between the two, from 5 keV to 1 GeV.
    #[test]
    fn klein_nishina_samples_follow_the_formula() {
        use rand::SeedableRng;
        const N: usize = 200_000;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        for energy in [5.0e3, 5.0e4, 3.0e5, 1.0e6, 1.1e6, 5.0e6, 1.4e7, 1.0e9] {
            let alpha = energy / MASS_ELECTRON_EV;
            let free = KleinNishina::new(alpha);
            let mut ratios: Vec<f64> = (0..N)
                .map(|_| {
                    let (alpha_out, mu) = free.sample(&mut rng);
                    assert!((-1.0..=1.0).contains(&mu));
                    let compton = alpha / (1.0 + alpha * (1.0 - mu));
                    assert!((alpha_out / compton - 1.0).abs() < 1e-12);
                    alpha_out / alpha
                })
                .collect();
            ratios.sort_by(f64::total_cmp);
            // The integral of 1/r + r - 1 + mu^2, where mu = c - 1 / (alpha r).
            let c = 1.0 + 1.0 / alpha;
            let integral = |r: f64| {
                (1.0 - 2.0 * c / alpha) * r.ln() + r * (0.5 * r - 1.0 + c * c)
                    - 1.0 / (alpha * alpha * r)
            };
            let least = integral(1.0 / (1.0 + 2.0 * alpha));
            let whole = integral(1.0) - least;
            let distance = ratios
                .iter()
                .enumerate()
                .map(|(i, &r)| ((integral(r) - least) / whole - (i as f64 + 0.5) / N as f64).abs());
            let distance = distance.fold(0.0, f64::max);
            // The chance of more than this is 1e-6.
            assert!(
                distance < 2.7 / (N as f64).sqrt(),
                "{energy} eV: {distance}"
            );
        }
    }

    /// The Compton sampler's trial density integrates to the inverse of its
    /// mean trial count, and its running integral over that matches the
    /// cosines drawn.
    #[test]
    fn compton_trial_density_matches_the_sampler() {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        let mut rng = StdRng::seed_from_u64(9);
        let fe = get_or_load_element("Fe", &yamc_test_path("Fe.arrow")).unwrap();
        let cuts = [-0.9, -0.5, 0.0, 0.5, 0.9, 0.99];
        for energy in [5.0e3, 3.0e4, 1.0e5, 1.0e6] {
            let alpha = energy / MASS_ELECTRON_EV;
            // The density's running integral, midpoint rule on a fine grid.
            let m = 400_000;
            let h = 2.0 / m as f64;
            let mut running = vec![0.0; m + 1];
            for k in 0..m {
                running[k + 1] =
                    running[k] + fe.compton_trial_density(alpha, -1.0 + (k as f64 + 0.5) * h) * h;
            }
            let accept = running[m];
            let samples = 400_000;
            let mut trials = 0u64;
            let mut below = [0usize; 6];
            for _ in 0..samples {
                let (_, mu, t) = fe.compton_angle(alpha, &mut rng);
                trials += u64::from(t);
                for (b, &c) in below.iter_mut().zip(&cuts) {
                    *b += usize::from(mu < c);
                }
            }
            let mean_trials = trials as f64 / samples as f64;
            assert!(
                (accept * mean_trials - 1.0).abs() < 6e-3,
                "at {energy} eV: integral {accept}, mean trials {mean_trials}"
            );
            for (&b, &c) in below.iter().zip(&cuts) {
                let want = running[((c + 1.0) / h).round() as usize] / accept;
                let got = b as f64 / samples as f64;
                assert!(
                    (got - want).abs() < 4e-3,
                    "at {energy} eV: P(mu < {c}) {got} vs {want}"
                );
            }
        }
    }

    /// Samples against the exact cumulative distribution, by the largest distance
    /// between the two.
    #[test]
    fn rayleigh_samples_follow_the_form_factor() {
        use rand::SeedableRng;
        const N: usize = 200_000;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        for name in ["Li", "Fe"] {
            let element =
                get_or_load_element(name, &yamc_test_path(&format!("{name}.arrow"))).unwrap();
            let Tabulated1D::Tabulated1D { x: t, y: f, .. } = &element.coherent_int_form_factor;
            for energy in [1.0e3, 2.0e4, 1.0e5, 1.0e6, 1.4e7] {
                let alpha = energy / MASS_ELECTRON_EV;
                let t_max = (MASS_ELECTRON_EV / PLANCK_C * alpha).powi(2);
                let mut drawn: Vec<f64> = (0..N)
                    .map(|_| 0.5 * (1.0 - element.rayleigh_scatter(alpha, &mut rng)) * t_max)
                    .collect();
                drawn.sort_by(f64::total_cmp);
                // The integral of (1 + mu^2) / 2 over the form factor, bin by bin: the
                // form factor is even in a bin, so its weight there is a cubic.
                let weight = |t: f64| t - t * t / t_max + 2.0 / 3.0 * t * t * t / (t_max * t_max);
                let mut before = vec![0.0; t.len()];
                for k in 1..t.len() {
                    let slope = (f[k] - f[k - 1]) / (t[k] - t[k - 1]);
                    before[k] = before[k - 1] + slope * (weight(t[k]) - weight(t[k - 1]));
                }
                let integral = |x: f64| {
                    let k = t.partition_point(|&t| t <= x).clamp(1, t.len() - 1);
                    let slope = (f[k] - f[k - 1]) / (t[k] - t[k - 1]);
                    before[k - 1] + slope * (weight(x) - weight(t[k - 1]))
                };
                let whole = integral(t_max);
                let distance = drawn
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (integral(t) / whole - (i as f64 + 0.5) / N as f64).abs());
                let distance = distance.fold(0.0, f64::max);
                // The chance of more than this is 1e-6.
                assert!(
                    distance < 2.7 / (N as f64).sqrt(),
                    "{name} at {energy} eV: {distance}"
                );
            }
        }
    }

    #[test]
    fn test_compton_angle_fe() {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        let mut rng = StdRng::seed_from_u64(42);

        let fe = get_or_load_element("Fe", &yamc_test_path("Fe.arrow")).unwrap();

        // At 1 MeV: alpha ≈ 1.957
        let energy = 1_000_000.0;
        let alpha = energy / MASS_ELECTRON_EV;
        let n = 5000;
        let mut sum_alpha_out = 0.0;

        for _ in 0..n {
            let (alpha_out, mu, _) = fe.compton_angle(alpha, &mut rng);
            assert!(alpha_out > 0.0, "alpha_out must be positive");
            assert!(
                alpha_out <= alpha,
                "Compton: E_out must be <= E_in ({alpha_out} > {alpha})"
            );
            assert!((-1.0..=1.0).contains(&mu), "mu ({mu}) out of range");
            sum_alpha_out += alpha_out;
        }

        // Mean energy loss should be reasonable (not 0, not all energy)
        let mean_alpha_out = sum_alpha_out / n as f64;
        assert!(
            mean_alpha_out < alpha,
            "Mean Compton outgoing energy should be less than incoming"
        );
        assert!(
            mean_alpha_out > 0.1 * alpha,
            "Mean Compton outgoing energy should retain significant fraction"
        );

        // At high energy (10 MeV, alpha ≈ 19.6), scattering should be forward-peaked
        let alpha_high = 10_000_000.0 / MASS_ELECTRON_EV;
        let mut forward_count = 0;
        for _ in 0..n {
            let (_, mu, _) = fe.compton_angle(alpha_high, &mut rng);
            if mu > 0.0 {
                forward_count += 1;
            }
        }
        let forward_frac = forward_count as f64 / n as f64;
        assert!(
            forward_frac > 0.5,
            "Compton at 10 MeV should be forward-peaked, got {forward_frac}"
        );
    }

    #[test]
    fn test_isotropic_direction() {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        let mut rng = StdRng::seed_from_u64(42);

        let n = 5000;
        let mut sum = [0.0_f64; 3];
        for _ in 0..n {
            let dir = isotropic_direction(&mut rng);
            // Check unit vector
            let mag = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            assert!(
                (mag - 1.0).abs() < 1e-12,
                "Direction should be unit vector, got magnitude {mag}"
            );
            sum[0] += dir[0];
            sum[1] += dir[1];
            sum[2] += dir[2];
        }
        // Mean should be near zero for isotropic distribution
        for (i, &component) in sum.iter().enumerate() {
            let mean = component / n as f64;
            assert!(
                mean.abs() < 0.1,
                "Mean direction component {i} should be ~0, got {mean}"
            );
        }
    }

    /// A shell whose cross section is one barn, whose logarithm is zero, is open.
    #[test]
    fn a_shell_of_one_barn_is_open() {
        let mut shell = shell_with(10.0, Vec::new());
        shell.threshold = 1;
        shell.cross_section = vec![0.0, 0.0, 2.0_f64.ln()];
        let table = ShellCrossSections::new(&[shell], 4);
        assert_eq!(table.open_at(0, 0.5).count(), 0);
        assert_eq!(table.open_at(1, 0.5).collect::<Vec<_>>(), [(0, 1.0)]);
        let half = table.open_at(2, 0.5).next().unwrap();
        assert!((half.1 - 2.0_f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn test_sample_photoelectric_subshell_fe() {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        let mut rng = StdRng::seed_from_u64(42);

        let fe = get_or_load_element("Fe", &yamc_test_path("Fe.arrow")).unwrap();

        // At 100 keV, photoelectric effect is significant for Fe
        let xs = fe.calculate_xs(100_000.0);
        assert!(
            xs.photoelectric > 0.0,
            "Photoelectric XS should be positive at 100 keV"
        );

        let n = 5000;
        let mut shell_counts = vec![0usize; fe.shells.len()];
        for _ in 0..n {
            let i_shell = fe.sample_photoelectric_subshell(&xs, &mut rng);
            assert!(
                i_shell < fe.shells.len(),
                "Shell index {i_shell} out of range"
            );
            shell_counts[i_shell] += 1;
        }

        // K-shell (index 0) should be sampled most frequently at 100 keV
        // because K-shell has the largest photoelectric XS above its threshold
        let k_frac = shell_counts[0] as f64 / n as f64;
        assert!(
            k_frac > 0.5,
            "K-shell should dominate at 100 keV, got fraction {k_frac}"
        );

        // All sampled shells should be valid
        let total_sampled: usize = shell_counts.iter().sum();
        assert_eq!(total_sampled, n);
    }

    #[test]
    fn test_atomic_relaxation_fe() {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        let mut rng = StdRng::seed_from_u64(42);

        let fe = get_or_load_element("Fe", &yamc_test_path("Fe.arrow")).unwrap();

        // Trigger relaxation from K-shell vacancy at 100 keV
        let energy = 100_000.0;
        let k_shell_idx = 0; // K shell is the first shell

        // Run many relaxation cascades to verify statistical properties
        let n = 2000;
        let mut total_photons = 0;
        let mut total_electrons = 0;
        let mut max_photon_energy = 0.0_f64;

        let mut secondaries = RelaxationProducts::new();
        for _ in 0..n {
            fe.atomic_relaxation(k_shell_idx, energy, 0.0, &mut secondaries, &mut rng);

            for &(e, dir, is_photon) in &secondaries {
                assert!(e > 0.0, "Secondary energy must be positive, got {e}");
                // Energy should not exceed K-shell binding energy
                assert!(
                    e <= fe.shells[k_shell_idx].binding_energy + 1.0,
                    "Secondary energy {e} exceeds K-shell binding energy {}",
                    fe.shells[k_shell_idx].binding_energy
                );
                // Direction should be unit vector
                let mag = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
                assert!((mag - 1.0).abs() < 1e-12, "Direction should be unit vector");

                if is_photon {
                    total_photons += 1;
                    max_photon_energy = max_photon_energy.max(e);
                } else {
                    total_electrons += 1;
                }
            }
        }

        // Should produce some fluorescent photons (K-alpha, K-beta X-rays)
        assert!(
            total_photons > 0,
            "Fe K-shell relaxation should produce fluorescent photons"
        );

        // A cascade emits SEVERAL Auger electrons, not one: the K vacancy's
        // non-radiative transition leaves two new vacancies, each of which
        // relaxes in turn. Every one of them is a bremsstrahlung source, which
        // is why the collision stops them all, and why the GPU kernel TTBs every
        // hop's Auger rather than just the first. Fe averages ~4.9 Augers per
        // K-shell cascade; assert well clear of 1 so a consumer that keeps only
        // the first is visibly wrong here.
        let mean_augers = total_electrons as f64 / n as f64;
        assert!(
            mean_augers > 2.0,
            "Fe K-shell cascade should emit several Auger electrons per cascade, got {mean_augers}"
        );
        // Max fluorescent photon energy should be near K-shell binding energy
        // (Fe K-alpha ~ 6.4 keV)
        assert!(
            max_photon_energy > 5000.0 && max_photon_energy < 8000.0,
            "Max fluorescent photon energy should be near Fe K-alpha (~6.4 keV), got {max_photon_energy}"
        );

        // Test threshold: if incident energy < binding energy, no relaxation
        fe.atomic_relaxation(k_shell_idx, 1.0, 0.0, &mut secondaries, &mut rng);
        assert!(
            secondaries.is_empty(),
            "No relaxation when energy < binding energy, and the buffer of the last cascade is cleared"
        );
    }

    /// Pruning the cascade at the photon cutoff keeps what the full cascade
    /// emits at or above it, in distribution: the same mean number of
    /// photons and of electrons per cascade, and the same mean energy in each.
    #[test]
    fn test_atomic_relaxation_cutoff_keeps_what_transport_sees() {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        let fe = get_or_load_element("Fe", &yamc_test_path("Fe.arrow")).unwrap();
        let (k_shell, energy, cutoff, n) = (0, 100_000.0, 1000.0, 40_000);
        // (photons, electrons, photon energy, electron energy) per cascade
        let tally = |c: f64, seed: u64| {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut t = [0.0_f64; 4];
            let mut secondaries = RelaxationProducts::new();
            for _ in 0..n {
                fe.atomic_relaxation(k_shell, energy, c, &mut secondaries, &mut rng);
                for &(e, _, is_photon) in &secondaries {
                    assert!(
                        e >= c,
                        "a pruned cascade emitted {e} eV, below its {c} eV cutoff"
                    );
                    if e < cutoff {
                        continue;
                    }
                    let i = if is_photon { 0 } else { 1 };
                    t[i] += 1.0;
                    t[i + 2] += e;
                }
            }
            t.map(|x| x / n as f64)
        };
        let full = tally(0.0, 7);
        let pruned = tally(cutoff, 8);
        // Fe's K cascade emits a K x-ray or a KLL Auger electron above a keV
        // and, below it, everything its L vacancies relax into.
        assert!(
            full[0] > 0.05 && full[1] > 0.5,
            "Fe K cascades above a keV: {full:?}"
        );
        for (i, what) in ["photons", "electrons", "photon eV", "electron eV"]
            .iter()
            .enumerate()
        {
            let rel = (pruned[i] - full[i]).abs() / full[i];
            assert!(
                rel < 0.04,
                "{what} per cascade above the cutoff: full {} pruned {}",
                full[i],
                pruned[i]
            );
        }
    }

    /// The element's Compton transfer fraction at `e`, interpolated in ln(E)
    /// as [`PhotonInteraction::calculate_xs`] interpolates it.
    fn bound_fraction(element: &PhotonInteraction, e: f64) -> f64 {
        let i = element.energy.partition_point(|x| *x <= e.ln()) - 1;
        let (lo, hi) = (element.energy[i], element.energy[i + 1]);
        let f = (e.ln() - lo) / (hi - lo);
        let t = &element.compton_transfer_fraction;
        t[i] + f * (t[i + 1] - t[i])
    }

    #[test]
    fn bound_transfer_fraction_is_klein_nishina_for_a_flat_scattering_function() {
        // With S(x, Z) = Z everywhere nothing is removed, and the quadrature
        // must give the free-electron fraction.
        let flat = Tabulated1D::Tabulated1D {
            x: vec![0.0, 1.0e12],
            y: vec![26.0, 26.0],
            breakpoints: Vec::new(),
            interpolation: Vec::new(),
        };
        let energies: Vec<f64> = [3.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8]
            .iter()
            .map(|e: &f64| e.ln())
            .collect();
        let f = bound_compton_transfer_fractions(&energies, &flat);
        for (ln_e, got) in energies.iter().zip(f) {
            let free = compton_energy_transfer_fraction(ln_e.exp() / MASS_ELECTRON_EV);
            assert!(
                (got / free - 1.0).abs() < 1e-7,
                "E = {:e} eV: {got} against {free}",
                ln_e.exp()
            );
        }
    }

    #[test]
    fn bound_transfer_fraction_exceeds_the_free_one_where_binding_matters() {
        let fe = get_or_load_element("Fe", yamc_test_path("Fe.arrow").as_str()).unwrap();
        assert_eq!(fe.compton_transfer_fraction.len(), fe.energy.len());
        let at = |e: f64| {
            let i = fe.energy.partition_point(|x| *x < e.ln());
            (
                fe.compton_transfer_fraction[i],
                compton_energy_transfer_fraction(fe.energy[i].exp() / MASS_ELECTRON_EV),
            )
        };
        // S(x, Z) removes the forward scatters, which transfer least.
        let (bound, free) = at(3.0e4);
        assert!(bound > 1.02 * free, "30 keV: {bound} against {free}");
        // At MeV the suppressed cone carries nothing.
        let (bound, free) = at(5.0e6);
        assert!(
            (bound / free - 1.0).abs() < 1e-3,
            "5 MeV: {bound} against {free}"
        );
    }

    #[test]
    fn compton_energy_transfer_fraction_matches_klein_nishina() {
        // Reference values from numerical integration of the
        // Klein-Nishina differential cross section (scipy quad,
        // agreement to ~1e-12). A wrong closed form can go negative below
        // ~400 keV (-1.78 at 50 keV), which these catch.
        const MEC2: f64 = crate::photon::MASS_ELECTRON_EV;
        let reference = [
            (1.0e3, 0.00195),
            (10.0e3, 0.01876),
            (50.0e3, 0.08071),
            (100.0e3, 0.13800),
            (200.0e3, 0.21635),
            (400.0e3, 0.30963),
            (1.0e6, 0.44004),
            (5.0e6, 0.62799),
            (14.0e6, 0.70581),
        ];
        for (energy, expected) in reference {
            let f = compton_energy_transfer_fraction(energy / MEC2);
            assert!(
                (f - expected).abs() < 5e-5,
                "f({energy:.1e} eV) = {f:.5}, expected {expected:.5}"
            );
            assert!(f > 0.0, "transfer fraction must be positive");
        }
        // Below a few keV the closed forms cancel to nothing; the exact
        // ratio, evaluated at 30 digits, is matched to 1e-9 relative from 1 eV
        // up to where the closed forms take over.
        let exact = [
            (1.0, 1.9569427583499484e-6),
            (5.0, 9.784_545_291_387_112e-6),
            (20.0, 3.913_565_387_794_837e-5),
            (50.0, 9.782_650_083_600_247e-5),
            (100.0, 1.956_109_040_865_999e-4),
            (200.0, 3.910_535_323_239_365e-4),
            (1.0e3, 1.9485639937605501e-3),
            (5.0e3, 9.578_801_548_344_198e-3),
            (1.0e4, 1.8763626088705454e-2),
        ];
        for (energy, expected) in exact {
            let f = compton_energy_transfer_fraction(energy / MEC2);
            assert!(
                (f / expected - 1.0).abs() < 1e-9,
                "f({energy} eV) = {f:e}, exact {expected:e}"
            );
        }
        // Continuous where the series hands over to the closed forms.
        let below = compton_energy_transfer_fraction(5e-2 * (1.0 - 1e-12));
        let above = compton_energy_transfer_fraction(5e-2);
        assert!((below / above - 1.0).abs() < 1e-9, "{below} vs {above}");
        // Monotonically increasing over the transport range.
        let mut last = 0.0;
        for i in 1..=140 {
            let e = 1.0e5 * i as f64;
            let f = compton_energy_transfer_fraction(e / MEC2);
            assert!(f > last, "not increasing at {e:.1e} eV");
            last = f;
        }
    }

    fn shell_with(binding: f64, transitions: Vec<Transition>) -> ElectronSubshell {
        ElectronSubshell {
            index_subshell: 0,
            binding_energy: binding,
            num_electrons: 2.0,
            threshold: 0,
            cross_section: Vec::new(),
            transitions: Transitions::new(transitions),
        }
    }

    #[test]
    fn compute_subshell_radiative_energy_matches_relaxation_cascade() {
        // Synthetic K/L/M shells pin the expected-value recursion against a
        // hand-computed cascade. A radiative transition
        // emits its photon `energy` and leaves a primary vacancy; an Auger
        // transition leaves primary + secondary vacancies and emits no photon; a
        // shell with no transitions emits its full binding energy. This mirrors
        // `atomic_relaxation` exactly so the KERMA coefficient equals the expected
        // analog deposit.
        let shells = vec![
            // 0 = K (binding 10000): 50% radiative K->L (photon 9000, L vacancy),
            //    50% Auger (L fills K, eject M => L and M vacancies, no photon).
            shell_with(
                10_000.0,
                vec![
                    Transition {
                        from: Some(1),
                        emits: Emitted::Photon,
                        energy: 9_000.0,
                        probability: 0.5,
                    },
                    Transition {
                        from: Some(1),
                        emits: Emitted::Electron(Some(2)),
                        energy: 8_900.0,
                        probability: 0.5,
                    },
                ],
            ),
            // 1 = L (binding 1000): radiative L->M (photon 900, M vacancy).
            shell_with(
                1_000.0,
                vec![Transition {
                    from: Some(2),
                    emits: Emitted::Photon,
                    energy: 900.0,
                    probability: 1.0,
                }],
            ),
            // 2 = M (binding 100): no transitions -> full binding emitted.
            shell_with(100.0, Vec::new()),
        ];

        let r = compute_subshell_radiative_energy(&shells);
        // R[M] = 100
        // R[L] = 900 + R[M] = 1000
        // R[K] = 0.5*(9000 + R[L]) + 0.5*(R[L] + R[M]) = 5000 + 550 = 5550
        assert!((r[2] - 100.0).abs() < 1e-9, "R[M] = {}", r[2]);
        assert!((r[1] - 1_000.0).abs() < 1e-9, "R[L] = {}", r[1]);
        assert!((r[0] - 5_550.0).abs() < 1e-9, "R[K] = {}", r[0]);
        // Radiative energy is non-negative and bounded by the shell binding energy.
        for (ri, s) in r.iter().zip(&shells) {
            assert!(*ri >= 0.0 && *ri <= s.binding_energy + 1e-9);
        }
    }

    #[test]
    fn compute_subshell_radiative_energy_untracked_primary() {
        // An electron from an untracked/valence shell: the
        // photon is still emitted but there is no further cascade.
        let shells = vec![shell_with(
            50.0,
            vec![Transition {
                from: None,
                emits: Emitted::Photon,
                energy: 50.0,
                probability: 1.0,
            }],
        )];
        let r = compute_subshell_radiative_energy(&shells);
        assert!((r[0] - 50.0).abs() < 1e-9, "R = {}", r[0]);
    }

    /// Photon data without atomic relaxation emits no fluorescence and no Auger
    /// electrons, so it must say so. The published fendl-3.2d photon set carries
    /// none while the local Fe fixture does, so the tests pass with relaxation
    /// while a downloaded element can run without it.
    ///
    /// Tested on the predicate rather than through a load, because no fixture is
    /// both heavy enough to warn about AND missing relaxation -- that pairing is
    /// exactly what reaches users and never reaches the suite.
    #[test]
    fn a_heavy_element_without_relaxation_warns() {
        for (name, z) in [("Fe", 26), ("W", 74), ("Pb", 82)] {
            let warning = relaxation_warning(name, "/cache/x.arrow", z, false)
                .unwrap_or_else(|| panic!("{name} (Z={z}) must warn"));
            assert!(warning.contains(name), "names the element: {warning}");
            assert!(warning.contains(&z.to_string()), "names Z: {warning}");
            assert!(
                warning.contains("/cache/x.arrow"),
                "names where it came from, which is how you tell which library: {warning}"
            );
        }
    }

    #[test]
    fn relaxation_present_never_warns() {
        for z in [1, 4, 11, 26, 92] {
            assert!(
                relaxation_warning("X", "/cache/x.arrow", z, true).is_none(),
                "Z={z} carries relaxation, so there is nothing to say"
            );
        }
    }

    /// Light elements legitimately ship without relaxation, so warning about them
    /// would be noise. The threshold is where the K edge clears the default 1 keV
    /// transport cutoff: sodium at 1.07 keV, neon at 0.87.
    #[test]
    fn light_elements_without_relaxation_are_silent() {
        for z in [1, 2, 3, 4, 9, 10] {
            assert!(
                relaxation_warning("X", "/cache/x.arrow", z, false).is_none(),
                "Z={z} is below the cutoff-relevant threshold and must stay quiet"
            );
        }
        assert!(
            relaxation_warning("Na", "/cache/x.arrow", 11, false).is_some(),
            "sodium is the first element whose K edge clears 1 keV"
        );
    }

    /// The flag on data as PUBLISHED, not as fixtured.
    ///
    /// The local `Fe.arrow` fixture carries relaxation whatever the published
    /// data does, so a fixture assertion passes against data no user ever
    /// loads. This one goes to the origin.
    ///
    /// Ignored by default because it downloads. Run:
    ///   cargo test -p yamc-element --features download-tls -- --ignored downloaded
    #[cfg(feature = "download")]
    #[test]
    #[ignore]
    fn a_downloaded_mid_z_element_carries_relaxation() {
        // Tungsten rather than iron: `get_or_load_element` keys the global store
        // on the element NAME, so asking for "Fe" would hand back whatever the
        // fixture tests already registered and prove nothing about the origin.
        // W is a mid-Z element that no fixture loads.
        let w = get_or_load_element("W", "endf-b8.1").expect("download W from endf-b8.1");
        assert_eq!(w.atomic_number, 74);
        assert!(
            w.has_atomic_relaxation,
            "endf-b8.1 W must publish atomic relaxation; without it the photoelectric \
             path emits no fluorescence and no Auger electrons"
        );
        assert!(
            w.shells.iter().any(|s| s.binding_energy > 0.0),
            "relaxation with all-zero binding energies is the shape the published \
             fendl-3.2d set has, and is not relaxation"
        );
        assert!(
            w.subshell_radiative_energy.iter().any(|&r| r > 0.0),
            "at least the K shell must carry positive fluorescence energy"
        );
        assert!(
            relaxation_warning("W", "p", w.atomic_number, w.has_atomic_relaxation).is_none(),
            "and therefore nothing to warn about"
        );
    }

    /// The two fixtures that exist, as a guard that the real flag still lines up
    /// with the predicate: Fe carries relaxation, Be does not and is light.
    #[test]
    fn the_fixtures_agree_with_the_predicate() {
        let fe = get_or_load_element("Fe", yamc_test_path("Fe.arrow").as_str()).unwrap();
        assert!(
            fe.has_atomic_relaxation,
            "the Fe fixture carries relaxation"
        );
        assert!(
            relaxation_warning("Fe", "p", fe.atomic_number, fe.has_atomic_relaxation).is_none()
        );

        let be = get_or_load_element("Be", yamc_test_path("Be.arrow").as_str()).unwrap();
        assert!(!be.has_atomic_relaxation, "the Be fixture carries none");
        assert!(
            relaxation_warning("Be", "p", be.atomic_number, be.has_atomic_relaxation).is_none(),
            "Be is Z=4, so its absence is expected rather than a gap"
        );
    }

    #[test]
    fn photoelectric_heating_subtracts_transported_fluorescence() {
        // End-to-end on Fe: the photoelectric photon-KERMA coefficient must
        // subtract the fluorescence energy that atomic_relaxation banks and
        // transports, leaving it strictly below the "full incident energy"
        // value wherever photoelectric contributes.
        let fe = get_or_load_element("Fe", yamc_test_path("Fe.arrow").as_str()).unwrap();
        assert!(fe.has_atomic_relaxation);
        assert_eq!(fe.subshell_radiative_energy.len(), fe.shells.len());

        // Every R_s is non-negative and bounded by the shell binding energy; at
        // least one (the K shell, ~6.4 keV fluorescence) is strictly positive.
        let mut any_positive = false;
        for (ri, s) in fe.subshell_radiative_energy.iter().zip(&fe.shells) {
            assert!(
                *ri >= 0.0 && *ri <= s.binding_energy + 1.0,
                "R = {ri}, binding = {}",
                s.binding_energy
            );
            any_positive |= *ri > 0.0;
        }
        assert!(any_positive, "Fe should have positive fluorescence energy");

        // Just above the Fe K-edge (~7.11 keV) photoelectric dominates, so the
        // fluorescence subtraction must lower the heating below the full-E value.
        let e = 8_000.0;
        let micro = fe.calculate_xs(e);
        let full_e_heating = e * micro.photoelectric
            + e * bound_fraction(&fe, e) * micro.incoherent
            + (e - 2.0 * MASS_ELECTRON_EV).max(0.0) * micro.pair_production;
        assert!(micro.heating > 0.0, "heating must stay positive");
        assert!(
            micro.heating < full_e_heating,
            "corrected heating {} should be below full-E {}",
            micro.heating,
            full_e_heating
        );
    }

    #[test]
    fn compton_heating_subtracts_shell_fluorescence() {
        // A Compton event ionizes a shell, then relaxes + transports its
        // fluorescence, so the Compton KERMA term must subtract that fluorescence
        // (the Compton analogue of the photoelectric correction).
        let fe = get_or_load_element("Fe", yamc_test_path("Fe.arrow").as_str()).unwrap();
        assert!(fe.has_atomic_relaxation);

        // compton_radiative_energy is the mean per-shell R_s over the electrons.
        // Positive for Fe (has K fluorescence) and bounded by the K binding energy.
        assert!(
            fe.compton_radiative_energy > 0.0,
            "Fe should have positive Compton fluorescence energy"
        );
        let k_binding = fe
            .shells
            .iter()
            .map(|s| s.binding_energy)
            .fold(0.0_f64, f64::max);
        assert!(fe.compton_radiative_energy <= k_binding + 1.0);

        // Independently recompute and confirm it matches the loader.
        let shells = fe.compton.shells().iter();
        let expected: f64 = shells
            .map(|s| s.electrons / 26.0 * fe.subshell_radiative_energy[s.vacancy.unwrap()])
            .sum();
        assert!(
            (fe.compton_radiative_energy - expected).abs() < 1e-12,
            "loader {} != recomputed {}",
            fe.compton_radiative_energy,
            expected
        );

        // At ~1 MeV Compton dominates; the fluorescence subtraction must lower the
        // heating below the un-subtracted value, and the gap must reflect the
        // Compton (not only photoelectric) deficit.
        let e = 1.0e6;
        let micro = fe.calculate_xs(e);
        let uncorrected = e * micro.photoelectric
            + e * bound_fraction(&fe, e) * micro.incoherent
            + (e - 2.0 * MASS_ELECTRON_EV).max(0.0) * micro.pair_production;
        assert!(micro.heating > 0.0);
        assert!(
            micro.heating < uncorrected,
            "corrected heating {} should be below un-subtracted {}",
            micro.heating,
            uncorrected
        );
        // The Compton deficit alone (incoherent * compton_radiative_energy) is a
        // real, positive part of the gap.
        assert!(micro.incoherent * fe.compton_radiative_energy > 0.0);
    }
}
