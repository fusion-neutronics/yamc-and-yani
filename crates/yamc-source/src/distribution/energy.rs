use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};

use super::check_finite;

/// Build Vose alias tables for O(1) weighted sampling over `weights`.
///
/// `weights` are normalized internally (only their relative values matter), so
/// callers may pass unnormalized probabilities. Returns `(alias, prob_scaled)`
/// indexed by bin. Callers must ensure `weights` is non-empty with a positive
/// sum.
///
/// Vose's improvement to Walker's alias method:
/// - Walker, A.J. (1977). "An Efficient Method for Generating Discrete Random
///   Variables with General Distributions", ACM TOMS 3(3), 253-256.
/// - Vose, M.D. (1991). "A Linear Algorithm for Generating Random Numbers with
///   a Given Distribution", IEEE Trans. Softw. Eng. 17(9), 972-975.
fn build_alias_tables(weights: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let n = weights.len();
    let total: f64 = weights.iter().sum();
    // Normalize and scale by n.
    let scaled: Vec<f64> = weights.iter().map(|&p| p / total * n as f64).collect();

    let mut alias = vec![0usize; n];
    let mut prob_scaled = scaled.clone();

    // Separate into small and large based on the 1.0 threshold.
    let mut small: Vec<usize> = Vec::new();
    let mut large: Vec<usize> = Vec::new();
    for (i, &p) in scaled.iter().enumerate() {
        if p < 1.0 {
            small.push(i);
        } else {
            large.push(i);
        }
    }

    while let (Some(j), Some(k)) = (small.pop(), large.pop()) {
        alias[j] = k;
        prob_scaled[k] += prob_scaled[j] - 1.0;
        if prob_scaled[k] < 1.0 {
            small.push(k);
        } else {
            large.push(k);
        }
    }

    (alias, prob_scaled)
}

/// Discrete energy distribution using the alias method for O(1) sampling.
///
/// Uses Vose's improvement to Walker's alias method:
/// - Walker, A.J. (1977). "An Efficient Method for Generating Discrete Random
///   Variables with General Distributions", ACM TOMS 3(3), 253-256.
/// - Vose, M.D. (1991). "A Linear Algorithm for Generating Random Numbers with
///   a Given Distribution", IEEE Trans. Softw. Eng. 17(9), 972-975.
///
/// A model file is read through [`Discrete::new`], so its energies and
/// probabilities are checked as a constructed one's are, and the alias tables
/// are rebuilt from them rather than trusted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "DiscreteData")]
pub struct Discrete {
    // Energy values
    energies: Vec<f64>,

    // Probability for each energy
    probabilities: Vec<f64>,

    // Alias table for O(1) sampling (from DiscreteIndex)
    alias: Vec<usize>,

    // Normalized probabilities scaled by n
    prob_scaled: Vec<f64>,
}

impl Discrete {
    /// Create a new discrete distribution with energies and probabilities
    /// Probabilities will be automatically normalized
    pub fn new(energies: Vec<f64>, probabilities: Vec<f64>) -> Result<Self, String> {
        if energies.is_empty() {
            return Err("Energies vector cannot be empty".to_string());
        }
        if energies.len() != probabilities.len() {
            return Err(format!(
                "Energies and probabilities must have same length (got {} and {})",
                energies.len(),
                probabilities.len()
            ));
        }
        for (i, &energy) in energies.iter().enumerate() {
            check_finite(&format!("Discrete energies[{i}]"), energy)?;
        }
        // A NaN probability passes the checks below, since every comparison
        // with a NaN is false, and would make every alias weight NaN.
        if let Some(i) = probabilities.iter().position(|p| !p.is_finite()) {
            return Err(format!(
                "Discrete probabilities[{i}] must be a finite number (got {})",
                probabilities[i]
            ));
        }
        if let Some(i) = probabilities.iter().position(|&p| p < 0.0) {
            return Err(format!(
                "Discrete probabilities[{i}] is {}: probabilities cannot be negative",
                probabilities[i]
            ));
        }
        if probabilities.iter().all(|&p| p == 0.0) {
            return Err("At least one probability must be non-zero".to_string());
        }

        let mut dist = Self {
            energies,
            probabilities,
            alias: Vec::new(),
            prob_scaled: Vec::new(),
        };

        dist.init_alias();
        Ok(dist)
    }

    /// Initialize alias tables using Vose's algorithm.
    fn init_alias(&mut self) {
        let (alias, prob_scaled) = build_alias_tables(&self.probabilities);
        self.alias = alias;
        self.prob_scaled = prob_scaled;
    }

    /// Sample an energy value using O(1) alias method
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let n = self.energies.len();

        if n == 1 {
            return self.energies[0];
        }

        // Sample bin using alias method
        let u: f64 = rng.random::<f64>();
        let bin = (u * n as f64).floor() as usize;
        let bin = bin.min(n - 1); // Safety check

        let xi: f64 = rng.random::<f64>();
        let selected_bin = if xi < self.prob_scaled[bin] {
            bin
        } else {
            self.alias[bin]
        };

        self.energies[selected_bin]
    }

    /// Get the energies in this distribution
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Get the probabilities in this distribution
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }
}

/// What a model file holds for a [`Discrete`]: the alias tables it also
/// holds are rebuilt rather than read.
#[derive(Deserialize)]
struct DiscreteData {
    energies: Vec<f64>,
    probabilities: Vec<f64>,
}

impl TryFrom<DiscreteData> for Discrete {
    type Error = String;

    fn try_from(data: DiscreteData) -> Result<Self, String> {
        Discrete::new(data.energies, data.probabilities)
    }
}

/// Histogram (piecewise-constant) energy distribution.
///
/// `boundaries` are `n + 1` strictly ascending bin edges in eV; `probabilities`
/// are `n` per-bin weights interpreted as probability MASS and normalized
/// internally (only their relative values matter, so a raw multigroup flux may
/// be passed directly). Sampling draws a bin in proportion to its mass via the
/// O(1) alias method, then a uniform energy within that bin.
///
/// A model file is read through [`Histogram::new`], so it is checked as a
/// constructed one is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "HistogramData")]
pub struct Histogram {
    // Bin edges (eV), length n + 1, strictly ascending.
    boundaries: Vec<f64>,

    // Per-bin probability mass (as supplied; normalized in the alias tables).
    probabilities: Vec<f64>,

    // Alias table over bins for O(1) sampling.
    alias: Vec<usize>,

    // Normalized probabilities scaled by n.
    prob_scaled: Vec<f64>,
}

impl Histogram {
    /// Create a histogram energy distribution. `probabilities` are normalized
    /// internally; only their relative values matter.
    pub fn new(boundaries: Vec<f64>, probabilities: Vec<f64>) -> Result<Self, String> {
        if probabilities.is_empty() {
            return Err("Histogram must have at least one bin".to_string());
        }
        if boundaries.len() != probabilities.len() + 1 {
            return Err(format!(
                "Histogram needs one more boundary than probabilities (got {} boundaries and {} probabilities)",
                boundaries.len(),
                probabilities.len()
            ));
        }
        // Ahead of the ascending check, which a NaN passes: every comparison
        // against a NaN is false, so `w[1] <= w[0]` says nothing about one.
        // Such a boundary would reach the multigroup collapse, where it
        // produces a NaN group average, a NaN reaction rate, and an inventory
        // of NaNs with no error anywhere along the way.
        if let Some(i) = boundaries.iter().position(|e| !e.is_finite()) {
            return Err(format!(
                "Histogram boundary {i} is {}, not a finite energy",
                boundaries[i]
            ));
        }
        if boundaries.windows(2).any(|w| w[1] <= w[0]) {
            return Err("Histogram boundaries must be strictly ascending".to_string());
        }
        // Zero is a real lowest edge: SCALE-252 and SHEM-361 start there.
        if boundaries[0] < 0.0 {
            return Err(format!(
                "Histogram boundary 0 is {}: an energy cannot be negative",
                boundaries[0]
            ));
        }
        // Same hole, same reason: `p < 0.0` is false for a NaN.
        if let Some(i) = probabilities.iter().position(|p| !p.is_finite()) {
            return Err(format!(
                "Histogram probability {i} is {}, not a finite value",
                probabilities[i]
            ));
        }
        if probabilities.iter().any(|&p| p < 0.0) {
            return Err("Histogram probabilities cannot be negative".to_string());
        }
        if probabilities.iter().all(|&p| p == 0.0) {
            return Err("At least one Histogram probability must be non-zero".to_string());
        }

        let (alias, prob_scaled) = build_alias_tables(&probabilities);
        Ok(Self {
            boundaries,
            probabilities,
            alias,
            prob_scaled,
        })
    }

    /// Sample an energy: pick a bin by mass (alias method), then draw uniformly
    /// within that bin.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let n = self.probabilities.len();
        let bin = if n == 1 {
            0
        } else {
            let u: f64 = rng.random::<f64>();
            let b = ((u * n as f64).floor() as usize).min(n - 1);
            let xi: f64 = rng.random::<f64>();
            if xi < self.prob_scaled[b] {
                b
            } else {
                self.alias[b]
            }
        };
        let lo = self.boundaries[bin];
        let hi = self.boundaries[bin + 1];
        lo + rng.random::<f64>() * (hi - lo)
    }

    /// The bin boundaries (eV), length `n + 1`.
    pub fn boundaries(&self) -> &[f64] {
        &self.boundaries
    }

    /// The per-bin probabilities, as supplied (before normalization).
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }
}

/// What a model file holds for a [`Histogram`]: the alias tables it also
/// holds are rebuilt rather than read.
#[derive(Deserialize)]
struct HistogramData {
    boundaries: Vec<f64>,
    probabilities: Vec<f64>,
}

impl TryFrom<HistogramData> for Histogram {
    type Error = String;

    fn try_from(data: HistogramData) -> Result<Self, String> {
        Histogram::new(data.boundaries, data.probabilities)
    }
}

/// Uniform energy distribution
///
/// A model file is read through [`Uniform::new`], so it is checked as a
/// constructed one is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "UniformData")]
pub struct Uniform {
    // Lower bound
    a: f64,

    // Upper bound
    b: f64,
}

impl Uniform {
    /// Create a new uniform distribution with lower and upper bounds
    pub fn new(a: f64, b: f64) -> Result<Self, String> {
        // Named as the Python constructor names them, `Uniform(low, high)`.
        check_finite("Uniform low", a)?;
        check_finite("Uniform high", b)?;
        if a >= b {
            return Err(format!(
                "Lower bound must be less than upper bound (got a={a}, b={b})"
            ));
        }

        Ok(Self { a, b })
    }

    /// Sample an energy value uniformly between a and b
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        // a + rand * (b - a)
        self.a + rng.random::<f64>() * (self.b - self.a)
    }

    /// Get the lower bound
    pub fn a(&self) -> f64 {
        self.a
    }

    /// Get the upper bound
    pub fn b(&self) -> f64 {
        self.b
    }
}

#[derive(Deserialize)]
struct UniformData {
    a: f64,
    b: f64,
}

impl TryFrom<UniformData> for Uniform {
    type Error = String;

    fn try_from(data: UniformData) -> Result<Self, String> {
        Uniform::new(data.a, data.b)
    }
}

/// Normal (Gaussian) energy distribution
///
/// A model file is read through [`Normal::new`], so it is checked as a
/// constructed one is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "NormalData")]
pub struct Normal {
    /// Mean energy in eV
    mean_val: f64,
    /// Standard deviation in eV
    standard_deviation: f64,
}

impl Normal {
    /// Create a new normal distribution with mean and standard deviation
    pub fn new(mean_val: f64, standard_deviation: f64) -> Result<Self, String> {
        // Named as the Python constructor names them, `Normal(mean, standard_deviation)`.
        // A NaN standard deviation would pass the check below.
        check_finite("Normal mean", mean_val)?;
        check_finite("Normal standard_deviation", standard_deviation)?;
        if standard_deviation <= 0.0 {
            return Err(format!(
                "Standard deviation must be positive (got {})",
                standard_deviation
            ));
        }
        Ok(Self {
            mean_val,
            standard_deviation,
        })
    }

    /// Sample an energy value using Marsaglia's polar method
    /// Uses Marsaglia's polar method
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        loop {
            let x: f64 = 2.0 * rng.random::<f64>() - 1.0;
            let y: f64 = 2.0 * rng.random::<f64>() - 1.0;
            let r2 = x * x + y * y;
            if r2 > 0.0 && r2 < 1.0 {
                let z = (-2.0 * r2.ln() / r2).sqrt();
                return self.mean_val + self.standard_deviation * z * x;
            }
        }
    }

    /// Get the mean energy
    pub fn mean_val(&self) -> f64 {
        self.mean_val
    }

    /// Get the standard deviation
    pub fn standard_deviation(&self) -> f64 {
        self.standard_deviation
    }
}

#[derive(Deserialize)]
struct NormalData {
    mean_val: f64,
    standard_deviation: f64,
}

impl TryFrom<NormalData> for Normal {
    type Error = String;

    fn try_from(data: NormalData) -> Result<Self, String> {
        Normal::new(data.mean_val, data.standard_deviation)
    }
}

/// Fusion reactant types
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FusionReactants {
    /// D(d,n)³He reaction
    DD,
    /// T(d,n)α reaction
    DT,
}

impl FusionReactants {
    /// The neutron energy (eV) when the reactants meet at rest: two-body
    /// kinematics, relativistic and with nuclear masses,
    /// `E_n = (M² + m_n² - m_3²) / 2M - m_n` with `M = m_1 + m_2`. The
    /// non-relativistic `m_3 / (m_3 + m_n) Q` is 20.5 keV high for DT, as large
    /// as the thermal shift Ballabio's fit then adds at 5 keV.
    fn energy_at_rest(self) -> f64 {
        // Atomic masses in amu (AME2020), less the electrons (CODATA 2018).
        const ELECTRON: f64 = 5.485_799_090_65e-4;
        const NEUTRON: f64 = 1.008_664_915_95;
        const DEUTERON: f64 = 2.014_101_778_12 - ELECTRON;
        const TRITON: f64 = 3.016_049_281_99 - ELECTRON;
        const HELION: f64 = 3.016_029_322_65 - 2.0 * ELECTRON;
        const ALPHA: f64 = 4.002_603_254_13 - 2.0 * ELECTRON;
        const EV_PER_AMU: f64 = 931_494_103.72;

        let (partner, product) = match self {
            Self::DD => (DEUTERON, HELION),
            Self::DT => (TRITON, ALPHA),
        };
        let [m, neutron, product] =
            [DEUTERON + partner, NEUTRON, product].map(|mass| mass * EV_PER_AMU);
        (m * m + neutron * neutron - product * product) / (2.0 * m) - neutron
    }

    /// Ballabio's `ω₀` (keV^½), and the fits for the shift of the peak (keV)
    /// and for the relative correction to the width.
    fn thermal_fits(self) -> (f64, ThermalFit, ThermalFit) {
        match self {
            Self::DD => (
                82.542,
                ThermalFit {
                    cool: [4.69515, -0.040729, 0.47, 0.81844],
                    hot: [18.225, 2.1525],
                },
                ThermalFit {
                    cool: [1.7013e-3, 0.16888, 0.49, 7.9460e-4],
                    hot: [8.4619e-3, 8.3241e-4],
                },
            ),
            Self::DT => (
                177.259,
                ThermalFit {
                    cool: [5.30509, 2.4736e-3, 1.84, 1.3818],
                    hot: [37.771, 0.92181],
                },
                ThermalFit {
                    cool: [5.1068e-4, 7.6223e-3, 1.78, 8.7691e-5],
                    hot: [2.0199e-3, 5.9501e-5],
                },
            ),
        }
    }
}

/// How a property of the neutron peak grows with the ion temperature, in the
/// one form Ballabio et al. fit to both of them.
struct ThermalFit {
    /// `α₁` to `α₄` of table III, up to 40 keV.
    cool: [f64; 4],
    /// The straight line of table IV, from there to 100 keV.
    hot: [f64; 2],
}

impl ThermalFit {
    /// The fit at an ion temperature of `t` keV.
    fn at(&self, t: f64) -> f64 {
        if t > 40.0 {
            let [offset, slope] = self.hot;
            return offset + slope * t;
        }
        let [rise, bend, power, slope] = self.cool;
        let root = t.cbrt();
        slope * t + rise * root * root / (1.0 + bend * t.powf(power))
    }
}

/// The energy distribution of the neutrons from a fusion plasma whose ions
/// have a Maxwellian velocity distribution, as a Gaussian.
///
/// Its mean is the neutron energy for reactants at rest plus a thermal shift,
/// and its full width at half maximum is `ω₀ (1 + δ) √T`. The shift and `δ`
/// are the relativistic fits of L. Ballabio, J. Källne and G. Gorini,
/// Nucl. Fusion 38 (1998) 1723, doi:10.1088/0029-5515/38/11/310.
///
/// # Arguments
/// * `ion_temp` - Ion temperature in eV (above 0, up to 100 keV)
/// * `reactants` - Fusion reactant type (DD or DT)
pub fn fusion_neutron_spectrum(
    ion_temp: f64,
    reactants: FusionReactants,
) -> Result<Normal, String> {
    if !(0.0..=100.0e3).contains(&ion_temp) {
        return Err(format!(
            "Ion temperature must be between 0 and 100 keV (got {ion_temp} eV)"
        ));
    }
    if ion_temp == 0.0 {
        return Err("Ion temperature must be positive".to_string());
    }

    let t = ion_temp / 1.0e3;
    let (width_at_1_kev, shift, widening) = reactants.thermal_fits();
    let full_width = width_at_1_kev * t.sqrt() * (1.0 + widening.at(t));
    // A Gaussian falls to half its height at √(2 ln 2) standard deviations.
    let half_height = (2.0 * std::f64::consts::LN_2).sqrt();
    Normal::new(
        reactants.energy_at_rest() + 1.0e3 * shift.at(t),
        1.0e3 * full_width / (2.0 * half_height),
    )
}
