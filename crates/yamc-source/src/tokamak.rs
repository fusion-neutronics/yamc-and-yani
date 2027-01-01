//! Parametric tokamak plasma source.
//!
//! Turns a plasma shape ([`TokamakShape`]: major and minor radius,
//! elongation, triangularity and Shafranov factor), a confinement mode and
//! the ion density / temperature profiles into a set of sources that
//! reproduce the neutron emission of a tokamak plasma.
//!
//! The shape and profile models follow Fausser et al., "Tokamak D-T neutron
//! source models for different plasma physics confinement modes", Fus. Eng.
//! Des. 87 (2012) 787, doi:10.1016/j.fusengdes.2012.02.025 -- the same models
//! the `openmc-plasma-source` package implements, with the same parameter
//! names and units, so the two can be compared. They differ in how the shape
//! is given: `openmc-plasma-source` takes its five parameters as separate
//! arguments, where here they make up a [`TokamakShape`], as a stellarator's
//! make up a [`StellaratorShape`](crate::stellarator::StellaratorShape).
//!
//! The density and temperature depend only on the minor radius, so the flux
//! surfaces of the shape are surfaces of constant emission.
//! [`crate::flux_shell`] samples neutrons between them.

use std::f64::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

use crate::distribution::check_finite;
use crate::distribution::energy::FusionReactants;
use crate::flux_shell::{shell_sources, PlasmaShape};
use crate::source::Source;

/// Radial shells the plasma is split into, each one source per reaction.
const SHELLS: usize = 200;
/// Poloidal points on a flux surface for its volume and peak.
const POLOIDAL_POINTS: usize = 256;
/// Allowance on the peak for what lies between those points and between the
/// surfaces of a shell.
const PEAK_MARGIN: f64 = 1.01;

/// Plasma confinement mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfinementMode {
    /// Low confinement: a single parabolic profile with no pedestal.
    L,
    /// High confinement: a pedestal profile.
    H,
    /// Advanced confinement: the same profile shape as [`ConfinementMode::H`].
    A,
}

impl ConfinementMode {
    /// Parse the one-letter mode name used by the Python API.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "L" => Ok(Self::L),
            "H" => Ok(Self::H),
            "A" => Ok(Self::A),
            other => Err(format!(
                "mode must be one of \"L\", \"H\" or \"A\" (got {other:?})"
            )),
        }
    }
}

/// A fuel ion species.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FuelIon {
    Deuterium,
    Tritium,
}

impl FuelIon {
    /// Parse the one-letter species name used by the Python API.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "D" => Ok(Self::Deuterium),
            "T" => Ok(Self::Tritium),
            other => Err(format!(
                "fuel species must be \"D\" or \"T\" (got {other:?})"
            )),
        }
    }
}

/// Maxwellian-averaged fusion reactivity `<sigma v>` in m^3/s.
///
/// Bosch & Hale, "Improved formulas for fusion cross-sections and thermal
/// reactivities", Nucl. Fusion 32 (1992) 611, Table VII. The fit is quoted
/// for 0.2 keV <= T_i <= 100 keV; below that the exponential drives the
/// result to zero, which is the physically right limit even where the fit is
/// no longer accurate.
///
/// `FusionReactants::DD` is the neutron-producing D(d,n)3He branch only --
/// the D(d,p)T branch makes no neutrons and is not counted.
pub fn reactivity(ion_temperature: f64, reactants: FusionReactants) -> f64 {
    if ion_temperature <= 0.0 {
        return 0.0;
    }
    // (B_G in keV^1/2, m_r c^2 in keV, C1..C7)
    let (bg, mrc2, c) = match reactants {
        FusionReactants::DT => (
            34.3827_f64,
            1_124_656.0_f64,
            [
                1.173_02e-9,
                1.513_61e-2,
                7.518_86e-2,
                4.606_43e-3,
                1.35e-2,
                -1.067_5e-4,
                1.366e-5,
            ],
        ),
        FusionReactants::DD => (
            31.397_0_f64,
            937_814.0_f64,
            [
                5.433_6e-12,
                5.857_78e-3,
                7.682_22e-3,
                0.0,
                -2.964e-6,
                0.0,
                0.0,
            ],
        ),
    };

    let t = ion_temperature * 1.0e-3; // the fit is in keV
    let theta = t
        / (1.0 - (t * (c[1] + t * (c[3] + t * c[5]))) / (1.0 + t * (c[2] + t * (c[4] + t * c[6]))));
    let xi = (bg * bg / (4.0 * theta)).cbrt();
    // The fit gives cm^3/s; the profiles are in m^-3, so return m^3/s.
    c[0] * theta * (xi / (mrc2 * t * t * t)).sqrt() * (-3.0 * xi).exp() * 1.0e-6
}

/// Neutron source density in neutrons/s/m^3.
///
/// `ion_density` is the *reacting pair* density in m^-6: `n_D * n_T` for D-T,
/// `0.5 * n_D^2` for D-D.
pub fn neutron_source_density(
    ion_density: f64,
    ion_temperature: f64,
    reactants: FusionReactants,
) -> f64 {
    ion_density * reactivity(ion_temperature, reactants)
}

/// A tokamak plasma shape: nested flux surfaces with elongation,
/// triangularity and a Shafranov shift. Lengths in cm, angles in radians.
///
/// The flux surface at normalised radius `rho` in [0, 1] -- 0 on the
/// magnetic axis, 1 on the plasma boundary -- has minor radius
/// `a = rho * minor_radius`, and at poloidal angle `theta` lies at
///
/// ```text
/// R = major_radius + a cos(theta + triangularity sin(theta)) + shafranov_factor (1 - rho^2)
/// Z = elongation a sin(theta)
/// ```
///
/// The Shafranov shift moves the magnetic axis out by `shafranov_factor` and
/// falls off quadratically to zero on the boundary.
///
/// [`TokamakShape::new`] checks the parameters, and deserialising does the
/// same, so every shape is a valid one.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "TokamakShapeData")]
pub struct TokamakShape {
    major_radius: f64,
    minor_radius: f64,
    elongation: f64,
    triangularity: f64,
    shafranov_factor: f64,
}

#[derive(Deserialize)]
struct TokamakShapeData {
    major_radius: f64,
    minor_radius: f64,
    elongation: f64,
    triangularity: f64,
    shafranov_factor: f64,
}

impl TryFrom<TokamakShapeData> for TokamakShape {
    type Error = String;

    fn try_from(d: TokamakShapeData) -> Result<Self, String> {
        Self::new(
            d.major_radius,
            d.minor_radius,
            d.elongation,
            d.triangularity,
            d.shafranov_factor,
        )
    }
}

impl TokamakShape {
    /// Build and check a shape: every parameter finite, a positive major
    /// radius, minor radius and elongation, the minor radius below the major
    /// radius, the triangularity in [-1, 1] and the Shafranov factor less than
    /// half the minor radius either way.
    pub fn new(
        major_radius: f64,
        minor_radius: f64,
        elongation: f64,
        triangularity: f64,
        shafranov_factor: f64,
    ) -> Result<Self, String> {
        for (name, value) in [
            ("major_radius", major_radius),
            ("minor_radius", minor_radius),
            ("elongation", elongation),
            ("triangularity", triangularity),
            ("shafranov_factor", shafranov_factor),
        ] {
            check_finite(name, value)?;
        }
        if major_radius <= 0.0 {
            return Err(format!(
                "major_radius must be positive (got {major_radius})"
            ));
        }
        if minor_radius <= 0.0 {
            return Err(format!(
                "minor_radius must be positive (got {minor_radius})"
            ));
        }
        if minor_radius >= major_radius {
            return Err(format!(
                "minor_radius must be less than major_radius (got {minor_radius} >= \
                 {major_radius})"
            ));
        }
        if elongation <= 0.0 {
            return Err(format!("elongation must be positive (got {elongation})"));
        }
        if !(-1.0..=1.0).contains(&triangularity) {
            return Err(format!(
                "triangularity must be between -1 and 1 (got {triangularity})"
            ));
        }
        if shafranov_factor.abs() >= 0.5 * minor_radius {
            return Err(format!(
                "abs(shafranov_factor) must be less than half the minor radius (got {} >= {})",
                shafranov_factor.abs(),
                0.5 * minor_radius
            ));
        }
        Ok(Self {
            major_radius,
            minor_radius,
            elongation,
            triangularity,
            shafranov_factor,
        })
    }

    /// Plasma major radius (cm).
    pub fn major_radius(&self) -> f64 {
        self.major_radius
    }

    /// Plasma minor radius (cm).
    pub fn minor_radius(&self) -> f64 {
        self.minor_radius
    }

    /// Plasma elongation (dimensionless).
    pub fn elongation(&self) -> f64 {
        self.elongation
    }

    /// Plasma triangularity (dimensionless).
    pub fn triangularity(&self) -> f64 {
        self.triangularity
    }

    /// Shafranov factor (cm): the outward radial shift of the magnetic axis.
    pub fn shafranov_factor(&self) -> f64 {
        self.shafranov_factor
    }

    /// `(R, Z)` in cm on the flux surface at normalised radius `rho` (0 on
    /// the magnetic axis, 1 on the boundary), at poloidal angle `theta`.
    pub fn point(&self, rho: f64, theta: f64) -> (f64, f64) {
        let (r, z, _) = self.point_and_volume(rho, theta);
        (r, z)
    }

    /// [`TokamakShape::point`] and the volume element there per
    /// `drho dtheta dphi` (cm^3), `R |d(R, Z)/d(rho, theta)|`.
    pub(crate) fn point_and_volume(&self, rho: f64, theta: f64) -> (f64, f64, f64) {
        let a = rho * self.minor_radius;
        let (sin, cos) = theta.sin_cos();
        // The poloidal angle after triangularity.
        let (sin_t, cos_t) = (theta + self.triangularity * sin).sin_cos();
        let r = self.major_radius + a * cos_t + self.shafranov_factor * (1.0 - rho * rho);
        let z = self.elongation * a * sin;

        let r_rho = self.minor_radius * cos_t - 2.0 * self.shafranov_factor * rho;
        let r_theta = -a * sin_t * (1.0 + self.triangularity * cos);
        let z_rho = self.elongation * self.minor_radius * sin;
        let z_theta = self.elongation * a * cos;
        (r, z, r * (r_rho * z_theta - r_theta * z_rho).abs())
    }

    /// At `rho`: the volume derivative `dV/drho` over a toroidal `angle`, and
    /// the largest volume element over `rho` on the surface.
    fn surface_volume_and_peak(&self, rho: f64, angle: f64) -> (f64, f64) {
        // Periodic and analytic in theta, so the trapezoid rule is exact to
        // rounding.
        let step = TAU / POLOIDAL_POINTS as f64;
        let (sum, peak) = (0..POLOIDAL_POINTS)
            .map(|i| self.point_and_volume(rho, i as f64 * step).2)
            .fold((0.0, 0.0_f64), |(sum, peak), v| (sum + v, peak.max(v)));
        (sum * step * angle, peak / rho)
    }

    /// The flux surface `rho` as a Fourier series in `theta`: `(m, n)` modes
    /// and coefficients (cm) for `R` and for `Z`, in the convention of
    /// [`StellaratorShape::surface_modes`](crate::stellarator::StellaratorShape::surface_modes)
    /// with one field period. The shape is axisymmetric, so every mode has
    /// `n = 0`: `R` takes the cosines (`m >= 0`) and `Z` the one sine
    /// (`m = -1`).
    ///
    /// With `d` the triangularity, the Jacobi-Anger expansion
    /// `exp(i d sin t) = sum_k J_k(d) exp(i k t)` gives
    /// `cos(t + d sin t) = -J_1(d) + sum_(m >= 1) (J_(m-1)(d) - (-1)^m J_(m+1)(d)) cos(m t)`.
    /// For `|d| <= 1`, `|J_k(d)| <= (|d| / 2)^k / k!`, so the coefficients
    /// fall off factorially, and the series stops where the modes left out
    /// add up to less than 1e-16 of the major radius: by `m = 15` for any
    /// valid shape.
    #[allow(clippy::type_complexity)]
    pub fn surface_modes(&self, rho: f64) -> (Vec<[i32; 2]>, Vec<f64>, Vec<[i32; 2]>, Vec<f64>) {
        let a = rho * self.minor_radius;
        let bessel: Vec<f64> = (0..=MAX_SURFACE_MODE + 1)
            .map(|k| bessel_j(k, self.triangularity))
            .collect();
        let mut r_mn: Vec<f64> = (0..=MAX_SURFACE_MODE)
            .map(|m| match m {
                0 => -a * bessel[1],
                _ if m % 2 == 0 => a * (bessel[m - 1] - bessel[m + 1]),
                _ => a * (bessel[m - 1] + bessel[m + 1]),
            })
            .collect();
        let mut left_out = 0.0;
        while let Some(&last) = r_mn.last() {
            if r_mn.len() <= 2 || left_out + last.abs() >= 1e-16 * self.major_radius {
                break;
            }
            left_out += last.abs();
            r_mn.pop();
        }
        r_mn[0] += self.major_radius + self.shafranov_factor * (1.0 - rho * rho);
        let r_modes = (0..r_mn.len() as i32).map(|m| [m, 0]).collect();
        (r_modes, r_mn, vec![[-1, 0]], vec![self.elongation * a])
    }

    /// Plasma volume (cm^3): the volume inside the boundary `rho = 1`.
    pub fn volume(&self) -> f64 {
        // Green's theorem turns the integral of R over the cross-section into
        // the boundary integral of R^2 / 2 dZ, so the volume 2 pi int R dA is
        // pi times the boundary integral of R^2 dZ. The Shafranov shift is
        // zero on the boundary, where R = R0 + a cos(t + d sin t) and
        // Z = k a sin t. The integrand is periodic and analytic in t, so the
        // trapezoid rule converges exponentially: it is exact for every
        // Fourier mode below POINTS, and the modes of R^2 fall off like the
        // Bessel functions J_n(2 d), as 1 / n! for |d| <= 1.
        const POINTS: usize = 64;
        let step = TAU / POINTS as f64;
        let sum: f64 = (0..POINTS)
            .map(|i| {
                let t = step * i as f64;
                let (r, _) = self.point(1.0, t);
                r * r * t.cos()
            })
            .sum();
        PI * self.elongation * self.minor_radius * step * sum
    }
}

/// Highest poloidal mode [`TokamakShape::surface_modes`] computes. Its
/// series has converged well before this for any valid triangularity.
const MAX_SURFACE_MODE: usize = 24;

/// Bessel function `J_k(x)` for `|x| <= 1`, by its power series
/// `sum_j (-1)^j (x/2)^(2j+k) / (j! (j+k)!)`. Each term is at most a quarter
/// of the one before and opposite in sign, so nothing cancels, and a dozen
/// terms reach round-off.
fn bessel_j(k: usize, x: f64) -> f64 {
    let half = 0.5 * x;
    let mut term = (1..=k).fold(1.0, |t, j| t * half / j as f64);
    let mut sum = term;
    for j in 1..=12 {
        term *= -half * half / (j * (j + k)) as f64;
        sum += term;
    }
    sum
}

/// A parametric tokamak plasma: a [`TokamakShape`], the Fausser profiles in
/// minor radius and a fuel.
///
/// Lengths are in cm, ion densities in m^-3, ion temperatures in eV and
/// angles in radians. Build one with [`TokamakPlasma::new`] and call
/// [`TokamakPlasma::sources`] for the sources, or the profile methods for
/// the density / temperature curves the source is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct TokamakPlasma {
    /// Plasma shape.
    pub shape: TokamakShape,
    /// Confinement mode.
    pub mode: ConfinementMode,
    /// Ion density at the plasma centre (m^-3).
    pub ion_density_centre: f64,
    /// Ion density peaking factor (dimensionless).
    pub ion_density_peaking_factor: f64,
    /// Ion density at the pedestal (m^-3).
    pub ion_density_pedestal: f64,
    /// Ion density at the separatrix (m^-3).
    pub ion_density_separatrix: f64,
    /// Ion temperature at the plasma centre (eV).
    pub ion_temperature_centre: f64,
    /// Ion temperature peaking factor (dimensionless, `alpha_T` in Fausser).
    pub ion_temperature_peaking_factor: f64,
    /// Ion temperature beta exponent (dimensionless, `beta_T` in Fausser).
    pub ion_temperature_beta: f64,
    /// Ion temperature at the pedestal (eV).
    pub ion_temperature_pedestal: f64,
    /// Ion temperature at the separatrix (eV).
    pub ion_temperature_separatrix: f64,
    /// Minor radius at the pedestal (cm).
    pub pedestal_radius: f64,
    /// Toroidal angle at which the plasma sector starts (radians).
    pub start_angle: f64,
    /// Toroidal extent of the plasma sector (radians). Negative extends the
    /// sector the other way from `start_angle`.
    pub rotation_angle: f64,
    /// Fuel species and their atom fractions, which must sum to 1.
    pub fuel: Vec<(FuelIon, f64)>,
}

/// Fausser ion density and temperature profiles in a normalised radius
/// `x` in [0, 1] (0 on the magnetic axis, 1 at the separatrix).
///
/// Shared by [`TokamakPlasma`], where `x` is the `rho` of its
/// [`TokamakShape`], `a / minor_radius`, and the stellarator source, where `x`
/// is `rho`, the square root of the normalised toroidal flux. Units as for
/// [`TokamakPlasma`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlasmaProfiles {
    pub mode: ConfinementMode,
    pub ion_density_centre: f64,
    pub ion_density_peaking_factor: f64,
    pub ion_density_pedestal: f64,
    pub ion_density_separatrix: f64,
    pub ion_temperature_centre: f64,
    pub ion_temperature_peaking_factor: f64,
    pub ion_temperature_beta: f64,
    pub ion_temperature_pedestal: f64,
    pub ion_temperature_separatrix: f64,
    /// Normalised radius of the pedestal, in (0, 1).
    pub pedestal: f64,
}

impl PlasmaProfiles {
    /// Ion density (m^-3) at normalised radius `x`.
    pub fn ion_density(&self, x: f64) -> f64 {
        match self.mode {
            ConfinementMode::L => {
                self.ion_density_centre * (1.0 - x * x).powf(self.ion_density_peaking_factor)
            }
            ConfinementMode::H | ConfinementMode::A if x < self.pedestal => {
                (self.ion_density_centre - self.ion_density_pedestal)
                    * (1.0 - (x / self.pedestal).powi(2)).powf(self.ion_density_peaking_factor)
                    + self.ion_density_pedestal
            }
            ConfinementMode::H | ConfinementMode::A => {
                (self.ion_density_pedestal - self.ion_density_separatrix) * (1.0 - x)
                    / (1.0 - self.pedestal)
                    + self.ion_density_separatrix
            }
        }
    }

    /// Ion temperature (eV) at normalised radius `x`.
    pub fn ion_temperature(&self, x: f64) -> f64 {
        match self.mode {
            ConfinementMode::L => {
                self.ion_temperature_centre
                    * (1.0 - x * x).powf(self.ion_temperature_peaking_factor)
            }
            ConfinementMode::H | ConfinementMode::A if x < self.pedestal => {
                self.ion_temperature_pedestal
                    + (self.ion_temperature_centre - self.ion_temperature_pedestal)
                        * (1.0 - (x / self.pedestal).powf(self.ion_temperature_beta))
                            .powf(self.ion_temperature_peaking_factor)
            }
            ConfinementMode::H | ConfinementMode::A => {
                self.ion_temperature_separatrix
                    + (self.ion_temperature_pedestal - self.ion_temperature_separatrix) * (1.0 - x)
                        / (1.0 - self.pedestal)
            }
        }
    }

    /// Refuse non-finite values, non-positive densities, negative
    /// temperatures and a pedestal outside (0, 1).
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("ion_density_centre", self.ion_density_centre),
            (
                "ion_density_peaking_factor",
                self.ion_density_peaking_factor,
            ),
            ("ion_density_pedestal", self.ion_density_pedestal),
            ("ion_density_separatrix", self.ion_density_separatrix),
            ("ion_temperature_centre", self.ion_temperature_centre),
            (
                "ion_temperature_peaking_factor",
                self.ion_temperature_peaking_factor,
            ),
            ("ion_temperature_beta", self.ion_temperature_beta),
            ("ion_temperature_pedestal", self.ion_temperature_pedestal),
            (
                "ion_temperature_separatrix",
                self.ion_temperature_separatrix,
            ),
            ("pedestal_rho", self.pedestal),
        ] {
            check_finite(name, value)?;
        }
        if !(self.pedestal > 0.0 && self.pedestal < 1.0) {
            return Err(format!(
                "pedestal_rho must be between 0 and 1 (got {})",
                self.pedestal
            ));
        }
        for (name, value) in [
            ("ion_density_centre", self.ion_density_centre),
            ("ion_density_pedestal", self.ion_density_pedestal),
            ("ion_density_separatrix", self.ion_density_separatrix),
        ] {
            if value <= 0.0 {
                return Err(format!("{name} must be positive (got {value})"));
            }
        }
        for (name, value) in [
            ("ion_temperature_centre", self.ion_temperature_centre),
            ("ion_temperature_pedestal", self.ion_temperature_pedestal),
            (
                "ion_temperature_separatrix",
                self.ion_temperature_separatrix,
            ),
        ] {
            if value < 0.0 {
                return Err(format!("{name} must not be negative (got {value})"));
            }
        }
        Ok(())
    }
}

/// `a / minor_radius`, the normalised radius of the flux surface of minor
/// radius `a` (cm), refusing an `a` outside the plasma.
pub fn normalised_radius(a: f64, minor_radius: f64) -> Result<f64, String> {
    if !(0.0..=minor_radius).contains(&a) {
        return Err(format!(
            "minor radius position must be between 0 and the plasma minor radius {minor_radius} \
             cm (got {a} cm)"
        ));
    }
    Ok(a / minor_radius)
}

/// The neutron-producing reactions `fuel` supports, each paired with the
/// factor that turns an ion density `n_i` into the reacting pair density:
/// `factor * n_i^2`. See [`TokamakPlasma::reactions`] for what is left out.
pub fn fusion_reactions(fuel: &[(FuelIon, f64)]) -> Result<Vec<(FusionReactants, f64)>, String> {
    let fraction = |ion| -> f64 {
        fuel.iter()
            .filter(|(species, _)| *species == ion)
            .map(|(_, fraction)| fraction)
            .sum()
    };
    let (deuterium, tritium) = (fraction(FuelIon::Deuterium), fraction(FuelIon::Tritium));
    if deuterium == 0.0 {
        return Err(
            "fuel must contain deuterium: T-T fusion is not supported (yamc has no \
             T(t,2n) neutron spectrum model)"
                .to_string(),
        );
    }
    let mut reactions = Vec::new();
    if tritium > 0.0 {
        reactions.push((FusionReactants::DT, deuterium * tritium));
    }
    reactions.push((FusionReactants::DD, 0.5 * deuterium * deuterium));
    Ok(reactions)
}

/// Refuse an empty fuel, a fraction outside (0, 1], or fractions not
/// summing to 1.
pub fn validate_fuel(fuel: &[(FuelIon, f64)]) -> Result<(), String> {
    if fuel.is_empty() {
        return Err("fuel must contain at least one species".to_string());
    }
    for (species, fraction) in fuel {
        if !fraction.is_finite() || *fraction <= 0.0 || *fraction > 1.0 {
            return Err(format!(
                "fuel fractions must be greater than 0 and at most 1 (got {fraction} for \
                 {species:?})"
            ));
        }
    }
    let sum: f64 = fuel.iter().map(|(_, fraction)| fraction).sum();
    if (sum - 1.0).abs() > 1.0e-9 {
        return Err(format!("fuel fractions must sum to 1 (got {sum})"));
    }
    Ok(())
}

impl TokamakPlasma {
    /// A plasma of this shape with the optional parameters at their defaults:
    /// a full torus and 50:50 D-T fuel. The mode is H and every profile
    /// parameter is left at zero, to be set, since there is no meaningful
    /// default plasma.
    pub fn new(shape: TokamakShape) -> Self {
        Self {
            shape,
            mode: ConfinementMode::H,
            ion_density_centre: 0.0,
            ion_density_peaking_factor: 0.0,
            ion_density_pedestal: 0.0,
            ion_density_separatrix: 0.0,
            ion_temperature_centre: 0.0,
            ion_temperature_peaking_factor: 0.0,
            ion_temperature_beta: 0.0,
            ion_temperature_pedestal: 0.0,
            ion_temperature_separatrix: 0.0,
            pedestal_radius: 0.0,
            start_angle: 0.0,
            rotation_angle: TAU,
            fuel: vec![(FuelIon::Deuterium, 0.5), (FuelIon::Tritium, 0.5)],
        }
    }

    /// The profiles in normalised radius `a / minor_radius`.
    pub fn profiles(&self) -> PlasmaProfiles {
        PlasmaProfiles {
            mode: self.mode,
            ion_density_centre: self.ion_density_centre,
            ion_density_peaking_factor: self.ion_density_peaking_factor,
            ion_density_pedestal: self.ion_density_pedestal,
            ion_density_separatrix: self.ion_density_separatrix,
            ion_temperature_centre: self.ion_temperature_centre,
            ion_temperature_peaking_factor: self.ion_temperature_peaking_factor,
            ion_temperature_beta: self.ion_temperature_beta,
            ion_temperature_pedestal: self.ion_temperature_pedestal,
            ion_temperature_separatrix: self.ion_temperature_separatrix,
            pedestal: self.pedestal_radius / self.shape.minor_radius,
        }
    }

    /// Ion density (m^-3) on the flux surface of minor radius `a` (cm).
    pub fn ion_density(&self, a: f64) -> Result<f64, String> {
        let x = normalised_radius(a, self.shape.minor_radius)?;
        Ok(self.profiles().ion_density(x))
    }

    /// Ion temperature (eV) on the flux surface of minor radius `a` (cm).
    pub fn ion_temperature(&self, a: f64) -> Result<f64, String> {
        let x = normalised_radius(a, self.shape.minor_radius)?;
        Ok(self.profiles().ion_temperature(x))
    }

    /// The neutron-producing reactions this fuel supports, each paired with
    /// the factor that turns an ion density `n_i` into the reacting pair
    /// density: `factor * n_i^2`.
    ///
    /// T(t,2n)4He is not included: yamc has no T-T neutron spectrum model,
    /// where D(d,n)3He and T(d,n)4He both have Ballabio spectra. For D-T fuel
    /// the T-T yield is a small fraction of the D-T yield, but the omission is
    /// a real difference from a source that carries a T-T component.
    /// [`fusion_neutron_spectrum`] takes the zero-temperature neutron energy
    /// from relativistic two-body kinematics (14.0284 / 2.4487 MeV), so its
    /// birth peak sits a few tens of keV from a source that uses Ballabio's
    /// tabulated 14.021 / 2.4495 MeV.
    pub fn reactions(&self) -> Result<Vec<(FusionReactants, f64)>, String> {
        fusion_reactions(&self.fuel)
    }

    /// One source per (radial shell, reaction), as [`crate::flux_shell`] makes
    /// them. Strengths are normalised to sum to 1, so the absolute neutron rate
    /// is set by the simulation's source rate, not here.
    pub fn sources(&self) -> Result<Vec<Source>, String> {
        self.validate()?;
        let sector = toroidal_sector(self.start_angle, self.rotation_angle)?;
        shell_sources(
            &PlasmaShape::Tokamak(self.shape),
            &self.profiles(),
            &self.fuel,
            sector,
            SHELLS,
            |rho| {
                let angle = sector[1] - sector[0];
                let (volume, peak) = self.shape.surface_volume_and_peak(rho, angle);
                (volume, PEAK_MARGIN * peak)
            },
        )
    }

    /// Check the parameters that [`TokamakPlasma::sources`] relies on, so a
    /// bad plasma fails before any sampling rather than producing NaNs. The
    /// shape was checked when it was built.
    pub fn validate(&self) -> Result<(), String> {
        // First, and every one of them: the range checks below are written as
        // `value <= 0.0` and the like, which a NaN passes, and the peaking
        // factors and beta are not range-checked at all.
        for (name, value) in [
            ("ion_density_centre", self.ion_density_centre),
            (
                "ion_density_peaking_factor",
                self.ion_density_peaking_factor,
            ),
            ("ion_density_pedestal", self.ion_density_pedestal),
            ("ion_density_separatrix", self.ion_density_separatrix),
            ("ion_temperature_centre", self.ion_temperature_centre),
            (
                "ion_temperature_peaking_factor",
                self.ion_temperature_peaking_factor,
            ),
            ("ion_temperature_beta", self.ion_temperature_beta),
            ("ion_temperature_pedestal", self.ion_temperature_pedestal),
            (
                "ion_temperature_separatrix",
                self.ion_temperature_separatrix,
            ),
            ("pedestal_radius", self.pedestal_radius),
            ("start_angle", self.start_angle),
            ("rotation_angle", self.rotation_angle),
        ] {
            check_finite(name, value)?;
        }
        if self.pedestal_radius >= self.shape.minor_radius {
            return Err(format!(
                "pedestal_radius must be less than minor_radius (got {} >= {})",
                self.pedestal_radius, self.shape.minor_radius
            ));
        }
        for (name, value) in [
            ("ion_density_centre", self.ion_density_centre),
            ("ion_density_pedestal", self.ion_density_pedestal),
            ("ion_density_separatrix", self.ion_density_separatrix),
        ] {
            if value <= 0.0 {
                return Err(format!("{name} must be positive (got {value})"));
            }
        }
        for (name, value) in [
            ("ion_temperature_centre", self.ion_temperature_centre),
            ("ion_temperature_pedestal", self.ion_temperature_pedestal),
            (
                "ion_temperature_separatrix",
                self.ion_temperature_separatrix,
            ),
        ] {
            if value < 0.0 {
                return Err(format!("{name} must not be negative (got {value})"));
            }
        }
        toroidal_sector(self.start_angle, self.rotation_angle)?;
        validate_fuel(&self.fuel)
    }
}

/// The toroidal sector from `start` through `rotation` (radians) as an
/// ascending `[low, high]` pair, checked: `start` in `[-2 pi, 2 pi]` and
/// `rotation` non-zero in `[-2 pi, 2 pi]`, negative extending the sector the
/// other way. The angles are not wrapped into `[0, 2 pi)`: samplers take the
/// sine and cosine of whatever they draw, so a sector crossing the seam needs
/// no special case.
pub(crate) fn toroidal_sector(start: f64, rotation: f64) -> Result<[f64; 2], String> {
    if !(-TAU..=TAU).contains(&start) {
        return Err(format!(
            "start_angle must be between -2*pi and 2*pi (got {start})"
        ));
    }
    if !(-TAU..=TAU).contains(&rotation) || rotation == 0.0 {
        return Err(format!(
            "rotation_angle must be a non-zero value between -2*pi and 2*pi (got {rotation})"
        ));
    }
    let end = start + rotation;
    Ok(if rotation < 0.0 {
        [end, start]
    } else {
        [start, end]
    })
}
