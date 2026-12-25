//! Build-up factors for the contact dose of a half-space.
//!
//! The uncollided contact flux of a half-space emitting `q` photons/cm³/s is
//! `q / 2mu`. Photons that scatter and still reach the surface multiply it by
//! a build-up factor, which depends on the line energy, on the material and on
//! the dose response. `data/contact_buildup.csv` tabulates it per element for
//! Z = 1 to 94 and 10 keV to 20 MeV, for the two responses the contact dose
//! folds against; `tools/contact_buildup.py` made it by photon transport of
//! exactly this geometry (a slab 20 mean free paths deep, laterally infinite,
//! emitting uniformly and isotropically, with the photon current leaving its
//! face folded with the response).
//!
//! Infinite-medium build-up factors (ANSI/ANS-6.4.3) are not what a half-space
//! needs: they count photons scattered back from material beyond the surface,
//! and overstate the contact build-up of light materials by up to 80% (water at
//! 100 keV).
//!
//! A material that is not one element takes the build-up of its equivalent
//! atomic number at each tabulated energy: the Z, interpolated between two
//! elements, whose incoherent-scattering share of the attenuation matches the
//! material's (of the Z that do, the one nearest the material's
//! attenuation-weighted mean Z). Scattering is what builds the flux up and absorption what stops
//! it, so materials with the same share build up alike. Between tabulated
//! energies the factor is interpolated log-log; below 10 keV and above 20 MeV it
//! takes the value at that end of the table.

use std::sync::OnceLock;

use yamc_nuclide::composition::atomic_mass;
use yamc_nuclide::data::photon_attenuation::mass_attenuation_coefficient;
use yamc_nuclide::data::{ELEMENT_NUCLIDES, NATURAL_ABUNDANCE};

use crate::contact_dose::DoseQuantity;

/// Elements in the table: Z = 1 to this.
const MAX_Z: usize = 94;

/// The nuclide whose mass stands for an element with no natural abundance, as
/// the table's generator used for it.
const UNSTABLE: [(u32, &str); 11] = [
    (43, "Tc99"),
    (61, "Pm147"),
    (84, "Po209"),
    (85, "At211"),
    (86, "Rn222"),
    (87, "Fr223"),
    (88, "Ra226"),
    (89, "Ac227"),
    (91, "Pa231"),
    (93, "Np237"),
    (94, "Pu239"),
];

/// The per-element table.
struct Table {
    /// Line energies \[eV\], ascending.
    energies: Vec<f64>,
    /// `[air, effective]` build-up per element (index Z - 1), per energy.
    factors: Vec<[Vec<f64>; 2]>,
    /// Z / A per element (index Z - 1) [mol/g].
    z_over_a: Vec<f64>,
}

fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut energies: Vec<f64> = Vec::new();
        let mut factors: Vec<[Vec<f64>; 2]> = vec![[Vec::new(), Vec::new()]; MAX_Z];
        for line in include_str!("../data/contact_buildup.csv").lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let v: Vec<f64> = line
                .split(',')
                .map(|x| x.trim().parse().expect("contact_buildup.csv: a number"))
                .collect();
            let z = v[0] as usize;
            if z == 1 {
                energies.push(v[1]);
            }
            factors[z - 1][0].push(v[2]);
            factors[z - 1][1].push(v[3]);
        }
        assert!(
            factors.iter().all(|f| f[0].len() == energies.len()),
            "contact_buildup.csv: every element on the same energies"
        );
        let z_over_a = (1..=MAX_Z as u32)
            .map(|z| z as f64 / standard_atomic_weight(z))
            .collect();
        Table {
            energies,
            factors,
            z_over_a,
        }
    })
}

/// The mean atomic mass of element `z` in natural abundance, or of the
/// nuclide standing for it when it has none.
fn standard_atomic_weight(z: u32) -> f64 {
    if let Some(&(_, nuclide)) = UNSTABLE.iter().find(|(u, _)| *u == z) {
        return atomic_mass(nuclide).expect("an atomic mass for a tabulated nuclide");
    }
    let isotopes = ELEMENT_NUCLIDES
        .values()
        .find(|isotopes| {
            isotopes
                .first()
                .is_some_and(|n| yamc_nuclide::composition::atomic_number(n) == Ok(z))
        })
        .expect("natural isotopes for every element without an UNSTABLE entry");
    let (mut sum, mut mass) = (0.0, 0.0);
    for n in isotopes {
        let a = NATURAL_ABUNDANCE.get(n).copied().unwrap_or(0.0);
        sum += a;
        mass += a * atomic_mass(n).expect("an atomic mass for a natural isotope");
    }
    mass / sum
}

/// The incoherent-scattering share of the attenuation, up to a factor common
/// to every material at one energy: `Z/A` over `mu/rho`. The Klein-Nishina
/// cross section per electron, the same for all, cancels in any comparison.
fn scattering_share(z_over_a: f64, mu_over_rho: f64) -> f64 {
    z_over_a / mu_over_rho
}

/// The contact build-up of one material against line energy, for both
/// responses.
pub(crate) struct MaterialBuildUp {
    /// `ln E` on the table's grid.
    log_energies: Vec<f64>,
    /// `ln B` per response, on the same grid.
    log_factors: [Vec<f64>; 2],
}

impl MaterialBuildUp {
    /// From the material's elements as `(Z, partial mass density)`.
    pub(crate) fn new(elements: &[(u32, f64)]) -> Self {
        let t = table();
        let mu = |z: u32, e: f64| {
            mass_attenuation_coefficient(z)
                .expect("attenuation data for Z = 1 to 100")
                .interpolate(e)
        };
        let clamp = |z: u32| (z as usize).clamp(1, MAX_Z);
        let mut log_factors = [Vec::new(), Vec::new()];
        for (k, &e) in t.energies.iter().enumerate() {
            let (num, den, z_sum) =
                elements
                    .iter()
                    .fold((0.0, 0.0, 0.0), |(n, d, zs), &(z, rho)| {
                        let m = rho * mu(z, e);
                        (n + rho * t.z_over_a[clamp(z) - 1], d + m, zs + m * z as f64)
                    });
            let share = scattering_share(num, den);
            for (r, out) in log_factors.iter_mut().enumerate() {
                out.push(equivalent_z_factor(share, z_sum / den, e, k, r, &mu).ln());
            }
        }
        Self {
            log_energies: t.energies.iter().map(|e| e.ln()).collect(),
            log_factors,
        }
    }

    /// The build-up at `energy` \[eV\] for `quantity`.
    pub(crate) fn at(&self, energy: f64, quantity: DoseQuantity) -> f64 {
        let f = &self.log_factors[response_index(quantity)];
        let x = energy.ln();
        let e = &self.log_energies;
        if x <= e[0] {
            return f[0].exp();
        }
        if x >= e[e.len() - 1] {
            return f[f.len() - 1].exp();
        }
        let i = e.partition_point(|&v| v <= x) - 1;
        let w = (x - e[i]) / (e[i + 1] - e[i]);
        ((1.0 - w) * f[i] + w * f[i + 1]).exp()
    }

    /// The tabulated energies \[eV\], where the factor's slope changes.
    pub(crate) fn energies() -> &'static [f64] {
        &table().energies
    }
}

fn response_index(quantity: DoseQuantity) -> usize {
    match quantity {
        DoseQuantity::AbsorbedAir => 0,
        DoseQuantity::Effective => 1,
    }
}

/// The build-up at table energy `k` (`e` eV) for response `r` of the
/// equivalent Z whose scattering share is `share`, interpolated in `ln B`
/// between two consecutive elements whose shares bracket it. Absorption edges
/// make the share non-monotonic in Z, so several pairs can bracket it; the
/// pair nearest `z_mean`, the material's attenuation-weighted mean Z, is the
/// one taken. A share beyond every element's takes the nearer end.
fn equivalent_z_factor(
    share: f64,
    z_mean: f64,
    e: f64,
    k: usize,
    r: usize,
    mu: &impl Fn(u32, f64) -> f64,
) -> f64 {
    let t = table();
    let s: Vec<f64> = (1..=MAX_Z)
        .map(|z| scattering_share(t.z_over_a[z - 1], mu(z as u32, e)))
        .collect();
    let b = |z: usize| t.factors[z - 1][r][k].ln();
    let nearest = s
        .windows(2)
        .enumerate()
        // An element's own share, up to rounding, brackets it from either side.
        .filter(|(_, w)| {
            (w[0] - share) * (w[1] - share) <= 0.0 || (w[0] / share - 1.0).abs() < 1e-12
        })
        .map(|(i, w)| {
            let f = if w[0] == w[1] {
                0.0
            } else {
                (share - w[0]) / (w[1] - w[0])
            };
            (i + 1, f.clamp(0.0, 1.0))
        })
        .min_by(|(za, wa), (zb, wb)| {
            let d = |z: usize, w: f64| (z as f64 + w - z_mean).abs();
            d(*za, *wa).total_cmp(&d(*zb, *wb))
        });
    match nearest {
        Some((z, w)) => ((1.0 - w) * b(z) + w * b(z + 1)).exp(),
        None if (share - s[0]).abs() < (share - s[MAX_Z - 1]).abs() => b(1).exp(),
        None => b(MAX_Z).exp(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AIR: DoseQuantity = DoseQuantity::AbsorbedAir;
    const EFFECTIVE: DoseQuantity = DoseQuantity::Effective;

    fn close(a: f64, b: f64, tolerance: f64) -> bool {
        (a / b - 1.0).abs() < tolerance
    }

    #[test]
    fn an_element_reads_its_own_row_at_any_density() {
        let t = table();
        for z in [1, 8, 26, 74, 94] {
            let thin = MaterialBuildUp::new(&[(z, 0.5)]);
            let split = MaterialBuildUp::new(&[(z, 3.0), (z, 4.874)]);
            for (k, &e) in t.energies.iter().enumerate() {
                for (r, q) in [(0, AIR), (1, EFFECTIVE)] {
                    let row = t.factors[z as usize - 1][r][k];
                    assert!(
                        close(thin.at(e, q), row, 1e-9),
                        "Z={z} E={e} {} {row}",
                        thin.at(e, q)
                    );
                    assert!(
                        close(split.at(e, q), row, 1e-9),
                        "Z={z} E={e} {} {row}",
                        split.at(e, q)
                    );
                }
            }
        }
    }

    #[test]
    fn the_factor_holds_its_end_values_outside_the_table() {
        let iron = MaterialBuildUp::new(&[(26, 7.874)]);
        let e = MaterialBuildUp::energies();
        assert_eq!(iron.at(1.0e3, AIR), iron.at(e[0], AIR));
        assert_eq!(iron.at(1.0e9, AIR), iron.at(e[e.len() - 1], AIR));
    }

    #[test]
    fn every_factor_is_at_least_one() {
        assert!(table()
            .factors
            .iter()
            .flatten()
            .flatten()
            .all(|&b| b >= 1.0));
    }

    /// Transport of each compound itself, by `tools/contact_buildup.py
    /// material` at 400 000 histories (1.5-3% one sigma): `(E eV, air,
    /// effective)`. The equivalent-Z rule is within 5% of it from 200 keV up
    /// in all eight compounds tried; below, next to absorption edges, up to 15%.
    #[test]
    fn compounds_match_their_own_transport() {
        type Case = (&'static [(u32, f64)], &'static [(f64, f64, f64, f64)]);
        let cases: [Case; 4] = [
            (
                &[(1, 0.1119), (8, 0.8881)],
                &[
                    (50e3, 3.461, 2.802, 0.06),
                    (662e3, 2.025, 2.106, 0.05),
                    (1.25e6, 1.751, 1.793, 0.05),
                ],
            ),
            (
                &[(5, 0.7826), (6, 0.2174)],
                &[(100e3, 5.820, 4.413, 0.05), (662e3, 2.118, 2.167, 0.05)],
            ),
            (
                &[
                    (26, 5.354),
                    (24, 1.338),
                    (28, 0.945),
                    (42, 0.197),
                    (25, 0.039),
                ],
                &[
                    (300e3, 1.785, 1.830, 0.05),
                    (1_173_228.0, 1.681, 1.706, 0.05),
                    (1_332_492.0, 1.652, 1.673, 0.05),
                ],
            ),
            (
                &[(74, 0.9387), (6, 0.0613)],
                &[(80e3, 3.153, 2.533, 0.12), (662e3, 1.356, 1.363, 0.05)],
            ),
        ];
        for (elements, refs) in cases {
            let m = MaterialBuildUp::new(elements);
            for &(e, air, eff, tolerance) in refs {
                for (q, want) in [(AIR, air), (EFFECTIVE, eff)] {
                    let got = m.at(e, q);
                    assert!(
                        close(got, want, tolerance),
                        "{elements:?} {e} eV: {got} != {want}"
                    );
                }
            }
        }
    }
}
