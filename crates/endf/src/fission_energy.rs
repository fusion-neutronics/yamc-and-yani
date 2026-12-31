//! Energy released by fission, split into its components.
//!
//! Built from MF=1 MT=458. Each component is either a polynomial in incident
//! energy or a tabulation, and which one it is varies per component within a
//! single evaluation: U235, U238 and Pu239 all pair a tabulated prompt photon
//! term with a polynomial delayed one. That distinction is preserved here
//! rather than collapsed, because it is what the converted data has to carry.

use crate::error::{Error, Result};
use crate::function::{Polynomial, Tabulated1D};
use crate::material::Material;
use crate::mf::mf1::{FissionEnergyRelease as Given, Mf1Mt458, Nu};

/// One component's energy release as a function of incident energy, in eV.
#[derive(Debug, Clone, PartialEq)]
pub enum Component {
    Polynomial(Polynomial),
    Tabulated(Tabulated1D),
}

impl Component {
    pub fn eval(&self, e: f64) -> f64 {
        match self {
            Component::Polynomial(p) => p.eval(e),
            Component::Tabulated(t) => t.eval(e),
        }
    }
}

/// Energy released by fission, by component. Every field is a function of the
/// incident neutron energy in eV, returning eV.
#[derive(Debug, Clone, PartialEq)]
pub struct FissionEnergyRelease {
    /// Kinetic energy of the fission fragments.
    pub fragments: Component,
    /// Kinetic energy of the prompt fission neutrons.
    pub prompt_neutrons: Component,
    /// Kinetic energy of the delayed fission neutrons.
    pub delayed_neutrons: Component,
    /// Energy of the prompt fission photons.
    pub prompt_photons: Component,
    /// Energy of the delayed fission photons.
    pub delayed_photons: Component,
    /// Energy of the delayed beta particles.
    pub betas: Component,
    /// Energy carried off by neutrinos, which is not recoverable.
    pub neutrinos: Component,
}

impl FissionEnergyRelease {
    /// Everything except the neutrinos, which escape.
    pub fn recoverable(&self, e: f64) -> f64 {
        self.fragments.eval(e)
            + self.prompt_neutrons.eval(e)
            + self.delayed_neutrons.eval(e)
            + self.prompt_photons.eval(e)
            + self.delayed_photons.eval(e)
            + self.betas.eval(e)
    }

    /// Every component, neutrinos included.
    pub fn total(&self, e: f64) -> f64 {
        self.recoverable(e) + self.neutrinos.eval(e)
    }

    /// Read the fission energy release from an evaluation.
    ///
    /// `nu` is the neutron yield of fission, prompt or total: the two differ by
    /// under a percent, and ENDF-102 does not say which it means. It is needed
    /// only by an evaluation that gives the release at zero energy alone, for
    /// the prompt neutrons (see [`Slope`]).
    pub fn from_material(material: &Material, nu: Option<&Nu>) -> Result<FissionEnergyRelease> {
        let unsupported = |what| Error::Unsupported { what };
        let fissionable = material
            .header()
            .ok_or(unsupported("an evaluation with no MF=1 MT=451 section"))?
            .lfi
            == 1;
        if !fissionable {
            return Err(unsupported(
                "fission energy release from a non-fissionable evaluation",
            ));
        }
        let section = material
            .mf1_mt458()
            .ok_or(unsupported("an evaluation with no MF=1 MT=458 section"))?;

        Ok(FissionEnergyRelease {
            fragments: component(section, "EFR", Slope::Constant(0.0))?,
            prompt_neutrons: component(section, "ENP", Slope::PromptNeutrons(nu))?,
            delayed_neutrons: component(section, "END", Slope::Constant(0.0))?,
            prompt_photons: component(section, "EGP", Slope::Constant(0.0))?,
            delayed_photons: component(section, "EGD", Slope::Constant(-0.075))?,
            betas: component(section, "EB", Slope::Constant(-0.075))?,
            neutrinos: component(section, "ENU", Slope::Constant(-0.105))?,
        })
    }
}

/// How a release that is given at zero energy alone changes with the energy of
/// the incident neutron, in eV per eV: the systematics of R. Sher and C. Beck,
/// EPRI NP-1771 (1981), which ENDF-102 prescribes for such a section.
enum Slope<'a> {
    Constant(f64),
    /// Up by 1.307 of the incident energy, and down by 8.07 MeV for each
    /// neutron that fission yields more of than at zero energy.
    PromptNeutrons(Option<&'a Nu>),
}

/// The energy a component of the section releases, in whichever of the three
/// forms of MT=458 it is given.
fn component(section: &Mf1Mt458, name: &str, slope: Slope) -> Result<Component> {
    let missing = Error::Unsupported {
        what: "an MF=1 MT=458 section missing a required component",
    };
    let mut powers: Vec<f64> = match section.component(name).ok_or(missing)? {
        Given::Tabulated { eifc, .. } => return Ok(Component::Tabulated(eifc.clone())),
        Given::Polynomial(pairs) => pairs.iter().map(|&(value, _uncertainty)| value).collect(),
    };
    if section.nply == 0 {
        return from_zero_energy(powers.first().copied().unwrap_or(0.0), slope);
    }

    // ENDF/B-VII.1 gives some of its quadratic terms per MeV rather than per
    // eV. They stand out: this many eV per eV² is 100 MeV, half of all that
    // fission releases, for a neutron of only 5 MeV.
    const TOO_LARGE: f64 = 4.0e-6;
    if let [_, _, quadratic] = powers.as_mut_slice()
        && quadratic.abs() > TOO_LARGE
    {
        *quadratic /= 1.0e6;
    }
    Ok(Component::Polynomial(Polynomial::new(powers)))
}

/// The release that is `at_zero` for a neutron without energy.
fn from_zero_energy(at_zero: f64, slope: Slope) -> Result<Component> {
    const PER_INCIDENT_EV: f64 = 1.307;
    const PER_NEUTRON: f64 = 8.07e6;

    let powers = match slope {
        Slope::Constant(0.0) => vec![at_zero],
        Slope::Constant(slope) => vec![at_zero, slope],
        Slope::PromptNeutrons(Some(Nu::Polynomial(nu))) => {
            let mut powers: Vec<f64> = nu.iter().map(|nu| -PER_NEUTRON * nu).collect();
            powers.resize(nu.len().max(2), 0.0);
            powers[0] = at_zero;
            powers[1] += PER_INCIDENT_EV;
            powers
        }
        Slope::PromptNeutrons(Some(Nu::Tabulated(nu))) => {
            let nu_at_zero = nu.y.first().copied().unwrap_or(0.0);
            let mut release = nu.clone();
            for (y, e) in release.y.iter_mut().zip(&nu.x) {
                *y = at_zero + PER_INCIDENT_EV * e - PER_NEUTRON * (*y - nu_at_zero);
            }
            return Ok(Component::Tabulated(release));
        }
        Slope::PromptNeutrons(None) => {
            return Err(Error::Unsupported {
                what: "the Sher-Beck fission energy release without a nu-bar to build it from",
            });
        }
    };
    Ok(Component::Polynomial(Polynomial::new(powers)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/n-095_Am_244.endf.xz");

    /// Values taken from the Python implementation on the same evaluation, so
    /// this is a parity test and not just a plausibility one. The golden
    /// harness covers the parsed sections; the derived quantities here are
    /// pinned separately because they are computed rather than read.
    #[test]
    fn matches_the_python_fission_energy_release() {
        let m = Material::from_str(&crate::testdata::text(FIXTURE)).unwrap();
        let nu = m.mf1_mt452(452).map(|s| &s.nu);
        let fer = FissionEnergyRelease::from_material(&m, nu).unwrap();

        // (incident energy, fragments, prompt neutrons, prompt photons,
        //  delayed photons, neutrinos, total)
        let cases = [
            (
                0.0253,
                180560600.0,
                6651000.01,
                6949000.0,
                5106196.998,
                7058463.997,
                211579126.0,
            ),
            (
                1.0e6,
                180015126.4,
                7029000.0,
                6965930.0,
                5031197.0,
                6958464.0,
                211178500.4,
            ),
            (
                1.4e7,
                172923969.6,
                11943000.0,
                7186020.0,
                4056197.0,
                5658464.0,
                205970367.6,
            ),
        ];

        for (e, frag, pn, pp, dp, nu_, total) in cases {
            let close = |got: f64, want: f64, what: &str| {
                assert!(
                    (got - want).abs() <= 1e-6 * want.abs(),
                    "at E={e}: {what} is {got}, Python gives {want}"
                );
            };
            close(fer.fragments.eval(e), frag, "fragments");
            close(fer.prompt_neutrons.eval(e), pn, "prompt neutrons");
            close(fer.prompt_photons.eval(e), pp, "prompt photons");
            close(fer.delayed_photons.eval(e), dp, "delayed photons");
            close(fer.neutrinos.eval(e), nu_, "neutrinos");
            close(fer.total(e), total, "total");
        }

        // The neutrinos escape, so the recoverable release is strictly less.
        assert!(fer.recoverable(0.0253) < fer.total(0.0253));
    }

    /// A yield that is a straight line gives the same release as its table, and
    /// the release follows the two slopes.
    #[test]
    fn prompt_neutrons_given_at_zero_energy_follow_the_yield() {
        let line = Nu::Polynomial(vec![2.4, 1.5e-7]);
        let table = Nu::Tabulated(Tabulated1D {
            x: vec![0.0, 1.0e7, 2.0e7],
            y: vec![2.4, 3.9, 5.4],
            breakpoints: vec![3],
            interpolation: vec![2],
            threshold_idx: None,
        });
        let release = |nu| from_zero_energy(4.8e6, Slope::PromptNeutrons(nu));
        let (line, table) = (
            release(Some(&line)).unwrap(),
            release(Some(&table)).unwrap(),
        );
        for e in [0.0, 2.5e6, 1.0e7, 1.4e7] {
            let want = 4.8e6 + 1.307 * e - 8.07e6 * 1.5e-7 * e;
            assert!(
                (line.eval(e) - want).abs() < 1e-6,
                "{} at {e}",
                line.eval(e)
            );
            assert!(
                (table.eval(e) - want).abs() < 1e-6,
                "{} at {e}",
                table.eval(e)
            );
        }
        let same_yield = Nu::Polynomial(vec![2.4]);
        let steady = release(Some(&same_yield)).unwrap();
        assert_eq!(steady.eval(1.0e6), 4.8e6 + 1.307e6);
        assert!(release(None).is_err());
    }

    #[test]
    fn a_non_fissionable_evaluation_is_rejected() {
        const PHOTOAT_H: &[u8] = include_bytes!("../fixtures/photoat-001_H_000.endf.xz");
        let m = Material::from_str(&crate::testdata::text(PHOTOAT_H)).unwrap();
        assert!(FissionEnergyRelease::from_material(&m, None).is_err());
    }
}
