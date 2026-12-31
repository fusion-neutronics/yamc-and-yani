//! Radioactive decay data: MF=8 MT=457, and the fission product yields beside
//! it in MT=454 and MT=459.

use std::collections::BTreeMap;

use crate::data::{gnds_name, zam};
use crate::error::{Error, Result};
use crate::material::Material;
use crate::mf::mf8::{Mf8Mt454, Spectrum, WithUncertainty};
use crate::records::ListRecord;
use crate::univariate::{Discrete, Interpolation, Tabular, Univariate};

/// The protons and nucleons a nucleus loses in one step of its decay.
type Lost = Option<(i64, i64)>;

/// The steps a decay can have (ENDF-102 section 8.4): the digit RTYP has for each,
/// the name this package's chains have for it, and what the nucleus loses.
/// Spontaneous fission and an unknown step leave no one nuclide.
const STEPS: [(char, &str, Lost); 7] = [
    ('1', "beta-", Some((-1, 0))),
    ('2', "ec/beta+", Some((1, 0))),
    ('3', "IT", Some((0, 0))),
    ('4', "alpha", Some((2, 4))),
    ('5', "n", Some((0, 1))),
    ('6', "sf", None),
    ('7', "p", Some((1, 1))),
];
const UNKNOWN: &str = "unknown";

/// The kinds of spectrum (ENDF-102 section 8.4): STYP, this package's name for it,
/// and the particle it is of.
const RADIATION: [(i64, &str, &str); 11] = [
    (0, "gamma", "photon"),
    (1, "beta-", "electron"),
    (2, "ec/beta+", "positron"),
    (4, "alpha", "alpha"),
    (5, "n", "neutron"),
    (6, "sf", "fragment"),
    (7, "p", "proton"),
    (8, "e-", "electron"),
    (9, "xray", "photon"),
    (10, "anti-neutrino", "anti-neutrino"),
    (11, "neutrino", "neutrino"),
];

/// The steps of a decay, which the digits of its RTYP give in order: 1.5 is a beta
/// decay and then a neutron. RTYP=10 is a decay nobody knows the origin of.
pub fn decay_modes(rtyp: f64) -> Vec<&'static str> {
    if rtyp >= 10.0 {
        return vec![UNKNOWN];
    }
    let name = |digit| {
        let step = STEPS.iter().find(|step| step.0 == digit);
        step.map_or(UNKNOWN, |step| step.1)
    };
    let digits = rtyp.to_string();
    digits
        .chars()
        .filter(|c| !matches!(c, '0' | '.'))
        .map(name)
        .collect()
}

/// One way a nuclide decays.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecayMode {
    /// The nuclide that decays, e.g. `"In116_m1"`.
    pub parent: String,
    /// The steps, e.g. `["beta-", "n"]`.
    pub modes: Vec<&'static str>,
    /// Which isomer is left, 0 for the ground state.
    pub daughter_state: i64,
    /// The energy the decay has to give, in eV.
    pub energy: WithUncertainty,
    /// The fraction of the decays that go this way.
    pub branching_ratio: WithUncertainty,
}

impl DecayMode {
    /// The nuclide this mode leaves behind.
    ///
    /// Spontaneous fission leaves two that the file does not name. It gives the
    /// parent's own Z and A here, which yani's chain reader takes for no product.
    /// `None` for a decay of unknown origin, and when no nucleus is left: He5's
    /// alpha leaves a free neutron, not a nuclide.
    pub fn daughter(&self) -> Option<String> {
        let (z, a, _) = zam(&self.parent).ok()?;
        let (mut z, mut a) = (i64::from(z), i64::from(a));
        for mode in &self.modes {
            let (_, _, lost) = STEPS.iter().find(|step| step.1 == *mode)?;
            let (protons, nucleons) = lost.unwrap_or_default();
            z -= protons;
            a -= nucleons;
        }
        (z > 0).then(|| gnds_name(z as u32, a as u32, self.daughter_state.max(0) as u32))
    }
}

/// The nuclide a decay evaluation is about.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecayNuclide {
    /// GNDS name, e.g. `"In116_m1"`.
    pub name: String,
    pub atomic_number: i64,
    pub mass_number: i64,
    /// Which isomer it is, 0 for the ground state.
    pub isomeric_state: i64,
    /// Which level of the nucleus it is, isomer or not.
    pub excited_state: i64,
    /// Atomic mass in neutron masses.
    pub mass: f64,
    pub stable: bool,
    /// `None` where the evaluation says it is unknown.
    pub spin: Option<f64>,
    pub parity: f64,
}

/// A covariance an evaluation states for one spectrum's lines or continuum, as
/// MF=8 MT=457 writes it.
///
/// Neither packing is unpacked. For the lines (LB=5) `energies` are the NERP
/// values written before the packed matrix `values`, and `ls` is the symmetry
/// flag. For a continuum (LB=2) `values` pairs one to one with `energies` and
/// there is no `ls`. The LIST header can be rebuilt from the two lists, so nothing
/// else is needed to write it back.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpectrumCovariance {
    /// The LB=5 symmetry flag LS; `None` on a continuum.
    pub ls: Option<i64>,
    /// The LB flag, which says how `values` is laid out.
    pub lb: i64,
    /// ER for the lines, Ek for a continuum, in eV.
    pub energies: Vec<f64>,
    /// The packed matrix for the lines, the Fk list for a continuum.
    pub values: Vec<f64>,
}

impl SpectrumCovariance {
    /// The covariance of the lines. Its header has to count its energies right:
    /// they could not be told from the matrix otherwise.
    fn of_lines(list: &ListRecord) -> Result<SpectrumCovariance> {
        let split = usize::try_from(list.cont.n2).ok();
        let (energies, values) =
            split
                .and_then(|n| list.values.split_at_checked(n))
                .ok_or(Error::Unsupported {
                    what: "a decay lines covariance whose LIST header does not match its values",
                })?;
        Ok(SpectrumCovariance {
            ls: Some(list.cont.l1),
            lb: list.cont.l2,
            energies: energies.to_vec(),
            values: values.to_vec(),
        })
    }

    /// The covariance of the continuum, whose header has to count its pairs right.
    fn of_continuum(list: &ListRecord) -> Result<SpectrumCovariance> {
        let (pairs, rest) = list.values.as_chunks::<2>();
        if !rest.is_empty() || pairs.len() as i64 != list.cont.n2 {
            return Err(Error::Unsupported {
                what: "a decay continuum covariance whose LIST header does not match its values",
            });
        }
        let (energies, values) = pairs.iter().map(|&[energy, value]| (energy, value)).unzip();
        Ok(SpectrumCovariance {
            ls: None,
            lb: list.cont.l2,
            energies,
            values,
        })
    }
}

/// One spectrum's lines, or its continuum, as an emission rate per atom,
/// with the uncertainties its evaluation gives for them.
///
/// A spectrum with both lines and a continuum (LCON=2) gives one of each.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectrumSource {
    /// The kind of spectrum, e.g. `"gamma"` or `"xray"`.
    pub radiation: &'static str,
    /// The particle it is of, e.g. `"photon"`.
    pub particle: &'static str,
    /// The lines as a [`Discrete`], or the continuum as a [`Tabular`], in
    /// emitted particles per atom per second.
    pub distribution: Univariate,
    /// FD for lines, FC for a continuum, with its sigma, as written. It is
    /// already multiplied into `distribution`; its sigma is common to every
    /// line of the spectrum. The other part's normalisation (FC on a
    /// lines-only spectrum, FD on a continuum-only one) has nothing to scale
    /// and is not carried.
    pub normalization: WithUncertainty,
    /// Each line's intensity sigma in the units of its intensity:
    /// `lambda * FD * dRI`, which is the tape's dRI and nothing else, since
    /// the nominal intensity is `lambda * FD * RI`. `None` on a continuum,
    /// which states no per-point sigma.
    pub intensity_uncertainties: Option<Vec<f64>>,
    /// Each line's energy sigma dER, in eV. `None` on a continuum.
    pub energy_uncertainties: Option<Vec<f64>>,
    /// The spectrum's covariance, where the evaluation states one.
    pub covariance: Option<SpectrumCovariance>,
}

/// Radioactive decay data for one nuclide.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Decay {
    pub nuclide: DecayNuclide,
    /// Half-life in seconds. `None` for a stable nuclide.
    pub half_life: Option<WithUncertainty>,
    /// The average energy per decay, in eV, of the light particles, of the
    /// electromagnetic radiation and of the heavy particles. Together they are the
    /// heat: a neutrino's energy is in none of them. `None` where the evaluation
    /// gives none, which is not the same as zero.
    ///
    /// An evaluation can give fourteen more after these. Those are parts of these
    /// three, so adding them would count the heat twice, and they are not kept.
    pub average_energies: [Option<WithUncertainty>; 3],
    pub modes: Vec<DecayMode>,
    /// The spectra by radiation, as the file has them. An evaluation has at most
    /// one of each kind; a second one replaces the first.
    pub spectra: BTreeMap<&'static str, Spectrum>,
    /// Whether the average energies are a placeholder rather than an
    /// evaluation. See [`Decay::placeholder_mean_energies`].
    pub mean_energy_placeholder: bool,
}
/// Relative tolerance on "equal" average energies and on the Q/3 check.
const PLACEHOLDER_TOLERANCE: f64 = 1.0e-3;

impl Decay {
    /// Whether the average energies are the Q/3 placeholder rather than an
    /// evaluation.
    ///
    /// A nuclide whose decay scheme nobody has evaluated still gets a decay
    /// file: the NNDC's conversions from the Nuclear Wallet Cards (ENDF/B) and
    /// the NUBASE conversions (JEFF) carry a half-life and the decay modes and,
    /// in place of measured average energies, book a third of each beta or
    /// electron-capture branch's Q to the light particles, a third to the
    /// electromagnetic radiation and the last third to the neutrino. Two things
    /// give it away, and both are required: the light and electromagnetic
    /// averages are equal, and either the record has no spectra at all or
    /// three times the light average is the beta and electron-capture Q
    /// summed over branches. The second condition is what separates a
    /// placeholder from the odd real evaluation whose two averages happen to
    /// coincide (Sn117m, a 315 keV isomeric transition split almost evenly
    /// between conversion electrons and photons), and it also catches JENDL-5.0
    /// records that keep the Q/3 averages while carrying theoretical spectra.
    ///
    /// The placeholder is not a rough estimate. Electron capture hands most of
    /// Q to the neutrino, so for an EC emitter the placeholder can be several
    /// times the recoverable energy; Sn111 is booked at 1.63 MeV per decay
    /// against 0.69 MeV from its decay scheme. A consumer summing decay heat
    /// needs to know which records these are.
    pub fn placeholder_mean_energies(&self) -> bool {
        let [Some((light, _)), Some((electromagnetic, _)), _] = self.average_energies else {
            return false;
        };
        if light <= 0.0 || (light - electromagnetic).abs() > PLACEHOLDER_TOLERANCE * light {
            return false;
        }
        if self.spectra.is_empty() {
            return true;
        }
        let beta_q: f64 = self
            .modes
            .iter()
            .filter(|mode| matches!(mode.modes.first(), Some(&"beta-") | Some(&"ec/beta+")))
            .map(|mode| mode.branching_ratio.0 * mode.energy.0)
            .sum();
        beta_q > 0.0 && (3.0 * light - beta_q).abs() <= PLACEHOLDER_TOLERANCE * beta_q
    }
}

/// Relative tolerance on the light plus electromagnetic averages of an
/// isomeric transition against its Q.
pub const ISOMERIC_TRANSITION_ENERGY_TOLERANCE: f64 = 0.05;

/// Tolerance on the sum of the branching ratios of the decay modes.
pub const BRANCHING_RATIO_SUM_TOLERANCE: f64 = 0.01;

/// One thing a decay record says that cannot be right.
///
/// None of these stops the record being read: the numbers are the library's
/// and a converter passes them on. They are for the record's provenance, so
/// that a nuclide carrying heat in an inventory can be looked up before its
/// number is believed.
#[derive(Debug, Clone, PartialEq)]
pub enum DecayInconsistency {
    /// Flagged unstable (NST = 0) with a half-life of zero. ENDF/B-VIII.1
    /// writes fourteen of these, Xe136 and W182 among them, for nuclides
    /// whose double-beta decay is predicted and not observed. They are
    /// treated as stable, see [`Decay::decay_constant`].
    ZeroHalfLife,
    /// The branching ratios of the decay modes do not sum to one, so the
    /// daughters are fed more or less than one nuclide per decay.
    BranchingRatioSum { sum: f64 },
    /// An isomeric transition emits no neutrino, so its light and
    /// electromagnetic averages should add up to its Q. ENDF/B-VIII.1's
    /// Hf177_m1 books 1.52 MeV against a 1.32 MeV transition and its
    /// Ir190_m1 17 keV against 26 keV; a decay heat summed from either is
    /// wrong by that much.
    IsomericTransitionEnergy { q: f64, recoverable: f64 },
}

impl DecayInconsistency {
    /// Every kind's label, in the order a record lists them.
    pub const LABELS: [&'static str; 3] = [
        "zero_half_life",
        "branching_ratio_sum",
        "isomeric_transition_energy",
    ];

    /// A stable name for the kind, one of [`Self::LABELS`].
    pub fn label(&self) -> &'static str {
        match self {
            DecayInconsistency::ZeroHalfLife => Self::LABELS[0],
            DecayInconsistency::BranchingRatioSum { .. } => Self::LABELS[1],
            DecayInconsistency::IsomericTransitionEnergy { .. } => Self::LABELS[2],
        }
    }
}

impl Decay {
    /// What this record says that cannot all be true.
    ///
    /// Empty for a consistent record, and for a stable one, which claims
    /// nothing to check.
    pub fn inconsistencies(&self) -> Vec<DecayInconsistency> {
        let mut out = Vec::new();
        if self.nuclide.stable {
            return out;
        }
        if self.half_life.is_some_and(|(t, _)| t <= 0.0) {
            out.push(DecayInconsistency::ZeroHalfLife);
        }
        if self.modes.is_empty() {
            return out;
        }
        let sum: f64 = self.modes.iter().map(|m| m.branching_ratio.0).sum();
        if (sum - 1.0).abs() > BRANCHING_RATIO_SUM_TOLERANCE {
            out.push(DecayInconsistency::BranchingRatioSum { sum });
        }
        if self.modes.iter().all(|m| m.modes == ["IT"]) {
            let q: f64 = self
                .modes
                .iter()
                .map(|m| m.branching_ratio.0 * m.energy.0)
                .sum();
            let [light, electromagnetic, _] = self.average_energies;
            let recoverable = light.map_or(0.0, |v| v.0) + electromagnetic.map_or(0.0, |v| v.0);
            if q > 0.0 && (recoverable - q).abs() > ISOMERIC_TRANSITION_ENERGY_TOLERANCE * q {
                out.push(DecayInconsistency::IsomericTransitionEnergy { q, recoverable });
            }
        }
        out
    }
}

impl Decay {
    /// Read the decay data of a material.
    pub fn from_material(material: &Material) -> Result<Decay> {
        let section = material.mf8_mt457().ok_or(Error::Unsupported {
            what: "an evaluation with no MF=8 MT=457 decay section",
        })?;
        let (z, a) = (section.za / 1000, section.za % 1000);
        let name = gnds_name(z as u32, a as u32, section.liso as u32);

        // An energy of -1 is one the evaluator does not know (section 8.4).
        let average = |i: usize| section.ex.get(i).copied().filter(|&(e, _)| e != -1.0);
        let mode = |mode: &crate::mf::mf8::Mode| DecayMode {
            parent: name.clone(),
            modes: decay_modes(mode.rtyp),
            daughter_state: mode.rfs,
            energy: mode.q,
            branching_ratio: mode.br,
        };
        let mut spectra = BTreeMap::new();
        for spectrum in &section.spectra {
            let (_, radiation, _) = RADIATION
                .iter()
                .find(|kind| kind.0 == spectrum.styp)
                .ok_or(Error::Unsupported {
                    what: "a decay radiation type the format does not define",
                })?;
            spectra.insert(*radiation, spectrum.clone());
        }

        let mut decay = Decay {
            half_life: section.half_life,
            average_energies: std::array::from_fn(average),
            modes: section.modes.iter().map(mode).collect(),
            spectra,
            mean_energy_placeholder: false,
            nuclide: DecayNuclide {
                name,
                atomic_number: z,
                mass_number: a,
                isomeric_state: section.liso,
                excited_state: section.lis,
                mass: section.awr,
                stable: section.stable,
                // -77.777 is the format's unknown spin.
                spin: (section.spi != -77.777).then_some(section.spi),
                parity: section.par,
            },
        };
        decay.mean_energy_placeholder = decay.placeholder_mean_energies();
        Ok(decay)
    }

    /// The decay constant in inverse seconds, with its uncertainty.
    ///
    /// `None` for a stable nuclide, and also for one whose half-life the
    /// evaluation gives as zero. Zero means the half-life was not evaluated,
    /// not that the nuclide decays instantly: ENDF/B-VIII.0's Xe136 is
    /// flagged unstable with a half-life of zero, its real one being some
    /// 10^21 years. `Chain::from_endf` reads it the same way.
    pub fn decay_constant(&self) -> Option<WithUncertainty> {
        let (half_life, sigma) = self.half_life.filter(|&(t, _)| t != 0.0)?;
        let ln2 = std::f64::consts::LN_2;
        Some((ln2 / half_life, ln2 / (half_life * half_life) * sigma))
    }

    /// The heat of one decay, in eV: the sum of the average energies.
    ///
    /// The evaluation gives no covariance between them, so their uncertainties are
    /// taken as independent. Whoever adds them up again has to do the same.
    pub fn decay_energy(&self) -> WithUncertainty {
        let given = self.average_energies.iter().flatten();
        let (heat, variance) = given.fold((0.0, 0.0), |(heat, variance), (e, sigma)| {
            (heat + e, variance + sigma * sigma)
        });
        (heat, f64::sqrt(variance))
    }

    /// Every spectrum's lines and continuum as emission rates per atom, one
    /// entry each, in the order of the radiation's name with the lines before the
    /// continuum.
    ///
    /// Nothing is merged, sorted or dropped: the lines are in the order the
    /// evaluation lists them, a repeated energy stays repeated, and each
    /// entry carries its own spectrum's normalisation. That keeps which lines
    /// share an FD, and so a common sigma.
    pub fn spectrum_sources(&self) -> Result<Vec<SpectrumSource>> {
        let Some((decay_constant, _)) = self.decay_constant() else {
            return Ok(Vec::new());
        };
        let mut sources = Vec::new();
        for (name, spectrum) in &self.spectra {
            let kind = RADIATION.iter().find(|kind| kind.1 == *name);
            let &(_, radiation, particle) = kind.ok_or(Error::Unsupported {
                what: "a decay radiation type with no source particle",
            })?;
            if let Some(lines) = &spectrum.lines {
                let rate = decay_constant * spectrum.fd.0;
                sources.push(SpectrumSource {
                    radiation,
                    particle,
                    distribution: Univariate::Discrete(Discrete::new(
                        lines.iter().map(|line| line.er.0).collect(),
                        lines.iter().map(|line| rate * line.ri.0).collect(),
                    )),
                    normalization: spectrum.fd,
                    intensity_uncertainties: Some(
                        lines.iter().map(|line| rate * line.ri.1).collect(),
                    ),
                    energy_uncertainties: Some(lines.iter().map(|line| line.er.1).collect()),
                    covariance: spectrum
                        .lines_covariance
                        .as_ref()
                        .map(SpectrumCovariance::of_lines)
                        .transpose()?,
                });
            }
            // A covariance of lines there are none of has nowhere to go, so it is
            // refused rather than dropped.
            if spectrum.lines_covariance.is_some()
                && spectrum.lines.as_ref().is_none_or(Vec::is_empty)
            {
                return Err(Error::Unsupported {
                    what: "a lines covariance on a decay spectrum that has no lines",
                });
            }
            if let Some(continuum) = &spectrum.continuum {
                let rate = decay_constant * spectrum.fc.0;
                let density = &continuum.rp;
                // The law is stored and integrated under downstream, so there has to
                // be exactly one: none is not read as straight lines.
                let [law] = density.interpolation[..] else {
                    return Err(Error::Unsupported {
                        what:
                            "a continuous decay spectrum without exactly one interpolation region",
                    });
                };
                sources.push(SpectrumSource {
                    radiation,
                    particle,
                    distribution: Univariate::Tabular(Tabular::new(
                        density.x.clone(),
                        density.y.iter().map(|y| rate * y).collect(),
                        Interpolation::from_endf_code(law)?,
                    )),
                    normalization: spectrum.fc,
                    intensity_uncertainties: None,
                    energy_uncertainties: None,
                    covariance: spectrum
                        .continuum_covariance
                        .as_ref()
                        .map(SpectrumCovariance::of_continuum)
                        .transpose()?,
                });
            }
        }
        Ok(sources)
    }
}

/// The yield of one fission product.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ProductYield {
    /// GNDS name of the product, e.g. `"Xe135_m1"`.
    pub name: String,
    pub yield_: WithUncertainty,
}

/// The nuclide that fissions, as MF=1 MT=451 describes it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FissioningNuclide {
    /// GNDS name, e.g. `"U235"`.
    pub name: String,
    pub atomic_number: i64,
    pub mass_number: i64,
    /// Which isomer it is, 0 for the ground state.
    pub isomeric_state: i64,
    /// Which level of the nucleus it is, isomer or not.
    pub excited_state: i64,
}

/// Independent and cumulative fission product yields, from MF=8 MT=454 and
/// MT=459.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FissionProductYields {
    pub nuclide: FissioningNuclide,
    /// The incident energies the yields are given at, in eV.
    pub energies: Vec<f64>,
    /// The yields before any decay, at each energy.
    pub independent: Vec<Vec<ProductYield>>,
    /// The yields after it.
    pub cumulative: Vec<Vec<ProductYield>>,
    /// The ENDF interpolation law of the independent yields from the energy
    /// before each one to it, as MT=454 states it. `None` at the lowest
    /// energy, which has none before it.
    pub independent_interpolation: Vec<Option<i64>>,
    /// The same for the cumulative yields, from MT=459.
    pub cumulative_interpolation: Vec<Option<i64>>,
}

impl FissionProductYields {
    /// Read the fission product yields of a material.
    pub fn from_material(material: &Material) -> Result<FissionProductYields> {
        let nuclide = material.mf1_mt451().map(|info| {
            let (z, a) = (info.za / 1000, info.za % 1000);
            FissioningNuclide {
                name: gnds_name(z as u32, a as u32, info.liso as u32),
                atomic_number: z,
                mass_number: a,
                isomeric_state: info.liso,
                excited_state: info.lis,
            }
        });
        let (before, after) = (material.mf8_mt454(454), material.mf8_mt454(459));
        let energies = |section: &Mf8Mt454| -> Vec<f64> {
            section.sets.iter().map(|set| set.energy).collect()
        };
        if let (Some(before), Some(after)) = (before, after)
            && energies(before) != energies(after)
        {
            return Err(Error::Mismatched {
                what: "the incident energies of the independent and cumulative yields",
            });
        }
        let yields = |section: Option<&Mf8Mt454>| {
            let sets = section.map_or(&[][..], |section| &section.sets);
            let named = |set: &crate::mf::mf8::YieldSet| {
                let product = |p: &crate::mf::mf8::FissionProduct| ProductYield {
                    name: gnds_name((p.zafp / 1000) as u32, (p.zafp % 1000) as u32, p.fps as u32),
                    yield_: p.y,
                };
                (
                    set.products.iter().map(product).collect(),
                    set.interpolation,
                )
            };
            sets.iter().map(named).unzip()
        };
        let (independent, independent_interpolation) = yields(before);
        let (cumulative, cumulative_interpolation) = yields(after);
        Ok(FissionProductYields {
            nuclide: nuclide.unwrap_or_default(),
            energies: before.or(after).map(energies).unwrap_or_default(),
            independent,
            cumulative,
            independent_interpolation,
            cumulative_interpolation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IN116M1: &[u8] = include_bytes!("../fixtures/dec-049_In_116m1.endf.xz");
    const IN116M2: &[u8] = include_bytes!("../fixtures/dec-049_In_116m2.endf.xz");

    fn decay(raw: &[u8]) -> Decay {
        let m = Material::from_str(&crate::testdata::text(raw)).unwrap();
        Decay::from_material(&m).unwrap()
    }

    /// A covariance record, with LS, LB and the number of energies in its header.
    fn list(l1: i64, l2: i64, n2: i64, values: Vec<f64>) -> ListRecord {
        let cont = crate::records::Cont {
            l1,
            l2,
            n1: values.len() as i64,
            n2,
            ..Default::default()
        };
        ListRecord { cont, values }
    }

    #[test]
    fn decodes_a_chain_of_decay_modes_from_one_number() {
        // RTYP packs the chain as the digits of a decimal.
        assert_eq!(decay_modes(1.0), ["beta-"]);
        assert_eq!(decay_modes(4.0), ["alpha"]);
        assert_eq!(decay_modes(1.5), ["beta-", "n"]);
        assert_eq!(decay_modes(2.4), ["ec/beta+", "alpha"]);
        assert_eq!(decay_modes(1.555), ["beta-", "n", "n", "n"]);
        // MT=457 has no use for a zero, and a ten is one mode, not two digits.
        assert!(decay_modes(0.0).is_empty());
        assert_eq!(decay_modes(10.0), ["unknown"]);
    }

    #[test]
    fn a_decay_mode_names_its_daughter() {
        let mode = DecayMode {
            parent: "In116_m1".to_string(),
            modes: vec!["beta-"],
            daughter_state: 0,
            ..Default::default()
        };
        // Beta- turns a neutron into a proton: Z rises, A does not.
        assert_eq!(mode.daughter().as_deref(), Some("Sn116"));

        let alpha = DecayMode {
            parent: "Am242".to_string(),
            modes: vec!["alpha"],
            ..Default::default()
        };
        assert_eq!(alpha.daughter().as_deref(), Some("Np238"));

        // A metastable daughter is named as one.
        let it = DecayMode {
            parent: "In116_m2".to_string(),
            modes: vec!["IT"],
            daughter_state: 1,
            ..Default::default()
        };
        assert_eq!(it.daughter().as_deref(), Some("In116_m1"));

        // Spontaneous fission has no single daughter, so the numbers are left
        // alone rather than guessed at.
        let sf = DecayMode {
            parent: "Cf252".to_string(),
            modes: vec!["sf"],
            ..Default::default()
        };
        assert_eq!(sf.daughter().as_deref(), Some("Cf252"));

        // An alpha from He5 leaves a free neutron: no nucleus, no daughter.
        let he5 = DecayMode {
            parent: "He5".to_string(),
            modes: vec!["alpha"],
            ..Default::default()
        };
        assert_eq!(he5.daughter(), None);

        // Nobody knows what a decay of unknown origin leaves.
        let unknown = DecayMode {
            parent: "In116".to_string(),
            modes: decay_modes(10.0),
            ..Default::default()
        };
        assert_eq!(unknown.daughter(), None);
    }

    #[test]
    fn reads_a_beta_emitter() {
        let d = decay(IN116M1);
        assert_eq!(d.nuclide.name, "In116_m1");
        assert_eq!(d.nuclide.isomeric_state, 1);
        assert!(!d.nuclide.stable);
        assert_eq!(d.nuclide.spin, Some(5.0));

        assert_eq!(d.half_life, Some((3257.4, 10.2)));
        let (lambda, _) = d.decay_constant().unwrap();
        // The decay constant and the half-life are the same fact.
        assert!((lambda * 3257.4 - std::f64::consts::LN_2).abs() < 1e-12);

        // One mode, beta-, to tin.
        assert_eq!(d.modes.len(), 1);
        assert_eq!(d.modes[0].modes, ["beta-"]);
        assert_eq!(d.modes[0].daughter().as_deref(), Some("Sn116"));
        assert_eq!(d.modes[0].branching_ratio.0, 1.0);

        // Four spectra, and the decay energy is the three average energies.
        assert_eq!(
            d.spectra.keys().copied().collect::<Vec<_>>(),
            ["beta-", "e-", "gamma", "xray"]
        );
        let sum: f64 = d.average_energies.iter().map(|e| e.unwrap().0).sum();
        assert_eq!(d.decay_energy().0, sum);
    }

    /// Each spectrum is its own entry with its own normalisation, and the
    /// per-line sigmas are the tape's, scaled exactly as the intensities.
    #[test]
    fn each_spectrum_is_a_source_of_its_own_with_its_sigmas() {
        let d = decay(IN116M1);
        let sources = d.spectrum_sources().unwrap();
        let photons: Vec<&SpectrumSource> =
            sources.iter().filter(|s| s.particle == "photon").collect();
        assert_eq!(
            photons.iter().map(|s| s.radiation).collect::<Vec<_>>(),
            ["gamma", "xray"]
        );
        let (lambda, _) = d.decay_constant().unwrap();
        for source in photons {
            let spectrum = &d.spectra[source.radiation];
            assert_eq!(source.normalization, spectrum.fd);
            let Univariate::Discrete(lines) = &source.distribution else {
                panic!("{} is lines", source.radiation);
            };
            let norm = spectrum.fd.0;
            let sigmas = source.intensity_uncertainties.as_ref().unwrap();
            let energy_sigmas = source.energy_uncertainties.as_ref().unwrap();
            for (i, line) in spectrum.lines.iter().flatten().enumerate() {
                assert_eq!(lines.x[i], line.er.0);
                assert_eq!(lines.p[i], lambda * norm * line.ri.0);
                assert_eq!(sigmas[i], lambda * norm * line.ri.1);
                assert_eq!(energy_sigmas[i], line.er.1);
            }
            assert_eq!(source.covariance, None);
        }
    }

    /// No library ships a photon covariance, so this one is set by hand, as
    /// LCOV=3 on the JEFF-4.0 Cf252 gamma spectrum, which has both lines and
    /// a continuum. Each is carried unpacked on its own entry, with no LS on
    /// the continuum's.
    #[test]
    fn a_stated_covariance_is_carried_as_written() {
        const CF252: &[u8] = include_bytes!("../fixtures/dec-098_Cf_252.jeff40.endf.xz");
        let mut d = decay(CF252);
        let gamma = d.spectra.get_mut("gamma").unwrap();
        assert!(gamma.lines.is_some() && gamma.continuum.is_some());
        gamma.lines_covariance = Some(list(1, 5, 2, vec![1.0e5, 2.0e6, 1.0e-4, 2.0e-5, 3.0e-4]));
        gamma.continuum_covariance = Some(list(0, 2, 2, vec![0.0, 0.01, 1.0e7, 0.0]));
        let sources = d.spectrum_sources().unwrap();
        let find = |radiation: &str, tabular: bool| {
            sources
                .iter()
                .find(|s| {
                    s.radiation == radiation
                        && matches!(s.distribution, Univariate::Tabular(_)) == tabular
                })
                .unwrap()
        };
        assert_eq!(
            find("gamma", false).covariance,
            Some(SpectrumCovariance {
                ls: Some(1),
                lb: 5,
                energies: vec![1.0e5, 2.0e6],
                values: vec![1.0e-4, 2.0e-5, 3.0e-4],
            })
        );
        let continuum = find("gamma", true);
        assert_eq!(
            continuum.covariance,
            Some(SpectrumCovariance {
                ls: None,
                lb: 2,
                energies: vec![0.0, 1.0e7],
                values: vec![0.01, 0.0],
            })
        );
        assert_eq!(continuum.normalization, d.spectra["gamma"].fc);
        assert_eq!(continuum.intensity_uncertainties, None);
        assert_eq!(find("xray", false).covariance, None);
    }

    /// A lines covariance on a continuum-only spectrum has no entry to ride
    /// on, so it is an error rather than lost.
    #[test]
    fn a_lines_covariance_with_no_lines_is_refused() {
        const CF252: &[u8] = include_bytes!("../fixtures/dec-098_Cf_252.jeff40.endf.xz");
        let mut d = decay(CF252);
        let gamma = d.spectra.get_mut("gamma").unwrap();
        gamma.lines_covariance = Some(list(0, 5, 2, vec![1.0e5, 2.0e6, 1.0e-4]));
        for lines in [None, Some(Vec::new())] {
            d.spectra.get_mut("gamma").unwrap().lines = lines;
            assert!(matches!(
                d.spectrum_sources(),
                Err(Error::Unsupported { what }) if what.contains("no lines")
            ));
        }
    }

    /// Only the two lists are kept, so a LIST header they do not rebuild
    /// is refused rather than rewritten.
    #[test]
    fn a_lines_covariance_whose_header_disagrees_is_refused() {
        const CF252: &[u8] = include_bytes!("../fixtures/dec-098_Cf_252.jeff40.endf.xz");
        let mut d = decay(CF252);
        let gamma = d.spectra.get_mut("gamma").unwrap();
        // Four energies in a LIST of three numbers.
        gamma.lines_covariance = Some(list(1, 5, 4, vec![1.0e5, 2.0e6, 3.0e6]));
        assert!(matches!(
            d.spectrum_sources(),
            Err(Error::Unsupported { what }) if what.contains("lines covariance whose LIST header")
        ));
    }

    #[test]
    fn a_continuum_covariance_whose_header_disagrees_is_refused() {
        const CF252: &[u8] = include_bytes!("../fixtures/dec-098_Cf_252.jeff40.endf.xz");
        // The last Ek without an Fk, and then whole pairs but the wrong number.
        for (pairs, values) in [
            (2, vec![0.0, 0.01, 1.0e7]),
            (3, vec![0.0, 0.01, 1.0e7, 0.0]),
        ] {
            let mut d = decay(CF252);
            d.spectra.get_mut("gamma").unwrap().continuum_covariance =
                Some(list(0, 2, pairs, values));
            assert!(matches!(
                d.spectrum_sources(),
                Err(Error::Unsupported { what })
                    if what.contains("continuum covariance whose LIST header")
            ));
        }
    }

    #[test]
    fn an_isomeric_transition_goes_to_the_state_below() {
        let d = decay(IN116M2);
        assert_eq!(d.nuclide.name, "In116_m2");
        assert_eq!(d.modes.len(), 1);
        assert_eq!(d.modes[0].modes, ["IT"]);
        assert_eq!(d.modes[0].daughter_state, 1);
        assert_eq!(d.modes[0].daughter().as_deref(), Some("In116_m1"));
    }

    #[test]
    fn the_total_is_the_quadrature_of_the_components_it_reports() {
        // The split and the total must be the same fact, or a consumer that
        // carries the components and one that carries the total disagree while
        // both look right. Reading them from one list is what guarantees it.
        let d = decay(IN116M1);
        let (total, sigma) = d.decay_energy();
        let parts = d.average_energies;

        let summed: f64 = parts.iter().map(|p| p.map_or(0.0, |(v, _)| v)).sum();
        let quadrature: f64 = parts
            .iter()
            .map(|p| p.map_or(0.0, |(_, s)| s * s))
            .sum::<f64>()
            .sqrt();
        assert!((total - summed).abs() <= 1e-9 * total.abs().max(1.0));
        assert!((sigma - quadrature).abs() <= 1e-9 * sigma.abs().max(1.0));
    }

    /// Xe136's zero half-life is the one thing wrong with its record, and an
    /// evaluated record has nothing reported: In116_m1 (beta-) and Sn117_m1,
    /// whose 315 keV transition is split between conversion electrons and
    /// photons and adds back up to its Q.
    #[test]
    fn a_zero_half_life_is_reported_and_an_evaluated_record_is_not() {
        const XE136: &[u8] = include_bytes!("../fixtures/dec-054_Xe_136.endf.xz");
        const SN117M1: &[u8] = include_bytes!("../fixtures/dec-050_Sn_117m1.endf.xz");
        assert_eq!(
            decay(XE136).inconsistencies(),
            vec![DecayInconsistency::ZeroHalfLife]
        );
        assert_eq!(decay(IN116M1).inconsistencies(), vec![]);
        assert_eq!(decay(SN117M1).inconsistencies(), vec![]);
    }

    /// ENDF/B-VIII.1 books 1.52 MeV of electrons and photons to Hf177_m1's
    /// 1.32 MeV isomeric transition, which has no neutrino to make up the
    /// difference.
    #[test]
    fn an_isomeric_transition_paying_out_more_than_its_q_is_reported() {
        const HF177M1: &[u8] = include_bytes!("../fixtures/dec-072_Hf_177m1.endf.xz");
        let found = decay(HF177M1).inconsistencies();
        let [DecayInconsistency::IsomericTransitionEnergy { q, recoverable }] = &found[..] else {
            panic!("{found:?}");
        };
        assert!((q - 1_315_450.0).abs() < 1.0, "{q}");
        assert!((recoverable - 1_518_972.4).abs() < 1.0, "{recoverable}");
        assert_eq!(found[0].label(), "isomeric_transition_energy");
    }

    /// Branching ratios more than a percent off one are reported, and a
    /// stable nuclide claims nothing to check.
    #[test]
    fn branching_ratios_off_one_are_reported() {
        let mut d = decay(IN116M1);
        d.modes[0].branching_ratio.0 -= 0.1;
        let sum: f64 = d.modes.iter().map(|m| m.branching_ratio.0).sum();
        assert_eq!(
            d.inconsistencies(),
            vec![DecayInconsistency::BranchingRatioSum { sum }]
        );
        d.nuclide.stable = true;
        assert!(d.inconsistencies().is_empty());
    }

    #[test]
    fn every_kind_has_a_label_in_the_list() {
        let kinds = [
            DecayInconsistency::ZeroHalfLife,
            DecayInconsistency::BranchingRatioSum { sum: 0.0 },
            DecayInconsistency::IsomericTransitionEnergy {
                q: 1.0,
                recoverable: 1.0,
            },
        ];
        for kind in &kinds {
            assert!(DecayInconsistency::LABELS.contains(&kind.label()));
        }
    }

    /// A half-life of zero means "not evaluated", so there is no decay
    /// constant and no source rates that scale with one.
    #[test]
    fn a_zero_half_life_has_no_decay_constant() {
        const XE136: &[u8] = include_bytes!("../fixtures/dec-054_Xe_136.endf.xz");
        let m = Material::from_str(&crate::testdata::text(XE136)).unwrap();
        let d = Decay::from_material(&m).unwrap();

        assert!(!d.nuclide.stable, "Xe136 is flagged unstable");
        assert_eq!(d.half_life, Some((0.0, 0.0)));
        assert_eq!(d.decay_constant(), None);
        // Every source rate is a multiple of the decay constant, so there is
        // nothing to report rather than a rate of zero.
        assert!(d.spectrum_sources().unwrap().is_empty());

        // A nuclide with a real half-life is unaffected.
        const CS137: &[u8] = include_bytes!("../fixtures/dec-055_Cs_137.endf.xz");
        let m = Material::from_str(&crate::testdata::text(CS137)).unwrap();
        let d = Decay::from_material(&m).unwrap();
        let (lambda, _) = d.decay_constant().expect("Cs137 has a half-life");
        assert!(lambda > 0.0);
    }

    #[test]
    fn reads_independent_and_cumulative_yields() {
        const NFY: &[u8] = include_bytes!("../fixtures/synthetic-nfy.endf.xz");
        let m = Material::from_str(&crate::testdata::text(NFY)).unwrap();
        let fpy = FissionProductYields::from_material(&m).unwrap();

        assert_eq!(fpy.nuclide.name, "U235");
        assert_eq!(fpy.nuclide.atomic_number, 92);
        assert_eq!(fpy.nuclide.mass_number, 235);
        assert_eq!(fpy.energies, [0.0253, 5.0e5]);

        // The fast energy carries one product more than the thermal one, so a
        // reader that reuses NFP across energies would be caught here.
        assert_eq!(fpy.independent.len(), 2);
        assert_eq!(fpy.independent[0].len(), 3);
        assert_eq!(fpy.independent[1].len(), 4);
        assert_eq!(fpy.independent[0][1].name, "Xe135_m1");
        assert_eq!(fpy.independent[0][1].yield_, (0.0134, 0.0006));

        // Independent and cumulative differ, so returning one for the other
        // would be caught too.
        assert_eq!(fpy.cumulative[0][0].name, "Zr95");
        assert_eq!(fpy.cumulative[0][0].yield_, (0.0605, 0.0018));
        assert_ne!(fpy.independent[0][0].yield_, fpy.cumulative[0][0].yield_);

        // The lowest energy's LIST holds LE where the others hold a law, so it
        // has none.
        assert_eq!(fpy.independent_interpolation, [None, Some(2)]);
        assert_eq!(fpy.cumulative_interpolation, [None, Some(2)]);
    }

    #[test]
    fn an_evaluation_with_no_decay_section_is_refused() {
        const AM244: &[u8] = include_bytes!("../fixtures/n-095_Am_244.endf.xz");
        let m = Material::from_str(&crate::testdata::text(AM244)).unwrap();
        assert!(Decay::from_material(&m).is_err());
        // The yields are simply absent rather than an error.
        let fpy = FissionProductYields::from_material(&m).unwrap();
        assert!(fpy.energies.is_empty());
    }

    /// Sn111 in ENDF/B-VIII.1 is a Nuclear Wallet Cards conversion: no
    /// spectra, and Q/3 in each of the light and electromagnetic slots.
    #[test]
    fn a_wallet_cards_conversion_is_a_placeholder() {
        const SN111: &[u8] = include_bytes!("../fixtures/dec-050_Sn_111.endf.xz");
        let m = Material::from_str(&crate::testdata::text(SN111)).unwrap();
        let d = Decay::from_material(&m).unwrap();
        assert!(d.mean_energy_placeholder);
        assert!(d.spectra.is_empty());
        let [Some((light, _)), Some((em, _)), _] = d.average_energies else {
            panic!("{:?}", d.average_energies);
        };
        assert_eq!(light, em);
        // 2451.824 keV of Q, a third each way, and the sum is what a heat
        // calculation would otherwise take at face value.
        assert!((light - 2_451_824.0 / 3.0).abs() < 1.0);
        assert!((d.decay_energy().0 - 1_634_549.4).abs() < 1.0);
    }

    /// The same nuclide in JENDL-5.0 has an evaluated decay scheme.
    #[test]
    fn an_evaluated_decay_scheme_is_not_a_placeholder() {
        const SN111_JENDL: &[u8] = include_bytes!("../fixtures/dec-050-Sn-111.jendl5.endf.xz");
        let m = Material::from_str(&crate::testdata::text(SN111_JENDL)).unwrap();
        let d = Decay::from_material(&m).unwrap();
        assert!(!d.mean_energy_placeholder);
        assert!(!d.spectra.is_empty());
        assert!((d.decay_energy().0 - 693_315.8).abs() < 1.0);

        // In116m1, an ENSDF conversion with spectra, likewise.
        const IN116M1: &[u8] = include_bytes!("../fixtures/dec-049_In_116m1.endf.xz");
        let m = Material::from_str(&crate::testdata::text(IN116M1)).unwrap();
        assert!(!Decay::from_material(&m).unwrap().mean_energy_placeholder);
    }

    /// Sn117m is an evaluated 315 keV isomeric transition whose conversion
    /// electrons and photons carry almost the same energy: equal averages, but
    /// spectra and no beta branch, so not a placeholder.
    #[test]
    fn coincidentally_equal_averages_with_spectra_are_not_a_placeholder() {
        const SN117M1: &[u8] = include_bytes!("../fixtures/dec-050_Sn_117m1.endf.xz");
        let m = Material::from_str(&crate::testdata::text(SN117M1)).unwrap();
        let d = Decay::from_material(&m).unwrap();
        let [Some((light, _)), Some((em, _)), _] = d.average_energies else {
            panic!("{:?}", d.average_energies);
        };
        assert!((light - em).abs() < 1.0e-3 * light, "{light} vs {em}");
        assert!(!d.spectra.is_empty());
        assert!(!d.mean_energy_placeholder);
    }

    /// The rule on its own: equal positive averages, and then either no
    /// spectra or the Q/3 arithmetic.
    #[test]
    fn the_placeholder_rule_needs_equal_energies_and_a_reason() {
        let decay = |light: f64, em: f64, spectra: bool, modes: Vec<(&'static str, f64, f64)>| {
            let mut d = Decay {
                average_energies: [Some((light, 0.0)), Some((em, 0.0)), None],
                ..Default::default()
            };
            if spectra {
                d.spectra.insert("gamma", Spectrum::default());
            }
            for (mode, q, br) in modes {
                d.modes.push(DecayMode {
                    modes: vec![mode],
                    energy: (q, 0.0),
                    branching_ratio: (br, 0.0),
                    ..Default::default()
                });
            }
            d
        };
        // Wallet Cards: equal, no spectra.
        assert!(decay(
            817_274.7,
            817_274.7,
            false,
            vec![("ec/beta+", 2_451_824.0, 1.0)]
        )
        .placeholder_mean_energies());
        // Equal within a part in a thousand still counts (Co62m: 1761.1 vs 1761.3 keV).
        assert!(decay(
            1_761_075.0,
            1_761_295.0,
            false,
            vec![("beta-", 5_336_591.0, 0.99), ("IT", 22_000.0, 0.01)]
        )
        .placeholder_mean_energies());
        // JENDL-5.0 style: Q/3 averages beside theoretical spectra.
        assert!(decay(
            814_806.7,
            814_904.2,
            true,
            vec![("ec/beta+", 2_444_420.0, 1.0)]
        )
        .placeholder_mean_energies());
        // Equal by coincidence, with spectra and no beta branch: an evaluation.
        assert!(
            !decay(157_811.6, 157_820.3, true, vec![("IT", 314_580.0, 1.0)])
                .placeholder_mean_energies()
        );
        // Not equal.
        assert!(
            !decay(1000.0, 1002.0, false, vec![("beta-", 3000.0, 1.0)]).placeholder_mean_energies()
        );
        // Nothing stated.
        assert!(!decay(0.0, 0.0, false, vec![]).placeholder_mean_energies());
        assert!(!Decay::default().placeholder_mean_energies());
    }

    /// -1 is the format's way to say that an average energy is not known.
    #[test]
    fn an_unknown_average_energy_is_not_minus_one_ev() {
        let text = crate::testdata::text(IN116M1);
        let mut m = Material::from_str(&text).unwrap();
        let Some(crate::Section::Mf8Mt457(section)) = m.section_data.get_mut(&(8, 457)) else {
            panic!("a decay section");
        };
        section.ex[2] = (-1.0, 0.0);
        let d = Decay::from_material(&m).unwrap();
        assert_eq!(d.average_energies[2], None);
        let (light, em) = (
            d.average_energies[0].unwrap(),
            d.average_energies[1].unwrap(),
        );
        assert_eq!(d.decay_energy().0, light.0 + em.0);
    }
}
