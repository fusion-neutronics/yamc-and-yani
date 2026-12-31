//! What the blocks of a neutron ACE table are made of.
//!
//! After its header an ACE table is one array of numbers, XSS. Its blocks are
//! lists with their lengths in front, and locators: the places in a block where
//! further lists begin. A [`Cursor`] reads such a list from front to back, and
//! reports one that runs past the end of the array. On it are built the tabulated
//! functions, the angular distributions and the laws of the secondary energy,
//! which the neutron, delayed neutron and photon blocks share.
//!
//! The names and the table numbers are those of the format's specification: J. L.
//! Conlin (ed.), A Compact ENDF (ACE) Format Specification, LA-UR-19-29016.

use crate::ace::Table;
use crate::angle_energy::{
    AngleEnergy, CorrelatedAngleEnergy, KalbachMann, NBodyPhaseSpace, UncorrelatedAngleEnergy,
};
use crate::data::EV_PER_MEV;
use crate::error::{Error, Result};
use crate::function::Tabulated1D;
use crate::mf::mf4::{AngleAtEnergy, AngleDistribution};
use crate::mf::mf5::EnergyDistribution;
use crate::univariate::{Discrete, Interpolation, Mixture, Tabular, Uniform, Univariate};

pub(crate) fn bad(what: impl Into<String>) -> Error {
    Error::BadAceTable { what: what.into() }
}

/// The values of a list in MeV, in eV.
pub(crate) fn in_ev(values: &[f64]) -> Vec<f64> {
    values.iter().map(|v| v * EV_PER_MEV).collect()
}

/// A place in the XSS array, which moves on as values are read.
#[derive(Debug, Clone, Copy)]
pub struct Cursor<'a> {
    xss: &'a [f64],
    at: usize,
}

impl<'a> Cursor<'a> {
    /// The place that the locator `locator` gives in the block that starts at
    /// `block`, which is `XSS(block + locator - 1)`.
    pub fn new(table: &'a Table, block: i64, locator: i64) -> Result<Cursor<'a>> {
        let at = usize::try_from(block + locator - 1)
            .map_err(|_| bad(format!("a list at {locator} in the block at {block}")))?;
        let xss = &table.xss;
        Ok(Cursor { xss, at })
    }

    /// The next `n` values.
    pub fn values(&mut self, n: usize) -> Result<&'a [f64]> {
        let from = self.at;
        let values = self.xss.get(from..from.saturating_add(n)).ok_or_else(|| {
            let end = self.xss.len().saturating_sub(1);
            bad(format!(
                "{n} values at XSS({from}), and the last is XSS({end})"
            ))
        })?;
        self.at += n;
        Ok(values)
    }

    /// The next value.
    pub fn value(&mut self) -> Result<f64> {
        Ok(self.values(1)?[0])
    }

    /// The next `n` values, which are whole numbers.
    pub fn integers(&mut self, n: usize) -> Result<Vec<i64>> {
        let from = self.at;
        let values = self.values(n)?;
        if let Some(i) = values.iter().position(|v| v.fract() != 0.0) {
            let (at, value) = (from + i, values[i]);
            return Err(bad(format!("XSS({at}) is {value}, not a whole number")));
        }
        Ok(values.iter().map(|&v| v as i64).collect())
    }

    /// The next value, a whole number.
    pub fn integer(&mut self) -> Result<i64> {
        Ok(self.integers(1)?[0])
    }

    /// The next value, the length of a list.
    pub fn count(&mut self) -> Result<usize> {
        let from = self.at;
        let n = self.integer()?;
        usize::try_from(n).map_err(|_| bad(format!("a length of {n} at XSS({from})")))
    }

    /// The energies that something is given at, with how to interpolate between
    /// them: `NR, NBT, INT, NE, E`. The function's values are still to be read.
    /// Without regions, it is a straight line everywhere.
    fn energies(&mut self) -> Result<Tabulated1D> {
        let regions = self.count()?;
        let mut codes = || -> Result<Vec<i32>> {
            let codes = self.integers(regions)?;
            Ok(codes.into_iter().map(|v| v as i32).collect())
        };
        let (mut breakpoints, mut interpolation) = (codes()?, codes()?);
        let n = self.count()?;
        if regions == 0 {
            breakpoints.push(n as i32);
            interpolation.push(2);
        }
        Ok(Tabulated1D {
            x: in_ev(self.values(n)?),
            y: Vec::new(),
            breakpoints,
            interpolation,
            threshold_idx: None,
        })
    }

    /// A function of energy: its energies, and then a value for each.
    pub fn function(&mut self) -> Result<Tabulated1D> {
        let mut function = self.energies()?;
        function.y = self.values(function.x.len())?.to_vec();
        Ok(function)
    }

    /// [`function`](Self::function), with its values multiplied by `unit`.
    fn function_in(&mut self, unit: f64) -> Result<Tabulated1D> {
        let mut function = self.function()?;
        function.y.iter_mut().for_each(|y| *y *= unit);
        Ok(function)
    }

    /// A cosine's distribution: `JJ, NP, CS, PDF, CDF` (Tables 26 and 47).
    fn cosines(&mut self) -> Result<Tabular> {
        let interpolation = Interpolation::from_endf_code(self.integer()? as i32)?;
        let n = self.count()?;
        let (x, p, c) = (self.values(n)?, self.values(n)?, self.values(n)?);
        Ok(Tabular::with_cdf(
            x.to_vec(),
            p.to_vec(),
            interpolation,
            c.to_vec(),
        ))
    }

    /// The distribution of an outgoing energy (Tables 36, 44 and 46), and the
    /// `more` columns the law has after it.
    fn spectrum(&mut self, more: usize) -> Result<Spectrum<'a>> {
        // The number of discrete lines, which come first, and the interpolation
        // of the continuum, in one number: 10 ND + INTT.
        let packed = self.count()?;
        let n = self.count()?;
        let (lines, interpolation) = match packed % 10 {
            1 => (packed / 10, Interpolation::Histogram),
            _ => (packed / 10, Interpolation::LinearLinear),
        };
        let lines = lines.min(n);
        let energy = in_ev(self.values(n)?);
        let (p, c) = (self.values(n)?, self.values(n)?);
        let more = (0..more)
            .map(|_| self.values(n))
            .collect::<Result<Vec<_>>>()?;

        let discrete = || {
            Univariate::Discrete(Discrete {
                x: energy[..lines].to_vec(),
                p: p[..lines].to_vec(),
                c: Some(c[..lines].to_vec()),
            })
        };
        let continuum = || {
            Univariate::Tabular(Tabular::with_cdf(
                energy[lines..].to_vec(),
                p[lines..].iter().map(|p| p / EV_PER_MEV).collect(),
                interpolation,
                c[lines..].to_vec(),
            ))
        };
        let distribution = if lines == 0 {
            continuum()
        } else if lines == n {
            discrete()
        } else {
            let on_lines = p[..lines].iter().sum::<f64>().min(1.0);
            Univariate::Mixture(Mixture::new(
                vec![on_lines, 1.0 - on_lines],
                vec![discrete(), continuum()],
            ))
        };
        Ok(Spectrum {
            energy,
            distribution,
            more,
        })
    }
}

struct Spectrum<'a> {
    energy: Vec<f64>,
    distribution: Univariate,
    more: Vec<&'a [f64]>,
}

/// Every cosine as likely as any other.
pub(crate) fn isotropic() -> Uniform {
    Uniform::new(-1.0, 1.0)
}

impl AngleDistribution {
    /// The angular distributions at `locator` in the block (AND, or ANDP for
    /// photons) that starts at `block` (Table 24).
    pub fn from_ace(table: &Table, block: i64, locator: i64) -> Result<AngleDistribution> {
        let mut at = Cursor::new(table, block, locator)?;
        let n = at.count()?;
        let energy = in_ev(at.values(n)?);
        let mu = at.integers(n)?.into_iter().map(|locator| {
            Ok(match locator {
                0 => AngleAtEnergy::Isotropic(isotropic()),
                1.. => {
                    // The edges of 32 ranges that are equally likely.
                    let edges = Cursor::new(table, block, locator)?.values(33)?;
                    let density = edges.windows(2).map(|e| 1.0 / (32.0 * (e[1] - e[0])));
                    AngleAtEnergy::Tabular(Tabular::with_cdf(
                        edges.to_vec(),
                        density.chain([0.0]).collect(),
                        Interpolation::Histogram,
                        (0..33).map(|i| f64::from(i) / 32.0).collect(),
                    ))
                }
                _ => AngleAtEnergy::Tabular(Cursor::new(table, block, -locator)?.cosines()?),
            })
        });
        let mu = mu.collect::<Result<_>>()?;
        Ok(AngleDistribution { energy, mu })
    }
}

/// One law for the secondary energy of a reaction, or for its energy and angle
/// together.
#[derive(Debug, Clone, PartialEq)]
pub struct Law {
    /// Where the block has the reaction's next law, or 0.
    pub next: i64,
    /// How likely this law is to be the one used, against the incident energy.
    pub probability: Tabulated1D,
    pub distribution: AngleEnergy,
}

impl Law {
    /// The law at `locator` in the block (DLW, DLWP for photons, DNED for
    /// delayed neutrons) that starts at `block` (Table 31). `q_value` is the
    /// reaction's in eV, which only law 66 needs.
    pub fn from_ace(table: &Table, block: i64, locator: i64, q_value: Option<f64>) -> Result<Law> {
        let mut at = Cursor::new(table, block, locator)?;
        let [next, law, data] = [at.integer()?, at.integer()?, at.integer()?];
        let probability = at.function()?;

        let mut at = Cursor::new(table, block, data)?;
        let energy_only = |energy| {
            AngleEnergy::Uncorrelated(UncorrelatedAngleEnergy {
                angle: None,
                energy: Some(energy),
            })
        };
        let distribution = match law {
            2 => energy_only(EnergyDistribution::DiscretePhoton {
                primary_flag: at.integer()?,
                energy: at.value()? * EV_PER_MEV,
                atomic_weight_ratio: table.atomic_weight_ratio,
            }),
            3 | 33 => energy_only(EnergyDistribution::LevelInelastic {
                threshold: at.value()? * EV_PER_MEV,
                mass_ratio: at.value()?,
            }),
            4 | 44 | 61 => spectra(table, block, at, law)?,
            7 => energy_only(EnergyDistribution::MaxwellEnergy {
                theta: at.function_in(EV_PER_MEV)?,
                u: at.value()? * EV_PER_MEV,
            }),
            9 => energy_only(EnergyDistribution::Evaporation {
                theta: at.function_in(EV_PER_MEV)?,
                u: at.value()? * EV_PER_MEV,
            }),
            11 => {
                let a = at.function_in(EV_PER_MEV)?;
                // An inverse energy.
                let mut b = at.function()?;
                b.y.iter_mut().for_each(|b| *b /= EV_PER_MEV);
                energy_only(EnergyDistribution::WattEnergy {
                    u: at.value()? * EV_PER_MEV,
                    a,
                    b,
                })
            }
            66 => AngleEnergy::NBodyPhaseSpace(NBodyPhaseSpace {
                n_particles: at.integer()?,
                total_mass: at.value()?,
                atomic_weight_ratio: table.atomic_weight_ratio,
                q_value: q_value
                    .ok_or_else(|| bad("law 66 for a product whose Q value is not known"))?,
            }),
            _ => {
                return Err(bad(format!(
                    "law {law} for a secondary energy, which is not one this reader implements"
                )))
            }
        };
        Ok(Law {
            next,
            probability,
            distribution,
        })
    }

    /// Every law of a reaction, from the first at `locator`. None when it is 0.
    pub fn all_from_ace(
        table: &Table,
        block: i64,
        mut locator: i64,
        q_value: Option<f64>,
    ) -> Result<Vec<Law>> {
        let mut laws: Vec<Law> = Vec::new();
        while locator != 0 {
            let law = Law::from_ace(table, block, locator, q_value)?;
            locator = law.next;
            if laws.iter().any(|before| before.next == locator) {
                return Err(bad("the laws of a reaction go round in a circle"));
            }
            laws.push(law);
        }
        Ok(laws)
    }
}

/// Laws 4, 44 and 61: a tabulated spectrum at each incident energy (Tables 35, 43
/// and 45), alone, with the two Kalbach-Mann parameters of each outgoing energy,
/// or with a table of its cosine.
fn spectra(table: &Table, block: i64, mut at: Cursor, law: i64) -> Result<AngleEnergy> {
    let Tabulated1D {
        x: energy,
        breakpoints,
        interpolation,
        ..
    } = at.energies()?;
    let columns = match law {
        44 => 2,
        61 => 1,
        _ => 0,
    };
    let spectra = at
        .integers(energy.len())?
        .into_iter()
        .map(|locator| Cursor::new(table, block, locator)?.spectrum(columns))
        .collect::<Result<Vec<_>>>()?;
    let against_energy = |column: usize| -> Vec<Tabulated1D> {
        let functions = spectra.iter();
        functions
            .map(|s| Tabulated1D::new(s.energy.clone(), s.more[column].to_vec()))
            .collect()
    };

    Ok(match law {
        44 => AngleEnergy::KalbachMann(KalbachMann {
            precompound: against_energy(0),
            slope: against_energy(1),
            energy_out: spectra.into_iter().map(|s| s.distribution).collect(),
            breakpoints,
            interpolation,
            energy,
        }),
        61 => {
            let cosines = |locator: &f64| {
                Ok(match *locator as i64 {
                    0 => Univariate::Uniform(isotropic()),
                    locator => {
                        Univariate::Tabular(Cursor::new(table, block, locator.abs())?.cosines()?)
                    }
                })
            };
            let mu = spectra
                .iter()
                .map(|s| s.more[0].iter().map(cosines).collect());
            AngleEnergy::Correlated(CorrelatedAngleEnergy {
                mu: mu.collect::<Result<_>>()?,
                energy_out: spectra.into_iter().map(|s| s.distribution).collect(),
                breakpoints,
                interpolation,
                energy,
            })
        }
        _ => AngleEnergy::Uncorrelated(UncorrelatedAngleEnergy {
            angle: None,
            energy: Some(EnergyDistribution::ContinuousTabular {
                energy_out: spectra.into_iter().map(|s| s.distribution).collect(),
                breakpoints,
                interpolation,
                energy,
            }),
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(xss: Vec<f64>) -> Table {
        Table {
            name: "1001.00c".into(),
            atomic_weight_ratio: 1.0,
            kt: 0.0,
            pairs: Vec::new(),
            nxs: vec![0; 17],
            jxs: vec![0; 33],
            xss,
        }
    }

    /// The law `law` with `data`, always used, at the start of a block at 1.
    fn law_of(law: f64, data: &[f64], q_value: Option<f64>) -> Result<Law> {
        let head = [0.0, 0.0, law, 10.0, 0.0, 2.0, 0.0, 20.0, 1.0, 1.0];
        Law::from_ace(&table([&head[..], data].concat()), 1, 1, q_value)
    }

    #[test]
    fn a_function_has_its_energies_in_ev() {
        // One region, log-log, and three points.
        let xss = vec![0.0, 1.0, 3.0, 5.0, 3.0, 1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
        let f = Cursor::new(&table(xss), 1, 1).unwrap().function().unwrap();
        assert_eq!(
            (&f.breakpoints[..], &f.interpolation[..]),
            (&[3][..], &[5][..])
        );
        assert_eq!(f.x, [1e6, 2e6, 3e6]);
        assert_eq!(f.y, [10.0, 20.0, 30.0]);
    }

    #[test]
    fn a_function_without_regions_is_straight_lines() {
        let xss = vec![0.0, 0.0, 2.0, 1.0, 2.0, 7.0, 8.0];
        let f = Cursor::new(&table(xss), 1, 1).unwrap().function().unwrap();
        assert_eq!(
            (&f.breakpoints[..], &f.interpolation[..]),
            (&[2][..], &[2][..])
        );
        assert_eq!((&f.x[..], &f.y[..]), (&[1e6, 2e6][..], &[7.0, 8.0][..]));
    }

    /// A table that is cut short, or whose numbers are not what they should be.
    #[test]
    fn a_broken_list_is_an_error_and_not_zeros() {
        let table = table(vec![0.0, 0.0, 3.0, 1.0, 2.0, 1.5, -2.0]);
        let at = |i| Cursor::new(&table, 1, i).unwrap();
        assert!(at(1).function().is_err(), "3 energies, and then the end");
        assert!(at(6).value().is_ok());
        assert!(at(7).value().is_err(), "past the end");
        assert!(at(5).integer().is_err(), "1.5");
        assert!(at(6).count().is_err(), "a length of -2");
        assert!(Cursor::new(&table, 1, -1).is_err());
        assert!(at(1).values(usize::MAX).is_err());
    }

    /// The places of a reaction's laws, as each gives the next.
    fn places(t: &Table, mut at: i64) -> Vec<i64> {
        let mut places = Vec::new();
        while at > 0 {
            places.push(at);
            at = t.xss[(t.jxs[11] + at - 1) as usize] as i64;
        }
        places
    }

    #[test]
    fn reads_every_law_li6_has() {
        let tables = crate::testdata::ace_tables(crate::testdata::LI6_ACE);
        let t = &tables[0];
        let firsts = Cursor::new(t, t.jxs[10], 1)
            .unwrap()
            .integers(t.nxs[5] as usize);
        for first in firsts.unwrap() {
            let laws = Law::all_from_ace(t, t.jxs[11], first, Some(0.0)).unwrap();
            assert_eq!(laws.len(), places(t, first).len());
            for law in laws {
                assert_eq!(law.probability.y.len(), law.probability.x.len());
                match law.distribution {
                    AngleEnergy::Uncorrelated(u) => assert!(u.energy.is_some()),
                    AngleEnergy::KalbachMann(k) => assert!(!k.energy.is_empty()),
                    AngleEnergy::Correlated(c) => assert!(!c.energy.is_empty()),
                    AngleEnergy::NBodyPhaseSpace(n) => assert!(n.n_particles > 0),
                }
            }
        }
    }

    #[test]
    fn laws_that_cannot_be_read_are_refused() {
        assert!(law_of(3.0, &[1.0, 0.9], None).is_ok());
        for law in [5.0, 99.0] {
            let error = law_of(law, &[1.0, 0.9], None).unwrap_err().to_string();
            assert!(error.contains(&format!("law {law}")), "{error}");
        }
        // N bodies share the reaction's energy, so its Q value has to be known.
        assert!(law_of(66.0, &[3.0, 4.0], Some(-1e6)).is_ok());
        assert!(law_of(66.0, &[3.0, 4.0], None).is_err());
    }

    #[test]
    fn laws_that_point_at_each_other_are_refused() {
        // Two laws, each with the other as its next.
        let law = |next: f64| [next, 3.0, 19.0, 0.0, 2.0, 0.0, 20.0, 1.0, 1.0];
        let round = [&[0.0][..], &law(10.0), &law(1.0), &[1.0, 0.9]].concat();
        assert!(Law::all_from_ace(&table(round), 1, 1, None).is_err());
        let line = [&[0.0][..], &law(10.0), &law(0.0), &[1.0, 0.9]].concat();
        assert_eq!(
            Law::all_from_ace(&table(line), 1, 1, None).unwrap().len(),
            2
        );
    }

    /// Two lines and a continuum of three points, in one spectrum of law 4.
    #[test]
    fn lines_and_a_continuum_are_told_apart() {
        let data = [
            0.0, 1.0, 14.0, 14.0, // one incident energy, whose spectrum is at 14
            22.0, 5.0, // two lines, straight lines between the rest
            1.0, 2.0, 0.5, 1.0, 3.0, // energies
            0.25, 0.25, 0.2, 0.2, 0.2, // probabilities, then densities
            0.25, 0.5, 0.5, 0.6, 1.0, // running sums
        ];
        let law = law_of(4.0, &data, None).unwrap();
        let AngleEnergy::Uncorrelated(u) = law.distribution else {
            panic!("law 4 has no angle");
        };
        let Some(EnergyDistribution::ContinuousTabular { energy_out, .. }) = u.energy else {
            panic!("law 4 is tabulated");
        };
        let Univariate::Mixture(mixture) = &energy_out[0] else {
            panic!("lines and a continuum: {energy_out:?}");
        };
        assert_eq!(mixture.probability, [0.5, 0.5]);
        let [Univariate::Discrete(lines), Univariate::Tabular(rest)] = &mixture.distribution[..]
        else {
            panic!("the lines come first");
        };
        assert_eq!(
            (&lines.x[..], &lines.p[..]),
            (&[1e6, 2e6][..], &[0.25; 2][..])
        );
        assert_eq!(rest.x, [0.5e6, 1e6, 3e6]);
        assert_eq!(rest.p, [0.2 / 1e6; 3]);
        assert_eq!(rest.c.as_deref(), Some(&[0.5, 0.6, 1.0][..]));
        assert_eq!(rest.interpolation, Interpolation::LinearLinear);
    }

    /// A cosine's table, 32 ranges that are equally likely, and no table at all.
    #[test]
    fn the_sign_of_a_locator_says_what_it_points_to() {
        let edges: Vec<f64> = (0..33)
            .map(|i| (f64::from(i) / 16.0 - 1.0).powi(3))
            .collect();
        let list = [0.0, 3.0, 1.0, 2.0, 3.0, 0.0, -8.0, 16.0];
        let cosines = [2.0, 2.0, -1.0, 1.0, 0.5, 0.5, 0.0, 1.0];
        let xss = [&list[..], &cosines, &edges].concat();
        let d = AngleDistribution::from_ace(&table(xss), 1, 1).unwrap();
        assert_eq!(d.energy, [1e6, 2e6, 3e6]);
        assert!(matches!(d.mu[0], AngleAtEnergy::Isotropic(_)));
        let [_, AngleAtEnergy::Tabular(tabulated), AngleAtEnergy::Tabular(ranges)] = &d.mu[..]
        else {
            panic!("two tables: {:?}", d.mu);
        };
        assert_eq!(tabulated.p, [0.5, 0.5]);
        assert_eq!(ranges.x, edges);
        for (i, x) in ranges.x.windows(2).enumerate() {
            assert!((ranges.p[i] * (x[1] - x[0]) - 1.0 / 32.0).abs() < 1e-15);
        }
    }
}
