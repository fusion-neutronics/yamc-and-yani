//! The scattering of thermal neutrons by bound atoms, from an ACE table.
//!
//! Written from chapter 6 of the format's specification, which
//! [`crate::ace_blocks`] cites. A table is for one temperature. Of its elastic part
//! only the cross sections are read: the angles follow from the evaluation in closed
//! form.

use crate::ace::{Table, TableType};
use crate::ace_blocks::{bad, in_ev, Cursor};
use crate::ace_reaction::{entry, length};
use crate::data::EV_PER_MEV;
use crate::error::Result;

// Where JXS has the start of each block.
const ITIE: usize = 1;
const ITXE: usize = 3;
const ITCE: usize = 4;
const ITCEI: usize = 7;

/// What comes out of inelastic scattering at one incident energy.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OutgoingDistribution {
    /// The outgoing energies in eV.
    pub energy_out: Vec<f64>,
    /// The probability density at each, in 1/eV, and the cumulative probability. Both are
    /// as in the table, which may not be normalised to the last digit.
    pub pdf: Vec<f64>,
    pub cdf: Vec<f64>,
    /// The cosines at each, [`ThermalAce::cosines`] of them, equally likely and in
    /// ascending order.
    pub mu: Vec<f64>,
}

/// A function at the energies in eV that come first.
pub type AtEnergies = (Vec<f64>, Vec<f64>);

/// A table for thermal neutrons.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ThermalAce {
    /// The temperature in kelvin, and kT in eV.
    pub temperature: f64,
    pub kt: f64,
    /// The nuclides it is for, as 1000 Z + A.
    pub zaids: Vec<i64>,
    /// The inelastic cross section in barns.
    pub inelastic_energy: Vec<f64>,
    pub inelastic_xs: Vec<f64>,
    /// What comes out at each of those energies, and how many cosines each outgoing energy
    /// has.
    pub outgoing: Vec<OutgoingDistribution>,
    pub cosines: usize,
    /// Coherent elastic scattering: at each Bragg edge the cross section times the energy,
    /// in eV barn, which stays the same up to the next edge.
    pub coherent: Option<AtEnergies>,
    /// The incoherent elastic cross section in barns.
    pub incoherent: Option<AtEnergies>,
}

/// A cross section: `N`, then as many energies, then as many values.
fn cross_section(block: &mut Cursor) -> Result<AtEnergies> {
    let n = block.count()?;
    Ok((in_ev(block.values(n)?), block.values(n)?.to_vec()))
}

/// The distribution of `n` outgoing energies, each with its density, its cumulative
/// probability and its cosines.
///
/// Scattering to zero energy has no probability (ENDF-102 eq. 7.6), but a table can start
/// above that with some probability used up. Zero is then put in front, with cosines spread
/// evenly.
fn outgoing(at: &mut Cursor, n: usize, cosines: usize) -> Result<OutgoingDistribution> {
    let mut out = OutgoingDistribution::default();
    let mut push = |energy, density, cumulative, mut mu: Vec<f64>| {
        mu.sort_by(f64::total_cmp);
        out.energy_out.push(energy);
        out.pdf.push(density);
        out.cdf.push(cumulative);
        out.mu.extend(mu);
    };
    for j in 0..n {
        let [energy, density, cumulative] = [at.value()?, at.value()?, at.value()?];
        let mu = at.values(cosines)?;
        if let Some(mu) = mu.iter().find(|mu| mu.abs() > 1.0) {
            return Err(bad(format!("a scattering cosine of {mu}")));
        }
        if j == 0 && cumulative > 0.0 {
            let middle = |k| (2 * k + 1) as f64 / cosines as f64 - 1.0;
            push(0.0, 0.0, 0.0, (0..cosines).map(middle).collect());
        }
        let (energy, density) = (energy * EV_PER_MEV, density / EV_PER_MEV);
        push(energy, density, cumulative, mu.to_vec());
    }
    Ok(out)
}

impl ThermalAce {
    /// Read a table. One that gives equally likely outgoing energies in place of a
    /// distribution is refused: NJOY is never asked for those here.
    pub fn from_ace(table: &Table) -> Result<ThermalAce> {
        if table.data_type()? != TableType::ThermalScattering {
            return Err(bad(format!("{} is not for thermal neutrons", table.name)));
        }
        let (mode, energies) = (length(table, 5)?, length(table, 7)?);
        if energies != 2 {
            return Err(bad(format!(
                "{} has equally probable outgoing energies, not a distribution of them",
                table.name
            )));
        }
        let cosines = match length(table, 3)? {
            0 | 1 => return Err(bad(format!("{} has no scattering cosines", table.name))),
            n => n - 1,
        };

        let (inelastic_energy, inelastic_xs) = cross_section(&mut entry(table, ITIE, 1)?)?;
        let n = inelastic_energy.len();
        let mut lists = entry(table, ITXE, 1)?;
        let (starts, lengths) = (lists.integers(n)?, lists.integers(n)?);
        let distribution = |(start, n): (i64, i64)| {
            let n = usize::try_from(n).map_err(|_| bad(format!("{n} outgoing energies")))?;
            // The start is one before the first value, and counts from the front of XSS.
            outgoing(&mut Cursor::new(table, 1, start + 1)?, n, cosines)
        };
        let outgoing = starts.into_iter().zip(lengths).map(distribution);
        let outgoing = outgoing.collect::<Result<_>>()?;

        let read = |block| cross_section(&mut entry(table, block, 1)?);
        let (coherent, incoherent) = match mode {
            0 => (None, None),
            3 => (None, Some(read(ITCE)?)),
            4 => (Some(read(ITCE)?), None),
            5 => (Some(read(ITCE)?), Some(read(ITCEI)?)),
            _ => return Err(bad(format!("{} has elastic mode {mode}", table.name))),
        };
        let nuclides = table.pairs.iter().map(|&(za, _)| za).filter(|&za| za > 0);

        Ok(ThermalAce {
            temperature: table.temperature(),
            kt: table.kt * EV_PER_MEV,
            zaids: nuclides.collect(),
            inelastic_energy,
            inelastic_xs,
            outgoing,
            cosines,
            coherent: coherent.map(|(edges, factors)| (edges, in_ev(&factors))),
            incoherent,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three tables: continuous with incoherent elastic scattering, discrete, and continuous
    /// with both kinds of elastic scattering.
    fn tables() -> Vec<Table> {
        crate::testdata::ace_tables(include_bytes!("../fixtures/synthetic-thermal.ace.xz"))
    }

    fn close(a: &[f64], b: &[f64]) -> bool {
        let near = |(a, b): (&f64, &f64)| (a - b).abs() <= 1e-12 * b.abs();
        a.len() == b.len() && a.iter().zip(b).all(near)
    }

    #[test]
    fn reads_the_inelastic_part() {
        let t = ThermalAce::from_ace(&tables()[0]).unwrap();
        assert_eq!(t.zaids, [1001, 8016]);
        assert!(close(&t.inelastic_energy, &[1.0e-5, 1.0e-3, 4.0]));
        assert_eq!(t.inelastic_xs, [2.0, 3.0, 4.0]);
        assert_eq!((t.outgoing.len(), t.cosines), (3, 4));
        for out in &t.outgoing {
            assert_eq!(out.mu.len(), 4 * out.energy_out.len());
            assert!(out.mu.chunks(4).all(<[f64]>::is_sorted), "{:?}", out.mu);
        }
    }

    #[test]
    fn a_distribution_starts_at_zero() {
        let t = ThermalAce::from_ace(&tables()[0]).unwrap();
        // The first starts at a cumulative probability of 0.5, at 1 meV.
        let out = &t.outgoing[0];
        assert_eq!((out.energy_out[0], out.pdf[0], out.cdf[0]), (0.0, 0.0, 0.0));
        assert_eq!(out.mu[..4], [-0.75, -0.25, 0.25, 0.75]);
        let second = [out.energy_out[1], out.pdf[1], out.cdf[1]];
        assert!(close(&second, &[1.0e-3, 0.1, 0.5]));
        // The next starts at zero as it is.
        assert_eq!(t.outgoing[1].cdf[0], 0.0);
        assert!(t.outgoing[1].cdf[1] > 0.0);
    }

    #[test]
    fn reads_either_kind_of_elastic_scattering() {
        let tables = tables();
        let t = ThermalAce::from_ace(&tables[0]).unwrap();
        assert!(t.coherent.is_none());
        assert_eq!(t.incoherent.unwrap().0.len(), 3);

        let mut both = tables[2].clone();
        let t = ThermalAce::from_ace(&both).unwrap();
        let (edges, factors) = t.coherent.clone().unwrap();
        assert!(close(&edges, &[1.0e-3, 5.0e-3, 2.0e-2]));
        // In MeV barn in the table.
        assert!(close(&factors, &[1.0, 2.0, 3.0]));
        assert_eq!(t.incoherent.unwrap().1, [4.0, 3.0, 2.0]);

        // The first block alone.
        both.nxs[5] = 4;
        let alone = ThermalAce::from_ace(&both).unwrap();
        assert_eq!((alone.coherent, alone.incoherent), (t.coherent, None));
        both.nxs[5] = 0;
        let none = ThermalAce::from_ace(&both).unwrap();
        assert_eq!((none.coherent, none.incoherent), (None, None));
        both.nxs[5] = 6;
        assert!(ThermalAce::from_ace(&both).is_err());
    }

    #[test]
    fn refuses_what_it_does_not_read() {
        let discrete = ThermalAce::from_ace(&tables()[1]).unwrap_err().to_string();
        assert!(discrete.contains("equally probable"), "{discrete}");
        let li6 = crate::testdata::ace_tables(crate::testdata::LI6_ACE).remove(0);
        assert!(ThermalAce::from_ace(&li6).is_err());
        // A table that ends early.
        let mut short = tables().remove(0);
        short.xss.truncate(20);
        assert!(ThermalAce::from_ace(&short).is_err());
    }
}
