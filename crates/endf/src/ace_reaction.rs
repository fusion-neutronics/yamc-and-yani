//! Reactions, with what comes out of them, from a neutron ACE table.
//!
//! The blocks are named as in the format's specification, which
//! [`crate::ace_blocks`] cites with the rest of what is read here.

use std::collections::BTreeSet;

use crate::ace::Table;
use crate::ace_blocks::{bad, in_ev, isotropic, Cursor, Law};
use crate::angle_energy::{AngleAtEnergy, AngleDistribution, AngleEnergy, UncorrelatedAngleEnergy};
use crate::data::{temperature_str, EV_PER_MEV};
use crate::error::Result;
use crate::function::{Polynomial, Tabulated1D};
use crate::product::{EmissionMode, Product, Yield};
use crate::reaction::Reaction;

// Where JXS has the start of each block.
pub(crate) const ESZ: usize = 1;
const NU: usize = 2;
const MTR: usize = 3;
const LQR: usize = 4;
const TYR: usize = 5;
const LSIG: usize = 6;
const SIG: usize = 7;
const LAND: usize = 8;
const AND: usize = 9;
const LDLW: usize = 10;
const DLW: usize = 11;
const MTRP: usize = 13;
const LSIGP: usize = 14;
const SIGP: usize = 15;
const LANDP: usize = 16;
const ANDP: usize = 17;
const LDLWP: usize = 18;
const DLWP: usize = 19;
const DNU: usize = 24;
const BDD: usize = 25;
const DNEDL: usize = 26;
const DNED: usize = 27;

/// Entry `i`, counted from one, of a block that has one for each reaction.
pub(crate) fn entry(table: &Table, block: usize, i: i64) -> Result<Cursor<'_>> {
    Cursor::new(table, table.jxs[block], i)
}

/// NXS(`i`), the length of a list.
pub(crate) fn length(table: &Table, i: usize) -> Result<usize> {
    let n = table.nxs[i];
    usize::try_from(n).map_err(|_| bad(format!("NXS({i}) is {n}")))
}

/// A cross section from `n` consecutive values, the first of which is for point
/// `first` of the table's energies, counted from one. A processed cross section
/// can be slightly negative, and that is taken as zero.
fn on_grid(table: &Table, first: usize, mut values: Cursor, n: usize) -> Result<Tabulated1D> {
    let points = length(table, 3)?;
    if first == 0 || first + n > points + 1 {
        return Err(bad(format!(
            "{n} cross sections from energy {first} of {points}"
        )));
    }
    let energy = entry(table, ESZ, first as i64)?.values(n)?;
    let values = values.values(n)?.iter();
    let mut xs = Tabulated1D::new(in_ev(energy), values.map(|v| v.max(0.0)).collect());
    xs.threshold_idx = Some(first - 1);
    Ok(xs)
}

/// The same angular distribution, isotropic, from one energy to another.
fn isotropic_between(low: f64, high: f64) -> AngleDistribution {
    AngleDistribution {
        energy: vec![low, high],
        mu: vec![AngleAtEnergy::Isotropic(isotropic()); 2],
    }
}

impl Reaction {
    /// Read one reaction. The table lists them from 1 on, and has elastic
    /// scattering apart from the list: it is reaction 0 here.
    pub fn from_ace(table: &Table, i_reaction: i64) -> Result<Reaction> {
        let mut rx;
        let xs;
        if i_reaction == 0 {
            // The energies, the total, the absorption and then this.
            let n = length(table, 3)?;
            xs = on_grid(table, 1, entry(table, ESZ, 3 * n as i64 + 1)?, n)?;
            rx = Reaction::new(2);
            // The outgoing energy follows from the angle.
            rx.products.push(Product {
                distribution: vec![AngleEnergy::Uncorrelated(UncorrelatedAngleEnergy::default())],
                ..Product::new("neutron")
            });
        } else {
            rx = Reaction::new(entry(table, MTR, i_reaction)?.integer()? as i32);
            rx.q_reaction = entry(table, LQR, i_reaction)?.value()? * EV_PER_MEV;

            let locator = entry(table, LSIG, i_reaction)?.integer()?;
            let mut at = entry(table, SIG, locator)?;
            let (first, n) = (at.count()?, at.count()?);
            let mut values = on_grid(table, first, at, n)?;
            if rx.mt == 444 {
                // The damage energy.
                values.y.iter_mut().for_each(|y| *y *= EV_PER_MEV);
            }
            xs = values;

            // How many neutrons come out, with the frame as its sign.
            let released = entry(table, TYR, i_reaction)?.integer()?;
            rx.center_of_mass = released < 0;
            // The reactions that release neutrons are first in the list.
            if i_reaction <= table.nxs[5] {
                add_neutrons(table, i_reaction, released.abs(), &mut rx)?;
            }
        }
        rx.xs.insert(temperature_str(table.temperature()), xs);

        if i_reaction <= table.nxs[5] {
            let angle = match entry(table, LAND, i_reaction + 1)?.integer()? {
                0 => {
                    let last = entry(table, ESZ, table.nxs[3])?.value()?;
                    Some(isotropic_between(0.0, last * EV_PER_MEV))
                }
                locator @ 1.. => Some(AngleDistribution::from_ace(table, table.jxs[AND], locator)?),
                // The law for the energy has the angle too.
                _ => None,
            };
            for distribution in &mut rx.products[0].distribution {
                if let AngleEnergy::Uncorrelated(apart) = distribution {
                    apart.angle.clone_from(&angle);
                }
            }
        }

        let photons = photon_products_ace(table, &rx)?;
        rx.products.extend(photons);
        Ok(rx)
    }
}

/// Add the neutrons of reaction `i_reaction`, those that the angular distribution
/// is for first. `released` is |TY| (Table 13).
fn add_neutrons(table: &Table, i_reaction: i64, released: i64, rx: &mut Reaction) -> Result<()> {
    if released == 19 {
        (rx.products, rx.derived_products) = fission_neutrons(table)?;
    } else {
        let yield_ = if released > 100 {
            Yield::Tabulated(entry(table, DLW, released - 100)?.function()?)
        } else {
            Yield::Polynomial(Polynomial::new(vec![released as f64]))
        };
        rx.products.push(Product {
            yield_,
            ..Product::new("neutron")
        });
    }

    let first = entry(table, LDLW, i_reaction)?.integer()?;
    for law in Law::all_from_ace(table, table.jxs[DLW], first, Some(rx.q_reaction))? {
        rx.products[0].applicability.push(law.probability);
        rx.products[0].distribution.push(law.distribution);
    }
    Ok(())
}

/// The neutrons of a fission: the prompt ones, or all of them where the table does
/// not tell the two apart, and then each group of delayed ones. The second list
/// has the total where the prompt ones are given with it.
fn fission_neutrons(table: &Table) -> Result<(Vec<Product>, Vec<Product>)> {
    if table.jxs[NU] == 0 {
        return Err(bad("a fission with no number of neutrons"));
    }
    let neutron = |emission_mode, at| -> Result<Product> {
        Ok(Product {
            emission_mode,
            yield_: neutrons_per_fission(at)?,
            ..Product::new("neutron")
        })
    };
    let delayed = table.jxs[DNU] > 0;

    // One array, or minus the length of the first of two.
    let start = entry(table, NU, 1)?;
    let mut after = start;
    let length = after.integer()?;
    let (mut products, derived) = if length < 0 {
        let total = entry(table, NU, 2 - length)?;
        (
            vec![neutron(EmissionMode::Prompt, after)?],
            vec![neutron(EmissionMode::Total, total)?],
        )
    } else if delayed {
        (vec![neutron(EmissionMode::Prompt, start)?], vec![])
    } else {
        (vec![neutron(EmissionMode::Total, start)?], vec![])
    };
    if delayed {
        products.extend(delayed_neutrons(table)?);
    }
    Ok((products, derived))
}

/// A number of neutrons against the incident energy (Tables 6 and 7).
fn neutrons_per_fission(mut at: Cursor) -> Result<Yield> {
    match at.integer()? {
        1 => {
            // In powers of the energy in MeV.
            let n = at.count()?;
            let in_mev = at.values(n)?.iter().zip(0..);
            let coefficients = in_mev.map(|(c, power)| c * EV_PER_MEV.powi(-power));
            Ok(Yield::Polynomial(Polynomial::new(coefficients.collect())))
        }
        2 => Ok(Yield::Tabulated(at.function()?)),
        form => Err(bad(format!(
            "a number of fission neutrons in form {form}, not 1 or 2"
        ))),
    }
}

/// The delayed neutrons, one product for each group of precursors (Table 8).
fn delayed_neutrons(table: &Table) -> Result<Vec<Product>> {
    let Yield::Tabulated(all) = neutrons_per_fission(entry(table, DNU, 1)?)? else {
        return Err(bad("a number of delayed neutrons that is not tabulated"));
    };

    let mut at = entry(table, BDD, 1)?;
    let (mut rates, mut shares) = (Vec::new(), Vec::new());
    for _ in 0..length(table, 8)? {
        // Per shake, which is 10 ns.
        rates.push(at.value()? * 1e8);
        shares.push(at.function()?);
    }

    let groups = (1..).zip(rates).zip(group_yields(&all, &shares));
    groups
        .map(|((group, decay_rate), yield_)| {
            let locator = entry(table, DNEDL, group)?.integer()?;
            let law = Law::from_ace(table, table.jxs[DNED], locator, None)?;
            Ok(Product {
                emission_mode: EmissionMode::Delayed,
                decay_rate,
                yield_: Yield::Tabulated(yield_),
                distribution: vec![law.distribution],
                ..Product::new("neutron")
            })
        })
        .collect()
}

/// The part of the yield `all` that is due to each group, given the groups'
/// shares. In a file those add up to one only as far as its digits go, so each is
/// divided by their sum.
fn group_yields(all: &Tabulated1D, shares: &[Tabulated1D]) -> Vec<Tabulated1D> {
    let share_of = |share: f64, sum: f64| if sum > 0.0 { share / sum } else { 0.0 };
    let constant = |f: &Tabulated1D| f.y.windows(2).all(|y| y[0] == y[1]);
    if shares.iter().all(constant) {
        let share = |f: &Tabulated1D| f.y.first().copied().unwrap_or(0.0);
        let sum = shares.iter().map(share).sum();
        let part = |f: &Tabulated1D| {
            let mut part = all.clone();
            let share = share_of(share(f), sum);
            part.y.iter_mut().for_each(|y| *y *= share);
            part
        };
        return shares.iter().map(part).collect();
    }

    // At every energy that one of the functions has a point at.
    let functions = shares.iter().chain([all]);
    let mut energy: Vec<f64> = functions.flat_map(|f| f.x.iter().copied()).collect();
    energy.sort_by(f64::total_cmp);
    energy.dedup();
    let part = |f: &Tabulated1D| {
        let y = energy.iter().map(|&e| {
            let sum = shares.iter().map(|f| f.eval(e)).sum();
            all.eval(e) * share_of(f.eval(e), sum)
        });
        Tabulated1D::new(energy.clone(), y.collect())
    };
    shares.iter().map(part).collect()
}

/// The reactions that the table has photons for.
pub(crate) fn photon_reactions(table: &Table) -> Result<BTreeSet<i32>> {
    let photons = entry(table, MTRP, 1)?.integers(length(table, 6)?)?;
    Ok(photons.iter().map(|mt| (mt / 1000) as i32).collect())
}

/// The photons that the table has for a reaction. Photon `n` of reaction MT is
/// listed as `1000 MT + n`.
pub(crate) fn photon_products_ace(table: &Table, rx: &Reaction) -> Result<Vec<Product>> {
    let photons = entry(table, MTRP, 1)?.integers(length(table, 6)?)?;
    let of_reaction = (1..)
        .zip(photons)
        .filter(|(_, mt)| mt / 1000 == i64::from(rx.mt));
    of_reaction
        .map(|(i, mt)| {
            let locator = |block: usize| entry(table, block, i)?.integer();
            let mut at = entry(table, SIGP, locator(LSIGP)?)?;
            let yield_ = match at.integer()? {
                12 | 16 => {
                    // The reaction whose cross section it goes with: this one.
                    at.integer()?;
                    at.function()?
                }
                13 => {
                    let (first, n) = (at.count()?, at.count()?);
                    per_reaction(on_grid(table, first, at, n)?, rx)?
                }
                form => {
                    return Err(bad(format!(
                        "photon {mt} is given in form {form}, not 12, 13 or 16"
                    )))
                }
            };

            let law = Law::from_ace(table, table.jxs[DLWP], locator(LDLWP)?, None)?;
            let AngleEnergy::Uncorrelated(mut distribution) = law.distribution else {
                return Err(bad(format!(
                    "photon {mt} has its angle and energy in one law"
                )));
            };
            distribution.angle = Some(match locator(LANDP)? {
                0 => {
                    let end = |e: Option<&f64>| e.copied().unwrap_or(0.0);
                    isotropic_between(end(yield_.x.first()), end(yield_.x.last()))
                }
                locator => AngleDistribution::from_ace(table, table.jxs[ANDP], locator)?,
            });
            Ok(Product {
                yield_: Yield::Tabulated(yield_),
                distribution: vec![AngleEnergy::Uncorrelated(distribution)],
                ..Product::new("photon")
            })
        })
        .collect()
}

/// The yield that a production cross section amounts to. It and the reaction's
/// cross section are on the same grid.
fn per_reaction(mut production: Tabulated1D, rx: &Reaction) -> Result<Tabulated1D> {
    let xs = rx.xs.values().next();
    let xs = xs.ok_or_else(|| bad(format!("photons of MT={}, which has no xs", rx.mt)))?;
    let start = |f: &Tabulated1D| f.threshold_idx.unwrap_or(0);
    let (from, reaction_from) = (start(&production), start(xs));
    for (i, y) in (from..).zip(&mut production.y) {
        let xs = i.checked_sub(reaction_from).and_then(|i| xs.y.get(i));
        *y = match xs {
            Some(&xs) if xs > 0.0 => *y / xs,
            _ => 0.0,
        };
    }
    production.threshold_idx = None;
    Ok(production)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ace;

    fn li6() -> ace::Table {
        crate::testdata::ace_tables(crate::testdata::LI6_ACE).remove(0)
    }

    #[test]
    fn elastic_scattering_is_index_zero() {
        let t = li6();
        let rx = Reaction::from_ace(&t, 0).unwrap();
        assert_eq!(rx.mt, 2);
        assert_eq!(rx.name().as_deref(), Some("(n,elastic)"));

        // Its cross section spans the whole grid, unlike a threshold reaction.
        let xs = rx.xs.values().next().unwrap();
        assert_eq!(xs.x.len(), t.nxs[3] as usize);
        assert!(xs.y.iter().all(|&v| v >= 0.0));
        // The temperature keys the table, and it is the file's own.
        assert_eq!(
            rx.xs.keys().next().unwrap(),
            &crate::data::temperature_str(t.temperature())
        );

        // One neutron, with an angular distribution but no energy one: the
        // outgoing energy follows from the kinematics.
        assert_eq!(rx.products.len(), 1);
        let AngleEnergy::Uncorrelated(u) = &rx.products[0].distribution[0] else {
            panic!("elastic scattering is uncorrelated");
        };
        assert!(u.angle.is_some());
        assert!(u.energy.is_none());
    }

    #[test]
    fn a_threshold_reaction_starts_where_it_opens() {
        let t = li6();
        // Index 2 is MT=51, the first inelastic level.
        let rx = Reaction::from_ace(&t, 2).unwrap();
        assert_eq!(rx.mt, 51);
        assert!(rx.q_reaction < 0.0, "an inelastic level costs energy");

        let xs = rx.xs.values().next().unwrap();
        assert!(xs.x.len() < t.nxs[3] as usize);
        // It opens above the threshold the Q value implies.
        assert!(xs.x[0] > rx.q_reaction.abs());
    }

    #[test]
    fn a_constant_multiplicity_becomes_a_polynomial_yield() {
        let t = li6();
        let rx = Reaction::from_ace(&t, 2).unwrap();
        let neutron = rx.products.iter().find(|p| p.name == "neutron").unwrap();
        // TY = 1 for a level reaction: one neutron out, whatever the energy.
        assert_eq!(
            neutron.yield_,
            Yield::Polynomial(Polynomial::new(vec![1.0]))
        );
        assert_eq!(neutron.yield_.eval(1.0e6), 1.0);
    }

    #[test]
    fn every_reaction_in_the_table_reads() {
        let t = li6();
        let mts: Vec<i32> = (0..=t.nxs[4])
            .map(|i| Reaction::from_ace(&t, i).unwrap().mt)
            .collect();
        // Elastic first, then the reactions MTR lists, in its order.
        assert_eq!(mts[0], 2);
        assert_eq!(
            mts[1..],
            (1..=t.nxs[4])
                .map(|i| t.xss[(t.jxs[3] + i - 1) as usize] as i32)
                .collect::<Vec<_>>()
        );
        // Li6 has no fission, so nothing is a derived product.
        assert!((0..=t.nxs[4]).all(|i| {
            Reaction::from_ace(&t, i)
                .unwrap()
                .derived_products
                .is_empty()
        }));
    }

    #[test]
    fn photon_production_is_attached_to_the_reaction_that_makes_it() {
        let t = li6();
        let mut photons = 0;
        for i in 0..=t.nxs[4] {
            let rx = Reaction::from_ace(&t, i).unwrap();
            for photon in rx.products.iter().filter(|p| p.name == "photon") {
                photons += 1;
                // A photon always carries a distribution, and the angle is
                // filled in even when the file gives none.
                let AngleEnergy::Uncorrelated(u) = &photon.distribution[0] else {
                    panic!("photon production is uncorrelated");
                };
                assert!(u.angle.is_some());
                assert!(u.energy.is_some());
            }
        }
        // NXS(6) counts the photon production reactions, and each belongs to
        // exactly one neutron reaction.
        assert_eq!(photons, t.nxs[6] as usize);
    }

    /// A table with nothing in it but the blocks given, as `(JXS index, values)`.
    fn table_of(blocks: &[(usize, &[f64])], nxs: &[(usize, i64)]) -> ace::Table {
        let mut table = ace::Table {
            name: "92235.00c".into(),
            atomic_weight_ratio: 233.0,
            kt: 2.53e-8,
            pairs: Vec::new(),
            nxs: vec![0; 17],
            jxs: vec![0; 33],
            xss: vec![0.0],
        };
        for &(block, values) in blocks {
            table.jxs[block] = table.xss.len() as i64;
            table.xss.extend_from_slice(values);
        }
        for &(i, n) in nxs {
            table.nxs[i] = n;
        }
        table
    }

    /// Two groups of delayed neutrons. Each has a level of 1 MeV as its spectrum.
    fn delayed(shares: [&[f64]; 2]) -> Vec<Product> {
        let number = [2.0, 0.0, 2.0, 1.0, 5.0, 0.01, 0.03];
        let groups = [&[1e-9][..], shares[0], &[2e-9], shares[1]].concat();
        let spectra = [0.0, 3.0, 8.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.9];
        let blocks = [
            (DNU, &number[..]),
            (BDD, &groups),
            (DNEDL, &[1.0, 1.0]),
            (DNED, &spectra),
        ];
        delayed_neutrons(&table_of(&blocks, &[(8, 2)])).unwrap()
    }

    #[test]
    fn the_shares_of_the_delayed_groups_are_made_to_add_up_to_one() {
        let constant = |y: f64| [0.0, 2.0, 1.0, 5.0, y, y];
        let groups = delayed([&constant(0.3), &constant(0.6)]);
        assert_eq!(groups.len(), 2);
        assert!((groups[1].decay_rate - 0.2).abs() < 1e-15);
        for (group, share) in groups.iter().zip([1.0 / 3.0, 2.0 / 3.0]) {
            for (energy, all) in [(1e6, 0.01), (5e6, 0.03)] {
                assert!((group.yield_.eval(energy) - all * share).abs() < 1e-15);
            }
        }
    }

    /// One group's share changes with energy, and the other's does not. They are
    /// divided by their sum at each energy, not by that of the constant ones.
    #[test]
    fn delayed_groups_whose_shares_change_with_energy_add_up_too() {
        let groups = delayed([
            &[0.0, 2.0, 1.0, 5.0, 0.3, 0.3],
            &[0.0, 3.0, 1.0, 2.0, 5.0, 0.6, 0.5, 0.2],
        ]);
        for (energy, all, share) in [
            (1e6, 0.01, 1.0 / 3.0),
            (2e6, 0.015, 0.375),
            (5e6, 0.03, 0.6),
        ] {
            let yields = [0, 1].map(|i: usize| groups[i].yield_.eval(energy));
            assert!((yields[0] - all * share).abs() < 1e-15, "at {energy}");
            assert!((yields[0] + yields[1] - all).abs() < 1e-15, "at {energy}");
        }
    }

    /// Both numbers of neutrons are given: the prompt one, a polynomial in MeV,
    /// and the total, a table.
    #[test]
    fn prompt_and_total_fission_neutrons_are_told_apart() {
        let numbers = [-4.0, 1.0, 2.0, 2.4, 0.1, 2.0, 0.0, 2.0, 0.0, 10.0, 2.5, 3.5];
        let table = table_of(&[(NU, &numbers)], &[]);
        let (products, derived) = fission_neutrons(&table).unwrap();
        assert_eq!(products.len(), 1);
        assert_eq!(products[0].emission_mode, EmissionMode::Prompt);
        assert!((products[0].yield_.eval(2e6) - 2.6).abs() < 1e-12);
        assert_eq!(derived[0].emission_mode, EmissionMode::Total);
        assert!((derived[0].yield_.eval(2e6) - 2.7).abs() < 1e-12);

        // One number, and no delayed neutrons that it could be without.
        let table = table_of(&[(NU, &numbers[1..5])], &[]);
        let (products, derived) = fission_neutrons(&table).unwrap();
        assert_eq!(products[0].emission_mode, EmissionMode::Total);
        assert!(derived.is_empty());
    }

    /// Photons given as a production cross section that starts below the reaction.
    #[test]
    fn a_photon_production_cross_section_becomes_a_yield() {
        let grid = [1.0, 2.0, 3.0, 4.0];
        let table = table_of(
            &[(ESZ, &grid), (SIGP, &[2.0, 3.0, 0.5, 0.6, 0.8])],
            &[(3, 4)],
        );
        let mut at = entry(&table, SIGP, 1).unwrap();
        let (first, n) = (at.count().unwrap(), at.count().unwrap());
        let production = on_grid(&table, first, at, n).unwrap();

        let mut rx = Reaction::new(51);
        let mut xs = Tabulated1D::new(vec![3e6, 4e6], vec![0.0, 0.2]);
        xs.threshold_idx = Some(2);
        rx.xs.insert("294K".into(), xs);
        let photons = per_reaction(production, &rx).unwrap();
        assert_eq!(photons.x, [2e6, 3e6, 4e6]);
        assert_eq!(photons.y, [0.0, 0.0, 0.8 / 0.2]);
    }

    #[test]
    fn a_cross_section_that_leaves_the_grid_is_refused() {
        let table = table_of(&[(ESZ, &[1.0, 2.0, 3.0, 0.1, 0.2, 0.3])], &[(3, 3)]);
        let values = |i| entry(&table, ESZ, i).unwrap();
        assert!(on_grid(&table, 2, values(1), 2).is_ok());
        assert!(on_grid(&table, 2, values(1), 3).is_err());
        assert!(on_grid(&table, 0, values(1), 1).is_err());
    }
}
