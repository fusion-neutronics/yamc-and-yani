//! A nuclide's data for neutrons, from the ACE tables NJOY makes of its evaluation.

use std::collections::{BTreeMap, BTreeSet};

use crate::ace::{Table, TableType};
use crate::ace_blocks::{bad, in_ev};
use crate::ace_reaction::{entry, length, photon_products_ace, photon_reactions, ESZ};
use crate::data::{gnds_name, sum_components, temperature_str, EV_PER_MEV, K_BOLTZMANN};
use crate::error::{Error, Result};
use crate::function::Tabulated1D;
use crate::material::Material;
use crate::reaction::Reaction;
use crate::urr::ProbabilityTables;

/// The reactions that count what others do, and are not in the sum rules: the production of
/// each light particle, and the energy that damages a material.
const COUNT_OTHERS: [i32; 6] = [203, 204, 205, 206, 207, 444];

/// The reactions that a table can have by level only, and are given as sums as well: those
/// that turn the nuclide into another.
const TRANSMUTATIONS: [i32; 6] = [16, 103, 104, 105, 106, 107];

/// What neutrons do to one nuclide.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IncidentNeutron {
    pub atomic_number: u32,
    pub mass_number: u32,
    /// Which isomer it is, 0 for the ground state.
    pub metastable: u32,
    pub atomic_weight_ratio: Option<f64>,
    /// The temperatures of the data, as kT in eV.
    pub k_ts: Vec<f64>,
    /// The reactions by MT.
    pub reactions: BTreeMap<i32, Reaction>,
    /// The energies in eV that all cross sections are given at, by temperature.
    pub energy: BTreeMap<String, Vec<f64>>,
    /// The probability tables by temperature, for a nuclide with unresolved resonances.
    pub urr: BTreeMap<String, ProbabilityTables>,
}

impl IncidentNeutron {
    /// A nuclide without any data.
    pub fn new(atomic_number: u32, mass_number: u32, metastable: u32) -> IncidentNeutron {
        IncidentNeutron {
            atomic_number,
            mass_number,
            metastable,
            ..Default::default()
        }
    }

    /// The nuclide's name, e.g. `"Am242_m1"`.
    pub fn name(&self) -> String {
        gnds_name(self.atomic_number, self.mass_number, self.metastable)
    }

    /// The labels of its temperatures, e.g. `"294K"`, which the data is by.
    pub fn temperatures(&self) -> Vec<String> {
        let label = |k_t: &f64| temperature_str(k_t / K_BOLTZMANN);
        self.k_ts.iter().map(label).collect()
    }

    /// Whether there is a reaction with this MT.
    pub fn contains(&self, mt: i32) -> bool {
        self.reactions.contains_key(&mt)
    }

    /// The reaction with this MT.
    pub fn get(&self, mt: i32) -> Option<&Reaction> {
        self.reactions.get(&mt)
    }

    /// Read a table, which is for one temperature.
    pub fn from_ace(table: &Table) -> Result<IncidentNeutron> {
        if table.data_type()? != TableType::NeutronContinuous {
            return Err(bad(format!(
                "{} is not for neutrons of any energy",
                table.name
            )));
        }
        let (z, a, state) = table.nuclide()?;
        let mut nuclide = IncidentNeutron::new(z, a, state);
        nuclide.atomic_weight_ratio = Some(table.atomic_weight_ratio);
        nuclide.k_ts.push(table.kt * EV_PER_MEV);
        let temperature = temperature_str(table.temperature());

        // The energies, then what there is for all of them.
        let n = length(table, 3)?;
        let mut columns = entry(table, ESZ, 1)?;
        let energy = in_ev(columns.values(n)?);
        let (total, disappearance) = (columns.values(n)?, columns.values(n)?);
        let _elastic = columns.values(n)?;
        let heating = in_ev(columns.values(n)?);
        // The heating of the table is per collision.
        let heating = heating.iter().zip(total).map(|(h, total)| h * total);
        let mut sums = vec![(1, total.to_vec()), (301, heating.collect())];
        if disappearance.iter().any(|&xs| xs != 0.0) {
            sums.push((101, disappearance.to_vec()));
        }
        for (mt, xs) in sums {
            let mut xs = Tabulated1D::new(energy.clone(), xs);
            xs.threshold_idx = Some(0);
            let mut reaction = Reaction::new(mt);
            reaction.xs.insert(temperature.clone(), xs);
            nuclide.reactions.insert(mt, reaction);
        }
        nuclide.energy.insert(temperature.clone(), energy);

        for i in 0..=length(table, 4)? {
            let reaction = Reaction::from_ace(table, i as i64)?;
            nuclide.reactions.insert(reaction.mt, reaction);
        }

        nuclide.complete_inelastic();

        // The sums that are not in the table but are wanted. Photons are often listed under
        // one, such as all of inelastic scattering (MT=4).
        let mut wanted: BTreeSet<i32> = photon_reactions(table)?;
        wanted.extend(TRANSMUTATIONS);
        for mt in wanted {
            let parts = nuclide.reaction_components(mt);
            if !nuclide.contains(mt) && !parts.is_empty() {
                let mut sum = nuclide.redundant_reaction(mt, &parts);
                sum.products = photon_products_ace(table, &sum)?;
                nuclide.reactions.insert(mt, sum);
            }
        }

        let counts_others =
            |mt| COUNT_OTHERS.contains(&mt) || nuclide.reaction_components(mt) != [mt];
        let (mut redundant, given) = (BTreeSet::from([1, 101, 301]), nuclide.reactions.keys());
        redundant.extend(given.copied().filter(|&mt| counts_others(mt)));
        for (mt, reaction) in &mut nuclide.reactions {
            reaction.redundant = redundant.contains(mt);
        }

        if let Some(tables) = ProbabilityTables::from_ace(table)? {
            nuclide.urr.insert(temperature, tables);
        }
        Ok(nuclide)
    }

    /// Take MT=4 from its levels where it starts later than they do.
    ///
    /// An isomer can give its energy to the neutron, so its inelastic levels
    /// have no threshold, and BROADR can then lose the start of their sum: MT=4
    /// of Ag118m1 in ENDF/B-VIII.1 starts at 9.4 eV, and its levels at 1e-5 eV,
    /// with 542 barns at 0.0253 eV. The levels and the total are whole.
    fn complete_inelastic(&mut self) {
        let levels = self.reaction_components(4);
        if !self.contains(4) || levels == [4] {
            return;
        }
        let sum = self.redundant_reaction(4, &levels);
        let Some(inelastic) = self.reactions.get_mut(&4) else {
            return;
        };
        for (t, xs) in sum.xs {
            if let Some(found) = inelastic.xs.get_mut(&t)
                && found.threshold_idx > xs.threshold_idx
            {
                *found = xs;
            }
        }
    }

    /// Add the reactions that some inelastic levels are part of, by the LR flags of the
    /// evaluation, where it has no section for them
    /// ([`crate::chain::breakup_levels`]): Li-7's `(n,nt)`, for one. They are sums, so
    /// that their rates can be tallied, and a neutron still scatters from the levels. An ACE
    /// table does not have the flags.
    pub fn add_breakup_reactions(&mut self, material: &Material) {
        for (mt, mut levels) in crate::chain::breakup_levels(material) {
            levels.retain(|&level| self.contains(level));
            if !self.contains(mt) && !levels.is_empty() {
                let sum = self.redundant_reaction(mt, &levels);
                self.reactions.insert(mt, sum);
            }
        }
    }

    /// Add the data of a table for another temperature. One that is there already stays as
    /// it is.
    pub fn add_temperature_from_ace(&mut self, table: &Table) -> Result<()> {
        let other = IncidentNeutron::from_ace(table)?;
        if other.name() != self.name() {
            return Err(Error::Mismatched {
                what: "the nuclide of an added temperature and of the data it is added to",
            });
        }
        if self
            .energy
            .contains_key(&temperature_str(table.temperature()))
        {
            return Ok(());
        }
        self.k_ts.extend(other.k_ts);
        self.energy.extend(other.energy);
        self.urr.extend(other.urr);
        // NJOY gives every temperature the same reactions.
        for (mt, reaction) in other.reactions {
            if let Some(ours) = self.reactions.get_mut(&mt) {
                ours.xs.extend(reaction.xs);
            }
        }
        Ok(())
    }

    /// The reactions to add up for MT, of those the nuclide has: see
    /// [`crate::data::sum_rule`]. MT alone if it is not a sum, or its parts are not there.
    pub fn reaction_components(&self, mt: i32) -> Vec<i32> {
        sum_components(mt, &|mt| self.contains(mt))
    }

    /// A reaction that is the sum of others, from the lowest of their thresholds up. All
    /// cross sections of a temperature are at the same energies, so it is one of values.
    pub fn redundant_reaction(&self, mt: i32, parts: &[i32]) -> Reaction {
        let mut sum = Reaction::new(mt);
        sum.redundant = true;
        for temperature in self.temperatures() {
            let Some(energy) = self.energy.get(&temperature) else {
                continue;
            };
            let (mut total, mut threshold) = (vec![0.0; energy.len()], energy.len());
            let parts = parts.iter().filter_map(|part| self.reactions.get(part));
            for xs in parts.filter_map(|part| part.xs.get(&temperature)) {
                let first = xs.threshold_idx.unwrap_or(0);
                debug_assert_eq!(first + xs.y.len(), energy.len(), "MT={mt} at {temperature}");
                threshold = threshold.min(first);
                let values = total.iter_mut().skip(first);
                values.zip(&xs.y).for_each(|(total, xs)| *total += xs);
            }
            let mut xs = Tabulated1D::new(energy[threshold..].to_vec(), total.split_off(threshold));
            xs.threshold_idx = Some(threshold);
            sum.xs.insert(temperature, xs);
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BREAKUP: &[u8] = include_bytes!("../fixtures/synthetic-breakup.endf.xz");

    /// The LR=33 levels are summed into a redundant MT=33 that rate tallies
    /// can read; the levels stay, and the LR=39 level is not summed.
    #[test]
    fn break_up_levels_are_summed_into_their_reaction() {
        let m = Material::from_str(&crate::testdata::text(BREAKUP)).unwrap();
        let mut n = IncidentNeutron::new(1, 1, 0);
        n.k_ts = vec![0.0];
        let t = n.temperatures().remove(0);
        let grid = vec![1.0e-5, 5.3e6, 7.6e6, 1.4e7, 2.0e7];
        for (_, mt) in m.sections().into_iter().filter(|&(mf, _)| mf == 3) {
            let mut rx = Reaction::new(mt);
            // From its threshold up, as an ACE table has it.
            let sigma = &m.mf3(mt).unwrap().sigma;
            let first = grid.partition_point(|&e| e < sigma.x[0]);
            let energy = grid[first..].to_vec();
            let values = energy.iter().map(|&e| sigma.eval(e)).collect();
            let mut xs = Tabulated1D::new(energy, values);
            xs.threshold_idx = Some(first);
            rx.xs.insert(t.clone(), xs);
            n.reactions.insert(mt, rx);
        }
        n.energy.insert(t.clone(), grid.clone());
        n.add_breakup_reactions(&m);

        let nt = n.get(33).expect("MT=33 from the LR=33 levels");
        assert!(nt.redundant);
        assert!(!n.get(52).unwrap().redundant);
        assert!(!n.contains(39));
        let first = |mt| n.get(mt).unwrap().xs[&t].threshold_idx.unwrap();
        assert_eq!(first(33), first(52));
        assert!(
            first(53) > first(52),
            "the levels have different thresholds"
        );
        for &e in &grid[first(33)..] {
            let above = |mt: &i32| e >= n.get(*mt).unwrap().xs[&t].x[0];
            let parts = [52, 53].into_iter().filter(above);
            let parts = parts.map(|mt| n.get(mt).unwrap().xs[&t].eval(e));
            assert_eq!(nt.xs[&t].eval(e), parts.sum::<f64>(), "at {e} eV");
        }
    }

    fn li6() -> IncidentNeutron {
        let table = crate::testdata::ace_tables(crate::testdata::LI6_ACE).remove(0);
        IncidentNeutron::from_ace(&table).unwrap()
    }

    #[test]
    fn an_ace_table_brings_its_temperature_and_its_grid() {
        let n = li6();
        assert_eq!(n.name(), "Li6");
        assert_eq!(n.temperatures(), ["294K"]);
        assert_eq!(n.k_ts.len(), 1);
        assert!(n.atomic_weight_ratio.is_some());

        // One grid, shared by every reaction of that temperature.
        let grid = &n.energy["294K"];
        assert_eq!(grid.len(), 721);
        assert!(grid.windows(2).all(|w| w[1] > w[0]), "the grid ascends");
        // Li6 has no unresolved region.
        assert!(n.urr.is_empty());
    }

    #[test]
    fn the_summed_cross_sections_come_from_the_main_energy_block() {
        let n = li6();
        // The total, and the heating, are always there; absorption only when
        // it is nonzero.
        for mt in [1, 301] {
            let rx = &n.reactions[&mt];
            assert!(rx.redundant, "MT={mt} is a sum, not a channel");
            assert_eq!(rx.xs["294K"].x.len(), n.energy["294K"].len());
        }
        // The total is at least the elastic scattering it contains.
        let total = &n.reactions[&1].xs["294K"];
        let elastic = &n.reactions[&2].xs["294K"];
        for &e in &[0.0253, 1.0e3, 1.0e6, 1.0e7] {
            assert!(total.eval(e) >= elastic.eval(e), "at {e} eV");
        }
    }

    #[test]
    fn a_reaction_the_table_gives_only_as_levels_is_summed() {
        let n = li6();
        // Li6 gives MT=51..55 and MT=91 but no MT=4, so the components of the
        // inelastic summation are the levels themselves.
        let components = n.reaction_components(4);
        assert!(!components.is_empty());
        assert!(components.iter().all(|mt| (51..=91).contains(mt)));

        // A reaction that is its own only component is not a sum.
        assert_eq!(n.reaction_components(2), [2]);
        assert!(!n.reactions[&2].redundant);

        // A reaction the nuclide does not have has no components.
        assert!(n.reaction_components(18).is_empty());
    }

    /// Two levels, the first with no threshold, and an MT=4 that starts at
    /// the grid point `start` as their sum from there on.
    fn isomer(start: usize) -> IncidentNeutron {
        let grid = [1e-5, 1.0, 10.0, 100.0, 1000.0];
        let mut n = IncidentNeutron::new(47, 118, 1);
        n.k_ts = vec![0.0253];
        let t = n.temperatures().remove(0);
        n.energy.insert(t.clone(), grid.to_vec());
        for (mt, from, y) in [
            (51, 0, vec![50.0, 5.0, 2.0, 1.0, 0.5]),
            (52, 3, vec![0.0, 0.25]),
            (4, start, [50.0, 5.0, 2.0, 1.0, 0.75][start..].to_vec()),
        ] {
            let mut xs = Tabulated1D::new(grid[from..].to_vec(), y);
            xs.threshold_idx = Some(from);
            let mut rx = Reaction::new(mt);
            rx.xs.insert(t.clone(), xs);
            n.reactions.insert(mt, rx);
        }
        n
    }

    /// Ag118m1's MT=4 from BROADR, which starts above its first level.
    #[test]
    fn inelastic_scattering_starts_where_its_levels_do() {
        let mut n = isomer(2);
        let t = n.temperatures().remove(0);
        n.complete_inelastic();
        let xs = &n.reactions[&4].xs[&t];
        assert_eq!(xs.threshold_idx, Some(0));
        assert_eq!(xs.x, n.energy[&t]);
        assert_eq!(xs.y, [50.0, 5.0, 2.0, 1.0, 0.75]);
    }

    #[test]
    fn inelastic_scattering_that_is_whole_stays_as_it_is() {
        let mut n = isomer(0);
        let t = n.temperatures().remove(0);
        // Not the sum to the last digit, as a table's rounding leaves it.
        n.reactions.get_mut(&4).unwrap().xs.get_mut(&t).unwrap().y[1] = 5.000001;
        let before = n.reactions[&4].xs[&t].clone();
        n.complete_inelastic();
        assert_eq!(n.reactions[&4].xs[&t], before);
        // Nor is there anything to take it from without the levels.
        n.reactions.retain(|&mt, _| mt == 4);
        n.complete_inelastic();
        assert_eq!(n.reactions[&4].xs[&t], before);
    }

    #[test]
    fn a_summed_reaction_is_the_sum_of_its_parts() {
        let n = li6();
        // MT=4 is the inelastic summation, which Li6 gives only as levels.
        let mts = n.reaction_components(4);
        assert_eq!(mts, [51, 52, 53, 54, 55, 91]);
        let rx = n.redundant_reaction(4, &mts);
        assert!(rx.redundant);
        let xs = &rx.xs["294K"];
        for &e in &[1.0e3, 1.0e6, 1.0e7] {
            let want: f64 = mts.iter().map(|m| n.reactions[m].xs["294K"].eval(e)).sum();
            assert!((xs.eval(e) - want).abs() <= 1e-12 * want.abs().max(1e-30));
        }
    }

    #[test]
    fn the_particle_production_cross_sections_are_marked_redundant() {
        let n = li6();
        for mt in COUNT_OTHERS {
            if let Some(rx) = n.get(mt) {
                assert!(rx.redundant, "MT={mt} counts other reactions");
            }
        }
    }

    #[test]
    fn adding_a_temperature_that_is_already_there_changes_nothing() {
        let table = crate::testdata::ace_tables(crate::testdata::LI6_ACE).remove(0);
        let mut n = IncidentNeutron::from_ace(&table).unwrap();
        let before = n.clone();
        n.add_temperature_from_ace(&table).unwrap();
        assert_eq!(n, before);
    }

    /// Only the reactions that count what others do are redundant.
    #[test]
    fn a_channel_is_not_redundant() {
        let n = li6();
        for (&mt, reaction) in &n.reactions {
            let sum = matches!(mt, 1 | 4 | 101 | 203..=207 | 301 | 444);
            assert_eq!(reaction.redundant, sum, "MT={mt}");
        }
    }

    #[test]
    fn another_temperature_goes_next_to_the_first() {
        let table = crate::testdata::ace_tables(crate::testdata::LI6_ACE).remove(0);
        let mut hot = table.clone();
        hot.kt *= 2.0;
        // Elastic scattering at the hot temperature, twice that of the other.
        let (start, n) = (table.jxs[1] as usize, table.nxs[3] as usize);
        hot.xss[start + 3 * n..start + 4 * n]
            .iter_mut()
            .for_each(|xs| *xs *= 2.0);
        let mut nuclide = IncidentNeutron::from_ace(&table).unwrap();
        nuclide.add_temperature_from_ace(&hot).unwrap();
        assert_eq!(nuclide.temperatures(), ["294K", "587K"]);
        assert_eq!(nuclide.energy["294K"], nuclide.energy["587K"]);
        let elastic = &nuclide.reactions[&2].xs;
        for (cold, hot) in elastic["294K"].y.iter().zip(&elastic["587K"].y) {
            assert_eq!(2.0 * cold, *hot);
        }

        let mut other = table;
        other.name = "3007.00c".to_string();
        assert!(nuclide.add_temperature_from_ace(&other).is_err());
    }
}
