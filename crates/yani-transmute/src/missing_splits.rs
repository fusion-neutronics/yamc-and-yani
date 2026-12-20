//! Reactions a solve drove with no isomeric split, though the decay data has
//! an isomer of their product.
//!
//! Without a split a reaction books every atom it makes to the product's
//! ground state. yani takes no split from anywhere the run did not name,
//! another library or a systematic included: the gap is the branching
//! source's, and saying so is how its evaluators learn of it. Where the decay
//! data has no isomer of the product there is nothing to split, and nothing is
//! reported.
//!
//! A reaction has a split when the branching rule applied a list to it (it is
//! among the step's [`BranchingReport::channels`]), when the rule dropped one
//! and said why ([`BranchingReport::dropped`]), or when the reactions network
//! itself sends part of it to an isomer of the product. `(n,X)` residuals and
//! fission products come from the reactions and fission-yield subsections,
//! never from a branching source, and are left out, as is a reaction taking an
//! isomer to its own ground state.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::branching_rule::{BranchingReport, BRANCHING_RATE_TOLERANCE};
use crate::results::TransmutationResults;

/// One reaction a step drove with no isomeric split, though its product has
/// an isomer in the decay data.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct MissingSplit {
    pub parent: String,
    pub reaction: String,
    /// The ground state every atom the reaction made was booked to.
    pub product: String,
    /// The product's isomers in the decay data, none of which it fed.
    pub isomers: Vec<String>,
    /// The reaction's rate into `product` over the parent's neutron removal
    /// rate.
    pub removal_share: f64,
    /// The same rate, weighted by the parent's density, over the whole
    /// material's neutron removal rate at the composition the step started
    /// from.
    pub material_share: f64,
}

/// Every isomer the decay data evaluates, by the name of its ground state. A
/// chain nuclide the decay data has no record for is a sink, not an isomer it
/// knows, and is left out.
pub(crate) fn isomers_by_ground(
    chain: &HashMap<String, yani::ChainNuclide>,
) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, nuclide) in chain {
        if let Some(ground) = ground_of(name)
            && nuclide.decay_evaluated
        {
            out.entry(ground.to_string())
                .or_default()
                .push(name.clone());
        }
    }
    out.values_mut().for_each(|v| v.sort());
    out
}

/// The ground state an isomer's name (`"Nb92_m1"`) is of, or `None` for any
/// other name.
fn ground_of(name: &str) -> Option<&str> {
    let (ground, n) = name.rsplit_once("_m")?;
    (!n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())).then_some(ground)
}

/// The reactions one step drove with no split into an isomer the decay data
/// has, largest share of the material's removal first.
///
/// `edges` and `losses` are the step's per-edge reaction rates and per-atom
/// removal rates, `densities` the composition it started from (atoms per
/// barn-cm), and `report` what the branching rule did over the step.
fn of_step(
    isomers: &BTreeMap<String, Vec<String>>,
    edges: &yani::EdgeRates,
    losses: &HashMap<String, f64>,
    densities: &HashMap<String, f64>,
    report: Option<&BranchingReport>,
) -> Vec<MissingSplit> {
    let split: BTreeSet<(&str, &str)> = report
        .into_iter()
        .flat_map(|r| {
            let applied = r.channels.iter().map(|c| (&*c.parent, &*c.reaction));
            applied.chain(r.dropped.iter().map(|d| (&*d.parent, &*d.reaction)))
        })
        .collect();
    let mut names: Vec<&String> = densities.keys().collect();
    names.sort();
    let whole: f64 = names
        .iter()
        .map(|n| densities[*n] * losses.get(*n).copied().unwrap_or(0.0))
        .sum();
    let share = |rate: f64, of: f64| if of > 0.0 { rate / of } else { 0.0 };
    let mut out = Vec::new();
    for (parent, kinds) in edges {
        for (reaction, rows) in kinds {
            if reaction == "(n,X)"
                || reaction.contains("fission")
                || split.contains(&(parent.as_str(), reaction.as_str()))
            {
                continue;
            }
            for (product, rate) in rows {
                let Some(product) = product else { continue };
                let Some(states) = isomers.get(product) else {
                    continue;
                };
                let feeds_one = rows
                    .iter()
                    .any(|(t, _)| t.as_ref().is_some_and(|t| states.contains(t)));
                if *rate <= 0.0 || feeds_one || states.contains(parent) {
                    continue;
                }
                let n = densities.get(parent).copied().unwrap_or(0.0);
                out.push(MissingSplit {
                    parent: parent.clone(),
                    reaction: reaction.clone(),
                    product: product.clone(),
                    isomers: states.clone(),
                    removal_share: share(*rate, losses.get(parent).copied().unwrap_or(0.0)),
                    material_share: share(n * rate, whole),
                });
            }
        }
    }
    out.sort_by(|a, b| {
        b.material_share
            .total_cmp(&a.material_share)
            .then_with(|| a.parent.cmp(&b.parent))
            .then_with(|| a.reaction.cmp(&b.reaction))
            .then_with(|| a.product.cmp(&b.product))
    });
    out
}

impl TransmutationResults {
    /// The reactions step `step` of a material drove with no isomeric split,
    /// though the decay data has an isomer of their product, largest share of
    /// the material's removal first (see [`crate::missing_splits`]). `None`
    /// when the material or step is unknown, or the result keeps no record of
    /// its chain (one built by hand). A decay-only step drives no reaction and
    /// gives an empty list.
    pub fn get_missing_splits(&self, material_id: u32, step: usize) -> Option<Vec<MissingSplit>> {
        let isomers = &self.chain_gaps()?.isomers;
        let edges = self.reaction_rates.get(&material_id)?.get(step)?;
        let losses = self.reaction_losses.get(&material_id)?.get(step)?;
        let start = self.materials.get(&material_id)?.get(step)?;
        let densities = start.get_atoms_per_barn_cm().unwrap_or_default();
        let report = self
            .branching_report
            .get(&material_id)
            .and_then(|r| r.get(step))
            .map(|r| r.as_ref());
        Some(of_step(isomers, edges, losses, &densities, report))
    }

    /// One message naming the reactions the run drove with no isomeric split
    /// though the decay data has an isomer of their product, and the branching
    /// sources that give none, or `None` when there were none: per reaction,
    /// the largest share of a material's neutron removal it carried. One under
    /// [`BRANCHING_RATE_TOLERANCE`] of every material's removal is left out
    /// unless `all` is set; [`Self::get_missing_splits`] has every one.
    pub fn missing_split_summary(&self, all: bool) -> Option<String> {
        let mut found: Vec<(u32, MissingSplit)> = Vec::new();
        for (id, steps) in &self.reaction_rates {
            for step in 0..steps.len() {
                let missing = self.get_missing_splits(*id, step).unwrap_or_default();
                found.extend(missing.into_iter().map(|m| (*id, m)));
            }
        }
        // Largest share first, so the first of each reaction is its worst.
        found.sort_by(|(a_id, a), (b_id, b)| {
            b.material_share
                .total_cmp(&a.material_share)
                .then_with(|| a.parent.cmp(&b.parent))
                .then_with(|| a.reaction.cmp(&b.reaction))
                .then_with(|| a.product.cmp(&b.product))
                .then_with(|| a_id.cmp(b_id))
        });
        let mut seen = BTreeSet::new();
        let lines: Vec<String> = found
            .into_iter()
            .filter(|(_, m)| all || m.material_share >= BRANCHING_RATE_TOLERANCE)
            .filter(|(_, m)| seen.insert((m.parent.clone(), m.reaction.clone(), m.product.clone())))
            .map(|(id, m)| {
                format!(
                    "  {} {} -> {}, none to {}: {} of material {id}'s neutron removal",
                    m.parent,
                    m.reaction,
                    m.product,
                    m.isomers.join(" or "),
                    crate::data_gaps::percent(m.material_share)
                )
            })
            .collect();
        if lines.is_empty() {
            return None;
        }
        let count = format!(
            "{} reaction{} whose product has an isomer in the decay data",
            lines.len(),
            if lines.len() == 1 { "" } else { "s" }
        );
        let head = match self.branching_sources() {
            [] => format!(
                "transmutation_branch_ratios is unset, so every atom made by {count} is \
                 booked to the ground state. Name a branching source to split them"
            ),
            [one] => format!(
                "the isomeric branching source {one} gives no split for {count}, so every \
                 atom they make is booked to the ground state. The gap is the library's: \
                 no split is taken from anywhere else"
            ),
            many => format!(
                "none of the isomeric branching sources {} gives a split for {count}, so \
                 every atom they make is booked to the ground state. The gap is the \
                 libraries': no split is taken from anywhere else",
                many.join(", ")
            ),
        };
        Some(format!(
            "{head}. results.get_branching_report lists each step's under \"missing\"\n{}",
            lines.join("\n")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::branching_rule::{BranchingChannel, DroppedChannel};

    fn isomers() -> BTreeMap<String, Vec<String>> {
        BTreeMap::from([
            ("Nb92".to_string(), vec!["Nb92_m1".to_string()]),
            ("Lu176".to_string(), vec!["Lu176_m1".to_string()]),
        ])
    }

    /// A parent, a reaction, and its products with their rates.
    type Row<'a> = (&'a str, &'a str, &'a [(&'a str, f64)]);

    fn edges(rows: &[Row]) -> yani::EdgeRates {
        let mut out = yani::EdgeRates::new();
        for (parent, reaction, targets) in rows {
            out.entry(parent.to_string()).or_default().insert(
                reaction.to_string(),
                targets
                    .iter()
                    .map(|(t, r)| (Some(t.to_string()), *r))
                    .collect(),
            );
        }
        out
    }

    fn map(rows: &[(&str, f64)]) -> HashMap<String, f64> {
        rows.iter().map(|(n, v)| (n.to_string(), *v)).collect()
    }

    fn channel(parent: &str, reaction: &str) -> BranchingChannel {
        BranchingChannel {
            parent: parent.to_string(),
            reaction: reaction.to_string(),
            mt: None,
            file: 9,
            representation: "share".to_string(),
            complete: true,
            completeness_source: String::new(),
            denominator: String::new(),
            states: Vec::new(),
            removal_share: 0.0,
            clipped_share: 0.0,
            extrapolated_share: 0.0,
            own_total_excess: None,
            normalisation: None,
            source: None,
            cross_section_library: None,
            placeholder: None,
        }
    }

    #[test]
    fn isomers_are_the_evaluated_m_states_by_ground() {
        let nuclide = |evaluated| yani::ChainNuclide {
            name: String::new(),
            half_life: None,
            half_life_uncertainty: None,
            decay_energy: 0.0,
            decay_energy_uncertainty: None,
            decay_evaluated: evaluated,
            excitation_energy: None,
            level_index: None,
            decay_energy_components: Default::default(),
            reactions: Default::default(),
            decays: Vec::new(),
            fission_yields: None,
            sources: Default::default(),
        };
        let chain: HashMap<String, yani::ChainNuclide> = HashMap::from([
            ("Nb92".to_string(), nuclide(true)),
            ("Nb92_m1".to_string(), nuclide(true)),
            ("Ag110_m2".to_string(), nuclide(true)),
            ("Ag110_m1".to_string(), nuclide(true)),
            ("In118_m1".to_string(), nuclide(false)),
            ("Hf178_mx".to_string(), nuclide(true)),
        ]);
        assert_eq!(
            isomers_by_ground(&chain),
            BTreeMap::from([
                (
                    "Ag110".to_string(),
                    vec!["Ag110_m1".to_string(), "Ag110_m2".to_string()]
                ),
                ("Nb92".to_string(), vec!["Nb92_m1".to_string()]),
            ])
        );
    }

    #[test]
    fn a_reaction_booked_whole_to_a_ground_state_with_an_isomer_is_missing_its_split() {
        // Nb93 (n,2n) at 1e-9 per atom of a removal of 1.25e-9; Fe56 removes
        // 1e-10 per atom at four times the density. Material removal:
        // 1 * 1.25e-9 + 4 * 1e-10 = 1.65e-9 per barn-cm.
        let edges = edges(&[
            ("Nb93", "(n,2n)", &[("Nb92", 1.0e-9)]),
            ("Nb93", "(n,gamma)", &[("Nb94", 2.5e-10)]),
            ("Fe56", "(n,p)", &[("Mn56", 1.0e-10)]),
        ]);
        let losses = map(&[("Nb93", 1.25e-9), ("Fe56", 1.0e-10)]);
        let densities = map(&[("Nb93", 1.0), ("Fe56", 4.0)]);
        let missing = of_step(&isomers(), &edges, &losses, &densities, None);
        assert_eq!(missing.len(), 1, "{missing:?}");
        let m = &missing[0];
        assert_eq!(
            (&*m.parent, &*m.reaction, &*m.product),
            ("Nb93", "(n,2n)", "Nb92")
        );
        assert_eq!(m.isomers, vec!["Nb92_m1".to_string()]);
        assert!((m.removal_share - 0.8).abs() < 1e-15, "{}", m.removal_share);
        assert!((m.material_share - 1.0e-9 / 1.65e-9).abs() < 1e-15);
    }

    #[test]
    fn a_split_applied_dropped_or_in_the_network_is_not_missing() {
        let losses = map(&[("Nb93", 1.0e-9), ("Lu175", 1.0e-9)]);
        let densities = map(&[("Nb93", 1.0), ("Lu175", 1.0)]);
        // The network splits Lu175 (n,gamma) itself; the rule applied a list
        // to Nb93 (n,2n).
        let rows = edges(&[
            ("Nb93", "(n,2n)", &[("Nb92", 1.0e-9)]),
            (
                "Lu175",
                "(n,gamma)",
                &[("Lu176", 6.0e-10), ("Lu176_m1", 4.0e-10)],
            ),
        ]);
        let mut report = BranchingReport::default();
        report.channels.push(channel("Nb93", "(n,2n)"));
        assert!(of_step(&isomers(), &rows, &losses, &densities, Some(&report)).is_empty());
        // A list the rule dropped is reported there, with its reason.
        let mut report = BranchingReport::default();
        report.dropped.push(DroppedChannel {
            parent: "Nb93".to_string(),
            reaction: "(n,2n)".to_string(),
            target: None,
            reason: "unreadable".to_string(),
            removal_share: None,
        });
        assert!(of_step(&isomers(), &rows, &losses, &densities, Some(&report)).is_empty());
        // A list with a split of zero to the isomer still names the isomer.
        let zero = edges(&[("Nb93", "(n,2n)", &[("Nb92", 1.0e-9), ("Nb92_m1", 0.0)])]);
        assert!(of_step(&isomers(), &zero, &losses, &densities, None).is_empty());
    }

    /// A Nb93 foil driven one step: (n,2n) to Nb92, which has an isomer,
    /// and a little (n,gamma) to Nb94, which has one too, with no split for
    /// either, under the branching sources `sources`.
    fn nb93_run(sources: &[&str]) -> TransmutationResults {
        let nuclide = |name: &str| yani::ChainNuclide {
            name: name.to_string(),
            half_life: None,
            half_life_uncertainty: None,
            decay_energy: 0.0,
            decay_energy_uncertainty: None,
            decay_evaluated: true,
            excitation_energy: None,
            level_index: None,
            decay_energy_components: Default::default(),
            reactions: Default::default(),
            decays: Vec::new(),
            fission_yields: None,
            sources: Default::default(),
        };
        let chain =
            ["Nb93", "Nb92", "Nb92_m1", "Nb94", "Nb94_m1"].map(|n| (n.to_string(), nuclide(n)));
        let foil = || {
            yamc_materials::material::Material::new(
                HashMap::from([("Nb93".to_string(), 1.0)]),
                "atom",
                "g/cm3",
                Some(8.57),
            )
            .expect("material")
        };
        let mut results = TransmutationResults::new(vec![3600.0]);
        results.set_chain(
            std::sync::Arc::new(HashMap::from(chain)),
            Some("endf-b8.1".to_string()),
            sources.iter().map(|s| s.to_string()).collect(),
        );
        results.add_initial(4, foil(), vec![1.0e10]);
        results.add_step_rates(
            4,
            edges(&[
                ("Nb93", "(n,2n)", &[("Nb92", 1.0e-9)]),
                ("Nb93", "(n,gamma)", &[("Nb94", 5.0e-13)]),
            ]),
            map(&[("Nb93", 1.0e-9 + 5.0e-13)]),
        );
        results.add_step(4, foil());
        results
    }

    #[test]
    fn the_warning_blames_the_sources_named_and_leaves_small_reactions_to_verbose() {
        let summary = nb93_run(&["endf-b8.1"])
            .missing_split_summary(false)
            .expect("Nb93 (n,2n) is missing its split");
        assert!(
            summary.starts_with(
                "the isomeric branching source endf-b8.1 gives no split for 1 reaction whose \
                 product has an isomer in the decay data, so every atom they make is booked \
                 to the ground state. The gap is the library's"
            ),
            "{summary}"
        );
        assert!(
            summary.ends_with(
                "\n  Nb93 (n,2n) -> Nb92, none to Nb92_m1: 100.0% of material 4's neutron removal"
            ),
            "{summary}"
        );
        // (n,gamma) is 0.05% of the foil's removal: under the 0.1% a warning
        // needs, so only verbose names it.
        let all = nb93_run(&["endf-b8.1"])
            .missing_split_summary(true)
            .expect("two");
        assert!(all.contains("for 2 reactions whose"), "{all}");
        assert!(
            all.contains("  Nb93 (n,gamma) -> Nb94, none to Nb94_m1: 5.00e-2% of"),
            "{all}"
        );

        let many = nb93_run(&["irdff-ii", "endf-b8.1"])
            .missing_split_summary(false)
            .expect("one");
        assert!(many.starts_with("none of the isomeric branching sources irdff-ii, endf-b8.1 gives a split for 1 reaction"), "{many}");
        let unset = nb93_run(&[]).missing_split_summary(false).expect("one");
        assert!(
            unset.starts_with(
                "transmutation_branch_ratios is unset, so every atom made by 1 reaction whose \
                 product has an isomer in the decay data is booked to the ground state. Name a \
                 branching source to split them. results.get_branching_report"
            ),
            "{unset}"
        );

        let steps = nb93_run(&["endf-b8.1"]);
        let listed = steps.get_missing_splits(4, 0).expect("the step");
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].product, "Nb92");
        assert_eq!(steps.get_missing_splits(4, 1), None, "one step only");
        assert_eq!(steps.get_missing_splits(5, 0), None, "no such material");
    }

    #[test]
    fn nothing_is_missing_without_an_isomer_a_rate_or_a_branching_source_s_reaction() {
        let losses = map(&[("Nb93", 1.0e-9), ("Lu176_m1", 1.0e-9), ("U235", 1.0e-9)]);
        let densities = map(&[("Nb93", 1.0), ("Lu176_m1", 1.0), ("U235", 1.0)]);
        let rows = edges(&[
            // No isomer of Nb94 in the decay data.
            ("Nb93", "(n,gamma)", &[("Nb94", 1.0e-9)]),
            // No rate.
            ("Nb93", "(n,2n)", &[("Nb92", 0.0)]),
            // (n,X) residuals come from the reactions subsection.
            ("Nb93", "(n,X)", &[("Nb92", 1.0e-9)]),
            // An isomer de-exciting to its own ground state.
            ("Lu176_m1", "(n,n')", &[("Lu176", 1.0e-9)]),
            ("U235", "(n,fission)", &[("Nb92", 1.0e-9)]),
        ]);
        assert!(of_step(&isomers(), &rows, &losses, &densities, None).is_empty());
    }
}
