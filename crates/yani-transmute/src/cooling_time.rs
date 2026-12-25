//! How long an inventory has to decay before a quantity stays below a limit.
//!
//! Read off a cooling schedule, the answer depends on the steps the schedule
//! happened to have: it can only be interpolated between them, and a limit
//! reached after the last step reads as never. Here the inventory is decayed
//! exactly instead, by CRAM on its own decay chain, to whatever time is asked,
//! so the answer depends on nothing but the inventory and the limit.
//!
//! The time returned is the one after which the limit holds for good, not the
//! first time it holds. A daughter that grows in faster than its parent
//! decays can lift a quantity back over the limit (Am241 from Pu241 is the
//! textbook case), and a material that passes a dose or clearance limit only
//! to fail it again later has not met it.
//!
//! The search samples the decay at `PER_DECADE` times per decade of time,
//! starting before the shortest reachable half-life and running until
//! every radionuclide has decayed through
//! `HALF_LIVES` of its half-life, finds the last sample that is over the
//! limit, and bisects the interval after it. A quantity that dips below the
//! limit and back between two samples, an eighth of a decade apart, is the one
//! thing it can miss.

use std::collections::HashMap;
use std::sync::Arc;

use radiological_material_clearance_finder as clearance;
use yamc_materials::material::Material;
use yani::{build_matrix_triplets, ChainNuclide, ChainParts, FissionYieldWeights, ReactionRates};

use crate::quantity::Quantity;
use crate::transmutation_stepper::{reachable, solve_exact_where_unfed};

/// Samples per decade of decay time.
const PER_DECADE: f64 = 8.0;
/// How many of the longest half-life the search runs to: 2^-200 of any
/// radionuclide is left by then, so a positive limit is always met.
const HALF_LIVES: f64 = 200.0;
/// The bisection stops when the bracket is this narrow, relative to its end.
const TOLERANCE: f64 = 1e-6;

/// An inventory decaying with no flux.
pub struct Decay<'a> {
    chain: &'a HashMap<String, ChainNuclide>,
    names: Vec<String>,
    n0: Vec<f64>,
    triplets: Vec<(usize, usize, f64)>,
    /// Range of half-lives of nuclides present or reachable \[s\].
    shortest_half_life: f64,
    longest_half_life: f64,
}

impl<'a> Decay<'a> {
    /// `n0` (atoms/b-cm) and every nuclide its decays can reach.
    pub fn new(
        n0: &HashMap<String, f64>,
        chain: &'a HashMap<String, ChainNuclide>,
    ) -> Result<Self, String> {
        let rates = ReactionRates::new();
        let names = reachable(n0.keys().map(String::as_str), chain, &rates);
        let parts = ChainParts {
            reactions: false,
            fission_yields: false,
        };
        let (triplets, _) =
            build_matrix_triplets(chain, &names, &rates, &FissionYieldWeights::new(), parts)?;
        let (shortest_half_life, longest_half_life) = names
            .iter()
            .filter_map(|name| chain.get(name)?.half_life)
            .filter(|t| t.is_finite() && *t > 0.0)
            .fold((f64::INFINITY, 0.0_f64), |(lo, hi), t| {
                (lo.min(t), hi.max(t))
            });
        Ok(Decay {
            chain,
            n0: names
                .iter()
                .map(|name| n0.get(name).copied().unwrap_or(0.0))
                .collect(),
            names,
            triplets,
            shortest_half_life,
            longest_half_life,
        })
    }

    /// The inventory after decaying for `t` seconds.
    pub fn at(&self, t: f64) -> Result<HashMap<String, f64>, String> {
        let n = if t == 0.0 {
            self.n0.clone()
        } else {
            solve_exact_where_unfed(&self.triplets, self.names.len(), &self.n0, t)?
        };
        // CRAM's round-off leaves densities of order -1e-50 where a nuclide
        // has decayed away; an inventory holds no negative amounts.
        Ok(self
            .names
            .iter()
            .cloned()
            .zip(n.into_iter().map(|x| x.max(0.0)))
            .collect())
    }

    /// The decay time \[s\] after which `holds` is true for good, where `holds`
    /// is asked of the inventory. Zero when it holds from the start.
    pub fn time_until<E: From<String>>(
        &self,
        holds: impl Fn(&HashMap<String, f64>) -> Result<bool, E>,
    ) -> Result<f64, E> {
        // A daughter can grow in and decay away before the first second.
        let first = (self.shortest_half_life / 10.0).min(1.0);
        let end = (HALF_LIVES * self.longest_half_life).max(first);
        let decades = (end / first).log10();
        let count = (decades * PER_DECADE).ceil() as usize;
        let mut times = vec![0.0, first];
        times.extend((1..=count).map(|i| first * 10f64.powf(decades * i as f64 / count as f64)));

        let mut last_failing = None;
        for (i, &t) in times.iter().enumerate().rev() {
            if !holds(&self.at(t)?)? {
                last_failing = Some(i);
                break;
            }
        }
        let Some(i) = last_failing else {
            return Ok(0.0);
        };
        let (mut lo, mut hi) = match times.get(i + 1) {
            Some(&next) => (times[i], next),
            None => {
                return Err(format!(
                    "the limit is still not met after {} half-lives of the longest-lived \
                     nuclide, {:.3e} s",
                    HALF_LIVES, end
                )
                .into());
            }
        };
        while hi - lo > TOLERANCE * hi {
            // Geometric midpoint once the bracket is off zero, the times being
            // spread over decades.
            let mid = if lo > 0.0 { (lo * hi).sqrt() } else { 0.5 * hi };
            if holds(&self.at(mid)?)? {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Ok(hi)
    }

    /// The chain the inventory decays on.
    pub fn chain(&self) -> &HashMap<String, ChainNuclide> {
        self.chain
    }
}

/// How long `material` must decay before the quantity `units` measures stays
/// below `limit` (in `units`) \[s\].
pub fn time_below(
    material: &Material,
    limit: f64,
    units: &str,
    chain: &HashMap<String, ChainNuclide>,
) -> Result<f64, String> {
    if limit.is_nan() || limit <= 0.0 {
        return Err(format!("limit must be positive, got {limit}"));
    }
    let quantity = Quantity::new(material, units)?;
    let decay = Decay::new(&material.get_atoms_per_barn_cm()?, chain)?;
    decay.time_until(|n| Ok::<_, String>(quantity.total(n, chain)? < limit))
}

/// Decay data whose half-lives are the chain's, for the clearance crate.
///
/// A nuclide the chain calls stable, or does not hold at all, is stable here
/// too, which is how `yani_decay::activity_by_nuclide` already treats it.
/// Atomic masses come from the crate's AME2020 table. Chain names the crate
/// cannot read as a single nuclide are left out rather than failing the whole
/// table over one entry.
pub fn clearance_decay_data(
    chain: &HashMap<String, ChainNuclide>,
) -> Result<Arc<clearance::DecayData>, clearance::Error> {
    let half_lives = chain.iter().filter_map(|(name, nuclide)| {
        let half_life = nuclide.half_life?;
        (half_life > 0.0 && half_life.is_finite() && clearance::nuclide::is_valid(name))
            .then_some((name.as_str(), half_life))
    });
    let masses = clearance::DecayData::shared_default()
        .atomic_masses()
        .clone();
    Ok(Arc::new(clearance::DecayData::new(half_lives, masses)?))
}

/// An inventory as the clearance crate sees it: atom densities with the
/// chain's half-lives, and `material`'s volume (only the total activity sets
/// need it) and name.
pub fn clearance_inventory(
    densities: HashMap<String, f64>,
    material: &Material,
    decay_data: Arc<clearance::DecayData>,
) -> Result<clearance::Material, clearance::Error> {
    let mut inventory =
        clearance::Material::from_atom_densities(densities)?.with_decay_data(decay_data);
    if let Some(volume) = material.volume {
        inventory = inventory.with_volume(volume)?;
    }
    if let Some(name) = &material.name {
        inventory = inventory.with_name(name.clone());
    }
    Ok(inventory)
}

/// How long `material` must decay before it meets `limit_set` for good \[s\].
pub fn time_to_clear(
    material: &Material,
    limit_set: &str,
    options: clearance::ClearanceOptions,
    chain: &HashMap<String, ChainNuclide>,
) -> Result<f64, clearance::Error> {
    let set = clearance::get_limit_set(limit_set)?;
    let decay_data = clearance_decay_data(chain)?;
    let densities = material
        .get_atoms_per_barn_cm()
        .map_err(clearance::Error::Invalid)?;
    let decay = Decay::new(&densities, chain).map_err(clearance::Error::Invalid)?;
    decay
        .time_until(|n| {
            let inventory = clearance_inventory(n.clone(), material, decay_data.clone())
                .map_err(|e| e.to_string())?;
            let result =
                clearance::clearance_index(&inventory, &set, options).map_err(|e| e.to_string())?;
            Ok::<_, String>(result.clearable())
        })
        .map_err(clearance::Error::Invalid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use yani::ChainReaction;

    fn nuclide(
        name: &str,
        half_life: Option<f64>,
        daughter: Option<&str>,
    ) -> (String, ChainNuclide) {
        let decays = daughter
            .map(|d| {
                vec![ChainReaction {
                    kind: "beta-".to_string(),
                    target: Some(d.to_string()),
                    branching: 1.0,
                    q_value: None,
                    branching_uncertainty: None,
                    evaluated_branching: None,
                    multiplicity: None,
                }]
            })
            .unwrap_or_default();
        let nuclide = ChainNuclide {
            name: name.to_string(),
            half_life,
            half_life_uncertainty: None,
            decay_energy: 0.0,
            reactions: Default::default(),
            decays,
            fission_yields: None,
            sources: Default::default(),
            decay_energy_uncertainty: None,
            decay_evaluated: true,
            excitation_energy: None,
            level_index: None,
            decay_energy_components: Default::default(),
        };
        (name.to_string(), nuclide)
    }

    fn chain(nuclides: &[(&str, Option<f64>, Option<&str>)]) -> HashMap<String, ChainNuclide> {
        nuclides.iter().map(|&(n, t, d)| nuclide(n, t, d)).collect()
    }

    fn activity(n: &HashMap<String, f64>, chain: &HashMap<String, ChainNuclide>) -> f64 {
        yani_decay::activity_total(n, 1.0, chain)
    }

    #[test]
    fn a_single_nuclide_crosses_where_its_exponential_does() {
        // A at 1 h half-life, limit a thousandth of the start: log2(1000) half-lives.
        let chain = chain(&[("A", Some(3600.0), Some("B")), ("B", None, None)]);
        let n0 = HashMap::from([("A".to_string(), 1.0)]);
        let decay = Decay::new(&n0, &chain).unwrap();
        let start = activity(&n0, &chain);
        let t = decay
            .time_until(|n| Ok::<_, String>(activity(n, &chain) < start / 1000.0))
            .unwrap();
        let expected = 3600.0 * 1000f64.log2();
        assert!((t / expected - 1.0).abs() < 1e-5, "{t} against {expected}");
    }

    #[test]
    fn finds_the_last_crossing_of_a_subsecond_daughter_peak() {
        let chain = chain(&[("A", Some(0.44), Some("B")), ("B", Some(0.2), None)]);
        let n0 = HashMap::from([("A".to_string(), 1.0)]);
        let decay = Decay::new(&n0, &chain).unwrap();
        let limit = 1.1 * activity(&n0, &chain);
        let t = decay
            .time_until(|n| Ok::<_, String>(activity(n, &chain) < limit))
            .unwrap();
        assert!((0.33..0.35).contains(&t), "last crossing at {t}");
    }

    #[test]
    fn already_below_is_zero_and_ingrowth_moves_the_answer_to_the_last_crossing() {
        // A (short) decays into C (longer lived): the activity first falls as A
        // goes, then C's own activity can hold it, so the answer is when C has
        // gone, not when A has.
        let chain = chain(&[
            ("A", Some(10.0), Some("C")),
            ("C", Some(1e5), Some("D")),
            ("D", None, None),
        ]);
        let n0 = HashMap::from([("A".to_string(), 1.0)]);
        let decay = Decay::new(&n0, &chain).unwrap();
        assert_eq!(decay.time_until(|_| Ok::<_, String>(true)).unwrap(), 0.0);
        let start = activity(&n0, &chain);
        let limit = start * 1e-6; // below C's peak activity, start * 1e-4
        let t = decay
            .time_until(|n| Ok::<_, String>(activity(n, &chain) < limit))
            .unwrap();
        // C alone: start * (10 / 1e5) * 2^(-t / 1e5) = limit
        let expected = 1e5 * (1e-4 / 1e-6f64).log2();
        assert!((t / expected - 1.0).abs() < 1e-3, "{t} against {expected}");
    }

    #[test]
    fn the_chain_half_lives_are_the_ones_used() {
        let chain: HashMap<String, ChainNuclide> = [
            nuclide("Co60", Some(1.0), None),
            nuclide("Fe56", None, None),
            nuclide("Ag108_m1", Some(2.0), None),
            nuclide("not a nuclide", Some(3.0), None),
        ]
        .into();
        let data = clearance_decay_data(&chain).unwrap();
        assert_eq!(data.half_life("Co60").unwrap(), Some(1.0));
        assert_eq!(data.half_life("Ag108m").unwrap(), Some(2.0));
        assert_eq!(data.half_life("Fe56").unwrap(), None);
        // Absent from the chain, so stable here, as activity() treats it.
        assert_eq!(data.half_life("Cs137").unwrap(), None);
    }

    #[test]
    fn a_cobalt_steel_index_follows_the_chain_half_life() {
        let half_life = 1.663_2e8;
        let chain: HashMap<String, ChainNuclide> = [
            nuclide("Co60", Some(half_life), None),
            nuclide("Fe56", None, None),
        ]
        .into();
        let atoms_per_barn_cm = [("Fe56", 0.0849), ("Co60", 1e-10)];
        let inventory = clearance::Material::from_atom_densities(atoms_per_barn_cm)
            .unwrap()
            .with_decay_data(clearance_decay_data(&chain).unwrap());
        let set = clearance::get_limit_set("UK_EPR16_out_of_scope").unwrap();
        let result = clearance::clearance_index(
            &inventory,
            &set,
            clearance::ClearanceOptions {
                metal: false,
                apply_default_limit: true,
                exclude_daughters: true,
            },
        )
        .unwrap();

        let data = clearance::DecayData::shared_default();
        let mass_per_cm3 = (0.0849 * data.atomic_mass("Fe56").unwrap()
            + 1e-10 * data.atomic_mass("Co60").unwrap())
            * 1e24
            / clearance::AVOGADRO;
        let bq_per_g = 1e-10 * 1e24 * std::f64::consts::LN_2 / half_life / mass_per_cm3;
        // UK EPR 2016 limits Co-60 to 0.1 Bq/g.
        let expected = bq_per_g / 0.1;
        assert!((result.index - expected).abs() <= 1e-12 * expected);
    }
}
