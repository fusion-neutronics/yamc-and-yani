//! Displacement damage over an irradiation: damage energy per atom and NRT dpa.
//!
//! Asked for with a [`DamageRequest`] on [`crate::transmute_materials`]. Each
//! nuclide's MT=444 damage-energy cross section [eV barn] is folded against
//! the step's spectrum by the same multigroup collapse the reaction rates use
//! (see [`crate::multigroup`]), giving the damage energy it receives per atom
//! per second. Each irradiation step then adds, per element, that rate
//! averaged over the element's own nuclides at the step's composition, times
//! the step's flux magnitude and duration. A cooling step adds nothing.
//!
//! # Per element and in total
//!
//! The dpa of an element `X` is the damage energy deposited per atom of `X`,
//! from `X`'s own nuclides, converted with `X`'s displacement threshold energy
//! by [`yamc_element::displacement::nrt_dpa`]. The material total is the
//! atom-fraction-weighted sum over elements, `sum_X f_X * dpa_X`, so each
//! element's damage energy is converted with its own `E_d` before the elements
//! are combined. This is the elemental superposition of the NRT model, which
//! is defined for a monatomic target (M. J. Norgett, M. T. Robinson,
//! I. M. Torrens, Nucl. Eng. Des. 33 (1975) 50; ASTM E521): each element's
//! recoils are treated as if they slowed down among atoms of their own kind.
//! It reduces to the elemental value for a pure element. What it leaves out
//! is the transfer of recoil energy between elements in a cascade, which the
//! polyatomic displacement functions of D. M. Parkin and C. A. Coulter
//! (J. Nucl. Mater. 101 (1981) 261) describe and a single `E_d` per element
//! cannot. The damage energy total is weighted the same way, so it is the
//! damage energy per atom of the material.
//!
//! # The step's composition
//!
//! A step's composition is taken as the average of its start and end states:
//! the element's rate is `(sum_n N_n D_n)` over its nuclides at both ends
//! divided by its atoms at both ends, which is the trapezoidal rule on the
//! damage deposited and stays defined for an element that appears or burns out
//! within the step. A nuclide that burns out over a step therefore contributes
//! less to it, and nothing to the steps after.
//!
//! # What is not counted, and said so
//!
//! A nuclide whose data carries no MT=444 (or whose data the library does not
//! publish at all, which happens for short-lived products) is not given a
//! damage energy of zero silently: it is listed in
//! [`DisplacementDamage::without_damage_energy`] with the largest atom
//! fraction it reached on an irradiated step. A nuclide of the starting
//! composition without MT=444 is refused instead, because the material being
//! irradiated cannot be assessed without it.
//!
//! An element with no displacement threshold energy, from the defaults in
//! [`yamc_element::displacement`] or the request, is never given a guessed
//! one. It contributes its damage energy to the damage energy totals, but no
//! dpa, and is listed in [`DisplacementDamage::without_displacement_energy`]
//! with the largest atom fraction it reached. Every other element's dpa is
//! unaffected, so a steel's iron dpa, the figure its limits are quoted in,
//! needs no threshold for its nitrogen or silicon. The material total dpa
//! does: one of the starting composition without a threshold makes
//! [`DisplacementDamage::total_dpa`] refuse, naming it and its atom fraction.
//! A transmutation product without one (hydrogen and helium from `(n,p)` and
//! `(n,a)`, rhenium from tungsten) is left out of the total, as before.
//!
//! # Uncertainty
//!
//! With a `DataUncertainty` on the same call, each replica gets its own
//! damage energy and dpa ([`DisplacementDamage::replicas`]), from three
//! things that move per replica:
//!
//! - **Its composition.** `accumulate` runs over the replica's own states,
//!   so a nuclide that burns faster in a replica damages less there.
//! - **Its cross sections.** MT=444 carries no covariance of its own, but it
//!   is the sum `K = Σ_mt σ_mt h_mt` of what each reaction deposits, and the
//!   deposit per reaction `h_mt` is a property of the reaction
//!   ([`yamc_nuclide::deposit`]). A draw moves the damage-energy rate by
//!   `Σ_mt h_mt Δσ_mt` folded against the spectrum. Each nuclide of the
//!   starting composition is loaded whole, its field widened to the partials
//!   the damage energy comes from (elastic and inelastic carry most of it and
//!   are not activation channels), and every replica reads its activation
//!   rates and its damage energy off one draw of that field
//!   ([`crate::covariance_fold::cell_fields_widened`]). What the deposits
//!   do not reproduce, fission's share above all, is held at nominal, and
//!   [`crate::uncertainty::Info::damage_energy`] says how much that is.
//! - **Its flux spectrum**, where the spectrum carries a per-bin sigma: the
//!   damage energy's own per-group terms under the replica's flux draw, as
//!   the reaction rates are moved.
//!
//! Held at nominal, and listed in [`crate::uncertainty::Info::not_perturbed`]:
//! the damage energy of transmutation products (a small share of the atoms on
//! any schedule a dpa is asked of), short-range (LB=8) blocks, which average
//! away over a spectrum's groups, and, for a nuclide whose resonance
//! parameters are sampled, the resonance range the parameters would move.
//! The displacement threshold energies are inputs and are not perturbed.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use yamc_element::displacement::{
    check_displacement_energy, default_displacement_energy, nrt_dpa, DisplacementEnergy,
    DisplacementEnergySource,
};
use yamc_element::element::element_symbol_from_nuclide;
use yamc_materials::material::Material;
use yamc_nuclide::load_scope::LoadScope;
use yamc_nuclide::nuclide::get_or_load_nuclide;

use crate::self_shielding::Shielding;
use crate::{MultigroupSpectrum, TransmuteStep};

/// The ENDF MT number of the damage-energy production cross section, in eV
/// barn.
pub const MT_DAMAGE_ENERGY: i32 = 444;

/// A request for displacement damage on a transmutation, with any displacement
/// threshold energies that replace the defaults.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DamageRequest {
    displacement_energies: BTreeMap<String, f64>,
}

impl DamageRequest {
    /// Damage with the default displacement threshold energies, replaced per
    /// element by `displacement_energies` (element symbol to `E_d` in eV).
    ///
    /// Errors on a key that is not an element symbol or an energy that is not
    /// positive and finite.
    pub fn new(
        displacement_energies: impl IntoIterator<Item = (String, f64)>,
    ) -> Result<Self, String> {
        let mut out = BTreeMap::new();
        for (symbol, energy) in displacement_energies {
            check_displacement_energy(&symbol, energy)?;
            out.insert(symbol, energy);
        }
        Ok(Self {
            displacement_energies: out,
        })
    }

    /// The user's displacement threshold energies, by element symbol \[eV\].
    pub fn displacement_energies(&self) -> &BTreeMap<String, f64> {
        &self.displacement_energies
    }

    /// The displacement threshold energy for an element: the user's, else the
    /// default, else `None`.
    pub fn displacement_energy(&self, symbol: &str) -> Option<DisplacementEnergy> {
        match self.displacement_energies.get(symbol) {
            Some(&energy_ev) => Some(DisplacementEnergy {
                energy_ev,
                source: DisplacementEnergySource::User,
            }),
            None => default_displacement_energy(symbol),
        }
    }
}

/// Displacement damage for one material over the schedule.
///
/// The series are cumulative and indexed as the material's states: entry 0 is
/// the initial composition and holds zero, and entry `i` is the total after
/// schedule step `i - 1`.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default, PartialEq)]
pub struct DisplacementDamage {
    /// Damage energy per atom of the material \[eV\].
    pub damage_energy: Vec<f64>,
    /// NRT displacements per atom of the material.
    pub dpa: Vec<f64>,
    /// Per element, damage energy per atom of that element \[eV\].
    pub element_damage_energy: BTreeMap<String, Vec<f64>>,
    /// Per element with a displacement threshold energy, NRT displacements per
    /// atom of that element.
    pub element_dpa: BTreeMap<String, Vec<f64>>,
    /// The displacement threshold energy each element in `element_dpa` was
    /// converted with, and where it came from.
    #[serde(with = "crate::serde_remote::displacement_energies")]
    pub displacement_energies: BTreeMap<String, DisplacementEnergy>,
    /// Nuclides present on an irradiated step with no MT=444 to fold, each with
    /// the largest atom fraction it reached there. Their damage energy is not
    /// counted.
    pub without_damage_energy: BTreeMap<String, f64>,
    /// Product elements present on an irradiated step with no displacement
    /// threshold energy, each with the largest atom fraction it reached there.
    /// Their damage energy is counted; their dpa is not.
    pub without_displacement_energy: BTreeMap<String, f64>,
    /// Elements of the starting composition with no displacement threshold
    /// energy, each with its atom fraction there: what keeps
    /// [`Self::total_dpa`] from answering.
    #[serde(default)]
    pub total_dpa_without: BTreeMap<String, f64>,
    /// Every uncertainty replica's series, when the transmutation also asked
    /// for nuclear-data uncertainty.
    pub replicas: Option<DamageReplicas>,
}

impl DisplacementDamage {
    /// The material total dpa, which needs a displacement threshold energy
    /// for every element of the starting composition; the error names the
    /// ones without and their atom fractions. Each element's own dpa
    /// (`element_dpa`) needs only its own.
    pub fn total_dpa(&self) -> Result<&[f64], String> {
        if self.total_dpa_without.is_empty() {
            return Ok(&self.dpa);
        }
        let named = self
            .total_dpa_without
            .iter()
            .map(|(el, f)| format!("{el} ({:.3}% of the atoms)", 100.0 * f))
            .collect::<Vec<_>>()
            .join(", ");
        let example = self
            .total_dpa_without
            .keys()
            .map(|el| format!("\"{el}\": ..."))
            .collect::<Vec<_>>()
            .join(", ");
        Err(format!(
            "the material total dpa needs a displacement threshold energy for every element \
             it starts with, and none is known for {named}: neither ASTM E521 nor the \
             OECD-NEA 2015 report (NEA/NSC/DOC(2015)9) gives one, and it is not guessed. \
             Each element's own dpa needs only its own threshold (element=\"Fe\", say); for \
             the total, supply the missing ones in eV with displacement_energies={{{example}}}."
        ))
    }
}

/// The damage series of every uncertainty replica, indexed
/// `[replica][state]` with the states as in [`DisplacementDamage`].
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default, PartialEq)]
pub struct DamageReplicas {
    /// Damage energy per atom of the material \[eV\].
    pub damage_energy: Vec<Vec<f64>>,
    /// NRT displacements per atom of the material.
    pub dpa: Vec<Vec<f64>>,
    /// Per element of [`DisplacementDamage::element_damage_energy`].
    pub element_damage_energy: BTreeMap<String, Vec<Vec<f64>>>,
    /// Per element of [`DisplacementDamage::element_dpa`].
    pub element_dpa: BTreeMap<String, Vec<Vec<f64>>>,
}

/// What a material's uncertainty replicas need to move its damage energy.
#[derive(Clone)]
pub(crate) struct ReplicaDamage<'a> {
    /// Every material's widened nuclides, shared so a nuclide is drawn alike
    /// in each ([`damage_inputs`]).
    pub inputs: &'a crate::covariance_fold::DamageInputs,
    /// Per spectrum of the material, per nuclide of its starting
    /// composition, the damage-energy rate per group at unit flux.
    pub per_group: Vec<HashMap<String, Vec<f64>>>,
}

/// The per-group damage-energy rates [`ReplicaDamage::per_group`] holds, for
/// `material`'s starting composition, whose MT=444 must be loaded.
pub(crate) fn per_group_rates(
    material: &Material,
    spectra: &[MultigroupSpectrum],
    shielding: Option<&Shielding>,
) -> Vec<HashMap<String, Vec<f64>>> {
    let mut names: Vec<String> = material
        .nuclides
        .iter()
        .filter(|&(_, &n)| n > 0.0)
        .map(|(name, _)| name.clone())
        .collect();
    names.sort();
    spectra
        .iter()
        .map(|s| {
            crate::multigroup::per_group_damage_energy_rates(
                material,
                &s.masses,
                &s.boundaries,
                shielding,
                &names,
            )
            .into_iter()
            .filter_map(|(name, groups)| Some((name, groups?)))
            .collect()
        })
        .collect()
}

/// The damage energy per reaction of each non-redundant partial of every
/// nuclide of `whole` ([`crate::covariance_fold::whole_nuclides`]): what
/// widens its field to its damage energy.
pub(crate) fn damage_inputs(
    whole: &crate::covariance_fold::WholeNuclides,
) -> crate::covariance_fold::DamageInputs {
    use yamc_nuclide::deposit::{deposits, Response};
    let one = |((name, temperature), nuclide): (
        &(String, String),
        &std::sync::Arc<yamc_nuclide::Nuclide>,
    )| {
        let t = nuclide
            .loaded_temperatures
            .iter()
            .position(|l| l == temperature)
            .or_else(|| (nuclide.loaded_temperatures.len() == 1).then_some(0));
        let deposits = match t {
            Some(t) => {
                let partials: BTreeSet<i32> = nuclide.reactions[t]
                    .iter()
                    .filter(|(_, r)| !r.redundant)
                    .map(|(mt, _)| *mt)
                    .collect();
                deposits(nuclide, t, Response::DamageEnergy, &partials)
            }
            None => BTreeMap::new(),
        };
        (
            (name.clone(), temperature.clone()),
            crate::covariance_fold::DamageDeposits {
                nuclide: std::sync::Arc::clone(nuclide),
                deposits,
            },
        )
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        whole.par_iter().map(one).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        whole.iter().map(one).collect()
    }
}

/// The elements of a composition with a positive amount.
fn elements_of(nuclides: &HashMap<String, f64>) -> BTreeSet<String> {
    nuclides
        .iter()
        .filter(|&(_, &n)| n > 0.0)
        .map(|(name, _)| element_symbol_from_nuclide(name))
        .collect()
}

/// The nuclides the damage fold needs data for, loaded into `material` with
/// MT=444 among their reactions.
///
/// Those of the starting composition are required, and an error names any the
/// library cannot supply. A product is folded only if the solve already loaded
/// data for it: one it did not is a daughter the library does not publish, or
/// one with no reactions in the chain, and fetching it here would mean a
/// download per short-lived product for a negligible share of the atoms. It is
/// reported instead.
///
/// A nuclide whose load already covers MT=444 is left as it is. One that does
/// not is reloaded at its own scope plus MT=444, so nothing it holds is
/// dropped and the activation load stays as narrow as before when damage is
/// not asked for.
pub(crate) fn ensure_damage_data_loaded(
    material: &mut Material,
    states: &[Material],
) -> Result<(), Box<dyn std::error::Error>> {
    let composition: HashSet<String> = material
        .nuclides
        .iter()
        .filter(|&(_, &n)| n > 0.0)
        .map(|(name, _)| name.clone())
        .collect();
    let mut present: HashSet<String> = composition.clone();
    for state in states {
        for (name, &n) in &state.nuclides {
            if n > 0.0 && material.nuclide_data.contains_key(name) {
                present.insert(name.clone());
            }
        }
    }
    let temperatures = (!material.temperature().is_empty())
        .then(|| HashSet::from([material.temperature().to_string()]));

    let mut to_load: Vec<(String, LoadScope, Option<String>)> = Vec::new();
    {
        let cfg = yamc_nuclide::config::CONFIG
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut names: Vec<&String> = present.iter().collect();
        names.sort();
        for name in names {
            let (scope, source) = match material.nuclide_data.get(name) {
                Some(nd) if nd.load_scope.wants_mt(MT_DAMAGE_ENERGY) => continue,
                Some(nd) => {
                    let mut scope = nd.load_scope.clone();
                    if let Some(mts) = scope.mts.as_mut() {
                        mts.insert(MT_DAMAGE_ENERGY);
                    }
                    (
                        scope,
                        nd.reload_source().or_else(|| cfg.get_cross_section(name)),
                    )
                }
                None => (
                    LoadScope::activation(HashSet::from([MT_DAMAGE_ENERGY]))
                        .with_temperatures(temperatures.clone()),
                    cfg.get_cross_section(name),
                ),
            };
            to_load.push((name.clone(), scope, source));
        }
    }

    let load_one = |(name, scope, source): (String, LoadScope, Option<String>)| {
        let Some(source) = source else {
            return Err(format!("{name}: no cross section source is configured"));
        };
        let sources = HashMap::from([(name.clone(), source)]);
        get_or_load_nuclide(&name, &sources, &scope)
            .map(|nd| (name.clone(), nd))
            .map_err(|e| {
                // The first line only; the rest is the library's whole index.
                let text = e.to_string();
                text.lines().next().unwrap_or(&text).to_string()
            })
    };
    let loaded: Vec<_> = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            to_load.into_par_iter().map(load_one).collect()
        }
        #[cfg(target_arch = "wasm32")]
        {
            to_load.into_iter().map(load_one).collect()
        }
    };
    let mut refused = Vec::new();
    for outcome in loaded {
        match outcome {
            Ok((name, nd)) => {
                material.nuclide_data.insert(name, nd);
            }
            Err(message) => refused.push(message),
        }
    }
    if !refused.is_empty() {
        refused.sort();
        return Err(format!(
            "damage-energy data could not be loaded for the material's nuclides:\n  {}",
            refused.join("\n  ")
        )
        .into());
    }
    Ok(())
}

/// Displacement damage for one material over its schedule.
///
/// `material` holds the data (with MT=444, see [`ensure_damage_data_loaded`])
/// and the starting composition in atoms/barn-cm, as the collapse reads them;
/// `states` are the solve's states, initial first, one more than `steps`.
/// With `ensemble`, the material's uncertainty replicas, every replica's
/// series too ([`DisplacementDamage::replicas`]).
///
/// `step_compositions` names, per step, the composition a step that
/// re-collapsed was collapsed at (empty or `None` where it used its
/// spectrum's collapse at `material`). Such a step's damage energy is
/// collapsed there too, appended after the spectra in step order, the order
/// the uncertainty replicas index their damage factors in.
#[allow(clippy::too_many_arguments)]
pub(crate) fn displacement_damage(
    material: &Material,
    states: &[Material],
    spectra: &[MultigroupSpectrum],
    steps: &[TransmuteStep],
    step_compositions: &[Option<Material>],
    shielding: Option<&Shielding>,
    request: &DamageRequest,
    ensemble: Option<&crate::uncertainty::Ensemble>,
) -> Result<DisplacementDamage, Box<dyn std::error::Error>> {
    // One collapse per spectrum at `material`, then one per re-collapsed step.
    let mut collapses: Vec<(&MultigroupSpectrum, &Material)> =
        spectra.iter().map(|s| (s, material)).collect();
    let mut steps: Vec<TransmuteStep> = steps.to_vec();
    for (st, at) in steps.iter_mut().zip(step_compositions) {
        if let (Some((s, rate)), Some(at)) = (st.irradiation, at) {
            st.irradiation = Some((collapses.len(), rate));
            collapses.push((&spectra[s], at));
        }
    }
    // Per collapse, every nuclide present at either end of a step it drives.
    let mut wanted: Vec<HashSet<String>> = vec![HashSet::new(); collapses.len()];
    for (i, st) in steps.iter().enumerate() {
        if let Some((s, _)) = st.irradiation {
            for state in &states[i..=i + 1] {
                wanted[s].extend(
                    state
                        .nuclides
                        .iter()
                        .filter(|&(_, &n)| n > 0.0)
                        .map(|(name, _)| name.clone()),
                );
            }
        }
    }
    let per_spectrum: Vec<HashMap<String, Option<f64>>> = collapses
        .iter()
        .zip(wanted)
        .map(|((s, at), names)| {
            let mut names: Vec<String> = names.into_iter().collect();
            names.sort();
            crate::multigroup::damage_energy_rates(
                at,
                &s.masses,
                &s.boundaries,
                1.0,
                shielding,
                &names,
            )
        })
        .collect();

    // A nuclide the material is made of with no MT=444 is a gap in the
    // answer for the very thing being irradiated, not a trace product.
    let mut absent: Vec<&str> = per_spectrum
        .iter()
        .flat_map(|rates| {
            rates
                .iter()
                .filter(|(name, d)| {
                    d.is_none() && material.nuclides.get(*name).is_some_and(|&n| n > 0.0)
                })
                .map(|(name, _)| name.as_str())
        })
        .collect();
    absent.sort_unstable();
    absent.dedup();
    if !absent.is_empty() {
        return Err(format!(
            "the cross section library has no MT=444 damage-energy cross section for {}, \
             which the material is made of, so its displacement damage cannot be \
             computed. Use a library that carries MT=444 for it, or leave it out of the \
             composition.",
            absent.join(", ")
        )
        .into());
    }

    let nominal: Vec<&HashMap<String, f64>> = states.iter().map(|m| &m.nuclides).collect();
    let steps: Vec<(f64, Option<(usize, f64)>)> =
        steps.iter().map(|st| (st.dt, st.irradiation)).collect();
    let mut out = accumulate(&nominal, &steps, &per_spectrum, request);
    if let Some(ensemble) = ensemble.filter(|e| e.replicas() > 0) {
        out.replicas = Some(replicas(
            &out,
            nominal[0],
            &steps,
            &per_spectrum,
            ensemble,
            request,
        ));
    }
    Ok(out)
}

/// Every replica's series: [`accumulate`] over the replica's own states, with
/// each nuclide's damage-energy rate scaled by the replica's factor for it
/// ([`crate::uncertainty::Ensemble`] keeps them).
fn replicas(
    nominal: &DisplacementDamage,
    initial: &HashMap<String, f64>,
    steps: &[(f64, Option<(usize, f64)>)],
    per_spectrum: &[HashMap<String, Option<f64>>],
    ensemble: &crate::uncertainty::Ensemble,
    request: &DamageRequest,
) -> DamageReplicas {
    let mut out = DamageReplicas::shaped_as(nominal);
    for r in 0..ensemble.replicas() {
        let rates: Vec<HashMap<String, Option<f64>>> = per_spectrum
            .iter()
            .enumerate()
            .map(|(s, rates)| {
                rates
                    .iter()
                    .map(|(name, d)| {
                        let f = ensemble.damage_factor(r, s, name);
                        (name.clone(), d.map(|d| d * f))
                    })
                    .collect()
            })
            .collect();
        let held = ensemble.replica_inventories(r);
        let mut states = vec![initial];
        states.extend(held.iter());
        out.push(accumulate(&states, steps, &rates, request));
    }
    out
}

impl DamageReplicas {
    /// No replicas yet, over the elements of `nominal`'s breakdown.
    fn shaped_as(nominal: &DisplacementDamage) -> Self {
        let empty =
            |m: &BTreeMap<String, Vec<f64>>| m.keys().map(|el| (el.clone(), Vec::new())).collect();
        Self {
            element_damage_energy: empty(&nominal.element_damage_energy),
            element_dpa: empty(&nominal.element_dpa),
            ..Default::default()
        }
    }

    /// Append one replica's series. An element of the nominal breakdown the
    /// replica never reached is a zero series in it.
    fn push(&mut self, d: DisplacementDamage) {
        let zeros = vec![0.0; d.dpa.len()];
        for (el, series) in self.element_damage_energy.iter_mut() {
            series.push(d.element_damage_energy.get(el).unwrap_or(&zeros).clone());
        }
        for (el, series) in self.element_dpa.iter_mut() {
            series.push(d.element_dpa.get(el).unwrap_or(&zeros).clone());
        }
        self.damage_energy.push(d.damage_energy);
        self.dpa.push(d.dpa);
    }
}

/// What one uncertainty replica of a transport-coupled run read for its
/// damage: its own damage-energy rates, folded as it finished
/// ([`tallied_replica`]), or its own flux alone on the nominal data
/// ([`TalliedReplica::flux`]).
#[derive(Clone, Debug, Default)]
pub struct TalliedReplica {
    /// Per irradiated step, in step order, each nuclide's rate per atom per
    /// source particle, `None` for one without MT=444.
    rates: Option<Vec<HashMap<String, Option<f64>>>>,
    /// Per schedule step, the replica's own flux, `None` where it is the
    /// nominal's.
    own: Vec<Option<MultigroupSpectrum>>,
}

impl TalliedReplica {
    /// A replica that read the nominal data under its own flux: per schedule
    /// step, the flux its transport tallied, `None` where it is the nominal's.
    pub fn flux(own: Vec<Option<MultigroupSpectrum>>) -> Self {
        Self { rates: None, own }
    }
}

/// The irradiated steps of a tallied schedule: those with a source and a flux
/// in the material.
fn irradiated(spectra: &[Option<MultigroupSpectrum>], source_rates: &[f64]) -> Vec<usize> {
    (0..spectra.len())
        .filter(|&i| spectra[i].is_some() && source_rates[i] > 0.0)
        .collect()
}

/// Every irradiated step's damage-energy rates for the nuclides present at
/// either end of it, folded from `data` against the step's flux: `own[i]`
/// where the replica tallied its own, else `nominal[i]`.
fn fold_steps(
    data: &Material,
    states: &[&HashMap<String, f64>],
    nominal: &[Option<MultigroupSpectrum>],
    own: &[Option<MultigroupSpectrum>],
    source_rates: &[f64],
) -> Vec<HashMap<String, Option<f64>>> {
    irradiated(nominal, source_rates)
        .into_iter()
        .map(|i| {
            let spectrum = own
                .get(i)
                .and_then(Option::as_ref)
                .or(nominal[i].as_ref())
                .expect("an irradiated step has a flux");
            let mut names: Vec<String> = states[i..=i + 1]
                .iter()
                .flat_map(|m| m.iter().filter(|&(_, &n)| n > 0.0).map(|(k, _)| k.clone()))
                .collect();
            names.sort();
            names.dedup();
            crate::multigroup::damage_energy_rates(
                data,
                &spectrum.masses,
                &spectrum.boundaries,
                1.0,
                None,
                &names,
            )
        })
        .collect()
}

/// One replica's damage-energy rates, from its own data and flux.
///
/// `data` holds the nuclear data the replica read (the nominal material from
/// [`ensure_damage_data_loaded`], or that material with the replica's draw
/// applied, its MT=444 moved by what the drawn reactions deposit); `initial`
/// and `inventories` are its states, the starting one and one per step;
/// `nominal` the nominal run's per-step flux and `own` the replica's, `None`
/// where it is the nominal's. Called as each replica finishes, so its
/// perturbed library need not be kept.
pub fn tallied_replica(
    data: &Material,
    initial: &HashMap<String, f64>,
    inventories: &[HashMap<String, f64>],
    nominal: &[Option<MultigroupSpectrum>],
    own: &[Option<MultigroupSpectrum>],
    source_rates: &[f64],
) -> TalliedReplica {
    let mut states = vec![initial];
    states.extend(inventories);
    TalliedReplica {
        rates: Some(fold_steps(data, &states, nominal, own, source_rates)),
        own: Vec::new(),
    }
}

/// Load the MT=444 a damage fold reads into `material`, the starting
/// composition, for it and every product the states reach that it holds data
/// for ([`ensure_damage_data_loaded`]).
pub fn load_damage_data(
    material: &mut Material,
    states: &[Material],
) -> Result<(), Box<dyn std::error::Error>> {
    ensure_damage_data_loaded(material, states)
}

/// Displacement damage on a transport-coupled transmutation: damage energy per
/// atom and NRT dpa, with every replica's series when `ensemble` is given.
///
/// The transport tallies each material's flux on its union energy grid, per
/// source particle, and `spectra[i]` is step `i`'s (the mean of its predictor
/// and corrector in the coupled method; the one transport in the independent
/// one), `None` for a cooling step or a material the transport did not
/// reach. Each nuclide's MT=444 is folded against it as the spectrum path
/// folds it against a given spectrum ([`displacement_damage`]), and the step
/// adds `source_rates[i] * timesteps[i]` of that rate over the average of its
/// start and end compositions, `states[i]` and `states[i + 1]`.
///
/// `material` is the starting composition, sum mode; the MT=444 the fold
/// needs is loaded into it ([`ensure_damage_data_loaded`]).
///
/// Replica `r` of `ensemble` is accumulated over its own inventories with
/// `replicas[r]`'s rates ([`tallied_replica`]), so its damage moves with its
/// composition, its own transport's flux and the library it read. A replica
/// without an entry read the nominal flux and data.
pub fn tallied_displacement_damage(
    material: &mut Material,
    states: &[Material],
    spectra: &[Option<MultigroupSpectrum>],
    timesteps: &[f64],
    source_rates: &[f64],
    request: &DamageRequest,
    ensemble: Option<(&crate::uncertainty::Ensemble, &[TalliedReplica])>,
) -> Result<DisplacementDamage, Box<dyn std::error::Error>> {
    ensure_damage_data_loaded(material, states)?;
    let on = irradiated(spectra, source_rates);
    let used: Vec<MultigroupSpectrum> = on.iter().map(|&i| spectra[i].clone().unwrap()).collect();
    let steps: Vec<TransmuteStep> = timesteps
        .iter()
        .enumerate()
        .map(|(i, &dt)| TransmuteStep {
            dt,
            irradiation: on
                .iter()
                .position(|&k| k == i)
                .map(|s| (s, source_rates[i])),
        })
        .collect();
    let mut out = displacement_damage(material, states, &used, &steps, &[], None, request, None)?;
    if let Some((ensemble, replicas)) = ensemble.filter(|(e, _)| e.replicas() > 0) {
        let plain: Vec<(f64, Option<(usize, f64)>)> =
            steps.iter().map(|st| (st.dt, st.irradiation)).collect();
        let mut series = DamageReplicas::shaped_as(&out);
        for r in 0..ensemble.replicas() {
            let held = ensemble.replica_inventories(r);
            let mut states_r = vec![&states[0].nuclides];
            states_r.extend(held.iter());
            let rates = match replicas.get(r) {
                Some(TalliedReplica {
                    rates: Some(rates), ..
                }) => rates.clone(),
                Some(replica) => {
                    fold_steps(material, &states_r, spectra, &replica.own, source_rates)
                }
                None => fold_steps(material, &states_r, spectra, &[], source_rates),
            };
            series.push(accumulate(&states_r, &plain, &rates, request));
        }
        out.replicas = Some(series);
    }
    Ok(out)
}

/// One state's per-element sums.
#[derive(Default, Clone, Copy)]
struct ElementSums {
    /// Atoms of the element [atoms/barn-cm].
    atoms: f64,
    /// `sum_n N_n D_n` over its nuclides with damage data [eV/s per barn-cm at
    /// unit flux].
    damage: f64,
}

/// The arithmetic of [`displacement_damage`], on plain numbers.
///
/// `states[i]` is the composition (atoms/barn-cm) before step `i` and
/// `states[i + 1]` after it; `steps[i]` is `(dt, Some((spectrum, flux)))` or
/// `(dt, None)` for cooling; `per_spectrum[s][nuclide]` is the damage-energy
/// rate per atom at unit flux, `None` for no MT=444.
pub(crate) fn accumulate(
    states: &[&HashMap<String, f64>],
    steps: &[(f64, Option<(usize, f64)>)],
    per_spectrum: &[HashMap<String, Option<f64>>],
    request: &DamageRequest,
) -> DisplacementDamage {
    let n_states = steps.len() + 1;
    let mut out = DisplacementDamage {
        damage_energy: vec![0.0; n_states],
        dpa: vec![0.0; n_states],
        ..Default::default()
    };

    // The elements of the breakdown: the starting composition's, and any
    // product present on an irradiated step.
    // Every sum below runs in name order. A `HashMap`'s order differs between
    // two maps holding the same entries, so summing in it gave one material
    // a dpa that differed in its last bits from run to run, and alone from
    // beside another material.
    let mut elements: BTreeSet<String> = elements_of(states[0]);
    for (i, (_, irradiation)) in steps.iter().enumerate() {
        if irradiation.is_some() {
            elements.extend(elements_of(states[i]));
            elements.extend(elements_of(states[i + 1]));
        }
    }
    let start_total: f64 = states[0].values().map(|n| n.max(0.0)).sum();
    for el in &elements {
        out.element_damage_energy
            .insert(el.clone(), vec![0.0; n_states]);
        if request.displacement_energy(el).is_none() && start_total > 0.0 {
            let atoms: f64 = states[0]
                .iter()
                .filter(|(name, n)| **n > 0.0 && element_symbol_from_nuclide(name) == *el)
                .map(|(_, n)| *n)
                .sum();
            if atoms > 0.0 {
                out.total_dpa_without
                    .insert(el.clone(), atoms / start_total);
            }
        }
        match request.displacement_energy(el) {
            Some(ed) => {
                out.displacement_energies.insert(el.clone(), ed);
                out.element_dpa.insert(el.clone(), vec![0.0; n_states]);
            }
            None => {
                out.without_displacement_energy.insert(el.clone(), 0.0);
            }
        }
    }

    // Per state and spectrum, the element sums, noting what had no data.
    let sums = |state: &HashMap<String, f64>,
                rates: &HashMap<String, Option<f64>>,
                missing: &mut BTreeMap<String, f64>|
     -> (HashMap<String, ElementSums>, f64) {
        let mut nuclides: Vec<(&String, f64)> = state.iter().map(|(k, &n)| (k, n)).collect();
        nuclides.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let total: f64 = nuclides.iter().map(|&(_, n)| n.max(0.0)).sum();
        let mut by_element: HashMap<String, ElementSums> = HashMap::new();
        for (name, n) in nuclides {
            if n <= 0.0 {
                continue;
            }
            let entry = by_element
                .entry(element_symbol_from_nuclide(name))
                .or_default();
            entry.atoms += n;
            match rates.get(name).copied().flatten() {
                Some(d) => entry.damage += n * d,
                None => {
                    let fraction = n / total;
                    let worst = missing.entry(name.clone()).or_insert(0.0);
                    *worst = worst.max(fraction);
                }
            }
        }
        (by_element, total)
    };

    let mut missing = BTreeMap::new();
    for (i, &(dt, irradiation)) in steps.iter().enumerate() {
        let (mut step_energy, mut step_dpa) = (0.0, 0.0);
        let mut step_element_energy: HashMap<String, f64> = HashMap::new();
        if let Some((s, flux)) = irradiation {
            let (start, total_start) = sums(states[i], &per_spectrum[s], &mut missing);
            let (end, total_end) = sums(states[i + 1], &per_spectrum[s], &mut missing);
            let total = total_start + total_end;
            for el in &elements {
                let a = start.get(el).copied().unwrap_or_default();
                let b = end.get(el).copied().unwrap_or_default();
                let atoms = a.atoms + b.atoms;
                if atoms <= 0.0 {
                    continue;
                }
                let energy = flux * dt * (a.damage + b.damage) / atoms;
                let fraction = atoms / total;
                step_element_energy.insert(el.clone(), energy);
                step_energy += fraction * energy;
                match out.displacement_energies.get(el) {
                    Some(ed) => step_dpa += fraction * nrt_dpa(energy, ed.energy_ev),
                    None => {
                        let worst = out.without_displacement_energy.get_mut(el).unwrap();
                        let at_end = b.atoms / total_end.max(f64::MIN_POSITIVE);
                        let at_start = a.atoms / total_start.max(f64::MIN_POSITIVE);
                        *worst = worst.max(at_start).max(at_end);
                    }
                }
            }
        }
        out.damage_energy[i + 1] = out.damage_energy[i] + step_energy;
        out.dpa[i + 1] = out.dpa[i] + step_dpa;
        for (el, series) in out.element_damage_energy.iter_mut() {
            series[i + 1] = series[i] + step_element_energy.get(el).copied().unwrap_or(0.0);
        }
        for (el, series) in out.element_dpa.iter_mut() {
            let ed = out.displacement_energies[el].energy_ev;
            let energy = step_element_energy.get(el).copied().unwrap_or(0.0);
            series[i + 1] = series[i] + nrt_dpa(energy, ed);
        }
    }
    out.without_damage_energy = missing;
    out
}

/// Which damage series an uncertainty getter reads.
#[derive(Clone, Copy)]
enum Series {
    Dpa,
    DamageEnergy,
}

impl crate::results::TransmutationResults {
    /// NRT dpa at `step` (0 the initial composition, which has none), with
    /// the nuclear-data spread on it: the material total, or with `element`
    /// that element's own.
    ///
    /// `Ok(None)` when the transmutation did not ask for both displacement
    /// damage and nuclear-data uncertainty. See [`crate::damage`] for what the
    /// replicas move.
    pub fn dpa_uncertainty(
        &self,
        material_id: u32,
        step: usize,
        element: Option<&str>,
    ) -> Result<Option<crate::derived::Estimate>, String> {
        self.damage_estimate(material_id, step, element, Series::Dpa)
    }

    /// Damage energy per atom \[eV\] at `step`, with the nuclear-data spread on
    /// it, as [`Self::dpa_uncertainty`].
    pub fn damage_energy_uncertainty(
        &self,
        material_id: u32,
        step: usize,
        element: Option<&str>,
    ) -> Result<Option<crate::derived::Estimate>, String> {
        self.damage_estimate(material_id, step, element, Series::DamageEnergy)
    }

    fn damage_estimate(
        &self,
        material_id: u32,
        step: usize,
        element: Option<&str>,
        series: Series,
    ) -> Result<Option<crate::derived::Estimate>, String> {
        let Some(damage) = self.get_displacement_damage(material_id) else {
            return Ok(None);
        };
        let Some(replicas) = &damage.replicas else {
            return Ok(None);
        };
        let (nominal, samples) = match (series, element) {
            (Series::Dpa, None) => {
                damage.total_dpa()?;
                (&damage.dpa, &replicas.dpa)
            }
            (Series::DamageEnergy, None) => (&damage.damage_energy, &replicas.damage_energy),
            (Series::Dpa, Some(el)) => (
                damage.element_dpa.get(el).ok_or_else(|| {
                    format!(
                        "no dpa for element {el:?}; elements with dpa: {}",
                        damage
                            .element_dpa
                            .keys()
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?,
                &replicas.element_dpa[el],
            ),
            (Series::DamageEnergy, Some(el)) => (
                damage.element_damage_energy.get(el).ok_or_else(|| {
                    format!(
                        "no damage energy for element {el:?}; elements present: {}",
                        damage
                            .element_damage_energy
                            .keys()
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?,
                &replicas.element_damage_energy[el],
            ),
        };
        let nominal = *nominal
            .get(step)
            .ok_or_else(|| format!("no step {step}: the schedule has {} states", nominal.len()))?;
        let values: Vec<f64> = samples.iter().map(|r| r[step]).collect();
        Ok(Some(crate::derived::estimate(nominal, &values, None, None)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(entries: &[(&str, f64)]) -> HashMap<String, f64> {
        entries.iter().map(|&(k, v)| (k.to_string(), v)).collect()
    }

    fn rates(entries: &[(&str, Option<f64>)]) -> HashMap<String, Option<f64>> {
        entries.iter().map(|&(k, v)| (k.to_string(), v)).collect()
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1e-300), "{a} vs {b}");
    }

    /// The issue's hand check, as arithmetic: 2.05e-9 eV/s per atom of
    /// tungsten for five minutes at E_d = 90 eV is 2.7e-9 dpa.
    #[test]
    fn pure_element_is_rate_times_time_over_two_e_d() {
        let w = map(&[("W186", 1.0)]);
        let states = [&w, &w, &w];
        let d = rates(&[("W186", Some(2.05e-9))]);
        let out = accumulate(
            &states,
            &[(300.0, Some((0, 1.0))), (600.0, None)],
            &[d],
            &DamageRequest::default(),
        );
        close(out.damage_energy[1], 2.05e-9 * 300.0);
        close(out.dpa[1], 0.8 * 2.05e-9 * 300.0 / 180.0);
        assert!((out.dpa[1] - 2.733e-9).abs() < 1e-12);
        // Cooling adds nothing.
        assert_eq!(out.dpa[2], out.dpa[1]);
        assert_eq!(out.element_dpa["W"], out.dpa);
        assert_eq!(
            out.displacement_energies["W"].source,
            DisplacementEnergySource::AstmE521
        );
        assert!(out.without_damage_energy.is_empty());
    }

    /// Two elements: each converted with its own E_d, the total weighted by
    /// atom fraction.
    #[test]
    fn compound_total_is_the_atom_fraction_weighted_sum() {
        let s = map(&[("Fe56", 3.0), ("Cr52", 1.0)]);
        let states = [&s, &s];
        let d = rates(&[("Fe56", Some(4.0)), ("Cr52", Some(8.0))]);
        let request = DamageRequest::new([("Cr".to_string(), 50.0)]).unwrap();
        let out = accumulate(&states, &[(2.0, Some((0, 10.0)))], &[d], &request);
        close(out.element_damage_energy["Fe"][1], 80.0);
        close(out.element_damage_energy["Cr"][1], 160.0);
        close(out.element_dpa["Fe"][1], 0.8 * 80.0 / 80.0);
        close(out.element_dpa["Cr"][1], 0.8 * 160.0 / 100.0);
        close(out.damage_energy[1], 0.75 * 80.0 + 0.25 * 160.0);
        close(
            out.dpa[1],
            0.75 * out.element_dpa["Fe"][1] + 0.25 * out.element_dpa["Cr"][1],
        );
        assert_eq!(
            out.displacement_energies["Cr"],
            DisplacementEnergy {
                energy_ev: 50.0,
                source: DisplacementEnergySource::User
            }
        );
    }

    /// The same composition gives the same dpa to the bit whichever order
    /// its maps happen to iterate in. Each `HashMap` is seeded on its own, so
    /// fresh maps of one set of entries walk it in different orders, and a sum
    /// taken in that order moved in the last bits between a material
    /// transmuted alone and the same material beside another.
    #[test]
    fn the_sums_do_not_depend_on_map_order() {
        // Magnitudes far apart and many elements, so a reordered sum rounds
        // differently.
        let entries: Vec<(String, f64)> = [
            "Fe56", "Fe54", "Fe57", "Mn55", "Mn53", "Mn56", "Cr52", "Cr53", "Cr51", "Cr50", "V51",
            "V50", "Ti48", "H1", "H2", "H3", "He3", "He4", "Co59", "Ni58",
        ]
        .iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name.to_string(),
                0.1 + 1.0e-3_f64.powi(i as i32 % 7) * (i as f64 + 0.37),
            )
        })
        .collect();
        let damage: Vec<(String, Option<f64>)> = entries
            .iter()
            .enumerate()
            .map(|(i, (name, _))| (name.clone(), Some(1.0 / (3.0 + i as f64))))
            .collect();
        let run = |reverse: bool| {
            let mut order = entries.clone();
            let mut d = damage.clone();
            if reverse {
                order.reverse();
                d.reverse();
            }
            let start: HashMap<String, f64> = order.iter().cloned().collect();
            let end: HashMap<String, f64> =
                order.iter().map(|(k, v)| (k.clone(), v * 0.97)).collect();
            let rates: HashMap<String, Option<f64>> = d.into_iter().collect();
            let out = accumulate(
                &[&start, &end],
                &[(86400.0, Some((0, 1.06e14)))],
                &[rates],
                &DamageRequest::default(),
            );
            (out.dpa[1].to_bits(), out.damage_energy[1].to_bits())
        };
        let first = run(false);
        for i in 0..64 {
            assert_eq!(run(i % 2 == 1), first, "run {i} summed in another order");
        }
    }

    /// A step over which a nuclide burns out contributes less than the one
    /// before it, and the step after it contributes only the survivor's.
    #[test]
    fn burnout_reduces_the_contribution() {
        let start = map(&[("Fe54", 1.0), ("Fe56", 1.0)]);
        let half = map(&[("Fe54", 0.0), ("Fe56", 1.0)]);
        let states = [&start, &start, &half, &half];
        let d = rates(&[("Fe54", Some(10.0)), ("Fe56", Some(2.0))]);
        let out = accumulate(
            &states,
            &[(1.0, Some((0, 1.0))); 3],
            &[d],
            &DamageRequest::default(),
        );
        let e = &out.element_damage_energy["Fe"];
        let steps: Vec<f64> = e.windows(2).map(|w| w[1] - w[0]).collect();
        close(steps[0], 6.0);
        // Trapezoid over (Fe54 + Fe56) at the start and Fe56 alone at the end.
        close(steps[1], (10.0 + 2.0 + 2.0) / 3.0);
        close(steps[2], 2.0);
    }

    /// A product without MT=444 is reported with its atom fraction, and a
    /// product element without E_d is reported rather than refused.
    #[test]
    fn gaps_are_reported() {
        let start = map(&[("W186", 1.0)]);
        let end = map(&[("W186", 0.98), ("W187", 0.01), ("H1", 0.01)]);
        let states = [&start, &end];
        let d = rates(&[("W186", Some(1.0)), ("H1", Some(1.0))]);
        let out = accumulate(
            &states,
            &[(1.0, Some((0, 1.0)))],
            &[d],
            &DamageRequest::default(),
        );
        close(out.without_damage_energy["W187"], 0.01);
        close(out.without_displacement_energy["H"], 0.01);
        assert!(!out.element_dpa.contains_key("H"));
        assert!(out.element_damage_energy.contains_key("H"));
    }

    /// Each replica's series is the nominal arithmetic on its own states with
    /// each nuclide's rate scaled by its factor; a nuclide with no factor is
    /// at nominal.
    #[test]
    fn replicas_scale_by_their_factors_on_their_own_states() {
        let start = map(&[("Fe56", 1.0), ("Cr52", 1.0)]);
        let d = rates(&[("Fe56", Some(4.0)), ("Cr52", Some(8.0))]);
        let steps = [(2.0, Some((0, 10.0)))];
        let request = DamageRequest::default();
        let nominal = accumulate(
            &[&start, &start],
            &steps,
            std::slice::from_ref(&d),
            &request,
        );

        let mut ensemble = crate::uncertainty::Ensemble::new(1);
        ensemble.push(vec![start.clone()]);
        ensemble.push(vec![map(&[("Fe56", 1.0), ("Cr52", 0.5)])]);
        ensemble.damage_factors = vec![
            vec![HashMap::from([("Fe56".to_string(), 1.5)])],
            vec![HashMap::new()],
        ];
        let out = replicas(&nominal, &start, &steps, &[d], &ensemble, &request);

        close(out.element_damage_energy["Fe"][0][1], 1.5 * 80.0);
        close(out.element_damage_energy["Cr"][0][1], 160.0);
        // The second replica burned half its chromium by the end of the step.
        let second = accumulate(
            &[&start, &map(&[("Fe56", 1.0), ("Cr52", 0.5)])],
            &steps,
            &[rates(&[("Fe56", Some(4.0)), ("Cr52", Some(8.0))])],
            &request,
        );
        assert_eq!(out.dpa[1], second.dpa);
        assert_eq!(out.damage_energy[1], second.damage_energy);
        assert_eq!(out.element_dpa["Fe"].len(), 2);
    }

    #[test]
    fn a_starting_element_without_e_d_blocks_only_the_total() {
        let m = map(&[("Fe56", 0.95), ("Li6", 0.05)]);
        let states = [&m, &m];
        let d = rates(&[("Fe56", Some(1e-9)), ("Li6", Some(1e-9))]);
        let steps = [(300.0, Some((0, 1.0)))];
        let out = accumulate(
            &states,
            &steps,
            std::slice::from_ref(&d),
            &DamageRequest::default(),
        );
        let err = out.total_dpa().unwrap_err();
        assert!(
            err.contains("Li") && err.contains("5") && err.contains("displacement_energies"),
            "{err}"
        );
        assert!(out.element_dpa["Fe"][1] > 0.0);
        let ok = DamageRequest::new([("Li".to_string(), 25.0)]).unwrap();
        assert!(accumulate(&states, &steps, &[d], &ok).total_dpa().is_ok());
    }

    #[test]
    fn bad_overrides_are_refused() {
        assert!(DamageRequest::new([("Iron".to_string(), 40.0)]).is_err());
        assert!(DamageRequest::new([("Fe".to_string(), -40.0)]).is_err());
    }
}
