//! What each nuclide turns into, by decay, by neutrons and by fission.
//!
//! Three sublibraries say this: radioactive decay, neutron reactions and fission product
//! yields. [`Chain::from_endf`] puts what they say of each nuclide in one place.

use std::collections::BTreeMap;

use crate::data::{gnds_name, zam, ATOMIC_SYMBOL};
use crate::decay::{Decay, FissionProductYields};
use crate::error::Result;
use crate::material::Material;
use crate::radionuclide_production::{isomer_table_from_materials, Isomer};
use crate::reaction::FISSION_MTS;

/// The particle that induces a reaction, as a reaction name spells it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Projectile {
    /// The symbol a reaction name opens with: the `n` of `"(n,2n)"`.
    pub symbol: &'static str,
    /// Mass number.
    pub a: i64,
    /// Atomic number.
    pub z: i64,
}

/// The neutron, the projectile of every reaction in [`transmutation_reactions`].
pub const NEUTRON: Projectile = Projectile {
    symbol: "n",
    a: 1,
    z: 0,
};

/// The chain's name for MT=5, `(n,anything)`: [`NEUTRON`]'s symbol and `X`.
///
/// Unlike every other kind, its channels carry no fixed branching. A row
/// names one product of the reaction, a residual nucleus or a light particle,
/// and the converter writes beside it the product's multiplicity against
/// incident energy, from the evaluation's MF=6 MT=5, and whether it is a share
/// (see `reactions/reactions.arrow` in `nuclear-data-schema`). The split is
/// folded against each spectrum (yani-transmute's branching rule): the
/// residuals as shares of the MT=5 total, pointwise, and every other product
/// as its multiplicity times that total. Until a fold sets it, a row's
/// `branching` is NaN, which the matrix builder refuses to solve with. A row
/// with no target says the evaluation gives no residual for MT=5, and carries
/// zero.
///
/// Defined here, the one crate both the converter and the reader link, so the
/// two cannot spell it differently. It is not a list of emitted particles, so
/// [`reaction_particles`] does not read it.
pub const ANYTHING: &str = "(n,X)";

/// Every projectile a reaction name may open with. A name opening with any
/// other symbol is not a reaction this crate can read.
pub const PROJECTILES: [Projectile; 1] = [NEUTRON];

/// A reaction name read as the particle that goes in and the ones that come
/// out. What the reaction does to its target follows from these alone, so it
/// is worked out here rather than tabulated beside each name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReactionParticles {
    /// The particle that induces the reaction.
    pub projectile: Projectile,
    /// The particles the name says leave, as `(nuclide, A, Z)`, one entry per
    /// particle: `"(n,2npa)"` gives n, n, H1, He4. The photon of `gamma` is
    /// not counted.
    pub emitted: Vec<(&'static str, i64, i64)>,
}

impl ReactionParticles {
    /// The change in the target's `(Z, A)`: the projectile goes in and the
    /// emitted particles come out.
    pub fn delta(&self) -> (i64, i64) {
        self.emitted
            .iter()
            .fold((self.projectile.z, self.projectile.a), |(z, a), p| {
                (z - p.2, a - p.1)
            })
    }

    /// The light nuclides left in the inventory with how many of each, in the
    /// order the name first gives them: every emitted particle but neutrons.
    pub fn light_nuclides(&self) -> Vec<(&'static str, f64)> {
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        for &(nuclide, _, z) in &self.emitted {
            if z == 0 {
                continue;
            }
            match out.iter_mut().find(|(n, _)| *n == nuclide) {
                Some((_, count)) => *count += 1.0,
                None => out.push((nuclide, 1.0)),
            }
        }
        out
    }
}

/// Read a reaction name as [`ReactionParticles`]. `None` for a name that does
/// not open with a known [`Projectile`], that is not a list of emitted
/// particles (`"(n,total)"`, `"(n,X)"`, the bare `"fission"`) or that names a
/// particle this grammar does not know.
pub fn reaction_particles(name: &str) -> Option<ReactionParticles> {
    let (symbol, body) = name.strip_prefix('(')?.strip_suffix(')')?.split_once(',')?;
    let projectile = *PROJECTILES.iter().find(|p| p.symbol == symbol)?;
    let mut emitted = Vec::new();
    let mut rest = if body == "gamma" { "" } else { body };
    while !rest.is_empty() {
        // "3He" is a particle, not three of something, so it is matched
        // before a leading digit is read as a count.
        if let Some(r) = rest.strip_prefix("3He") {
            emitted.push(("He3", 3, 2));
            rest = r;
            continue;
        }
        let digits = rest.chars().take_while(|c| c.is_ascii_digit()).count();
        let count: usize = if digits == 0 {
            1
        } else {
            rest[..digits].parse().ok()?
        };
        rest = &rest[digits..];
        let particle = match rest.chars().next()? {
            'n' => ("n", 1, 0),
            'p' => ("H1", 1, 1),
            'd' => ("H2", 2, 1),
            't' => ("H3", 3, 1),
            'a' => ("He4", 4, 2),
            _ => return None,
        };
        rest = &rest[1..];
        emitted.extend(std::iter::repeat_n(particle, count));
    }
    Some(ReactionParticles {
        projectile,
        emitted,
    })
}

/// One transmutation reaction: its name and which MTs mean it. What it does to
/// the target is read from the name ([`ReactionInfo::particles`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReactionInfo {
    /// The reaction's name, e.g. `"(n,2n)"`.
    pub name: &'static str,
    /// Every MT that means this reaction, its own first. More than one where
    /// the format numbers the levels separately.
    pub mts: Vec<i32>,
}

impl ReactionInfo {
    /// The reaction's name read as particles. Every name in [`transmutation_reactions`]
    /// reads (`every_reaction_name_reads_as_particles`).
    pub fn particles(&self) -> ReactionParticles {
        reaction_particles(self.name)
            .unwrap_or_else(|| panic!("{} is not a reaction name", self.name))
    }
}

/// Every transmutation reaction a chain can follow, in MT order: each reaction
/// the format names for an incident neutron whose name is a list of emitted
/// particles ([`reaction_particles`]), which leaves out totals, elastic,
/// fission, MT=5 and the gas-production sums. Each takes its own MT and, where
/// the format numbers its levels separately (`(n,p)` as 600 to 649, `(n,2n)`
/// as 875 to 891), every MT of that run. Built once, from the format's tables
/// in [`crate::reaction`], so the chain and the MT names cannot disagree.
pub fn transmutation_reactions() -> &'static [ReactionInfo] {
    use crate::reaction::{NEUTRON_LEVEL_FAMILIES, NEUTRON_REACTION_NAME_BASE};
    static TABLE: std::sync::OnceLock<Vec<ReactionInfo>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        NEUTRON_REACTION_NAME_BASE
            .iter()
            .filter(|(_, name)| reaction_particles(name).is_some())
            .map(|&(mt, name)| {
                let mut mts = vec![mt];
                for &(first, end, particle, _) in &NEUTRON_LEVEL_FAMILIES {
                    if name.strip_prefix("(n,").and_then(|r| r.strip_suffix(')')) == Some(particle)
                    {
                        mts.extend(first..=end);
                    }
                }
                ReactionInfo { name, mts }
            })
            .collect()
    })
}

/// Look a reaction up by name.
pub fn reaction_info(name: &str) -> Option<&'static ReactionInfo> {
    transmutation_reactions().iter().find(|r| r.name == name)
}

/// Makes the branching ratios of a nuclide's decay add up to one, which evaluated ones
/// often miss by a little.
///
/// The difference goes to the largest ratio, which it changes least in proportion: on a
/// ratio of 1e-9 it could be a change of orders of magnitude. Ratios that add up to one
/// within 1e-9 are left as they are.
fn complete_ratios(ratios: &mut [f64]) {
    let missing = 1.0 - ratios.iter().sum::<f64>();
    let largest = ratios.iter_mut().reduce(|a, b| if b > a { b } else { a });
    if let Some(largest) = largest
        && missing.abs() > 1e-9
    {
        *largest += missing;
    }
}

/// A parent's decay paths: each mode's target, its ratio normalised with
/// `complete_ratios`, and the tape's BR and dBR beside it untouched.
fn decay_paths(data: &Decay) -> Vec<DecayPath> {
    let mut ratios: Vec<f64> = data.modes.iter().map(|m| m.branching_ratio.0).collect();
    complete_ratios(&mut ratios);
    data.modes
        .iter()
        .zip(ratios)
        .map(|(mode, ratio)| DecayPath {
            kind: mode.modes.join(","),
            // The daughter the mode leaves, whether or not the library has
            // decay data for it.
            target: mode.daughter(),
            branching_ratio: ratio,
            branching_ratio_uncertainty: mode.branching_ratio.1,
            evaluated_branching_ratio: mode.branching_ratio.0,
        })
        .collect()
}

/// One decay path out of a nuclide.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecayPath {
    /// The chain of modes, joined with commas as the chain format writes it.
    pub kind: String,
    /// The nuclide left behind. `None` where the product is a bare neutron.
    ///
    /// This is [`crate::decay::DecayMode::daughter`], whether or not the
    /// library has decay data for it. On spontaneous fission it is the
    /// parent's own Z and A rather than a product; yani's reader is where that
    /// target is dropped. The ratio is kept as evaluated.
    pub target: Option<String>,
    pub branching_ratio: f64,
    /// The evaluation's dBR on `branching_ratio`, exactly as MT=457 writes it.
    ///
    /// A 0.0 is kept as 0.0. It is how the format says "not stated", and it
    /// is stored rather than turned into something else so the chain carries
    /// the tape and not an interpretation of it; a consumer must read it as
    /// not stated, never as a ratio known to be exact.
    ///
    /// It is the tape's dBR on the tape's BR. `complete_ratios`
    /// leaves it as evaluated, but where the parent's ratios do not sum to one
    /// it moves the residual into `branching_ratio` on the parent's largest
    /// mode, so on that one row the two no longer come from the same number.
    /// `evaluated_branching_ratio` is the number it does come from.
    pub branching_ratio_uncertainty: f64,
    /// The tape's BR, before `complete_ratios`.
    ///
    /// Equal to `branching_ratio` except on the largest mode of a parent whose
    /// evaluated ratios do not sum to one within 1e-9. JEFF-4.0's Ir169 gives
    /// a single alpha mode of 0.45 +- 0.15, so its `branching_ratio` is 1.0
    /// and this is 0.45. Stored so the chain keeps the tape's value; how a
    /// parent whose ratios miss unity should be treated is not decided here.
    pub evaluated_branching_ratio: f64,
}

/// One neutron-induced path out of a nuclide.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ReactionPath {
    /// The reaction's name, or `"fission"`.
    pub kind: String,
    /// The nuclide left behind. `None` for fission, which has no single one.
    pub target: Option<String>,
    /// Q value in eV.
    pub q_value: f64,
    pub branching_ratio: f64,
}

/// The yield of each product of a fission, by name.
pub type FissionYields = BTreeMap<String, f64>;

/// One nuclide's place in a chain.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Nuclide {
    /// GNDS name, e.g. `"Am242_m1"`.
    pub name: String,
    /// Half-life in seconds. `None` for a stable nuclide.
    pub half_life: Option<f64>,
    /// The evaluation's standard deviation on the half-life, in seconds,
    /// exactly as MT=457 writes it. `None` where there is no half-life.
    ///
    /// A 0.0 is kept as 0.0. It is how the format says "not stated" (292 of
    /// the 3561 half-lives in ENDF/B-VIII.1), and a consumer must read it
    /// that way: an unstated uncertainty is not one measured to be
    /// negligible, and reporting the first as the second is confidence the
    /// evaluation never claimed.
    pub half_life_uncertainty: Option<f64>,
    /// Average energy per decay in eV.
    pub decay_energy: f64,
    /// The evaluation's standard deviation on `decay_energy`, in eV.
    ///
    /// Quadrature over the three recoverable-heat components, which is what
    /// MT=457 supports: it publishes a sigma per component and no covariance
    /// between them. `None` where there is no half-life, or where the tape
    /// gives none of the three components. A 0.0 is the quadrature of
    /// components whose sigmas the tape writes as 0.0, the format's "not
    /// stated", and is to be read the same way.
    pub decay_energy_uncertainty: Option<f64>,
    /// `decay_energy` split into its three recoverable-heat components, in
    /// [`Decay::average_energies`] order: light particles (beta
    /// and conversion or Auger electrons), electromagnetic (gammas and x-rays)
    /// and heavy particles (alphas, protons, neutrons, fragments). Each is
    /// `(energy [eV], sigma [eV])` exactly as the tape writes it, so a sigma
    /// of 0.0 is the format's "not stated" and is kept as 0.0. `None` for a
    /// component the evaluation did not give, which is not the same as one it
    /// gave as zero.
    ///
    /// The components have different uncertainties and different consumers:
    /// a decay heat split into its parts, or a gamma-only heat for shielding,
    /// cannot be recovered from the total.
    pub decay_energy_components: [Option<(f64, f64)>; 3],
    /// Where `decay_energy` came from: [`DECAY_ENERGY_EVALUATED`] for an
    /// evaluated decay scheme, [`DECAY_ENERGY_PLACEHOLDER`] for the Q/3
    /// stand-in some libraries write for nuclides nobody has evaluated (see
    /// [`Decay::placeholder_mean_energies`]), or `filled:<library>`
    /// after [`Chain::fill_placeholder_decay_energies`] replaced a placeholder
    /// from another library. `None` for a stable nuclide, which has no decay
    /// energy to source.
    pub decay_energy_source: Option<String>,
    pub decay_modes: Vec<DecayPath>,
    pub reactions: Vec<ReactionPath>,
    /// The fission yields at each energy of the neutron in eV, in the order of the
    /// evaluation. Empty when the nuclide does not fission, or when the library has no
    /// yields for it: they are never another nuclide's.
    pub yields: Vec<(f64, FissionYields)>,
    /// The yield evaluation `yields` is derived from, exactly as the tape
    /// gives it: the independent (MT=454) and cumulative (MT=459) yields with
    /// their DY, every product under its own name and in tape order.
    ///
    /// Kept beside `yields` rather than folded into it because the
    /// derivation is not reversible: it sums the products the tape lists more
    /// than once under one name, and the DY of such a sum is not stated
    /// anywhere, since it would need the correlation between its parts, which
    /// no evaluation publishes. `None` where there are no yields.
    pub yield_evaluation: Option<FissionProductYields>,
    /// Whether the decay evaluations the chain was built from have a record
    /// for this nuclide. A nuclide that is only a neutron target, or only a
    /// product, has none, and nothing about its decay is known: it is not
    /// stable for that, and a reader must not take it as stable.
    pub decay_evaluated: bool,
    /// The excitation energy of this nuclide's state in eV, 0.0 for a ground
    /// state: its decay record's MF=1 MT=451 ELIS, or failing that its
    /// isomeric transition's Q above the state the transition lands on (see
    /// [`crate::radionuclide_production::isomer_table_from_materials`]). What
    /// a neutron evaluation's product levels are matched against to name their
    /// isomers. `None` without a decay record, or for an isomer whose energy
    /// its record does not give.
    pub excitation_energy: Option<f64>,
    /// The nuclear level index its decay record gives the state (LIS), which
    /// the matching falls back to. `None` without a decay record.
    pub level_index: Option<i64>,
}

impl Nuclide {
    pub fn new(name: &str) -> Nuclide {
        Nuclide {
            name: name.to_string(),
            ..Default::default()
        }
    }

    /// Sets all that the decay evaluation of the nuclide says. `state` is what is known of
    /// its isomeric state.
    fn set_decay(&mut self, data: &Decay, state: Option<&Isomer>) {
        self.decay_evaluated = true;
        self.excitation_energy = state.and_then(|s| s.e_iso);
        self.level_index = state.map(|s| s.lis);
        // The uncertainties are kept as the evaluation writes them. Its zeros mean "not
        // stated", which is for the reader of the chain to know.
        let half_life = data.half_life.filter(|(t, _)| *t != 0.0);
        let half_life = half_life.filter(|_| !data.nuclide.stable);
        self.half_life = half_life.map(|(t, _)| t);
        self.half_life_uncertainty = half_life.map(|(_, sigma)| sigma);
        if half_life.is_none() {
            return;
        }
        self.set_decay_energy(data);
        self.decay_energy_source = Some(
            if data.mean_energy_placeholder {
                DECAY_ENERGY_PLACEHOLDER
            } else {
                DECAY_ENERGY_EVALUATED
            }
            .to_string(),
        );
        self.decay_modes = decay_paths(data);
    }

    /// The mean energy of a decay, its three parts and its uncertainty.
    fn set_decay_energy(&mut self, data: &Decay) {
        let (energy, sigma) = data.decay_energy();
        self.decay_energy = energy;
        self.decay_energy_components = data.average_energies;
        // With none of the parts there is nothing to have an uncertainty.
        let any = data.average_energies.iter().any(Option::is_some);
        self.decay_energy_uncertainty = any.then_some(sigma);
    }

    /// Sets the reactions that the neutron evaluation has, of those in `names`, and
    /// fission. `available` is the Q value of each of its MTs.
    ///
    /// The product is the nuclide the reaction leaves, whether or not a decay library has
    /// it: if one does not, that is for a run that uses both to report.
    fn set_reactions(&mut self, available: &BTreeMap<i32, f64>, names: &[&str]) -> Result<()> {
        let (z, a, _) = zam(&self.name)?;
        let q_of = |mts: &[i32]| mts.iter().find_map(|mt| available.get(mt).copied());
        self.reactions.clear();
        for info in names.iter().filter_map(|name| reaction_info(name)) {
            let Some(q_value) = q_of(&info.mts) else {
                continue;
            };
            let (dz, da) = info.particles().delta();
            let (z, a) = (i64::from(z) + dz, i64::from(a) + da);
            let symbol = usize::try_from(z).ok().and_then(|z| ATOMIC_SYMBOL.get(z));
            let exists = z > 0 && a >= z;
            self.reactions.push(ReactionPath {
                kind: info.name.to_string(),
                target: symbol
                    .filter(|_| exists)
                    .map(|symbol| format!("{symbol}{a}")),
                q_value,
                branching_ratio: 1.0,
            });
        }
        if q_of(&FISSION_MTS).is_some() {
            self.reactions.push(ReactionPath {
                kind: "fission".to_string(),
                target: None,
                q_value: q_of(&[18]).unwrap_or(0.0),
                branching_ratio: 1.0,
            });
        }
        Ok(())
    }

    /// Splits a reaction between products, given the fraction that makes each. Its rows go
    /// after those of the other reactions.
    pub fn split_reaction(&mut self, kind: &str, products: &BTreeMap<String, f64>) {
        let whole = self.reactions.iter().find(|r| r.kind == kind);
        let q_value = whole.map_or(0.0, |r| r.q_value);
        self.reactions.retain(|r| r.kind != kind);
        let parts = products.iter().map(|(product, &fraction)| ReactionPath {
            kind: kind.to_string(),
            target: Some(product.clone()),
            q_value,
            branching_ratio: fraction,
        });
        self.reactions.extend(parts);
    }

    /// Sets the yields of its fission. A product that the evaluation lists more than once
    /// has the sum. Yields that are not at an energy, those of spontaneous fission, are at
    /// zero.
    fn set_yields(&mut self, evaluation: FissionProductYields) {
        let energies = match &evaluation.energies[..] {
            [] => &[0.0],
            energies => energies,
        };
        self.yields = (energies.iter().copied())
            .zip(&evaluation.independent)
            .map(|(energy, products)| {
                let mut yields = FissionYields::new();
                for product in products {
                    *yields.entry(product.name.clone()).or_default() += product.yield_.0;
                }
                (energy, yields)
            })
            .collect();
        self.yield_evaluation = Some(evaluation);
    }
}

/// Every channel's Q value, by target nuclide name and then by MT.
///
/// This is the whole of what [`Chain::from_endf`] takes from the neutron
/// sublibrary, which is why it takes this rather than the evaluations
/// themselves: filled one file at a time, a caller never holds more than one
/// [`Material`]. Holding them all is what made a TENDL chain build peak at
/// 39 GB and get killed on a 45 GB machine, all of it to harvest the few
/// hundred KB of scalars in here.
pub type QValues = BTreeMap<String, BTreeMap<i32, f64>>;

/// Record one neutron evaluation's channel Q values into `into`.
///
/// QI is the Q of the channel actually populated; QM, the mass-difference Q,
/// is not the same thing and a few evaluations give it with the opposite sign.
///
/// An evaluation with no MF=1 MT=451 header cannot be named, so it contributes
/// nothing rather than failing, which is how the rest of the chain builder
/// treats it too.
///
/// An inelastic level that breaks up (MT=51-91 with an `LR` flag) is the
/// reaction its flag names: Li7's tritium comes only from MT=52-82 with LR=33,
/// and there is no MT=33 section. Each such reaction the evaluation gives no
/// section of its own is recorded under the MT its flag names, with the QM of
/// its lowest level, which is the Q of the break-up (QI is the level's).
pub fn collect_q_values(material: &Material, into: &mut QValues) {
    let Some(meta) = material.header() else {
        return;
    };
    let (z, a) = (meta.za / 1000, meta.za % 1000);
    let name = gnds_name(z as u32, a as u32, meta.liso as u32);
    let entry = into.entry(name).or_default();
    for &(mf, mt) in material.section_data.keys() {
        if mf == 3
            && let Some(section) = material.mf3(mt)
        {
            entry.insert(mt, section.qi);
        }
    }
    for (mt, levels) in breakup_levels(material) {
        if let Some(level) = material.mf3(levels[0]) {
            entry.entry(mt).or_insert(level.qm);
        }
    }
}

/// The inelastic levels (MT=51-91) that break up, by the MT their `LR` flag
/// names, in ascending level order. Only flags naming a reaction of
/// [`transmutation_reactions`] are kept: LR=39 and LR=40 (internal conversion, pair
/// production) leave the nucleus as it was.
pub fn breakup_levels(material: &Material) -> BTreeMap<i32, Vec<i32>> {
    let mut out: BTreeMap<i32, Vec<i32>> = BTreeMap::new();
    for mt in 51..=91 {
        let Some(section) = material.mf3(mt) else {
            continue;
        };
        let Ok(lr) = i32::try_from(section.lr) else {
            continue;
        };
        if lr != 0
            && transmutation_reactions()
                .iter()
                .any(|r| r.mts.contains(&lr))
        {
            out.entry(lr).or_default().push(mt);
        }
    }
    out
}

/// The Q values of a neutron set already in memory.
///
/// For a caller that holds the evaluations anyway, such as a test over a
/// handful of fixtures. A caller reading a sublibrary off disk should drive
/// [`collect_q_values`] over the files instead, so its peak is one evaluation
/// rather than all of them.
pub fn q_values(neutron: &[Material]) -> QValues {
    let mut out = QValues::new();
    for material in neutron {
        collect_q_values(material, &mut out);
    }
    out
}

/// The nuclides of a chain by Z, A and isomeric state.
type Nuclides = BTreeMap<(u32, u32, u32), Nuclide>;

/// The nuclide of that name, added if it is not there.
fn named<'a>(nuclides: &'a mut Nuclides, name: &str) -> Result<&'a mut Nuclide> {
    let entry = nuclides.entry(zam(name)?);
    Ok(entry.or_insert_with(|| Nuclide::new(name)))
}

/// A depletion chain: every nuclide, and the paths between them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Chain {
    pub nuclides: Vec<Nuclide>,
}

/// `decay_energy_source` of a nuclide whose average energies were evaluated.
pub const DECAY_ENERGY_EVALUATED: &str = "evaluation";
/// `decay_energy_source` of a nuclide carrying the Q/3 placeholder.
pub const DECAY_ENERGY_PLACEHOLDER: &str = "placeholder";

/// What [`Chain::fill_placeholder_decay_energies`] did, nuclide by nuclide.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecayEnergyFill {
    /// The library the replacements came from.
    pub library: String,
    /// Placeholders replaced: `(nuclide, before, after)` in eV.
    pub replaced: Vec<(String, f64, f64)>,
    /// Placeholders left alone because the other library's record for the
    /// same name has a half-life more than a quarter away from this one's, so
    /// it may describe a different isomer: libraries do not agree on which of
    /// two close-lying isomers is `m1`.
    pub half_life_mismatch: Vec<String>,
    /// Placeholders the other library could not improve on: absent there, or
    /// a placeholder there too.
    pub unfilled: Vec<String>,
}

impl Chain {
    /// Replace placeholder average decay energies with another library's
    /// evaluated ones.
    ///
    /// Only the mean decay energy and its uncertainty move; the half-life and
    /// the decay modes stay as this chain's own library gave them, since the
    /// placeholder records carry evaluated half-lives and the point is to
    /// change as little as possible. A replacement is taken only where the
    /// other library has a real decay scheme for the same nuclide name and a
    /// half-life within 25% of this one's, and each nuclide's
    /// `decay_energy_source` records what happened. `library` names the fill
    /// in that record and in the returned report.
    pub fn fill_placeholder_decay_energies(
        &mut self,
        fill: &[Material],
        library: &str,
    ) -> Result<DecayEnergyFill> {
        let mut other: BTreeMap<String, Decay> = BTreeMap::new();
        for material in fill {
            let data = Decay::from_material(material)?;
            other.insert(data.nuclide.name.clone(), data);
        }

        let mut report = DecayEnergyFill {
            library: library.to_string(),
            ..Default::default()
        };
        for nuclide in &mut self.nuclides {
            if nuclide.decay_energy_source.as_deref() != Some(DECAY_ENERGY_PLACEHOLDER) {
                continue;
            }
            let candidate = other.get(&nuclide.name).filter(|d| {
                !d.nuclide.stable && !d.mean_energy_placeholder && d.decay_energy().0 > 0.0
            });
            let Some(candidate) = candidate else {
                report.unfilled.push(nuclide.name.clone());
                continue;
            };
            let same_state = match (nuclide.half_life, candidate.half_life) {
                (Some(ours), Some((theirs, _))) if ours > 0.0 && theirs > 0.0 => {
                    (theirs / ours - 1.0).abs() <= 0.25
                }
                _ => false,
            };
            if !same_state {
                report.half_life_mismatch.push(nuclide.name.clone());
                continue;
            }
            let before = nuclide.decay_energy;
            nuclide.set_decay_energy(candidate);
            report
                .replaced
                .push((nuclide.name.clone(), before, nuclide.decay_energy));
            nuclide.decay_energy_source = Some(format!("filled:{library}"));
        }
        Ok(report)
    }

    pub fn get(&self, name: &str) -> Option<&Nuclide> {
        self.nuclides.iter().find(|n| n.name == name)
    }

    /// Every nuclide that has an evaluation in any of the three sublibraries, in order of
    /// Z, A and isomeric state, with what each of them says of it.
    ///
    /// Of the neutron sublibrary only the Q values are needed: see [`QValues`]. `reactions`
    /// are the names of the reactions to include, of [`transmutation_reactions`]. Fission
    /// always is.
    pub fn from_endf(
        decay: &[Material],
        fpy: &[Material],
        q_values: &QValues,
        reactions: &[&str],
    ) -> Result<Chain> {
        let mut nuclides = Nuclides::new();
        let isomers = isomer_table_from_materials(decay);
        for material in decay {
            let data = Decay::from_material(material)?;
            let (z, a) = (data.nuclide.atomic_number, data.nuclide.mass_number);
            // The neutron has a decay evaluation too.
            if z == 0 {
                continue;
            }
            let state = isomers.get(&(z, a));
            let state = state.and_then(|states| states.get(&data.nuclide.isomeric_state));
            let name = &data.nuclide.name;
            let nuclide = named(&mut nuclides, name)?;
            // A second evaluation of a nuclide replaces the first.
            *nuclide = Nuclide::new(name);
            nuclide.set_decay(&data, state);
        }
        for material in fpy.iter().filter(|material| material.header().is_some()) {
            let evaluation = FissionProductYields::from_material(material)?;
            named(&mut nuclides, &evaluation.nuclide.name)?.set_yields(evaluation);
        }
        for (name, available) in q_values {
            // The product of a reaction on an element, A = 0, is not one nuclide.
            if zam(name).is_ok_and(|(z, a, _)| z > 0 && a > 0) {
                named(&mut nuclides, name)?.set_reactions(available, reactions)?;
            }
        }
        Ok(Chain {
            nuclides: nuclides.into_values().collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BREAKUP: &[u8] = include_bytes!("../fixtures/synthetic-breakup.endf.xz");

    /// Li7(n,n't)alpha is given only as levels with LR=33, so the chain has its
    /// (n,nt) through the Q values, with the break-up's QM, and the LR=39
    /// level makes nothing.
    #[test]
    fn break_up_levels_are_the_reaction_their_flag_names() {
        let m = Material::from_str(&crate::testdata::text(BREAKUP)).unwrap();
        assert_eq!(breakup_levels(&m), BTreeMap::from([(33, vec![52, 53])]));
        let q = q_values(&[m]);
        assert_eq!(q["Li7"][&33], -2467000.0);
        assert!(!q["Li7"].contains_key(&39));

        let chain = Chain::from_endf(&[], &[], &q, &["(n,nt)", "(n,gamma)"]).unwrap();
        let li7 = chain.get("Li7").unwrap();
        let nt = li7.reactions.iter().find(|r| r.kind == "(n,nt)").unwrap();
        assert_eq!(nt.target.as_deref(), Some("He4"));
        assert_eq!(nt.q_value, -2467000.0);
        let nt = reaction_info("(n,nt)").unwrap().particles();
        assert_eq!(nt.light_nuclides(), [("H3", 1.0)]);
    }

    #[test]
    fn the_reaction_table_matches_the_format() {
        // A few entries, spot-checked against what the reaction does.
        let two_n = reaction_info("(n,2n)").unwrap();
        assert_eq!(two_n.particles().delta(), (0, -1));
        // The level reactions all mean the same transmutation.
        assert!(two_n.mts.contains(&16));
        assert!(two_n.mts.contains(&891));

        let capture = reaction_info("(n,gamma)").unwrap().particles();
        assert_eq!(capture.delta(), (0, 1));
        assert!(capture.light_nuclides().is_empty());

        let alpha = reaction_info("(n,a)").unwrap().particles();
        assert_eq!(alpha.delta(), (-2, -3));
        assert_eq!(alpha.light_nuclides(), [("He4", 1.0)]);

        let two_p = reaction_info("(n,2npa)").unwrap().particles();
        assert_eq!(two_p.delta(), (-3, -6));
        assert_eq!(two_p.light_nuclides(), [("H1", 1.0), ("He4", 1.0)]);
        assert_eq!(
            reaction_info("(n,n3p)")
                .unwrap()
                .particles()
                .light_nuclides(),
            [("H1", 3.0)]
        );
        assert_eq!(
            reaction_info("(n,3Hea)")
                .unwrap()
                .particles()
                .light_nuclides(),
            [("He3", 1.0), ("He4", 1.0)]
        );

        assert!(reaction_info("(n,nonsense)").is_none());
    }

    #[test]
    fn every_reaction_name_reads_as_particles() {
        // `ReactionInfo::particles` panics on a name that does not read, so
        // every entry has to, and every one is neutron induced and conserves
        // charge and mass: target + projectile = product + emitted.
        for rx in transmutation_reactions() {
            let parts = rx.particles();
            assert_eq!(parts.projectile, NEUTRON, "{}", rx.name);
            let (dz, da) = parts.delta();
            let (z, a) = parts
                .emitted
                .iter()
                .fold((dz, da), |(z, a), p| (z + p.2, a + p.1));
            assert_eq!((z, a), (NEUTRON.z, NEUTRON.a), "{}", rx.name);
        }
    }

    #[test]
    fn the_anything_kind_is_the_neutrons() {
        assert_eq!(ANYTHING, format!("({},X)", NEUTRON.symbol));
    }

    #[test]
    fn names_that_are_not_particle_lists_do_not_read() {
        for name in [
            "fission",
            "(n,fission)",
            "(n,X)",
            "(n,total)",
            "(p,n)",
            "(n,2n",
            "",
        ] {
            assert!(reaction_particles(name).is_none(), "{name}");
        }
    }

    #[test]
    fn what_ratios_miss_of_one_goes_to_the_largest() {
        let complete = |ratios: &[f64]| {
            let mut ratios = ratios.to_vec();
            complete_ratios(&mut ratios);
            ratios
        };
        let [largest, a, b] = complete(&[0.7, 0.2, 0.05])[..] else {
            panic!("three ratios stay three");
        };
        assert_eq!((a, b), (0.2, 0.05));
        assert!((largest - 0.75).abs() < 1e-15, "{largest}");
        assert_eq!(complete(&[1e-9, 1.25])[0], 1e-9);
        assert_eq!(
            complete(&[0.4, 0.4]),
            [1.0 - 0.8 + 0.4, 0.4],
            "the first of two"
        );
        for right in [&[0.25, 0.75][..], &[0.5, 0.5 + 1e-10], &[]] {
            assert_eq!(complete(right), right);
        }
    }

    /// A nuclide with a capture and a fission, by its Q values.
    fn uranium() -> Nuclide {
        let mut nuclide = Nuclide::new("U235");
        let q_values = BTreeMap::from([(18, 1.9e8), (102, 6.5e6), (875, -5.3e6)]);
        let names = ["(n,2n)", "(n,gamma)", "(n,p)"];
        nuclide.set_reactions(&q_values, &names).unwrap();
        nuclide
    }

    fn rows(nuclide: &Nuclide) -> Vec<(&str, Option<&str>, f64, f64)> {
        (nuclide.reactions.iter())
            .map(|r| {
                let target = r.target.as_deref();
                (r.kind.as_str(), target, r.q_value, r.branching_ratio)
            })
            .collect()
    }

    #[test]
    fn a_nuclide_has_the_reactions_its_evaluation_does() {
        // (n,2n) is there by one of its levels, and (n,p) not at all.
        let expected = [
            ("(n,2n)", Some("U234"), -5.3e6, 1.0),
            ("(n,gamma)", Some("U236"), 6.5e6, 1.0),
            ("fission", None, 1.9e8, 1.0),
        ];
        assert_eq!(rows(&uranium()), expected);
    }

    #[test]
    fn a_reaction_that_leaves_no_nuclide_has_no_target() {
        let mut nuclide = Nuclide::new("H1");
        let q_values = BTreeMap::from([(102, 2.2e6), (103, 0.0)]);
        let names = ["(n,gamma)", "(n,p)"];
        nuclide.set_reactions(&q_values, &names).unwrap();
        let expected = [
            ("(n,gamma)", Some("H2"), 2.2e6, 1.0),
            ("(n,p)", None, 0.0, 1.0),
        ];
        assert_eq!(rows(&nuclide), expected);
    }

    #[test]
    fn a_split_reaction_keeps_its_q_value() {
        let mut nuclide = uranium();
        let products = [("U236", 0.75), ("U236_m1", 0.25)];
        let products = products.map(|(name, fraction)| (name.to_string(), fraction));
        nuclide.split_reaction("(n,gamma)", &BTreeMap::from(products));
        let expected = [
            ("(n,2n)", Some("U234"), -5.3e6, 1.0),
            ("fission", None, 1.9e8, 1.0),
            ("(n,gamma)", Some("U236"), 6.5e6, 0.75),
            ("(n,gamma)", Some("U236_m1"), 6.5e6, 0.25),
        ];
        assert_eq!(rows(&nuclide), expected);
    }

    #[test]
    fn yields_are_in_order_of_energy_and_add_up_by_name() {
        use crate::decay::ProductYield;
        let product = |name: &str, yield_: f64| ProductYield {
            name: name.to_string(),
            yield_: (yield_, 0.0),
        };
        let mut nuclide = Nuclide::new("U235");
        nuclide.set_yields(FissionProductYields {
            energies: vec![0.0253, 5e5, 1.4e7],
            independent: vec![
                vec![
                    product("Xe135", 0.5),
                    product("I135", 0.125),
                    product("Xe135", 0.25),
                ],
                vec![product("Xe135", 1.0)],
                vec![],
            ],
            ..Default::default()
        });
        let energies: Vec<f64> = nuclide.yields.iter().map(|(energy, _)| *energy).collect();
        assert_eq!(energies, [0.0253, 5e5, 1.4e7]);
        let first = [("I135", 0.125), ("Xe135", 0.75)];
        let first = first.map(|(name, fraction)| (name.to_string(), fraction));
        assert_eq!(nuclide.yields[0].1, BTreeMap::from(first));

        // Spontaneous fission, which has no energy.
        nuclide.set_yields(FissionProductYields {
            independent: vec![vec![product("Xe135", 0.5)]],
            ..Default::default()
        });
        assert_eq!(nuclide.yields.len(), 1);
        assert_eq!(nuclide.yields[0].0, 0.0);
    }

    #[test]
    fn a_renormalised_ratio_keeps_the_tapes_dbr() {
        // JEFF-4.0's Er152 as evaluated: 0.1 +- 0.04 and 0.91 +- 0.04, which
        // sum to 1.01. The ratio moves, the sigma must not.
        let mode = |modes: Vec<&'static str>, ratio| crate::decay::DecayMode {
            parent: "Er152".to_string(),
            modes,
            branching_ratio: ratio,
            ..Default::default()
        };
        let data = Decay {
            modes: vec![
                mode(vec!["ec/beta+"], (0.1, 0.04)),
                mode(vec!["alpha"], (0.91, 0.04)),
            ],
            ..Default::default()
        };
        let paths = decay_paths(&data);
        let ratios: Vec<f64> = paths.iter().map(|p| p.branching_ratio).collect();
        assert_eq!(ratios[0], 0.1, "the smaller branch is as evaluated");
        assert!((ratios[1] - 0.9).abs() < 1e-12, "the residual is on alpha");
        let sigmas: Vec<f64> = paths
            .iter()
            .map(|p| p.branching_ratio_uncertainty)
            .collect();
        assert_eq!(sigmas, [0.04, 0.04]);
        let evaluated: Vec<f64> = paths.iter().map(|p| p.evaluated_branching_ratio).collect();
        assert_eq!(evaluated, [0.1, 0.91], "the tape's BR is kept beside it");
        assert_eq!(paths[0].kind, "ec/beta+");
        assert_eq!(paths[1].kind, "alpha");
    }

    #[test]
    fn a_lone_mode_short_of_unity_keeps_the_tapes_ratio() {
        // JEFF-4.0's Ir169: one alpha mode of 0.45 +- 0.15, nothing else. The
        // normalised ratio is 1.0; the tape's 0.45 is what the sigma is on.
        let data = Decay {
            modes: vec![crate::decay::DecayMode {
                parent: "Ir169".to_string(),
                modes: vec!["alpha"],
                branching_ratio: (0.45, 0.15),
                ..Default::default()
            }],
            ..Default::default()
        };
        let paths = decay_paths(&data);
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].branching_ratio, 1.0);
        assert_eq!(paths[0].evaluated_branching_ratio, 0.45);
        assert_eq!(paths[0].branching_ratio_uncertainty, 0.15);
    }
}
