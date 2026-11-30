/// Transmutation stepper trait and implementations.
///
/// Steppers solve the Bateman equations for one timestep given
/// material composition, chain data, and reaction rates.
use std::collections::{HashMap, HashSet, VecDeque};
use std::error::Error;

use yamc_materials::material::Material;
use yani::matrix::{decay_particle_products, light_particle_products};
use yani::{
    build_matrix_triplets, cram48_sparse, ChainNuclide, ChainParts, FissionYieldWeights,
    ReactionRates,
};

/// The atom density [atoms/barn-cm] below which a solved nuclide is dropped.
///
/// One atom per cubic metre, near enough. This is the solver's own definition
/// of "populated", so it is also what a bound on which nuclides are populated
/// (`yani::populated_nuclides`) is tested against, rather than a second
/// threshold that could disagree with this one.
pub const DENSITY_FLOOR: f64 = 1e-30;

/// Transmutation stepper trait.
///
/// Implementors solve the Bateman equations for a single material
/// over one timestep.
pub trait TransmutationStepper: Send + Sync {
    /// Integrate material composition over one timestep.
    ///
    /// # Arguments
    /// * `material` - Current material composition
    /// * `chain` - Transmutation chain data
    /// * `rates` - Reaction rates (sigma * phi) for this material
    /// * `fy_weights` - Spectrum weights over each fissionable nuclide's
    ///   tabulated fission-yield energies. Required for every
    ///   nuclide with yields and a non-zero fission rate.
    /// * `parts` - Which optional subsections `chain` was built from, so a rate
    ///   needing one that was left out is refused rather than solved without it
    /// * `dt` - Timestep duration \[s\]
    ///
    /// # Returns
    /// New material with updated composition (in sum mode)
    fn step(
        &self,
        material: &Material,
        chain: &HashMap<String, ChainNuclide>,
        rates: &ReactionRates,
        fy_weights: &FissionYieldWeights,
        parts: ChainParts,
        dt: f64,
    ) -> Result<Material, Box<dyn Error>>;
}

/// Simple predictor stepper (1st order, forward Euler).
///
/// Uses beginning-of-step reaction rates for the entire timestep.
/// This is the simplest stepper - accurate for small timesteps
/// or when composition doesn't change significantly.
pub struct ForwardEulerStepper;

impl TransmutationStepper for ForwardEulerStepper {
    fn step(
        &self,
        material: &Material,
        chain: &HashMap<String, ChainNuclide>,
        rates: &ReactionRates,
        fy_weights: &FissionYieldWeights,
        parts: ChainParts,
        dt: f64,
    ) -> Result<Material, Box<dyn Error>> {
        // Get absolute atom densities [atoms/barn-cm]
        let atoms_per_bcm = material.get_atoms_per_barn_cm()?;

        // Collect all nuclides: existing in material + reachable products from chain
        let (names, n0) = collect_nuclides_and_densities_from_hashmap(&atoms_per_bcm, chain, rates);

        if names.is_empty() {
            return Ok(material.clone());
        }

        // Build transmutation matrix as sparse triplets
        let (triplets, mat_n) = build_matrix_triplets(chain, &names, rates, fy_weights, parts)?;

        #[cfg(feature = "debug_transmutation")]
        {
            eprintln!(
                "[DEBUG transmutation] Transmutation matrix ({}x{}, {} nonzeros):",
                mat_n,
                mat_n,
                triplets.len()
            );
            eprintln!("[DEBUG transmutation] Nuclide order: {:?}", names);
            eprintln!("[DEBUG transmutation] Initial densities n0:");
            for (i, name) in names.iter().enumerate() {
                if n0[i] > 0.0 {
                    eprintln!("  [{:3}] {:10} {:.6e}", i, name, n0[i]);
                }
            }
            eprintln!("[DEBUG transmutation] Non-zero matrix entries (A[row,col] = value):");
            for &(row, col, val) in &triplets {
                if val.abs() > 1e-30 {
                    eprintln!(
                        "  A[{},{}] ({} <- {}) = {:.6e}",
                        row, col, names[row], names[col], val
                    );
                }
            }
        }

        // Solve using sparse CRAM48, exact where nothing feeds a nuclide.
        let n_final = solve_exact_where_unfed(&triplets, mat_n, &n0, dt)?;

        #[cfg(feature = "debug_transmutation")]
        {
            eprintln!("[DEBUG transmutation] CRAM48 result (dt={:.6e} s):", dt);
            for (i, name) in names.iter().enumerate() {
                if n_final[i] > DENSITY_FLOOR {
                    eprintln!("  {:10} {:.6e} atoms/b-cm", name, n_final[i]);
                }
            }
        }

        Ok(material_from_densities(&names, &n_final, material))
    }
}

/// One end of a step on the linear rate model: what the burnup matrix at that
/// end of the step is built from.
///
/// The two ends of a transport-coupled step come from two transports, so each
/// carries its own chain (a branching fold depends on the spectrum) and its
/// own fission-yield weights, not only its own rates.
#[derive(Clone, Copy)]
pub struct RateEnd<'a> {
    /// The chain, with the isomeric-branching fold of this end's spectrum.
    pub chain: &'a HashMap<String, ChainNuclide>,
    /// Reaction rates [1/s per atom], per nuclide and reaction.
    pub rates: &'a ReactionRates,
    /// Spectrum weights over each fissionable nuclide's tabulated
    /// fission-yield energies.
    pub fy_weights: &'a FissionYieldWeights,
}

/// The CRAM substeps a step on the linear rate model is solved in.
///
/// Each substep is one exact matrix exponential under the burnup matrix at its
/// midpoint, so the substeps cost CRAM solves and no rate evaluations. Eight
/// is what the integrator study on a tungsten first wall measured: with the
/// predictor-corrector pair at the user's steps it cut the end-of-irradiation
/// activity error three to four times over a single exponential, because a
/// saturated short-lived product follows the rates of the last substep, whose
/// midpoint sits 1/16 of the step from its end.
pub const LINEAR_RATE_SUBSTEPS: usize = 8;

/// The midpoints of the [`LINEAR_RATE_SUBSTEPS`] equal substeps, as fractions
/// of the step.
pub(crate) fn substep_midpoints() -> impl Iterator<Item = f64> {
    (0..LINEAR_RATE_SUBSTEPS).map(|j| (j as f64 + 0.5) / LINEAR_RATE_SUBSTEPS as f64)
}

/// A burnup matrix that varies linearly in time over a step: each entry's
/// value at the start and at the end.
pub(crate) struct LinearMatrix {
    /// `(row, column, start value, end value)`, one per distinct entry.
    entries: Vec<(usize, usize, f64, f64)>,
}

impl LinearMatrix {
    /// The matrix running from `start` to `end`, duplicate entries of either
    /// summed. Entries are sorted by position, and a stable sort keeps the
    /// order duplicates are summed in, so the matrix is the same every run.
    pub(crate) fn new(start: &[(usize, usize, f64)], end: &[(usize, usize, f64)]) -> Self {
        let mut tagged: Vec<(usize, usize, bool, f64)> = start
            .iter()
            .map(|&(r, c, v)| (r, c, false, v))
            .chain(end.iter().map(|&(r, c, v)| (r, c, true, v)))
            .collect();
        tagged.sort_by_key(|&(r, c, _, _)| (r, c));
        let mut entries: Vec<(usize, usize, f64, f64)> = Vec::new();
        for (r, c, at_end, v) in tagged {
            let entry = match entries.last_mut() {
                Some(e) if e.0 == r && e.1 == c => e,
                _ => {
                    entries.push((r, c, 0.0, 0.0));
                    entries.last_mut().expect("just pushed")
                }
            };
            if at_end {
                entry.3 += v;
            } else {
                entry.2 += v;
            }
        }
        LinearMatrix { entries }
    }

    /// The matrix at fraction `f` of the step.
    pub(crate) fn at(&self, f: f64) -> Vec<(usize, usize, f64)> {
        self.entries
            .iter()
            .map(|&(r, c, a, b)| (r, c, (1.0 - f) * a + f * b))
            .collect()
    }
}

/// Every chain nuclide reachable over the step from `seeds` under either end's
/// rates, sorted: followed to a fixed point, since a product one end reaches
/// can react only at the other.
pub(crate) fn reachable_either<'a>(
    seeds: impl IntoIterator<Item = &'a str>,
    start: RateEnd<'_>,
    end: RateEnd<'_>,
) -> Vec<String> {
    let mut names = reachable(seeds, start.chain, start.rates);
    loop {
        let grown = reachable(
            reachable(names.iter().map(String::as_str), end.chain, end.rates)
                .iter()
                .map(String::as_str),
            start.chain,
            start.rates,
        );
        if grown.len() == names.len() {
            return names;
        }
        names = grown;
    }
}

/// `n0` of `names` after `dt` under `rates` held constant: one CRAM solve.
pub(crate) fn solve_constant(
    names: &[String],
    n0: &[f64],
    rates: RateEnd<'_>,
    parts: ChainParts,
    dt: f64,
) -> Result<Vec<f64>, String> {
    let (triplets, n) =
        build_matrix_triplets(rates.chain, names, rates.rates, rates.fy_weights, parts)?;
    solve_exact_where_unfed(&triplets, n, n0, dt)
}

/// `n0` of `names` after `dt` with the burnup matrix linear in time from
/// `start`'s to `end`'s: [`LINEAR_RATE_SUBSTEPS`] equal CRAM substeps, each
/// under the matrix at its midpoint.
///
/// Linear in the matrix, not only in the rates: every entry is a rate times a
/// branching or a yield weight, and each end brings its own fold of those, so
/// interpolating the entries is interpolating every partial production rate.
/// The midpoint rule on each substep is second order in the substep and exact
/// for the integral of the rates over it, so a nuclide that nothing feeds
/// still takes its exact closed form.
pub(crate) fn solve_linear(
    names: &[String],
    n0: &[f64],
    start: RateEnd<'_>,
    end: RateEnd<'_>,
    parts: ChainParts,
    dt: f64,
) -> Result<Vec<f64>, String> {
    let (first, n) =
        build_matrix_triplets(start.chain, names, start.rates, start.fy_weights, parts)?;
    let (last, _) = build_matrix_triplets(end.chain, names, end.rates, end.fy_weights, parts)?;
    let matrix = LinearMatrix::new(&first, &last);
    let h = dt / LINEAR_RATE_SUBSTEPS as f64;
    let mut values = n0.to_vec();
    for f in substep_midpoints() {
        values = solve_exact_where_unfed(&matrix.at(f), n, &values, h)?;
    }
    Ok(values)
}

/// Step `material` over `dt` with the burnup matrix linear in time from
/// `start`'s to `end`'s (see [`LINEAR_RATE_SUBSTEPS`]).
///
/// This is the corrector of a transport-coupled step: `start` from the
/// transport at the composition the step starts from, `end` from the
/// transport at the composition a constant-rate solve predicted for its end.
/// With the two ends equal it is the constant-rate solve, to rounding.
///
/// # Returns
/// A new material with the updated composition, in sum mode.
pub fn step_linear_rates(
    material: &Material,
    start: RateEnd<'_>,
    end: RateEnd<'_>,
    parts: ChainParts,
    dt: f64,
) -> Result<Material, Box<dyn Error>> {
    let atoms = material.get_atoms_per_barn_cm()?;
    let names = reachable_either(
        atoms
            .iter()
            .filter(|&(_, &d)| d > 0.0)
            .map(|(name, _)| name.as_str()),
        start,
        end,
    );
    if names.is_empty() {
        return Ok(material.clone());
    }
    let n0: Vec<f64> = names
        .iter()
        .map(|name| atoms.get(name).copied().unwrap_or(0.0))
        .collect();
    let values = solve_linear(&names, &n0, start, end, parts, dt)?;
    Ok(material_from_densities(&names, &values, material))
}

/// One CRAM48 solve of `n0` over `dt` under the matrix `triplets` (order
/// `n`), with the closed form in place of the solver's answer wherever nothing
/// feeds a nuclide.
///
/// Where an exact answer exists, use it instead of the solver's. A
/// nuclide that nothing feeds over this step obeys `n(dt) = n0 *
/// exp(A_ii dt)` and nothing else, where `A_ii` is its own diagonal, so
/// its row needs no linear solve at all, and the closed form is exact
/// where the solver only approximates it.
///
/// A wrong density there is invisible in an inventory and loud in the outputs
/// that weight by a decay constant, which spans ten orders of magnitude
/// across the chain: cooled reactor graphite reported two thirds of its
/// decay heat from B12, a 20.2 ms emitter, on a density the solver had
/// invented after a cooldown that should have reduced it by exp(-2.96e6).
///
/// Being fed has to be traced, not just read off the matrix row: a
/// parent that starts at zero and grows during the step feeds its
/// daughter perfectly well. And being short-lived is not the test, which
/// is the trap this went through twice. Over a year-long pulse every
/// nuclide with a sub-hour half-life has a vanishing carry-over, and the
/// ones held in equilibrium by their own production are real
/// inventories; a stable nuclide at 1e-25 that nothing feeds is a real
/// inventory too, and comes through this untouched because its analytic
/// answer is its own starting density.
///
/// The daughter of an unfed nuclide is itself fed, so it keeps the
/// solver's value while its parent takes the closed form. Both are the
/// same ODE from the same initial condition and only the row where the
/// closed form is exact gets replaced, so nothing is counted twice.
pub(crate) fn solve_exact_where_unfed(
    triplets: &[(usize, usize, f64)],
    n: usize,
    n0: &[f64],
    dt: f64,
) -> Result<Vec<f64>, String> {
    let solved =
        cram48_sparse(triplets, n, n0, dt).map_err(|e| format!("CRAM48 solver error: {e}"))?;
    let fed = fed_during_step(triplets, n0);
    let loss = total_loss_rate(triplets, n);
    Ok((0..n)
        .map(|i| {
            if fed[i] {
                solved[i]
            } else {
                n0[i] * (loss[i] * dt).exp()
            }
        })
        .collect())
}

/// `template` with the densities `values` of `names` (sum mode), each above
/// [`DENSITY_FLOOR`].
fn material_from_densities(names: &[String], values: &[f64], template: &Material) -> Material {
    let densities: HashMap<String, f64> = names
        .iter()
        .zip(values)
        .filter(|&(_, &v)| v > DENSITY_FLOOR)
        .map(|(name, &v)| (name.clone(), v))
        .collect();
    Material::from_nuclide_densities_without_data(densities, template)
}

/// Each nuclide's diagonal, the total rate at which it leaves: decay plus every
/// reaction channel the flux drives.
///
/// Taken from the matrix rather than from the half-life, because the half-life
/// is only half of it. An unfed nuclide that still burns (a seed with nothing
/// producing it, which is most seeds) would otherwise be handed back its
/// starting density and never deplete.
pub(crate) fn total_loss_rate(triplets: &[(usize, usize, f64)], n: usize) -> Vec<f64> {
    let mut loss = vec![0.0; n];
    for &(row, col, value) in triplets {
        if row == col {
            loss[row] += value;
        }
    }
    loss
}

/// Which nuclides anything can flow into over this step.
///
/// Reachability, not a single matrix row: a parent that starts empty and grows
/// during the step feeds its daughter, so the walk follows the off-diagonal
/// production edges outward from every nuclide that starts with a density.
/// Whatever it does not reach can only decay, and has an analytic answer.
pub(crate) fn fed_during_step(triplets: &[(usize, usize, f64)], n0: &[f64]) -> Vec<bool> {
    let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
    for &(row, col, value) in triplets {
        if row != col && value > 0.0 {
            children.entry(col).or_default().push(row);
        }
    }
    let mut fed = vec![false; n0.len()];
    let mut queue: VecDeque<usize> = n0
        .iter()
        .enumerate()
        .filter(|&(_, &d)| d > 0.0)
        .map(|(i, _)| i)
        .collect();
    while let Some(parent) = queue.pop_front() {
        for &child in children.get(&parent).into_iter().flatten() {
            if !fed[child] {
                fed[child] = true;
                queue.push_back(child);
            }
        }
    }
    fed
}

/// Collect all nuclides relevant for transmutation from a HashMap of densities.
///
/// Performs a BFS from nuclides with non-zero density through the chain,
/// following all decay pathways (always active) and only reaction pathways
/// with non-zero rates. This avoids including unreachable nuclides that
/// would inflate the transmutation matrix.
fn collect_nuclides_and_densities_from_hashmap(
    nuclides: &HashMap<String, f64>,
    chain: &HashMap<String, ChainNuclide>,
    rates: &ReactionRates,
) -> (Vec<String>, Vec<f64>) {
    let names = reachable(
        nuclides
            .iter()
            .filter(|&(_, &density)| density > 0.0)
            .map(|(name, _)| name.as_str()),
        chain,
        rates,
    );
    let n0: Vec<f64> = names
        .iter()
        .map(|name| *nuclides.get(name).unwrap_or(&0.0))
        .collect();
    (names, n0)
}

/// Every chain nuclide reachable from `seeds` over one step, sorted.
///
/// A BFS through the chain following every decay (decays happen regardless
/// of flux) and only the reactions with a non-zero rate, so unreachable
/// nuclides do not inflate the matrix. Seeds not in the chain are skipped.
pub(crate) fn reachable<'a>(
    seeds: impl IntoIterator<Item = &'a str>,
    chain: &HashMap<String, ChainNuclide>,
    rates: &ReactionRates,
) -> Vec<String> {
    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    for name in seeds {
        if chain.contains_key(name) && visited.insert(name.to_string()) {
            queue.push_back(name.to_string());
        }
    }

    while let Some(name) = queue.pop_front() {
        if let Some(nuc) = chain.get(&name) {
            // Always follow decay pathways (decays happen regardless of flux)
            for decay in &nuc.decays {
                if let Some(target) = &decay.target
                    && chain.contains_key(target)
                    && visited.insert(target.clone())
                {
                    queue.push_back(target.clone());
                }
                for (particle, _) in decay_particle_products(&decay.kind) {
                    let p = particle.to_string();
                    if chain.contains_key(&p) && visited.insert(p.clone()) {
                        queue.push_back(p);
                    }
                }
            }

            // Only follow reaction pathways with non-zero rates
            if let Some(rate_map) = rates.get(name.as_str()) {
                for rx in nuc.reactions.iter() {
                    let rate = *rate_map.get(rx.kind.as_str()).unwrap_or(&0.0);
                    if rate > 0.0 {
                        if let Some(target) = &rx.target
                            && chain.contains_key(target)
                            && visited.insert(target.clone())
                        {
                            queue.push_back(target.clone());
                        }
                        for &(particle, _) in light_particle_products(&rx.kind) {
                            let p = particle.to_string();
                            if chain.contains_key(&p) && visited.insert(p.clone()) {
                                queue.push_back(p);
                            }
                        }
                        // Follow fission product nuclides. The union over every
                        // tabulated energy, not just one: which energies the
                        // fold actually weights depends on the spectrum, and a
                        // superset keeps network discovery independent of that
                        // (a product that ends up with zero yield only costs an
                        // empty matrix row).
                        if rx.kind.contains("fission")
                            && let Some(fy_set) = &nuc.fission_yields
                        {
                            for fy in &fy_set.yields {
                                for (product, yield_val) in &fy.products {
                                    if *yield_val > 0.0
                                        && chain.contains_key(&**product)
                                        && visited.insert(product.to_string())
                                    {
                                        queue.push_back(product.to_string());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "debug_transmutation")]
    {
        let total_chain = chain.len();
        let selected = visited.len();
        eprintln!(
            "[DEBUG transmutation] Matrix reduction: {selected}/{total_chain} nuclides selected \
             ({:.1}% reduction)",
            100.0 * (1.0 - selected as f64 / total_chain as f64)
        );
    }

    // Sort for deterministic ordering
    let mut names: Vec<String> = visited.into_iter().collect();
    names.sort();
    names
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use yani::{ChainNuclide, ChainReaction, ReactionRates};

    fn simple_decay_chain() -> HashMap<String, ChainNuclide> {
        let mut chain = HashMap::new();
        // Co60 -> Ni60 (beta- decay, t_1/2 = 5.27 years)
        let half_life = 5.2714 * 365.25 * 24.0 * 3600.0; // seconds
        chain.insert(
            "Co60".to_string(),
            ChainNuclide {
                name: "Co60".to_string(),
                half_life: Some(half_life),
                decay_energy: 0.0,
                reactions: vec![].into(),
                decays: vec![ChainReaction {
                    kind: "beta-".to_string(),
                    target: Some("Ni60".to_string()),
                    branching: 1.0,
                    q_value: None,
                    branching_uncertainty: None,
                    evaluated_branching: None,
                    multiplicity: None,
                }],
                fission_yields: None,
                sources: Default::default(),
                half_life_uncertainty: None,
                decay_energy_uncertainty: None,
                decay_evaluated: true,
                excitation_energy: None,
                level_index: None,
                decay_energy_components: Default::default(),
            },
        );
        chain.insert(
            "Ni60".to_string(),
            ChainNuclide {
                name: "Ni60".to_string(),
                half_life: None,
                decay_energy: 0.0,
                reactions: vec![].into(),
                decays: vec![],
                fission_yields: None,
                sources: Default::default(),
                half_life_uncertainty: None,
                decay_energy_uncertainty: None,
                decay_evaluated: true,
                excitation_energy: None,
                level_index: None,
                decay_energy_components: Default::default(),
            },
        );
        chain
    }

    fn reaction(kind: &str, target: &str) -> ChainReaction {
        ChainReaction {
            kind: kind.to_string(),
            target: Some(target.to_string()),
            branching: 1.0,
            q_value: None,
            branching_uncertainty: None,
            evaluated_branching: None,
            multiplicity: None,
        }
    }

    fn nuclide(
        name: &str,
        half_life: Option<f64>,
        reactions: Vec<ChainReaction>,
        decays: Vec<ChainReaction>,
    ) -> ChainNuclide {
        ChainNuclide {
            name: name.to_string(),
            half_life,
            decay_energy: 0.0,
            reactions: reactions.into(),
            decays,
            fission_yields: None,
            sources: Default::default(),
            half_life_uncertainty: None,
            decay_energy_uncertainty: None,
            decay_evaluated: true,
            excitation_energy: None,
            level_index: None,
            decay_energy_components: Default::default(),
        }
    }

    /// Cr50 captures to Cr51, which decays to a stable V51 with constant
    /// `LAMBDA` (fast, so the matrices at a step's two ends do not commute).
    const LAMBDA: f64 = 1.0;

    fn capture_chain() -> HashMap<String, ChainNuclide> {
        HashMap::from([
            (
                "Cr50".to_string(),
                nuclide("Cr50", None, vec![reaction("(n,gamma)", "Cr51")], vec![]),
            ),
            (
                "Cr51".to_string(),
                nuclide(
                    "Cr51",
                    Some(std::f64::consts::LN_2 / LAMBDA),
                    vec![],
                    vec![reaction("beta-", "V51")],
                ),
            ),
            ("V51".to_string(), nuclide("V51", None, vec![], vec![])),
        ])
    }

    fn capture_rates(rate: f64) -> ReactionRates {
        HashMap::from([(
            "Cr50".to_string(),
            HashMap::from([("(n,gamma)".to_string(), rate)]),
        )])
    }

    fn pure_cr50() -> Material {
        Material::new(
            HashMap::from([("Cr50".to_string(), 1.0)]),
            "atom",
            "sum",
            None,
        )
        .unwrap()
    }

    /// Cr50's capture rate runs linearly from `R0` at t = 0 to `R1` at t = `T`.
    const R0: f64 = 1.0;
    const R1: f64 = 3.0;
    const T: f64 = 1.0;

    fn rate_at(t: f64) -> f64 {
        R0 + (R1 - R0) * t / T
    }

    /// Cr50 and Cr51 at `t` under the linear capture rate, from Cr50 = 1.
    /// Cr50 is `exp(-R(t))` with `R(t)` the integral of the rate, exactly;
    /// Cr51 is `exp(-LAMBDA t)` times the integral over `s` of
    /// `rate(s) exp(-R(s) + LAMBDA s)`, by composite Simpson on 20000
    /// intervals, which is exact to rounding at this smoothness.
    fn exact(t: f64) -> (f64, f64) {
        let integral = |s: f64| R0 * s + 0.5 * (R1 - R0) * s * s / T;
        let integrand = |s: f64| rate_at(s) * (-integral(s) + LAMBDA * s).exp();
        let n = 20_000;
        let h = t / n as f64;
        let mut sum = integrand(0.0) + integrand(t);
        for k in 1..n {
            sum += integrand(k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
        }
        ((-integral(t)).exp(), (-LAMBDA * t).exp() * sum * h / 3.0)
    }

    /// `steps` steps over [0, T], each on the linear rate model between the
    /// exact rates at its ends; Cr50 and Cr51 at T.
    fn linear_steps(steps: usize) -> (f64, f64) {
        let chain = capture_chain();
        let h = T / steps as f64;
        let mut material = pure_cr50();
        let none = HashMap::new();
        for k in 0..steps {
            let (start, end) = (
                capture_rates(rate_at(k as f64 * h)),
                capture_rates(rate_at((k + 1) as f64 * h)),
            );
            material = step_linear_rates(
                &material,
                RateEnd {
                    chain: &chain,
                    rates: &start,
                    fy_weights: &none,
                },
                RateEnd {
                    chain: &chain,
                    rates: &end,
                    fy_weights: &none,
                },
                ChainParts::default(),
                h,
            )
            .unwrap();
        }
        (material.nuclides["Cr50"], material.nuclides["Cr51"])
    }

    /// `steps` steps over [0, T], each holding the rate at its start, as the
    /// predictor does; Cr51 at T.
    fn constant_steps(steps: usize) -> f64 {
        let chain = capture_chain();
        let h = T / steps as f64;
        let mut material = pure_cr50();
        for k in 0..steps {
            material = ForwardEulerStepper
                .step(
                    &material,
                    &chain,
                    &capture_rates(rate_at(k as f64 * h)),
                    &HashMap::new(),
                    ChainParts::default(),
                    h,
                )
                .unwrap();
        }
        material.nuclides["Cr51"]
    }

    /// Under rates linear in time, a nuclide that nothing feeds takes the
    /// exact closed form, since the substep midpoints integrate a linear rate
    /// exactly, and a product of it converges at second order in the step,
    /// where holding the start-of-step rate converges at first. Measured:
    /// 1.4e-3, 3.5e-4, 8.8e-5 and 2.2e-5 over 1, 2, 4 and 8 steps, against
    /// 0.27, 0.067, 0.020 and 0.0073 holding the rates. The capture
    /// rate triples over the step and the product decays on the step's own
    /// time scale, so the matrices at the two ends do not commute.
    #[test]
    fn linear_rates_converge_at_second_order_on_a_two_nuclide_chain() {
        let (a_exact, b_exact) = exact(T);
        let (a, _) = linear_steps(1);
        assert!(
            ((a - a_exact) / a_exact).abs() < 1e-12,
            "the unfed nuclide takes the exact integral: {a:e} against {a_exact:e}"
        );
        let linear: Vec<f64> = [1, 2, 4, 8]
            .iter()
            .map(|&n| (linear_steps(n).1 / b_exact - 1.0).abs())
            .collect();
        let constant: Vec<f64> = [1, 2, 4, 8]
            .iter()
            .map(|&n| (constant_steps(n) / b_exact - 1.0).abs())
            .collect();
        eprintln!("linear rate model errors {linear:?}");
        eprintln!("constant rate errors     {constant:?}");
        for w in linear.windows(2) {
            let order = (w[0] / w[1]).log2();
            assert!(
                (1.8..2.3).contains(&order),
                "the linear rate model converges at second order, got {order:.3} ({linear:?})"
            );
        }
        // Held rates are first order: their convergence slows towards it as
        // the step shrinks, where the linear model's holds at second.
        let last = (constant[2] / constant[3]).log2();
        assert!(
            (0.8..1.6).contains(&last),
            "held rates converge towards first order, got {last:.3} ({constant:?})"
        );
        assert!(
            linear[0] < 1e-2 * constant[0],
            "one step on the linear rate model beats one held step a hundredfold: \
             {} against {}",
            linear[0],
            constant[0]
        );
    }

    /// With the two ends the same, the linear rate model is the constant-rate
    /// solve to the solver's precision: eight exponentials of the same matrix
    /// are one.
    #[test]
    fn equal_ends_are_the_constant_rate_solve() {
        let chain = capture_chain();
        let rates = capture_rates(2.0);
        let none = HashMap::new();
        let end = RateEnd {
            chain: &chain,
            rates: &rates,
            fy_weights: &none,
        };
        let linear = step_linear_rates(&pure_cr50(), end, end, ChainParts::default(), 0.7).unwrap();
        let constant = ForwardEulerStepper
            .step(
                &pure_cr50(),
                &chain,
                &rates,
                &none,
                ChainParts::default(),
                0.7,
            )
            .unwrap();
        for (name, value) in &constant.nuclides {
            let other = linear.nuclides[name];
            assert!(
                ((other - value) / value).abs() < 1e-12,
                "{name}: {other:e} against {value:e}"
            );
        }
    }

    /// A product only the end-of-step rates react is still in the network,
    /// and a matrix entry either end has twice sums.
    #[test]
    fn the_network_and_matrix_cover_both_ends() {
        let mut chain = capture_chain();
        chain.insert(
            "V51".to_string(),
            nuclide("V51", None, vec![reaction("(n,gamma)", "V52")], vec![]),
        );
        chain.insert("V52".to_string(), nuclide("V52", None, vec![], vec![]));
        let start = capture_rates(1.0);
        let mut end = capture_rates(1.0);
        end.insert(
            "V51".to_string(),
            HashMap::from([("(n,gamma)".to_string(), 0.5)]),
        );
        let none = HashMap::new();
        let names = reachable_either(
            ["Cr50"],
            RateEnd {
                chain: &chain,
                rates: &start,
                fy_weights: &none,
            },
            RateEnd {
                chain: &chain,
                rates: &end,
                fy_weights: &none,
            },
        );
        assert_eq!(names, ["Cr50", "Cr51", "V51", "V52"]);

        let matrix = LinearMatrix::new(&[(0, 0, 1.0), (1, 0, 2.0), (0, 0, 0.5)], &[(1, 0, 4.0)]);
        assert_eq!(matrix.at(0.0), [(0, 0, 1.5), (1, 0, 2.0)]);
        assert_eq!(matrix.at(0.5), [(0, 0, 0.75), (1, 0, 3.0)]);
        assert_eq!(matrix.at(1.0), [(0, 0, 0.0), (1, 0, 4.0)]);
    }

    #[test]
    fn test_predictor_decay_only() {
        let chain = simple_decay_chain();
        let half_life = 5.2714 * 365.25 * 24.0 * 3600.0;

        // Create material with Co60
        let material = Material::new(
            HashMap::from([("Co60".to_string(), 1.0e-3)]), // atoms/barn-cm
            "atom",
            "sum",
            None,
        )
        .unwrap();

        let stepper = ForwardEulerStepper;
        let rates: ReactionRates = HashMap::new(); // No reactions, decay only

        // Transmute for one half-life
        let result = stepper
            .step(
                &material,
                &chain,
                &rates,
                &HashMap::new(),
                ChainParts::default(),
                half_life,
            )
            .unwrap();

        // Co60 should be ~50% of initial
        let co60_final = *result.nuclides.get("Co60").unwrap_or(&0.0);
        let expected = 0.5 * 1.0e-3;
        let rel_error = (co60_final - expected).abs() / expected;
        assert!(
            rel_error < 1e-6,
            "Co60 relative error {rel_error} too large"
        );

        // Ni60 should be ~50% of initial Co60 (mass conservation)
        let ni60_final = *result.nuclides.get("Ni60").unwrap_or(&0.0);
        let expected_ni60 = 1.0e-3 - co60_final;
        let rel_error_ni = (ni60_final - expected_ni60).abs() / expected_ni60;
        assert!(
            rel_error_ni < 1e-6,
            "Ni60 relative error {rel_error_ni} too large"
        );
    }

    #[test]
    fn test_predictor_with_reaction() {
        let mut chain = HashMap::new();
        // Cr50 + n -> Cr51 (n,gamma)
        chain.insert(
            "Cr50".to_string(),
            ChainNuclide {
                name: "Cr50".to_string(),
                half_life: None, // stable
                decay_energy: 0.0,
                reactions: vec![ChainReaction {
                    kind: "(n,gamma)".to_string(),
                    target: Some("Cr51".to_string()),
                    branching: 1.0,
                    q_value: None,
                    branching_uncertainty: None,
                    evaluated_branching: None,
                    multiplicity: None,
                }]
                .into(),
                decays: vec![],
                fission_yields: None,
                sources: Default::default(),
                half_life_uncertainty: None,
                decay_energy_uncertainty: None,
                decay_evaluated: true,
                excitation_energy: None,
                level_index: None,
                decay_energy_components: Default::default(),
            },
        );
        chain.insert(
            "Cr51".to_string(),
            ChainNuclide {
                name: "Cr51".to_string(),
                half_life: Some(2.3936e6), // ~27.7 days
                decay_energy: 0.0,
                reactions: vec![].into(),
                decays: vec![ChainReaction {
                    kind: "ec/beta+".to_string(),
                    target: Some("V51".to_string()),
                    branching: 1.0,
                    q_value: None,
                    branching_uncertainty: None,
                    evaluated_branching: None,
                    multiplicity: None,
                }],
                fission_yields: None,
                sources: Default::default(),
                half_life_uncertainty: None,
                decay_energy_uncertainty: None,
                decay_evaluated: true,
                excitation_energy: None,
                level_index: None,
                decay_energy_components: Default::default(),
            },
        );
        chain.insert(
            "V51".to_string(),
            ChainNuclide {
                name: "V51".to_string(),
                half_life: None, // stable
                decay_energy: 0.0,
                reactions: vec![].into(),
                decays: vec![],
                fission_yields: None,
                sources: Default::default(),
                half_life_uncertainty: None,
                decay_energy_uncertainty: None,
                decay_evaluated: true,
                excitation_energy: None,
                level_index: None,
                decay_energy_components: Default::default(),
            },
        );

        let material = Material::new(
            HashMap::from([("Cr50".to_string(), 1.0e-3)]),
            "atom",
            "sum",
            None,
        )
        .unwrap();

        let stepper = ForwardEulerStepper;
        let mut rates: ReactionRates = HashMap::new();
        let mut cr50_rates = HashMap::new();
        cr50_rates.insert("(n,gamma)".to_string(), 1.0e-6); // sigma*phi = 1e-6 /s
        rates.insert("Cr50".to_string(), cr50_rates);

        // Transmute for 1 day
        let dt = 86400.0;
        let result = stepper
            .step(
                &material,
                &chain,
                &rates,
                &HashMap::new(),
                ChainParts::default(),
                dt,
            )
            .unwrap();

        // Cr50 should decrease
        let cr50_final = *result.nuclides.get("Cr50").unwrap_or(&0.0);
        assert!(cr50_final < 1.0e-3, "Cr50 should decrease from activation");
        assert!(cr50_final > 0.0, "Cr50 shouldn't be zero after 1 day");

        // Cr51 should be produced
        let cr51_final = *result.nuclides.get("Cr51").unwrap_or(&0.0);
        assert!(cr51_final > 0.0, "Cr51 should be produced");
    }
}
