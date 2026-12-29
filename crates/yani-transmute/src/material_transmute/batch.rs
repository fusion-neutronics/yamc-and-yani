//! Several materials transmuted in one call: what [`transmute_materials`] does
//! once for the network and once per material, one stage after another.

use super::*;
use crate::covariance_fold::{DamageInputs, WholeNuclides};
use crate::damage::ReplicaDamage;
use crate::processing::ProcessingRun;

type BoxError = Box<dyn std::error::Error>;

/// One material's part of a [`transmute_materials`] solve: the material, the
/// spectra its irradiation steps reference, its timeline, and whether its
/// collapse is self-shielded.
pub struct TransmuteCase<'a> {
    /// Loaded with the cross sections it needs, as [`transmute_material`] does.
    pub material: &'a mut Material,
    /// Distinct multigroup spectra this material's steps reference.
    pub spectra: Vec<MultigroupSpectrum>,
    /// The timeline. Every case must share the step durations and which steps
    /// irradiate; the rates and spectra are the case's own.
    pub steps: Vec<TransmuteStep>,
    /// Self-shielding for this material's collapse, `None` for dilute.
    pub shielding: Option<Shielding>,
    /// The atom fraction, or share of a decay quantity, a product must reach
    /// for its cross sections to be loaded and its neutron reactions solved
    /// (see [`crate::screening`]); [`crate::DEFAULT_PRODUCT_THRESHOLD`] unless
    /// the caller has a reason.
    pub product_threshold: f64,
}

/// Transmute several materials over one timeline in one call.
///
/// Each material gets its own spectra and flux magnitudes, which is what a mesh
/// from a transport run needs, and they share the timeline, so the result has
/// one series of times and is keyed by each material's `material_id` exactly as
/// the transport-coupled path's is.
///
/// Work that is a property of the network rather than of one material is done
/// once: the chain is shared, a nuclide's cross sections are decoded once and
/// shared by every material that needs them, and a multigroup collapse is run
/// once for every distinct combination of spectrum, composition, temperature,
/// loaded data and shielding. Materials that repeat a combination, cells of
/// one steel that saw the same spectrum, reuse it, with identical results
/// including the reports. [`TransmutationResults::collapse_reuse`] says how
/// many were shared. The per-material step solves then run in parallel.
///
/// Materials on different timelines (step durations, or which steps
/// irradiate) are solved one timeline at a time and joined in one result,
/// each keeping its own times ([`TransmutationResults::times_of`]); with
/// `processing`, which solves its materials together, the timelines must be
/// one. Errors if two materials share an id, since the result could not tell
/// them apart. A single material with no id answers to 0, as
/// [`transmute_material`] always has.
///
/// `damage` asks for each material's displacement damage, damage energy per
/// atom and NRT dpa (see [`crate::damage`]), in
/// [`TransmutationResults::displacement_damage`]. It is computed after the
/// solve from the states it produced, and MT=444 is loaded only then, so
/// `None` leaves the solve and the data it loads exactly as they were.
///
/// `processing` adds removals, transfers and feeds (see
/// [`crate::processing`]). The materials it links are solved together each
/// step; one it names that is not a case, a storage tank say, is carried
/// unirradiated and reported like the cases. `None` is the independent solve
/// above, unchanged.
#[allow(clippy::too_many_arguments)]
pub fn transmute_materials(
    mut cases: Vec<TransmuteCase<'_>>,
    chain: Arc<HashMap<String, yani::ChainNuclide>>,
    branch: &BranchTable,
    parts: yani::ChainParts,
    uncertainty: Option<&DataUncertainty>,
    damage: Option<&DamageRequest>,
    processing: Option<ProcessingRun<'_>>,
) -> Result<TransmutationResults, Box<dyn std::error::Error>> {
    if cases.is_empty() {
        return Err("no materials to transmute".into());
    }
    let names = Names::new(&cases)?;
    // Materials on different timelines that nothing links are independent
    // solves; the common case, one timeline, goes straight on.
    if processing.is_none()
        && cases
            .iter()
            .skip(1)
            .any(|case| !same_timeline(&cases[0].steps, &case.steps))
    {
        return solve_by_timeline(cases, &names, &chain, branch, parts, uncertainty, damage);
    }
    names.check(&cases)?;
    let linked = Linked::new(
        &cases,
        &names.ids,
        &chain,
        processing.as_ref(),
        uncertainty.is_some(),
    )?;
    let batch = Batch {
        lists: build_lists(&chain, branch)?,
        activation: activation_mts(&chain, branch),
        chain: &chain,
        branch,
        parts,
        uncertainty,
        damage,
        names,
    };
    let screened = batch.screen(&mut cases, &linked.brought)?;
    let collapses = batch.collapse(&cases, &screened)?;
    let data = batch.replica_data(&cases, &screened.initial)?;
    let (outcomes, receiver_states) = match &processing {
        Some(run) => batch.solve_linked(&cases, &screened, &collapses, &linked, run)?,
        None => (
            batch.solve_independent(&cases, &screened, &collapses, &data)?,
            Vec::new(),
        ),
    };
    let mut results = batch.results(&cases);
    if let Some(run) = &processing {
        results.processed = run.processing.material_ids();
    }
    let compositions = batch.collect(
        &mut results,
        &cases,
        &screened.initial,
        screened.screenings,
        &collapses,
        outcomes,
    );
    add_receivers(&mut results, linked.receivers, receiver_states);
    if let Some(request) = damage {
        batch.add_damage(
            &mut results,
            &mut cases,
            &screened.initial,
            &compositions,
            request,
        )?;
    }
    report_uncertainty(&results);
    results.collapse_reuse = Some(crate::results::CollapseReuse {
        performed: collapses.per_spectrum.len(),
        requested: collapses.of_case.iter().map(Vec::len).sum(),
    });
    let files: Vec<std::path::PathBuf> = cases
        .iter()
        .flat_map(|case| case.material.nuclide_data.values())
        .filter_map(|nuclide| nuclide.data_path.as_deref().map(std::path::PathBuf::from))
        .collect();
    results.data_releases = data_releases_read(parts, branch, &files);
    Ok(results)
}

/// Each case's material id, and how an error says which material it is about.
struct Names {
    ids: Vec<u32>,
}

impl Names {
    /// Errors if two materials share an id.
    fn new(cases: &[TransmuteCase<'_>]) -> Result<Self, BoxError> {
        let ids: Vec<u32> = cases
            .iter()
            .map(|case| case.material.get_material_id().unwrap_or(0))
            .collect();
        let mut seen: HashMap<u32, usize> = HashMap::new();
        for (c, &id) in ids.iter().enumerate() {
            if let Some(first) = seen.insert(id, c) {
                return Err(format!(
                    "materials at positions {first} and {c} both have id {id}; the results \
                     are keyed by material id, so give each material a distinct one"
                )
                .into());
            }
        }
        Ok(Self { ids })
    }

    /// Case `c`'s error `e`, naming the material only when there is more than
    /// one to confuse.
    fn error(&self, c: usize, e: impl Into<BoxError>) -> BoxError {
        let e = e.into();
        if self.ids.len() > 1 {
            format!("material {} (position {c}): {e}", self.ids[c]).into()
        } else {
            e
        }
    }

    /// Every case's spectra and steps are valid, and on the first's timeline.
    fn check(&self, cases: &[TransmuteCase<'_>]) -> Result<(), BoxError> {
        for (c, case) in cases.iter().enumerate() {
            validate_case(&case.spectra, &case.steps).map_err(|e| self.error(c, e))?;
        }
        for (c, case) in cases.iter().enumerate().skip(1) {
            check_same_timeline(&cases[0].steps, &case.steps).map_err(|e| self.error(c, e))?;
        }
        Ok(())
    }
}

/// Each timeline's materials solved together, as one batch, and the results
/// joined, each material keeping its own times. Cross sections a timeline
/// loads stay on its materials, so the next timeline finds them in the cache
/// rather than decoding them again.
fn solve_by_timeline(
    cases: Vec<TransmuteCase<'_>>,
    names: &Names,
    chain: &Arc<HashMap<String, ChainNuclide>>,
    branch: &BranchTable,
    parts: yani::ChainParts,
    uncertainty: Option<&DataUncertainty>,
    damage: Option<&DamageRequest>,
) -> Result<TransmutationResults, BoxError> {
    let mut groups: Vec<Vec<(usize, TransmuteCase<'_>)>> = Vec::new();
    for (c, case) in cases.into_iter().enumerate() {
        match groups
            .iter_mut()
            .find(|g| same_timeline(&g[0].1.steps, &case.steps))
        {
            Some(group) => group.push((c, case)),
            None => groups.push(vec![(c, case)]),
        }
    }
    let mut joined: Option<TransmutationResults> = None;
    for members in groups {
        // A batch of one does not name its material.
        let alone = (members.len() == 1).then(|| members[0].0);
        let group = members.into_iter().map(|(_, case)| case).collect();
        let results = transmute_materials(
            group,
            Arc::clone(chain),
            branch,
            parts,
            uncertainty,
            damage,
            None,
        )
        .map_err(|e| match alone {
            Some(c) => names.error(c, e),
            None => e,
        })?;
        match &mut joined {
            Some(all) => all.absorb(results),
            None => joined = Some(results),
        }
    }
    Ok(joined.expect("at least two timelines"))
}

/// What processing adds to a batch.
struct Linked {
    /// The materials it names beyond the cases, in sum mode.
    receivers: Vec<Material>,
    /// Per case, the nuclides it can bring in, whose cross sections the
    /// collapse needs although the composition does not hold them.
    brought: Vec<BTreeSet<String>>,
}

impl Linked {
    fn new(
        cases: &[TransmuteCase<'_>],
        ids: &[u32],
        chain: &HashMap<String, ChainNuclide>,
        processing: Option<&ProcessingRun<'_>>,
        uncertain: bool,
    ) -> Result<Self, BoxError> {
        let Some(run) = processing else {
            return Ok(Self {
                receivers: Vec::new(),
                brought: vec![BTreeSet::new(); cases.len()],
            });
        };
        if uncertain {
            return Err("data_uncertainty is not yet supported together with processing".into());
        }
        let receivers: Vec<Material> = run
            .receivers
            .iter()
            .filter(|m| !m.get_material_id().is_some_and(|id| ids.contains(&id)))
            .map(|m| match m.density_units {
                DensityUnits::Sum => Ok(m.clone()),
                _ => m.to_sum_mode(),
            })
            .collect::<Result<_, _>>()?;
        let all: Vec<&Material> = cases
            .iter()
            .map(|c| &*c.material)
            .chain(&receivers)
            .collect();
        run.processing.check(&all, cases[0].steps.len())?;
        let brought = ids
            .iter()
            .map(|&id| run.processing.nuclides_into(id, chain, &all))
            .collect();
        Ok(Self { receivers, brought })
    }
}

/// What every material of a batch shares: the network, with the lists and
/// reactions that are properties of it alone, and what was asked for.
struct Batch<'a> {
    chain: &'a Arc<HashMap<String, ChainNuclide>>,
    branch: &'a BranchTable,
    parts: yani::ChainParts,
    lists: Lists,
    activation: HashSet<i32>,
    uncertainty: Option<&'a DataUncertainty>,
    damage: Option<&'a DamageRequest>,
    names: Names,
}

/// Every case after its products are screened.
struct Screened {
    /// The sum-mode copy each solve starts from, holding the data of the
    /// composition and the products the schedule populates only.
    initial: Vec<Material>,
    screenings: Vec<ProductScreening>,
    /// Per case and spectrum, the collapses the screening already did.
    memos: Vec<Vec<CollapseMemo>>,
}

/// The collapses, at unit total flux, one per distinct combination of
/// spectrum, composition, temperature, loaded data and shielding.
#[derive(Default)]
struct Collapses {
    spectra: Vec<MultigroupSpectrum>,
    per_spectrum: Vec<PerSpectrum>,
    info: Vec<ShieldingInfo>,
    reports: Vec<Arc<BranchingReport>>,
    /// Per case, the collapse each of its spectra took.
    of_case: Vec<Vec<usize>>,
    /// Per case, its steps with spectrum indices into the collapses.
    steps: Vec<Vec<TransmuteStep>>,
}

impl Collapses {
    /// Case `c`'s shielding, merged across its spectra, so a schedule naming
    /// two reports both spectra's nuclides.
    fn shielding(&self, c: usize) -> ShieldingInfo {
        let mut info = ShieldingInfo::default();
        for &g in &self.of_case[c] {
            info.merge(self.info[g].clone());
        }
        info
    }
}

/// What the uncertainty replicas draw from, read once for every material.
/// Empty without uncertainty.
#[derive(Default)]
struct ReplicaData {
    /// The MF=40 blocks placed on the lists, when the isomer source is on.
    isomer: Option<IsomerCovariance>,
    /// The cross-material covariance links nuclides across every material of
    /// the run, so it is read from all of them, and each material's replicas
    /// draw the same groups.
    cross: CrossMaterial,
    /// On a run that shields any material, the compositions' nuclides loaded
    /// whole: every partial a shielded replica perturbs point by point
    /// (`crate::shielded_replicas`). Shared by every material, and widened
    /// alike in each, so a nuclide is drawn alike in each.
    partials: WholeNuclides,
    /// The same nuclides widened to their damage partials, when displacement
    /// damage was asked for.
    damage: DamageInputs,
}

impl Batch<'_> {
    fn wants(&self, source: crate::uncertainty::Source) -> bool {
        self.uncertainty.is_some_and(|u| u.wants(source))
    }

    /// Screen each material's products and load their data into the caller's
    /// material.
    fn screen(
        &self,
        cases: &mut [TransmuteCase<'_>],
        brought: &[BTreeSet<String>],
    ) -> Result<Screened, BoxError> {
        let mut out = Screened {
            initial: Vec::with_capacity(cases.len()),
            screenings: Vec::with_capacity(cases.len()),
            memos: Vec::with_capacity(cases.len()),
        };
        for (c, (case, brought)) in cases.iter_mut().zip(brought).enumerate() {
            let (initial, screening, memos) = self
                .screen_one(case, brought)
                .map_err(|e| self.names.error(c, e))?;
            out.initial.push(initial);
            out.screenings.push(screening);
            out.memos.push(memos);
        }
        Ok(out)
    }

    fn screen_one(
        &self,
        case: &mut TransmuteCase<'_>,
        brought: &BTreeSet<String>,
    ) -> Result<(Material, ProductScreening, Vec<CollapseMemo>), BoxError> {
        if case.shielding.is_some() {
            crate::uncertainty::refuse_composition_ranges(
                self.uncertainty,
                [&*case.material],
                "a self-shielded solve",
            )?;
        }
        check_chain_drives(case.material, &case.steps, self.chain)?;
        warn_lithium_breeds_nothing(case.material, &case.steps, self.chain);
        check_cross_sections_found(case.material, &case.steps, self.chain)?;
        let (screening, memos) = screen_case(
            case.material,
            &case.spectra,
            &case.steps,
            self.chain,
            &self.lists,
            &self.activation,
            self.parts,
            self.uncertainty,
            case.shielding.as_ref(),
            case.product_threshold,
        )?;
        // The replicas fold the composition's MT=444 per group, before the
        // solve, so it is loaded here rather than after.
        if self.damage.is_some() && self.uncertainty.is_some() {
            crate::damage::ensure_damage_data_loaded(case.material, &[])?;
        }
        if !brought.is_empty() && case.steps.iter().any(|st| st.irradiation.is_some()) {
            preload_activation_data(
                case.material,
                self.chain,
                &self.activation,
                None,
                case.shielding.as_ref(),
                brought,
            )?;
        }
        let mut initial = case.material.clone();
        let loaded = screening.loaded();
        let composition = &case.material.nuclides;
        initial.nuclide_data.retain(|name, _| {
            loaded.contains(name) || composition.contains_key(name) || brought.contains(name)
        });
        if initial.density_units != DensityUnits::Sum {
            initial = initial.to_sum_mode()?;
        }
        Ok((initial, screening, memos))
    }

    /// Collapse once per distinct combination, at unit total flux (masses are
    /// normalized, so this is the rate per n/cm^2/s). Each step then scales
    /// its spectrum's rates by its `rate`. A shielded step after the first
    /// collapses again at its own starting composition (`solve_case`).
    ///
    /// An isomeric-branching overlay is folded against the same spectrum
    /// shape here: this injects the `(n,n')` metastable-production rates and
    /// yields a per-spectrum chain whose isomeric branching ratios are
    /// flux-weighted rather than fixed. Branching fractions are
    /// magnitude-independent, so the per-step `scale_rates` (which scales
    /// only the rates) leaves them correct.
    fn collapse(
        &self,
        cases: &[TransmuteCase<'_>],
        screened: &Screened,
    ) -> Result<Collapses, BoxError> {
        let mut out = Collapses::default();
        let mut known: HashMap<CollapseKey, usize> = HashMap::new();
        for (c, case) in cases.iter().enumerate() {
            let initial = &screened.initial[c];
            let shielding = case.shielding.as_ref();
            let mut of_case = Vec::with_capacity(case.spectra.len());
            for (i, s) in case.spectra.iter().enumerate() {
                let key = CollapseKey::new(initial, s, shielding);
                let g = match known.get(&key) {
                    Some(&g) => g,
                    None => {
                        let (collapse, info, report) = collapse_one(
                            initial,
                            s,
                            self.chain,
                            &self.lists,
                            &self.activation,
                            shielding,
                            screened.memos[c].get(i),
                        )
                        .map_err(|e| self.names.error(c, e))?;
                        let g = out.per_spectrum.len();
                        out.per_spectrum.push(collapse);
                        out.info.push(info);
                        out.reports.push(Arc::new(report));
                        out.spectra.push(s.clone());
                        known.insert(key, g);
                        g
                    }
                };
                of_case.push(g);
            }
            out.steps.push(
                case.steps
                    .iter()
                    .map(|st| TransmuteStep {
                        dt: st.dt,
                        irradiation: st.irradiation.map(|(idx, rate)| (of_case[idx], rate)),
                    })
                    .collect(),
            );
            out.of_case.push(of_case);
        }
        Ok(out)
    }

    fn replica_data(
        &self,
        cases: &[TransmuteCase<'_>],
        initial: &[Material],
    ) -> Result<ReplicaData, BoxError> {
        use crate::uncertainty::Source;
        let mut data = ReplicaData::default();
        if self.wants(Source::IsomerBranching) {
            data.isomer = Some(IsomerCovariance::from_table(self.branch, &self.lists)?);
        }
        if !self.wants(Source::CrossSections) {
            return Ok(data);
        }
        let materials: Vec<&Material> = initial.iter().collect();
        data.cross = CrossMaterial::new(&materials);
        let shields = cases.iter().any(|c| c.shielding.is_some());
        if self.damage.is_none() && !shields {
            return Ok(data);
        }
        let (whole, refused) = crate::covariance_fold::whole_nuclides(&materials);
        // The damage energy cannot be drawn without them; a shielded replica
        // takes a nuclide it lacks at the rate level and says so
        // (`Info::shielding_rate_level`).
        if self.damage.is_some() {
            if !refused.is_empty() {
                return Err(format!(
                    "the cross sections the damage-energy uncertainty draws could not be \
                     loaded:\n  {}",
                    refused.join("\n  ")
                )
                .into());
            }
            data.damage = crate::damage::damage_inputs(&whole);
        }
        if shields {
            data.partials = whole;
        }
        Ok(data)
    }

    /// What `case` re-collapses a step with, `None` when it is not shielded.
    fn recollapse<'b>(
        &'b self,
        case: &'b TransmuteCase<'_>,
        collapses: &'b Collapses,
    ) -> Option<Recollapse<'b>> {
        case.shielding.as_ref().map(|shielding| Recollapse {
            spectra: &collapses.spectra,
            lists: &self.lists,
            activation: &self.activation,
            shielding,
        })
    }

    /// Case `c`'s replica inputs. The nominal steps index the shared
    /// collapses; the replicas fold and factorize every spectrum they are
    /// handed and count its coverage, so they get this material's own, in its
    /// own indexing.
    fn replicas<'b>(
        &'b self,
        case: &'b TransmuteCase<'_>,
        c: usize,
        collapses: &Collapses,
        data: &'b ReplicaData,
        damage: Option<ReplicaDamage<'b>>,
    ) -> Option<Replicas<'b>> {
        self.uncertainty.map(|request| Replicas {
            spectra: case.spectra.clone(),
            steps: case.steps.clone(),
            per_spectrum: collapses.of_case[c]
                .iter()
                .map(|&g| collapses.per_spectrum[g].clone())
                .collect(),
            // One collapse per spectrum, so each is its own.
            draw_spectrum: (0..case.spectra.len()).collect(),
            composition: vec![None; case.spectra.len()],
            request,
            shielding: case.shielding.as_ref(),
            lists: &self.lists,
            cross: &data.cross,
            isomer: data.isomer.as_ref(),
            damage,
            partials: &data.partials,
            ranged: (!case.material.composition_ranges().is_empty()).then_some(&*case.material),
        })
    }

    /// The step solves of materials nothing links, in parallel.
    fn solve_independent(
        &self,
        cases: &[TransmuteCase<'_>],
        screened: &Screened,
        collapses: &Collapses,
        data: &ReplicaData,
    ) -> Result<Vec<CaseOutcome>, BoxError> {
        // Each material's damage energy per group, which its replicas move.
        let damage: Vec<Option<ReplicaDamage>> = cases
            .iter()
            .zip(&screened.initial)
            .map(|(case, initial)| {
                (self.damage.is_some() && self.uncertainty.is_some()).then(|| ReplicaDamage {
                    inputs: &data.damage,
                    per_group: crate::damage::per_group_rates(
                        initial,
                        &case.spectra,
                        case.shielding.as_ref(),
                    ),
                })
            })
            .collect();
        let solve = |c: usize| {
            let case = &cases[c];
            solve_case(
                &screened.initial[c],
                &collapses.steps[c],
                &collapses.per_spectrum,
                self.chain,
                self.parts,
                self.replicas(case, c, collapses, data, damage[c].clone()),
                self.recollapse(case, collapses).as_ref(),
                true,
            )
            .map_err(|e| self.names.error(c, e).to_string())
        };
        // Every case solved before any error is raised, so which one it is
        // does not depend on the threads.
        #[cfg(not(target_arch = "wasm32"))]
        let outcomes: Vec<Result<CaseOutcome, String>> = if cases.len() > 1 {
            use rayon::prelude::*;
            (0..cases.len()).into_par_iter().map(solve).collect()
        } else {
            (0..cases.len()).map(solve).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let outcomes: Vec<Result<CaseOutcome, String>> = (0..cases.len()).map(solve).collect();
        Ok(outcomes.into_iter().collect::<Result<_, _>>()?)
    }

    /// The step solves of materials processing links, and its receivers'
    /// states.
    fn solve_linked(
        &self,
        cases: &[TransmuteCase<'_>],
        screened: &Screened,
        collapses: &Collapses,
        linked: &Linked,
        run: &ProcessingRun<'_>,
    ) -> Result<(Vec<CaseOutcome>, Vec<Vec<Material>>), BoxError> {
        let recollapse: Vec<Option<Recollapse>> = cases
            .iter()
            .map(|case| self.recollapse(case, collapses))
            .collect();
        solve_processed(
            &screened.initial,
            &linked.receivers,
            &self.names.ids,
            &collapses.steps,
            &collapses.per_spectrum,
            &recollapse,
            self.chain,
            self.parts,
            run.processing,
        )
    }

    /// Empty results on the batch's timeline and chain. The chain goes in
    /// before the first state, so each one is taken apart into the inventory
    /// and what the decay data has no record for.
    fn results(&self, cases: &[TransmuteCase<'_>]) -> TransmutationResults {
        let mut results =
            TransmutationResults::new(cases[0].steps.iter().map(|st| st.dt).collect());
        results.set_configured_chain(self.chain);
        results
    }

    /// Put every case's solve into `results`, and return, per material, the
    /// composition each step collapsed at when it re-collapsed, for what
    /// reads the collapse after the solve.
    fn collect(
        &self,
        results: &mut TransmutationResults,
        cases: &[TransmuteCase<'_>],
        initial: &[Material],
        screenings: Vec<ProductScreening>,
        collapses: &Collapses,
        outcomes: Vec<CaseOutcome>,
    ) -> Vec<Vec<Option<Material>>> {
        let mut compositions = Vec::with_capacity(cases.len());
        for (c, (outcome, screening)) in outcomes.into_iter().zip(screenings).enumerate() {
            let id = self.names.ids[c];
            let case = &cases[c];
            results.add_initial(
                id,
                initial[c].clone(),
                case.steps
                    .iter()
                    .map(|st| st.irradiation.map_or(0.0, |(_, rate)| rate))
                    .collect(),
            );
            for (state, (rates, losses)) in outcome.states.into_iter().zip(outcome.rates) {
                results.add_step_rates(id, rates, losses);
                results.add_step(id, state);
            }
            // One report per step, the one its collapse's fold produced; a
            // decay-only step splits nothing and reports nothing.
            results.branching_report.insert(
                id,
                collapses.steps[c]
                    .iter()
                    .enumerate()
                    .map(|(k, st)| match (st.irradiation, outcome.collapses.get(k)) {
                        (Some(_), Some(Some(own))) => Arc::clone(&own.report),
                        (Some((g, _)), _) => Arc::clone(&collapses.reports[g]),
                        (None, _) => Arc::new(BranchingReport::default()),
                    })
                    .collect(),
            );
            // What the shielding did over the whole timeline, every step's
            // collapse included. Recorded whether or not shielding ran: "not
            // shielded" and "shielded and nothing moved" are different
            // claims, and a dilute run that should have been shielded is the
            // case the report exists for.
            let mut info = collapses.shielding(c);
            for own in outcome.collapses.iter().flatten() {
                info.merge(own.info.clone());
            }
            results.shielding_info.insert(id, info);
            compositions.push(
                outcome
                    .collapses
                    .into_iter()
                    .map(|own| own.map(|own| own.composition))
                    .collect(),
            );
            if let Some((ensemble, info)) = outcome.uncertainty {
                results.uncertainty.insert(id, ensemble);
                results.uncertainty_info.insert(id, info);
            }
            results.product_screening.insert(id, screening);
            // The spectra it collapsed against, for re-deriving an
            // energy-resolved view of a rate afterwards: a few KB of stored
            // spectrum rather than the tens of MB the whole breakdown would
            // be.
            results.collapse.insert(
                id,
                crate::results::CollapseInputs {
                    spectra: case
                        .spectra
                        .iter()
                        .map(|s| (s.boundaries.clone(), s.masses.clone()))
                        .collect(),
                    step_spectrum: case
                        .steps
                        .iter()
                        .map(|st| st.irradiation.map(|(idx, _)| idx))
                        .collect(),
                    shielding: case.shielding,
                },
            );
        }
        compositions
    }

    /// Displacement damage, from the states the solve produced. MT=444 is
    /// loaded into each material only here, so a solve that did not ask for
    /// it neither fetches it nor changes.
    fn add_damage(
        &self,
        results: &mut TransmutationResults,
        cases: &mut [TransmuteCase<'_>],
        initial: &[Material],
        compositions: &[Vec<Option<Material>>],
        request: &DamageRequest,
    ) -> Result<(), BoxError> {
        for (c, case) in cases.iter_mut().enumerate() {
            let id = self.names.ids[c];
            let states = &results.materials[&id];
            crate::damage::ensure_damage_data_loaded(case.material, states)
                .map_err(|e| self.names.error(c, e))?;
            // The composition the collapse read, and each re-collapsed
            // step's, with the widened data.
            let widened = |m: &Material| {
                let mut m = m.clone();
                m.nuclide_data = case.material.nuclide_data.clone();
                m
            };
            let at: Vec<Option<Material>> = compositions[c]
                .iter()
                .map(|m| m.as_ref().map(widened))
                .collect();
            let damage = crate::damage::displacement_damage(
                &widened(&initial[c]),
                states,
                &case.spectra,
                &case.steps,
                &at,
                case.shielding.as_ref(),
                request,
                results.uncertainty.get(&id),
            )
            .map_err(|e| self.names.error(c, e))?;
            results.displacement_damage.insert(id, damage);
        }
        Ok(())
    }
}

/// The materials only processing names: carried unirradiated, so no rates,
/// spectra or branching to report.
fn add_receivers(
    results: &mut TransmutationResults,
    receivers: Vec<Material>,
    receiver_states: Vec<Vec<Material>>,
) {
    for (receiver, states) in receivers.into_iter().zip(receiver_states) {
        let id = receiver.get_material_id().unwrap_or(0);
        let n = states.len();
        results.add_initial(id, receiver, vec![0.0; n]);
        for state in states {
            results.add_step_rates(id, Default::default(), Default::default());
            results.add_step(id, state);
        }
        results
            .branching_report
            .insert(id, (0..n).map(|_| Default::default()).collect());
        results.product_screening.insert(id, Default::default());
        results.shielding_info.insert(id, Default::default());
        results.collapse.insert(
            id,
            crate::results::CollapseInputs {
                spectra: Vec::new(),
                step_spectrum: vec![None; n],
                shielding: None,
            },
        );
    }
}

/// Print what the replicas covered and warn of what they repaired.
fn report_uncertainty(results: &TransmutationResults) {
    let verbose = yamc_nuclide::output::verbose();
    if verbose.summary() {
        for (id, info) in &results.uncertainty_info {
            println!("DataUncertainty, material {id}: {}", info.summary_line());
        }
    }
    let infos: Vec<&Info> = results.uncertainty_info.values().collect();
    for line in repair_report(&infos, verbose) {
        yamc_nuclide::output::warn(line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_error_names_its_material_only_among_several() {
        let one = Names { ids: vec![7] };
        assert_eq!(one.error(0, "no data").to_string(), "no data");
        let two = Names { ids: vec![7, 9] };
        assert_eq!(
            two.error(1, "no data").to_string(),
            "material 9 (position 1): no data"
        );
    }
}
