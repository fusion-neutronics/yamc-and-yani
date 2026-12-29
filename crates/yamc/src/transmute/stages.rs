//! The stages of [`Model::transmute_with_tallies`], in the order it runs them.

use super::*;
use std::collections::{BTreeSet, HashSet};
use yani_transmute::coupled_uncertainty::{CoupledReplicas, Inventories};
use yani_transmute::uncertainty::{DataUncertainty, Source};
use yani_transmute::{
    DamageRequest, MultigroupSpectrum, ProcessingRun, ProductScreening, Schedule, TalliedReplica,
    TransportTallied,
};

type BoxError = Box<dyn std::error::Error>;
type Chain = Arc<HashMap<String, ChainNuclide>>;

/// What a transport-coupled run was asked for, checked: what every stage
/// reads and none changes.
pub(super) struct Plan<'a> {
    /// Transport once and scale, rather than transport every step.
    pub independent: bool,
    pub timesteps: Vec<f64>,
    pub source_rates: Vec<f64>,
    pub chain: &'a Chain,
    pub branch: &'a Arc<yani::BranchTable>,
    pub parts: yani::ChainParts,
    pub settings: &'a crate::model::TransportSettings,
    pub uncertainty: Option<&'a DataUncertainty>,
    /// The coupled run's replicas, each the whole run again.
    pub coupled_replicas: Option<CoupledReplicas>,
    /// The likelihood-ratio weights independent mode's one transport carries,
    /// one per replica, so each replica's rates answer its own data. A
    /// coupled replica transports on its own data instead.
    pub replica_weights: Option<crate::model::TransportDataUncertainty>,
    pub product_threshold: f64,
    pub processing: Option<&'a yani_transmute::Processing>,
    pub damage: Option<&'a DamageRequest>,
    /// Each transmutable material's cells.
    pub cells: HashMap<u32, Vec<usize>>,
    pub has_nuclide_tallies: bool,
}

impl<'a> Plan<'a> {
    /// Refuse what cannot run before anything does.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &Model,
        method: &str,
        schedule: &Schedule,
        chain: &'a Chain,
        branch: &'a Arc<yani::BranchTable>,
        parts: yani::ChainParts,
        settings: &'a crate::model::TransportSettings,
        uncertainty: Option<&'a DataUncertainty>,
        product_threshold: f64,
        processing: Option<&'a yani_transmute::Processing>,
        damage: Option<&'a DamageRequest>,
    ) -> Result<Self, BoxError> {
        yani_transmute::screening::check_threshold(product_threshold)?;
        if processing.is_some() && uncertainty.is_some() {
            return Err("data_uncertainty is not yet supported together with processing".into());
        }
        let materials = || model.geometry.materials().iter().map(|m| &**m);
        let independent = match method {
            "independent" => true,
            "coupled" => false,
            _ => {
                return Err(format!(
                    "method must be \"independent\" or \"coupled\", got \"{method}\""
                )
                .into());
            }
        };
        if independent {
            yani_transmute::uncertainty::refuse_composition_ranges(
                uncertainty,
                materials(),
                "method=\"independent\"",
            )
            .map_err(|e| {
                format!(
                    "{e}, or use method=\"coupled\", which transports every replica on its own \
                     composition"
                )
            })?;
        }
        // Coupled mode re-runs transport every step, so its rates carry noise
        // and data draws that feed forward through the compositions;
        // resampling one step's rates would not describe that. Each replica is
        // the whole coupled run again instead, and what a replica cannot carry
        // yet is refused here.
        let coupled_replicas = match uncertainty {
            Some(request) if !independent => {
                Some(CoupledReplicas::new(request, chain, branch, materials())?)
            }
            _ => None,
        };
        let replica_weights = uncertainty
            .filter(|u| independent && u.wants(Source::CrossSections))
            .map(|u| crate::model::TransportDataUncertainty {
                seed: u.seed,
                replicas: yani_transmute::uncertainty::transport_replicas_for(u),
            });
        if let Some(data) = &replica_weights {
            model.validate_data_uncertainty(data, true, false)?;
        }
        // The schedule guarantees at least one step, and equal lengths by
        // construction (one rate and one duration per step).
        let timesteps = schedule.timesteps();
        let source_rates = schedule.source_rates();
        for (i, &dt) in timesteps.iter().enumerate() {
            if dt <= 0.0 {
                return Err(format!("timestep[{i}] must be positive, got {dt}").into());
            }
        }
        if independent && !source_rates.iter().any(|&sr| sr > 0.0) {
            return Err(
                "independent mode requires at least one source_rate > 0 for initial transport"
                    .into(),
            );
        }
        let cells = model.find_transmutable_cells()?;
        if cells.is_empty() {
            return Err(
                "no material in the geometry is transmutable: pass transmutable=True to Material"
                    .into(),
            );
        }
        Ok(Self {
            independent,
            timesteps,
            source_rates,
            chain,
            branch,
            parts,
            settings,
            uncertainty,
            coupled_replicas,
            replica_weights,
            product_threshold,
            processing,
            damage,
            cells,
            has_nuclide_tallies: model.tallies.iter().any(|t| !t.nuclides.is_empty()),
        })
    }

    /// Whether independent mode's one transport tallies what `source`
    /// resamples. Coupled replicas measure it by rerunning instead.
    fn resamples(&self, source: Source) -> bool {
        self.independent && self.uncertainty.is_some_and(|u| u.wants(source))
    }

    /// The transmutable materials' ids, in order.
    fn ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self.cells.keys().copied().collect();
        ids.sort_unstable();
        ids
    }
}

/// What processing adds to the run.
#[derive(Default)]
pub(super) struct Linked {
    /// The materials it names that the geometry does not hold, in sum mode.
    pub receivers: Vec<Material>,
    /// Per transmutable material, the nuclides it can bring in, whose cross
    /// sections the rates need although the composition does not hold them.
    brought: HashMap<u32, BTreeSet<String>>,
}

/// The products the irradiation populates, per material. A material the
/// scouting transport did not reach is in neither map.
#[derive(Default)]
pub(super) struct Products {
    /// The nuclides the tallies score: the composition and the screened
    /// products. A material missing here scores everything it has.
    pub carried: HashMap<u32, HashSet<String>>,
    pub screenings: HashMap<u32, ProductScreening>,
}

/// What independent mode's one transport gives, per source particle and per
/// material.
#[derive(Default)]
pub(super) struct SingleTransport {
    rates: HashMap<u32, ReactionRates>,
    /// The fission-yield fold is a normalized shape, so it holds for every
    /// step just as the rates do.
    fy_weights: HashMap<u32, FissionYieldWeights>,
    spectra: HashMap<u32, MultigroupSpectrum>,
    /// Everything the replicas resample, with uncertainty.
    tallied: HashMap<u32, TransportTallied>,
    /// The model's own tallies.
    run: Option<TransportResults>,
}

/// The nominal run beyond its results.
pub(super) struct Nominal {
    pub tallies: StepTallies,
    /// The flux every step was irradiated under: what the damage fold reads.
    spectra: StepSpectra,
}

/// Per coupled replica, each material's damage-energy rates under its own
/// flux and data.
type ReplicaDamage = HashMap<u64, HashMap<u32, TalliedReplica>>;

/// Print a composition, densest nuclide first.
#[cfg(feature = "debug_transmutation")]
fn debug_composition(what: &str, material: &Material) {
    eprintln!("[DEBUG transmutation] {what}:");
    let mut nuclides: Vec<_> = material
        .nuclides
        .iter()
        .filter(|(_, d)| **d > 0.0)
        .collect();
    nuclides.sort_by(|a, b| b.1.total_cmp(a.1));
    for (name, density) in nuclides {
        eprintln!("  {name:10} {density:.6e} atoms/b-cm");
    }
}

impl Model {
    /// The slot [`Self::transmutable_material`] reads.
    fn transmutable_slot(&self, cell_indices: &[usize]) -> u32 {
        self.geometry.cells()[cell_indices[0]]
            .material_idx
            .expect("transmutable cell must have a material")
    }

    /// A transmutable material, as its first cell holds it.
    pub(super) fn transmutable_material(&self, cell_indices: &[usize]) -> &Arc<Material> {
        &self.geometry.materials()[self.transmutable_slot(cell_indices) as usize]
    }

    /// Every transmutable material, by id.
    pub(super) fn transmutable_materials(
        &self,
        cells: &HashMap<u32, Vec<usize>>,
    ) -> HashMap<u32, &Material> {
        cells
            .iter()
            .map(|(&id, cells)| (id, self.transmutable_material(cells).as_ref()))
            .collect()
    }

    /// Load each transmutable material's nuclide data, which walking the
    /// chain and building the tallies need.
    pub(super) fn load_transmutable(&mut self, plan: &Plan) -> Result<(), BoxError> {
        for cells in plan.cells.values() {
            let material = self.transmutable_material(cells);
            if material.nuclide_data.is_empty() {
                let mut material = (**material).clone();
                material.ensure_nuclides_loaded()?;
                self.store_transmutable(cells, material);
            }
        }
        Ok(())
    }

    /// What `run` links to the geometry's transmutable materials.
    pub(super) fn link_materials(
        &self,
        plan: &Plan,
        run: &ProcessingRun<'_>,
    ) -> Result<Linked, BoxError> {
        let in_geometry: HashMap<u32, &Material> = self
            .geometry
            .materials()
            .iter()
            .filter_map(|m| m.get_material_id().map(|id| (id, m.as_ref())))
            .collect();
        let mut receivers: Vec<Material> = Vec::new();
        for m in &run.receivers {
            let Some(id) = m.get_material_id() else {
                continue;
            };
            if plan.cells.contains_key(&id) {
                continue;
            }
            if in_geometry.contains_key(&id) {
                return Err(format!(
                    "processing names material {id}, which is in the geometry but not \
                     transmutable; make it transmutable to process it"
                )
                .into());
            }
            receivers.push(match m.density_units {
                DensityUnits::Sum => m.clone(),
                _ => m.to_sum_mode()?,
            });
        }
        let all: Vec<&Material> = plan
            .cells
            .keys()
            .filter_map(|id| in_geometry.get(id).copied())
            .chain(&receivers)
            .collect();
        run.processing.check(&all, plan.timesteps.len())?;
        let brought = plan
            .cells
            .keys()
            .map(|&id| (id, run.processing.nuclides_into(id, plan.chain, &all)))
            .collect();
        Ok(Linked { receivers, brought })
    }

    /// Scouting transport: the flux spectrum the product screening solves
    /// against, `None` when nothing is irradiated, so no reaction can fire
    /// and no product needs a cross section.
    ///
    /// A product's reaction rate comes from continuous-energy scoring during
    /// transport, but which products are worth scoring has to be known
    /// before the tallies are built. The flux moments this tally
    /// accumulates per union-grid bin (one binary search and two adds per
    /// track segment, whatever the nuclide count) give a fine-group
    /// spectrum, and a multigroup solve on it is all that deciding which
    /// products to carry needs.
    ///
    /// This runs before the products are loaded, so its tally carries only
    /// the material's own nuclides and costs a bare transport. In coupled
    /// mode the resulting product set is reused by every step, so the extra
    /// solve amortises; in independent mode it is the price of the single
    /// pruned solve that follows, which is cheaper than the unpruned one it
    /// replaces at any particle count worth running.
    pub(super) fn scout(
        &mut self,
        plan: &Plan,
    ) -> Result<Option<Arc<TransmutationTallies>>, BoxError> {
        if !plan.source_rates.iter().any(|&rate| rate > 0.0) {
            return Ok(None);
        }
        #[cfg(feature = "debug_timing")]
        let start = std::time::Instant::now();
        // The transports below run with transmutation tallies, which keeps
        // them quiet about the windows, so the warnings are said once here.
        if crate::mpi_context::MpiContext::init().is_root() {
            for f in self.check_weight_windows()? {
                if f.severity == crate::ww_diagnose::Severity::Warning {
                    yamc_nuclide::output::warn(f.printed());
                }
            }
        }
        if self.verbose.shows_progress() {
            println!("Scouting transport for the flux spectrum the product screening needs...");
        }
        let scout = Arc::new(TransmutationTallies::new(
            &plan.cells,
            &self.transmutable_materials(&plan.cells),
            plan.chain,
            plan.branch,
            &HashMap::new(),
        )?);
        self.run_internal::<NoOpTracker>(plan.settings, None, Some(Arc::clone(&scout)), false)?;
        #[cfg(feature = "debug_timing")]
        eprintln!(
            "[TIMING] Scouting transport for the product screening: {:.3}s",
            start.elapsed().as_secs_f64()
        );
        Ok(Some(scout))
    }

    /// Load cross sections for the products the irradiation populates, and
    /// nothing else.
    ///
    /// The chain's reachable closure is no guide: it saturates on one large
    /// strongly connected component, so Fe56, water and steel all reach the
    /// same few hundred reactive nuclides while a real solve of an iron
    /// sphere populates 49, and loading the closure is hundreds of MB. The
    /// screening solves the schedule on the scouting spectrum instead,
    /// loading a product once its atom fraction or its share of a decay
    /// quantity reaches the plan's threshold and solving again until nothing
    /// new crosses it (see `yani_transmute::screening`). A product left out
    /// still decays and is still produced; only its own reactions are dropped.
    ///
    /// These load at activation scope: the MTs the network names and no
    /// transport sections. A product enters the run at zero density and so
    /// cannot be collided on; if one later grows a density, the coupled
    /// loop's `ensure_nuclide_loaded` widens it to transport scope on
    /// demand.
    pub(super) fn load_products(
        &mut self,
        plan: &Plan,
        scout: &TransmutationTallies,
        linked: &Linked,
    ) -> Result<Products, BoxError> {
        #[cfg(feature = "debug_timing")]
        let start = std::time::Instant::now();
        let mut products = Products::default();
        for (&id, cells) in &plan.cells {
            // The scouting flux on the tally's union grid, per unit source
            // rate. A material the scout never reached sees no flux and
            // screens to its composition.
            let Some(spectrum) = scout.flux_spectrum(id, self.transmutable_volume(cells)) else {
                continue;
            };
            let per_source: f64 = spectrum.masses.iter().sum();
            if per_source.is_nan() || per_source <= 0.0 {
                continue;
            }
            let mut material = (**self.transmutable_material(cells)).clone();
            let before = material.nuclide_data.len();
            let (keep, screening) = plan
                .screen(&mut material, spectrum, per_source, linked.brought.get(&id))
                .map_err(|e| format!("material {id}: {e}"))?;
            if self.verbose.nuclear_data {
                println!(
                    "Transmutation products for material {id}: cross sections for {} of \
                     the {} reactive nuclides the chain reaches, after {} screening \
                     solve(s); {} populated below an atom fraction of {:e} react no further \
                     (summed peak fraction {:.3e})",
                    screening.loaded().len(),
                    screening.closure,
                    screening.rounds,
                    screening.below_threshold.len(),
                    screening.threshold,
                    screening.dropped_fraction(),
                );
            }
            products.carried.insert(id, keep);
            products.screenings.insert(id, screening);
            if material.nuclide_data.len() == before {
                continue;
            }
            if let Err(e) = material.validate_temperature_consistency() {
                yamc_nuclide::output::warn(format!(
                    "Temperature inconsistency after loading transmutation products: {e}"
                ));
            }
            // Products are deliberately NOT seeded into `nuclides` at zero
            // density: that would put their energy grids into every lookup,
            // and activation-scope data has no transport sections to offer
            // transport anyway. The full transport MT filter, so the
            // microscopic XS cache is valid for subsequent transport steps.
            material.invalidate_xs_cache();
            material.calculate_macroscopic_xs(&self.transport_mt_filter(), true);
            if plan.has_nuclide_tallies {
                material.populate_per_nuclide_xs();
            }
            self.store_transmutable(cells, material);
        }
        #[cfg(feature = "debug_timing")]
        eprintln!(
            "[TIMING] Pre-load daughter nuclides + initial XS: {:.3}s",
            start.elapsed().as_secs_f64()
        );
        Ok(products)
    }

    /// The tallies every transport of the run scores its rates on, scoring
    /// `carried`. Normalized by the true total source-particle count,
    /// accumulated chunk by chunk during transport, so no particle count is
    /// needed up front.
    pub(super) fn rate_tallies(
        &self,
        plan: &Plan,
        carried: &HashMap<u32, HashSet<String>>,
    ) -> Result<Arc<TransmutationTallies>, BoxError> {
        let mut tallies = TransmutationTallies::new(
            &plan.cells,
            &self.transmutable_materials(&plan.cells),
            plan.chain,
            plan.branch,
            carried,
        )?;
        // Each off without its source, so the default run allocates nothing
        // for it. The per-history covariance the statistical source samples:
        if plan.resamples(Source::Statistical) {
            tallies = tallies.with_history_statistics();
        }
        // Each MF=40 state's production on its covariance intervals, which
        // the isomer source re-splits the tallied partials with. Before the
        // replicas, which carry it per replica.
        if plan.resamples(Source::IsomerBranching) {
            tallies = tallies.with_isomer_intervals(plan.chain, plan.branch)?;
        }
        // Every replica's tally under the transport's replica weights.
        if let Some(data) = &plan.replica_weights {
            tallies = tallies.with_replicas(data.replicas, data.seed);
        }
        Ok(Arc::new(tallies))
    }

    /// Each transmutable material's starting composition in atom densities
    /// [atoms/b-cm], holding the volume its tallies are normalized by.
    pub(super) fn initial_compositions(
        &self,
        plan: &Plan,
    ) -> Result<HashMap<u32, Material>, BoxError> {
        plan.cells
            .iter()
            .map(|(&id, cells)| {
                let mut material = (**self.transmutable_material(cells)).clone();
                material.set_atoms_per_barn_cm(material.get_atoms_per_barn_cm()?);
                material.volume = Some(self.transmutable_volume(cells));
                #[cfg(feature = "debug_transmutation")]
                debug_composition(&format!("Initial composition for material {id}"), &material);
                Ok((id, material))
            })
            .collect()
    }

    /// Independent mode's one transport. Its rates are per source particle,
    /// scaled by each step's source rate as the steps are solved.
    pub(super) fn single_transport(
        &mut self,
        plan: &Plan,
        tallies: &Arc<TransmutationTallies>,
    ) -> Result<SingleTransport, BoxError> {
        if self.verbose.shows_progress() {
            println!("Independent mode: running single transport for micro reaction rates...");
        }
        tallies.reset();
        // With replica weights the one transport carries them; the nominal
        // tallies it scores are those of a run without, bit for bit.
        let settings = crate::model::TransportSettings {
            data_uncertainty: plan.replica_weights,
            ..plan.settings.clone()
        };
        let timer = crate::util::timer::Timer::start();
        self.run_internal::<NoOpTracker>(&settings, None, Some(Arc::clone(tallies)), false)?;
        let mut out = SingleTransport::default();
        if !self.tallies.is_empty() {
            out.run = Some(self.tally_results(
                settings.seed,
                "cpu",
                timer.elapsed_secs(),
                env!("CARGO_PKG_VERSION").to_string(),
            )?);
        }
        for (&id, cells) in &plan.cells {
            let volume = self.transmutable_volume(cells);
            let rates = tallies.get_reaction_rates(id, volume, 1.0);
            let fy_weights = tallies.get_fission_yield_weights(id);
            if let Some(spectrum) = tallies.flux_spectrum(id, volume) {
                if plan.uncertainty.is_some() {
                    let material = self.transmutable_material(cells);
                    out.tallied.insert(
                        id,
                        TransportTallied {
                            rates: rates.clone(),
                            partials: if plan.branch.curves().is_empty() {
                                HashMap::new()
                            } else {
                                tallies.get_partial_rates(id, volume, 1.0)
                            },
                            fy_weights: fy_weights.clone(),
                            spectrum: spectrum.clone(),
                            statistics: plan
                                .resamples(Source::Statistical)
                                .then(|| tallies.get_reaction_rate_covariance(id, volume, 1.0))
                                .flatten(),
                            branch: Arc::clone(plan.branch),
                            diagnostics: tallies
                                .get_branching_diagnostics(id, volume, 1.0)
                                .with_material(material),
                            isomer: tallies.get_isomer_productions(id, volume, 1.0),
                            replicas: tallies.replica_tallied(id, volume).map(|mut t| {
                                t.resonance_parameters = resonance_methods(material);
                                t
                            }),
                            draw_key: self.transmutable_slot(cells),
                        },
                    );
                }
                out.spectra.insert(id, spectrum);
            }
            if !fy_weights.is_empty() {
                out.fy_weights.insert(id, fy_weights);
            }
            if !rates.is_empty() {
                out.rates.insert(id, rates);
            }
        }
        if self.verbose.shows_progress() {
            println!(
                "Independent mode: extracted micro rates for {} materials",
                out.rates.len()
            );
        }
        Ok(out)
    }

    /// Every step of the schedule from `initial`, into `results`. `single` is
    /// independent mode's transport, `None` in coupled mode, which transports
    /// each irradiation step and leaves the geometry at the last one.
    pub(super) fn nominal_steps(
        &mut self,
        plan: &Plan,
        tallies: &Arc<TransmutationTallies>,
        single: Option<&mut SingleTransport>,
        initial: &HashMap<u32, Material>,
        mut receivers: Vec<Material>,
        results: &mut TransmutationResults,
    ) -> Result<Nominal, BoxError> {
        #[cfg(feature = "debug_timing")]
        let loop_start = std::time::Instant::now();
        let snapshot = !self.tallies.is_empty();
        let mut out = Nominal {
            tallies: StepTallies::default(),
            spectra: plan.cells.keys().map(|&id| (id, Vec::new())).collect(),
        };
        let single = single.map(|s| {
            out.tallies.runs.extend(s.run.take());
            &*s
        });
        let solve = CoupledSolve {
            cells: &plan.cells,
            tallies,
            chain: plan.chain,
            branch: plan.branch,
            parts: plan.parts,
            has_nuclide_tallies: plan.has_nuclide_tallies,
            processing: plan.processing,
        };
        // The full compositions, every chain product included: the cells hold
        // only the nuclides transport has data for.
        let mut compositions = initial.clone();
        let mut t0 = 0.0;
        let steps = plan.timesteps.iter().zip(&plan.source_rates);
        for (step, (&dt, &source_rate)) in steps.enumerate() {
            if self.verbose.shows_progress() {
                println!(
                    "Transmutation step {}/{}: dt={dt:.2e} s, source_rate={source_rate:.2e} n/s",
                    step + 1,
                    plan.timesteps.len(),
                );
            }
            #[cfg(feature = "debug_timing")]
            let step_start = std::time::Instant::now();
            let at = (step, t0, dt, source_rate);
            let mut solved = if source_rate > 0.0 && !plan.independent {
                self.coupled_irradiation_step(
                    &solve,
                    plan.settings,
                    at,
                    &compositions,
                    &receivers,
                    (snapshot, true),
                    &mut |_| Ok(false),
                )?
            } else {
                self.scaled_step(&solve, single, at, &compositions, &receivers)?
            };
            t0 += dt;
            for (id, series) in &mut out.spectra {
                series.push(solved.spectra.remove(id));
            }
            // In independent mode every irradiation step shares the one run.
            out.tallies.runs.extend(solved.predictor_tallies.take());
            out.tallies
                .steps
                .push((source_rate > 0.0 && snapshot).then(|| out.tallies.runs.len() - 1));
            out.tallies.rates.push(source_rate);
            #[cfg(feature = "debug_timing")]
            eprintln!(
                "[TIMING] Step {} transport and transmutation solve: {:.3}s",
                step + 1,
                step_start.elapsed().as_secs_f64()
            );
            for tank in &solved.tanks {
                let id = tank.get_material_id().unwrap_or(0);
                results.add_step(id, tank.clone());
                results.add_step_rates(id, Default::default(), Default::default());
                results
                    .branching_report
                    .entry(id)
                    .or_default()
                    .push(Default::default());
            }
            if !solved.tanks.is_empty() {
                receivers = std::mem::take(&mut solved.tanks);
            }
            for id in plan.ids() {
                let Some(material) = solved.solved.remove(&id) else {
                    continue;
                };
                #[cfg(feature = "debug_transmutation")]
                debug_composition(
                    &format!("Material {id} step {step} transmuted compositions"),
                    &material,
                );
                results.add_step(id, material.clone());
                // The rates the step was solved with, split over the edges
                // they drove: the burnup matrix's own numbers, so both
                // methods report the same thing.
                let (edges, losses) = solved.edges.remove(&id).unwrap_or_default();
                results.add_step_rates(id, edges, losses);
                results
                    .branching_report
                    .entry(id)
                    .or_default()
                    .push(solved.reports.remove(&id).unwrap_or_default());
                // Independent mode's geometry is frozen.
                if !plan.independent {
                    results
                        .step_estimates
                        .entry(id)
                        .or_default()
                        .push(solved.estimates.remove(&id));
                    self.update_transport_material(
                        step,
                        id,
                        &plan.cells[&id],
                        material.clone(),
                        plan.has_nuclide_tallies,
                        &mut |_| Ok(false),
                    )?;
                }
                compositions.insert(id, material);
            }
        }
        #[cfg(feature = "debug_timing")]
        eprintln!(
            "[TIMING] Total transmutation loop: {:.3}s",
            loop_start.elapsed().as_secs_f64()
        );
        Ok(out)
    }

    /// A step no transport of its own drives: one of independent mode, on
    /// `single`'s rates scaled by the step's source rate, or a cooldown,
    /// which has no reactions.
    fn scaled_step(
        &self,
        solve: &CoupledSolve,
        single: Option<&SingleTransport>,
        (step, t0, dt, source_rate): (usize, f64, f64, f64),
        compositions: &HashMap<u32, Material>,
        receivers: &[Material],
    ) -> Result<IrradiationStep, BoxError> {
        let mut rates: HashMap<u32, ReactionRates> = HashMap::new();
        let mut folded = HashMap::new();
        let mut reports = HashMap::new();
        let mut spectra = HashMap::new();
        if let Some(single) = single.filter(|_| source_rate > 0.0) {
            rates.clone_from(&single.rates);
            for rate in rates
                .values_mut()
                .flat_map(HashMap::values_mut)
                .flat_map(HashMap::values_mut)
            {
                *rate *= source_rate;
            }
            // Isomeric-branching overlay (see `fold_step_branching`).
            (folded, reports) = self.fold_step_branching(
                solve.tallies,
                solve.cells,
                solve.chain,
                solve.branch,
                source_rate,
                step,
                &mut rates,
            )?;
            spectra.clone_from(&single.spectra);
        }
        let no_weights = HashMap::new();
        let fy_weights = single.map_or(&no_weights, |s| &s.fy_weights);
        let (cells, tanks) = match solve.processing {
            None => (
                solve_step(
                    solve.cells,
                    compositions,
                    &rates,
                    fy_weights,
                    &folded,
                    solve.chain,
                    solve.parts,
                    dt,
                ),
                Vec::new(),
            ),
            Some(terms) => solve_processed_step(
                terms,
                compositions,
                receivers,
                &rates,
                fy_weights,
                &folded,
                None,
                solve.chain,
                solve.parts,
                (step, t0, dt),
            )?,
        };
        let solved = solved(cells)?;
        // On whichever chain each material was folded onto.
        let edges = rates
            .iter()
            .map(|(id, rates)| {
                let chain = folded.get(id).unwrap_or(solve.chain);
                (
                    *id,
                    (
                        yani::per_edge_rates(chain, rates),
                        yani::reaction_loss_rates(chain, rates),
                    ),
                )
            })
            .collect();
        Ok(IrradiationStep {
            solved,
            tanks,
            edges,
            reports,
            estimates: HashMap::new(),
            predictor_tallies: None,
            spectra,
        })
    }

    /// The data the damage fold reads, per material: its starting composition
    /// with the nuclear data the transport ended the run holding, so a product
    /// the coupled transport loaded is folded too, and MT=444 loaded into it.
    /// Before the replicas, which leave the geometry where they ended.
    pub(super) fn damage_data(
        &self,
        plan: &Plan,
        results: &TransmutationResults,
    ) -> Result<HashMap<u32, Material>, BoxError> {
        let mut out = HashMap::new();
        for id in plan.ids() {
            let states = &results.materials[&id];
            let mut data = states[0].clone();
            for slot in self.transmutable_slots(&plan.cells[&id]) {
                for (name, nuclide) in &self.geometry.materials()[slot as usize].nuclide_data {
                    data.nuclide_data
                        .entry(name.clone())
                        .or_insert_with(|| Arc::clone(nuclide));
                }
            }
            yani_transmute::load_damage_data(&mut data, states)
                .map_err(|e| format!("material {id}: {e}"))?;
            out.insert(id, data);
        }
        Ok(out)
    }

    /// Coupled uncertainty: the whole coupled run again per replica, from
    /// `start`, the geometry the nominal loop started from, after which the
    /// model is put back as the nominal loop left it, so the nominal results
    /// and the model are what a run without uncertainty gives. Returns each
    /// replica's damage energy, folded over `damage_data` as it finishes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn coupled_ensembles(
        &mut self,
        plan: &Plan,
        replicas: &CoupledReplicas,
        tallies: &Arc<TransmutationTallies>,
        carried: &HashMap<u32, HashSet<String>>,
        start: &[Arc<Material>],
        initial: &HashMap<u32, Material>,
        nominal: &Nominal,
        damage_data: &HashMap<u32, Material>,
        results: &mut TransmutationResults,
    ) -> Result<ReplicaDamage, BoxError> {
        let end = self.geometry.materials().to_vec();
        let inventories: HashMap<u32, Inventories> = plan
            .cells
            .keys()
            .map(|id| {
                let states = &results.materials[id][1..];
                (*id, states.iter().map(|m| m.nuclides.clone()).collect())
            })
            .collect();
        let run = CoupledRun {
            start,
            initial,
            cells: &plan.cells,
            tallies,
            timesteps: &plan.timesteps,
            source_rates: &plan.source_rates,
            branch: plan.branch,
            carried,
            parts: plan.parts,
            has_nuclide_tallies: plan.has_nuclide_tallies,
        };
        // Every nuclide of every material read in full with its covariance,
        // and fielded, once for all the replicas.
        let mut library = match plan.uncertainty.filter(|_| replicas.cross_sections()) {
            Some(request) => Some(crate::coupled_xs::CoupledCrossSections::new(
                start,
                request.seed,
            )?),
            None => None,
        };
        let mut damage = ReplicaDamage::new();
        let ensembles = replicas.run(plan.chain, initial, &inventories, |these, k, edited| {
            if self.verbose.shows_progress() {
                println!("Coupled uncertainty: replica {}...", k + 1);
            }
            let settings = crate::model::TransportSettings {
                seed: these.transport_seed(plan.settings.seed, k),
                ..plan.settings.clone()
            };
            let mut data = library
                .as_mut()
                .filter(|_| these.cross_sections())
                .map(|l| l.replica(k));
            let branch = these.branch(plan.branch, k);
            let (start, initial) = these.starting(start, initial, k)?;
            let run = CoupledRun {
                start: &start,
                initial: &initial,
                ..run
            };
            let (inventories, spectra) =
                self.coupled_replica(&run, edited, &branch, &settings, data.as_mut())?;
            // The whole ensemble runs first; an attribution rerun of the
            // same index draws one source alone and is not it.
            if plan.damage.is_some() && !damage.contains_key(&k) {
                let mut folded = HashMap::new();
                for (&id, held) in damage_data {
                    let mut fold = held.clone();
                    if let Some(d) = data.as_mut() {
                        d.apply(&mut fold)?;
                    }
                    folded.insert(
                        id,
                        yani_transmute::tallied_replica(
                            &fold,
                            &initial[&id].nuclides,
                            inventories.get(&id).map_or(&[][..], Vec::as_slice),
                            &nominal.spectra[&id],
                            &spectra[&id],
                            &plan.source_rates,
                        ),
                    );
                }
                damage.insert(k, folded);
            }
            Ok::<_, BoxError>(inventories)
        });
        self.geometry.materials_mut().clone_from_slice(&end);
        for (id, (ensemble, mut info)) in ensembles? {
            if let Some(l) = &library {
                l.report(id, &mut info);
            }
            results.uncertainty.insert(id, ensemble);
            results.uncertainty_info.insert(id, info);
        }
        Ok(damage)
    }
}

impl Plan<'_> {
    /// Screen `material`'s products on `spectrum`, whose total per source
    /// particle is `per_source`, loading those worth it and what processing
    /// brings in. Returns the nuclides the tallies score, with the report.
    fn screen(
        &self,
        material: &mut Material,
        mut spectrum: MultigroupSpectrum,
        per_source: f64,
        brought: Option<&BTreeSet<String>>,
    ) -> Result<(HashSet<String>, ProductScreening), BoxError> {
        // The shape the collapse takes and the magnitude each step scales it
        // by.
        for m in spectrum.masses.iter_mut() {
            *m /= per_source;
        }
        let steps: Vec<yani_transmute::TransmuteStep> = self
            .timesteps
            .iter()
            .zip(&self.source_rates)
            .map(|(&dt, &rate)| yani_transmute::TransmuteStep {
                dt,
                irradiation: (rate > 0.0).then_some((0, rate * per_source)),
            })
            .collect();
        let screening = yani_transmute::screen_activation_products(
            material,
            &[spectrum],
            &steps,
            self.chain,
            self.branch,
            self.parts,
            None,
            None,
            self.product_threshold,
        )?;
        let mut keep: HashSet<String> = screening.loaded().into_iter().collect();
        if let Some(extra) = brought.filter(|b| !b.is_empty()) {
            yani_transmute::preload_activation_data(
                material,
                self.chain,
                &yani_transmute::activation_mts(self.chain, self.branch),
                None,
                None,
                extra,
            )?;
            keep.extend(extra.iter().cloned());
        }
        // The transport composition is not the screening's to rule on: those
        // nuclides are collided on, not produced.
        keep.extend(material.nuclides.keys().cloned());
        Ok((keep, screening))
    }

    /// Results holding every material's initial state.
    pub fn results(
        &self,
        screenings: HashMap<u32, ProductScreening>,
        receivers: &[Material],
        initial: &HashMap<u32, Material>,
    ) -> TransmutationResults {
        let mut results = TransmutationResults::new(self.timesteps.clone());
        if let Some(terms) = self.processing {
            results.processed = terms.material_ids();
        }
        // Before the first state, so each one is taken apart into the
        // inventory and what the decay data has no record for.
        results.set_configured_chain(self.chain);
        results.product_screening = screenings;
        for receiver in receivers {
            let id = receiver.get_material_id().unwrap_or(0);
            results.add_initial(id, receiver.clone(), vec![0.0; self.timesteps.len()]);
            results.product_screening.insert(id, Default::default());
        }
        for (&id, material) in initial {
            results.add_initial(id, material.clone(), self.source_rates.clone());
        }
        results
    }

    /// Independent mode's uncertainty: resample what the single transport
    /// produced and re-solve the same schedule, per material, independently
    /// of the nominal solve, which is untouched and so bit-identical either
    /// way.
    pub fn resampled_ensembles(
        &self,
        request: &DataUncertainty,
        single: &SingleTransport,
        initial: &HashMap<u32, Material>,
        results: &mut TransmutationResults,
    ) -> Result<(), BoxError> {
        // The cross-material covariance links nuclides across the materials,
        // so it is read from all of them at once, in slot order (each one's
        // draw key): ids would make the order depend on what else the process
        // built.
        let mut resampled: Vec<(u32, &Material, &TransportTallied)> = initial
            .iter()
            .filter_map(|(&id, m)| Some((id, m, single.tallied.get(&id)?)))
            .collect();
        resampled.sort_by_key(|(_, _, tallied)| tallied.draw_key);
        let materials: Vec<&Material> = resampled.iter().map(|(_, m, _)| *m).collect();
        let cross = yani_transmute::transport_cross_material(&materials, self.chain, request)?;
        for (id, material, tallied) in resampled {
            let (ensemble, info) = yani_transmute::transport_replicas(
                material,
                tallied,
                &self.timesteps,
                &self.source_rates,
                self.chain,
                self.parts,
                request,
                &cross,
            )?;
            results.uncertainty.insert(id, ensemble);
            results.uncertainty_info.insert(id, info);
            if let Some(c) = &tallied.statistics {
                results.rate_covariance.insert(id, c.clone());
            }
        }
        Ok(())
    }

    /// Each material's displacement damage, and its replicas': each coupled
    /// one's as it was folded, or each of independent mode's own tallied flux
    /// on every irradiated step, read with the nominal data.
    pub fn add_damage(
        &self,
        request: &DamageRequest,
        mut data: HashMap<u32, Material>,
        nominal: &Nominal,
        single: Option<&SingleTransport>,
        mut coupled: ReplicaDamage,
        results: &mut TransmutationResults,
    ) -> Result<(), BoxError> {
        for id in self.ids() {
            let spectra = &nominal.spectra[&id];
            let replicas: Vec<TalliedReplica> = match single {
                Some(single) => single
                    .tallied
                    .get(&id)
                    .and_then(|t| t.replicas.as_ref())
                    .map_or(&[][..], |t| &t.spectra)
                    .iter()
                    .map(|own| {
                        let own = |s: &Option<_>| s.as_ref().map(|_| own.clone());
                        TalliedReplica::flux(spectra.iter().map(own).collect())
                    })
                    .collect(),
                None => (0..coupled.len() as u64)
                    .map(|k| {
                        coupled
                            .get_mut(&k)
                            .and_then(|r| r.remove(&id))
                            .unwrap_or_default()
                    })
                    .collect(),
            };
            let damage = yani_transmute::tallied_displacement_damage(
                data.get_mut(&id).expect("loaded for every material"),
                &results.materials[&id],
                spectra,
                &self.timesteps,
                &self.source_rates,
                request,
                results
                    .uncertainty
                    .get(&id)
                    .map(|e| (e, replicas.as_slice())),
            )
            .map_err(|e| format!("material {id}: {e}"))?;
            results.displacement_damage.insert(id, damage);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yani_transmute::ScheduleStep;

    /// A sphere of iron with a volume, no nuclear data read.
    fn model(transmutable: bool) -> Model {
        use crate::geo::{BoundaryType, HalfspaceType, Region, Surface};
        let mut iron =
            Material::new([("Fe56".into(), 1.0)].into(), "atom", "g/cc", Some(7.874)).unwrap();
        iron.set_material_id(1);
        iron.transmutable = transmutable;
        iron.volume = Some(4188.79);
        let sphere = Surface::sphere(0.0, 0.0, 0.0, 10.0, Some(1), Some(BoundaryType::Vacuum));
        let region = Region::new_from_halfspace(HalfspaceType::Below(Arc::new(sphere)));
        let cell = crate::geometry::cell::Cell::new(Some(1), region, None, Some(0));
        let geometry = crate::geometry::Geometry::new(vec![cell], vec![Arc::new(iron)]).unwrap();
        Model::new(geometry, vec![], vec![])
    }

    /// The refusal of a run at `rates`, `None` when it is planned.
    fn refusal(
        model: &Model,
        method: &str,
        rates: &[f64],
        uncertainty: Option<&DataUncertainty>,
        processing: Option<&yani_transmute::Processing>,
    ) -> Option<String> {
        let step = |&rate: &f64| ScheduleStep {
            rate,
            dt: 1.0,
            is_pulse: rate > 0.0,
        };
        let schedule = Schedule::new(rates.iter().map(step).collect()).unwrap();
        Plan::new(
            model,
            method,
            &schedule,
            &Default::default(),
            &Default::default(),
            Default::default(),
            &Default::default(),
            uncertainty,
            yani_transmute::DEFAULT_PRODUCT_THRESHOLD,
            processing,
            None,
        )
        .err()
        .map(|e| e.to_string())
    }

    #[test]
    fn a_run_that_cannot_work_is_refused_before_transport() {
        let iron = model(true);
        for method in ["coupled", "independent"] {
            assert_eq!(refusal(&iron, method, &[1.0, 0.0], None, None), None);
        }
        // Cooling alone needs no transport, which independent mode runs first.
        assert_eq!(refusal(&iron, "coupled", &[0.0], None, None), None);
        let refused = |e: Option<String>, what: &str| {
            let e = e.expect("refused");
            assert!(e.contains(what), "{e}");
        };
        refused(
            refusal(&iron, "independent", &[0.0], None, None),
            "at least one source_rate > 0",
        );
        refused(
            refusal(&iron, "both", &[1.0], None, None),
            "\"independent\" or \"coupled\", got \"both\"",
        );
        refused(
            refusal(&model(false), "coupled", &[1.0], None, None),
            "no material in the geometry is transmutable",
        );
        refused(
            refusal(
                &iron,
                "coupled",
                &[1.0],
                Some(&Default::default()),
                Some(&Default::default()),
            ),
            "not yet supported together with processing",
        );
    }

    /// The composition a step hands to the next transport keeps the material's
    /// thermal scattering tables, and so scatters as the one it replaces.
    #[test]
    fn a_step_keeps_the_thermal_scattering_tables() {
        use std::collections::BTreeMap;
        use yamc_materials::material::BoundThermal;
        use yamc_nuclide::thermal_scattering::{Inelastic, ThermalTable, ThermalTemperature};
        let temperature = ThermalTemperature {
            kelvin: 294.0,
            kt: 8.617333262e-5 * 294.0,
            inelastic: Inelastic {
                energy: vec![1e-5, 4.0],
                xs: vec![80.0, 80.0],
                distributions: Vec::new(),
                n_mu: 16,
            },
            elastic: None,
        };
        let mut model = model(true);
        let mut iron = (*model.geometry.materials()[0]).clone();
        iron.set_temperature("294");
        let paths = [("Fe56".to_string(), "tests/Fe56.arrow".to_string())];
        iron.read_nuclear_data(&paths.into(), None).unwrap();
        iron.set_s_alpha_beta(vec![("c_Fe56".into(), 1.0)]).unwrap();
        iron.thermal = vec![BoundThermal {
            table: Arc::new(ThermalTable {
                name: "c_Fe56".into(),
                bound_nuclides: vec!["Fe56".into()],
                atomic_weight_ratio: 55.45,
                energy_max: 4.0,
                available: vec![("294K".into(), 294.0)],
                temperatures: BTreeMap::from([("294K".into(), temperature)]),
            }),
            fraction: 1.0,
            nuclides: vec!["Fe56".into()],
            kelvin: 294.0,
        }];
        iron.calculate_macroscopic_xs(&model.transport_mt_filter(), true);
        let total = |m: &Material| m.macro_xs_by_mt(1, 0.0253, None);
        let before = total(&iron);
        let density = iron.get_atoms_per_barn_cm().unwrap();
        let bound = 80.0 * density["Fe56"];
        assert!(before > bound, "{before} holds the table's {bound}");
        // As the stepper returns a step: without the data.
        let stepped = Material::from_nuclide_densities_without_data(density, &iron);
        assert_eq!(stepped.s_alpha_beta(), iron.s_alpha_beta());
        assert!(stepped.thermal.is_empty());
        model.store_transmutable(&[0], iron);
        model
            .update_transport_material(0, 1, &[0], stepped, false, &mut |_| Ok(false))
            .unwrap();
        assert_eq!(total(&model.geometry.materials()[0]), before);
    }
}
