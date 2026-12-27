//! Shutdown dose rate over a machine that changes along its schedule (N1S).
//!
//! The machine is one model. Its geometry may hold bodies
//! ([`crate::geometry::body`]), and each step of the schedule puts it in a
//! configuration: where each body sits, or whether it is there at all. A
//! step irradiates (a pulse, with a source and a rate) or not (a cooldown),
//! and every step is observed at its end.
//!
//! The calculation is one transport run. A history is one source neutron per
//! *irradiation stage* (a distinct pair of configuration and source among the
//! pulses), each transported in its stage's configuration with decay photons
//! on (N1S). A decay photon is not transported where it is made. For every
//! *observation view* (a configuration some step is observed in), its emitter
//! is carried to where it decays in that configuration (`decay_site`) and a
//! copy of the photon is transported from there, in that configuration. Each
//! copy is tagged with its class: (irradiation stage, observation view,
//! parent radionuclide).
//!
//! The dose at the end of step `s` is
//! `D(s) = sum_{c,p} TCF_{c,p}(s) x_{c,v(s),p}`, over the irradiation stages
//! `c` and parents `p`, where `x_{c,v,p}` is the tally of class `(c, v, p)`'s
//! copies, `v(s)` is the view step `s` is observed in, and `TCF_{c,p}(s)` is
//! parent `p`'s time correction factor at the end of step `s` under stage
//! `c`'s pulses alone. Each history's own `D_i(s)` is formed at the end of
//! the history (a [`ClassFold`] on its scores), and the statistics are those
//! of `D_i(s)` over the histories. So the standard error covers the neutron
//! and the photon transport, and every correlation one history carries:
//! between parents, irradiation stages and views. Nothing is stored between
//! irradiation and observation, so memory does not grow with the run.
//!
//! For a machine that never changes this is the single-model N1S estimator:
//! `use_decay_photons` with a `parent_nuclides` tally, time-corrected, has
//! the same expectation and the same standard error. Every copy of one decay
//! photon draws from the same random-number streams (its collisions from the
//! photon's own seed, its flights from one derived from it), so the copies in
//! several views see common random numbers, and the difference between two
//! configurations is estimated with less noise than independent runs give.
//!
//! What scores is what a `parent_nuclides` tally of single-model N1S scores:
//! the decay photons and the copies they bank of themselves (weight-window
//! splits). The photons a decay photon makes (fluorescence, annihilation,
//! bremsstrahlung) carry no parent there, so they are not transported here,
//! and neither are the prompt photons of the irradiation. The neutrons score
//! nothing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use yamc_nuclide::config::ChainUse;
use yamc_nuclide::nuclide_registry::{NuclideId, NuclideRegistry};
use yamc_particle::particle::{Particle, ParticleType, NO_CELL};
use yamc_physics::photon::decay_photon_production::DecayPhotonNuclideData;
use yamc_physics::util::bank::ParticleBank;
use yamc_source::source::{ParticleSource, SourceSelector};
use yamc_tallies::filter::Filter;
use yamc_tallies::welford::{ClassFold, WelfordTallyStats};
use yamc_tallies::{ParentNuclideFilter, Tally};

use crate::geometry::backend::GeometryKind;
use crate::geometry::body::{Motion, Placement};
use crate::model::{Model, TransportSettings};
use crate::shutdown_dose_windows::DoseWindows;
use crate::variance_reduction::{VarianceReduction, WeightWindowBounds};
use yani_transmute::uncertainty::DataUncertainty;

/// Where the named bodies sit in one configuration, each relative to where
/// it was built (its placement in the model's configuration 0): a rigid
/// move, or `None` for taken out. A body not named stays where it was built.
pub type Layout = BTreeMap<String, Option<Placement>>;

/// One schedule step: a source `rate` (n/s, 0 for cooling) held for
/// `duration` (s), the machine in configuration `configuration`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    pub rate: f64,
    pub duration: f64,
    /// Index into the configurations ([`Layout`]s).
    pub configuration: usize,
    /// For a pulse, the index of the sources it irradiates with; `None` for
    /// the model's own.
    pub source: Option<usize>,
}

/// The time-corrected dose of one tally, one row per schedule step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DoseTally {
    pub mean: Vec<Vec<f64>>,
    pub standard_deviation: Vec<Vec<f64>>,
    /// Radionuclide -> its share of `mean`.
    pub by_nuclide: BTreeMap<String, Vec<Vec<f64>>>,
    /// The relative variance of the variance of each step's bins, as
    /// `mean` (empty when the run kept no per-bin moments, and for R2S).
    pub variance_of_variance: Vec<Vec<f64>>,
    /// The nuclear-data standard deviation of `mean`, as `mean`, when the
    /// run drew the data.
    pub data_standard_deviation: Option<Vec<Vec<f64>>>,
    /// The part of `standard_deviation` from the noise of the neutron
    /// transport that made the activation, as `mean`: R2S's, when it carried
    /// the activation's groups. `standard_deviation` holds it and the photon
    /// transport's in quadrature.
    pub activation_standard_deviation: Option<Vec<Vec<f64>>>,
}

/// What [`simulate_decay_photons`] returns.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShutdownDose {
    /// Elapsed time (s) at the end of each step.
    pub times: Vec<f64>,
    /// One per input tally, in order.
    pub tallies: Vec<DoseTally>,
    /// The radionuclides whose decay photons scored, sorted.
    pub radionuclides: Vec<String>,
    /// The source histories run (each one source neutron per irradiation
    /// stage); 0 for R2S.
    pub histories: u64,
    /// What the weight windows did in the run, when it had windows (see
    /// [`Model::last_weight_window_counts`]).
    pub weight_window_counts: Option<yamc_physics::util::bank::WeightWindowCounts>,
    /// What the run found (see [`crate::ww_diagnose::check_dose_run`]): what
    /// the windows did, and per tally the steps a few histories carry.
    pub findings: Vec<crate::ww_diagnose::Finding>,
    /// What the nuclear-data draws covered, when the run drew them.
    pub data_uncertainty: Option<DoseDataUncertainty>,
}

/// What a shutdown dose's nuclear-data draws covered.
#[derive(Debug, Clone, PartialEq)]
pub struct DoseDataUncertainty {
    /// Replicas drawn.
    pub samples: usize,
    /// The sources drawn (`cross_sections`, `half_life`, ...).
    pub sources: Vec<String>,
    /// What is held at nominal, and why.
    pub not_perturbed: Vec<String>,
    /// Half-lives drawn.
    pub half_lives_perturbed: Vec<String>,
}

/// `model` with its geometry's configurations set from `layouts`, in order
/// (configuration `i` is `layouts[i]`).
pub(crate) fn configure(model: &Model, layouts: &[Layout]) -> Result<Model, String> {
    if layouts.is_empty() {
        return Err("a schedule needs at least one configuration".into());
    }
    let mut model = model.clone();
    match &mut model.geometry {
        GeometryKind::Csg(g) => {
            let built: Vec<Option<Placement>> =
                g.bodies.iter().map(|b| b.placement(0).copied()).collect();
            let mut resolved = Vec::with_capacity(layouts.len());
            for layout in layouts {
                let mut placements = built.clone();
                for (name, step) in layout {
                    let b = g.body_index(name).ok_or_else(|| {
                        let names: Vec<&str> =
                            g.bodies.iter().filter_map(|b| b.name.as_deref()).collect();
                        format!(
                            "a layout moves body '{name}', but the geometry has no body of \
                             that name (its bodies: {names:?})"
                        )
                    })?;
                    placements[b] = match step {
                        None => None,
                        Some(m) => Some(m.after(&built[b].ok_or_else(|| {
                            format!("body '{name}' is not in the model as built, so it cannot move")
                        })?)),
                    };
                }
                resolved.push(placements);
            }
            g.set_configurations(resolved)?;
        }
        #[cfg(feature = "mesh")]
        GeometryKind::Mesh(_) => {
            if layouts.len() > 1 || layouts.iter().any(|l| !l.is_empty()) {
                return Err("a mesh geometry has no bodies to move; give no layouts".into());
            }
        }
    }
    Ok(model)
}

/// A decay-photon emitter as it was made: where, in which configuration, by
/// which irradiation stage and which radionuclide emits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Emitter {
    /// The cell it was made in (index into the geometry's cells).
    pub cell: usize,
    pub position: [f64; 3],
    /// The direction its photon was emitted in.
    pub direction: [f64; 3],
    /// The configuration it was made in.
    pub configuration: usize,
    /// The irradiation stage that made it, whose pulses set its history.
    pub stage: usize,
    /// Its radionuclide (index into the run's parents), whose decay chain
    /// sets when it decays.
    pub parent: usize,
}

/// Where `emitter` decays, and the direction its photon then has, when the
/// machine is observed in configuration `to`; `None` when it is not there
/// (its body is taken out, or a body fills its host).
///
/// The one place that says where activation goes between production and
/// decay:
/// - a cell fixed in the geometry (not part of a body): where it was made;
/// - a cell of a body: moved with the body, by `T_to . T_from^-1`;
/// - a host cell where a body now is: displaced by the body, to a uniform
///   point of the host free of bodies in `to` (drawn from `rng`), as the
///   activity of a well-mixed gas or liquid filling the host would be.
///   The activity is kept. A host so full of bodies that
///   [`DISPLACE_DRAWS`] draws in its bounding box find no free point drops
///   the copy.
///
/// Every decay photon of a shutdown dose run and every R2S source photon
/// goes through here, so another kind of emitter is added here alone. A
/// fluid cell on a flow path, say, would decay somewhere along the path,
/// sampled from the atom's age at decay. That age follows from
/// `emitter.parent`'s decay chain and from the time between
/// `emitter.stage`'s pulses and the step observed, so the copies of such an
/// emitter would be made per observed step (each step its own view) rather
/// than per configuration, with the position sampled on the photon's own
/// stream.
pub(crate) fn decay_site<R: rand::Rng + ?Sized>(
    geometry: &GeometryKind,
    emitter: &Emitter,
    to: usize,
    rng: &mut R,
) -> Option<([f64; 3], [f64; 3])> {
    match geometry.motion(emitter.cell, emitter.configuration, to) {
        Motion::Fixed if displaced(geometry, emitter, to) => Some((
            free_point(geometry, emitter.cell, to, rng)?,
            emitter.direction,
        )),
        Motion::Fixed => Some((emitter.position, emitter.direction)),
        Motion::Rigid(m) => Some((m.apply(emitter.position), m.rotate(emitter.direction))),
        Motion::Absent => None,
    }
}

/// Draws in a host cell's bounding box to find a point free of bodies for a
/// displaced emitter (`decay_site`) before its copy is dropped: enough for
/// any host whose free space is over 1e-3 of its box, which only a host
/// nearly filled by its bodies is not.
const DISPLACE_DRAWS: usize = 10_000;

/// Whether a body of configuration `to` occupies the site of `emitter`,
/// made in a host cell: a body cannot enter any other cell (it stays in
/// its host, clipped by the host's surfaces if it sticks out).
fn displaced(geometry: &GeometryKind, emitter: &Emitter, to: usize) -> bool {
    use crate::geometry::body::BodyRole;
    let cells = geometry.cells();
    if to == emitter.configuration
        || !matches!(cells[emitter.cell].body_role, Some(BodyRole::Host { .. }))
    {
        return false;
    }
    let [x, y, z] = emitter.position;
    geometry
        .find_cell_index_in((x, y, z), to)
        .is_some_and(|c| matches!(cells[c].body_role, Some(BodyRole::Member { .. })))
}

/// A uniform point of host cell `cell` free of bodies in configuration
/// `to`, or `None` after [`DISPLACE_DRAWS`] draws in its bounding box.
fn free_point<R: rand::Rng + ?Sized>(
    geometry: &GeometryKind,
    cell: usize,
    to: usize,
    rng: &mut R,
) -> Option<[f64; 3]> {
    use rand::RngExt;
    let b = match geometry {
        GeometryKind::Csg(g) => g.cell_bounds_in(cell, to)?,
        // A mesh geometry has no hosts.
        #[cfg(feature = "mesh")]
        GeometryKind::Mesh(_) => return None,
    }
    .intersection(&geometry.bounding_box());
    if !b.is_finite() || b.volume() <= 0.0 {
        return None;
    }
    (0..DISPLACE_DRAWS)
        .map(|_| {
            std::array::from_fn(|k| {
                b.lower_left[k] + rng.random::<f64>() * (b.upper_right[k] - b.lower_left[k])
            })
        })
        .find(|&[x, y, z]: &[f64; 3]| geometry.find_cell_index_in((x, y, z), to) == Some(cell))
}

/// What a schedule answers to a model whose source is a recorded one.
pub(crate) const NO_SURFACE_SOURCE: &str = "a surface source does not support decay photons: \
    irradiate with neutron sources";

/// An irradiation stage: one source neutron per history, from `sources`, in
/// configuration `configuration`.
pub(crate) struct IrradiationStage {
    pub configuration: usize,
    pub sources: Vec<ParticleSource>,
    selector: SourceSelector,
}

/// A schedule laid out for the run: its irradiation stages and views.
pub(crate) struct DosePlan {
    pub stages: Vec<IrradiationStage>,
    /// The configuration of each observation view.
    pub views: Vec<usize>,
    /// Per step: its irradiation stage (pulses only) and its view.
    stage_of_step: Vec<Option<usize>>,
    view_of_step: Vec<usize>,
    durations: Vec<f64>,
    rates: Vec<f64>,
    chain: Arc<std::collections::HashMap<String, yani::ChainNuclide>>,
}

/// The classes of a run: one per (irradiation stage, view, parent), each
/// with its time correction factor on the rows (steps) its view observes.
pub(crate) struct DoseClasses {
    n_views: usize,
    n_parents: usize,
    pub coeffs: Arc<Vec<Vec<(u32, f64)>>>,
}

impl DoseClasses {
    #[inline]
    pub(crate) fn class(&self, stage: usize, view: usize, parent: usize) -> u32 {
        ((stage * self.n_views + view) * self.n_parents + parent) as u32
    }

    /// Whether class `k` has a nonzero factor at any step.
    #[inline]
    pub(crate) fn scores(&self, k: u32) -> bool {
        !self.coeffs[k as usize].is_empty()
    }
}

/// What a shutdown dose run does beyond transporting the schedule: its
/// weight windows, and on a generation pass the importances it estimates.
#[derive(Debug, Clone, Default)]
pub(crate) struct DoseRunOptions<'a> {
    /// Windows per particle and configuration, with the step weights of the
    /// copies' class factors (see [`crate::shutdown_dose_windows`]).
    pub windows: Option<&'a DoseWindows>,
    /// The step weights of the class factors, when no windows give them:
    /// an importance pass credits a copy's ledger with the weight it counts
    /// for.
    pub step_weights: Option<Vec<f64>>,
    /// On an importance pass, per tally, the weight of each folded bin
    /// (`steps x bins`) a classed score is credited with what it adds to.
    pub credit: Option<Vec<Option<Vec<f64>>>>,
    /// Copies of each decay photon per view, sharing its weight: more
    /// photons for an importance pass to estimate theirs from (1 otherwise).
    /// Only the first counts towards a window bin's entries, so a bin is
    /// judged by the decay photons that entered it.
    pub photon_copies: u32,
    /// The nuclear-data draws, with their fixed sample count: each replica's
    /// half-lives and photon normalisations fold its classes with time
    /// correction factors of its own (the run's replica weights carry its
    /// cross sections).
    pub data: Option<yani_transmute::uncertainty::DataUncertainty>,
    /// A pass of a generation: what `windows` did is counted
    /// ([`Model::last_weight_window_counts`], for the generation's report)
    /// but not checked (they are the generation's stand-ins, not its
    /// result).
    pub generation: bool,
}

impl DosePlan {
    /// The number of configurations the plan's stages and views use.
    pub(crate) fn n_configurations(&self) -> usize {
        self.stages
            .iter()
            .map(|s| s.configuration)
            .chain(self.views.iter().copied())
            .max()
            .map_or(0, |c| c + 1)
    }

    /// The configuration each step of the schedule is observed in.
    pub(crate) fn step_configurations(&self) -> Vec<usize> {
        self.view_of_step.iter().map(|&v| self.views[v]).collect()
    }

    /// The configurations of the irradiation stages, each once, in order.
    pub(crate) fn stage_configurations(&self) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::new();
        for s in &self.stages {
            if !out.contains(&s.configuration) {
                out.push(s.configuration);
            }
        }
        out
    }

    /// `n` source neutrons of each irradiation stage, in its configuration,
    /// sampled on a stream of their own.
    pub(crate) fn stage_births(&self, model: &Model, n: usize) -> Vec<Vec<Particle>> {
        let mut rng = crate::util::fast_rng::FastRng::new(0x5EED_D05E);
        self.stages
            .iter()
            .map(|st| {
                (0..n)
                    .map(|_| {
                        let mut p = model.sample_from(&st.sources, &st.selector, &mut rng);
                        p.configuration = st.configuration as u16;
                        p
                    })
                    .collect()
            })
            .collect()
    }

    /// Lay out `steps` over `model` (already configured) and its pulses'
    /// `sources`.
    fn new(model: &Model, sources: &[Vec<ParticleSource>], steps: &[Step]) -> Result<Self, String> {
        if model.surface_source.is_some() {
            return Err(NO_SURFACE_SOURCE.into());
        }
        let mut stages: Vec<IrradiationStage> = Vec::new();
        let mut keys: Vec<(usize, Option<usize>)> = Vec::new();
        let mut views: Vec<usize> = Vec::new();
        let mut stage_of_step = Vec::with_capacity(steps.len());
        let mut view_of_step = Vec::with_capacity(steps.len());
        for s in steps {
            let v = match views.iter().position(|&c| c == s.configuration) {
                Some(v) => v,
                None => {
                    views.push(s.configuration);
                    views.len() - 1
                }
            };
            view_of_step.push(v);
            if s.rate == 0.0 {
                stage_of_step.push(None);
                continue;
            }
            let key = (s.configuration, s.source);
            let c = match keys.iter().position(|k| *k == key) {
                Some(c) => c,
                None => {
                    let list = match s.source {
                        Some(i) => sources.get(i).ok_or_else(|| {
                            format!("a pulse names source set {i}, which does not exist")
                        })?,
                        None => &model.sources,
                    };
                    if list.is_empty() {
                        return Err("a pulse irradiates with no source: give the pulse a \
                                    source, or the model one"
                            .into());
                    }
                    if list
                        .iter()
                        .any(|s| s.particle_type() != ParticleType::Neutron)
                    {
                        return Err("a pulse's sources must be neutron sources".into());
                    }
                    keys.push(key);
                    stages.push(IrradiationStage {
                        configuration: s.configuration,
                        selector: SourceSelector::new(list),
                        sources: list.clone(),
                    });
                    stages.len() - 1
                }
            };
            stage_of_step.push(Some(c));
        }
        let chain = yani_transmute::load_configured_chain(ChainUse::Activation)
            .map_err(|e| format!("Failed to load transmutation chain for decay photons: {e}"))?
            .chain;
        Ok(Self {
            stages,
            views,
            stage_of_step,
            view_of_step,
            durations: steps.iter().map(|s| s.duration).collect(),
            rates: steps.iter().map(|s| s.rate).collect(),
            chain,
        })
    }

    /// The classes over `parents`: each stage's time correction factors,
    /// from its own pulses, on the steps of each view.
    fn classes(&self, parents: &[String]) -> Result<DoseClasses, String> {
        let tcfs = self
            .stage_rates()
            .iter()
            .map(|rates| {
                yani_decay::time_correction_factors(parents, &self.durations, rates, &self.chain)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(DoseClasses {
            n_views: self.views.len(),
            n_parents: parents.len().max(1),
            coeffs: Arc::new(self.coeffs(parents, &tcfs)),
        })
    }

    /// Per irradiation stage, the source rate of each step: its own pulses'
    /// rates, 0 elsewhere.
    fn stage_rates(&self) -> Vec<Vec<f64>> {
        (0..self.stages.len())
            .map(|c| {
                self.rates
                    .iter()
                    .zip(&self.stage_of_step)
                    .map(|(&r, &st)| if st == Some(c) { r } else { 0.0 })
                    .collect()
            })
            .collect()
    }

    /// The classes' coefficients over `parents` from each stage's time
    /// correction factors, on the steps of each view.
    fn coeffs(
        &self,
        parents: &[String],
        tcfs: &[std::collections::HashMap<String, Vec<f64>>],
    ) -> Vec<Vec<(u32, f64)>> {
        let (n_views, n_parents) = (self.views.len(), parents.len().max(1));
        let mut coeffs = vec![Vec::new(); self.stages.len() * n_views * n_parents];
        for (c, tcf) in tcfs.iter().enumerate() {
            for (p, name) in parents.iter().enumerate() {
                let f = &tcf[name];
                for (s, &v) in self.view_of_step.iter().enumerate() {
                    if f[s + 1] != 0.0 {
                        coeffs[(c * n_views + v) * n_parents + p].push((s as u32, f[s + 1]));
                    }
                }
            }
        }
        coeffs
    }

    /// Everything the transport loop needs. The parents are the decay-photon
    /// tags the run's N1S data `decay_data` (indexed by nuclide id) can stamp
    /// on a photon, as `registry` interned them.
    pub(crate) fn setup<'a>(
        &'a self,
        registry: &NuclideRegistry,
        decay_data: &[Vec<DecayPhotonNuclideData>],
        tallies: &[&Tally],
        options: &DoseRunOptions<'a>,
    ) -> Result<DoseSetup<'a>, String> {
        let targets: BTreeSet<u16> = decay_data
            .iter()
            .flatten()
            .flat_map(|d| d.channels.iter().map(|ch| ch.target_id.get()))
            .collect();
        let mut parent_of_id = vec![NO_PARENT; registry.len()];
        let parents: Vec<String> = targets
            .into_iter()
            .enumerate()
            .map(|(p, id)| {
                parent_of_id[id as usize - 1] = p as u32;
                registry
                    .name(NuclideId::new(id).expect("a nuclide id is nonzero"))
                    .to_string()
            })
            .collect();
        let classes = self.classes(&parents)?;
        // Each replica's classes folded with its own drawn decay data.
        let (replica_coeffs, data_uncertainty) = match &options.data {
            Some(data) => {
                let ensemble = yani_transmute::n1s_uncertainty::time_correction_factor_ensemble(
                    &parents,
                    &self.durations,
                    &self.stage_rates(),
                    &self.chain,
                    data,
                )?;
                // No decay data drawn: every replica folds with the nominal
                // factors.
                let coeffs = (!ensemble.replicas.is_empty()).then(|| {
                    Arc::new(
                        ensemble
                            .replicas
                            .iter()
                            .map(|tcfs| self.coeffs(&parents, tcfs))
                            .collect::<Vec<_>>(),
                    )
                });
                let mut sources = ensemble.sources.clone();
                sources.insert(0, "cross_sections".into());
                let info = DoseDataUncertainty {
                    samples: data.samples.unwrap_or_default(),
                    sources,
                    not_perturbed: ensemble.not_perturbed.clone(),
                    half_lives_perturbed: ensemble.half_lives_perturbed.iter().cloned().collect(),
                };
                (coeffs, Some(info))
            }
            None => (None, None),
        };
        let folds = tallies
            .iter()
            .map(|t| {
                let fold =
                    ClassFold::new(t.num_bins(), self.rates.len(), Arc::clone(&classes.coeffs))?;
                match &replica_coeffs {
                    Some(c) => fold.with_replica_coeffs(Arc::clone(c)),
                    None => Ok(fold),
                }
                .map(Arc::new)
            })
            .collect::<Result<_, _>>()?;
        // Each class's factor: what its copies' weight counts for against
        // the photon windows (and on the ledger of an importance pass).
        let step_weights = options.step_weights.as_deref().or(options
            .windows
            .map(|w| w.step_weights.as_slice())
            .filter(|u| !u.is_empty()));
        let class_factors = match step_weights {
            Some(u) => {
                if u.len() != self.rates.len() {
                    return Err(format!(
                        "{} step weights for a schedule of {} steps",
                        u.len(),
                        self.rates.len()
                    ));
                }
                classes
                    .coeffs
                    .iter()
                    .map(|c| c.iter().map(|&(s, tcf)| tcf * u[s as usize]).sum())
                    .collect()
            }
            None => Vec::new(),
        };
        let class_credit = options.credit.as_ref().map(|weights| {
            Arc::new(yamc_tallies::importance::ClassCredit {
                coeffs: Arc::clone(&classes.coeffs),
                tallies: tallies
                    .iter()
                    .zip(weights)
                    .map(|(t, w)| w.as_ref().map(|w| (t.num_bins(), w.clone())))
                    .collect(),
            })
        });
        Ok(DoseSetup {
            plan: self,
            parents,
            parent_of_id,
            classes,
            folds,
            class_factors,
            class_credit,
            windows: options.windows,
            photon_copies: options.photon_copies.max(1),
            data_uncertainty,
        })
    }
}

/// [`DoseSetup::parent_of_id`] of a nuclide id no decay photon carries.
const NO_PARENT: u32 = u32::MAX;

/// The streams a decay photon's copies derive from its own seed: its flights
/// take `u32::MAX` (see `Model::run_staged`), the roulette at birth
/// [`BIRTH_ROULETTE`], the importance pass's extra copies those below
/// [`BIRTH_STREAMS`], the aim at birth [`BIRTH_AIM`], the parts of a split
/// at birth the million below it, and the point a body displaces it to
/// [`BIRTH_DISPLACE`], below those. Secondaries a walk banks count up from
/// 0.
const BIRTH_ROULETTE: u32 = u32::MAX - 1;
const BIRTH_STREAMS: u32 = u32::MAX - 2;
const BIRTH_SPLIT_FIRST: u32 = u32::MAX - 1_000_000;
pub(crate) const BIRTH_AIM: u32 = BIRTH_SPLIT_FIRST;
const BIRTH_DISPLACE: u32 = BIRTH_SPLIT_FIRST - 1_000_000;

/// What aims a decay photon's copy where it is born (see
/// [`DoseSetup::emit_copies`]): given the copy, the configuration of its view
/// and a stream of the copy's own.
pub(crate) type AimAtBirth<'a> =
    &'a mut dyn FnMut(&mut Particle, usize, &mut crate::util::fast_rng::FastRng);

/// A [`DosePlan`] set up for one run.
pub(crate) struct DoseSetup<'a> {
    pub plan: &'a DosePlan,
    /// The radionuclides (decay-photon tags) decay photons can carry, in
    /// nuclide id order.
    pub parents: Vec<String>,
    /// Index into `parents` of nuclide id `i + 1`, [`NO_PARENT`] for one no
    /// decay photon carries.
    pub parent_of_id: Vec<u32>,
    pub classes: DoseClasses,
    /// One per tally.
    pub folds: Vec<Arc<ClassFold>>,
    /// Per class, what a copy's weight counts for against the windows;
    /// empty for 1.
    class_factors: Vec<f64>,
    /// On an importance pass, how a copy's scores are credited.
    pub class_credit: Option<Arc<yamc_tallies::importance::ClassCredit>>,
    /// Windows per particle and configuration.
    windows: Option<&'a DoseWindows>,
    /// Copies of each decay photon per view (see [`DoseRunOptions`]).
    photon_copies: u32,
    /// What the nuclear-data draws covered, when the run draws them.
    data_uncertainty: Option<DoseDataUncertainty>,
}

impl DoseSetup<'_> {
    /// The source neutron of irradiation stage `stage`.
    pub(crate) fn source_particle<R: rand::Rng + ?Sized>(
        &self,
        model: &Model,
        stage: usize,
        rng: &mut R,
    ) -> Particle {
        let st = &self.plan.stages[stage];
        let mut p = model.sample_from(&st.sources, &st.selector, rng);
        p.configuration = st.configuration as u16;
        p
    }

    /// What a copy of class `class` weighs against the windows, per unit of
    /// its weight (1 for a particle without a class, or a run without class
    /// factors).
    #[inline]
    pub(crate) fn factor(&self, class: u32) -> f64 {
        self.class_factors
            .get(class as usize)
            .copied()
            .unwrap_or(1.0)
    }

    /// The windows of the walks in each configuration of the run, `[neutron
    /// walks, photon walks]`; empty without windows per configuration. A
    /// neutron walk sees only the neutron window: the photons it makes are
    /// not transported themselves (their copies are, see
    /// [`Self::emit_copies`]), so they are not checked at birth.
    pub(crate) fn walk_windows(&self) -> Vec<[Vec<&WeightWindowBounds>; 2]> {
        let Some(w) = self.windows else {
            return Vec::new();
        };
        (0..self.plan.n_configurations())
            .map(|c| {
                [
                    w.window(ParticleType::Neutron, c).into_iter().collect(),
                    w.window(ParticleType::Photon, c).into_iter().collect(),
                ]
            })
            .collect()
    }

    /// Put into `bank` a copy of decay photon `photon` (made by irradiation
    /// stage `stage`) for every view it scores in, where its emitter decays
    /// there, each on the photon's own stream `seed`.
    ///
    /// With windows, each copy is first aimed where it is born by `aim`
    /// (given the copy, its view's configuration and a stream of the copy's
    /// own), then meets its view's photon window there, its weight counting
    /// for its class's factor: split (each part on a stream of its own,
    /// shared by the views) or rouletted (on a draw shared by the views)
    /// before it flies. With more than one
    /// [`DoseRunOptions::photon_copies`], each copy is that many, sharing
    /// its weight; on an importance pass (`importance`) all but the first
    /// of them enter the ledger uncounted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_copies(
        &self,
        geometry: &GeometryKind,
        photon: &Particle,
        parent: NuclideId,
        stage: usize,
        seed: u32,
        bank: &mut ParticleBank,
        mut importance: Option<&mut yamc_tallies::importance::ImportanceState>,
        mut aim: Option<AimAtBirth<'_>>,
    ) {
        let parent = match self.parent_of_id.get(parent.get() as usize - 1) {
            Some(&p) if p != NO_PARENT => p as usize,
            _ => return,
        };
        let from = photon.configuration as usize;
        let cell = if photon.current_cell_index != NO_CELL {
            photon.current_cell_index as usize
        } else {
            let p = photon.position;
            match geometry.find_cell_index_in((p[0], p[1], p[2]), from) {
                Some(c) => c,
                None => return,
            }
        };
        let emitter = Emitter {
            cell,
            position: photon.position,
            direction: photon.direction,
            configuration: from,
            stage,
            parent,
        };
        let m = self.photon_copies;
        // Every view draws a displaced emitter's point from the same stream,
        // so its copies keep sharing their random numbers.
        let displace_seed = yamc_rng::expand_seed(yamc_rng::secondary_seed(seed, BIRTH_DISPLACE));
        // Each copy banked starts a lineage of its own; parts split from it
        // at birth are counted as split copies.
        let (banked, splits) = (bank.len(), bank.ww_splits());
        for (v, &to) in self.plan.views.iter().enumerate() {
            let class = self.classes.class(emitter.stage, v, emitter.parent);
            if !self.classes.scores(class) {
                continue;
            }
            let mut displace_rng = crate::util::fast_rng::FastRng::new(displace_seed);
            let Some((position, direction)) = decay_site(geometry, &emitter, to, &mut displace_rng)
            else {
                continue;
            };
            let mut copy = photon.clone();
            if to != from {
                copy.position = position;
                copy.direction = direction;
                copy.current_cell_index = NO_CELL;
                copy.previous_cell_index = NO_CELL;
                copy.configuration = to as u16;
            }
            copy.decay_class = class;
            copy.weight /= f64::from(m);
            let window = self
                .windows
                .and_then(|w| w.window(ParticleType::Photon, to));
            for j in 0..m {
                let mut copy_j = copy.clone();
                let seed_j = if j == 0 {
                    seed
                } else {
                    if let Some(state) = importance.as_deref_mut() {
                        copy_j.importance_entry = state.uncounted(copy_j.importance_entry);
                    }
                    yamc_rng::secondary_seed(seed, BIRTH_STREAMS - j)
                };
                if let Some(aim) = aim.as_mut() {
                    let mut rng = crate::util::fast_rng::FastRng::new(yamc_rng::expand_seed(
                        yamc_rng::secondary_seed(seed_j, BIRTH_AIM),
                    ));
                    aim(&mut copy_j, to, &mut rng);
                }
                match window {
                    Some(ww) => self.check_at_birth(ww, copy_j, seed_j, bank),
                    None => bank.add_source_particle(copy_j, seed_j),
                }
            }
        }
        bank.record_extra_lineages((bank.len() - banked) - (bank.ww_splits() - splits));
    }

    /// Bank `copy` (to be transported on stream `seed`) after its window
    /// `ww` has acted on it where it is born, its weight counting for its
    /// class's factor (see [`check_at_birth`]).
    fn check_at_birth(
        &self,
        ww: &WeightWindowBounds,
        copy: Particle,
        seed: u32,
        bank: &mut ParticleBank,
    ) {
        let f = self.factor(copy.decay_class);
        check_at_birth(ww, copy, f, seed, bank);
    }

    /// The stage count.
    pub(crate) fn n_stages(&self) -> usize {
        self.plan.stages.len()
    }
}

/// What a shutdown dose run hands back.
pub(crate) struct DoseRun {
    pub parents: Vec<String>,
    pub coeffs: Arc<Vec<Vec<(u32, f64)>>>,
    pub n_parents: usize,
    /// Per tally: the statistics of its folded bins, `steps x bins`.
    pub per_tally: Vec<WelfordTallyStats>,
    /// Per tally: each scoring class's raw per-bin sums.
    pub class_sums: Vec<Vec<(u32, Vec<f64>)>>,
    pub data_uncertainty: Option<DoseDataUncertainty>,
}

impl DoseSetup<'_> {
    /// The run's result, from the folded statistics.
    pub(crate) fn finish(&self, per_tally: Vec<WelfordTallyStats>) -> DoseRun {
        DoseRun {
            parents: self.parents.clone(),
            coeffs: Arc::clone(&self.classes.coeffs),
            n_parents: self.classes.n_parents,
            per_tally,
            class_sums: self.folds.iter().map(|f| f.take_sums()).collect(),
            data_uncertainty: self.data_uncertainty.clone(),
        }
    }
}

/// What `Model::run_staged` does beyond a normal run.
pub(crate) enum StagedRun<'a> {
    /// A shutdown dose run over `plan`, its result handed back in `out`.
    ShutdownDose {
        plan: &'a DosePlan,
        options: DoseRunOptions<'a>,
        out: &'a mut Option<DoseRun>,
    },
    /// Draw the source particles from activated regions' decay photons (R2S),
    /// each tally folded by emitter onto one row, handed back in `out`.
    Cells {
        source: &'a crate::r2s::CellDecaySource<'a>,
        out: &'a mut Option<DoseRun>,
    },
}

/// `tally` with a parent-nuclide filter over `classes` appended (the bin
/// layout `Tally(parent_nuclides=...)` builds), fresh of any accumulation.
pub(crate) fn binned(tally: &Tally, classes: &[String]) -> Result<Arc<Tally>, String> {
    let name = tally.name.as_deref().unwrap_or("unnamed");
    if tally.get_parent_nuclide_filter().is_some() {
        return Err(format!(
            "tally '{name}' already has parent_nuclides; leave them out, the shutdown dose \
             bins by every radionuclide the irradiations make"
        ));
    }
    // Only decay photons are transported to score: a tally of any other
    // particle (or of every particle) would come back silently zero.
    let photon_only = tally
        .filters
        .iter()
        .any(|f| matches!(f, Filter::ParticleType(p) if p.particle_type == ParticleType::Photon));
    if !photon_only {
        return Err(format!(
            "tally '{name}' must score photons only (particle=\"photon\"): only decay \
             photons are transported here, so it would score nothing else"
        ));
    }
    if tally.covariance {
        return Err(format!(
            "tally '{name}' asks for its covariance, which the shutdown dose does not report"
        ));
    }
    let mut config = tally.to_serde();
    if !classes.is_empty() {
        config
            .filters
            .push(Filter::ParentNuclide(ParentNuclideFilter::new(
                classes.to_vec(),
            )));
    }
    let t = Tally::from(config);
    t.validate()?;
    Ok(Arc::new(t))
}

/// The elapsed time (s) at the end of each step.
pub(crate) fn step_times(steps: &[Step]) -> Vec<f64> {
    steps
        .iter()
        .scan(0.0, |t, s| {
            *t += s.duration;
            Some(*t)
        })
        .collect()
}

/// The wall-time left of `settings.max_runtime` for the whole calculation,
/// shared equally between the transports still to run, so each stops on its
/// share and the calculation ends near the budget.
pub(crate) struct Budget {
    start: crate::util::timer::Timer,
    total: Option<f64>,
}

impl Budget {
    pub(crate) fn new(settings: &TransportSettings) -> Self {
        Self {
            start: crate::util::timer::Timer::start(),
            total: settings.max_runtime,
        }
    }

    /// `settings` for the next of `runs_left` transports: its `max_runtime`
    /// is that transport's share of the time left.
    pub(crate) fn share(
        &self,
        settings: &TransportSettings,
        runs_left: usize,
    ) -> TransportSettings {
        let max_runtime = self.total.map(|total| {
            let left = (total - self.start.elapsed_secs()).max(0.0);
            // A transport needs some time to run at least one checkpoint.
            (left / runs_left.max(1) as f64).max(1e-3)
        });
        TransportSettings {
            max_runtime,
            ..settings.clone()
        }
    }
}

/// Check the schedule, tallies and settings before any transport.
pub(crate) fn check_inputs(
    n_configurations: usize,
    steps: &[Step],
    tallies: &[Arc<Tally>],
    settings: &TransportSettings,
) -> Result<(), String> {
    if steps.is_empty() {
        return Err("the schedule has no steps".into());
    }
    if tallies.is_empty() {
        return Err("give at least one tally to score the dose in".into());
    }
    if settings.total_particles.is_none() && settings.max_runtime.is_none() {
        return Err("the shutdown dose needs total_particles, max_runtime or both".into());
    }
    for t in tallies {
        binned(t, &[])?;
    }
    for (i, s) in steps.iter().enumerate() {
        if s.configuration >= n_configurations {
            return Err(format!(
                "step {i} names configuration {}, which does not exist",
                s.configuration
            ));
        }
        if !(s.rate.is_finite() && s.rate >= 0.0 && s.duration.is_finite() && s.duration >= 0.0) {
            return Err(format!(
                "step {i} needs a finite, non-negative rate and duration"
            ));
        }
    }
    if steps.iter().all(|s| s.rate == 0.0) {
        return Err("the schedule irradiates nothing: no pulse has a positive rate".into());
    }
    Ok(())
}

/// Bank `particle` (to be transported on stream `seed`) after its window
/// `ww` has acted on it where it is born, its weight counting `factor` times
/// against the window: split into parts on streams derived from `seed`, or
/// rouletted on a draw from it. The derivations depend on `seed` alone, so
/// the copies of one decay photon in several views keep sharing their
/// random numbers.
pub(crate) fn check_at_birth(
    ww: &WeightWindowBounds,
    mut particle: Particle,
    factor: f64,
    seed: u32,
    bank: &mut ParticleBank,
) {
    let bounds = ww
        .locate(particle.position, particle.energy)
        .and_then(|b| ww.bounds_toward(b, particle.position, particle.direction));
    let Some((lower, upper)) = bounds else {
        bank.record_ww_no_window();
        bank.add_source_particle(particle, seed);
        return;
    };
    let (lower, upper) = (lower / factor, upper / factor);
    let w = particle.weight;
    if w > upper {
        let needed = (w / upper).ceil();
        let target = (needed as u64).clamp(1, ww.max_split as u64);
        let left = crate::transport::ww_split_budget_left(bank);
        let n = target
            .min(1 + left)
            .min(u64::from(BIRTH_STREAMS - BIRTH_SPLIT_FIRST));
        bank.record_ww_split(
            (n - 1) as usize,
            (target - n) as usize,
            needed > ww.max_split as f64,
        );
        particle.weight = w / n as f64;
        for i in 1..n as u32 {
            let part = yamc_rng::secondary_seed(seed, BIRTH_SPLIT_FIRST - i);
            bank.add_source_particle(particle.clone(), part);
        }
        bank.add_source_particle(particle, seed);
    } else if w <= lower {
        let survive = (w * ww.max_split as f64).min(ww.survival_factor * lower);
        let xi = crate::util::fast_rng::FastRng::new(yamc_rng::expand_seed(
            yamc_rng::secondary_seed(seed, BIRTH_ROULETTE),
        ))
        .random();
        let survived = xi < w / survive;
        bank.record_ww_roulette(survived);
        if survived {
            particle.weight = survive;
            bank.add_source_particle(particle, seed);
        }
    } else {
        bank.record_ww_in_window();
        bank.add_source_particle(particle, seed);
    }
}

/// Simulate the shutdown dose rate over `steps` by N1S, the machine being
/// `model` put in `configurations` and irradiated by `sources` (or its own).
///
/// One transport run: `settings.total_particles` histories (each one source
/// neutron per irradiation stage), or as many as `settings.max_runtime`
/// allows. See the module docs for the method. `model` is not modified.
/// It runs under the model's weight windows: those made for this schedule by
/// [`crate::shutdown_dose_windows::generate_decay_photon_weight_windows`]
/// ([`Model::dose_windows`]), or windows made for one geometry, or none.
pub fn simulate_decay_photons(
    model: &Model,
    configurations: &[Layout],
    sources: &[Vec<ParticleSource>],
    steps: &[Step],
    tallies: &[Arc<Tally>],
    settings: &TransportSettings,
    data: Option<&DataUncertainty>,
) -> Result<ShutdownDose, String> {
    check_inputs(configurations.len(), steps, tallies, settings)?;
    // The cross sections ride on the run's replica weights, the decay data on
    // each replica's own time correction factors: one fixed sample count.
    let (settings, data) = match data {
        Some(d) => {
            let (transport, d) = dose_data_uncertainty(d)?;
            let settings = TransportSettings {
                data_uncertainty: Some(transport),
                ..settings.clone()
            };
            (settings, Some(d))
        }
        None => (settings.clone(), None),
    };
    let settings = &settings;
    let windows = model.dose_windows();
    if let Some(w) = windows {
        w.check_schedule(configurations, steps)?;
        if !model.weight_windows().is_empty() {
            return Err(
                "the model carries weight windows for one geometry as well as windows made \
                 for a shutdown dose schedule: keep one (model.variance_reduction)"
                    .into(),
            );
        }
    }
    let (mut model, plan) = dose_model(model, configurations, sources, steps, tallies)?;
    // The run's own passes take the schedule's windows from `options`.
    model
        .variance_reduction
        .retain(|v| !matches!(v, VarianceReduction::DoseWindows(_)));
    let mut out = None;
    model.run_staged(
        settings,
        StagedRun::ShutdownDose {
            plan: &plan,
            options: DoseRunOptions {
                windows,
                data,
                ..Default::default()
            },
            out: &mut out,
        },
    )?;
    let run = out.ok_or("the shutdown dose run returned no statistics")?;
    let mut dose = assemble(run, steps, &model.tallies);
    let step_configurations: Vec<usize> = steps.iter().map(|s| s.configuration).collect();
    let windowed = match windows {
        Some(w) => crate::ww_diagnose::DoseRunWindows::Dose(w),
        None if !model.weight_windows().is_empty() => crate::ww_diagnose::DoseRunWindows::Model,
        None => crate::ww_diagnose::DoseRunWindows::None,
    };
    let step_findings =
        crate::ww_diagnose::check_dose_run(&dose, &model.tallies, &step_configurations, windowed);
    for f in step_findings
        .iter()
        .filter(|f| f.severity == crate::ww_diagnose::Severity::Warning)
    {
        eprintln!("WARNING: {}", f.printed());
    }
    // What the windows did (printed by the run itself), then the steps.
    dose.findings = std::mem::take(&mut model.last_weight_window_findings);
    dose.weight_window_counts = model.last_weight_window_counts;
    dose.findings.extend(step_findings);
    Ok(dose)
}

/// Replicas a shutdown dose draws when `samples` is not set.
const DOSE_REPLICAS: usize = 32;

/// A shutdown dose's nuclear-data request checked, as the run's replica
/// weights (the cross sections) and the request the decay data are drawn
/// with, both with the one sample count.
pub(crate) fn dose_data_uncertainty(
    d: &DataUncertainty,
) -> Result<(crate::model::TransportDataUncertainty, DataUncertainty), String> {
    use yani_transmute::uncertainty::Source;
    if d.attribution {
        return Err("data_uncertainty: a shutdown dose does not attribute its uncertainty".into());
    }
    if !d.wants(Source::CrossSections) {
        return Err(
            "data_uncertainty: a shutdown dose always draws the cross sections; \
                    include \"cross_sections\" in sources (schedule.time_correct_tally \
                    draws the decay data alone)"
                .into(),
        );
    }
    let replicas = d.samples.unwrap_or(DOSE_REPLICAS);
    Ok((
        crate::model::TransportDataUncertainty {
            seed: d.seed,
            replicas,
        },
        DataUncertainty {
            samples: Some(replicas),
            ..d.clone()
        },
    ))
}

/// `model` laid out for a shutdown dose run over `steps`: configured, with
/// every pulse's sources, decay photons on and `tallies` fresh; and the
/// plan of its stages and views.
pub(crate) fn dose_model(
    model: &Model,
    configurations: &[Layout],
    sources: &[Vec<ParticleSource>],
    steps: &[Step],
    tallies: &[Arc<Tally>],
) -> Result<(Model, DosePlan), String> {
    let mut model = configure(model, configurations)?;
    let plan = DosePlan::new(&model, sources, steps)?;
    // The sources are sampled per stage; the model holds them all so they
    // are checked like any run's.
    model.sources = plan
        .stages
        .iter()
        .flat_map(|s| s.sources.iter().cloned())
        .collect();
    model.use_decay_photons = true;
    model.transport_secondary_photons = true;
    model.tallies = tallies
        .iter()
        .map(|t| binned(t, &[]))
        .collect::<Result<_, _>>()?;
    model.convergence_targets = Vec::new();
    Ok((model, plan))
}

/// The emitter at the end of the decay path `tag`.
fn emitter(tag: &str) -> String {
    yani_decay::tag_emitter(tag).to_string()
}

/// Each step's row of every tally, and the per-emitter shares.
fn assemble(run: DoseRun, steps: &[Step], tallies: &[Arc<Tally>]) -> ShutdownDose {
    let n_steps = steps.len();
    let scored: BTreeSet<usize> = run
        .class_sums
        .iter()
        .flatten()
        .map(|(k, _)| *k as usize % run.n_parents)
        .collect();
    let mut out = Vec::with_capacity(tallies.len());
    for ((t, stats), sums) in tallies.iter().zip(&run.per_tally).zip(&run.class_sums) {
        let w = t.num_bins();
        let std = stats.std_err();
        let n = stats.n_histories.max(1) as f64;
        // Keyed by emitter, as R2S keys it: the decay paths to one emitter
        // (`Co57` made directly and `Ni57>Co57`) are one entry.
        let mut by_nuclide: BTreeMap<String, Vec<Vec<f64>>> = scored
            .iter()
            .map(|&p| (emitter(&run.parents[p]), vec![vec![0.0; w]; n_steps]))
            .collect();
        for (k, x) in sums {
            let rows = by_nuclide
                .get_mut(&emitter(&run.parents[*k as usize % run.n_parents]))
                .expect("every scored parent");
            for &(s, c) in &run.coeffs[*k as usize] {
                for (m, v) in rows[s as usize].iter_mut().zip(x) {
                    *m += c * v / n;
                }
            }
        }
        let vov = stats.variance_of_variance();
        let rows = |v: &[f64]| {
            (0..n_steps)
                .map(|s| v[s * w..(s + 1) * w].to_vec())
                .collect()
        };
        let data = stats.replicas.as_ref().map(|r| {
            let sd: Vec<f64> = r
                .nuclear_data_variance(stats.n_histories)
                .iter()
                .map(|(v, _)| v.max(0.0).sqrt())
                .collect();
            rows(&sd)
        });
        out.push(DoseTally {
            mean: rows(&stats.mean),
            standard_deviation: rows(&std),
            by_nuclide,
            variance_of_variance: if vov.is_empty() {
                Vec::new()
            } else {
                rows(&vov)
            },
            data_standard_deviation: data,
            activation_standard_deviation: None,
        });
    }
    let mut radionuclides: Vec<String> = scored
        .into_iter()
        .map(|p| emitter(&run.parents[p]))
        .collect();
    radionuclides.sort();
    radionuclides.dedup();
    ShutdownDose {
        times: step_times(steps),
        tallies: out,
        radionuclides,
        histories: run.per_tally.first().map_or(0, |t| t.n_histories),
        weight_window_counts: None,
        findings: Vec::new(),
        data_uncertainty: run.data_uncertainty,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box hall `[-50, 50]^3` of air hosting a steel ball of radius 10,
    /// at `x = -30` in configuration 0 and at `x = 30` in configuration 1.
    fn hall_with_moving_ball() -> GeometryKind {
        use crate::geo::{BoundaryType, HalfspaceType, Region, Surface};
        use crate::geometry::body::{BodyGeometry, BodySpec};
        use crate::geometry::cell::Cell;
        use crate::geometry::Geometry;
        use std::collections::HashMap;
        use yamc_materials::Material;

        let material = |name: &str, id: u32| {
            let mut m = Material::new(
                HashMap::from([("H1".into(), 1.0)]),
                "atom",
                "g/cm3",
                Some(1.0),
            )
            .unwrap();
            m.set_name(name);
            m.set_material_id(id);
            Arc::new(m)
        };
        let half = |s: Surface, above: bool| {
            let s = Arc::new(s);
            Region::new_from_halfspace(if above {
                HalfspaceType::Above(s)
            } else {
                HalfspaceType::Below(s)
            })
        };
        let mut hall: Option<Region> = None;
        for axis in 0..3 {
            for (v, above) in [(-50.0, true), (50.0, false)] {
                let mut n = [0.0; 3];
                n[axis] = 1.0;
                let face =
                    Surface::new_plane(n[0], n[1], n[2], v, None, Some(BoundaryType::Vacuum));
                let h = half(face, above);
                hall = Some(match hall {
                    None => h,
                    Some(r) => r.intersection(&h),
                });
            }
        }
        let hall = Cell::new(Some(1), hall.unwrap(), Some("hall".into()), Some(0));
        let ball = Cell::new(
            None,
            half(Surface::new_sphere(0.0, 0.0, 0.0, 10.0, None, None), false),
            Some("ball".into()),
            Some(1),
        );
        let spec = BodySpec {
            name: Some("ball".into()),
            host_cell_index: 0,
            geometry: BodyGeometry::Cells(vec![ball]),
            translation: [-30.0, 0.0, 0.0],
            rotation_degrees: [0.0; 3],
            allow_clipping: false,
        };
        let mut g = Geometry::new_with_bodies(
            vec![hall],
            vec![material("air", 1), material("steel", 2)],
            vec![spec],
        )
        .unwrap();
        g.set_configurations(vec![
            vec![Some(Placement::translation([-30.0, 0.0, 0.0]).unwrap())],
            vec![Some(Placement::translation([30.0, 0.0, 0.0]).unwrap())],
        ])
        .unwrap();
        GeometryKind::Csg(g)
    }

    fn air_emitter(position: [f64; 3]) -> Emitter {
        Emitter {
            cell: 0,
            position,
            direction: [0.0, 0.6, 0.8],
            configuration: 0,
            stage: 0,
            parent: 0,
        }
    }

    /// Air activated around the ball at `x = -30` is observed with the
    /// ball moved to `x = 30`. No copy is born inside the moved ball; the
    /// air the ball now fills is displaced into the rest of the hall, and
    /// all other air stays where it was made. Observed where it was made,
    /// every emitter stays put.
    #[test]
    fn a_body_moved_into_activated_host_material_displaces_it() {
        let g = hall_with_moving_ball();
        let mut rng = crate::util::fast_rng::FastRng::new(84);
        let (mut kept, mut moved) = (0, 0);
        for i in 0..20 {
            for j in 0..20 {
                for k in 0..20 {
                    let p = [i, j, k].map(|n| -47.5 + 5.0 * n as f64);
                    if g.find_cell_index_in((p[0], p[1], p[2]), 0) != Some(0) {
                        continue;
                    }
                    let e = air_emitter(p);
                    let (site, direction) = decay_site(&g, &e, 1, &mut rng)
                        .expect("the hall has room for the air the ball displaces");
                    assert_eq!(
                        g.find_cell_index_in((site[0], site[1], site[2]), 1),
                        Some(0),
                        "air made at {p:?} decays at {site:?}, inside the moved ball"
                    );
                    assert_eq!(direction, e.direction);
                    let in_new_ball = (p[0] - 30.0).hypot(p[1]).hypot(p[2]) < 10.0;
                    if site == p {
                        assert!(!in_new_ball, "{p:?} is inside the moved ball and stayed");
                        kept += 1;
                    } else {
                        assert!(in_new_ball, "{p:?} is outside the moved ball and moved");
                        moved += 1;
                    }
                    assert_eq!(decay_site(&g, &e, 0, &mut rng), Some((p, e.direction)));
                }
            }
        }
        assert!(moved >= 20 && kept > 7000, "moved {moved}, kept {kept}");
    }

    /// Displaced air is spread uniformly over the hall's free air, not
    /// heaped at the ball: the mean of the sites is the free air's centroid,
    /// `(-30 * 4189 / 995811, 0, 0)` cm, to within 4 standard errors.
    #[test]
    fn displaced_host_material_is_uniform_over_the_free_host() {
        let g = hall_with_moving_ball();
        let mut rng = crate::util::fast_rng::FastRng::new(1984);
        let e = air_emitter([30.0, 0.0, 0.0]);
        let n = 4000;
        let mut sum = [0.0; 3];
        for _ in 0..n {
            let (site, _) = decay_site(&g, &e, 1, &mut rng).unwrap();
            assert_eq!(
                g.find_cell_index_in((site[0], site[1], site[2]), 1),
                Some(0)
            );
            for (s, x) in sum.iter_mut().zip(site) {
                *s += x;
            }
        }
        let ball = 4.0 / 3.0 * std::f64::consts::PI * 1000.0;
        let centroid = [-30.0 * ball / (1e6 - ball), 0.0, 0.0];
        // A uniform coordinate over [-50, 50] has standard deviation 100 / sqrt(12).
        let tol = 4.0 * 100.0 / 12f64.sqrt() / f64::from(n).sqrt();
        for (s, c) in sum.iter().zip(centroid) {
            let mean = s / f64::from(n);
            assert!(
                (mean - c).abs() < tol,
                "mean {mean} vs centroid {c} (tol {tol})"
            );
        }
    }

    #[test]
    fn a_decay_path_is_keyed_by_its_emitter() {
        assert_eq!(emitter("Ni57>Co57"), "Co57");
        assert_eq!(emitter("Mo99>Tc99_m1"), "Tc99_m1");
        assert_eq!(emitter("Co60"), "Co60");
    }

    #[test]
    fn a_class_is_its_stage_view_and_parent() {
        let classes = DoseClasses {
            n_views: 3,
            n_parents: 5,
            coeffs: Arc::new(vec![Vec::new(); 2 * 3 * 5]),
        };
        let mut seen = BTreeSet::new();
        for c in 0..2 {
            for v in 0..3 {
                for p in 0..5 {
                    let k = classes.class(c, v, p);
                    assert!(seen.insert(k));
                    assert_eq!(k as usize % 5, p);
                }
            }
        }
        assert_eq!(seen.len(), 30);
        assert_eq!(*seen.last().unwrap(), 29);
    }

    #[test]
    fn only_photon_tallies_are_binned() {
        use yamc_tallies::ParticleTypeFilter;
        let tally = |particle: Option<ParticleType>| {
            let mut t = Tally::new();
            t.name = Some("t".into());
            t.filters
                .extend(particle.map(|p| Filter::ParticleType(ParticleTypeFilter::new(p))));
            t
        };
        assert!(binned(&tally(Some(ParticleType::Photon)), &[]).is_ok());
        for t in [tally(Some(ParticleType::Neutron)), tally(None)] {
            assert!(binned(&t, &[]).unwrap_err().contains("photons only"));
        }
    }

    #[test]
    fn step_times_accumulate() {
        let step = |duration| Step {
            rate: 0.0,
            duration,
            configuration: 0,
            source: None,
        };
        assert_eq!(
            step_times(&[step(1.0), step(2.0), step(0.0)]),
            vec![1.0, 3.0, 3.0]
        );
    }
}
