//! Weight windows for a shutdown dose run ([`crate::shutdown_dose`]).
//!
//! A shutdown dose history transports neutrons in each irradiation stage's
//! configuration and copies of their decay photons in each observation
//! view's, and what a copy of class `k` (stage, view, parent) scores counts
//! towards the dose of step `s` with the time correction factor
//! `TCF_k(s)`. So the windows here differ from a model's in two ways:
//!
//! - **Per configuration.** Each field is for one particle in one
//!   configuration: the neutron windows of an irradiation stage's, the
//!   photon windows of a view's. A body moved between the views changes
//!   where photons matter, and one taken out during a pulse where neutrons
//!   do.
//! - **Per class.** A copy's weight counts against the photon windows
//!   `f_k = sum_s TCF_k(s) u_s` times what it is, with `u_s` a weight per
//!   step (one over the step's dose, so every step counts for the same
//!   relative error). The photon windows are then in units of the dose
//!   objective, alike for every radionuclide, and a copy whose parent adds
//!   little to the steps observed (Mn56 a day after shutdown) is rouletted
//!   where one that adds much is split, as soon as it is born.

use std::sync::Arc;

use rayon::prelude::*;

use yamc_particle::particle::{Particle, ParticleType};
use yamc_source::source::ParticleSource;
use yamc_tallies::importance::ImportanceTally;
use yamc_tallies::Tally;

use crate::forward_importance::{ImportanceBins, ImportanceRequest};
use crate::model::{Model, TransportSettings};
use crate::shutdown_dose::{
    check_inputs, configure, dose_model, DosePlan, DoseRun, DoseRunOptions, Layout, StagedRun, Step,
};
use crate::variance_reduction::{WeightWindowBounds, WeightWindowGeneratorDeGVR};

/// A [`Layout`] as the windows keep it: each named body's placement as its
/// 4x4 matrix, `None` for taken out.
pub type SavedLayout = std::collections::BTreeMap<String, Option<[[f64; 4]; 4]>>;

/// `layout` as [`DoseWindows`] keep it.
pub fn saved_layout(layout: &Layout) -> SavedLayout {
    layout
        .iter()
        .map(|(name, p)| (name.clone(), p.map(|p| p.matrix())))
        .collect()
}

/// How layout `here` differs from `made` (the one the windows were made
/// for), for a message; `None` when they are the same.
fn layout_difference(made: &SavedLayout, here: &SavedLayout) -> Option<String> {
    let where_ = |p: Option<&Option<[[f64; 4]; 4]>>| match p {
        None => "where it was built".to_string(),
        Some(None) => "taken out".to_string(),
        Some(Some(m)) => format!("moved by ({}, {}, {})", m[0][3], m[1][3], m[2][3]),
    };
    made.keys()
        .chain(here.keys())
        .find(|name| made.get(*name) != here.get(*name))
        .map(|name| {
            format!(
                "body '{name}' is {} here but {} in the layout the windows were made for",
                where_(here.get(name)),
                where_(made.get(name))
            )
        })
}

/// One field of [`DoseWindows`]: a window for its particle in one
/// configuration.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DoseWindowField {
    /// The geometry configuration (index into the schedule's layouts) the
    /// window serves.
    pub configuration: usize,
    pub window: WeightWindowBounds,
}

/// Weight windows for a shutdown dose schedule (see the module docs).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DoseWindows {
    /// The windows, at most one per particle and configuration.
    pub fields: Vec<DoseWindowField>,
    /// Per schedule step, `u_s` in the class factors
    /// `f_k = sum_s TCF_k(s) u_s` that a decay-photon copy's weight counts
    /// for against the photon windows.
    pub step_weights: Vec<f64>,
    /// Per schedule step, its configuration: the schedule the windows were
    /// made for.
    pub step_configurations: Vec<usize>,
    /// Per configuration, where its bodies sit (see [`saved_layout`]): the
    /// layouts the windows were made for.
    pub layouts: Vec<SavedLayout>,
    /// How they were made; `None` for windows put together by hand.
    #[serde(default)]
    pub report: Option<serde_json::Value>,
}

impl DoseWindows {
    /// The window for `particle` in `configuration`, if any.
    pub fn window(
        &self,
        particle: ParticleType,
        configuration: usize,
    ) -> Option<&WeightWindowBounds> {
        self.fields
            .iter()
            .find(|f| f.configuration == configuration && f.window.particle == particle)
            .map(|f| &f.window)
    }

    /// Check the windows themselves: valid bounds, one field per particle
    /// and configuration, finite non-negative step weights.
    pub fn validate(&self) -> Result<(), String> {
        for (i, f) in self.fields.iter().enumerate() {
            f.window.validate()?;
            if self.fields[..i].iter().any(|g| {
                g.configuration == f.configuration && g.window.particle == f.window.particle
            }) {
                return Err(format!(
                    "two {:?} windows for configuration {}",
                    f.window.particle, f.configuration
                ));
            }
        }
        if let Some(c) = self
            .step_configurations
            .iter()
            .find(|&&c| c >= self.layouts.len())
        {
            return Err(format!(
                "a step is in layout {c} of {} the windows know",
                self.layouts.len()
            ));
        }
        // No step weights: no class factors (the passes of a generation).
        if !self.step_weights.is_empty()
            && self.step_weights.len() != self.step_configurations.len()
        {
            return Err(format!(
                "{} step weights for {} steps",
                self.step_weights.len(),
                self.step_configurations.len()
            ));
        }
        if let Some(u) = self
            .step_weights
            .iter()
            .find(|u| !(u.is_finite() && **u >= 0.0))
        {
            return Err(format!(
                "a step weight is {u}; they must be finite and not negative"
            ));
        }
        Ok(())
    }

    /// Refuse windows made for another schedule: the steps must sit in the
    /// same layouts (`configurations`), one for one. Their rates and
    /// durations may differ (the windows then aim less well, never wrongly).
    pub(crate) fn check_schedule(
        &self,
        configurations: &[Layout],
        steps: &[Step],
    ) -> Result<(), String> {
        let here: Vec<usize> = steps.iter().map(|s| s.configuration).collect();
        if here != self.step_configurations {
            return Err(format!(
                "these weight windows were made for a schedule of {} steps in layouts {:?} \
                 (numbered in order of first use), not this one of {} steps in {:?}: \
                 generate them for this schedule",
                self.step_configurations.len(),
                self.step_configurations,
                here.len(),
                here
            ));
        }
        for (step, &c) in here.iter().enumerate() {
            let (Some(made), Some(layout)) = (self.layouts.get(c), configurations.get(c)) else {
                return Err(format!(
                    "step {step} is in layout {c}, which these weight windows do not know: \
                     generate them for this schedule"
                ));
            };
            if let Some(difference) = layout_difference(made, &saved_layout(layout)) {
                return Err(format!(
                    "these weight windows were made for a schedule in other layouts: at step \
                     {step}, {difference}: generate them for this schedule"
                ));
            }
        }
        self.validate()
    }
}

/// The schema metadata key of saved shutdown dose windows.
const SAVED_DOSE_WINDOWS_KEY: &str = "yamc.decay_photon_weight_windows";

/// Everything about saved shutdown dose windows but the windows.
#[derive(serde::Serialize, serde::Deserialize)]
struct SavedDoseWindows {
    step_weights: Vec<f64>,
    step_configurations: Vec<usize>,
    layouts: Vec<SavedLayout>,
    report: Option<serde_json::Value>,
}

impl DoseWindows {
    /// The windows as an Arrow IPC file: one row per field, its
    /// `configuration` and its `window` (the file
    /// [`WeightWindowBounds::to_arrow_bytes`] writes), the rest as JSON in
    /// the schema metadata.
    pub fn to_arrow_bytes(&self) -> Result<Vec<u8>, String> {
        use arrow_array::{ArrayRef, BinaryArray, RecordBatch, UInt64Array};
        use arrow_schema::{DataType, Field, Schema};
        let saved = SavedDoseWindows {
            step_weights: self.step_weights.clone(),
            step_configurations: self.step_configurations.clone(),
            layouts: self.layouts.clone(),
            report: self.report.clone(),
        };
        let json = serde_json::to_string(&saved).map_err(|e| e.to_string())?;
        let windows = self
            .fields
            .iter()
            .map(|f| f.window.to_arrow_bytes(None))
            .collect::<Result<Vec<_>, _>>()?;
        let schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("configuration", DataType::UInt64, false),
                Field::new("window", DataType::Binary, false),
            ],
            std::collections::HashMap::from([(SAVED_DOSE_WINDOWS_KEY.to_string(), json)]),
        ));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(UInt64Array::from(
                self.fields
                    .iter()
                    .map(|f| f.configuration as u64)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(BinaryArray::from_iter_values(windows.iter())),
        ];
        let batch = RecordBatch::try_new(schema.clone(), columns).map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        let mut writer = arrow_ipc::writer::FileWriter::try_new(&mut bytes, &schema)
            .map_err(|e| e.to_string())?;
        writer.write(&batch).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())?;
        drop(writer);
        Ok(bytes)
    }

    /// Read windows [`Self::to_arrow_bytes`] wrote.
    pub fn from_arrow_bytes(bytes: &[u8]) -> Result<Self, String> {
        use arrow_array::{Array, BinaryArray, UInt64Array};
        let reader = arrow_ipc::reader::FileReader::try_new(std::io::Cursor::new(bytes), None)
            .map_err(|e| format!("not an Arrow IPC file: {e}"))?;
        let json = reader
            .schema()
            .metadata()
            .get(SAVED_DOSE_WINDOWS_KEY)
            .cloned()
            .ok_or("the Arrow file holds no shutdown dose weight windows")?;
        let saved: SavedDoseWindows = serde_json::from_str(&json)
            .map_err(|e| format!("unreadable shutdown dose weight windows: {e}"))?;
        let mut fields = Vec::new();
        for batch in reader {
            let batch = batch.map_err(|e| e.to_string())?;
            let configuration = batch
                .column_by_name("configuration")
                .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
                .ok_or("saved shutdown dose windows have no configuration column")?;
            let window = batch
                .column_by_name("window")
                .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
                .ok_or("saved shutdown dose windows have no window column")?;
            for i in 0..batch.num_rows() {
                let (w, _) = WeightWindowBounds::from_arrow_bytes(window.value(i))?;
                fields.push(DoseWindowField {
                    configuration: configuration.value(i) as usize,
                    window: w,
                });
            }
        }
        let out = Self {
            fields,
            step_weights: saved.step_weights,
            step_configurations: saved.step_configurations,
            layouts: saved.layouts,
            report: saved.report,
        };
        out.validate()?;
        Ok(out)
    }
}

/// The share of a generation's time the neutron flux windows may take
/// (their passes usually converge sooner).
const FLUX_SHARE: f64 = 0.2;

/// The share of what is left the pilot run takes, measuring each step's
/// dose for the importance pass to aim at; the importance pass takes the
/// rest.
const PILOT_SHARE: f64 = 0.25;

/// Copies of each decay photon per view on the importance pass.
pub const IMPORTANCE_PHOTON_COPIES: u32 = 8;

/// The share of the importance pass run under the flux windows alone, its
/// decay photons transported to the end; the rest runs under windows from
/// it, which roulette most decay photons where they are born, as a run's
/// do. That part ran 43 to 199 times the histories a second of the first
/// (72 to 254 particles a history against 5,950 to 18,600), and the windows
/// gained 12% to 30% on the steel slab of the shutdown dose benchmarks, -3%
/// to 6% on the copper one, and 0.92 to 4.2 times per step on the
/// maintenance example.
const IMPORTANCE_FIRST_SHARE: f64 = 0.25;

/// Source neutrons per stage the windows are scaled at.
const BIRTHS: usize = 4096;

/// The base seed of a generation's pass `pass` (1 the pilot, 2 and 3 the
/// importance pass's two parts) from the generation's `seed`, which the
/// flux windows' passes take: each pass then samples histories of its own,
/// and the importance pass's credits (one over the pilot's dose) are not
/// weighed by the samples they came from.
fn pass_seed(seed: u64, pass: u64) -> u64 {
    let mut z = seed ^ pass.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A generation pass's report entry with what its windows did added: the
/// particles it transported (sources, decay photons, their copies and split
/// copies), per history and the most in one, the split copies, and the
/// histories the split budget cut short. These say what a pass's history
/// costs against a run's.
fn with_counts(
    mut entry: serde_json::Value,
    counts: Option<&yamc_physics::util::bank::WeightWindowCounts>,
) -> serde_json::Value {
    if let (Some(c), Some(map)) = (counts, entry.as_object_mut()) {
        let per = |n: u64| {
            if c.histories > 0 {
                n as f64 / c.histories as f64
            } else {
                0.0
            }
        };
        map.insert("particles".into(), c.particles.into());
        map.insert("particles_per_history".into(), per(c.particles).into());
        map.insert(
            "max_particles_per_history".into(),
            c.max_particles_per_history.into(),
        );
        map.insert("split_copies".into(), c.split_copies.into());
        map.insert(
            "histories_at_split_budget".into(),
            c.histories_at_split_budget.into(),
        );
    }
    entry
}

/// Generate weight windows for a shutdown dose run over `steps` (see the
/// module docs), the machine being `model` put in `configurations` and
/// irradiated by `sources` (or its own), the dose scored in `tallies`.
///
/// 1. **Neutron flux windows**, in the configuration of the first
///    irradiation stage: [`Model::generate_weight_windows`] without its
///    importance pass, on the default window mesh, in the neutron groups an
///    importance is estimated in. The passes below run under them, in every
///    stage.
/// 2. **A pilot run** of the schedule measures each step's dose in every
///    tally bin, `D(s, b)`.
/// 3. **An importance pass** runs the schedule again. Every score a copy of
///    class `k` makes in bin `b` is credited, to the window bins its track
///    and its ancestors entered, with what it adds to every step's dose,
///    each over that dose: `sum_s TCF_k(s) / D(s, b)` per unit. Every step
///    and bin then counts for the same relative error. The neutron fields
///    are per stage configuration, the photon fields per view, and a copy
///    enters the ledger with its weight times its class factor (`u_s` the
///    mean of `1 / D(s, b)` over the bins, relative to the other steps), so
///    a photon bin's importance is in the same units for every
///    radionuclide. Each decay photon is followed as
///    [`IMPORTANCE_PHOTON_COPIES`] copies per view, sharing its weight, for
///    more photon paths per neutron history; only the first counts towards
///    a bin's entries. The first `IMPORTANCE_FIRST_SHARE` of the pass
///    runs under the flux windows alone; the rest runs under windows made
///    from it (as in step 4), so most decay photons are rouletted where
///    they are born, and the windows come from both parts' sums. When the
///    first part resolves no neutron importance, the rest runs under the
///    flux windows too. The pilot and each part sample histories of their
///    own (see `pass_seed`).
/// 4. **Windows** are the inverse of the importance where a bin was entered
///    enough times (by distinct decay photons, for a photon bin), by tracks
///    enough of which went on to score (as in
///    [`Model::generate_weight_windows`]). A neutron bin without one keeps
///    its flux window. A photon bin without one that the pass entered as
///    often gets a window from the weight that entered it (a flux), matched
///    on a log average to the field's resolved windows, so photons born
///    where few go on to score are rouletted rather than transported at
///    full weight; one it barely entered gets none. Both are raised to the
///    lowest resolved window of their group. Every field shares one scale,
///    set so the source neutrons start at their survival weight. A photon
///    bin whose sums by direction rest on enough scores gets a direction
///    lobe ([`DirectionLobe::fit`]), which a run sends the copies of the
///    decay photons born in it into.
///
/// [`DirectionLobe::fit`]: crate::variance_reduction::DirectionLobe::fit
///
/// `settings.max_runtime` bounds the whole generation; with only
/// `settings.total_particles`, the pilot runs a quarter of them and the
/// importance pass the rest, split between its parts as its time is.
pub fn generate_decay_photon_weight_windows(
    model: &Model,
    configurations: &[Layout],
    sources: &[Vec<ParticleSource>],
    steps: &[Step],
    tallies: &[Arc<Tally>],
    settings: &TransportSettings,
) -> Result<DoseWindows, String> {
    check_inputs(configurations.len(), steps, tallies, settings)?;
    let timer = crate::util::timer::Timer::start();
    let left = |share: f64| {
        settings
            .max_runtime
            .map(|t| (t - timer.elapsed_secs()).max(1.0) * share)
    };
    // The model's own windows, if any, are not used, as
    // [`Model::generate_weight_windows`] does not use them.
    let (mut machine, plan) = dose_model(model, configurations, sources, steps, tallies)?;
    machine.variance_reduction = Vec::new();
    let windows_of = |fields, step_weights| DoseWindows {
        fields,
        step_weights,
        step_configurations: plan.step_configurations(),
        layouts: configurations.iter().map(saved_layout).collect(),
        report: None,
    };

    // 1. Neutron flux windows, which the first passes run under in every
    // stage.
    let (flux, mut report) = neutron_flux_windows(model, configurations, &plan, settings)?;
    let fields = plan.stage_configurations().into_iter();
    let flux_windows = windows_of(
        fields
            .map(|configuration| DoseWindowField {
                configuration,
                window: flux.clone(),
            })
            .collect(),
        Vec::new(),
    );

    // 2. The pilot: each step's dose per tally bin.
    let pilot_histories = settings.total_particles.map(|n| (n / 4).max(1));
    let pilot_settings = TransportSettings {
        max_runtime: left(PILOT_SHARE),
        total_particles: pilot_histories,
        seed: pass_seed(settings.seed, 1),
        ..settings.clone()
    };
    let (aim, pilot) = run_pilot(&machine, &plan, &flux_windows, &pilot_settings)?;
    report["pilot"] = pilot;
    report["step_weights"] = aim.step_weights.clone().into();

    // 3. The importance pass: a first part under the flux windows, and the
    // rest under windows from it, or under the flux windows too when it
    // resolved no neutron importance to scale them by.
    let photon_groups = WeightWindowGeneratorDeGVR::with_kept_edges(
        WeightWindowGeneratorDeGVR::importance_energy_bins(ParticleType::Photon),
        &machine.tally_energy_edges(ParticleType::Photon),
    );
    let (bins, direction_bins) = importance_fields(&plan, &flux, &photon_groups)?;
    let pass = ImportancePass {
        machine: &machine,
        plan: &plan,
        bins: &bins,
        direction_bins,
        aim: &aim,
    };
    let births = plan.stage_births(&machine, BIRTHS);
    let stage_configurations: Vec<usize> = plan.stages.iter().map(|s| s.configuration).collect();
    let windows_from = |tally: &ImportanceTally| {
        windows_from_importance(
            &bins,
            tally,
            &flux,
            &stage_configurations,
            &births,
            FLUX_WINDOW_RATIO,
        )
    };
    let histories = (settings.total_particles.zip(pilot_histories))
        .map(|(n, pilot)| n.saturating_sub(pilot).max(1));
    let first_histories = histories.map(|n| ((n as f64 * IMPORTANCE_FIRST_SHARE) as usize).max(1));
    let (mut tally, mut first) = pass.run(
        &flux_windows,
        &TransportSettings {
            max_runtime: left(IMPORTANCE_FIRST_SHARE),
            total_particles: first_histories,
            seed: pass_seed(settings.seed, 2),
            ..settings.clone()
        },
    )?;
    let interim = windows_from(&tally)
        .ok()
        .map(|(fields, ..)| windows_of(fields, aim.step_weights.clone()));
    let (rest_tally, mut rest) = pass.run(
        interim.as_ref().unwrap_or(&flux_windows),
        &TransportSettings {
            max_runtime: left(1.0),
            total_particles: histories
                .zip(first_histories)
                .map(|(n, first)| n.saturating_sub(first).max(1)),
            seed: pass_seed(settings.seed, 3),
            ..settings.clone()
        },
    )?;
    tally.merge(&rest_tally);

    // 4. The windows.
    let (mut fields, known_share, score_share, scale) = windows_from(&tally)?;
    first["photon_copies"] = IMPORTANCE_PHOTON_COPIES.into();
    first["known_share"] = known_share.into();
    first["resolved_score_share"] = score_share.into();
    rest["under_interim_windows"] = interim.is_some().into();
    report["importance"] = first;
    report["importance_rest"] = rest;
    report["fields"] = fields.iter().map(field_report).collect();
    report["source_scale"] = scale.into();
    report["seconds"] = timer.elapsed_secs().into();
    // On the grid, so a fixed seed gives the same windows on every call and
    // on any number of threads (see `WeightWindowBounds::snap_to_grid`).
    for f in &mut fields {
        f.window.snap_to_grid();
    }
    let windows = DoseWindows {
        report: Some(report),
        ..windows_of(fields, aim.step_weights.clone())
    };
    windows.validate()?;
    for f in crate::ww_diagnose::check_dose_generation(&windows) {
        eprintln!("WARNING: {}", f.printed());
    }
    Ok(windows)
}

/// The upper bound over the lower one of the windows a generation makes.
const FLUX_WINDOW_RATIO: f64 = 5.0;

/// Neutron flux windows for the first stage's configuration, on the default
/// window mesh in the groups an importance is estimated in, and the start of
/// the generation's report.
fn neutron_flux_windows(
    model: &Model,
    configurations: &[Layout],
    plan: &DosePlan,
    settings: &TransportSettings,
) -> Result<(WeightWindowBounds, serde_json::Value), String> {
    let first = &plan.stages[0];
    let mut stand_in = configure(model, &[configurations[first.configuration].clone()])?;
    stand_in.sources = first.sources.clone();
    stand_in.tallies = Vec::new();
    stand_in.convergence_targets = Vec::new();
    stand_in.variance_reduction = Vec::new();
    stand_in.use_decay_photons = false;
    stand_in.transport_secondary_photons = false;
    let mut generator = WeightWindowGeneratorDeGVR {
        mesh: yamc_tallies::RegularRectangularMesh::try_new([0.0; 3], [1.0; 3], [1, 1, 1])?,
        energy_bins: Some(WeightWindowGeneratorDeGVR::importance_energy_bins(
            ParticleType::Neutron,
        )),
        particles: vec![ParticleType::Neutron],
        photon_energy: None,
        density_reduction: None,
        ratio: FLUX_WINDOW_RATIO,
        survival_factor: 3.0,
        max_split: 10,
        weight_floor: 1e-38,
        auto_energy_groups: false,
        targets: Vec::new(),
        importance: false,
    };
    generator.mesh = stand_in.default_window_mesh(&generator)?;
    let (mut windows, made) = stand_in.generate_weight_windows(
        &generator,
        &TransportSettings {
            max_runtime: settings.max_runtime.map(|t| t * FLUX_SHARE),
            ..settings.clone()
        },
        Some(crate::variance_reduction::DEGVR_RELATIVE_ERROR),
    )?;
    let report = serde_json::json!({
        "mesh_shape": generator.mesh.shape(),
        "flux": {
            "density_reduction": made.density_reduction,
            "fiducial_histories": made.fiducial.n_histories,
            "asymptotic_histories": made.asymptotic.n_histories,
        },
    });
    Ok((windows.remove(0), report))
}

/// What a generation aims its windows at, from the pilot's doses.
struct Aim {
    /// See [`step_weights`].
    step_weights: Vec<f64>,
    /// See [`credit_weights`].
    credit: Vec<Option<Vec<f64>>>,
}

/// Run `machine` through the schedule for each step's dose in every tally
/// bin, and what they weigh the importance pass by, with a report entry.
fn run_pilot(
    machine: &Model,
    plan: &DosePlan,
    windows: &DoseWindows,
    settings: &TransportSettings,
) -> Result<(Aim, serde_json::Value), String> {
    let mut pass = machine.clone();
    pass.generation_pass = true;
    let mut out = None;
    pass.run_staged(
        settings,
        StagedRun::ShutdownDose {
            plan,
            options: DoseRunOptions {
                windows: Some(windows),
                generation: true,
                ..Default::default()
            },
            out: &mut out,
        },
    )?;
    let run = out.ok_or("the pilot run returned no statistics")?;
    let means: Vec<Vec<f64>> = run.per_tally.iter().map(|t| t.mean.clone()).collect();
    let configurations = plan.step_configurations();
    // On the grid, as the windows are (see `WeightWindowBounds::snap_to_grid`):
    // they scale a decay photon's weight against the photon windows, in the
    // importance pass and in a run.
    let aim = Aim {
        step_weights: step_weights(&means, configurations.len(), &configurations)
            .into_iter()
            .map(crate::variance_reduction::snapped_to_grid)
            .collect(),
        credit: credit_weights(&means),
    };
    if aim.credit.iter().all(|w| w.is_none()) {
        return Err(format!(
            "the pilot run of {} histories scored nothing in any tally, so there is no \
             dose to aim the windows at: give the generation more time",
            histories(&run)
        ));
    }
    Ok((aim, pass_report(&pass, histories(&run))))
}

fn histories(run: &DoseRun) -> u64 {
    run.per_tally.first().map_or(0, |t| t.n_histories)
}

/// The report entry of a generation's `pass` of `histories`, once run.
fn pass_report(pass: &Model, histories: u64) -> serde_json::Value {
    with_counts(
        serde_json::json!({
            "histories": histories,
            "transport_time": pass.last_transport_secs.unwrap_or(0.0),
        }),
        pass.last_weight_window_counts.as_ref(),
    )
}

/// The bins the importance pass credits, on `flux`'s mesh: a photon field per
/// observation view in `photon_groups`, then a neutron field per stage
/// configuration, and how many bins the photon fields have. They come first
/// as only they keep sums by direction (see [`windows_from_importance`]).
fn importance_fields(
    plan: &DosePlan,
    flux: &WeightWindowBounds,
    photon_groups: &[f64],
) -> Result<(ImportanceBins, usize), String> {
    let field = |particle, groups: Option<Vec<f64>>| {
        let nb = groups.as_ref().map_or(1, |g| g.len() - 1) * flux.num_voxels();
        WeightWindowBounds {
            particle,
            energy_bins: groups,
            lower_bounds: vec![0.0; nb],
            upper_bounds: vec![1.0; nb],
            ..flux.clone()
        }
    };
    let mut views: Vec<usize> = Vec::new();
    for c in plan.step_configurations() {
        if !views.contains(&c) {
            views.push(c);
        }
    }
    let photons = field(ParticleType::Photon, Some(photon_groups.to_vec()));
    let neutrons = field(ParticleType::Neutron, flux.energy_bins.clone());
    let direction_bins = views.len() * photons.lower_bounds.len();
    let fields = (views.iter().map(|&c| (photons.clone(), Some(c as u16))))
        .chain(
            plan.stage_configurations()
                .into_iter()
                .map(|c| (neutrons.clone(), Some(c as u16))),
        )
        .collect();
    Ok((ImportanceBins::by_configuration(fields)?, direction_bins))
}

/// A generation's importance pass, run in parts.
struct ImportancePass<'a> {
    machine: &'a Model,
    plan: &'a DosePlan,
    bins: &'a ImportanceBins,
    direction_bins: usize,
    aim: &'a Aim,
}

impl ImportancePass<'_> {
    /// One part under `windows`: its importances and its report entry.
    fn run(
        &self,
        windows: &DoseWindows,
        settings: &TransportSettings,
    ) -> Result<(ImportanceTally, serde_json::Value), String> {
        let mut pass = self.machine.clone();
        pass.generation_pass = true;
        pass.importance_estimation = Some(ImportanceRequest {
            bins: self.bins.clone(),
            credit: vec![None; self.aim.credit.len()],
            direction_bins: self.direction_bins,
        });
        let mut out = None;
        pass.run_staged(
            settings,
            StagedRun::ShutdownDose {
                plan: self.plan,
                options: DoseRunOptions {
                    windows: Some(windows),
                    step_weights: Some(self.aim.step_weights.clone()),
                    credit: Some(self.aim.credit.clone()),
                    photon_copies: IMPORTANCE_PHOTON_COPIES,
                    generation: true,
                    data: None,
                },
                out: &mut out,
            },
        )?;
        let tally = pass
            .last_importance
            .take()
            .ok_or("the importance pass kept no importances")?;
        Ok((tally, pass_report(&pass, out.as_ref().map_or(0, histories))))
    }
}

/// A field's report entry.
fn field_report(f: &DoseWindowField) -> serde_json::Value {
    let lobes = f.window.direction_lobes.as_ref();
    serde_json::json!({
        "particle": match f.window.particle {
            ParticleType::Neutron => "neutron",
            ParticleType::Photon => "photon",
        },
        "layout": f.configuration,
        "lobes": lobes.map_or(0, |l| l.iter().filter(|x| x.is_some()).count()),
    })
}

/// Per tally, the weight each folded bin's score is credited with: one over
/// its mean, or over the tally's least scored mean where the pilot left it
/// unscored; `None` for a tally the pilot never scored.
fn credit_weights(means: &[Vec<f64>]) -> Vec<Option<Vec<f64>>> {
    means
        .iter()
        .map(|mean| {
            let floor = mean
                .iter()
                .copied()
                .filter(|m| *m > 0.0 && m.is_finite())
                .fold(f64::INFINITY, f64::min);
            floor.is_finite().then(|| {
                mean.iter()
                    .map(|&m| {
                        if m > 0.0 && m.is_finite() {
                            1.0 / m
                        } else {
                            1.0 / floor
                        }
                    })
                    .collect()
            })
        })
        .collect()
}

/// Per step, its weight `u_s` in the class factors: over every tally bin the
/// pilot scored, the mean of how many times smaller that bin's dose is at
/// step `s` than its geometric mean over the steps observed in the same
/// configuration. One over the dose for a tally of one bin, within a factor
/// common to the view (which the photon windows of the view do not see). A
/// step the pilot scored nowhere takes the largest weight of its view.
fn step_weights(means: &[Vec<f64>], n_steps: usize, step_configurations: &[usize]) -> Vec<f64> {
    let mut u = vec![f64::NAN; n_steps];
    let mut views: Vec<usize> = step_configurations.to_vec();
    views.sort_unstable();
    views.dedup();
    for view in views {
        let in_view: Vec<usize> = (0..n_steps)
            .filter(|&s| step_configurations[s] == view)
            .collect();
        let mut sum = vec![0.0; n_steps];
        let mut count = vec![0usize; n_steps];
        for mean in means {
            let width = mean.len() / n_steps.max(1);
            for b in 0..width {
                let d: Vec<(usize, f64)> = in_view
                    .iter()
                    .map(|&s| (s, mean[s * width + b]))
                    .filter(|(_, x)| *x > 0.0 && x.is_finite())
                    .collect();
                if d.is_empty() {
                    continue;
                }
                let g = (d.iter().map(|(_, x)| x.ln()).sum::<f64>() / d.len() as f64).exp();
                for (s, x) in d {
                    sum[s] += g / x;
                    count[s] += 1;
                }
            }
        }
        let largest = in_view
            .iter()
            .filter(|&&s| count[s] > 0)
            .map(|&s| sum[s] / count[s] as f64)
            .fold(0.0_f64, f64::max);
        for &s in &in_view {
            u[s] = if count[s] > 0 {
                sum[s] / count[s] as f64
            } else if largest > 0.0 {
                largest
            } else {
                1.0
            };
        }
    }
    u
}

/// The windows of every field of `bins` from the importances in `tally`
/// (upper bounds `ratio` times the lower), scaled by one factor so the
/// source neutrons `births` (per stage, the stage in configuration
/// `stage_configurations[stage]`) start at their survival weight; with each
/// field's share of windows resting on an importance, its share of the
/// credited score that passed through bins with one, and the factor.
#[allow(clippy::type_complexity)]
fn windows_from_importance(
    bins: &ImportanceBins,
    tally: &ImportanceTally,
    flux: &WeightWindowBounds,
    stage_configurations: &[usize],
    births: &[Vec<Particle>],
    ratio: f64,
) -> Result<(Vec<DoseWindowField>, Vec<f64>, Vec<f64>, Option<f64>), String> {
    let nv = flux.num_voxels();
    let importance = |b: usize| {
        let s: f64 = tally.score.iter().map(|slot| slot[b]).sum();
        let w = tally.weight[b];
        if w > 0.0
            && s > 0.0
            && tally.entries[b] >= crate::model::IMPORTANCE_MIN_ENTRIES
            && tally.scored[b] >= crate::model::IMPORTANCE_MIN_SCORED
        {
            Some(s / w)
        } else {
            None
        }
    };
    // One scale: the neutron importances matched to the flux windows where
    // both are known (the flux windows fill in where the importance is not).
    let (mut sum, mut count) = (0.0, 0usize);
    for (f, offset, _) in bins.fields() {
        if f.particle != ParticleType::Neutron {
            continue;
        }
        for (b, &l) in flux.lower_bounds.iter().enumerate() {
            if let Some(i) = importance(offset + b)
                && l > 0.0
            {
                sum += (l * i).ln();
                count += 1;
            }
        }
    }
    if count == 0 {
        return Err(
            "the importance pass resolved no neutron importance: give the \
                    generation more time"
                .into(),
        );
    }
    let k = (sum / count as f64).exp();
    let mut out = Vec::new();
    let mut known_share = Vec::new();
    let mut score_share = Vec::new();
    for (f, offset, configuration) in bins.fields() {
        let configuration = configuration.map_or(0, usize::from);
        let n = f.lower_bounds.len();
        let mut lower = vec![-1.0; n];
        let mut resolved = vec![false; n];
        for b in 0..n {
            if let Some(i) = importance(offset + b) {
                lower[b] = k / i;
                resolved[b] = true;
            } else if f.particle == ParticleType::Neutron {
                lower[b] = flux.lower_bounds[b];
            }
        }
        // A photon bin the pass entered often without resolving its
        // importance: a window from the weight that entered it (a flux, as
        // the neutrons' fallback is), matched on a log average to the
        // field's resolved windows. Photons born where few go on to score
        // are then rouletted, not transported at full weight.
        if f.particle == ParticleType::Photon {
            let entered: Vec<Option<f64>> = (offset..offset + n)
                .map(|b| {
                    (tally.entries[b] >= crate::model::IMPORTANCE_MIN_ENTRIES
                        && tally.weight[b] > 0.0)
                        .then(|| tally.weight[b])
                })
                .collect();
            crate::model::windows_from_entered_weight(&mut lower, &resolved, &entered);
        }
        let windowed = lower.iter().filter(|&&l| l > 0.0).count();
        known_share.push(if windowed > 0 {
            resolved.iter().filter(|&&r| r).count() as f64 / windowed as f64
        } else {
            0.0
        });
        // The credited score through the field's bins, and the part of it
        // through bins with an importance: a score is credited to every bin
        // its track and ancestors entered, so this is the share of the
        // scoring paths the windows rest on an importance along.
        let (mut through, mut through_resolved) = (0.0, 0.0);
        for (b, &r) in resolved.iter().enumerate() {
            let s: f64 = tally.score.iter().map(|slot| slot[offset + b]).sum();
            through += s;
            if r {
                through_resolved += s;
            }
        }
        score_share.push(if through > 0.0 {
            through_resolved / through
        } else {
            0.0
        });
        crate::model::raise_unresolved_windows(&mut lower, &resolved, nv);
        let upper = lower
            .iter()
            .map(|&l| if l >= 0.0 { ratio * l } else { -1.0 })
            .collect();
        // A photon window's lobes: each resolved bin's, where its sums by
        // direction rest on enough scores (as in
        // `Model::generate_weight_windows`). Decay photons are emitted
        // evenly over directions, so a run sends their copies into them.
        // Neutron windows get none: with them as well, the figure of merit
        // was 0.96 to 1.00 of the photon lobes' alone.
        let direction_lobes = tally
            .by_direction
            .as_deref()
            .filter(|_| f.particle == ParticleType::Photon)
            .and_then(|dt| {
                let to_fit: Vec<usize> = (0..n)
                    .filter(|&b| {
                        resolved[b]
                            && dt.entries[offset + b] >= crate::model::IMPORTANCE_MIN_ENTRIES
                            && dt.scored[offset + b] >= crate::model::IMPORTANCE_LOBE_MIN_SCORED
                    })
                    .collect();
                let fitted: Vec<(usize, Option<crate::variance_reduction::DirectionLobe>)> = to_fit
                    .par_iter()
                    .map(|&b| {
                        (
                            b,
                            crate::variance_reduction::DirectionLobe::fit(&dt.sums[offset + b]),
                        )
                    })
                    .collect();
                let mut lobes = vec![None; n];
                for (b, lobe) in fitted {
                    lobes[b] = lobe;
                }
                lobes.iter().any(Option::is_some).then_some(lobes)
            });
        let mut window = WeightWindowBounds {
            lower_bounds: lower,
            upper_bounds: upper,
            direction_lobes,
            ..f.clone()
        };
        let own_births: Vec<Particle> = if f.particle == ParticleType::Neutron {
            stage_configurations
                .iter()
                .zip(births)
                .filter(|(c, _)| **c == configuration)
                .flat_map(|(_, b)| b.iter().cloned())
                .collect()
        } else {
            Vec::new()
        };
        window.clamp_isolated_windows(window.max_split as f64, &own_births);
        out.push(DoseWindowField {
            configuration,
            window,
        });
    }
    // Every field scaled by one factor, from the births in their stages'
    // neutron windows.
    let (mut sum, mut n) = (0.0, 0usize);
    for (stage, stage_births) in births.iter().enumerate() {
        let Some(c) = stage_configurations.get(stage) else {
            continue;
        };
        let Some(w) = out
            .iter()
            .find(|f| f.configuration == *c && f.window.particle == ParticleType::Neutron)
        else {
            continue;
        };
        for b in stage_births.iter().filter(|b| b.weight > 0.0) {
            if let Some((lower, _)) = w
                .window
                .locate(b.position, b.energy)
                .and_then(|i| w.window.bounds_near(i, b.position))
                .filter(|(l, _)| *l > 0.0)
            {
                sum += (w.window.survival_factor * lower / b.weight).ln();
                n += 1;
            }
        }
    }
    let scale = (n > 0)
        .then(|| (-sum / n as f64).exp())
        .filter(|f| f.is_finite() && *f > 0.0);
    if let Some(factor) = scale {
        for f in &mut out {
            for (l, u) in f
                .window
                .lower_bounds
                .iter_mut()
                .zip(f.window.upper_bounds.iter_mut())
            {
                if *l >= 0.0 {
                    *l *= factor;
                    *u *= factor;
                }
            }
        }
    }
    Ok((out, known_share, score_share, scale))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(particle: ParticleType, lower: f64) -> WeightWindowBounds {
        WeightWindowBounds {
            mesh: yamc_tallies::RegularRectangularMesh::try_new([0.0; 3], [1.0; 3], [2, 1, 1])
                .unwrap(),
            particle,
            energy_bins: None,
            lower_bounds: vec![lower, -1.0],
            upper_bounds: vec![5.0 * lower, -1.0],
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 1e-38,
            checks: None,
            crossing_factor: crate::variance_reduction::DEFAULT_CROSSING_FACTOR,
            interpolated: false,
            scatter_aim: true,
            direction_lobes: None,
        }
    }

    fn windows() -> DoseWindows {
        DoseWindows {
            fields: vec![
                DoseWindowField {
                    configuration: 0,
                    window: window(ParticleType::Neutron, 0.5),
                },
                DoseWindowField {
                    configuration: 0,
                    window: window(ParticleType::Photon, 0.25),
                },
                DoseWindowField {
                    configuration: 1,
                    window: window(ParticleType::Photon, 0.125),
                },
            ],
            step_weights: vec![1.0, 2.0, 0.5],
            step_configurations: vec![0, 0, 1],
            layouts: layouts().iter().map(saved_layout).collect(),
            report: Some(serde_json::json!({"seconds": 1.5})),
        }
    }

    /// The rod where it was built, then moved 200 cm up.
    fn layouts() -> Vec<Layout> {
        let up = crate::geometry::body::Placement::translation([0.0, 0.0, 200.0]).unwrap();
        vec![Layout::new(), Layout::from([("rod".to_string(), Some(up))])]
    }

    fn step(configuration: usize) -> Step {
        Step {
            rate: 0.0,
            duration: 1.0,
            configuration,
            source: None,
        }
    }

    #[test]
    fn a_window_is_found_by_particle_and_configuration() {
        let w = windows();
        assert_eq!(
            w.window(ParticleType::Photon, 1).unwrap().lower_bounds[0],
            0.125
        );
        assert!(w.window(ParticleType::Neutron, 1).is_none());
        assert!(w.validate().is_ok());
    }

    #[test]
    fn two_windows_for_one_particle_and_configuration_are_refused() {
        let mut w = windows();
        w.fields[2].configuration = 0;
        assert!(w.validate().unwrap_err().contains("configuration"));
    }

    #[test]
    fn windows_serve_only_a_schedule_in_their_configurations() {
        let w = windows();
        let here = layouts();
        assert!(w
            .check_schedule(&here, &[step(0), step(0), step(1)])
            .is_ok());
        assert!(w
            .check_schedule(&here, &[step(0), step(1), step(1)])
            .is_err());
        assert!(w.check_schedule(&here, &[step(0), step(0)]).is_err());
    }

    #[test]
    fn windows_serve_only_a_schedule_in_their_layouts() {
        let w = windows();
        let steps = [step(0), step(0), step(1)];
        // The same steps, with the rod moved elsewhere or taken out in the
        // second layout: numbered alike, but other layouts.
        let mut moved = layouts();
        moved[1].insert(
            "rod".into(),
            Some(crate::geometry::body::Placement::translation([0.0, 0.0, -150.0]).unwrap()),
        );
        let err = w.check_schedule(&moved, &steps).unwrap_err();
        assert!(err.contains("body 'rod' is moved by (0, 0, -150)"), "{err}");
        let mut removed = layouts();
        removed[1].insert("rod".into(), None);
        let err = w.check_schedule(&removed, &steps).unwrap_err();
        assert!(err.contains("taken out here"), "{err}");
        assert!(err.contains("at step 2"), "{err}");
    }

    #[test]
    fn each_pass_of_a_generation_samples_its_own_histories() {
        let seeds = [1, pass_seed(1, 1), pass_seed(1, 2), pass_seed(2, 1)];
        for (i, a) in seeds.iter().enumerate() {
            assert!(seeds[i + 1..].iter().all(|b| b != a), "{seeds:?}");
        }
    }

    #[test]
    fn windows_survive_an_arrow_round_trip() {
        let w = windows();
        let back = DoseWindows::from_arrow_bytes(&w.to_arrow_bytes().unwrap()).unwrap();
        assert_eq!(back, w);
        assert!(DoseWindows::from_arrow_bytes(b"not arrow").is_err());
    }

    #[test]
    fn windows_rest_on_resolved_importances_and_fall_back_where_not() {
        let three = |particle, lower: Vec<f64>| WeightWindowBounds {
            mesh: yamc_tallies::RegularRectangularMesh::try_new(
                [0.0; 3],
                [3.0, 1.0, 1.0],
                [3, 1, 1],
            )
            .unwrap(),
            upper_bounds: lower.iter().map(|l| 5.0 * l).collect(),
            lower_bounds: lower,
            ..window(particle, 1.0)
        };
        let flux = three(ParticleType::Neutron, vec![1.0, 0.1, 5.0]);
        let bins = ImportanceBins::by_configuration(vec![
            (flux.clone(), Some(0)),
            (three(ParticleType::Photon, vec![1.0; 3]), Some(0)),
        ])
        .unwrap();
        let mut tally = ImportanceTally::new(6);
        // (entries, scored, weight entered, score credited) per bin.
        let ledger = [
            (100, 50, 10.0, 10.0),  // neutron 0: importance 1, matches its flux window 1
            (5, 1, 1.0, 0.0),       // neutron 1: unresolved, flux window 0.1
            (3, 0, 1.0, 0.0),       // neutron 2: unresolved, flux window 5
            (100, 20, 100.0, 50.0), // photon 0: importance 0.5
            (40, 2, 400.0, 1.0),    // photon 1: entered often, few scores
            (5, 0, 1.0, 0.0),       // photon 2: barely entered
        ];
        for (b, &(entries, scored, weight, score)) in ledger.iter().enumerate() {
            tally.entries[b] = entries;
            tally.scored[b] = scored;
            tally.weight[b] = weight;
            tally.score[0][b] = score;
        }
        let (fields, known, score_share, scale) =
            windows_from_importance(&bins, &tally, &flux, &[0], &[Vec::new()], 5.0).unwrap();
        assert!(scale.is_none());
        // Neutrons: the importance where resolved, the flux window elsewhere,
        // raised to the lowest resolved one.
        assert_eq!(fields[0].window.lower_bounds, vec![1.0, 1.0, 5.0]);
        // Photons: 1 / importance (in the neutrons' scale) where resolved; the
        // entered weight, scaled to the resolved bins, where entered often;
        // nothing where barely entered.
        let photon = &fields[1].window;
        assert_eq!(photon.particle, ParticleType::Photon);
        assert!((photon.lower_bounds[0] - 2.0).abs() < 1e-12);
        assert!((photon.lower_bounds[1] - 8.0).abs() < 1e-12);
        assert_eq!(photon.lower_bounds[2], -1.0);
        assert!((photon.upper_bounds[1] - 40.0).abs() < 1e-12);
        assert_eq!(known, vec![1.0 / 3.0, 0.5]);
        // All the neutrons' credited score passed through resolved bins; of
        // the photons', 50 of 51.
        assert_eq!(score_share[0], 1.0);
        assert!((score_share[1] - 50.0 / 51.0).abs() < 1e-12);
    }

    #[test]
    fn a_layout_whose_scoring_paths_went_unresolved_is_reported() {
        let mut w = windows();
        // Hand-made windows say nothing.
        w.report = None;
        assert!(crate::ww_diagnose::check_dose_generation(&w).is_empty());
        // The neutrons and the first layout's photons are well resolved; the
        // second layout's photons (step 2) are not.
        w.report = Some(serde_json::json!({"importance": {
            "resolved_score_share": [0.98, 0.6, 0.07],
            "known_share": [0.01, 0.02, 0.01],
        }}));
        let findings = crate::ww_diagnose::check_dose_generation(&w);
        assert_eq!(findings.len(), 1);
        let f = &findings[0];
        assert_eq!(f.code, "importance_paths_unresolved");
        assert_eq!(f.particle, Some(ParticleType::Photon));
        assert!(f.message.contains("layout 1 (step 2)"), "{}", f.message);
        assert!(f.message.contains("7%"), "{}", f.message);
        assert_eq!(f.values["layout"], 1.0);
        assert_eq!(f.values["known_share"], 0.01);
    }

    #[test]
    fn a_run_reports_steps_a_few_histories_carry_and_what_to_do() {
        use crate::shutdown_dose::{DoseTally, ShutdownDose};
        use crate::ww_diagnose::{check_dose_run, DoseRunWindows};
        let mut tally = Tally::default();
        tally.name = Some("dose".into());
        let tally = Arc::new(tally);
        // Three steps in layouts 0, 0 and 1 (as `windows()`), two bins: step 0
        // is well sampled, step 1 has one bin a few histories carry, and
        // step 2 one more; nothing is unscored.
        let dose = |histories: u64| ShutdownDose {
            tallies: vec![DoseTally {
                mean: vec![vec![1.0, 2.0], vec![1.0, 0.5], vec![0.1, 0.0]],
                standard_deviation: vec![vec![0.0; 2]; 3],
                variance_of_variance: vec![vec![0.01, 0.02], vec![0.03, 0.4], vec![0.2, 0.9]],
                ..DoseTally::default()
            }],
            histories,
            ..ShutdownDose::default()
        };
        let steps = [0, 0, 1];
        let tallies = [tally];
        let check = |d: &ShutdownDose, w| check_dose_run(d, &tallies, &steps, w);
        // Too few histories to judge.
        assert!(check(&dose(50), DoseRunWindows::None).is_empty());
        let found = check(&dose(1000), DoseRunWindows::None);
        assert_eq!(found.len(), 2);
        assert!(found.iter().all(|f| f.code == "step_undersampled"));
        assert_eq!(found[0].tally.as_deref(), Some("dose"));
        assert_eq!(found[0].values["step"], 1.0);
        assert_eq!(found[0].bins, vec![1]);
        assert_eq!(found[0].values["worst_variance_of_variance"], 0.4);
        // A zero bin is not judged.
        assert_eq!(found[1].values["step"], 2.0);
        assert_eq!(found[1].bins, vec![0]);
        assert!(found[0]
            .suggest
            .contains("generate_weight_windows(schedule="));
        // Under windows made for the schedule, what to do follows from their
        // generation: step 1 rests on layout 0's photon windows and the
        // neutron windows, well resolved; step 2 on layout 1's, which are not.
        let mut w = windows();
        w.report = Some(serde_json::json!({"importance": {
            "resolved_score_share": [0.98, 0.6, 0.07],
        }}));
        let found = check(&dose(1000), DoseRunWindows::Dose(&w));
        assert_eq!(found.len(), 2);
        assert!(
            found[0].suggest.starts_with("Run longer"),
            "{}",
            found[0].suggest
        );
        assert_eq!(found[0].values["resolved_score_share"], 0.6);
        assert!(
            found[1].suggest.contains("generate them longer"),
            "{}",
            found[1].suggest
        );
        assert!(
            found[1].suggest.contains("photon windows of layout 1"),
            "{}",
            found[1].suggest
        );
        assert_eq!(found[1].values["resolved_score_share"], 0.07);
        // A step that scored nothing where others scored is unmeasured.
        let mut d = dose(1000);
        d.tallies[0].mean[2] = vec![0.0, 0.0];
        let found = check(&d, DoseRunWindows::Model);
        assert_eq!(found.len(), 2);
        assert_eq!(found[1].code, "step_unscored");
        assert_eq!(found[1].values["layout"], 1.0);
        assert!(found[1].message.contains("roulette"));
        assert!(found[0].suggest.contains("one set for every step"));
        let found = check(&d, DoseRunWindows::None);
        assert_eq!(found[1].code, "step_unscored");
        assert!(!found[1].message.contains("roulette"));
        // A tally that scored nowhere says nothing per step.
        d.tallies[0].mean = vec![vec![0.0; 2]; 3];
        assert!(check(&d, DoseRunWindows::None).is_empty());
    }

    #[test]
    fn a_bin_is_credited_one_over_its_mean() {
        let credit = credit_weights(&[vec![2.0, 0.0, 4.0], vec![0.0, 0.0]]);
        // An unscored bin takes the tally's smallest scored mean.
        assert_eq!(credit[0].as_deref(), Some(&[0.5, 0.5, 0.25][..]));
        assert!(credit[1].is_none());
    }

    #[test]
    fn steps_weigh_one_over_their_dose_within_a_view() {
        // One tally of one bin; steps 0 and 1 in view 0, step 2 in view 1.
        let u = step_weights(&[vec![4.0, 1.0, 7.0]], 3, &[0, 0, 1]);
        // Within view 0, step 1 (a quarter the dose) weighs four times as much.
        assert!((u[1] / u[0] - 4.0).abs() < 1e-12, "{u:?}");
        // A view of one step weighs 1, whatever its dose.
        assert!((u[2] - 1.0).abs() < 1e-12, "{u:?}");
        // A step the pilot never scored takes its view's largest weight.
        let u = step_weights(&[vec![4.0, 1.0, 0.0, 7.0]], 4, &[0, 0, 0, 1]);
        assert!((u[2] - u[1]).abs() < 1e-12, "{u:?}");
    }
}
