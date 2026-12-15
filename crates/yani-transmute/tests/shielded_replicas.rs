//! Uncertainty replicas of a self-shielded collapse re-solve their own flux
//! shape.
//!
//! The fixtures are cached ENDF/B-VIII.1 directories with the
//! `covariance.arrow` the converter writes from the committed MF=2 and MF=32
//! evaluations: first-order rows on elastic (MT 2) and capture (MT 102) over
//! the resolved range and the cross block between them, and where a test asks
//! for them, `resonance_parameters.arrow`.
//!
//! Th232's low resonances are mostly capture (21.8 eV: about 25 meV
//! radiative width against 2 meV neutron width), and a 0.1 mm thorium foil
//! shields them strongly. With the flux shape held at nominal a replica's
//! capture rate moves by its cross section's draw; with the shape re-solved
//! a larger capture deepens its own dip, which takes back most of the
//! increase, so the spread narrows. The spectrum is `1/E` over the resolved
//! range, so the resonances and not the thermal `1/v` tail make the capture
//! rate, and the observable is the capture product after a one-second
//! irradiation, the capture rate times the fluence, so its relative sigma is
//! the capture rate's.
//!
//! Self-skips when the nuclear-data fixtures are missing.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use endf::mf::covariance::NiSubsection;
use yamc_materials::Material;
use yamc_nuclide::covariance::{CovarianceBlock, CovarianceData};
use yani_transmute::covariance_fold::{fold_rate_covariance, TransportField};
use yani_transmute::multigroup::compute_multigroup_reaction_rates_shielded;
use yani_transmute::resonance_rates::{ThinnedGrid, TransportResonance, THINNED_STEP};
use yani_transmute::uncertainty::{DataUncertainty, Source};
use yani_transmute::xs_perturbation::{on_full_grid, perturbed_reactions, ResonanceChange, Rows};
use yani_transmute::{
    transmute_material_shielded, MultigroupSpectrum, Shielding, TransmutationResults, TransmuteStep,
};

const TH232_ENDF: &[u8] = include_bytes!("../../endf/fixtures/n-090_Th_232_mf2_mf32.endf.xz");
const W186_ENDF: &[u8] = include_bytes!("../../endf/fixtures/n-074_W_186_mf2_mf32.endf.xz");

/// A 0.1 mm foil: twice its thickness.
const CHORD_CM: f64 = 0.02;
const SEED: u64 = 20261;

/// One fixture nuclide: its name, committed MF=2 and MF=32, density in
/// g/cm3, and the product of its capture.
struct Fixture {
    name: &'static str,
    endf: &'static [u8],
    density: f64,
    product: &'static str,
}

const TH232: Fixture = Fixture {
    name: "Th232",
    endf: TH232_ENDF,
    density: 11.7,
    product: "Th233",
};

const W186: Fixture = Fixture {
    name: "W186",
    endf: W186_ENDF,
    density: 19.3,
    product: "W187",
};

impl Fixture {
    /// A copy of the cached directory with the converter's
    /// `covariance.arrow`, and its `resonance_parameters.arrow` where
    /// `parameters`, or `None` when the fixtures are missing.
    fn directory(&self, tmp: &Path, parameters: bool) -> Option<PathBuf> {
        let cached = PathBuf::from(yamc_test_cache::nuclide(self.name)?);
        let dir = tmp.join(format!("{}.arrow", self.name));
        std::fs::create_dir_all(&dir).expect("mkdir");
        for entry in std::fs::read_dir(&cached).expect("read the cached fixture") {
            let entry = entry.expect("dir entry");
            let name = entry.file_name();
            if entry.path().is_file() && name != "resonance_parameters.arrow" {
                std::fs::copy(entry.path(), dir.join(name)).expect("copy section");
            }
        }
        let evaluation = tmp.join("evaluation.endf");
        let mut raw = Vec::new();
        lzma_rs::xz_decompress(&mut &self.endf[..], &mut raw).expect("fixture decompresses");
        std::fs::write(&evaluation, raw).expect("write evaluation");
        let material = endf::Material::from_file(&evaluation).expect("evaluation parses");
        assert!(
            yamc_convert::covariance::write_covariance(&material, &dir).expect("covariance writes"),
            "the fixture's MF=32 must give first-order rows"
        );
        if parameters {
            assert!(
                yamc_convert::resonance_parameters::write_resonance_parameters(&material, &dir)
                    .expect("resonance parameters write")
            );
        }
        Some(dir)
    }

    fn material(&self, data: &Path) -> Material {
        let mut m = Material::new(
            HashMap::from([(self.name.to_string(), 1.0)]),
            "atom",
            "sum",
            None,
        )
        .expect("material");
        m.density = Some(self.density);
        m.set_temperature("294");
        m.read_nuclear_data(
            &HashMap::from([(self.name.to_string(), data.to_string_lossy().into_owned())]),
            None,
        )
        .expect("read nuclear data");
        m
    }

    /// The capture product in every replica, and its relative sigma.
    fn product(&self, results: &TransmutationResults) -> (Vec<f64>, f64) {
        let values: Vec<f64> = results
            .uncertainty_inventories(0, 1)
            .expect("uncertainty was requested")
            .iter()
            .map(|inventory| inventory.get(self.product).copied().unwrap_or(0.0))
            .collect();
        (values.clone(), relative_sigma(&values))
    }
}

fn relative_sigma(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    var.sqrt() / mean
}

/// The published chain fixture and its branching table, parsed once.
fn loaded() -> &'static (Arc<HashMap<String, yani::ChainNuclide>>, yani::BranchTable) {
    static LOADED: std::sync::OnceLock<(
        Arc<HashMap<String, yani::ChainNuclide>>,
        yani::BranchTable,
    )> = std::sync::OnceLock::new();
    LOADED.get_or_init(|| {
        let dir = yamc_test_cache::chain_dir()
            .expect("the transmutation chain fixture: run scripts/fetch_test_fixtures.py");
        let (chain, branch) = yani::parse_chain_dir(&dir).expect("parse the chain fixture");
        (Arc::new(chain), branch)
    })
}

/// A `1/E` flux on 80 logarithmic groups over the resolved range, from 1 eV
/// to 10 keV.
fn spectrum() -> MultigroupSpectrum {
    let n = 80;
    let (lo, hi): (f64, f64) = (1.0, 1.0e4);
    let boundaries: Vec<f64> = (0..=n)
        .map(|i| lo * (hi / lo).powf(i as f64 / n as f64))
        .collect();
    MultigroupSpectrum {
        masses: vec![1.0 / n as f64; n],
        boundaries,
        flux_error: None,
    }
}

fn run(
    material: &mut Material,
    shielding: Option<&Shielding>,
    samples: usize,
) -> TransmutationResults {
    transmute_material_shielded(
        material,
        &[spectrum()],
        &[TransmuteStep {
            dt: 1.0,
            irradiation: Some((0, 1.0e10)),
        }],
        Arc::clone(&loaded().0),
        &loaded().1,
        Default::default(),
        Some(&DataUncertainty {
            seed: SEED,
            samples: Some(samples),
            sources: vec![Source::CrossSections],
            ..Default::default()
        }),
        shielding,
    )
    .expect("transmute")
}

/// The capture rate's relative sigma at the nominal shape: the evaluation's
/// covariance folded against the collapse it is perturbed around, which is
/// what a replica holding the shape samples. `material` must hold the
/// nuclide's covariance, as a run with uncertainty leaves it.
fn held_shape_sigma(material: &Material, name: &str, shielding: Option<&Shielding>) -> f64 {
    let chain = &loaded().0;
    let s = spectrum();
    let (rates, _, _) = compute_multigroup_reaction_rates_shielded(
        material,
        chain,
        &s.masses,
        &s.boundaries,
        1.0,
        shielding,
    );
    let (folded, _) = fold_rate_covariance(
        material,
        chain,
        &rates,
        &s.masses,
        &s.boundaries,
        shielding,
        &Default::default(),
    );
    let n = &folded[name];
    let i = n
        .kinds
        .iter()
        .position(|k| k == "(n,gamma)")
        .expect("capture is folded");
    n.relative_standard_deviations()[i]
}

/// The standard error of a sigma from `n` normal draws, relative to it.
fn sigma_error(n: usize) -> f64 {
    (1.0 / (2.0 * (n as f64 - 1.0))).sqrt()
}

fn skip(what: &str) {
    eprintln!("skipping: {what} (nuclear-data fixtures missing)");
}

/// Cached Th232 with one MF=33 block as its whole covariance, set on the
/// loaded data so the run reads it rather than any file: capture fully
/// correlated at a relative sigma of 10% over the resolved range, the case
/// where a capture resonance's feedback on its own dip is clearest.
fn thorium_with_correlated_capture(data: &str) -> Material {
    let mut m = Material::new(
        HashMap::from([("Th232".to_string(), 1.0)]),
        "atom",
        "sum",
        None,
    )
    .expect("material");
    m.density = Some(TH232.density);
    m.set_temperature("294");
    m.read_nuclear_data(
        &HashMap::from([("Th232".to_string(), data.to_string())]),
        None,
    )
    .expect("read Th232");
    let block = CovarianceBlock {
        mt: 102,
        subsection_idx: 0,
        block_idx: 0,
        mat1: 0,
        mt1: 102,
        xmf1: 0.0,
        xlfs1: 0.0,
        mtl: 0,
        mat: 0,
        // `lb = 5`, `ls = 1` on one interval: one relative variance.
        data: CovarianceData::Ni(NiSubsection {
            lb: 5,
            ls: 1,
            ne: 2,
            ek: vec![1.0e-5, 4.0e3],
            fkk: vec![0.01],
            ..Default::default()
        }),
    };
    let nuclide = Arc::make_mut(m.nuclide_data.get_mut("Th232").expect("Th232 loaded"));
    nuclide.covariance = Some(Arc::new(vec![block]));
    nuclide.load_scope.covariance = true;
    m
}

/// With the shape re-solved per replica the strongly shielded capture rate
/// spreads far less than at the nominal shape, while an unshielded run
/// spreads as its fold says. Every replica's collapse is re-solved, the count
/// and time are reported, the shielding is no longer listed as held, the
/// replicas spread around the nominal they were drawn about, and a replica is
/// a pure function of the seed and its index.
///
/// Th232's capture, scaled by one factor below 4 keV, in a 0.1 mm foil: its
/// low resonances are mostly capture, so a larger capture there deepens its
/// own dip and takes back part of the increase. Both runs draw the same
/// capture factor per replica, so their spreads compare replica by replica.
#[test]
fn a_resolved_shape_narrows_a_shielded_capture() {
    const N: usize = 32;
    let Some(data) = yamc_test_cache::nuclide("Th232") else {
        return skip("a_resolved_shape_narrows_a_shielded_capture");
    };
    let shielding = Shielding::new(CHORD_CM).expect("a positive chord");

    let mut dilute = thorium_with_correlated_capture(&data);
    let dilute_results = run(&mut dilute, None, N);
    let (_, dilute_sigma) = TH232.product(&dilute_results);
    let dilute_fold = held_shape_sigma(&dilute, "Th232", None);

    let mut foil = thorium_with_correlated_capture(&data);
    let results = run(&mut foil, Some(&shielding), N);
    let (values, resolved) = TH232.product(&results);
    let held = held_shape_sigma(&foil, "Th232", Some(&shielding));
    let info = &results.uncertainty_info[&0];
    let se = sigma_error(N);
    eprintln!(
        "Th232 capture, 10% below 4 keV, 1/E over 1 eV to 10 keV, {N} replicas: dilute \
         sampled {:.3}% against its fold's {:.3}%; a {CHORD_CM} cm chord re-solved {:.3}% \
         against {:.3}% at the nominal shape; {} re-collapses, {:.2} s",
        100.0 * dilute_sigma,
        100.0 * dilute_fold,
        100.0 * resolved,
        100.0 * held,
        info.shielding_recollapses,
        info.shielding_recollapse_seconds,
    );

    // Unshielded, nothing is re-solved and the replicas sample the fold.
    assert!(
        (dilute_sigma / dilute_fold - 1.0).abs() < 3.0 * se,
        "dilute: sampled {dilute_sigma} against the fold's {dilute_fold}"
    );
    let dilute_info = &dilute_results.uncertainty_info[&0];
    assert_eq!(dilute_info.shielding_recollapses, 0);
    assert!(dilute_info.shielding_pointwise.is_empty());

    // Shielded, the spread narrows. The covariance is one capture factor per
    // replica and both runs draw it alike, so a replica holding the shape
    // would move by `held / dilute_fold` of its dilute move, to the bit, and
    // the two sampled sigmas share their sampling noise: their ratio is
    // what to hold against that.
    let ratio = resolved / dilute_sigma;
    let held_ratio = held / dilute_fold;
    assert!(
        ratio < 0.85 * held_ratio,
        "shielded: re-solved {resolved} against {held} at the nominal shape, \
         {ratio} of the dilute spread against {held_ratio}"
    );
    assert_eq!(info.shielding_recollapses, N);
    assert!(info.shielding_recollapse_seconds > 0.0);
    assert!(
        info.shielding_pointwise.contains("Th232"),
        "{:?}",
        info.shielding_pointwise
    );
    assert!(
        info.shielding_rate_level.is_empty(),
        "{:?}",
        info.shielding_rate_level
    );
    assert!(
        !info
            .not_perturbed
            .iter()
            .any(|s| s.contains("self-shielding")),
        "{:?}",
        info.not_perturbed
    );

    // Re-solving moves the spread and not the answer.
    let nominal = results
        .get_nuclide_density(0, "Th233", 1)
        .expect("Th233 is made");
    let mean = values.iter().sum::<f64>() / N as f64;
    assert!(
        (mean / nominal - 1.0).abs() < 4.0 * resolved / (N as f64).sqrt(),
        "mean {mean} against nominal {nominal}, sigma {resolved}"
    );
    let again = run(
        &mut thorium_with_correlated_capture(&data),
        Some(&shielding),
        4,
    );
    assert_eq!(TH232.product(&again).0, values[..4]);
}

/// How far one replica's resonance change computed on the thinned grid is
/// from the change computed at every point.
#[derive(Debug, Default, Clone, Copy)]
struct Difference {
    /// The largest `|thinned - full| / σ'` over the points where the full
    /// grid's perturbed cross section `σ' = σ + full` is positive: relative to
    /// the perturbed cross section itself. Large where `σ'` is small, at the
    /// foot of a resonance whose draw nearly removes it.
    perturbed: f64,
    /// The largest `|thinned - full| / max(σ, σ')`: relative to the larger
    /// of the nominal and the perturbed cross section, which stays defined
    /// where a draw nearly empties a resonance.
    larger: f64,
    /// The largest `|thinned - full|` over the largest `|full|`, per
    /// reaction: relative to the change itself.
    change: f64,
}

impl Difference {
    fn of(
        reactions: &HashMap<i32, Arc<yamc_nuclide::reaction::Reaction>>,
        full: &BTreeMap<i32, Vec<f64>>,
        thinned: &BTreeMap<i32, Vec<f64>>,
    ) -> Self {
        let mut out = Difference::default();
        for (mt, f) in full {
            let Some(base) = reactions.get(mt).map(|r| on_full_grid(r, f.len())) else {
                continue;
            };
            let largest = f.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for ((b, f), t) in base.iter().zip(f).zip(&thinned[mt]) {
                let d = (t - f).abs();
                if b + f > 0.0 {
                    out.perturbed = out.perturbed.max(d / (b + f));
                }
                if b.max(b + f) > 0.0 {
                    out.larger = out.larger.max(d / b.max(b + f));
                }
                if largest > 0.0 {
                    out.change = out.change.max(d / largest);
                }
            }
        }
        out
    }

    fn max(self, other: Self) -> Self {
        Difference {
            perturbed: self.perturbed.max(other.perturbed),
            larger: self.larger.max(other.larger),
            change: self.change.max(other.change),
        }
    }
}

/// `fixture`'s capture rate in `material` with one replica's resonance change
/// applied to its held cross sections at temperature index `t`, the shape
/// re-solved at `shielding`.
fn shielded_capture(
    fixture: &Fixture,
    material: &Material,
    t: usize,
    shielding: &Shielding,
    change: ResonanceChange,
) -> f64 {
    let nuclide = &material.nuclide_data[fixture.name];
    let none = TransportField {
        reads: BTreeMap::new(),
        derived: BTreeMap::new(),
        field: None,
    };
    let (moved, _) = perturbed_reactions(
        nuclide,
        t,
        &none,
        &[],
        &[],
        Some(&change),
        Rows::CrossSections,
    )
    .expect("applies")
    .expect("a grid at 294 K");
    let mut perturbed = (**nuclide).clone();
    perturbed.reactions[t] = moved;
    let mut m = material.clone();
    m.nuclide_data
        .insert(fixture.name.to_string(), Arc::new(perturbed));
    m.invalidate_xs_cache();
    let s = spectrum();
    let (rates, _, _) = compute_multigroup_reaction_rates_shielded(
        &m,
        &loaded().0,
        &s.masses,
        &s.boundaries,
        1.0,
        Some(shielding),
    );
    rates[fixture.name]["(n,gamma)"]
}

/// One fixture with its resonance parameters sampled, prepared for transport
/// at 294 K: the material holding its data, the sampler, the grid, its
/// temperature index and the thinned grid.
struct Sampled {
    material: Material,
    resonance: TransportResonance,
    grid: Vec<f64>,
    t: usize,
    thinned: ThinnedGrid,
}

fn sampled(fixture: &Fixture, parameters: &Path, shielding: &Shielding) -> Sampled {
    let mut material = fixture.material(parameters);
    let _ = run(&mut material, Some(shielding), 1);
    let nuclide = Arc::clone(&material.nuclide_data[fixture.name]);
    let data = nuclide
        .resonance_parameters
        .as_ref()
        .expect("resonance parameters are loaded");
    let resonance =
        TransportResonance::new(fixture.name, data, "294").expect("the parameters sample");
    let grid = nuclide.energy.as_ref().expect("energy grids")["294"]
        .as_slice()
        .to_vec();
    let t = nuclide.get_temp_idx("294").expect("294 K");
    let thinned = resonance.thinned(&grid, THINNED_STEP);
    eprintln!(
        "{}: {} of {} grid points computed at a step of {THINNED_STEP} Doppler widths",
        fixture.name,
        thinned.points().len(),
        grid.len()
    );
    Sampled {
        material,
        resonance,
        grid,
        t,
        thinned,
    }
}

/// The resonance change of a sampled replica computed on the thinned grid
/// and interpolated, against the change computed at every point, on W186 in
/// 1 cm of metal: it is computed on a fraction of the grid, its error is a
/// small share of the change, and the shielded capture rate it gives is the
/// full grid's to a few parts in a million.
#[test]
fn a_thinned_resonance_change_matches_the_full_grid() {
    let tmp = tempfile::tempdir().expect("temp dir");
    let Some(parameters) = W186.directory(tmp.path(), true) else {
        return skip("a_thinned_resonance_change_matches_the_full_grid");
    };
    let shielding = Shielding::new(1.0).expect("a positive chord");
    let s = sampled(&W186, &parameters, &shielding);
    assert!(s.thinned.points().len() * 2 < s.grid.len());
    let reactions = &s.material.nuclide_data["W186"].reactions[s.t];
    for replica in 0..2 {
        let full = s.resonance.changes(SEED, replica, &s.grid).expect("full");
        let thin = s
            .resonance
            .changes_on(SEED, replica, &s.thinned)
            .expect("thinned");
        let d = Difference::of(reactions, &full, &thin);
        let rate = |by_mt| {
            shielded_capture(
                &W186,
                &s.material,
                s.t,
                &shielding,
                ResonanceChange {
                    temperature: "294".to_string(),
                    by_mt,
                },
            )
        };
        let (full_rate, thin_rate) = (rate(full), rate(thin));
        let rate_difference = (thin_rate / full_rate - 1.0).abs();
        eprintln!(
            "W186 replica {replica}: largest difference {:.2e} of the change, {:.2e} of the \
             perturbed cross section, {:.2e} of the larger of it and the nominal; capture \
             rate {rate_difference:.2e}",
            d.change, d.perturbed, d.larger
        );
        assert!(d.change < 2.0e-3, "replica {replica}: {d:?}");
        assert!(
            rate_difference < 1.0e-5,
            "replica {replica}: {rate_difference}"
        );
    }
}

/// A shielded run that samples resonance parameters applies them point by
/// point: the nuclide is perturbed point by point, nothing of it is left at
/// the rate level, and every replica's collapse is re-solved.
#[test]
fn sampled_resonance_parameters_are_applied_point_by_point() {
    const N: usize = 4;
    let tmp = tempfile::tempdir().expect("temp dir");
    let Some(parameters) = W186.directory(tmp.path(), true) else {
        return skip("sampled_resonance_parameters_are_applied_point_by_point");
    };
    let shielding = Shielding::new(1.0).expect("a positive chord");
    let results = run(&mut W186.material(&parameters), Some(&shielding), N);
    let info = &results.uncertainty_info[&0];
    assert!(info.shielding_pointwise.contains("W186"));
    assert!(
        info.shielding_rate_level.is_empty(),
        "{:?}",
        info.shielding_rate_level
    );
    assert_eq!(info.shielding_recollapses, N);
    let (values, sigma) = W186.product(&results);
    assert!(sigma > 0.0, "the parameters move the capture: {values:?}");
}

/// Process CPU seconds so far, from `/proc/self/stat` at 100 ticks a
/// second, or `None` off Linux.
fn cpu_seconds() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let fields: Vec<&str> = stat.rsplit(')').next()?.split_whitespace().collect();
    let ticks: f64 = fields.get(11)?.parse::<f64>().ok()? + fields.get(12)?.parse::<f64>().ok()?;
    Some(ticks / 100.0)
}

/// The thinned resonance change against the full grid's, on the case the
/// thinning is documented by: ENDF/B-VIII.1 Th232 with its parameters
/// sampled, a 0.1 mm foil under `1/E` over 1 eV to 10 keV, 128 replicas on
/// one seed. Each replica's change is computed both ways and applied to the
/// cross sections the collapse holds, and the shielded capture rate is
/// re-solved from each. The two capture sigmas must agree well within the
/// replicas' statistical noise.
///
/// Ignored: the full grid takes about 48 CPU-seconds a replica, so this runs
/// for about two CPU-hours, about ten minutes of wall time on 32 threads.
/// Run it with `cargo test --release -p yani-transmute --test
/// shielded_replicas -- --ignored --nocapture`.
#[test]
#[ignore]
fn thinned_changes_agree_with_the_full_grid() {
    const N: u64 = 128;
    let tmp = tempfile::tempdir().expect("temp dir");
    let Some(parameters) = TH232.directory(tmp.path(), true) else {
        return skip("thinned_changes_agree_with_the_full_grid");
    };
    let shielding = Shielding::new(CHORD_CM).expect("a positive chord");
    let s = sampled(&TH232, &parameters, &shielding);
    let reactions = &s.material.nuclide_data["Th232"].reactions[s.t];

    let (mut full_rates, mut thin_rates) = (Vec::new(), Vec::new());
    let (mut full_wall, mut thin_wall) = (0.0, 0.0);
    let (mut full_cpu, mut thin_cpu) = (0.0, 0.0);
    let mut worst = Difference::default();
    for replica in 0..N {
        let (wall, cpu) = (std::time::Instant::now(), cpu_seconds().unwrap_or(0.0));
        let full = s.resonance.changes(SEED, replica, &s.grid).expect("full");
        full_wall += wall.elapsed().as_secs_f64();
        full_cpu += cpu_seconds().unwrap_or(0.0) - cpu;
        let (wall, cpu) = (std::time::Instant::now(), cpu_seconds().unwrap_or(0.0));
        let thin = s
            .resonance
            .changes_on(SEED, replica, &s.thinned)
            .expect("thinned");
        thin_wall += wall.elapsed().as_secs_f64();
        thin_cpu += cpu_seconds().unwrap_or(0.0) - cpu;
        worst = worst.max(Difference::of(reactions, &full, &thin));
        for (rates, by_mt) in [(&mut full_rates, full), (&mut thin_rates, thin)] {
            rates.push(shielded_capture(
                &TH232,
                &s.material,
                s.t,
                &shielding,
                ResonanceChange {
                    temperature: "294".to_string(),
                    by_mt,
                },
            ));
        }
    }
    let (full_sigma, thin_sigma) = (relative_sigma(&full_rates), relative_sigma(&thin_rates));
    let rate_difference = full_rates
        .iter()
        .zip(&thin_rates)
        .map(|(f, t)| (t / f - 1.0).abs())
        .fold(0.0, f64::max);
    eprintln!(
        "Th232 capture, {N} replicas: full grid {:.4}%, thinned {:.4}% ({:+.3}% of the \
         sigma, against a sampling error of {:.1}%); largest difference of a replica's \
         change {:.2e} of the change, {:.2e} of the perturbed cross section, {:.2e} of \
         the larger of it and the nominal; of a replica's capture rate {rate_difference:.2e}; per replica, full grid {:.2} s wall \
         and {:.1} CPU-s, thinned {:.2} s wall and {:.1} CPU-s",
        100.0 * full_sigma,
        100.0 * thin_sigma,
        100.0 * (thin_sigma / full_sigma - 1.0),
        100.0 * sigma_error(N as usize),
        worst.change,
        worst.perturbed,
        worst.larger,
        full_wall / N as f64,
        full_cpu / N as f64,
        thin_wall / N as f64,
        thin_cpu / N as f64,
    );
    assert!(
        (thin_sigma / full_sigma - 1.0).abs() < sigma_error(N as usize) / 10.0,
        "thinned {thin_sigma} against full {full_sigma}"
    );
    assert!(rate_difference < 1.0e-4, "{rate_difference}");
}

/// The realistic case the documentation quotes: ENDF/B-VIII.1 Th232 read from
/// the first-order rows the converter derives from its MF=32, in a 0.1 mm
/// foil under `1/E` over 1 eV to 10 keV, 128 replicas: the capture's sigma at
/// the nominal shape and re-solved.
///
/// Ignored: deriving the rows from Th232's MF=32 takes about a minute on its
/// own. Run it with `cargo test --release -p yani-transmute --test
/// shielded_replicas -- --ignored --nocapture`.
#[test]
#[ignore]
fn th232_rows_narrow_under_shielding() {
    const N: usize = 128;
    let tmp = tempfile::tempdir().expect("temp dir");
    let Some(rows) = TH232.directory(tmp.path(), false) else {
        return skip("th232_rows_narrow_under_shielding");
    };
    let shielding = Shielding::new(CHORD_CM).expect("a positive chord");
    let mut foil = TH232.material(&rows);
    let results = run(&mut foil, Some(&shielding), N);
    let (_, resolved) = TH232.product(&results);
    let held = held_shape_sigma(&foil, "Th232", Some(&shielding));
    eprintln!(
        "Th232 capture from its MF=32 rows, {N} replicas: {:.3}% at the nominal shape, \
         {:.3}% re-solved",
        100.0 * held,
        100.0 * resolved
    );
    assert!(resolved < held * (1.0 - 3.0 * sigma_error(N)));
}
