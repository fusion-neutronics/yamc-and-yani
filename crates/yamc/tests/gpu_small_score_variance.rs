//! GPU tally errors for bins whose per-history scores are tiny.
//!
//! A 90 keV photon point source sits at the centre of a 2 cm tungsten sphere,
//! with the photon flux in the sphere tallied in 1 keV bins. A photon of a few
//! keV travels about a micron in tungsten, so every history's score in the
//! lowest bins is of order `1e-6` cm. Rounding each history's square to whole
//! quanta of a fixed-point sum-of-squares accumulator (about `1e-6` cm^2 for
//! flux) would make those squares vanish and the GPU report errors of zero
//! there. The relative error each backend reports must agree, bin for bin.
//!
//! Self-skips without an f64 GPU adapter or the endf-b8.1 tungsten fixtures
//! (`scripts/fetch_test_fixtures.py`). Run it:
//!   cargo test -p yamc --features gpu --release \
//!       --test integration gpu_small_score_variance:: -- --nocapture

#![cfg(all(feature = "gpu", not(target_os = "macos")))]

use std::collections::HashMap;
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface, SurfaceKind};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TransportSettings, Verbose};
use yamc_materials::Material;
use yamc_particle::particle::ParticleType;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::energy::EnergyFilter;
use yamc_tallies::filter::particle_type::ParticleTypeFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::score::{FluxScore, Score};
use yamc_tallies::tally::Tally;

const HISTORIES: usize = 2_000_000;

/// Natural tungsten's stable isotopes, by the fixtures' names.
const NUCLIDES: [&str; 4] = ["W182", "W183", "W184", "W186"];

/// The sphere and its 1 keV flux bins from 1 to 100 keV, or `None` (skip)
/// when the tungsten fixtures are not cached.
fn build() -> Option<(Model, Arc<Tally>, TransportSettings)> {
    if !NUCLIDES
        .iter()
        .chain(&["W"])
        .all(|n| yamc_test_cache::have(n))
    {
        eprintln!("skipping: the endf-b8.1 tungsten fixtures are not cached");
        return None;
    }
    let sphere = Arc::new(Surface {
        surface_id: Some(1),
        kind: SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius: 2.0,
        },
        boundary: BoundaryType::Vacuum,
        name: None,
    });
    let region = Region::new_from_halfspace(HalfspaceType::Below(sphere));
    let mut material = Material::new(
        HashMap::from([
            ("W182".into(), 0.2650),
            ("W183".into(), 0.1431),
            ("W184".into(), 0.3064),
            ("W186".into(), 0.2855),
        ]),
        "atom",
        "g/cm3",
        Some(19.3),
    )
    .unwrap();
    material.set_material_id(1);
    material.set_temperature("294");
    let neutron_paths: HashMap<String, String> = NUCLIDES
        .iter()
        .map(|n| (n.to_string(), yamc_test_cache::nuclide_path(n)))
        .collect();
    let photon_paths = HashMap::from([("W".to_string(), yamc_test_cache::nuclide_path("W"))]);
    material
        .read_nuclear_data(&neutron_paths, Some(&photon_paths))
        .unwrap();
    material.init_photon_data(&photon_paths).unwrap();
    let cell = Cell::new(Some(1), region, Some("w".into()), Some(0));
    let geometry = Geometry::new(vec![cell], vec![Arc::new(material)]).unwrap();

    let source = ParticleSource::Photon(Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(Discrete::new(vec![90.0e3], vec![1.0]).unwrap()),
        strength: 1.0,
    });

    let mut t = Tally::new();
    t.filters.push(Filter::Cell(CellFilter::from_id(1)));
    t.filters.push(Filter::ParticleType(ParticleTypeFilter::new(
        ParticleType::Photon,
    )));
    let edges: Vec<f64> = (1..=100).map(|k| k as f64 * 1e3).collect();
    t.filters.push(Filter::Energy(EnergyFilter::new(edges)));
    t.scores = vec![Score::Flux(FluxScore)];
    t.reset_accumulation();
    let t = Arc::new(t);

    let mut model = Model::new(geometry, vec![source], vec![t.clone()]);
    model.verbose = Verbose::silent();
    model.gpu_max_steps_per_particle = 5_000;
    model.transport_secondary_photons = true;
    let settings = TransportSettings {
        total_particles: Some(HISTORIES),
        seed: 95,
        ..Default::default()
    };
    Some((model, t, settings))
}

/// Bins by lower edge in keV: with the squares rounded to fixed-point quanta
/// the GPU reports 0 to 0.35 of the CPU's relative error in the first four and
/// about 0.77 in the next two, while the K-alpha bin (58 keV), scored by long
/// tracks, agrees either way.
const BINS_KEV: [usize; 7] = [1, 3, 4, 5, 7, 12, 58];

#[test]
fn gpu_relative_errors_match_cpu_where_scores_are_tiny() {
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skipping: no GPU with f64 compute available");
        return;
    }
    let Some((mut cpu_model, cpu_tally, settings)) = build() else {
        return;
    };
    cpu_model.simulate_transport(&settings).expect("CPU run");
    let Some((mut gpu_model, gpu_tally, settings)) = build() else {
        return;
    };
    yamc::gpu::run_on_gpu(&mut gpu_model, &settings).expect("GPU run");

    let (cpu_mean, gpu_mean) = (cpu_tally.get_mean(), gpu_tally.get_mean());
    let (cpu_rel, gpu_rel) = (cpu_tally.get_rel_error(), gpu_tally.get_rel_error());
    eprintln!("| bin (keV) | CPU mean | GPU mean | CPU rel err | GPU rel err | GPU / CPU |");
    eprintln!("|---|---|---|---|---|---|");
    let mut wrong = Vec::new();
    for lo in BINS_KEV {
        let b = lo - 1;
        let ratio = gpu_rel[b] / cpu_rel[b];
        eprintln!(
            "| {lo}-{} | {:.3e} | {:.3e} | {:.3}% | {:.3}% | {ratio:.2} |",
            lo + 1,
            cpu_mean[b],
            gpu_mean[b],
            100.0 * cpu_rel[b],
            100.0 * gpu_rel[b],
        );
        assert!(
            cpu_mean[b] > 0.0,
            "the CPU scored nothing in {lo}-{} keV",
            lo + 1
        );
        if !(0.8..1.25).contains(&ratio) {
            wrong.push(format!("{lo}-{} keV: {ratio:.2}", lo + 1));
        }
    }
    assert!(
        wrong.is_empty(),
        "the GPU's relative error is not the CPU's: {}",
        wrong.join(", ")
    );
}
