//! The shutdown dose under MPI gives the serial answer, by N1S and by R2S.
//!
//! Histories are split across ranks by global index and seeded by it, so 2
//! ranks run exactly the serial histories: the folded per-step statistics
//! fold across ranks as any tally's do, the per-class sums add, and the
//! result agrees with the serial one to rounding.
//!
//! `cargo test --features mpi` runs this binary as a single process, so the
//! test relaunches itself under `mpirun -np 2`. Each rank writes what it got;
//! the parent checks the ranks against each other and against a serial run
//! in-process. An iron sphere about a 14 MeV point source, irradiated for an
//! hour and cooled for an hour, with the committed Fe56, Fe and chain
//! fixtures.
#![cfg(feature = "mpi")]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface, SurfaceKind};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TransportSettings, Verbose};
use yamc::shutdown_dose::{simulate_shutdown_dose, Layout, ShutdownDose, Step};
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

const TEST_NAME: &str = "shutdown_dose_is_the_serial_one_on_every_rank";
const OUT_DIR_ENV: &str = "YAMC_MPI_DOSE_OUT_DIR";
const RANKS: usize = 2;

fn fixture(name: &str) -> String {
    format!("{}/tests/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn data_present() -> bool {
    [
        "Fe56.arrow",
        "Fe.arrow",
        "transmutation-endf-b8.1-sfr.arrow",
    ]
    .iter()
    .all(|f| Path::new(&fixture(f)).exists())
}

fn model() -> Model {
    {
        let chain = fixture("transmutation-endf-b8.1-sfr.arrow");
        let mut cfg = yamc_nuclide::config::Config::global();
        cfg.transmutation_decay_data = Some(chain.clone());
        cfg.transmutation_reactions = yamc_nuclide::config::SubsectionSource::Set(chain.clone());
        cfg.transmutation_fission_yields = yamc_nuclide::config::SubsectionSource::Set(chain);
    }
    let radius = 10.0;
    let sphere = Surface {
        surface_id: Some(1),
        kind: SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius,
        },
        boundary: BoundaryType::Vacuum,
        name: None,
    };
    let region = Region::new_from_halfspace(HalfspaceType::Below(Arc::new(sphere)));
    let mut material = Material::new(
        HashMap::from([("Fe56".into(), 1.0)]),
        "atom",
        "g/cm3",
        Some(7.874),
    )
    .unwrap();
    material.set_material_id(1);
    material.set_temperature("294");
    material.volume = Some(4.0 / 3.0 * std::f64::consts::PI * radius.powi(3));
    let photon = HashMap::from([("Fe".to_string(), fixture("Fe.arrow"))]);
    material
        .read_nuclear_data(
            &HashMap::from([("Fe56".to_string(), fixture("Fe56.arrow"))]),
            Some(&photon),
        )
        .unwrap();
    material.init_photon_data(&photon).unwrap();
    let cell = Cell::new(Some(1), region, Some("fe".into()), Some(0));
    let geometry = Geometry::new(vec![cell], vec![Arc::new(material)]).unwrap();
    let source = ParticleSource::Neutron(Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(
            Discrete::new(vec![14.06e6], vec![1.0]).unwrap(),
        ),
        strength: 1.0,
    });
    let mut model = Model::new(geometry, vec![source], vec![]);
    model.verbose = Verbose::silent();
    model
}

/// A photon flux spectrum in the sphere.
fn tally() -> Arc<Tally> {
    let mut t = Tally::new();
    t.name = Some("dose".into());
    t.filters.push(Filter::Cell(CellFilter::from_id(1)));
    t.filters.push(Filter::ParticleType(ParticleTypeFilter::new(
        ParticleType::Photon,
    )));
    t.filters.push(Filter::Energy(EnergyFilter::new(vec![
        1.0e3, 1.0e6, 2.0e6, 1.0e7,
    ])));
    t.scores = vec![Score::Flux(FluxScore)];
    t.reset_accumulation();
    Arc::new(t)
}

/// Every number a result reports, flattened in a fixed order.
fn flatten(dose: &ShutdownDose) -> Vec<f64> {
    let mut out = dose.times.clone();
    out.push(dose.histories as f64);
    for t in &dose.tallies {
        out.extend(t.mean.iter().flatten());
        out.extend(t.standard_deviation.iter().flatten());
        for v in t.by_nuclide.values() {
            out.extend(v.iter().flatten());
        }
    }
    out
}

fn results() -> Vec<f64> {
    let steps = [
        Step {
            rate: 1.0e12,
            duration: 3600.0,
            configuration: 0,
            source: None,
        },
        Step {
            rate: 0.0,
            duration: 3600.0,
            configuration: 0,
            source: None,
        },
    ];
    let settings = TransportSettings {
        total_particles: Some(2000),
        seed: 3,
        threads: Some(1),
        ..Default::default()
    };
    let model = model();
    let layouts = [Layout::new()];
    let n1s = simulate_shutdown_dose(
        &model,
        &layouts,
        &[],
        &steps,
        &[tally()],
        &settings,
        None,
        None,
    )
    .expect("N1S");
    let r2s = yamc::r2s::simulate_r2s(
        &model,
        &layouts,
        &[],
        &steps,
        &[tally()],
        &settings,
        None,
        None,
    )
    .expect("R2S");
    assert!(
        n1s.tallies[0].mean[1].iter().sum::<f64>() > 0.0,
        "N1S scored nothing"
    );
    assert!(
        r2s.tallies[0].mean[1].iter().sum::<f64>() > 0.0,
        "R2S scored nothing"
    );
    let mut out = flatten(&n1s);
    out.extend(flatten(&r2s));
    out
}

fn write(path: &Path, values: &[f64]) {
    let text: Vec<String> = values
        .iter()
        .map(|b| format!("{:016x}", b.to_bits()))
        .collect();
    std::fs::write(path, text.join("\n")).expect("write rank values");
}

fn read(path: &Path) -> Vec<f64> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .lines()
        .map(|l| f64::from_bits(u64::from_str_radix(l, 16).expect("hex f64 bits")))
        .collect()
}

fn under_mpi_launcher() -> bool {
    std::env::var("OMPI_COMM_WORLD_SIZE").is_ok() || std::env::var("PMI_SIZE").is_ok()
}

#[test]
fn shutdown_dose_is_the_serial_one_on_every_rank() {
    if !data_present() {
        eprintln!("skipping: the Fe56, Fe or chain fixture is missing");
        return;
    }
    if under_mpi_launcher() {
        let values = results();
        let out = PathBuf::from(std::env::var(OUT_DIR_ENV).expect("output directory"));
        let rank = yamc::mpi_context::mpi_rank();
        write(&out.join(format!("rank{rank}.txt")), &values);
        yamc::mpi_context::mpi_finalize();
        return;
    }
    let out = std::env::temp_dir().join(format!("yamc_mpi_dose_{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    let status = Command::new("mpirun")
        .args(["-np", &RANKS.to_string()])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", TEST_NAME, "--nocapture", "--test-threads=1"])
        .env(OUT_DIR_ENV, &out)
        .status()
        .expect("run mpirun: the mpi feature needs an MPI launcher on PATH");
    assert!(status.success(), "mpirun -np {RANKS} failed: {status}");
    let per_rank: Vec<Vec<f64>> = (0..RANKS)
        .map(|r| read(&out.join(format!("rank{r}.txt"))))
        .collect();
    std::fs::remove_dir_all(&out).ok();
    let serial = results();

    for (r, values) in per_rank.iter().enumerate().skip(1) {
        assert_eq!(values, &per_rank[0], "rank {r} differs from rank 0");
    }
    assert_eq!(per_rank[0].len(), serial.len());
    for (i, (m, s)) in per_rank[0].iter().zip(&serial).enumerate() {
        assert!(
            (m - s).abs() <= 1e-9 * s.abs().max(f64::MIN_POSITIVE),
            "[{i}]: MPI {m:e} against serial {s:e}"
        );
    }
}
