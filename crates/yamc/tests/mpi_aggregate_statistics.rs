//! A tally's per-history aggregate statistics under MPI are the serial run's:
//! every rank folds the ranks' aggregate moments and score PDFs, at the end
//! and at each checkpoint of the convergence history, so the tally total's
//! mean, standard deviation, variance of the variance and tail slope, and
//! every check on them and on the history, are those of all the histories,
//! on every rank.
//!
//! `cargo test --features mpi` runs this binary as a single process, so the
//! test relaunches itself under `mpirun -np 2`. Each rank writes what it got;
//! the parent checks the ranks against each other and against a serial run
//! of the same histories in-process.
#![cfg(feature = "mpi")]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface, SurfaceKind};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TransportSettings};
use yamc_materials::Material;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::mesh::MeshFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::mesh::RegularRectangularMesh;
use yamc_tallies::score::Score;
use yamc_tallies::tally::Tally;

const TEST_NAME: &str = "aggregate_statistics_are_the_serial_ones_on_every_rank";
const OUT_DIR_ENV: &str = "YAMC_MPI_AGG_OUT_DIR";
const RANKS: usize = 2;

/// A 14 MeV point source at the centre of a 30 cm iron sphere, with a flux
/// tally over the sphere (one bin) and over a mesh inside it.
fn iron_sphere_model(tallies: Vec<Arc<Tally>>) -> Model {
    let sphere = Surface {
        surface_id: Some(1),
        kind: SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius: 30.0,
        },
        boundary: BoundaryType::Vacuum,
        name: None,
    };
    let region = Region::new_from_halfspace(HalfspaceType::Below(Arc::new(sphere)));
    let mut material = Material::new(
        HashMap::from([("Fe56".into(), 1.0)]),
        "atom",
        "g/cm3",
        Some(7.87),
    )
    .unwrap();
    material.set_material_id(1);
    material.set_temperature("294");
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/Fe56.arrow");
    let nuclide_map = HashMap::from([("Fe56".to_string(), data.to_string_lossy().into_owned())]);
    material.read_nuclear_data(&nuclide_map, None).unwrap();
    let cell = Cell::new(Some(1), region, Some("iron".into()), Some(0));
    let geometry = Geometry::new(vec![cell], vec![Arc::new(material)]).unwrap();
    let source = ParticleSource::Neutron(Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(
            Discrete::new(vec![14.06e6], vec![1.0]).unwrap(),
        ),
        strength: 1.0,
    });
    Model::new(geometry, vec![source], tallies)
}

/// Per tally, the bits of the tally total's mean, standard deviation,
/// variance of the variance and tail slope, the checks on them and on its
/// convergence history (0 fail, 1 pass, 2 not judged), and the history's
/// length and last relative error.
fn aggregate_statistics() -> Vec<Vec<u64>> {
    let flux = || vec!["flux".parse::<Score>().expect("score")];
    let mut cell = Tally::new();
    cell.filters.push(Filter::Cell(CellFilter::from_id(1)));
    cell.scores = flux();
    let mut mesh = Tally::new();
    mesh.filters
        .push(Filter::Mesh(MeshFilter::new(RegularRectangularMesh::new(
            [-20.0, -20.0, -20.0],
            [20.0, 20.0, 20.0],
            [4, 4, 4],
        ))));
    mesh.scores = flux();
    let tallies: Vec<Arc<Tally>> = [cell, mesh]
        .into_iter()
        .map(|mut t| {
            t.reset_accumulation();
            Arc::new(t)
        })
        .collect();
    iron_sphere_model(tallies.clone())
        .simulate_transport(&TransportSettings {
            total_particles: Some(4000),
            seed: 7,
            ..Default::default()
        })
        .expect("transport");
    let verdict = |c: Option<bool>| c.map_or(2, u64::from);
    tallies
        .iter()
        .map(|t| {
            let r = t.finalize();
            let checks = r.statistical_checks();
            vec![
                r.aggregate_mean().to_bits(),
                r.aggregate_standard_deviation().to_bits(),
                r.aggregate_variance_of_variance().to_bits(),
                r.aggregate_tail_slope().to_bits(),
                verdict(checks.relative_error_ok),
                verdict(checks.variance_of_variance_ok),
                verdict(checks.tail_slope_ok),
                verdict(checks.mean_stable),
                verdict(checks.relative_error_decreasing),
                verdict(checks.relative_error_rate_ok),
                verdict(checks.variance_of_variance_decreasing),
                verdict(checks.variance_of_variance_rate_ok),
                verdict(checks.figure_of_merit_stable),
                r.convergence_history.len() as u64,
                r.convergence_history
                    .last()
                    .map_or(0, |p| p.relative_error.to_bits()),
            ]
        })
        .collect()
}

fn write_statistics(path: &Path, stats: &[Vec<u64>]) {
    let text: Vec<String> = stats
        .iter()
        .map(|row| {
            row.iter()
                .map(|v| format!("{v:016x}"))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    std::fs::write(path, text.join("\n")).expect("write rank statistics");
}

fn read_statistics(path: &Path) -> Vec<Vec<u64>> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .lines()
        .map(|l| {
            l.split_whitespace()
                .map(|v| u64::from_str_radix(v, 16).expect("hex u64"))
                .collect()
        })
        .collect()
}

fn under_mpi_launcher() -> bool {
    std::env::var("OMPI_COMM_WORLD_SIZE").is_ok() || std::env::var("PMI_SIZE").is_ok()
}

fn rank_file(dir: &Path, rank: i32) -> PathBuf {
    dir.join(format!("rank{rank}.txt"))
}

#[test]
fn aggregate_statistics_are_the_serial_ones_on_every_rank() {
    if under_mpi_launcher() {
        let dir = PathBuf::from(std::env::var(OUT_DIR_ENV).expect("output dir from the parent"));
        let stats = aggregate_statistics();
        write_statistics(&rank_file(&dir, yamc::mpi_context::mpi_rank()), &stats);
        yamc::mpi_context::mpi_finalize();
        return;
    }

    let dir = std::env::temp_dir().join(format!("yamc_mpi_agg_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let exe = std::env::current_exe().unwrap();
    let status = Command::new("mpirun")
        .args(["-np", &RANKS.to_string()])
        .arg(&exe)
        .args(["--exact", TEST_NAME, "--nocapture", "--test-threads=1"])
        .env(OUT_DIR_ENV, &dir)
        .status()
        .expect("run mpirun: the mpi feature needs an MPI launcher on PATH");
    assert!(status.success(), "mpirun -np {RANKS} failed: {status}");
    let per_rank: Vec<Vec<Vec<u64>>> = (0..RANKS as i32)
        .map(|r| read_statistics(&rank_file(&dir, r)))
        .collect();
    std::fs::remove_dir_all(&dir).ok();
    let serial = aggregate_statistics();

    for (r, stats) in per_rank.iter().enumerate().skip(1) {
        assert_eq!(
            stats, &per_rank[0],
            "rank {r} has different aggregate statistics from rank 0"
        );
    }
    let names = ["mean", "standard deviation", "variance of the variance"];
    for (t, (mpi, serial)) in per_rank[0].iter().zip(&serial).enumerate() {
        let f = |bits: u64| f64::from_bits(bits);
        eprintln!(
            "tally {t}: mean {:e} (serial {:e}), sd {:e} ({:e}), vov {:e} ({:e}), tail slope {} ({})",
            f(mpi[0]),
            f(serial[0]),
            f(mpi[1]),
            f(serial[1]),
            f(mpi[2]),
            f(serial[2]),
            f(mpi[3]),
            f(serial[3]),
        );
        // The same histories as the serial run, folded in another order:
        // the moments agree to rounding rather than bit for bit.
        for (i, name) in names.iter().enumerate() {
            let (m, s) = (f(mpi[i]), f(serial[i]));
            assert!(s > 0.0, "tally {t}: serial {name} is {s:e}");
            assert!(
                (m - s).abs() <= 1e-9 * s,
                "tally {t}: MPI {name} {m:e} differs from serial {s:e}"
            );
        }
        // The largest history scores are the same set however the ranks
        // split them, so the tail slope and the checks match exactly, and
        // the history has the serial run's points.
        assert_eq!(
            mpi[3..mpi.len() - 1],
            serial[3..serial.len() - 1],
            "tally {t}: tail slope, checks or history length"
        );
        let (m, s) = (f(mpi[mpi.len() - 1]), f(serial[serial.len() - 1]));
        assert!(
            s > 0.0 && (m - s).abs() <= 1e-9 * s,
            "tally {t}: last history relative error {m:e}, serial {s:e}"
        );
    }
}
