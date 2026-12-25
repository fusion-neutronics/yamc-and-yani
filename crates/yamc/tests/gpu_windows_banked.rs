//! Neutron weight windows on the GPU beside what the neutrons bank: secondary
//! photons, a photon source, and fission progeny.
//!
//! A neutron's split copies each bank photons and progeny of their own, more
//! than any bank sized per source neutron holds, so the histories pause when it
//! is nearly full and it is emptied between dispatches. Every record must still
//! be flown, at its copy's weight and in its source's sample: the outer shell's
//! neutron and photon flux and their standard deviations are compared with the
//! CPU's under the same windows.
//!
//! Self-skips without the fixtures or an f64 GPU. Run it:
//!   cargo test -p yamc --features gpu --release \
//!       --test integration gpu_windows_banked:: -- --nocapture --test-threads=1

#![cfg(all(feature = "gpu", not(target_os = "macos")))]

use std::collections::HashMap;
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface, SurfaceKind};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TrackingMode, TransportSettings, Verbose};
use yamc::variance_reduction::{VarianceReduction, WeightWindowBounds, WindowChecks};
use yamc_materials::Material;
use yamc_particle::particle::ParticleType;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::particle_type::ParticleTypeFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::mesh::RegularRectangularMesh;
use yamc_tallies::tally::Tally;
use yamc_tallies::Estimator;

const SHELL_ID: u32 = 2;

/// Fe56 with photon data, or half U235 and half U238 without.
fn material(fissile: bool) -> Option<Material> {
    let (nuclides, density): (&[&str], f64) = if fissile {
        (&["U235", "U238"], 19.0)
    } else {
        (&["Fe56"], 7.874)
    };
    let mut paths = HashMap::new();
    for n in nuclides {
        paths.insert(n.to_string(), yamc_test_cache::nuclide(n)?);
    }
    let share = 1.0 / nuclides.len() as f64;
    let mut m = Material::new(
        nuclides.iter().map(|n| (n.to_string(), share)).collect(),
        "atom",
        "g/cm3",
        Some(density),
    )
    .ok()?;
    m.set_material_id(1);
    m.set_temperature("294");
    if fissile {
        m.read_nuclear_data(&paths, None).ok()?;
    } else {
        let photons = HashMap::from([("Fe".to_string(), yamc_test_cache::element("Fe")?)]);
        m.read_nuclear_data(&paths, Some(&photons)).ok()?;
        m.init_photon_data(&photons).ok()?;
    }
    Some(m)
}

fn sphere(id: usize, radius: f64, boundary: BoundaryType) -> Arc<Surface> {
    Arc::new(Surface {
        surface_id: Some(id),
        kind: SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius,
        },
        boundary,
        name: None,
    })
}

/// A point source at the centre of a sphere of radius `outer`, whose outer
/// third is a cell of its own scored for neutron and photon flux.
fn model(material: Material, outer: f64, photon_source: bool, photons: bool) -> Model {
    let inner = sphere(1, outer * 2.0 / 3.0, BoundaryType::Transmission);
    let edge = sphere(2, outer, BoundaryType::Vacuum);
    let core = Region::new_from_halfspace(HalfspaceType::Below(Arc::clone(&inner)));
    let shell = Region::new_from_halfspace(HalfspaceType::Above(inner))
        .intersection(&Region::new_from_halfspace(HalfspaceType::Below(edge)));
    let geometry = Geometry::new(
        vec![
            Cell::new(Some(1), core, Some("core".into()), Some(0)),
            Cell::new(Some(SHELL_ID), shell, Some("shell".into()), Some(0)),
        ],
        vec![Arc::new(material)],
    )
    .unwrap();
    let source = |energy: f64| Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(Discrete::new(vec![energy], vec![1.0]).unwrap()),
        strength: 1.0,
    };
    let mut sources = vec![ParticleSource::Neutron(source(14.06e6))];
    if photon_source {
        sources.push(ParticleSource::Photon(source(8.0e6)));
    }
    let mut particles = vec![ParticleType::Neutron];
    if photons {
        particles.push(ParticleType::Photon);
    }
    let tallies = particles
        .into_iter()
        .map(|particle| {
            let mut t = Tally::new();
            t.filters.push(Filter::Cell(CellFilter::from_id(SHELL_ID)));
            t.filters
                .push(Filter::ParticleType(ParticleTypeFilter::new(particle)));
            t.scores = vec!["flux".parse().unwrap()];
            t.estimator = Estimator::TrackLength;
            t.reset_accumulation();
            Arc::new(t)
        })
        .collect();
    let mut model = Model::new(geometry, sources, tallies);
    model.verbose = Verbose::silent();
    model.tracking_mode = TrackingMode::Surface;
    model.gpu_max_steps_per_particle = 10_000;
    model.transport_secondary_photons = photons;
    model
}

/// Neutron windows over the sphere that fall by e every fifth of its radius.
fn windows(outer: f64) -> VarianceReduction {
    let n = 8;
    let centre = |i: usize| outer * ((i as f64 + 0.5) * 2.0 / n as f64 - 1.0);
    let mut lower = Vec::new();
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let r = (centre(i).powi(2) + centre(j).powi(2) + centre(k).powi(2)).sqrt();
                lower.push(0.5 * (-5.0 * r / outer).exp());
            }
        }
    }
    VarianceReduction::WeightWindowBounds(Box::new(WeightWindowBounds {
        mesh: RegularRectangularMesh::new([-outer; 3], [outer; 3], [n; 3]),
        particle: ParticleType::Neutron,
        energy_bins: None,
        upper_bounds: lower.iter().map(|l| 5.0 * l).collect(),
        lower_bounds: lower,
        survival_factor: 3.0,
        max_split: 10,
        weight_floor: 1e-38,
        checks: Some(WindowChecks {
            collision: true,
            entry: true,
            exit: false,
        }),
        crossing_factor: yamc::variance_reduction::DEFAULT_CROSSING_FACTOR,
        interpolated: false,
        scatter_aim: false,
        direction_lobes: None,
    }))
}

/// Run `case` under the windows on both backends and compare every tally.
fn compare(case: &str, histories: usize, outer: f64, build: impl Fn() -> Option<Model>) {
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skipping {case}: no f64 GPU");
        return;
    }
    let run = |gpu: bool, windowed: bool| {
        let mut m = build()?;
        if windowed {
            m.variance_reduction = vec![windows(outer)];
        }
        let settings = TransportSettings {
            total_particles: Some(histories),
            seed: 20261225,
            threads: Some(0),
            ..Default::default()
        };
        if gpu {
            yamc::gpu::run_on_gpu(&mut m, &settings).expect("GPU run");
        } else {
            m.simulate_transport(&settings).expect("CPU run");
        }
        let stats = |t: &Arc<Tally>| (t.get_mean()[0], t.get_standard_deviation()[0]);
        Some(m.tallies.iter().map(stats).collect::<Vec<_>>())
    };
    let Some(cpu) = run(false, true) else {
        eprintln!("skipping {case}: fixtures not in the cache");
        return;
    };
    let gpu = run(true, true).unwrap();
    let analog = run(true, false).unwrap();
    for (i, particle) in ["neutron", "photon"].iter().enumerate().take(cpu.len()) {
        let ((c, c_sd), (g, g_sd), (a, a_sd)) = (cpu[i], gpu[i], analog[i]);
        let z = (g - c) / c_sd.hypot(g_sd);
        let z_analog = (g - a) / a_sd.hypot(g_sd);
        eprintln!(
            "{case}, {particle} flux: CPU {c:.5e} +- {c_sd:.2e}, GPU {g:.5e} +- {g_sd:.2e} \
             ({z:+.2} sigma), GPU without windows {a:.5e} +- {a_sd:.2e} ({z_analog:+.2} sigma)"
        );
        assert!(
            z.abs() < 4.0,
            "{case}: the {particle} flux is {z:.2} sigma from the CPU's"
        );
        assert!(
            z_analog.abs() < 4.0,
            "{case}: the {particle} flux is {z_analog:.2} sigma from the run without windows"
        );
        // A record scored in the wrong history's sample, or in one of its own,
        // would move the spread and not the mean.
        let ratio = g_sd / c_sd;
        assert!(
            (ratio - 1.0).abs() < 0.15,
            "{case}: the {particle} flux spreads {ratio:.3} times as far as on the CPU"
        );
    }
    assert_ne!(gpu[0], analog[0], "{case}: the windows did not act");
}

#[test]
fn neutron_windows_beside_secondary_photons() {
    compare("coupled", 40_000, 30.0, || {
        Some(model(material(false)?, 30.0, false, true))
    });
}

#[test]
fn neutron_windows_beside_a_photon_source() {
    compare("mixed", 40_000, 30.0, || {
        Some(model(material(false)?, 30.0, true, true))
    });
}

#[test]
fn neutron_windows_on_a_fissile_model() {
    compare("fissile", 40_000, 6.0, || {
        Some(model(material(true)?, 6.0, false, false))
    });
}
