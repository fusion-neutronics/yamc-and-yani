//! Per-tet fields on a mesh geometry: density factors, temperatures and
//! materials.
//!
//! Density factors:
//! On `two_region_tets.arrow` (a unit cube split at x = 0.5 into two tet
//! volumes), factors `a` on every tet of one volume and `b` on the other must
//! reproduce the same model with the two materials at `a·ρ` and `b·ρ`: flux and
//! heating per material, under both the delta-tracking flight estimator and
//! the collision estimator. Under pure Woodcock both runs share a majorant, so
//! they must agree history for history; factors of 1 likewise reproduce the
//! model without factors.
//!
//! Temperatures and materials: every tet of a volume at one library
//! temperature, or given one material, must reproduce the volume's material
//! at that temperature, or that material, history for history under pure
//! Woodcock. The fields live on the geometry, so a model built from it reads
//! them each run.
//!
//! The iron is contrived dense (40 g/cm3, about 0.8 cm mean free path at
//! 14 MeV) so the flux itself, not only the reaction rates, responds to the
//! density of a 1 cm cube.
#![cfg(feature = "mesh")]

use std::collections::HashMap;
use std::sync::Arc;

use yamc::geometry::mesh::MeshGeometry;
use yamc::model::{Model, TrackingMode, TransportSettings, Verbose};
use yamc_materials::Material;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};
use yamc_tallies::filter::Filter;
use yamc_tallies::tally::Tally;
use yamc_tallies::{Estimator, MaterialFilter};

const MESH: &str = "../yamt/tests/data/two_region_tets.arrow";
const RHO: f64 = 40.0;
const N: usize = 40_000;

fn iron(id: u32, density: f64, path: &str) -> Arc<Material> {
    iron_at(id, density, path, "294")
}

fn iron_at(id: u32, density: f64, path: &str, temperature: &str) -> Arc<Material> {
    let mut m = Material::new(
        HashMap::from([("Fe56".to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(density),
    )
    .unwrap();
    m.set_material_id(id);
    m.set_temperature(temperature);
    m.read_nuclear_data(
        &HashMap::from([("Fe56".to_string(), path.to_string())]),
        None,
    )
    .unwrap();
    Arc::new(m)
}

fn tally(estimator: Estimator) -> Arc<Tally> {
    let mut t = Tally::new();
    t.estimator = estimator;
    t.scores = vec!["flux".parse().unwrap(), "heating".parse().unwrap()];
    t.filters = vec![Filter::Material(MaterialFilter {
        material_ids: vec![1, 2],
    })];
    Arc::new(t)
}

/// The two-region cube with material densities `fuel` and `moderator`, under
/// `mode`, with a track-length and a collision tally.
fn model(path: &str, fuel: f64, moderator: f64, mode: TrackingMode) -> Model {
    model_of(iron(1, fuel, path), iron(2, moderator, path), mode).0
}

/// The two-region cube with these materials under `mode`, and a handle on
/// its geometry: a clone, which shares the per-tet fields with the model's.
fn model_of(
    fuel: Arc<Material>,
    moderator: Arc<Material>,
    mode: TrackingMode,
) -> (Model, MeshGeometry) {
    let materials = HashMap::from([
        ("fuel".to_string(), fuel),
        ("moderator".to_string(), moderator),
    ]);
    let mesh = MeshGeometry::from_arrow(std::path::Path::new(MESH), &materials).unwrap();
    let handle = mesh.clone();
    let source = ParticleSource::Neutron(Source {
        space: SourceSpatialDistribution::Point(Point::new([0.25, 0.5, 0.5])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(
            Discrete::new(vec![14.06e6], vec![1.0]).unwrap(),
        ),
        strength: 1.0,
    });
    let mut m = Model::new_with_mesh(
        mesh,
        vec![source],
        vec![tally(Estimator::TrackLength), tally(Estimator::Collision)],
    );
    m.verbose = Verbose::silent();
    m.tracking_mode = mode;
    (m, handle)
}

/// Whether each tet is in the volume holding x < 0.5.
fn in_fuel() -> Vec<bool> {
    let mesh = yamt::MeshGeometry::from_arrow(std::path::Path::new(MESH)).unwrap();
    let fuel_vol = mesh.find_volume([0.25, 0.5, 0.5]);
    mesh.topology
        .tet_volume_ids
        .iter()
        .map(|v| *v == Some(fuel_vol))
        .collect()
}

/// Factor `fuel` on every tet of the volume holding x < 0.5, `moderator` on
/// the other.
fn factors(fuel: f64, moderator: f64) -> Vec<f64> {
    in_fuel()
        .into_iter()
        .map(|f| if f { fuel } else { moderator })
        .collect()
}

/// The bins of `a` and `b` agree up to the reduction's thread-order rounding.
fn assert_same(a: &[(f64, f64)], b: &[(f64, f64)]) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x.0 - y.0).abs() <= 1e-12 * y.0.abs(),
            "bin {i}: {x:?} != {y:?}"
        );
    }
}

/// (mean, std) per bin of both tallies.
fn run(model: &mut Model) -> Vec<(f64, f64)> {
    model
        .simulate_transport(&TransportSettings {
            total_particles: Some(N),
            seed: 3,
            ..Default::default()
        })
        .unwrap();
    model
        .tallies
        .iter()
        .flat_map(|t| t.get_mean().into_iter().zip(t.get_standard_deviation()))
        .collect()
}

fn z(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).abs() / (a.1 * a.1 + b.1 * b.1).sqrt()
}

/// Bins 2, 3 (track length) and 6, 7 (collision) are heating, which follows
/// density directly; flux in the denser half barely moves in a 1 cm cube.
const HEATING_BINS: [usize; 4] = [2, 3, 6, 7];

#[test]
fn factors_match_the_same_densities_set_on_the_materials() {
    let Some(path) = yamc_test_cache::nuclide("Fe56") else {
        eprintln!("skip: Fe56 fixture missing");
        return;
    };
    let (a, b) = (0.5, 1.5);
    let unscaled = run(&mut model(&path, RHO, RHO, TrackingMode::Woodcock));
    for mode in [TrackingMode::Woodcock, TrackingMode::Hybrid] {
        let (mut scaled, geometry) = model_of(iron(1, RHO, &path), iron(2, RHO, &path), mode);
        geometry
            .set_tet_density_factors(Some(factors(a, b)))
            .unwrap();
        let scaled = run(&mut scaled);
        let reference = run(&mut model(&path, a * RHO, b * RHO, mode));
        for (i, (s, r)) in scaled.iter().zip(&reference).enumerate() {
            if mode == TrackingMode::Woodcock {
                // Same majorant (b·Σ) and the same acceptance probabilities,
                // so the same histories: equal up to the reduction's
                // thread-order rounding.
                assert!(
                    (s.0 - r.0).abs() <= 1e-12 * r.0.abs(),
                    "bin {i}: {s:?} != {r:?}"
                );
            } else {
                // Hybrid may surface-step the reference's cells but never a
                // cell with factors, so the histories differ.
                assert!(z(*s, *r) < 4.5, "hybrid bin {i}: {s:?} vs reference {r:?}");
            }
        }
        for i in HEATING_BINS {
            assert!(
                z(scaled[i], unscaled[i]) > 8.0,
                "{mode:?} bin {i}: the factors must visibly change the heating"
            );
        }
    }
}

#[test]
fn factors_of_one_reproduce_no_factors() {
    let Some(path) = yamc_test_cache::nuclide("Fe56") else {
        eprintln!("skip: Fe56 fixture missing");
        return;
    };
    let (mut with, geometry) = model_of(
        iron(1, RHO, &path),
        iron(2, RHO, &path),
        TrackingMode::Woodcock,
    );
    geometry
        .set_tet_density_factors(Some(factors(1.0, 1.0)))
        .unwrap();
    let with = run(&mut with);
    let without = run(&mut model(&path, RHO, RHO, TrackingMode::Woodcock));
    assert_same(&with, &without);
}

#[test]
fn bad_fields_and_surface_tracking_are_errors() {
    let Some(path) = yamc_test_cache::nuclide("Fe56") else {
        eprintln!("skip: Fe56 fixture missing");
        return;
    };
    let (mut m, geometry) = model_of(
        iron(1, RHO, &path),
        iron(2, RHO, &path),
        TrackingMode::Surface,
    );
    let n = in_fuel().len();
    assert!(geometry
        .set_tet_density_factors(Some(vec![1.0; n - 1]))
        .is_err());
    assert!(geometry
        .set_tet_temperatures(Some(vec![600.0; n + 1]))
        .is_err());
    assert!(geometry.set_tet_materials(Some(vec![None; n - 1])).is_err());
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let mut f = vec![1.0; n];
        f[n / 2] = bad;
        assert!(geometry.set_tet_density_factors(Some(f)).is_err());
    }
    for bad in [0.0, -5.0, f64::INFINITY] {
        let mut t = vec![f64::NAN; n];
        t[n / 2] = bad;
        assert!(geometry.set_tet_temperatures(Some(t)).is_err());
    }
    let settings = TransportSettings {
        total_particles: Some(10),
        ..Default::default()
    };
    geometry
        .set_tet_density_factors(Some(vec![1.0; n]))
        .unwrap();
    let err = m.simulate_transport(&settings).unwrap_err();
    assert!(err.contains("hybrid"), "{err}");
    geometry.set_tet_density_factors(None).unwrap();
    m.simulate_transport(&settings).unwrap();

    // a temperature the nuclear data does not reach
    m.tracking_mode = TrackingMode::Woodcock;
    geometry.set_tet_temperatures(Some(vec![10.0; n])).unwrap();
    let err = m.simulate_transport(&settings).unwrap_err();
    assert!(err.contains("outside"), "{err}");
}

#[test]
fn tets_at_a_library_temperature_match_the_material_at_it() {
    let Some(path) = yamc_test_cache::nuclide("Fe56") else {
        eprintln!("skip: Fe56 fixture missing");
        return;
    };
    let (mut hot, geometry) = model_of(
        iron(1, RHO, &path),
        iron(2, RHO, &path),
        TrackingMode::Woodcock,
    );
    let fuel = in_fuel();
    let temperatures: Vec<f64> = fuel
        .iter()
        .map(|&f| if f { 600.0 } else { f64::NAN })
        .collect();
    geometry.set_tet_temperatures(Some(temperatures)).unwrap();
    let hot_tets = run(&mut hot);
    // one slot more: the fuel at 600 K
    assert_eq!(hot.geometry.materials().len(), 3);
    let reference = run(&mut model_of(
        iron_at(1, RHO, &path, "600"),
        iron(2, RHO, &path),
        TrackingMode::Woodcock,
    )
    .0);
    assert_same(&hot_tets, &reference);

    // A second run with the same fields keeps the slot; the fields read from
    // the geometry each run, so clearing them there restores the 294 K run.
    assert_same(&run(&mut hot), &reference);
    assert_eq!(hot.geometry.materials().len(), 3);
    geometry.set_tet_temperatures(None).unwrap();
    let cold = run(&mut hot);
    assert_eq!(hot.geometry.materials().len(), 2);
    assert_same(
        &cold,
        &run(&mut model(&path, RHO, RHO, TrackingMode::Woodcock)),
    );
}

#[test]
fn tets_between_library_temperatures_interpolate() {
    let Some(path) = yamc_test_cache::nuclide("Fe56") else {
        eprintln!("skip: Fe56 fixture missing");
        return;
    };
    // 450 K lies between the 294 K and 600 K tables: each collision in the
    // fuel picks one, so both are prepared, and the run agrees with the
    // material at 450 K (blended when its grid is built).
    let (mut between, geometry) = model_of(
        iron(1, RHO, &path),
        iron(2, RHO, &path),
        TrackingMode::Hybrid,
    );
    let fuel = in_fuel();
    let temperatures: Vec<f64> = fuel
        .iter()
        .map(|&f| if f { 450.0 } else { f64::NAN })
        .collect();
    geometry.set_tet_temperatures(Some(temperatures)).unwrap();
    let between = run(&mut between);
    let reference = run(&mut model_of(
        iron_at(1, RHO, &path, "450"),
        iron(2, RHO, &path),
        TrackingMode::Hybrid,
    )
    .0);
    for (i, (b, r)) in between.iter().zip(&reference).enumerate() {
        assert!(z(*b, *r) < 4.5, "bin {i}: {b:?} vs {r:?}");
    }
}

#[test]
fn per_tet_materials_match_the_volume_given_that_material() {
    let Some(path) = yamc_test_cache::nuclide("Fe56") else {
        eprintln!("skip: Fe56 fixture missing");
        return;
    };
    // the fuel's tets given the moderator's material, at half density
    let (mut swapped, geometry) = model_of(
        iron(1, RHO, &path),
        iron(2, RHO, &path),
        TrackingMode::Woodcock,
    );
    let light = iron(1, 0.5 * RHO, &path);
    let materials: Vec<Option<Arc<Material>>> = in_fuel()
        .into_iter()
        .map(|f| f.then(|| Arc::clone(&light)))
        .collect();
    geometry.set_tet_materials(Some(materials)).unwrap();
    let swapped = run(&mut swapped);
    let reference = run(&mut model(&path, 0.5 * RHO, RHO, TrackingMode::Woodcock));
    assert_same(&swapped, &reference);
}
