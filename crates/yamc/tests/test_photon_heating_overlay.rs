//! Overlay (per-atom KERMA) vs standard (analog deposit) photon
//! heating consistency.
//!
//! Standard tallies deposit photon heating analogically at collision
//! sites (electron energy local, minus banked TTB photons).
//! Overlay tallies (`multiply_density = false`) instead score per-atom
//! track-length KERMA: the tabulated heating XS when present, else the
//! physics estimate (Klein-Nishina energy-transfer fraction for
//! Compton + photoelectric + pair production). Both estimate the same
//! physical heating, so overlay-per-atom x atom density must match the
//! analog volumetric result within a few percent.
//!
//! Guards two errors: a Compton energy-transfer closed form that goes NEGATIVE
//! below ~400 keV (overlay heating ~10x low across 100-600 keV), and adding the
//! analog eV deposit into overlay tallies too (unit mixing with the eV*barn
//! KERMA contributions).

use crate::common::setup::{
    below, box_region, centred_sphere, coupled_iron, point_neutrons, point_photons,
    read_coupled_data, run_settings, vacuum_sphere,
};
use std::collections::HashMap;
use std::sync::Arc;
use yamc::geo::{BoundaryType, HalfspaceType, Region, RegionExpr};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::Model;
use yamc_materials::Material;
use yamc_tallies::tally::{HeatingScore, NuclideBin, Score, Tally};

fn build_fe_material() -> Material {
    coupled_iron()
}

fn build_fe_photon_geometry() -> Geometry {
    let surf = Arc::new(vacuum_sphere(1, 10.0));
    let region = Region {
        expr: RegionExpr::Complement(Box::new(RegionExpr::Halfspace(HalfspaceType::Above(
            surf.clone(),
        )))),
    };
    let cell = Cell::new(Some(1), region, Some("fe".to_string()), Some(0));
    Geometry::new(vec![cell], vec![Arc::new(build_fe_material())]).unwrap()
}

#[test]
fn overlay_photon_heating_matches_analog_deposit() {
    let geometry = build_fe_photon_geometry();

    let mut analog = Tally::new();
    analog.scores = vec![Score::Heating(HeatingScore)];
    // Collision estimator = the analog deposit reference (TrackLength
    // heating scores KERMA along tracks).
    analog.estimator = yamc_tallies::Estimator::Collision;
    analog.name = Some("analog_heating".to_string());

    let mut overlay = Tally::new();
    overlay.scores = vec![Score::Heating(HeatingScore)];
    overlay.multiply_density = false;
    overlay.nuclides = vec![NuclideBin::Specific("Fe56".to_string())];
    overlay.estimator = yamc_tallies::Estimator::TrackLength;
    overlay.name = Some("overlay_heating".to_string());

    let source = point_photons(1.0e6);

    let mut model = Model::new(
        geometry,
        vec![source],
        vec![Arc::new(analog), Arc::new(overlay)],
    );
    model.verbose = yamc::model::Verbose::silent();
    model.transport_secondary_photons = true;
    model.simulate_transport(&run_settings(40_000, 42)).unwrap();

    let analog_ev = model.tallies[0].total_mean();
    let overlay_ev_barn_cm = model.tallies[1].total_mean();
    let n_fe56 = build_fe_material()
        .get_atoms_per_barn_cm()
        .unwrap()
        .get("Fe56")
        .copied()
        .unwrap();
    let overlay_ev = overlay_ev_barn_cm * n_fe56;

    assert!(analog_ev > 0.0, "analog photon heating was zero");
    assert!(overlay_ev > 0.0, "overlay photon heating was zero");
    let ratio = overlay_ev / analog_ev;
    assert!(
        (0.95..1.06).contains(&ratio),
        "overlay KERMA x density = {overlay_ev:.4e} eV vs analog deposit \
         {analog_ev:.4e} eV (ratio {ratio:.3}); expected ~1.009 \
         -- a collapse means the Compton transfer fraction \
         regressed, ~2 means the analog deposit leaked back into overlay \
         tallies",
    );
}

fn build_natural_fe_material() -> Material {
    let mut material = Material::new(
        HashMap::from([
            ("Fe54".into(), 0.05845),
            ("Fe56".into(), 0.91754),
            ("Fe57".into(), 0.02119),
            ("Fe58".into(), 0.00282),
        ]),
        "atom",
        "g/cm3",
        Some(7.874),
    )
    .unwrap();
    material.set_material_id(1);
    material.set_temperature("294");
    read_coupled_data(
        &mut material,
        &[
            ("Fe54", "tests/Fe54.arrow"),
            ("Fe56", "tests/Fe56.arrow"),
            ("Fe57", "tests/Fe57.arrow"),
            ("Fe58", "tests/Fe58.arrow"),
        ],
        &[("Fe", "tests/Fe.arrow")],
    );
    material
}

/// A material `response` must give the same macroscopic result as
/// the manual workaround -- per-nuclide microscopic overlays (unit density)
/// each weighted by that nuclide's atom density and summed. Running both in the
/// SAME model (one seed -> identical tracks) makes the comparison exact, and the
/// multi-isotope material (natural Fe, four isotopes sharing the Fe photon
/// element) guards against double-counting in the combined-bin sum.
#[test]
fn material_response_matches_nuclide_sum_workaround() {
    let geometry = build_fe_photon_geometry();

    let densities = build_natural_fe_material().get_atoms_per_barn_cm().unwrap();
    let isotopes = ["Fe54", "Fe56", "Fe57", "Fe58"];

    // Tally 0: material response -> one combined macroscopic bin.
    let mut material_tally = Tally::new();
    material_tally.scores = vec![Score::Heating(HeatingScore)];
    material_tally.multiply_density = false;
    material_tally.nuclides = vec![NuclideBin::Total];
    material_tally.overlay_material =
        Some(densities.iter().map(|(k, v)| (k.clone(), *v)).collect());
    material_tally.estimator = yamc_tallies::Estimator::TrackLength;
    material_tally.name = Some("material_response".to_string());
    assert_eq!(
        material_tally.num_nuclide_bins(),
        1,
        "a material response must produce a single combined bin"
    );

    // Tallies 1..=4: one unit-density nuclide overlay per isotope (the workaround).
    let mut tallies: Vec<Arc<Tally>> = vec![Arc::new(material_tally)];
    for iso in isotopes {
        let mut t = Tally::new();
        t.scores = vec![Score::Heating(HeatingScore)];
        t.multiply_density = false;
        t.nuclides = vec![NuclideBin::Specific(iso.to_string())];
        t.estimator = yamc_tallies::Estimator::TrackLength;
        t.name = Some(format!("overlay_{iso}"));
        tallies.push(Arc::new(t));
    }

    let source = point_photons(1.0e6);

    let mut model = Model::new(geometry, vec![source], tallies);
    model.verbose = yamc::model::Verbose::silent();
    model.transport_secondary_photons = true;
    model.simulate_transport(&run_settings(40_000, 42)).unwrap();

    let material_ev = model.tallies[0].total_mean();
    let workaround: f64 = isotopes
        .iter()
        .enumerate()
        .map(|(i, iso)| model.tallies[i + 1].total_mean() * densities.get(*iso).copied().unwrap())
        .sum();

    assert!(material_ev > 0.0, "material response heating was zero");
    assert!(workaround > 0.0, "nuclide-sum workaround was zero");
    let ratio = material_ev / workaround;
    assert!(
        (0.999..1.001).contains(&ratio),
        "material response {material_ev:.6e} eV must equal the density-weighted \
         nuclide-sum workaround {workaround:.6e} eV (identical tracks); ratio {ratio:.6} \
         -- a mismatch means the combined-bin sum dropped a nuclide, used the wrong \
         density, or double-counted the shared Fe photon element",
    );
}

/// A response tally scores its response material, not the cell's, in an iron
/// ball and the void around it: Li6 (n,t) for neutrons, iron's heating and
/// total for photons. The track-length estimator says the same under every
/// tracking mode, and in the iron the collision estimator agrees with it.
#[test]
fn a_response_reads_its_own_material_under_every_estimator_and_tracking_mode() {
    use yamc::model::TrackingMode;
    use yamc_tallies::{filter::Filter, Estimator};

    for nuclide in ["Li6", "Fe56"] {
        let path = format!("tests/{nuclide}.arrow");
        yamc_nuclide::Config::global().set_cross_section(nuclide, Some(&path));
    }
    let inner = centred_sphere(1, 5.0, BoundaryType::Transmission);
    let outer = Arc::new(vacuum_sphere(2, 8.0));
    let shell = box_region(&[(inner.clone(), true), (outer, false)]);
    let cells = vec![
        Cell::new(Some(1), below(&inner), None, Some(0)),
        Cell::new(Some(2), shell, None, None),
    ];
    let iron = Arc::new(coupled_iron());
    for (source, nuclide, scores) in [
        (point_neutrons(2.0e6), "Li6", vec!["(n,t)"]),
        (point_photons(1.0e6), "Fe56", vec!["heating", "total"]),
    ] {
        let tally = |estimator, cell| {
            let mut tally = Tally::new();
            tally.estimator = estimator;
            tally.multiply_density = false;
            tally.overlay_material = Some([(nuclide.to_string(), 0.01)].into());
            tally.nuclides = vec![NuclideBin::Total];
            tally.filters = vec![Filter::Cell(yamc_tallies::CellFilter::from_id(cell))];
            tally.scores = scores.iter().map(|s| s.parse().unwrap()).collect();
            Arc::new(tally)
        };
        let run = |mode| -> Vec<Vec<f64>> {
            let geometry = Geometry::new(cells.clone(), vec![iron.clone()]).unwrap();
            let tallies = vec![
                tally(Estimator::TrackLength, 1),
                tally(Estimator::TrackLength, 2),
                tally(Estimator::Collision, 1),
            ];
            let mut model = Model::new(geometry, vec![source.clone()], tallies);
            model.verbose = yamc::model::Verbose::silent();
            model.tracking_mode = mode;
            // One run varies by 0.5%, and by 4% in the void for the photons' total,
            // so the tolerances below are beyond chance.
            model
                .simulate_transport(&run_settings(320_000, 42))
                .unwrap();
            model.tallies.iter().map(|t| t.get_mean()).collect()
        };
        let expected = run(TrackingMode::Surface);
        for mode in [
            TrackingMode::Surface,
            TrackingMode::Woodcock,
            TrackingMode::Hybrid,
        ] {
            let [iron, void, collided] = run(mode).try_into().unwrap();
            // Few photons scatter back out of the iron, and the total rests on
            // its rare soft fluorescence, so the void is only known to 15%.
            for (got, expected, tolerance) in [
                (iron, &expected[0], 0.03),
                (void, &expected[1], 0.15),
                (collided, &expected[0], 0.03),
            ] {
                for (got, expected) in got.iter().zip(expected) {
                    assert!(
                        *expected > 0.0 && (got / expected - 1.0).abs() < tolerance,
                        "{nuclide} under {mode:?}: {got:.4e} vs {expected:.4e}"
                    );
                }
            }
        }
    }
}
