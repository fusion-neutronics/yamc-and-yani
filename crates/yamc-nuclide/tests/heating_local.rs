//! MT 901 as the loader builds it, against the photon data it is built from
//! and the values the photon data gives per thermal capture. Self-skip
//! without the fixtures (`python3 scripts/fetch_test_fixtures.py`).

use std::collections::HashSet;

use yamc_nuclide::deposit::product_mean_energy;
use yamc_nuclide::heating_local::{photon_energy_production, MT_HEATING, MT_HEATING_LOCAL};
use yamc_nuclide::nuclide::{load_nuclide, Nuclide};
use yamc_nuclide::reaction_product::ParticleType;
use yamc_nuclide::LoadScope;

const THERMAL: f64 = 0.0253;

fn load(name: &str) -> Option<Nuclide> {
    let Some(dir) = yamc_test_cache::transport_nuclide(name) else {
        eprintln!("skipping {name}: fixture not fetched");
        return None;
    };
    let scope = LoadScope::full().with_temperatures(Some(["294".to_string()].into()));
    Some(load_nuclide(&dir, &scope).expect("load"))
}

/// `(MT 901 - MT 301) / σ_γ` at `e`, eV per capture.
fn local_photons_per_capture(nuclide: &Nuclide, e: f64) -> f64 {
    let r = &nuclide.reactions[0];
    let at = |mt: i32| r[&mt].cross_section_at(e).expect("a value");
    (at(MT_HEATING_LOCAL) - at(MT_HEATING)) / at(102)
}

/// The photon energy per capture the MT 102 photon products give at `e`,
/// `Σ y Ē`, each mean taken from the distribution directly.
fn capture_photons(nuclide: &Nuclide, e: f64) -> f64 {
    let awr = nuclide.atomic_weight_ratio.unwrap();
    nuclide.reactions[0][&102]
        .products
        .iter()
        .filter(|p| p.particle == ParticleType::Photon)
        .map(|p| {
            let y = p.product_yield.as_ref().map_or(1.0, |y| y.evaluate(e));
            y * product_mean_energy(p, e, awr, false)
        })
        .sum()
}

/// W184's thermal capture spectrum is one coarse lin-lin bin holding 90% of
/// the probability, where the HEATR tape the row used to be read from gave
/// 2.115 MeV per capture. Built from the photon data it is 5.429 MeV, what a
/// coupled run's photons deposit (5.428 +- 0.024 MeV per absorption in a
/// large W184 sphere). W186 the same way (4.086 on the tape).
#[test]
fn tungsten_capture_carries_the_photon_data_energy() {
    for (name, expected) in [("W184", 5.429e6), ("W186", 5.001e6)] {
        let Some(nuclide) = load(name) else { continue };
        let local = local_photons_per_capture(&nuclide, THERMAL);
        let data = capture_photons(&nuclide, THERMAL);
        eprintln!(
            "{name}: (MT 901 - MT 301) / σ_γ = {:.4} MeV, MT 102 photons {:.4} MeV",
            local / 1e6,
            data / 1e6
        );
        // At thermal capture is the only photon-producing channel open, so
        // the row's photon part per capture is exactly MT 102's photons.
        assert!(
            (local - data).abs() < 1e-9 * data,
            "{name}: {local} eV per capture against {data} from the MT 102 photons"
        );
        assert!(
            (local - expected).abs() < 1e-3 * expected,
            "{name}: {local} eV per capture, the photon data gives {expected}"
        );
    }
}

/// Where the capture spectrum is finely tabulated or made of discrete lines,
/// the tape and the photon data agreed, and MT 901 per thermal capture stays
/// where it was: Fe56 7.494 MeV (7.489 on the tape), and the capture Q value
/// for the rest.
#[test]
fn fine_and_discrete_spectra_keep_their_values() {
    for (name, expected) in [
        ("Fe56", Some(7.494e6)),
        ("Pb208", None),
        ("O16", None),
        ("Li6", None),
        ("Li7", None),
        ("H1", None),
        ("Be9", None),
    ] {
        let Some(nuclide) = load(name) else { continue };
        let q = nuclide.reactions[0][&102].q_value;
        let local = local_photons_per_capture(&nuclide, THERMAL);
        let data = capture_photons(&nuclide, THERMAL);
        eprintln!(
            "{name}: (MT 901 - MT 301) / σ_γ = {:.4} MeV, MT 102 photons {:.4} MeV, Q {:.4} MeV",
            local / 1e6,
            data / 1e6,
            q / 1e6
        );
        let expected = expected.unwrap_or(q);
        assert!(
            (local - expected).abs() < 1e-3 * expected,
            "{name}: {local} eV per capture against {expected}"
        );
    }
}

/// The row is MT 301 plus the photon energy production at every grid point,
/// a stored MT 901 is never what the nuclide holds, and a load asked for
/// MT 901 alone still builds it from MT 301 and the photon-producing
/// reactions, then keeps only what was asked for.
#[test]
fn the_row_is_heating_plus_the_photons_on_every_grid_point() {
    for name in ["W184", "Fe56", "U235"] {
        let Some(nuclide) = load(name) else { continue };
        let label = &nuclide.loaded_temperatures[0];
        let grid = nuclide.energy.as_ref().unwrap()[label].as_slice();
        let reactions = &nuclide.reactions[0];
        let photons = photon_energy_production(
            reactions,
            grid,
            nuclide.atomic_weight_ratio.unwrap(),
            nuclide.fission_photon_release.as_ref(),
        );
        let (heating, local) = (&reactions[&MT_HEATING], &reactions[&MT_HEATING_LOCAL]);
        assert!(local.redundant && local.products.is_empty());
        for (i, e) in grid.iter().enumerate() {
            let k = heating.cross_section_at(*e).unwrap();
            let want = k + photons[i];
            let got = local.cross_section_at(*e).unwrap();
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{name} at {e} eV: {got} against {want}"
            );
        }

        let dir = yamc_test_cache::transport_nuclide(name).unwrap();
        let narrow = LoadScope {
            mts: Some(HashSet::from([MT_HEATING_LOCAL])),
            ..LoadScope::full().with_temperatures(Some(["294".to_string()].into()))
        };
        let only = load_nuclide(&dir, &narrow).expect("load MT 901 alone");
        assert_eq!(
            only.reaction_mts(),
            Some(vec![MT_HEATING_LOCAL]),
            "{name}: the filter keeps MT 901 alone"
        );
        assert_eq!(
            only.reactions[0][&MT_HEATING_LOCAL]
                .cross_section
                .as_slice(),
            local.cross_section.as_slice(),
            "{name}: built from the same rows whatever the filter"
        );
    }
}

/// A cross-sections-only load reads no products, so it cannot build MT 901
/// and has none, whether it names MT 901 or asks for every MT, and the
/// stored row the published data still carries is not read in its place.
#[test]
fn a_cross_sections_only_load_has_no_heating_local() {
    let Some(dir) = yamc_test_cache::nuclide("Fe56") else {
        eprintln!("skipping Fe56: fixture not fetched");
        return;
    };
    let named =
        load_nuclide(&dir, &LoadScope::activation(HashSet::from([102, 901]))).expect("load");
    assert!(named.reactions[0].contains_key(&102));
    assert!(!named.reactions[0].contains_key(&MT_HEATING_LOCAL));

    let every = LoadScope {
        sections: yamc_nuclide::SectionScope::XsOnly,
        ..LoadScope::full()
    };
    let nuclide = load_nuclide(&dir, &every).expect("load");
    assert!(nuclide.reactions[0].contains_key(&MT_HEATING));
    assert!(!nuclide.reactions[0].contains_key(&MT_HEATING_LOCAL));
}

/// A temperature between two the file carries builds its MT 901 from its
/// own blended rows, so it is MT 301 plus the photons there too.
#[test]
fn a_blended_temperature_builds_its_own_heating_local() {
    let Some(dir) = yamc_test_cache::transport_nuclide("W184") else {
        eprintln!("skipping W184: fixture not fetched");
        return;
    };
    let scope = LoadScope::full().with_temperatures(Some(["450".to_string()].into()));
    let nuclide = load_nuclide(&dir, &scope).expect("load");
    let t = nuclide.get_temp_idx("450").expect("blended");
    let label = &nuclide.loaded_temperatures[t];
    let grid = nuclide.energy.as_ref().unwrap()[label].as_slice();
    let reactions = &nuclide.reactions[t];
    let photons =
        photon_energy_production(reactions, grid, nuclide.atomic_weight_ratio.unwrap(), None);
    for (i, e) in grid.iter().enumerate() {
        let want = reactions[&MT_HEATING].cross_section_at(*e).unwrap() + photons[i];
        let got = reactions[&MT_HEATING_LOCAL].cross_section_at(*e).unwrap();
        assert!(
            (got - want).abs() <= 1e-12 * want.abs().max(1.0),
            "at {e} eV: {got} against {want}"
        );
    }
}

/// What building MT 901 costs against the whole load, per fixture. Ignored:
/// it prints the table, `-- --ignored --nocapture`.
#[test]
#[ignore]
fn build_cost() {
    for name in [
        "H1", "Li6", "Be9", "O16", "Fe56", "Cr52", "Mo92", "In115", "W184", "W186", "Pb208",
        "Th232", "U235", "U240",
    ] {
        let Some(dir) = yamc_test_cache::transport_nuclide(name) else {
            continue;
        };
        let scope = LoadScope::full().with_temperatures(Some(["294".to_string()].into()));
        let start = std::time::Instant::now();
        let nuclide = load_nuclide(&dir, &scope).expect("load");
        let load = start.elapsed().as_secs_f64();
        let label = &nuclide.loaded_temperatures[0];
        let grid = nuclide.energy.as_ref().unwrap()[label].as_slice();
        let start = std::time::Instant::now();
        let _ = photon_energy_production(
            &nuclide.reactions[0],
            grid,
            nuclide.atomic_weight_ratio.unwrap(),
            nuclide.fission_photon_release.as_ref(),
        );
        let build = start.elapsed().as_secs_f64();
        let photon_mts = nuclide.reactions[0]
            .values()
            .filter(|r| yamc_nuclide::heating_local::makes_photons(r))
            .count();
        let thermal = if nuclide.reactions[0].contains_key(&102) {
            format!("{:.4}", local_photons_per_capture(&nuclide, THERMAL) / 1e6)
        } else {
            "-".into()
        };
        eprintln!(
            "{name}: grid {} points, {photon_mts} photon MTs, load {:.1} ms (MT 901 {:.1} ms), \
             thermal photons per capture {thermal} MeV",
            grid.len(),
            1e3 * load,
            1e3 * build
        );
    }
}
