//! Integration tests for `Material::init_photon_data` /
//! `calculate_photon_xs` / `sample_element`. Live here (rather than in
//! the yamc-materials crate) because they need on-disk Arrow nuclide /
//! element fixtures that ship with the yamc test directory.

use crate::common::setup::{nuclide_material, read_data};
use std::collections::HashMap;
use std::sync::Arc;
use yamc_materials::Material;

/// Helper: create a pure-Fe material with density and nuclide data loaded.
fn make_fe_material() -> Material {
    let mut mat = nuclide_material("Fe56", 7.874);
    mat.set_temperature("294");

    read_data(&mut mat, &[("Fe56", "tests/Fe56.arrow")], &[]);

    let mt_filter = vec![1];
    mat.calculate_macroscopic_xs(&mt_filter, false);

    mat
}

#[test]
fn test_init_photon_data_fe() {
    let mut mat = make_fe_material();
    let mut photon_paths = HashMap::new();
    photon_paths.insert("Fe".to_string(), "tests/Fe.arrow".to_string());

    let result = mat.init_photon_data(&photon_paths);
    assert!(
        result.is_ok(),
        "init_photon_data failed: {:?}",
        result.err()
    );
    assert_eq!(mat.element_indices.len(), 1);
    assert_eq!(mat.element_indices[0].0, "Fe56");
}

#[test]
fn test_calculate_photon_xs_fe() {
    let mut mat = make_fe_material();
    let mut photon_paths = HashMap::new();
    photon_paths.insert("Fe".to_string(), "tests/Fe.arrow".to_string());
    mat.init_photon_data(&photon_paths).unwrap();

    let xs = mat.calculate_photon_xs(100_000.0);
    assert!(xs.total > 0.0, "Total photon XS should be positive");
    assert!(xs.coherent > 0.0, "Coherent XS should be positive");
    assert!(xs.incoherent > 0.0, "Incoherent XS should be positive");
    assert!(
        xs.photoelectric > 0.0,
        "Photoelectric XS should be positive"
    );

    let sum = xs.coherent + xs.incoherent + xs.photoelectric + xs.pair_production;
    assert!(
        (xs.total - sum).abs() / sum < 1e-10,
        "Total ({}) should equal sum of components ({})",
        xs.total,
        sum
    );

    let fe_element = yamc_element::photon::get_element_by_name("Fe").unwrap();
    let micro = fe_element.calculate_xs(100_000.0);
    let atom_density = mat.cached_atoms_per_barn_cm.as_ref().unwrap()["Fe56"];
    assert!(
        (xs.total - atom_density * micro.total).abs() / xs.total < 1e-10,
        "Macro XS should equal N * micro XS"
    );
}

#[test]
fn test_sample_element_fe() {
    let mut mat = make_fe_material();
    let mut photon_paths = HashMap::new();
    photon_paths.insert("Fe".to_string(), "tests/Fe.arrow".to_string());
    mat.init_photon_data(&photon_paths).unwrap();

    let mut cache = yamc_materials::PhotonXsCache::default();
    let xs = mat.cached_photon_xs(100_000.0, &mut cache);

    use rand::rngs::StdRng;
    use rand::SeedableRng;
    let mut rng = StdRng::seed_from_u64(42);

    for _ in 0..10 {
        let (element, micro) = mat.sample_element(xs.total, &cache, &mut rng);
        assert_eq!(element.name, "Fe");
        assert_eq!(element.atomic_number, 26);
        assert_eq!(micro.total, element.calculate_xs(100_000.0).total);
    }
}

/// A pure-Fe material at `density` g/cm3 with its photon data loaded.
fn make_fe_photon_material(density: f64) -> Material {
    let mut mat = nuclide_material("Fe56", density);
    mat.set_temperature("294");
    read_data(&mut mat, &[("Fe56", "tests/Fe56.arrow")], &[]);
    mat.calculate_macroscopic_xs(&vec![1], false);
    let photon_paths = HashMap::from([("Fe".to_string(), "tests/Fe.arrow".to_string())]);
    mat.init_photon_data(&photon_paths).unwrap();
    mat
}

/// The cache gives the same bits as a fresh evaluation, keeps them for a
/// repeat at the same energy, and never hands one material's values to
/// another (two densities of one element: same micro XS, different macro).
#[test]
fn test_cached_photon_xs_is_the_fresh_evaluation() {
    let dense = make_fe_photon_material(7.874);
    let light = make_fe_photon_material(1.0);
    let fe = yamc_element::photon::get_element_by_name("Fe").unwrap();
    let mut cache = yamc_materials::PhotonXsCache::default();
    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    for (mat, energy) in [
        (&dense, 1.0e4),
        (&dense, 1.0e5),
        (&dense, 1.0e5),
        (&light, 1.0e5),
        (&dense, 1.0e5),
        (&dense, 2.0e6),
    ] {
        let cached = mat.cached_photon_xs(energy, &mut cache);
        let fresh = mat.calculate_photon_xs(energy);
        for (a, b) in [
            (cached.total, fresh.total),
            (cached.coherent, fresh.coherent),
            (cached.incoherent, fresh.incoherent),
            (cached.photoelectric, fresh.photoelectric),
            (cached.pair_production, fresh.pair_production),
            (cached.heating, fresh.heating),
        ] {
            assert_eq!(a.to_bits(), b.to_bits(), "{energy} eV");
        }
        let (element, micro) = mat.sample_element(cached.total, &cache, &mut rng);
        assert_eq!(element.name, "Fe");
        let expected = fe.calculate_xs(energy);
        assert_eq!(micro.total.to_bits(), expected.total.to_bits());
        assert_eq!(micro.index_grid, expected.index_grid);
        assert_eq!(
            micro.interp_factor.to_bits(),
            expected.interp_factor.to_bits()
        );
    }
}

#[test]
fn test_photon_cache_keeps_sources_separate() {
    let original = yamc_element::photon::get_or_load_element("Fe", "tests/Fe.arrow").unwrap();
    let temporary = tempfile::tempdir().unwrap();
    let other_path = temporary.path().join("Fe.arrow");
    std::fs::create_dir(&other_path).unwrap();
    for entry in std::fs::read_dir("tests/Fe.arrow").unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), other_path.join(entry.file_name())).unwrap();
        }
    }
    let other_source = other_path.to_str().unwrap();
    let other = yamc_element::photon::get_or_load_element("Fe", other_source).unwrap();
    assert!(!Arc::ptr_eq(&original, &other));
    assert_ne!(original.index, other.index);
    let cached = yamc_element::photon::get_or_load_element("Fe", other_source).unwrap();
    assert!(Arc::ptr_eq(&other, &cached));
}

#[test]
fn test_photon_cache_does_not_hide_a_different_source() {
    let element = yamc_element::photon::get_or_load_element("Fe", "tests/Fe.arrow").unwrap();
    assert_eq!(element.atomic_number, 26);
    let missing =
        yamc_element::photon::get_or_load_element("Fe", "tests/missing-photon-source/Fe.arrow");
    assert!(
        missing.is_err(),
        "a cached element must not replace a different data source"
    );
}

#[test]
fn test_init_photon_data_missing_path() {
    let mut mat = make_fe_material();
    let photon_paths = HashMap::new();

    let result = mat.init_photon_data(&photon_paths);
    assert!(
        result.is_err(),
        "Should fail when photon data path is missing"
    );
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("No photon data path"),
        "Error should mention missing path, got: {err}"
    );
}

/// The mean free path is one over the total transport flies by, and asking
/// for it leaves the state transport prepared alone.
#[test]
fn mean_free_path_photon_is_one_over_the_transport_total() {
    let mut mat = make_fe_material();
    mat.photon_data_paths
        .insert("Fe".to_string(), "tests/Fe.arrow".to_string());
    assert!(mat.mean_free_path_photon(1e6).unwrap() > 0.0);
    assert!(mat.cached_elements.is_empty());

    mat.init_photon_data(&mat.photon_data_paths.clone())
        .unwrap();
    for energy in [2e4, 1e5, 1e6, 1.4e7] {
        let path = mat.mean_free_path_photon(energy).unwrap();
        let total = mat.calculate_photon_xs(energy).total;
        assert!(
            (path * total - 1.0).abs() < 1e-12,
            "{path} cm against a total of {total} 1/cm at {energy} eV"
        );
    }
}
