//! JEFF-4.0's Ta181 (n,gamma) MF=9 list, as JEFF-4.0 publishes it: 0.5 to
//! Ta182 and 0.5 to its 16-minute isomer up to thermal, and 2.4e-5 to the
//! isomer from 1 keV. The converter writes it as given; a solve holds the
//! evaluation's 1 keV split below 1 keV, says so on the channel, and warns
//! naming the library.
//!
//! The Ta181 file is JEFF-4.0's with MF=1, MF=3 MT=1 and 102, and MF=8 and 9
//! MT=102 kept; the Ta182 isomers are JEFF-4.0's decay records. The chain and
//! the capture cross section are made up, so this runs on any machine; the
//! chain gives the Ta182 isomers their excitation energies, which a run places
//! the capture level by.

use std::collections::HashMap;
use std::sync::Arc;

use endf::radionuclide_production::ISOMER_ENERGY_TOLERANCE;
use yamc_materials::Material;
use yani::{ChainNuclide, ChainReaction};
use yani_convert::branching::{extract_branching, write_branching, DEFAULT_LINEARIZE_TOL};
use yani_transmute::{transmute_material, MultigroupSpectrum, TransmuteStep};

const TA181: &[u8] = include_bytes!("../../endf/fixtures/n-073_Ta_181_jeff-4.0_trimmed.endf.xz");
const TA182M1: &[u8] = include_bytes!("../../endf/fixtures/dec-073_Ta_182m1.jeff40.endf.xz");
const TA182M2: &[u8] = include_bytes!("../../endf/fixtures/dec-073_Ta_182m2.jeff40.endf.xz");

fn evaluation(compressed: &[u8]) -> endf::Material {
    let mut text = Vec::new();
    lzma_rs::xz_decompress(&mut &compressed[..], &mut text).expect("fixture decompresses");
    endf::Material::from_str(std::str::from_utf8(&text).expect("UTF-8")).expect("parses")
}

fn nuclide(name: &str, reactions: Vec<ChainReaction>) -> ChainNuclide {
    ChainNuclide {
        name: name.to_string(),
        half_life: None,
        half_life_uncertainty: None,
        decay_energy: 0.0,
        decay_energy_uncertainty: None,
        decay_evaluated: true,
        excitation_energy: None,
        level_index: None,
        decay_energy_components: Default::default(),
        reactions: reactions.into(),
        decays: vec![],
        fission_yields: None,
        sources: Default::default(),
    }
}

/// Ta181 at 294 K with a 20.5 b 1/v capture and nothing else, so capture is
/// all of its removal.
fn tantalum() -> Material {
    let temperature = "294".to_string();
    let energy: Vec<f64> = (0..=24)
        .map(|i| 10f64.powf(-5.0 + 12.0 * i as f64 / 24.0))
        .collect();
    let cross_section: Vec<f64> = energy.iter().map(|e| 20.5 * (0.0253 / e).sqrt()).collect();
    let capture = yamc_nuclide::reaction::Reaction {
        cross_section: cross_section.into(),
        threshold_idx: 0,
        energy: energy.into(),
        mt_number: 102,
        q_value: 0.0,
        products: vec![].into(),
        scatter_in_cm: false,
        redundant: false,
    };
    let nuclide = yamc_nuclide::nuclide::Nuclide {
        name: Some("Ta181".to_string()),
        element: None,
        atomic_symbol: Some("Ta".to_string()),
        atomic_number: Some(73),
        neutron_number: Some(108),
        mass_number: Some(181),
        atomic_weight_ratio: Some(179.4),
        library: None,
        energy: None,
        reactions: vec![HashMap::from([(102, Arc::new(capture))])],
        fissionable: false,
        available_temperatures: vec![temperature.clone()],
        loaded_temperatures: vec![temperature.clone()],
        data_path: None,
        data_source: None,
        fission_nu: None,
        fast_xs: vec![],
        urr_data: vec![],
        urr_present: false,
        fission_photon_release: None,
        covariance: None,
        angular_covariance: None,
        nubar_covariance: None,
        spectrum_covariance: None,
        resonance_parameters: None,
        elastic_flat_cache: Default::default(),
        fission_chi_flat_cache: Default::default(),
        delayed_neutron_cache: Default::default(),
        inelastic_angle_flat_cache: Default::default(),
        load_scope: Default::default(),
    };
    let mut m = Material::new(
        HashMap::from([("Ta181".to_string(), 5.5e-2)]),
        "atom",
        "sum",
        None,
    )
    .expect("tantalum");
    m.set_temperature(&temperature);
    m.nuclide_data
        .insert("Ta181".to_string(), Arc::new(nuclide));
    m
}

#[test]
fn jeff40_ta181_capture_is_read_as_published_and_solved_on_its_1_kev_split() {
    // Converted as published: the even split is in the rows.
    let rows = extract_branching(
        &[evaluation(TA181)],
        &[evaluation(TA182M1), evaluation(TA182M2)],
        ISOMER_ENERGY_TOLERANCE,
        DEFAULT_LINEARIZE_TOL,
    )
    .expect("branching extracts")
    .rows;
    let capture = |target: &str| {
        rows.iter()
            .find(|r| r.reaction == "(n,gamma)" && r.target == target)
            .unwrap_or_else(|| panic!("no (n,gamma) -> {target} row"))
            .values[..3]
            .to_vec()
    };
    assert_eq!(capture("Ta182"), [0.5, 0.5, 0.9999762]);
    // The isomer's row is written as evaluated, for a run to place.
    let level = rows
        .iter()
        .find(|r| r.reaction == "(n,gamma)" && r.target.starts_with("Ta182@L"))
        .expect("an (n,gamma) row to an excited level")
        .target
        .clone();
    assert_eq!(capture(&level), [0.5, 0.5, 2.361595e-5]);

    // Loaded as a run loads a library's branching subsection.
    let tmp = tempfile::tempdir().expect("tmp");
    let to_ground = ChainReaction {
        kind: "(n,gamma)".to_string(),
        target: Some("Ta182".to_string()),
        branching: 1.0,
        q_value: Some(6.06e6),
        branching_uncertainty: None,
        evaluated_branching: None,
        multiplicity: None,
    };
    let isomer = |name: &str, excitation_energy: f64| ChainNuclide {
        excitation_energy: Some(excitation_energy),
        ..nuclide(name, vec![])
    };
    let chain: HashMap<String, ChainNuclide> = [
        nuclide("Ta181", vec![to_ground]),
        nuclide("Ta182", vec![]),
        isomer("Ta182_m1", 16_263.0),
        isomer("Ta182_m2", 519_572.0),
    ]
    .into_iter()
    .map(|n| (n.name.clone(), n))
    .collect();
    yani::export_chain_parts(&chain, tmp.path(), Some("test"), "test").expect("chain exports");
    let branching = tmp.path().join("branching");
    write_branching(&rows, &branching).expect("branching writes");
    std::fs::write(
        branching.join("provenance.json"),
        r#"{"library": "jeff-4.0"}"#,
    )
    .expect("provenance writes");
    let (chain, branch) = yani::parse_chain_parts(
        &tmp.path().join("decay"),
        Some(&tmp.path().join("reactions")),
        None,
        &[("jeff-4.0", branching.as_path())],
    )
    .expect("chain loads");

    // Every group below 1 keV, where the 1 keV split is held flat, so the
    // isomer's share is that split's whatever the spectrum's shape.
    let spectrum = MultigroupSpectrum {
        boundaries: vec![1.0e-5, 0.1, 1.0, 100.0],
        masses: vec![0.5, 0.3, 0.2],
        flux_error: None,
    };
    let steps = [TransmuteStep {
        dt: 3600.0,
        irradiation: Some((0, 1.0e12)),
    }];
    let results = transmute_material(
        &mut tantalum(),
        &[spectrum],
        &steps,
        Arc::new(chain),
        &branch,
        Default::default(),
        None,
    )
    .expect("transmute");

    let report = results.get_branching_report(0, 0).expect("step 0");
    let channel = report
        .channels
        .iter()
        .find(|c| c.parent == "Ta181" && c.reaction == "(n,gamma)")
        .expect("Ta181 (n,gamma) reported");
    let placeholder = channel
        .placeholder
        .as_ref()
        .expect("the even split is read as a placeholder");
    assert_eq!(
        (placeholder.library.as_str(), placeholder.mt),
        ("jeff-4.0", 102)
    );
    assert_eq!(
        (
            placeholder.even_from,
            placeholder.even_to,
            placeholder.held_from
        ),
        (1.0e-5, 0.0253, 1000.0)
    );
    assert!(
        (placeholder.material_share - 1.0).abs() < 1e-12,
        "{placeholder:?}"
    );
    let held = 2.361595e-5 / (0.9999762 + 2.361595e-5);
    let isomer = channel
        .states
        .iter()
        .find(|s| s.target == "Ta182_m2")
        .expect("Ta182_m2 produced");
    assert!(
        (isomer.share / held - 1.0).abs() < 1e-12,
        "{}",
        isomer.share
    );

    let warning = results
        .placeholder_summary(false)
        .expect("a solve on it warns");
    assert!(
        warning.contains(
            "jeff-4.0 Ta181 (n,gamma), MF=9 MT=102: split evenly between Ta182 and Ta182_m2"
        ),
        "{warning}"
    );
    assert!(
        warning.contains("100.000% of material 0's neutron removal"),
        "{warning}"
    );
}
