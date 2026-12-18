//! Every integration test of this crate that can share a process, as one
//! binary: linking one binary per file dominated the test build on Windows and
//! macOS. Each file is a module here, loaded by `#[path]` so its own `mod`
//! declarations resolve as they did when it was a crate root.
//!
//! A file that changes process-wide state (the global nuclear-data config, the
//! storage backend, the cache root, ...) is a `[[test]]` of its own in
//! Cargo.toml instead: `cargo test` runs a binary's tests as threads of one
//! process. `every_test_file_is_built` below fails for a file that is neither.

// Files written as crate roots wrap their tests in `mod <file name>`.
#![allow(clippy::module_inception)]

// Helpers shared by the modules below, compiled once. Which of their items are
// used depends on the features and the OS, since many users are `cfg`-gated.
#[allow(dead_code)]
mod common;

#[path = "branching_sources.rs"]
mod branching_sources;
#[path = "covariance_fold_nc_derived.rs"]
mod covariance_fold_nc_derived;
#[path = "covariance_fold_one_over_e.rs"]
mod covariance_fold_one_over_e;
#[path = "covariance_fold_real_tape.rs"]
mod covariance_fold_real_tape;
#[path = "covariance_fold_under_shielding.rs"]
mod covariance_fold_under_shielding;
#[path = "cross_section_field.rs"]
mod cross_section_field;
#[path = "decay_branching_uncertainty.rs"]
mod decay_branching_uncertainty;
#[path = "decay_energy_uncertainty.rs"]
mod decay_energy_uncertainty;
#[path = "decay_photon_line_uncertainty.rs"]
mod decay_photon_line_uncertainty;
#[path = "default_temperature.rs"]
mod default_temperature;
#[path = "fission_yield_uncertainty.rs"]
mod fission_yield_uncertainty;
#[path = "flux_covariance.rs"]
mod flux_covariance;
#[path = "flux_uncertainty_branching.rs"]
mod flux_uncertainty_branching;
#[path = "flux_uncertainty_under_shielding.rs"]
mod flux_uncertainty_under_shielding;
#[path = "half_life_uncertainty.rs"]
mod half_life_uncertainty;
#[path = "isomer_branching_uncertainty.rs"]
mod isomer_branching_uncertainty;
#[path = "isomer_only_branching.rs"]
mod isomer_only_branching;
#[path = "level_placement.rs"]
mod level_placement;
#[path = "nubar_field.rs"]
mod nubar_field;
#[path = "placeholder_split.rs"]
mod placeholder_split;
#[path = "reaction_rate_spectrum.rs"]
mod reaction_rate_spectrum;
#[path = "resonance_parameter_sampling.rs"]
mod resonance_parameter_sampling;
#[path = "resonance_parameters_under_transport.rs"]
mod resonance_parameters_under_transport;
#[path = "shielded_recollapse.rs"]
mod shielded_recollapse;
#[path = "shielded_replicas.rs"]
mod shielded_replicas;
#[path = "shielding_reference.rs"]
mod shielding_reference;
#[path = "shielding_report_across_spectra.rs"]
mod shielding_report_across_spectra;
#[path = "spectrum_validation.rs"]
mod spectrum_validation;
#[path = "spontaneous_fission.rs"]
mod spontaneous_fission;
#[path = "step_splitting.rs"]
mod step_splitting;
#[path = "temperature_widening.rs"]
mod temperature_widening;
#[path = "transmute_materials.rs"]
mod transmute_materials;
#[path = "transport_fields.rs"]
mod transport_fields;
#[path = "tritium_breeder.rs"]
mod tritium_breeder;
#[path = "uncertainty_attribution.rs"]
mod uncertainty_attribution;
#[path = "zero_flux_groups.rs"]
mod zero_flux_groups;

/// `autotests = false`, so a file added to `tests/` builds only if it is
/// declared above or named in a `[[test]]`. This makes forgetting both fail.
#[test]
fn every_test_file_is_built() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let manifest = std::fs::read_to_string(dir.join("../Cargo.toml")).unwrap();
    let this = include_str!("integration.rs");
    let mut missing = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        if !name.ends_with(".rs") || name == "integration.rs" {
            continue;
        }
        let declared = this.contains(&format!("#[path = \"{name}\"]"));
        let own = manifest.contains(&format!("path = \"tests/{name}\""));
        if !declared && !own {
            missing.push(name);
        }
    }
    assert!(
        missing.is_empty(),
        "not built by any test target: {missing:?}"
    );
}
