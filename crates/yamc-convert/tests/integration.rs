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

// Helpers shared by the modules below, compiled once.
mod section_values;

#[path = "angular_covariance.rs"]
mod angular_covariance;
#[path = "completion.rs"]
mod completion;
#[path = "covariance.rs"]
mod covariance;
#[path = "energy_ranges.rs"]
mod energy_ranges;
#[path = "fission_covariance.rs"]
mod fission_covariance;
#[path = "output_directory.rs"]
mod output_directory;
#[path = "reaction_ranges.rs"]
mod reaction_ranges;
#[path = "resonance_parameters.rs"]
mod resonance_parameters;
#[path = "section_values_fission.rs"]
mod section_values_fission;
#[path = "section_values_neutron.rs"]
mod section_values_neutron;
#[path = "section_values_photon.rs"]
mod section_values_photon;
#[path = "section_values_products.rs"]
mod section_values_products;
#[path = "sections.rs"]
mod sections;
#[path = "thermal_first_temperature.rs"]
mod thermal_first_temperature;
#[path = "thermal_split_runs.rs"]
mod thermal_split_runs;
#[path = "two_body_photon.rs"]
mod two_body_photon;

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
