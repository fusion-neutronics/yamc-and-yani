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

#[path = "borrowed_buffers.rs"]
mod borrowed_buffers;
#[path = "correlated_angle_parse.rs"]
mod correlated_angle_parse;
#[path = "correlated_mu_interp_index.rs"]
mod correlated_mu_interp_index;
#[path = "covariance_arrow.rs"]
mod covariance_arrow;
#[path = "data_tests.rs"]
mod data_tests;
#[path = "delayed_photon_scaling.rs"]
mod delayed_photon_scaling;
#[path = "deposit_validation.rs"]
mod deposit_validation;
#[path = "deposits.rs"]
mod deposits;
#[path = "discriminant_resolution.rs"]
mod discriminant_resolution;
#[path = "fission_photon_section.rs"]
mod fission_photon_section;
#[path = "group_structures.rs"]
mod group_structures;
#[path = "heating_local.rs"]
mod heating_local;
#[path = "load_scope_cache.rs"]
mod load_scope_cache;
#[path = "load_scope_equivalence.rs"]
mod load_scope_equivalence;
#[path = "local_release_folders.rs"]
mod local_release_folders;
#[path = "lookup_with_index.rs"]
mod lookup_with_index;
#[path = "reaction.rs"]
mod reaction;
#[path = "reaction_partials.rs"]
mod reaction_partials;
#[path = "temperature_blend.rs"]
mod temperature_blend;
#[path = "test_arrow_reader.rs"]
mod test_arrow_reader;
#[path = "urr_reaction_split.rs"]
mod urr_reaction_split;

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
