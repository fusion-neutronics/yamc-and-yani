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

#[path = "branching_covariance.rs"]
mod branching_covariance;
#[path = "branching_facts.rs"]
mod branching_facts;
#[path = "branching_routes.rs"]
mod branching_routes;
#[path = "decay_continuum.rs"]
mod decay_continuum;
#[path = "decay_fill.rs"]
mod decay_fill;
#[path = "decay_inconsistencies.rs"]
mod decay_inconsistencies;
#[path = "decay_line_uncertainty.rs"]
mod decay_line_uncertainty;
#[path = "even_split.rs"]
mod even_split;
#[path = "mt5_conservation.rs"]
mod mt5_conservation;
#[path = "mt5_products.rs"]
mod mt5_products;
#[path = "multi_material_tapes.rs"]
mod multi_material_tapes;
#[path = "partial_sums.rs"]
mod partial_sums;
#[path = "production_states.rs"]
mod production_states;
#[path = "reaction_vocabulary.rs"]
mod reaction_vocabulary;
#[path = "round_trip.rs"]
mod round_trip;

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
