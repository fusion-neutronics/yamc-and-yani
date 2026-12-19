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

#[path = "anything_rows.rs"]
mod anything_rows;
#[path = "chain_arrow_roundtrip.rs"]
mod chain_arrow_roundtrip;
#[path = "chain_from_bytes.rs"]
mod chain_from_bytes;
#[path = "cram_properties.rs"]
mod cram_properties;
#[path = "cram_reference.rs"]
mod cram_reference;
#[path = "decay_mode_particles.rs"]
mod decay_mode_particles;
#[path = "fission_yield_spectrum_fold.rs"]
mod fission_yield_spectrum_fold;
#[path = "matrix_reproducibility.rs"]
mod matrix_reproducibility;
#[path = "missing_subsection_files.rs"]
mod missing_subsection_files;
#[path = "spontaneous_fission.rs"]
mod spontaneous_fission;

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
