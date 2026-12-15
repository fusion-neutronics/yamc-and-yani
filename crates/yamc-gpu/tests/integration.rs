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

#[path = "cpu_gpu_elastic_parity.rs"]
mod cpu_gpu_elastic_parity;
#[path = "cpu_gpu_secondary_parity.rs"]
mod cpu_gpu_secondary_parity;
#[path = "gpu_atomic_relaxation.rs"]
mod gpu_atomic_relaxation;
#[path = "gpu_compton_doppler.rs"]
mod gpu_compton_doppler;
#[path = "gpu_compton_scatter.rs"]
mod gpu_compton_scatter;
#[path = "gpu_incoherent_sf.rs"]
mod gpu_incoherent_sf;
#[path = "gpu_pe_subshell.rs"]
mod gpu_pe_subshell;
#[path = "gpu_photon_element_select.rs"]
mod gpu_photon_element_select;
#[path = "gpu_photon_select.rs"]
mod gpu_photon_select;
#[path = "gpu_rayleigh.rs"]
mod gpu_rayleigh;
#[path = "gpu_rotate_mu_phi.rs"]
mod gpu_rotate_mu_phi;
#[path = "gpu_sauter_direction.rs"]
mod gpu_sauter_direction;
#[path = "inelastic_flat_cache_parity.rs"]
mod inelastic_flat_cache_parity;
#[path = "photon_dominant_element.rs"]
mod photon_dominant_element;
#[path = "photon_xs_edges.rs"]
mod photon_xs_edges;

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
