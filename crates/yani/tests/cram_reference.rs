//! CRAM48 against the exact answer. `scripts/gen_cram_reference.py` draws
//! decay and irradiation networks as `cram_properties.rs` does and writes,
//! with each matrix, exp(A t) n0 for six steps from ball arithmetic that
//! bounds its own error, rounded to doubles. Each entry is one double and each
//! step a power of two, so the solver factors exactly the matrix that was
//! exponentiated: every error seen here is the solver's own.
//!
//! The property tests check what any exact solve keeps, so a solve that is
//! wrong the same way every time, a step run slightly fast or a wrong pole,
//! passes them. It fails here.

use yani::cram48_sparse;

/// The error a nuclide may carry: `rel` of its exact amount plus `abs` of its
/// network's atoms, each at least ten times the worst of 500 networks a
/// regime.
fn allowed(regime: &str) -> (f64, f64) {
    match regime {
        // Decay alone: every nuclide is a block of its own, so its error stays
        // relative to its own amount, 7e-15 down to 1e-20 of the network's
        // atoms, and under 5e-41 of them below that.
        "decay" => (2e-13, 1e-39),
        // A production cycle is one LU solve, refined once so each nuclide in
        // it is solved from its own equation: within 6e-12 of its own amount
        // down to 1e-20 of the network's atoms, and under 2e-35 of them below
        // that. The 6e-12 is the largest nuclides where a step cycles atoms
        // round many times, inside the 3e-11 that rounding the matrix to
        // doubles moves them.
        "irradiation" => (1e-10, 2e-34),
        other => panic!("no bound for regime {other}"),
    }
}

#[test]
fn cram48_matches_the_exact_answer() {
    let file: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/cram_reference.json")).unwrap();
    for (k, network) in file["networks"].as_array().unwrap().iter().enumerate() {
        let field = |key: &str| network[key].clone();
        let regime = network["regime"].as_str().unwrap();
        let matrix: Vec<(usize, usize, f64)> = serde_json::from_value(field("matrix")).unwrap();
        let n0: Vec<f64> = serde_json::from_value(field("n0")).unwrap();
        let steps: Vec<f64> = serde_json::from_value(field("steps")).unwrap();
        let exact: Vec<Vec<f64>> = serde_json::from_value(field("exact")).unwrap();
        let atoms: f64 = n0.iter().sum();
        let (rel, abs) = allowed(regime);
        for (&dt, want) in steps.iter().zip(&exact) {
            let got = cram48_sparse(&matrix, n0.len(), &n0, dt).unwrap();
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                let allowed = rel * w.abs() + abs * atoms;
                assert!(
                    (g - w).abs() <= allowed,
                    "{regime} network {k}, {dt} s: nuclide {i} is {g:e}, not {w:e} to within {allowed:e}"
                );
            }
        }
    }
}
