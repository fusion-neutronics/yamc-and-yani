//! The self-shielding solve against an exact reference.
//!
//! The reference is a yamc Monte Carlo of an infinite medium: W186 at the
//! density of tungsten metal (0.0625 atoms/b-cm) mixed with H-1. Hydrogen's
//! flat scattering and wide collision window make it the escape term of the
//! slowing-down equation, so a background of `sigma0` barns per W186 atom is
//! a chord of `1 / (sigma0 * 0.0625)` cm here. Ten million histories at each
//! background, the `(n,gamma)` group factor formed in the collapse's own
//! within-group weighting from 2000 fine bins over 10 to 400 eV; statistical
//! errors are 0.05% or less.
//!
//! The in-scattering source used to be taken at the unshielded flux, which
//! refilled the dips: 0.94 over 15 to 25 eV at a 1 cm chord where the
//! reference gives 0.074, and less shielding the denser the lump.
//!
//! Self-skips when the nuclear-data fixtures are missing.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use yamc_materials::Material;
use yani_transmute::{transmute_material_shielded, MultigroupSpectrum, Shielding, TransmuteStep};

const ABSORBER: &str = "W186";
const ATOMS_PER_BARN_CM: f64 = 0.0625;

/// `(sigma0 in barns per W186 atom, reference factor)`, per group.
const LOW: [(f64, f64); 4] = [
    (1.6, 0.0543),
    (16.0, 0.0743),
    (160.0, 0.1300),
    (1600.0, 0.2833),
];
const HIGH: [(f64, f64); 4] = [
    (1.6, 0.0676),
    (16.0, 0.1085),
    (160.0, 0.2583),
    (1600.0, 0.5987),
];

/// The published chain fixture and its branching table.
type Loaded = (Arc<HashMap<String, yani::ChainNuclide>>, yani::BranchTable);

/// The chain fixture, parsed once, or `None` when it is not fetched.
fn loaded() -> Option<&'static Loaded> {
    static LOADED: OnceLock<Option<Loaded>> = OnceLock::new();
    LOADED
        .get_or_init(|| {
            let dir = yamc_test_cache::chain_dir()?;
            let (chain, branch) = yani::parse_chain_dir(&dir).expect("parse the chain fixture");
            Some((Arc::new(chain), branch))
        })
        .as_ref()
}

/// W186's capture rate per unit flux with the whole spectrum in `[lo, hi]`.
fn capture(data: &str, lo: f64, hi: f64, shielding: Option<&Shielding>) -> f64 {
    let (chain, branch) = loaded().expect("the chain fixture");
    let mut m = Material::new(
        HashMap::from([(ABSORBER.to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(19.3),
    )
    .expect("W186 material");
    m.set_temperature("294");
    m.read_nuclear_data(
        &HashMap::from([(ABSORBER.to_string(), data.to_string())]),
        None,
    )
    .expect("read W186");
    let id = m.get_material_id().unwrap_or(0);
    let spectra = vec![MultigroupSpectrum {
        boundaries: vec![1.0e-5, lo, hi, 2.0e7],
        masses: vec![0.0, 1.0, 0.0],
        flux_error: None,
    }];
    let steps = vec![TransmuteStep {
        dt: 1.0,
        irradiation: Some((0, 1.0e10)),
    }];
    let results = transmute_material_shielded(
        &mut m,
        &spectra,
        &steps,
        Arc::clone(chain),
        branch,
        Default::default(),
        None,
        shielding,
    )
    .expect("transmute");
    results
        .get_reaction_rates(id, 0)
        .and_then(|r| r.get(ABSORBER).cloned())
        .and_then(|r| r.get("(n,gamma)").cloned())
        .map(|edges| edges.iter().map(|(_, rate)| rate).sum())
        .expect("the step drove W186 capture")
}

/// The factor at each background, and that it agrees with the reference
/// within `tolerance` and rises as the lump is diluted.
fn check(data: &str, lo: f64, hi: f64, reference: &[(f64, f64)], tolerance: f64) {
    let dilute = capture(data, lo, hi, None);
    let mut previous = 0.0;
    for &(sigma0, want) in reference {
        let chord = 1.0 / (sigma0 * ATOMS_PER_BARN_CM);
        let shielding = Shielding::new(chord).expect("a chord");
        let got = capture(data, lo, hi, Some(&shielding)) / dilute;
        assert!(
            (got / want - 1.0).abs() < tolerance,
            "{lo}-{hi} eV at {sigma0} b ({chord:.4} cm): factor {got:.4}, the reference gives {want}"
        );
        assert!(
            got > previous,
            "{lo}-{hi} eV: the factor must rise as the lump is diluted, {got:.4} at {sigma0} b \
             after {previous:.4}"
        );
        previous = got;
    }
}

/// The 18.8 eV resonance. The gap grows as the lump gets denser (2% at
/// 1600 b, 11% at 1.6 b), where hydrogen re-entering at the asymptotic flux
/// is the reference's approximation to the escape term.
#[test]
fn w186_15_to_25_ev_matches_the_monte_carlo() {
    let (Some(data), Some(_)) = (yamc_test_cache::nuclide(ABSORBER), loaded()) else {
        eprintln!("skipping: W186 or the chain fixture missing");
        return;
    };
    check(&data, 15.0, 25.0, &LOW, 0.12);
}

/// Within 0.5% from 16 to 1600 b and 4.4% at 1.6 b, the gap growing with
/// density as over 15 to 25 eV. The uniform march used to sit 2.8% from it at
/// 1.6 b and 1.6% at 16 b, its own step error in the first partly cancelling
/// the gap; resolved at the data's points, the march gives its converged
/// value (#120).
#[test]
fn w186_100_to_300_ev_matches_the_monte_carlo() {
    let (Some(data), Some(_)) = (yamc_test_cache::nuclide(ABSORBER), loaded()) else {
        eprintln!("skipping: W186 or the chain fixture missing");
        return;
    };
    check(&data, 100.0, 300.0, &HIGH, 0.05);
}
