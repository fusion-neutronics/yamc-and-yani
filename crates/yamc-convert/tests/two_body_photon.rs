//! H1's capture photon through the real NJOY (issue #101).
//!
//! `synthetic-law2-photon.endf` gives the photon as JENDL-5 does, MF=6 LAW=2
//! at incident energies up to 200 MeV (see `tools/make_law2_photon_endf.py`).
//! ACER writes it with zero probability from 0.0253 eV up, which the converter
//! refuses to publish; the conversion takes the line from the evaluation
//! instead, so `heating-local` gets the 2.2233 MeV each capture emits. Skips
//! without `njoy` on PATH.

use std::collections::HashSet;

use yamc_convert::entry::{convert_neutron_transport, Provenance, Source};
use yamc_nuclide::heating_local::capture_photon_gap_at;
use yamc_nuclide::load_scope::LoadScope;
use yamc_nuclide::nuclide_arrow::read_nuclide_from_arrow;
use yamc_nuclide::reaction_product::AngleEnergyDistribution;

const EVALUATION: &[u8] = include_bytes!("../../endf/fixtures/synthetic-law2-photon.endf.xz");

#[test]
fn a_law_2_capture_photon_carries_its_energy() {
    if !yamc_test_cache::njoy_on_path() {
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("synthetic-law2-photon.endf");
    let mut text = Vec::new();
    lzma_rs::xz_decompress(&mut &EVALUATION[..], &mut text).expect("fixture decompresses");
    std::fs::write(&path, text).expect("fixture is written");

    let dir = convert_neutron_transport(
        &Source::Endf {
            path: &path,
            njoy_exec: "njoy",
            temperatures: vec![294.0],
        },
        tmp.path(),
        &Provenance::default(),
        false,
    )
    .expect("the conversion restores the photon ACER zeroed");

    let scope = LoadScope::full().with_temperatures(Some(HashSet::from(["294".to_string()])));
    let n = read_nuclide_from_arrow(&dir, &scope).expect("the conversion loads");
    let grid = n.energy.as_ref().unwrap()[&n.loaded_temperatures[0]]
        .as_slice()
        .to_vec();
    let awr = n.atomic_weight_ratio.unwrap();
    for e in [1e-5, 0.0253, 1.0, 1e3, 1e6] {
        let gap = capture_photon_gap_at(&n.reactions[0], &grid, awr, e).expect("capture");
        // The line at AWP + awr/(awr+1) E, at the grid point at or below e.
        let line = 2.2233e6 + awr / (awr + 1.0) * gap.energy;
        assert!(
            (gap.from_products - line).abs() < 1.0,
            "{} eV of photons per capture at {e} eV, not {line}",
            gap.from_products
        );
    }

    // ACER writes the photon isotropic. The evaluation's P1 coefficient,
    // 0.01 min(E / 1 MeV, 1) in the laboratory frame, is the mean cosine of
    // each table the conversion takes from it instead.
    let photon = &n.reactions[0][&102].products[0];
    let AngleEnergyDistribution::UncorrelatedAngleEnergy { angle, .. } = &photon.distribution[0]
    else {
        panic!("an uncorrelated capture photon");
    };
    assert_eq!(
        angle.energy.len(),
        155,
        "one table per incident energy given"
    );
    for (e, t) in angle.energy.iter().zip(&angle.mu) {
        let mean: f64 =
            t.x.windows(2)
                .zip(t.p.windows(2))
                .map(|(x, p)| {
                    (x[1] - x[0]) / 6.0 * (p[0] * (2.0 * x[0] + x[1]) + p[1] * (x[0] + 2.0 * x[1]))
                })
                .sum();
        let a1 = 0.01 * (e / 1e6).min(1.0);
        assert!(
            (mean - a1).abs() < 1e-9,
            "mean cosine {mean} at {e} eV, not {a1}"
        );
    }
}
