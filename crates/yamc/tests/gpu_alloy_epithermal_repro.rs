//! Baseline diagnostic for the GPU multi-isotope epithermal residual on alloys.
//!
//! Prints per-bin GPU/CPU flux ratios across the spectrum for natFe and SS316,
//! and asserts the INTEGRATED flux matches. The dual-grid build (union grid for
//! the collision / nuclide-selection cross sections, coarse grid for the per-MT
//! inelastic buffers) keeps the GPU cross sections bit-exact to the CPU's
//! union-grid lookups. A SEPARATE GPU transport bug leaves the deep-epithermal
//! per-bin ratios high (SS316 1-300 eV ~1.45x, reproduces single-isotope), so
//! this test asserts only the integrated flux; that per-bin residual is a
//! CPU/GPU transport-parity gap still open. Self-skips without an f64 GPU
//! adapter or the cached isotope data.
#![cfg(all(feature = "gpu", not(target_os = "macos")))]

use crate::common::setup::half_decade_flux_model;

use yamc_tallies::filter::Filter;

fn report(name: &str, comp: &[(&str, f64)], density: f64) {
    let Some((mut cpu, ct, settings)) = half_decade_flux_model(comp, density) else {
        eprintln!("{name}: skip (data missing)");
        return;
    };
    cpu.simulate_transport(&settings).unwrap();
    let (mut gpu, gt, settings) = half_decade_flux_model(comp, density).unwrap();
    yamc::gpu::run_on_gpu(&mut gpu, &settings).unwrap();
    let c = ct.get_mean();
    let g = gt.get_mean();
    let edges = if let Filter::Energy(ef) = ct
        .filters
        .iter()
        .find(|f| matches!(f, Filter::Energy(_)))
        .unwrap()
    {
        ef.bins.clone()
    } else {
        vec![]
    };
    let total_c: f64 = c.iter().sum();
    let total_ratio = g.iter().sum::<f64>() / total_c;
    eprintln!("=== {name} (sum CPU={total_c:.4e}, GPU/CPU total={total_ratio:.3}) ===");
    eprintln!("  E_lo(eV)      CPU          GPU        GPU/CPU   %oftot");
    for i in 0..c.len() {
        if c[i] <= 0.0 {
            continue;
        }
        let frac = c[i] / total_c;
        if frac < 1e-4 {
            continue;
        }
        eprintln!(
            "  {:>10.3e}  {:>10.4e}  {:>10.4e}   {:>6.3}   {:>5.2}%",
            edges.get(i).copied().unwrap_or(0.0),
            c[i],
            g[i],
            g[i] / c[i],
            frac * 100.0
        );
    }
    // The integrated flux matches. The dual-grid build fixed the cross-section
    // (finest-vs-union) smearing; the remaining per-bin deep-epithermal residual
    // is a separate GPU transport bug, so we assert only the total.
    assert!(
        (0.92..=1.08).contains(&total_ratio),
        "{name}: integrated GPU/CPU flux {total_ratio:.3} outside [0.92, 1.08]"
    );
}

#[test]
fn alloy_epithermal_baseline() {
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skip: no gpu");
        return;
    }
    // natural Fe (4 isotopes)
    report(
        "natFe",
        &[
            ("Fe54", 0.05845),
            ("Fe56", 0.91754),
            ("Fe57", 0.02119),
            ("Fe58", 0.00282),
        ],
        7.874,
    );
    // SS316-ish (Fe, Cr, Ni, Mo, Mn isotopic expansion)
    report(
        "SS316",
        &[
            ("Fe54", 0.03812),
            ("Fe56", 0.59850),
            ("Fe57", 0.01382),
            ("Fe58", 0.00184),
            ("Cr50", 0.00712),
            ("Cr52", 0.13724),
            ("Cr53", 0.01556),
            ("Cr54", 0.00387),
            ("Ni58", 0.07721),
            ("Ni60", 0.02974),
            ("Ni61", 0.00129),
            ("Ni62", 0.00412),
            ("Ni64", 0.00105),
            ("Mo92", 0.00373),
            ("Mo94", 0.00233),
            ("Mo95", 0.00401),
            ("Mo96", 0.00420),
            ("Mo97", 0.00241),
            ("Mo98", 0.00609),
            ("Mo100", 0.00243),
            ("Mn55", 0.02000),
        ],
        7.99,
    );
}
