//! The GPU's form factor values against the CPU's, on the same tables.

#![cfg(not(target_os = "macos"))]

use std::path::Path;

use super::run_value_at;
use crate::photon::xs::form_factors::ElementTables;
use crate::{GpuContext, GpuInitError};
use yamc_element::photon_arrow::read_photon_interaction_from_arrow;
use yamc_nuclide::reaction_product::Tabulated1D;

#[test]
fn gpu_form_factor_matches_cpu_evaluate() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(GpuInitError::NoF64Adapter) => {
            println!("no Vulkan f64 adapter -- skipping");
            return;
        }
    };

    let load = |name: &str| {
        read_photon_interaction_from_arrow(Path::new(&format!("../yamc/tests/{name}.arrow")))
            .expect("load photon data")
    };
    let elements = [load("Li"), load("Fe")];
    let tables = ElementTables::new(elements.iter().map(|e| &e.incoherent_form_factor));
    for (i, element) in elements.iter().enumerate() {
        let Tabulated1D::Tabulated1D { x, .. } = &element.incoherent_form_factor;
        // Every point, the middle of every bin, and both sides of the table.
        let mut queries = x.clone();
        queries.extend(x.windows(2).map(|bin| 0.5 * (bin[0] + bin[1])));
        queries.extend([x[0] - 1.0, 2.0 * x[x.len() - 1]]);
        let values = run_value_at(&ctx, &queries, i as u32, &tables);
        for (&query, value) in queries.iter().zip(values) {
            let want = element.incoherent_form_factor.evaluate(query);
            assert!(
                (value - want).abs() <= 1e-12 * want.abs(),
                "element {i} at {query}: {value}, not {want}"
            );
        }
    }
}
