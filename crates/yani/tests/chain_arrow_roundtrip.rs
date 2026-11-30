//! Round-trip the chain writer: parse the published chain, export it, re-parse
//! the export, and check it matches the original.

use std::collections::HashMap;

use yani::{export_chain_parts, parse_chain_dir, ChainNuclide, DecaySourceDistribution};

fn sort_chain_fields(chain: &mut HashMap<String, ChainNuclide>) {
    for nuc in chain.values_mut() {
        std::sync::Arc::make_mut(&mut nuc.reactions).sort_by(|a, b| {
            a.kind
                .cmp(&b.kind)
                .then_with(|| a.target.cmp(&b.target))
                .then_with(|| a.branching.partial_cmp(&b.branching).unwrap())
        });
        nuc.decays.sort_by(|a, b| {
            a.kind
                .cmp(&b.kind)
                .then_with(|| a.target.cmp(&b.target))
                .then_with(|| a.branching.partial_cmp(&b.branching).unwrap())
        });
    }
}

fn approx_eq(a: f64, b: f64, rel: f64) -> bool {
    // An (n,X) row's branching is NaN until it is folded against a spectrum,
    // so NaN on both sides is the same value.
    if a == b || (a.is_nan() && b.is_nan()) {
        return true;
    }
    let denom = a.abs().max(b.abs()).max(1.0);
    (a - b).abs() / denom < rel
}

#[test]
fn chain_writer_roundtrip() {
    let Some(src) = yamc_test_cache::chain_dir() else {
        eprintln!("skipping: the transmutation chain fixture is not fetched");
        return;
    };

    let mut original = parse_chain_dir(&src).expect("parse the published chain").0;
    // The exact source comparison below proves that each continuum and its law
    // survive the round trip. The count is checked here, so that a reader that
    // drops continua cannot pass by comparing empty sets.
    let continua = original
        .values()
        .flat_map(|n| n.sources.iter())
        .filter(|s| matches!(s.distribution, DecaySourceDistribution::Tabular { .. }))
        .count();
    assert!(continua > 0, "the published chain carries continua");

    let tmp =
        std::env::temp_dir().join(format!("yani_chain_roundtrip_{}.arrow", std::process::id()));
    if tmp.exists() {
        std::fs::remove_dir_all(&tmp).unwrap();
    }
    let converter = "yani-python 0.22.1 (core 0123abc)";
    export_chain_parts(&original, &tmp, Some("endf-b8.1"), converter).expect("export");

    // manifest.json records the real library (not "unknown") and the build
    // that wrote it.
    let manifest_json =
        std::fs::read_to_string(tmp.join("manifest.json")).expect("read manifest.json");
    let manifest: serde_json::Value = serde_json::from_str(&manifest_json).expect("JSON");
    assert_eq!(manifest["library"], "endf-b8.1", "{manifest_json}");
    assert_eq!(manifest["converter"], converter, "{manifest_json}");

    let mut reparsed = parse_chain_dir(&tmp).expect("reparse").0;
    std::fs::remove_dir_all(&tmp).ok();

    assert_eq!(original.len(), reparsed.len(), "nuclide count");

    sort_chain_fields(&mut original);
    sort_chain_fields(&mut reparsed);

    let mut failures = Vec::new();
    for (name, a) in &original {
        let b = reparsed.get(name).expect("nuclide in reparsed");

        match (a.half_life, b.half_life) {
            (Some(x), Some(y)) if approx_eq(x, y, 1e-12) => {}
            (None, None) => {}
            (x, y) => failures.push(format!("{name}: half_life {x:?} != {y:?}")),
        }

        assert_eq!(a.decays.len(), b.decays.len(), "{name}: decay count");
        for (x, y) in a.decays.iter().zip(&b.decays) {
            if x.kind != y.kind
                || x.target != y.target
                || !approx_eq(x.branching, y.branching, 1e-12)
            {
                failures.push(format!("{name}: decay mismatch"));
                break;
            }
        }

        assert_eq!(
            a.reactions.len(),
            b.reactions.len(),
            "{name}: reaction count"
        );
        for (x, y) in a.reactions.iter().zip(b.reactions.iter()) {
            if x.kind != y.kind
                || x.target != y.target
                || !approx_eq(x.branching, y.branching, 1e-12)
            {
                failures.push(format!("{name}: reaction mismatch"));
                break;
            }
        }

        // Exactly, the kind and the law included: a continuum that came back
        // as lines would be read in the wrong units.
        assert_eq!(a.sources, b.sources, "{name}: sources");

        match (&a.fission_yields, &b.fission_yields) {
            (Some(x), Some(y)) => {
                assert_eq!(x.yields.len(), y.yields.len(), "{name}: fy count");
                for (fx, fy) in x.yields.iter().zip(&y.yields) {
                    assert!(approx_eq(fx.energy, fy.energy, 1e-12));
                    assert_eq!(fx.products.len(), fy.products.len());
                }
            }
            (None, None) => {}
            _ => failures.push(format!("{name}: fission_yields presence mismatch")),
        }
    }

    assert!(
        failures.is_empty(),
        "{} mismatches (first 10):\n{}",
        failures.len(),
        failures
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
