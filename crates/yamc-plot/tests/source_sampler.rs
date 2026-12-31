//! The source points the geometry page samples in the browser.

use crate::browser_surface_eval::{js_with, node};

const SAMPLER_JS: &str = include_str!("../src/source_sampler.js");

/// The page's sampler, run on `source` as JS.
fn sampled(source: &str, print: &str) -> serde_json::Value {
    // `js_with` looks for functions that start a line after the first.
    let js = js_with(&format!("\n{SAMPLER_JS}"), &["sampleSourcePoints"]);
    node(&format!(
        "{js}\nconst points = sampleSourcePoints({{ sources: {source} }}, 2000);\n{print}"
    ))
}

#[test]
fn positions_drawn_beforehand_are_picked_by_source_strength() {
    let energy = r#"{ "Uniform": { "a": 1, "b": 2 } }"#;
    let source = format!(
        r#"[{{ "strength": 3, "energy": {energy}, "spatial": {{ "Sampled": [[1, 0, 0], [2, 0, 0]] }} }},
            {{ "strength": 1, "energy": {energy}, "spatial": {{ "Sampled": [[3, 0, 0]] }} }}]"#
    );
    let counts = sampled(
        &source,
        "console.log(JSON.stringify([1, 2, 3].map((x) => points.filter((p) => p[0] === x).length)));",
    );
    // Expected 750, 750 and 500 of the 2000, to within five standard deviations.
    for (count, expected) in counts.as_array().unwrap().iter().zip([750.0, 750.0, 500.0]) {
        let count = count.as_f64().unwrap();
        assert!((count - expected).abs() < 110.0, "{counts}");
    }
}

#[test]
fn a_position_of_an_unknown_kind_is_an_error_not_the_origin() {
    let message = sampled(
        r#"[{ "strength": 1, "energy": {}, "spatial": { "Point": { "xyz": [1, 2, 3] } } }]"#,
        "let m = 'none'; try { _samplePosition({ Blob: {} }, Math.random); } catch (e) { m = e.message; }
         console.log(JSON.stringify(m));",
    );
    assert_eq!(message, "no way to sample a source position of kind Blob");
}
