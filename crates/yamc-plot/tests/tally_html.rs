//! What `yamc_plot::build_interactive_tally_html` writes into a page.

use std::sync::Arc;

use yamc_geo::geometry::CsgGeometry;
use yamc_geo::region::{HalfspaceType, RegionExpr};
use yamc_geo::surface::{BoundaryType, Surface, SurfaceKind};
use yamc_plot::PlotGeometry;

use crate::support::{geometry, js_const, node, tally_page, tally_params};

fn ball_in_shell() -> CsgGeometry {
    let sphere = |name: &str, radius: f64| {
        Arc::new(Surface {
            surface_id: None,
            kind: SurfaceKind::Sphere {
                x0: 0.0,
                y0: 0.0,
                z0: 0.0,
                radius,
            },
            boundary: BoundaryType::Transmission,
            name: Some(name.to_string()),
        })
    };
    let (inner, outer) = (sphere("inner", 3.0), sphere("outer", 10.0));
    geometry(vec![
        RegionExpr::Halfspace(HalfspaceType::Below(inner.clone())),
        RegionExpr::Intersection(
            Box::new(RegionExpr::Halfspace(HalfspaceType::Below(outer))),
            Box::new(RegionExpr::Halfspace(HalfspaceType::Above(inner))),
        ),
    ])
}

#[test]
fn a_page_with_a_geometry_names_its_surfaces() {
    let mut csg = ball_in_shell();
    csg.cells[0].name = Some("core".into());
    let html = tally_page(Some(&PlotGeometry::csg(&csg, false)), &tally_params());
    let surfaces = js_const(&html, "SURFACE_TABLE");
    let names: Vec<_> = surfaces
        .as_array()
        .unwrap()
        .iter()
        .map(|s| &s["name"])
        .collect();
    assert_eq!(names, ["inner", "outer"]);
    assert_eq!(js_const(&html, "CELL_NAMES")["1"], "core");
    assert_eq!(js_const(&html, "GEOMETRY_KIND"), "csg");
    // Tooltip uses position:fixed so the legend / colorbar don't clip it.
    assert!(html.contains("position: fixed"));
}

#[test]
fn a_page_without_a_geometry_has_none() {
    let html = tally_page(None, &tally_params());
    assert!(js_const(&html, "GEOMETRY_JSON").is_null());
    assert_eq!(js_const(&html, "SURFACE_TABLE"), serde_json::json!([]));
}

/// The browser cannot place the bodies in a cell, so it must not draw the
/// outline of the cells alone when another slice is shown.
#[test]
fn a_page_of_a_geometry_with_bodies_does_not_resample_it() {
    let page = |has_bodies| {
        let geometry = PlotGeometry::csg(&ball_in_shell(), has_bodies);
        js_const(&tally_page(Some(&geometry), &tally_params()), "HAS_BODIES")
    };
    assert_eq!(page(true), true);
    assert_eq!(page(false), false);
    let viewer = include_str!("../src/tally_viewer.js");
    assert!(viewer.contains("const RESAMPLE_NOTICE = HAS_BODIES"));
}

/// A title is text, whatever is in it: not the end of the script or of the
/// attribute it stands in.
#[test]
fn a_title_cannot_break_out_of_the_page() {
    let mut params = tally_params();
    params.title = "a \"b\" \\ </script><b>".into();
    params.colorbar_title = "\"><script>alert(1)</script>".into();
    let html = tally_page(None, &params);
    assert!(!html.contains("alert(1)</script>"));
    assert!(html.contains("value=\"&quot;>&lt;script>alert(1)&lt;/script>\""));
    assert_eq!(js_const(&html, "TITLE"), params.title.as_str());
    let start = html.rfind("<script>").unwrap() + "<script>".len();
    node(&["--check"], &html[start..html.rfind("</script>").unwrap()]);
}

#[test]
fn axis_units_are_checked_against_one_table() {
    use yamc_plot::axis_unit_scale;
    assert_eq!(axis_unit_scale("cm"), Ok(1.0));
    assert_eq!(axis_unit_scale("m"), Ok(0.01));
    assert_eq!(axis_unit_scale("mm"), Ok(10.0));
    assert_eq!(axis_unit_scale("km"), Ok(1e-5));
    let err = axis_unit_scale("in").unwrap_err();
    assert!(err.contains("axis_units must be one of"), "{err}");
}

#[test]
fn an_auto_colorbar_label_follows_the_scaling_factor() {
    let mut params = tally_params();
    params.colorbar_auto = true;
    let html = tally_page(None, &params);
    assert!(html.contains("colorbarAuto: true"));
    assert!(html.contains("function colorbarText()"));
}
