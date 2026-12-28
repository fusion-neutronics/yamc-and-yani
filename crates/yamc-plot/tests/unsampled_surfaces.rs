//! Surface kinds the browser cannot evaluate: a flux and an implicit surface.
//!
//! `browser_can_sample` tells a page to carry yamc's image of such a geometry,
//! and the JavaScript `surfaceEval` must answer NaN (unknown) rather than 0 for
//! them: 0 put a cell on both sides of the surface, so it was drawn with the
//! wrong fill and hovered as "on the surface" everywhere.

use std::sync::Arc;

use yamc_geo::region::{HalfspaceType, RegionExpr};
use yamc_geo::surface::{BoundaryType, FluxBoundary, ImplicitFormula, Surface, SurfaceKind};
use yamc_plot::{browser_can_sample, PlotGeometry};

use crate::support::{geometry, geometry_page, js_const, tally_page, tally_params};

fn surface(kind: SurfaceKind) -> Arc<Surface> {
    Arc::new(Surface {
        surface_id: None,
        kind,
        boundary: BoundaryType::Transmission,
        name: None,
    })
}

fn below(s: Arc<Surface>) -> RegionExpr {
    RegionExpr::Halfspace(HalfspaceType::Below(s))
}

fn and(a: RegionExpr, b: RegionExpr) -> RegionExpr {
    RegionExpr::Intersection(Box::new(a), Box::new(b))
}

fn sphere() -> Arc<Surface> {
    surface(SurfaceKind::Sphere {
        x0: 0.0,
        y0: 0.0,
        z0: 0.0,
        radius: 900.0,
    })
}

/// A circular torus (R0 = 600, a = 150) given as a flux surface.
fn flux() -> Arc<Surface> {
    let boundary = FluxBoundary::new(
        1,
        vec![[0, 0], [1, 0]],
        vec![600.0, 150.0],
        vec![[-1, 0]],
        vec![150.0],
    )
    .unwrap();
    Arc::new(Surface::new_flux(Arc::new(boundary), None, None))
}

#[test]
fn browser_can_sample_only_the_kinds_surface_eval_knows() {
    let known = geometry(vec![
        and(
            below(sphere()),
            below(surface(SurfaceKind::Plane {
                a: 0.0,
                b: 0.0,
                c: 1.0,
                d: 0.0,
            })),
        ),
        below(surface(SurfaceKind::Cylinder {
            axis: [0.0, 0.0, 1.0],
            origin: [0.0, 0.0, 0.0],
            radius: 1.0,
        })),
        below(surface(SurfaceKind::ZTorus {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            a: 600.0,
            b: 150.0,
            c: 150.0,
        })),
        below(surface(SurfaceKind::XTorus {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            a: 600.0,
            b: 150.0,
            c: 150.0,
        })),
        below(Arc::new(Surface::x_cone(0.0, 0.0, 0.0, 1.0, None, None))),
    ]);
    assert!(browser_can_sample(&known));

    // One unknown leaf anywhere in any cell is enough, even under a complement.
    let blanket = and(
        below(sphere()),
        RegionExpr::Complement(Box::new(below(flux()))),
    );
    assert!(!browser_can_sample(&geometry(vec![below(flux()), blanket])));
    let formula = ImplicitFormula::new("sqrt(x^2 + y^2 + z^2) - 900").unwrap();
    let implicit = surface(SurfaceKind::Implicit {
        formula: Arc::new(formula),
    });
    assert!(!browser_can_sample(&geometry(vec![
        below(sphere()),
        RegionExpr::Complement(Box::new(below(implicit)))
    ])));
}

#[test]
fn a_page_carries_yamcs_image_only_where_the_browser_cannot_draw_it() {
    let has_image =
        |geometry: &PlotGeometry| !js_const(&geometry_page(geometry), "PRESAMPLED_B64").is_null();
    let ball = geometry(vec![below(sphere())]);
    let torus = geometry(vec![below(flux())]);
    assert!(!has_image(&PlotGeometry::csg(&ball, false)));
    assert!(has_image(&PlotGeometry::csg(&ball, true)), "with bodies");
    assert!(has_image(&PlotGeometry::csg(&torus, false)));
}

#[test]
fn such_a_geometry_is_not_resampled() {
    let geometry = PlotGeometry::csg(&geometry(vec![below(flux())]), false);
    let page = geometry_page(&geometry);
    assert!(page.contains("const RESAMPLE_NOTICE"));
    assert!(page.contains("restorePresampledView();"));
    // No outline plotter for one: only the pre-rendered outline.
    let tally = tally_page(Some(&geometry), &tally_params());
    assert!(tally.contains("const RESAMPLE_NOTICE"));
    assert!(tally.contains("if (!RESAMPLE_NOTICE) {"));
}
