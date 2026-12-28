//! `TallyPlot`: which slice a plot opens at, what it is labelled, and what its
//! page does with a relative error, a moved slice and a geometry with bodies.

use std::sync::Arc;

use yamc_geo::cell::GeoCell;
use yamc_geo::geometry::CsgGeometry;
use yamc_geo::region::{HalfspaceType, Region, RegionExpr};
use yamc_geo::surface::{BoundaryType, Surface, SurfaceKind};
use yamc_plot::{ContourParams, PlotGeometry, SliceBins, TallyPlot, TallyPlotOptions};
use yamc_tallies::filter::Filter;
use yamc_tallies::{MeshFilter, RegularRectangularMesh, Tally};

use crate::browser_surface_eval::{js_with, node};

/// A flux tally on a 4 x 4 x 4 mesh of 2 cm voxels from the origin.
fn tally() -> Tally {
    let mut tally = Tally::new();
    tally.scores = vec!["flux".parse().unwrap()];
    tally.name = Some("wall".into());
    tally.filters = vec![Filter::Mesh(MeshFilter::new(RegularRectangularMesh::new(
        [0.0; 3], [8.0; 3], [4; 3],
    )))];
    tally
}

fn options() -> TallyPlotOptions {
    TallyPlotOptions {
        basis: "xy".into(),
        slice_coord: None,
        slices: SliceBins::Initial,
        score_index: 0,
        energy_index: None,
        values: vec!["mean".into()],
        colorscale: "Viridis".into(),
        log_scale: true,
        outline: Some("cell".into()),
        contour: ContourParams::default(),
        resolution: 400,
        axis_units: "cm".into(),
        title: None,
        colorbar_title: None,
        scaling_factor: 1.0,
        font_size: 12,
        show_colorbar: true,
    }
}

fn page(options: TallyPlotOptions) -> String {
    TallyPlot::new(&tally(), None, options)
        .unwrap()
        .html(None, None)
}

fn refusal(options: TallyPlotOptions) -> String {
    TallyPlot::new(&tally(), None, options)
        .err()
        .expect("the options were accepted")
}

/// A page's `const NAME = value;`.
fn constant<'a>(html: &'a str, name: &str) -> &'a str {
    let rest = html.split_once(&format!("\nconst {name} = ")).unwrap().1;
    rest.split_once(";\n").unwrap().0
}

#[test]
fn a_plot_opens_at_the_embedded_slice_nearest_the_coordinate() {
    for (slices, slice_coord, bin) in [
        (SliceBins::Initial, None, "2"),
        (SliceBins::Initial, Some(3.0), "1"),
        (SliceBins::All, None, "2"),
        (SliceBins::All, Some(7.5), "3"),
        (SliceBins::Bins(vec![0, 3]), Some(5.0), "3"),
        (SliceBins::Bins(vec![0, 3]), Some(0.5), "0"),
    ] {
        let html = page(TallyPlotOptions {
            slices,
            slice_coord,
            ..options()
        });
        assert_eq!(constant(&html, "INITIAL_SLICE_BIN"), bin);
        // The title is of that slice, at the middle of its bin.
        let z = 2.0 * bin.parse::<f64>().unwrap() + 1.0;
        assert_eq!(
            constant(&html, "TITLE"),
            format!("\"Tally mean (XY plane at z = {z:.4} cm)\"")
        );
    }
}

#[test]
fn slices_that_cannot_be_drawn_are_refused() {
    let with = |change: fn(&mut TallyPlotOptions)| {
        let mut o = options();
        change(&mut o);
        refusal(o)
    };
    assert_eq!(
        with(|o| o.slices = SliceBins::Bins(vec![])),
        "slices must not be empty"
    );
    assert!(with(|o| o.slices = SliceBins::Bins(vec![4])).contains("slice index 4 out of range"));
    for coord in [-0.1, 8.0, f64::NAN] {
        let mut o = options();
        o.slice_coord = Some(coord);
        assert!(refusal(o).contains("is outside mesh bounds"));
    }
    assert_eq!(with(|o| o.values.clear()), "value list must not be empty");
    assert!(with(|o| o.outline = Some("surface".into())).contains("outline must be"));
    assert!(with(|o| o.basis = "zx".into()).contains("basis must be"));
}

#[test]
fn the_colorbar_label_gives_the_unit_of_what_is_drawn() {
    let label = |value: &str| {
        let html = page(TallyPlotOptions {
            values: vec![value.into()],
            ..options()
        });
        let rest = html.split_once("colorbarLabel: \"").unwrap().1;
        rest.split_once("\",\n").unwrap().0.to_string()
    };
    assert_eq!(label("relative_error"), "wall relative error");
    assert!(label("mean").starts_with("wall ["));
    assert_eq!(label("mean"), label("standard_deviation"));
}

/// Runs `script` with the page's own functions `roots`, its constants and a
/// viewer state `state`.
fn run(html: &str, roots: &[&str], state: &str, script: &str) -> serde_json::Value {
    let constants: Vec<String> = [
        "DISPLAY_VALUE",
        "TITLE",
        "TITLE_AUTO",
        "MESH_LL",
        "MESH_WIDTH",
    ]
    .iter()
    .map(|name| format!("const {name} = {};", constant(html, name)))
    .collect();
    node(&format!(
        "{}\nconst state = {state};\n{}\nconsole.log(JSON.stringify({script}));",
        constants.join("\n"),
        js_with(html, roots)
    ))
}

#[test]
fn a_made_title_follows_the_slice_and_a_given_one_does_not() {
    let moved = "{basis: 'xz', sliceIdx: 3, units: 'mm'}";
    let html = page(options());
    assert_eq!(
        run(&html, &["titleText"], moved, "titleText()"),
        "Tally mean (XZ plane at y = 70.0000 mm)"
    );
    // The page opens with the title the Rust side made.
    let opened = "{basis: 'xy', sliceIdx: 2, units: 'cm'}";
    let made = run(&html, &["titleText"], opened, "titleText()");
    assert_eq!(made.to_string(), constant(&html, "TITLE"));

    let html = page(TallyPlotOptions {
        title: Some("Blanket".into()),
        ..options()
    });
    assert_eq!(run(&html, &["titleText"], moved, "titleText()"), "Blanket");
}

#[test]
fn a_relative_error_is_never_scaled() {
    for (value, scale) in [
        ("mean", 1e10),
        ("standard_deviation", 1e10),
        ("relative_error", 1.0),
    ] {
        let html = page(TallyPlotOptions {
            values: vec![value.into()],
            ..options()
        });
        let state = "{scalingFactor: 1e10}";
        let drawn = run(&html, &["displayScale"], state, "displayScale()");
        assert_eq!(drawn.as_f64(), Some(scale), "{value}");
    }
}

/// A sphere of radius 3 about the mesh centre, cell 7 of material 5.
fn sphere(has_bodies: bool) -> PlotGeometry {
    let surface = Arc::new(Surface {
        surface_id: None,
        kind: SurfaceKind::Sphere {
            x0: 4.0,
            y0: 4.0,
            z0: 4.0,
            radius: 3.0,
        },
        boundary: BoundaryType::Transmission,
        name: Some("shell".into()),
    });
    let csg = CsgGeometry {
        cells: vec![GeoCell {
            cell_id: 7,
            material_id: 5,
            name: Some("ball".into()),
            material_name: Some("steel".into()),
            region: Region {
                expr: RegionExpr::Halfspace(HalfspaceType::Below(surface)),
            },
        }],
    };
    let inside = |(x, y, z): (f64, f64, f64)| {
        let r2 = (x - 4.0).powi(2) + (y - 4.0).powi(2) + (z - 4.0).powi(2);
        if r2 < 9.0 {
            (7, 5)
        } else {
            (-1, -1)
        }
    };
    PlotGeometry::csg(&csg, has_bodies, Some(Box::new(inside)))
}

#[test]
fn a_geometry_brings_its_names_and_the_outline_of_the_first_slice() {
    use base64::Engine;
    let geometry = sphere(false);
    let html = |slice_coord, outline: Option<&str>| {
        let o = TallyPlotOptions {
            slice_coord: Some(slice_coord),
            outline: outline.map(str::to_string),
            ..options()
        };
        TallyPlot::new(&tally(), Some(&geometry), o)
            .unwrap()
            .html(Some(&geometry), None)
    };
    let first = html(4.0, Some("cell"));
    assert_eq!(constant(&first, "CELL_NAMES"), "{\"7\":\"ball\"}");
    assert_eq!(constant(&first, "MATERIAL_NAMES"), "{\"5\":\"steel\"}");
    assert!(constant(&first, "SURFACE_TABLE").contains("\"name\":\"shell\""));

    // The fraction of the 20 x 20 outline inside the sphere, from the plane
    // through the middle of the slice's bin.
    let filled = |html: &str| {
        let grid = constant(html, "PRESAMPLED_OUTLINE_B64").trim_matches('"');
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(grid)
            .unwrap();
        assert_eq!(bytes.len(), 20 * 20 * 2 * 4);
        let ids: Vec<i32> = bytes
            .chunks(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        ids.chunks(2).filter(|ids| ids == &[7, 5]).count() as f64 / 400.0
    };
    // Discs of radius sqrt(9 - 1) at z = 5 and none at z = 7, a cut that only
    // touches the sphere.
    let disc = std::f64::consts::PI * 8.0 / 64.0;
    assert!((filled(&first) - disc).abs() < 0.05, "{}", filled(&first));
    assert_eq!(filled(&html(6.5, Some("cell"))), 0.0);
    assert_eq!(constant(&html(4.0, None), "PRESAMPLED_OUTLINE_B64"), "null");
}

/// The browser has only a body's fingerprint, so it must keep the outline yamc
/// sampled instead of drawing the cells without the body.
#[test]
fn the_page_of_a_geometry_with_bodies_does_not_resample_the_outline() {
    for has_bodies in [false, true] {
        let geometry = sphere(has_bodies);
        let plot = TallyPlot::new(&tally(), Some(&geometry), options()).unwrap();
        let html = plot.html(Some(&geometry), None);
        let start = html.find("const RESAMPLE_NOTICE =").unwrap();
        let notice = &html[start..];
        let notice = &notice[..notice.find(": '';").unwrap() + ": '';".len()];
        let shown = node(&format!(
            "const HAS_BODIES = {}, UNSAMPLED_KINDS = [], GEOMETRY_KIND = 'csg', \
             PRESAMPLED_OUTLINE_B64 = 'x';\n{notice}\nconsole.log(JSON.stringify(RESAMPLE_NOTICE));",
            constant(&html, "HAS_BODIES")
        ));
        assert_eq!(shown.as_str().unwrap().contains("has bodies"), has_bodies);
    }
}

#[test]
fn a_large_page_is_warned_about() {
    let plot = |n: usize| {
        let mut tally = tally();
        let mesh = RegularRectangularMesh::new([0.0; 3], [1.0; 3], [n, n, 2]);
        tally.filters = vec![Filter::Mesh(MeshFilter::new(mesh))];
        let o = TallyPlotOptions {
            slices: SliceBins::All,
            ..options()
        };
        TallyPlot::new(&tally, None, o).unwrap().size_warning()
    };
    assert_eq!(plot(100), None);
    assert!(plot(1000).unwrap().starts_with("Embedding 2 slices"));
}
