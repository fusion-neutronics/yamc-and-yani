//! What the other tests share: pages of a geometry and of a tally, and running
//! their JavaScript.
//!
//! The JS runs under Node. Without `node` on PATH these tests fail rather than
//! skip: every CI runner that runs them ships Node, and a skip would pass
//! having checked nothing.

use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};

use yamc_geo::cell::GeoCell;
use yamc_geo::geometry::CsgGeometry;
use yamc_geo::region::{Region, RegionExpr};
use yamc_geo::{Basis, Resolution, SliceGrid};
use yamc_plot::{
    build_interactive_html, build_interactive_tally_html, ContourParams, InteractiveTallyParams,
    InteractiveViewParams, MeshMeta, PlotGeometry, PresampledGrid, SourceParams, ValueSlices,
};

/// The JavaScript every page and its workers sample a CSG geometry with.
pub const COMMON_JS: &str = include_str!("../src/common.js");

/// Cells 1, 2, ... of the regions `exprs`, all void.
pub fn geometry(exprs: Vec<RegionExpr>) -> CsgGeometry {
    CsgGeometry {
        cells: exprs
            .into_iter()
            .zip(1..)
            .map(|(expr, cell_id)| GeoCell {
                cell_id,
                material_id: -1,
                name: None,
                material_name: None,
                region: Region { expr },
            })
            .collect(),
    }
}

pub fn view_params() -> InteractiveViewParams {
    InteractiveViewParams {
        view: SliceGrid::new(Basis::Xy, [0.0; 3], [10.0; 2], Resolution::Each([4, 4])).unwrap(),
        color_by: "cell".into(),
        outline: None,
        axis_units: "cm".into(),
        bbox_widths: [10.0; 3],
        colors: HashMap::new(),
        contour: ContourParams::default(),
        source: SourceParams::default(),
    }
}

/// The page of `geometry`, its image rendered as if nothing were there.
pub fn geometry_page(geometry: &PlotGeometry) -> String {
    let params = view_params();
    let rendered = PresampledGrid::sample(&params.view, |_| [-1; 2]);
    build_interactive_html(geometry, &params, None, &rendered)
}

pub fn tally_params() -> InteractiveTallyParams {
    InteractiveTallyParams {
        basis: Basis::Xy,
        slice: 0,
        colorscale: "Viridis".into(),
        log_scale: true,
        outline: Some("cell".into()),
        contour: ContourParams::default(),
        axis_units: "cm".into(),
        outline_pixels: 40_000,
        title: "test".into(),
        title_auto: false,
        colorbar_title: "flux".into(),
        colorbar_auto: false,
        scaling_factor: 1.0,
        font_size: 18,
        show_colorbar: true,
    }
}

/// The page of a tally of nothing on a 2 x 2 x 2 mesh.
pub fn tally_page(geometry: Option<&PlotGeometry>, params: &InteractiveTallyParams) -> String {
    let mesh = MeshMeta {
        lower_left: [-10.0; 3],
        upper_right: [10.0; 3],
        shape: [2; 3],
        width: [10.0; 3],
    };
    let mean = ValueSlices {
        name: "mean".into(),
        slices: vec![(0, vec![0.0; 4])],
    };
    build_interactive_tally_html(geometry, &mesh, &mean, &[], params, None)
}

/// The value of `const name = ...;` in `html`, which must be JSON.
pub fn js_const(html: &str, name: &str) -> serde_json::Value {
    let (_, rest) = html
        .split_once(&format!("const {name} = "))
        .unwrap_or_else(|| panic!("no {name}"));
    let line = rest.lines().next().unwrap();
    serde_json::from_str(line.trim_end_matches(';')).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// What `node` prints for `script`, with the extra arguments `args`.
pub fn node(args: &[&str], script: &str) -> Vec<u8> {
    let mut child = Command::new("node")
        .args(args)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| {
            panic!(
                "could not run `node` ({e}). These tests run the browser views' JavaScript \
                 under Node.js: install it (https://nodejs.org) and put `node` on PATH."
            )
        });
    child
        .stdin
        .take()
        .unwrap()
        .write_all(script.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "node failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}
