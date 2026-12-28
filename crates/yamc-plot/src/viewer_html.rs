//! The interactive geometry viewer: a self-contained HTML page around viewer.js.
//!
//! Python's `geometry.plot()` and `model.plot()` make it, and so does the page
//! `model.to_html()` writes, through `yamc::wasm::WasmSimulation`.

use std::collections::HashMap;

use yamc_geo::SliceGrid;

use crate::colors::{parse_hex_color, DISCRETE_COLORS, VOID_COLOR};
use crate::geometry::{js_literal, PlotGeometry};

/// The initial view of a page and how it is drawn, which the PNG shares.
pub struct InteractiveViewParams {
    pub view: SliceGrid,
    /// `"cell"` or `"material"`.
    pub color_by: String,
    /// `"cell"`, `"material"` or none.
    pub outline: Option<String>,
    pub axis_units: String,
    /// Full 3D bounding box widths [wx, wy, wz] in cm.
    pub bbox_widths: [f64; 3],
    /// Colours given for cell or material ids, over the automatic ones.
    pub colors: HashMap<i32, String>,
    pub contour: ContourParams,
    pub source: SourceParams,
}

/// JavaScript both viewers and their workers run, from a script element of its
/// own ahead of the viewer's: see common.js.
pub(crate) const COMMON_JS: &str = include_str!("common.js");

/// The viewer's model-independent JavaScript, inlined after the constants
/// [`build_interactive_html`] writes for the model.
const VIEWER_JS: &str = include_str!("viewer.js");

/// A sampled slice, its rows from the top.
pub struct PresampledGrid {
    /// The cell and material id at each pixel, -1 for none.
    pub(crate) ids: Vec<[i32; 2]>,
    /// Horizontal and vertical pixel counts.
    pub(crate) pixels: [usize; 2],
}

impl PresampledGrid {
    /// Sample the cell and material ids `ids_at` gives over `view`.
    pub fn sample(view: &SliceGrid, ids_at: impl Fn((f64, f64, f64)) -> [i32; 2] + Sync) -> Self {
        let from_bottom = view.sample(ids_at);
        PresampledGrid {
            ids: from_bottom
                .rchunks_exact(view.pixels[0])
                .flatten()
                .copied()
                .collect(),
            pixels: view.pixels,
        }
    }

    /// `grid` as the JavaScript constants `{name}_B64` (little-endian 32-bit
    /// integers), `{name}_PH` and `{name}_PV`, null and zeros if there is none.
    pub(crate) fn script(grid: Option<&Self>, name: &str) -> String {
        use base64::Engine;
        let (b64, [ph, pv]) = match grid {
            Some(grid) => {
                let bytes: Vec<u8> = grid
                    .ids
                    .iter()
                    .flatten()
                    .flat_map(|id| id.to_le_bytes())
                    .collect();
                let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                (format!("\"{b64}\""), grid.pixels)
            }
            None => ("null".to_string(), [0, 0]),
        };
        format!("const {name}_B64 = {b64};\nconst {name}_PH = {ph};\nconst {name}_PV = {pv};")
    }
}

/// How the outline is drawn.
pub struct ContourParams {
    /// A hex or CSS colour.
    pub colors: String,
    /// In pixels.
    pub linewidths: usize,
}

impl Default for ContourParams {
    fn default() -> Self {
        Self {
            colors: "#000000".to_string(),
            linewidths: 1,
        }
    }
}

/// The source points shown over a slice.
pub struct SourceParams {
    /// How many to show; none are if `None`.
    pub n_samples: Option<usize>,
    /// How far from the slice plane a point may be to be shown, in cm.
    pub plane_tolerance: f64,
    /// A hex or CSS colour.
    pub color: String,
    /// Radius in pixels.
    pub size: usize,
}

impl Default for SourceParams {
    fn default() -> Self {
        Self {
            n_samples: None,
            plane_tolerance: 1.0,
            color: "#ff0000".to_string(),
            size: 3,
        }
    }
}

/// Inlined in the HTML; mirrors the Rust samplers in `distribution_spatial`,
/// `distribution_energy`, and `source.rs` so users can change the `n_samples`
/// input box and get more points without re-running Python. Drift risk:
/// adding a new spatial distribution (e.g. `BoxSource`) or energy
/// distribution (e.g. `Muir`) in Rust requires a matching JS branch here.
const SOURCE_SAMPLER_JS: &str = include_str!("source_sampler.js");

/// `checked` if `on`, the attribute of a radio button or checkbox.
pub(crate) fn checked(on: bool) -> &'static str {
    if on {
        "checked"
    } else {
        ""
    }
}

/// `class="active"` if `on`, that of the slice plane button in use.
pub(crate) fn active(on: bool) -> &'static str {
    if on {
        r#"class="active""#
    } else {
        ""
    }
}

/// `color` as "#rrggbb", the one form a colour input takes.
pub(crate) fn hex(color: &str) -> String {
    let [r, g, b] = parse_hex_color(color);
    format!("#{r:02x}{g:02x}{b:02x}")
}

/// The interactive viewer of `geometry` as an HTML page of its own.
///
/// `rendered` is `params.view` sampled in Rust; the page carries it where the
/// browser cannot draw that view itself. `sources` is what the browser samples
/// source points from: `{"sources": [{strength, spatial, energy}, ...]}`.
pub fn build_interactive_html(
    geometry: &PlotGeometry,
    params: &InteractiveViewParams,
    sources: Option<&serde_json::Value>,
    rendered: &PresampledGrid,
) -> String {
    let view = &params.view;
    let basis = view.basis.name();
    let outline = params.outline.as_deref().unwrap_or("none");
    let show_source = params.source.n_samples.is_some();
    let [outline_color_r, outline_color_g, outline_color_b] =
        parse_hex_color(&params.contour.colors);
    // An unbounded geometry has no widths to scale by; the view's will do.
    let view_width = view.width[0].max(view.width[1]);
    let [bbox_wx, bbox_wy, bbox_wz] =
        params
            .bbox_widths
            .map(|w| if w.is_finite() { w } else { view_width });

    // Build the HTML
    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>YAMC Interactive Geometry Viewer</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #1a1a2e; color: #e0e0e0; display: flex; height: 100vh; overflow: hidden; }}
#controls {{ width: 240px; padding: 12px; background: #16213e; overflow-y: auto; flex-shrink: 0; border-right: 1px solid #0f3460; }}
#controls h3 {{ color: #e94560; margin: 12px 0 6px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; }}
#controls h3:first-child {{ margin-top: 0; }}
#controls label {{ display: block; font-size: 12px; margin: 4px 0 2px 0; color: #aaa; }}
#controls input[type=number] {{ width: 100%; padding: 4px 6px; background: #0f3460; border: 1px solid #1a1a4e; color: #e0e0e0; border-radius: 3px; font-size: 12px; }}
#controls input[type=number]:focus {{ outline: none; border-color: #e94560; }}
.btn-group {{ display: flex; gap: 2px; margin: 4px 0; }}
.btn-group button {{ flex: 1; padding: 5px 0; background: #0f3460; border: 1px solid #1a1a4e; color: #e0e0e0; cursor: pointer; font-size: 12px; border-radius: 3px; }}
.btn-group button.active {{ background: #e94560; border-color: #e94560; color: white; }}
.btn-group button:hover:not(.active) {{ background: #1a1a4e; }}
#controls .radio-group {{ margin: 4px 0; }}
#controls .radio-group label {{ display: inline-flex; align-items: center; gap: 4px; margin-right: 8px; cursor: pointer; font-size: 12px; }}
#apply-btn {{ width: 100%; padding: 8px; margin-top: 12px; background: #6b2232; border: none; color: #aaa; cursor: default; border-radius: 3px; font-size: 13px; font-weight: bold; transition: background 0.2s, color 0.2s; }}
#apply-btn.dirty {{ background: #e94560; color: white; cursor: pointer; }}
#apply-btn.dirty:hover {{ background: #c73650; }}
#reset-btn {{ width: 100%; padding: 6px; margin-top: 6px; background: #0f3460; border: 1px solid #1a1a4e; color: #e0e0e0; cursor: pointer; border-radius: 3px; font-size: 12px; }}
#reset-btn:hover {{ background: #1a1a4e; }}
#copy-btn {{ width: 100%; padding: 6px; margin-top: 6px; background: #0f3460; border: 1px solid #1a1a4e; color: #e0e0e0; cursor: pointer; border-radius: 3px; font-size: 12px; }}
#copy-btn:hover {{ background: #1a1a4e; }}
#download-btn {{ width: 100%; padding: 6px; margin-top: 6px; background: #0f3460; border: 1px solid #1a1a4e; color: #e0e0e0; cursor: pointer; border-radius: 3px; font-size: 12px; }}
#download-btn:hover {{ background: #1a1a4e; }}
#main {{ flex: 1; display: flex; flex-direction: column; overflow: hidden; }}
#canvas-container {{ flex: 1; position: relative; overflow: hidden; background: #c0c0c0; }}
#plot-canvas {{ position: absolute; image-rendering: pixelated; cursor: crosshair; }}
#tooltip {{ position: fixed; pointer-events: none; background: rgba(22,33,62,0.95); border: 1px solid #e94560; border-radius: 4px; padding: 8px 12px; font-size: 14px; color: #e0e0e0; display: none; white-space: nowrap; z-index: 10000; }}
#axis-label-h {{ position: absolute; bottom: 0; font-size: 11px; color: #222; z-index: 10; pointer-events: none; }}
#axis-label-v {{ position: absolute; font-size: 11px; color: #222; z-index: 10; pointer-events: none; writing-mode: vertical-rl; transform: rotate(180deg); }}
.tick-h {{ position: absolute; font-size: 10px; color: #222; white-space: nowrap; transform: translateX(-50%); pointer-events: none; z-index: 10; }}
.tick-v {{ position: absolute; font-size: 10px; color: #222; white-space: nowrap; transform: translateY(-50%); text-align: right; pointer-events: none; z-index: 10; }}
#legend {{ padding: 8px 12px; background: #16213e; border-top: 1px solid #0f3460; display: flex; flex-wrap: wrap; gap: 8px; max-height: 80px; overflow-y: auto; }}
.legend-item {{ display: flex; align-items: center; gap: 4px; font-size: 11px; }}
.legend-swatch {{ width: 12px; height: 12px; border-radius: 2px; border: 1px solid #444; }}
#status {{ position: absolute; top: 8px; right: 8px; font-size: 11px; color: #666; z-index: 50; }}
</style>
</head>
<body>

<div id="controls">
  <h3>Slice Plane</h3>
  <div class="btn-group" id="basis-btns">
    <button data-val="xy" {basis_xy_active}>XY</button>
    <button data-val="xz" {basis_xz_active}>XZ</button>
    <button data-val="yz" {basis_yz_active}>YZ</button>
  </div>

  <h3>Origin</h3>
  <label>X <input type="number" id="origin-x" step="any" value="{origin_x}"></label>
  <label>Y <input type="number" id="origin-y" step="any" value="{origin_y}"></label>
  <label>Z <input type="number" id="origin-z" step="any" value="{origin_z}"></label>

  <h3>Width</h3>
  <label>Horizontal <input type="number" id="width-h" step="any" value="{width_h}" min="0.001"></label>
  <label>Vertical <input type="number" id="width-v" step="any" value="{width_v}" min="0.001"></label>

  <h3>Pixels</h3>
  <label>Total <input type="number" id="total-pixels" value="{total_pixels}" min="100" max="4000000" step="1000"></label>
  <div id="pixel-dims" style="font-size:11px;color:#666;margin-top:2px;"></div>

  <h3>Color By</h3>
  <div class="radio-group">
    <label><input type="radio" name="color-by" value="material" {color_by_mat_checked}> Material</label>
    <label><input type="radio" name="color-by" value="cell" {color_by_cell_checked}> Cell</label>
  </div>

  <h3>Outline</h3>
  <div class="radio-group">
    <label><input type="radio" name="outline" value="none" {outline_none_checked}> None</label>
    <label><input type="radio" name="outline" value="material" {outline_mat_checked}> Material</label>
    <label><input type="radio" name="outline" value="cell" {outline_cell_checked}> Cell</label>
  </div>
  <div style="display:flex;align-items:center;gap:8px;margin:6px 0;">
    <label style="font-size:12px;color:#aaa;margin:0;">Color</label>
    <input type="color" id="outline-color" value="{outline_color_value}" style="width:28px;height:22px;padding:0;border:1px solid #1a1a4e;background:#0f3460;cursor:pointer;border-radius:3px;">
    <label style="font-size:12px;color:#aaa;margin:0;">Thickness</label>
    <input type="number" id="outline-width" value="{outline_thickness_value}" min="1" max="5" step="1" style="width:44px;">
  </div>

  <h3>Units</h3>
  <div class="radio-group">
    <label><input type="radio" name="units" value="mm" {units_mm_checked}> mm</label>
    <label><input type="radio" name="units" value="cm" {units_cm_checked}> cm</label>
    <label><input type="radio" name="units" value="m" {units_m_checked}> m</label>
    <label><input type="radio" name="units" value="km" {units_km_checked}> km</label>
  </div>

  <div id="source-section" style="display:{source_section_display};">
    <h3>Source</h3>
    <div class="radio-group">
      <label><input type="checkbox" id="source-show" {source_show_checked}> Show source points</label>
    </div>
    <div id="source-options" style="display:{source_options_display};margin-top:6px;">
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;">
        <label style="font-size:12px;color:#aaa;margin:0;">Color</label>
        <input type="color" id="source-color" value="{source_color_value}" style="width:28px;height:22px;padding:0;border:1px solid #1a1a4e;background:#0f3460;cursor:pointer;border-radius:3px;">
        <label style="font-size:12px;color:#aaa;margin:0;">Size</label>
        <input type="number" id="source-size" value="{source_size_value}" min="1" max="20" step="1" style="width:44px;">
      </div>
      <label style="font-size:12px;color:#aaa;">n_samples <input type="number" id="source-samples" value="{n_samples_value}" min="1" step="1" style="width:90px;margin-left:4px;"></label>
      <label style="font-size:12px;color:#aaa;display:block;margin-top:4px;">plane_tolerance (cm) <input type="number" id="source-tolerance" value="{plane_tolerance_value}" min="0.01" step="0.1" style="width:60px;margin-left:4px;"></label>
    </div>
  </div>

  <button id="apply-btn">Apply Changes</button>
  <button id="reset-btn">Reset View</button>
  <button id="copy-btn">Copy Python Code</button>
  <button id="download-btn">Download PNG</button>
</div>

<div id="main">
  <div id="canvas-container">
    <canvas id="plot-canvas"></canvas>
    <div id="tooltip"></div>
    <div id="tick-container-h"></div>
    <div id="tick-container-v"></div>
    <div id="axis-label-h"></div>
    <div id="axis-label-v"></div>
    <div id="status">Loading WASM...</div>
  </div>
  <div id="legend"></div>
</div>

<script id="common-js">
{common_js}</script>
<script>
// Embedded data. HAS_BODIES: bodies placed in cells, which the browser sampler
// cannot resolve, so the pre-rendered grid is the only correct view and
// re-sampling is refused rather than silently drawing the cells without them.
{geometry_section}
{presampled_section}
const CUSTOM_COLORS = {color_map_json};
const DISCRETE_COLORS = {discrete_colors_json};
const VOID_COLOR = "{void_color}";
// Source distribution: JS samples from this on page load and on every
// change of the "n_samples" input box. Shape: null (no source) or
// {{sources: [{{strength, spatial, energy}}, ...]}}.
const SOURCE_DIST = {source_dist_literal};
{source_sampler_source}
let sourcePoints = null;
let sourcePointsN = 0;
function ensureSourceSamples(n) {{
  if (!SOURCE_DIST) return;
  n = Math.max(1, Math.floor(n));
  if (sourcePoints && sourcePointsN === n) return;
  sourcePoints = sampleSourcePoints(SOURCE_DIST, n);
  sourcePointsN = n;
}}
const BBOX_WIDTHS = [{bbox_wx}, {bbox_wy}, {bbox_wz}];

const INITIAL = {{
  basis: "{basis}",
  originX: {origin_x}, originY: {origin_y}, originZ: {origin_z},
  widthH: {width_h}, widthV: {width_v},
  totalPixels: {total_pixels},
  colorBy: "{color_by}",
  outline: "{outline}",
  outlineColor: [{outline_color_r}, {outline_color_g}, {outline_color_b}],
  outlineWidth: {outline_thickness_value},
  units: "{axis_units}"
}};

{viewer_js_body}

init();
</script>
</body>
</html>"##,
        basis_xy_active = active(basis == "xy"),
        basis_xz_active = active(basis == "xz"),
        basis_yz_active = active(basis == "yz"),
        origin_x = view.origin[0],
        origin_y = view.origin[1],
        origin_z = view.origin[2],
        width_h = view.width[0],
        width_v = view.width[1],
        total_pixels = view.pixels[0] * view.pixels[1],
        color_by = params.color_by,
        color_by_mat_checked = checked(params.color_by == "material"),
        color_by_cell_checked = checked(params.color_by == "cell"),
        outline_none_checked = checked(outline == "none"),
        outline_mat_checked = checked(outline == "material"),
        outline_cell_checked = checked(outline == "cell"),
        outline_color_value = hex(&params.contour.colors),
        outline_thickness_value = params.contour.linewidths.max(1),
        axis_units = params.axis_units,
        units_mm_checked = checked(params.axis_units == "mm"),
        units_cm_checked = checked(params.axis_units == "cm"),
        units_m_checked = checked(params.axis_units == "m"),
        units_km_checked = checked(params.axis_units == "km"),
        source_section_display = if sources.is_some() { "block" } else { "none" },
        source_options_display = if show_source { "block" } else { "none" },
        source_show_checked = checked(show_source),
        source_color_value = hex(&params.source.color),
        source_size_value = params.source.size,
        n_samples_value = params.source.n_samples.unwrap_or(1000),
        plane_tolerance_value = params.source.plane_tolerance,
        common_js = COMMON_JS,
        geometry_section = PlotGeometry::script(Some(geometry)),
        presampled_section = PresampledGrid::script(geometry.embedded(rendered), "PRESAMPLED"),
        color_map_json = js_literal(&params.colors),
        discrete_colors_json = js_literal(DISCRETE_COLORS),
        void_color = VOID_COLOR,
        source_dist_literal = js_literal(&sources),
        source_sampler_source = SOURCE_SAMPLER_JS,
        viewer_js_body = VIEWER_JS,
    )
}
