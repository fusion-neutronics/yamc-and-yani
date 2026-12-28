//! The interactive mesh-tally viewer: a self-contained HTML page around
//! tally_viewer.js, made by `tally.plot()` and the page `model.to_html()`
//! writes.

use std::collections::BTreeMap;

use base64::Engine;

use yamc_geo::{Basis, Resolution, SliceGrid};

use crate::colors::parse_hex_color;
use crate::geometry::{js_literal, PlotGeometry};
use crate::viewer_html::{active, checked, hex, ContourParams, PresampledGrid, COMMON_JS};

/// The viewer's model-independent JavaScript, inlined after the constants
/// [`build_interactive_tally_html`] writes for the tally.
const TALLY_VIEWER_JS: &str = include_str!("tally_viewer.js");

/// The rectangular mesh of a tally.
pub struct MeshMeta {
    pub lower_left: [f64; 3],
    pub upper_right: [f64; 3],
    pub shape: [usize; 3],
    pub width: [f64; 3],
}

impl MeshMeta {
    /// Where the middle of `slice`, a bin along the normal of `basis`, is on
    /// that axis.
    pub fn slice_position(&self, basis: Basis, slice: usize) -> f64 {
        let [_, _, normal] = basis.axes();
        self.lower_left[normal] + self.width[normal] * (slice as f64 + 0.5)
    }

    /// The whole of `slice` in about `pixels` pixels, as the page first shows
    /// it.
    pub fn slice_view(
        &self,
        basis: Basis,
        slice: usize,
        pixels: usize,
    ) -> Result<SliceGrid, String> {
        let [h, v, normal] = basis.axes();
        let mut origin = [0, 1, 2].map(|k| 0.5 * (self.lower_left[k] + self.upper_right[k]));
        origin[normal] = self.slice_position(basis, slice);
        let width = [h, v].map(|k| self.upper_right[k] - self.lower_left[k]);
        SliceGrid::new(basis, origin, width, Resolution::Total(pixels))
    }
}

/// One value of the tally, such as its mean, over the slices a page holds.
pub struct ValueSlices {
    pub name: String,
    /// The bin of each slice along the normal of the plane, and its values.
    pub slices: Vec<(usize, Vec<f64>)>,
}

/// What a page first shows and how it is drawn.
pub struct InteractiveTallyParams {
    /// The plane the slices are parallel to.
    pub basis: Basis,
    /// Bin of the slice shown first.
    pub slice: usize,
    pub colorscale: String,
    pub log_scale: bool,
    pub outline: Option<String>,
    pub contour: ContourParams,
    pub axis_units: String,
    pub outline_pixels: usize,
    pub title: String,
    /// Whether `title` was made from the slice rather than given: the viewer then
    /// remakes it as the slice changes.
    pub title_auto: bool,
    pub colorbar_title: String,
    /// Whether `colorbar_title` was made from the tally rather than given:
    /// an auto label shows the scaling factor beside the unit, so a scaled
    /// plot never shows the unscaled unit alone.
    pub colorbar_auto: bool,
    pub scaling_factor: f64,
    pub font_size: usize,
    pub show_colorbar: bool,
}

/// The colour scales of the viewer, named as in tally_viewer.js `COLORSCALES`.
const COLORSCALES: [&str; 18] = [
    "Viridis",
    "Cividis",
    "Hot",
    "Jet",
    "Blues",
    "Reds",
    "Greens",
    "Greys",
    "YlGnBu",
    "YlOrRd",
    "Plasma",
    "Inferno",
    "Bluered",
    "RdBu",
    "Picnic",
    "Rainbow",
    "Portland",
    "Blackbody",
];

/// The slices as `{"basis:bin": data}`, the data base64 of little-endian doubles.
fn encode_slices(basis: Basis, value: &ValueSlices) -> BTreeMap<String, String> {
    value
        .slices
        .iter()
        .map(|(bin, data)| {
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            (
                format!("{}:{bin}", basis.name()),
                base64::engine::general_purpose::STANDARD.encode(bytes),
            )
        })
        .collect()
}

/// `text` to stand in an HTML attribute or element.
fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('"', "&quot;")
}

/// The interactive viewer of a mesh tally as an HTML page of its own.
///
/// The heatmap is of `shown`; the tooltip gives the values of `extra` beside
/// it. `outline` is `geometry` sampled over the slice shown first
/// ([`MeshMeta::slice_view`]), which the page shows until (or unless) the
/// browser can sample it.
pub fn build_interactive_tally_html(
    geometry: Option<&PlotGeometry>,
    mesh: &MeshMeta,
    shown: &ValueSlices,
    extra: &[ValueSlices],
    params: &InteractiveTallyParams,
    outline: Option<&PresampledGrid>,
) -> String {
    let basis = params.basis.name();
    let extra_slices: BTreeMap<&str, _> = extra
        .iter()
        .map(|value| (value.name.as_str(), encode_slices(params.basis, value)))
        .collect();
    let mut bins: Vec<usize> = shown.slices.iter().map(|(bin, _)| *bin).collect();
    bins.sort_unstable();
    let [nx, ny, nz] = mesh.shape;
    let slice_dims = BTreeMap::from([("xy", [nx, ny]), ("xz", [nx, nz]), ("yz", [ny, nz])]);
    let colorscale_options: String = COLORSCALES
        .iter()
        .map(|name| {
            let selected = if *name == params.colorscale {
                " selected"
            } else {
                ""
            };
            format!("    <option value=\"{name}\"{selected}>{name}</option>\n")
        })
        .collect();
    let [outline_r, outline_g, outline_b] = parse_hex_color(&params.contour.colors);
    let initial_outline = params.outline.as_deref().unwrap_or("none");

    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>YAMC Interactive Mesh Tally Viewer</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #1a1a2e; color: #e0e0e0; display: flex; height: 100vh; overflow: hidden; }}
#controls {{ width: 240px; padding: 12px; background: #16213e; overflow-y: auto; flex-shrink: 0; border-right: 1px solid #0f3460; }}
#controls h3 {{ color: #e94560; margin: 12px 0 6px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; }}
#controls h3:first-child {{ margin-top: 0; }}
#controls label {{ display: block; font-size: 12px; margin: 4px 0 2px 0; color: #aaa; }}
#controls input[type=number] {{ width: 100%; padding: 4px 6px; background: #0f3460; border: 1px solid #1a1a4e; color: #e0e0e0; border-radius: 3px; font-size: 12px; }}
#controls input[type=number]:focus {{ outline: none; border-color: #e94560; }}
#controls select {{ width: 100%; padding: 4px 6px; background: #0f3460; border: 1px solid #1a1a4e; color: #e0e0e0; border-radius: 3px; font-size: 12px; }}
#controls input[type=range] {{ width: 100%; }}
.btn-group {{ display: flex; gap: 2px; margin: 4px 0; }}
.btn-group button {{ flex: 1; padding: 5px 0; background: #0f3460; border: 1px solid #1a1a4e; color: #e0e0e0; cursor: pointer; font-size: 12px; border-radius: 3px; }}
.btn-group button.active {{ background: #e94560; border-color: #e94560; color: white; }}
.btn-group button:hover:not(.active) {{ background: #1a1a4e; }}
.btn-group button:disabled {{ opacity: 0.3; cursor: not-allowed; }}
#controls .radio-group {{ margin: 4px 0; }}
#controls .radio-group label {{ display: inline-flex; align-items: center; gap: 4px; margin-right: 8px; cursor: pointer; font-size: 12px; }}
#download-btn, #copy-btn, #reset-btn {{ width: 100%; padding: 6px; margin-top: 6px; background: #0f3460; border: 1px solid #1a1a4e; color: #e0e0e0; cursor: pointer; border-radius: 3px; font-size: 12px; }}
#download-btn:hover, #copy-btn:hover, #reset-btn:hover {{ background: #1a1a4e; }}
#main {{ flex: 1; display: flex; flex-direction: column; overflow: hidden; }}
#canvas-area {{ flex: 1; display: flex; position: relative; overflow: hidden; }}
#canvas-container {{ flex: 1; position: relative; overflow: hidden; background: #c0c0c0; }}
#plot-canvas {{ position: absolute; image-rendering: pixelated; cursor: crosshair; }}
#outline-overlay {{ position: absolute; pointer-events: none; cursor: crosshair; }}
#tooltip {{ position: fixed; pointer-events: none; background: rgba(22,33,62,0.95); border: 1px solid #e94560; border-radius: 4px; padding: 8px 12px; font-size: 14px; color: #e0e0e0; display: none; white-space: nowrap; z-index: 10000; }}
#axis-label-h {{ position: absolute; bottom: 0; font-size: 11px; color: #222; z-index: 10; pointer-events: none; }}
#axis-label-v {{ position: absolute; font-size: 11px; color: #222; z-index: 10; pointer-events: none; writing-mode: vertical-rl; transform: rotate(180deg); }}
.tick-h {{ position: absolute; font-size: 10px; color: #222; white-space: nowrap; transform: translateX(-50%); pointer-events: none; z-index: 10; }}
.tick-v {{ position: absolute; font-size: 10px; color: #222; white-space: nowrap; transform: translateY(-50%); text-align: right; pointer-events: none; z-index: 10; }}
#colorbar-container {{ width: 100px; background: #c0c0c0; position: relative; flex-shrink: 0; }}
#colorbar-canvas {{ position: absolute; left: 4px; }}
.cb-tick {{ position: absolute; font-size: 9px; color: #222; white-space: nowrap; pointer-events: none; left: 24px; transform: translateY(-50%); text-align: left; }}
#colorbar-label {{ position: absolute; font-size: 10px; color: #222; writing-mode: vertical-rl; transform: rotate(180deg); pointer-events: none; }}
#status {{ position: absolute; top: 8px; right: 88px; font-size: 11px; color: #666; z-index: 50; }}
#slice-info {{ font-size: 11px; color: #888; margin-top: 2px; }}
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

  <h3>Slice Position</h3>
  <input type="range" id="slice-slider" min="0" max="0" value="0" step="1">
  <div id="slice-info">Bin 0</div>

  <h3>Scale</h3>
  <div class="radio-group">
    <label><input type="radio" name="scale" value="log" {log_checked}> Log</label>
    <label><input type="radio" name="scale" value="linear" {linear_checked}> Linear</label>
  </div>

  <h3>Value Range</h3>
  <div style="display:flex;align-items:center;gap:4px;margin:4px 0;">
    <label style="font-size:12px;color:#aaa;margin:0;width:30px;">Min</label>
    <input type="number" id="vmin-input" step="any" placeholder="auto" style="flex:1;">
  </div>
  <div style="display:flex;align-items:center;gap:4px;margin:4px 0;">
    <label style="font-size:12px;color:#aaa;margin:0;width:30px;">Max</label>
    <input type="number" id="vmax-input" step="any" placeholder="auto" style="flex:1;">
  </div>

  <h3>Scaling Factor</h3>
  <input type="number" id="scaling-factor" value="{scaling_factor}" step="any">

  <h3>Colorscale</h3>
  <select id="colorscale-select">
{colorscale_options}  </select>
  <label>Levels</label>
  <select id="levels-select">
    <option value="0" selected>Continuous</option>
    <option value="2">2</option>
    <option value="3">3</option>
    <option value="4">4</option>
    <option value="5">5</option>
    <option value="6">6</option>
    <option value="8">8</option>
    <option value="10">10</option>
    <option value="12">12</option>
    <option value="15">15</option>
    <option value="20">20</option>
  </select>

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
  <label>Pixels</label>
  <input type="number" id="outline-pixels" value="{outline_pixels}" min="1000" max="4000000" step="10000">

  <h3>Units</h3>
  <div class="radio-group">
    <label><input type="radio" name="units" value="mm" {units_mm_checked}> mm</label>
    <label><input type="radio" name="units" value="cm" {units_cm_checked}> cm</label>
    <label><input type="radio" name="units" value="m" {units_m_checked}> m</label>
    <label><input type="radio" name="units" value="km" {units_km_checked}> km</label>
  </div>

  <h3>Font Size</h3>
  <input type="number" id="font-size" value="{font_size}" min="6" max="36" step="1">

  <h3>Colorbar Label</h3>
  <input type="text" id="colorbar-label-input" value="{colorbar_title_html}" style="width:100%;padding:4px 6px;background:#0f3460;border:1px solid #1a1a4e;color:#e0e0e0;border-radius:3px;font-size:12px;">

  <label style="display:flex;align-items:center;gap:6px;margin-top:8px;font-size:12px;color:#aaa;cursor:pointer;">
    <input type="checkbox" id="show-colorbar" {show_colorbar_checked}> Show Colorbar
  </label>

  <button id="reset-btn">Reset View</button>
  <button id="copy-btn">Copy Python Code</button>
  <button id="download-btn">Download PNG</button>
</div>

<div id="main">
  <div id="canvas-area">
    <div id="canvas-container">
      <canvas id="plot-canvas"></canvas>
      <canvas id="outline-overlay"></canvas>
      <div id="tooltip"></div>
      <div id="tick-container-h"></div>
      <div id="tick-container-v"></div>
      <div id="axis-label-h"></div>
      <div id="axis-label-v"></div>
      <div id="status"></div>
    </div>
    <div id="colorbar-container">
      <canvas id="colorbar-canvas" width="16" height="256"></canvas>
      <div id="colorbar-ticks"></div>
      <div id="colorbar-label">{colorbar_title_html}</div>
    </div>
  </div>
</div>

<script id="common-js">
{common_js}</script>
<script>
// ---- Embedded data ----
{geometry_section}
{presampled_section}

const MESH_LL = {mesh_ll};
const MESH_UR = {mesh_ur};
const MESH_DIM = {mesh_dim};
const MESH_WIDTH = {mesh_width};

const SLICES = {slices_json};
const EXTRA_SLICES = {extra_slices_json};
const DISPLAY_VALUE = {display_value};
const SLICE_INDICES = {slice_indices_json};
const SLICE_DIMS = {slice_dims_json};
const OUTLINE_PIXELS = {outline_pixels};
const INITIAL_SLICE_BIN = {initial_slice_index};
const NATIVE_BASIS = "{basis}";
const INITIAL_SCALING_FACTOR = {scaling_factor};
const INITIAL_FONT_SIZE = {font_size};

const COLORSCALES = {{
  'Viridis': [[0,[68,1,84]],[0.06,[72,24,106]],[0.12,[71,45,123]],[0.18,[66,64,134]],[0.24,[59,82,139]],[0.3,[51,99,141]],[0.36,[44,114,142]],[0.42,[38,130,142]],[0.48,[33,145,140]],[0.54,[31,160,136]],[0.6,[40,174,128]],[0.66,[63,188,115]],[0.72,[94,201,98]],[0.78,[132,212,75]],[0.84,[173,220,48]],[0.9,[216,226,25]],[1,[253,231,37]]],
  'Cividis': [[0,[0,32,76]],[0.25,[66,76,108]],[0.5,[124,123,120]],[0.75,[188,175,111]],[1,[253,234,69]]],
  'Hot': [[0,[0,0,0]],[0.33,[230,0,0]],[0.66,[255,210,0]],[1,[255,255,255]]],
  'Jet': [[0,[0,0,131]],[0.125,[0,0,255]],[0.25,[0,130,255]],[0.375,[0,255,255]],[0.5,[130,255,130]],[0.625,[255,255,0]],[0.75,[255,130,0]],[0.875,[255,0,0]],[1,[128,0,0]]],
  'Blues': [[0,[247,251,255]],[0.25,[186,214,235]],[0.5,[107,174,214]],[0.75,[33,113,181]],[1,[8,48,107]]],
  'Reds': [[0,[255,245,240]],[0.25,[252,174,145]],[0.5,[251,106,74]],[0.75,[203,24,29]],[1,[103,0,13]]],
  'Greens': [[0,[247,252,245]],[0.25,[186,228,179]],[0.5,[116,196,118]],[0.75,[35,139,69]],[1,[0,68,27]]],
  'Greys': [[0,[255,255,255]],[0.5,[150,150,150]],[1,[0,0,0]]],
  'YlGnBu': [[0,[255,255,217]],[0.25,[161,218,180]],[0.5,[65,182,196]],[0.75,[34,94,168]],[1,[8,29,88]]],
  'YlOrRd': [[0,[255,255,178]],[0.25,[254,204,92]],[0.5,[253,141,60]],[0.75,[227,26,28]],[1,[128,0,38]]],
  'Plasma': [[0,[13,8,135]],[0.13,[75,3,161]],[0.25,[126,3,168]],[0.38,[168,34,150]],[0.5,[203,70,121]],[0.63,[229,107,93]],[0.75,[248,148,65]],[0.88,[253,195,40]],[1,[240,249,33]]],
  'Inferno': [[0,[0,0,4]],[0.13,[20,11,53]],[0.25,[58,12,96]],[0.38,[99,25,108]],[0.5,[140,41,99]],[0.63,[184,55,78]],[0.75,[221,81,58]],[0.88,[243,137,36]],[1,[252,255,164]]],
  'Bluered': [[0,[0,0,255]],[0.5,[220,220,220]],[1,[255,0,0]]],
  'RdBu': [[0,[103,0,31]],[0.25,[214,96,77]],[0.5,[247,247,247]],[0.75,[67,147,195]],[1,[5,48,97]]],
  'Picnic': [[0,[0,0,255]],[0.25,[51,153,255]],[0.5,[255,255,255]],[0.75,[255,102,102]],[1,[255,0,0]]],
  'Rainbow': [[0,[150,0,90]],[0.14,[0,0,200]],[0.28,[0,25,255]],[0.42,[0,152,255]],[0.56,[44,255,150]],[0.7,[151,255,0]],[0.84,[255,234,0]],[1,[255,0,0]]],
  'Portland': [[0,[12,51,131]],[0.25,[10,136,186]],[0.5,[242,211,56]],[0.75,[242,143,56]],[1,[217,30,30]]],
  'Blackbody': [[0,[0,0,0]],[0.2,[230,0,0]],[0.4,[255,210,0]],[0.7,[255,255,255]],[1,[160,200,255]]]
}};

const TITLE = {title};
const TITLE_AUTO = {title_auto};

// ---- State ----
let state = {{
  basis: "{basis}",
  sliceIdx: 0, // index into SLICE_INDICES[basis] array
  logScale: {log_scale},
  colorscale: {colorscale},
  outline: "{initial_outline}",
  outlineColor: [{outline_r},{outline_g},{outline_b}],
  outlineWidth: {outline_thickness_value},
  outlinePixels: OUTLINE_PIXELS,
  scalingFactor: INITIAL_SCALING_FACTOR,
  fontSize: INITIAL_FONT_SIZE,
  colorbarLabel: {colorbar_title},
  colorbarAuto: {colorbar_auto},
  showColorbar: {show_colorbar},
  levels: 0,
  vmin: null,
  vmax: null,
  units: "{axis_units}",
  // View (zoom/pan) -- in cm world coords
  originH: 0, originV: 0,
  widthH: 0, widthV: 0,
  // Data range for colorbar
  dataMin: 0, dataMax: 1,
  // Current frame data (for tooltip lookup)
  currentSliceData: null,
  currentSliceMask: null,
}};

{tally_viewer_js_body}
init();
</script>
</body>
</html>"##,
        basis_xy_active = active(basis == "xy"),
        basis_xz_active = active(basis == "xz"),
        basis_yz_active = active(basis == "yz"),
        log_checked = checked(params.log_scale),
        linear_checked = checked(!params.log_scale),
        outline_none_checked = checked(initial_outline == "none"),
        outline_mat_checked = checked(initial_outline == "material"),
        outline_cell_checked = checked(initial_outline == "cell"),
        outline_color_value = hex(&params.contour.colors),
        outline_thickness_value = params.contour.linewidths.max(1),
        outline_pixels = params.outline_pixels,
        axis_units = params.axis_units,
        units_mm_checked = checked(params.axis_units == "mm"),
        units_cm_checked = checked(params.axis_units == "cm"),
        units_m_checked = checked(params.axis_units == "m"),
        units_km_checked = checked(params.axis_units == "km"),
        show_colorbar_checked = checked(params.show_colorbar),
        colorbar_title_html = escape_html(&params.colorbar_title),
        common_js = COMMON_JS,
        geometry_section = PlotGeometry::script(geometry),
        presampled_section = PresampledGrid::script(outline, "PRESAMPLED_OUTLINE"),
        mesh_ll = js_literal(&mesh.lower_left),
        mesh_ur = js_literal(&mesh.upper_right),
        mesh_dim = js_literal(&mesh.shape),
        mesh_width = js_literal(&mesh.width),
        slices_json = js_literal(&encode_slices(params.basis, shown)),
        extra_slices_json = js_literal(&extra_slices),
        slice_indices_json = js_literal(&BTreeMap::from([(basis, bins)])),
        slice_dims_json = js_literal(&slice_dims),
        initial_slice_index = params.slice,
        display_value = js_literal(&shown.name),
        title = js_literal(&params.title),
        title_auto = params.title_auto,
        colorbar_title = js_literal(&params.colorbar_title),
        colorbar_auto = params.colorbar_auto,
        colorscale = js_literal(&params.colorscale),
        log_scale = params.log_scale,
        scaling_factor = params.scaling_factor,
        font_size = params.font_size,
        show_colorbar = params.show_colorbar,
        tally_viewer_js_body = TALLY_VIEWER_JS,
    )
}
