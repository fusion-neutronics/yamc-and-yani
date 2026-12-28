//! A slice plot as a static PNG: the pixels, their outline and source points,
//! with axes and a legend around them.

use std::collections::{BTreeSet, HashMap};

use yamc_geo::SliceGrid;

use crate::colors::{id_color, parse_hex_color};
use crate::geometry::{Names, PlotGeometry};
use crate::viewer_html::{InteractiveViewParams, PresampledGrid, SourceParams};

/// The plot of `grid`, sampled over `params.view`, as RGBA pixels with their
/// width and height. `source_points` are the positions to mark.
///
/// `font_scale` is an integer multiplier on the 5x7 bitmap glyphs (1 = tiny,
/// 2 = normal, 3 = large).
pub fn render_png(
    geometry: &PlotGeometry,
    params: &InteractiveViewParams,
    grid: &PresampledGrid,
    source_points: &[[f64; 3]],
    font_scale: usize,
) -> Result<(Vec<u8>, u32, u32), String> {
    let mut rgba = grid_rgba(params, grid);
    draw_source_points(&mut rgba, &params.view, &params.source, source_points);
    let names = if params.color_by == "cell" {
        &geometry.cell_names
    } else {
        &geometry.material_names
    };
    let legend = legend_entries(grid, &params.color_by, &params.colors, names);
    with_axes(&rgba, &params.view, &params.axis_units, font_scale, &legend)
}

/// The legend for a slice: one `(colour, label)` per cell or material the
/// slice shows, in id order. Labels follow the interactive viewer's: the
/// name from `names` (keyed by the ids `color_by` colours by), else
/// `"Cell 3"` or `"Material 3"`, and `"Void"` for material id -1.
fn legend_entries(
    grid: &PresampledGrid,
    color_by: &str,
    colors: &HashMap<i32, String>,
    names: &Names,
) -> Vec<([u8; 3], String)> {
    let by_cell = color_by == "cell";
    let ids: BTreeSet<i32> = grid
        .ids
        .iter()
        .filter(|[cell, _]| *cell != -1)
        .map(|&[cell, material]| if by_cell { cell } else { material })
        .collect();
    ids.into_iter()
        .map(|id| {
            let label = match names.get(&id) {
                _ if !by_cell && id == -1 => "Void".to_string(),
                Some(name) => name.clone(),
                None if by_cell => format!("Cell {id}"),
                None => format!("Material {id}"),
            };
            (id_color(id, color_by, colors), label)
        })
        .collect()
}

/// The pixels of a slice, coloured and outlined as viewer.js `renderGrid` does.
/// Those outside the geometry are transparent.
fn grid_rgba(params: &InteractiveViewParams, grid: &PresampledGrid) -> Vec<u8> {
    let by = usize::from(params.color_by != "cell");
    let mut colors: HashMap<i32, [u8; 3]> = HashMap::new();
    let mut rgba = vec![0; grid.ids.len() * 4];
    let pixels = rgba.as_chunks_mut::<4>().0;
    for (pixel, ids) in pixels.iter_mut().zip(&grid.ids) {
        if ids[0] != -1 {
            let [r, g, b] = *colors
                .entry(ids[by])
                .or_insert_with(|| id_color(ids[by], &params.color_by, &params.colors));
            *pixel = [r, g, b, 255];
        }
    }
    if let Some(mode) = &params.outline {
        let [r, g, b] = parse_hex_color(&params.contour.colors);
        let mask = outline_mask(grid, mode, params.contour.linewidths.max(1));
        for (pixel, edge) in pixels.iter_mut().zip(mask) {
            if edge {
                *pixel = [r, g, b, 255];
            }
        }
    }
    rgba
}

/// The outline of a slice: a flag for each pixel in a cell and within `width`
/// pixels, along a row or column, of one with another cell (`mode` "cell") or
/// material id. As common.js `outlineMask`.
fn outline_mask(grid: &PresampledGrid, mode: &str, width: usize) -> Vec<bool> {
    let [ph, pv] = grid.pixels;
    let which = usize::from(mode != "cell");
    let id = |row: usize, col: usize| grid.ids[row * ph + col][which];
    (0..ph * pv)
        .map(|k| {
            let (i, j) = (k / ph, k % ph);
            let own = id(i, j);
            grid.ids[k][0] != -1
                && (1..=width).any(|d| {
                    (j >= d && id(i, j - d) != own)
                        || (j + d < ph && id(i, j + d) != own)
                        || (i >= d && id(i - d, j) != own)
                        || (i + d < pv && id(i + d, j) != own)
                })
        })
        .collect()
}

/// Mark the points near enough to the slice plane with filled circles.
fn draw_source_points(
    rgba: &mut [u8],
    view: &SliceGrid,
    source: &SourceParams,
    points: &[[f64; 3]],
) {
    let [r, g, b] = parse_hex_color(&source.color);
    let radius = source.size.max(1) as f64;
    let [ph, pv] = view.pixels;
    let [h, v, n] = view.basis.axes();
    for point in points {
        if (point[n] - view.origin[n]).abs() > source.plane_tolerance {
            continue;
        }
        // In fractions of the view from its top left (as viewer.js).
        let frac_x = 0.5 + (point[h] - view.origin[h]) / view.width[0];
        let frac_y = 0.5 - (point[v] - view.origin[v]) / view.width[1];
        if !(0.0..=1.0).contains(&frac_x) || !(0.0..=1.0).contains(&frac_y) {
            continue;
        }
        let (px, py) = (frac_x * ph as f64, frac_y * pv as f64);
        let near = |at: f64, n: usize| {
            (at - radius).max(0.0) as usize..n.min((at + radius).ceil() as usize)
        };
        for i in near(py, pv) {
            for j in near(px, ph) {
                if (j as f64 + 0.5 - px).hypot(i as f64 + 0.5 - py) <= radius {
                    rgba[(i * ph + j) * 4..][..4].copy_from_slice(&[r, g, b, 255]);
                }
            }
        }
    }
}

/// The glyph of `ch`, a box where the font has none.
fn glyph(ch: char) -> [u8; 7] {
    crate::font5x7::glyph(ch).unwrap_or([
        0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111,
    ])
}

const GLYPH_W: usize = 5;
const GLYPH_H: usize = 7;
const GLYPH_SPACING: usize = 1;

/// Set a scaled block of pixels (scale x scale) at a given position.
fn set_scaled_pixel(buf: &mut [u8], buf_w: usize, x: i32, y: i32, scale: usize, color: [u8; 4]) {
    for dy in 0..scale as i32 {
        for dx in 0..scale as i32 {
            let px = x + dx;
            let py = y + dy;
            if px >= 0 && py >= 0 && (px as usize) < buf_w {
                let idx = (py as usize * buf_w + px as usize) * 4;
                if idx + 3 < buf.len() {
                    buf[idx] = color[0];
                    buf[idx + 1] = color[1];
                    buf[idx + 2] = color[2];
                    buf[idx + 3] = color[3];
                }
            }
        }
    }
}

/// Draw a text string onto an RGBA buffer at (x, y) with integer scale factor.
fn draw_text(
    buf: &mut [u8],
    buf_w: usize,
    x: i32,
    y: i32,
    text: &str,
    color: [u8; 4],
    scale: usize,
) {
    let sw = GLYPH_W * scale;
    let sp = GLYPH_SPACING * scale;
    let mut cx = x;
    for ch in text.chars() {
        let g = glyph(ch);
        for (row, &bits) in g.iter().enumerate() {
            for col in 0..GLYPH_W {
                if bits & (1 << (GLYPH_W - 1 - col)) != 0 {
                    set_scaled_pixel(
                        buf,
                        buf_w,
                        cx + (col * scale) as i32,
                        y + (row * scale) as i32,
                        scale,
                        color,
                    );
                }
            }
        }
        cx += (sw + sp) as i32;
    }
}

/// Measure text width in pixels at a given scale.
fn text_width(text: &str, scale: usize) -> usize {
    if text.is_empty() {
        return 0;
    }
    let sw = GLYPH_W * scale;
    let sp = GLYPH_SPACING * scale;
    text.chars().count() * (sw + sp) - sp
}

/// Scaled glyph height.
fn text_height(scale: usize) -> usize {
    GLYPH_H * scale
}

/// Draw a text string centered horizontally at (cx, y).
fn draw_text_centered(
    buf: &mut [u8],
    buf_w: usize,
    cx: i32,
    y: i32,
    text: &str,
    color: [u8; 4],
    scale: usize,
) {
    let w = text_width(text, scale) as i32;
    draw_text(buf, buf_w, cx - w / 2, y, text, color, scale);
}

/// Draw a text string rotated 90 degrees CCW, centered vertically at (x, cy).
#[allow(clippy::too_many_arguments)]
fn draw_text_vertical(
    buf: &mut [u8],
    buf_w: usize,
    _buf_h: usize,
    x: i32,
    cy: i32,
    text: &str,
    color: [u8; 4],
    scale: usize,
) {
    let sw = GLYPH_W * scale;
    let sp = GLYPH_SPACING * scale;
    let total_w = text_width(text, scale) as i32;
    let start_y = cy + total_w / 2; // bottom of the vertical text
    let mut char_x = 0i32;
    for ch in text.chars() {
        let g = glyph(ch);
        for (row, &bits) in g.iter().enumerate() {
            for col in 0..GLYPH_W {
                if bits & (1 << (GLYPH_W - 1 - col)) != 0 {
                    // Rotate 90° CCW: (col, row) → (row, total_w - col - char_x)
                    set_scaled_pixel(
                        buf,
                        buf_w,
                        x + (row * scale) as i32,
                        start_y - char_x - ((col + 1) * scale) as i32 + 1,
                        scale,
                        color,
                    );
                }
            }
        }
        char_x += (sw + sp) as i32;
    }
}

/// Format a tick value nicely (no trailing zeros).
fn format_tick(val: f64) -> String {
    if val.abs() < 1e-10 {
        return "0".to_string();
    }
    if val.abs() >= 1000.0 || (val.abs() < 0.01 && val.abs() > 0.0) {
        format!("{:.1e}", val)
    } else if (val - val.round()).abs() < 1e-10 {
        format!("{}", val as i64)
    } else {
        let s = format!("{:.2}", val);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Compute nice tick positions for a range.
fn nice_ticks(min_val: f64, max_val: f64, max_ticks: usize) -> Vec<f64> {
    let range = max_val - min_val;
    if range <= 0.0 {
        return vec![min_val];
    }
    let rough_step = range / max_ticks as f64;
    let mag = 10f64.powf(rough_step.log10().floor());
    let residual = rough_step / mag;
    let nice_step = if residual <= 1.5 {
        mag
    } else if residual <= 3.5 {
        2.0 * mag
    } else if residual <= 7.5 {
        5.0 * mag
    } else {
        10.0 * mag
    };
    let start = (min_val / nice_step).ceil() * nice_step;
    let mut ticks = Vec::new();
    let mut v = start;
    while v <= max_val + nice_step * 0.001 {
        ticks.push(v);
        v += nice_step;
    }
    ticks
}

/// The length units plot axes can be labelled in, with the factor from cm.
pub const AXIS_UNITS: [(&str, f64); 4] = [("mm", 10.0), ("cm", 1.0), ("m", 0.01), ("km", 1e-5)];

/// The factor from cm to `axis_units`, refusing a unit plots do not know
/// rather than labelling cm values with it.
pub fn axis_unit_scale(axis_units: &str) -> Result<f64, String> {
    AXIS_UNITS
        .iter()
        .find(|(name, _)| *name == axis_units)
        .map(|(_, scale)| *scale)
        .ok_or_else(|| {
            format!("axis_units must be one of 'mm', 'cm', 'm' or 'km', got {axis_units:?}")
        })
}

/// A plot's pixels with a border, ticks and axis labels around them, and a
/// legend to the right when `legend` (from [`legend_entries`]) is not empty.
fn with_axes(
    grid_rgba: &[u8],
    view: &SliceGrid,
    axis_units: &str,
    font_scale: usize,
    legend: &[([u8; 3], String)],
) -> Result<(Vec<u8>, u32, u32), String> {
    let uscale = axis_unit_scale(axis_units)?;
    let fs = font_scale.max(1);
    let th = text_height(fs); // scaled glyph height
    let tick_len = 4 + fs; // tick mark length scales slightly
    let gap = 2 + fs; // gap between elements

    // Axis ranges in display units
    let [ph, pv] = view.pixels;
    let [h_label, v_label, _] = view.basis.labels();
    let [(h_min, h_max), (v_min, v_max)] = view
        .edges()
        .map(|edges| (edges[0] * uscale, edges[edges.len() - 1] * uscale));

    // Estimate widest vertical tick label for left margin
    let v_ticks = nice_ticks(v_min, v_max, 6);
    let max_vtick_w = v_ticks
        .iter()
        .map(|&v| text_width(&format_tick(v), fs))
        .max()
        .unwrap_or(0);

    // Margins scaled to font size
    // vtick labels + tick + gap + axis label + padding
    let margin_left = max_vtick_w + tick_len + gap + th + gap * 2;
    // Legend: a swatch the height of the text and the label beside it, one row
    // per entry from the top of the plot. Rows that do not fit beside the plot
    // are summarised in a last "+N more" row.
    let swatch = th;
    let row_h = th + gap * 2;
    let max_rows = (pv / row_h).max(1);
    let (shown, hidden) = if legend.len() > max_rows {
        (&legend[..max_rows - 1], legend.len() - (max_rows - 1))
    } else {
        (legend, 0)
    };
    let more = (hidden > 0).then(|| format!("+{hidden} more"));
    let label_w = shown
        .iter()
        .map(|(_, label)| text_width(label, fs))
        .chain(more.iter().map(|m| text_width(m, fs)))
        .max()
        .unwrap_or(0);
    let legend_w = if legend.is_empty() {
        0
    } else {
        gap * 4 + swatch + gap * 2 + label_w
    };
    let margin_right = gap * 3 + legend_w;
    let margin_top = gap * 3;
    let margin_bottom = tick_len + gap + th + gap + th + gap; // tick + gap + tick labels + gap + axis label + padding

    let total_w = margin_left + ph + margin_right;
    let total_h = margin_top + pv + margin_bottom;

    let black = [0u8, 0, 0, 255];
    let grey = [153u8, 153, 153, 255];

    // Always transparent background (buffer is zero-initialized = fully transparent)
    let mut buf = vec![0u8; total_w * total_h * 4];

    // Copy plot grid
    for (row, pixels) in grid_rgba.chunks_exact(ph * 4).enumerate() {
        let start = ((margin_top + row) * total_w + margin_left) * 4;
        buf[start..start + ph * 4].copy_from_slice(pixels);
    }

    // Draw border around plot area
    let plot_left = margin_left;
    let plot_right = margin_left + ph - 1;
    let plot_top = margin_top;
    let plot_bottom = margin_top + pv - 1;

    let set_px = |buf: &mut Vec<u8>, x: usize, y: usize, c: [u8; 4]| {
        let idx = (y * total_w + x) * 4;
        buf[idx] = c[0];
        buf[idx + 1] = c[1];
        buf[idx + 2] = c[2];
        buf[idx + 3] = c[3];
    };
    for x in plot_left..=plot_right {
        set_px(&mut buf, x, plot_top, grey);
        set_px(&mut buf, x, plot_bottom, grey);
    }
    for y in plot_top..=plot_bottom {
        set_px(&mut buf, plot_left, y, grey);
        set_px(&mut buf, plot_right, y, grey);
    }

    // Horizontal ticks (bottom edge)
    let h_ticks = nice_ticks(h_min, h_max, 6);
    for &tv in &h_ticks {
        let frac = (tv - h_min) / (h_max - h_min);
        let px = plot_left + (frac * (ph - 1) as f64) as usize;
        if px >= plot_left && px <= plot_right {
            for dy in 0..tick_len {
                set_px(&mut buf, px, plot_bottom + 1 + dy, black);
            }
            let label = format_tick(tv);
            draw_text_centered(
                &mut buf,
                total_w,
                px as i32,
                (plot_bottom + tick_len + gap) as i32,
                &label,
                black,
                fs,
            );
        }
    }

    // Vertical ticks (left edge) -- v_max at top, v_min at bottom
    for &tv in &v_ticks {
        let frac = (tv - v_min) / (v_max - v_min);
        let py = plot_bottom - (frac * (pv - 1) as f64) as usize;
        if py >= plot_top && py <= plot_bottom {
            for dx in 0..tick_len {
                if plot_left > dx {
                    set_px(&mut buf, plot_left - 1 - dx, py, black);
                }
            }
            let label = format_tick(tv);
            let tw = text_width(&label, fs);
            draw_text(
                &mut buf,
                total_w,
                (plot_left as i32) - (tick_len as i32) - (gap as i32) - (tw as i32),
                py as i32 - (th as i32) / 2,
                &label,
                black,
                fs,
            );
        }
    }

    // Axis labels
    let h_axis_label = format!("{} ({})", h_label, axis_units);
    draw_text_centered(
        &mut buf,
        total_w,
        (plot_left + ph / 2) as i32,
        (plot_bottom + tick_len + gap + th + gap) as i32,
        &h_axis_label,
        black,
        fs,
    );

    let v_axis_label = format!("{} ({})", v_label, axis_units);
    draw_text_vertical(
        &mut buf,
        total_w,
        total_h,
        gap as i32,
        (plot_top + pv / 2) as i32,
        &v_axis_label,
        black,
        fs,
    );

    // Legend
    let legend_left = plot_right + 1 + gap * 4;
    for (row, (rgb, label)) in shown.iter().enumerate() {
        let y0 = plot_top + row * row_h + gap;
        for y in y0..y0 + swatch {
            for x in legend_left..legend_left + swatch {
                let edge = y == y0
                    || y == y0 + swatch - 1
                    || x == legend_left
                    || x == legend_left + swatch - 1;
                let c = if edge {
                    grey
                } else {
                    [rgb[0], rgb[1], rgb[2], 255]
                };
                set_px(&mut buf, x, y, c);
            }
        }
        draw_text(
            &mut buf,
            total_w,
            (legend_left + swatch + gap * 2) as i32,
            y0 as i32,
            label,
            black,
            fs,
        );
    }
    if let Some(more) = &more {
        let y0 = plot_top + shown.len() * row_h + gap;
        draw_text(
            &mut buf,
            total_w,
            legend_left as i32,
            y0 as i32,
            more,
            black,
            fs,
        );
    }

    Ok((buf, total_w as u32, total_h as u32))
}

#[cfg(test)]
mod tests {
    use yamc_geo::Basis;

    use super::*;
    use crate::colors::{auto_color, DISCRETE_COLORS, VOID_COLOR};
    use crate::viewer_html::ContourParams;

    /// A 4 x 1 slice: cell 7 (material 2), cell 3 (void), outside, cell 9
    /// (material 2).
    fn grid() -> PresampledGrid {
        PresampledGrid {
            ids: vec![[7, 2], [3, -1], [-1, -1], [9, 2]],
            pixels: [4, 1],
        }
    }

    fn params(color_by: &str, outline: Option<&str>) -> InteractiveViewParams {
        InteractiveViewParams {
            view: SliceGrid {
                basis: Basis::Xy,
                origin: [0.0; 3],
                width: [4.0, 1.0],
                pixels: [4, 1],
            },
            color_by: color_by.to_string(),
            outline: outline.map(String::from),
            axis_units: "cm".to_string(),
            bbox_widths: [4.0, 1.0, 1.0],
            colors: HashMap::new(),
            contour: ContourParams::default(),
            source: SourceParams::default(),
        }
    }

    #[test]
    fn colours_come_from_the_id_not_the_order_met() {
        let first = parse_hex_color(DISCRETE_COLORS[0]);
        assert_eq!(auto_color(1, "material"), first);
        assert_eq!(auto_color(17, "material"), first);
        assert_eq!(auto_color(-1, "material"), parse_hex_color(VOID_COLOR));
        // The same material renders the same colour whatever the slice shows
        // and in which order.
        let forward = grid_rgba(&params("material", None), &grid());
        let mut reversed = grid();
        reversed.ids.reverse();
        let backward = grid_rgba(&params("material", None), &reversed);
        assert_eq!(forward[0..4], backward[12..16]);
        assert_eq!(&forward[0..3], &auto_color(2, "material"));
        assert_eq!(&forward[4..7], &parse_hex_color(VOID_COLOR));
        assert_eq!(forward[11], 0, "outside the geometry is transparent");
    }

    #[test]
    fn the_outline_is_inside_the_geometry() {
        assert_eq!(outline_mask(&grid(), "cell", 1), [true, true, false, true]);
        // Void and outside share the material id -1.
        assert_eq!(
            outline_mask(&grid(), "material", 1),
            [true, true, false, true]
        );
        let one = PresampledGrid {
            ids: vec![[1, 1]; 4],
            pixels: [2, 2],
        };
        assert_eq!(outline_mask(&one, "cell", 3), [false; 4]);
    }

    #[test]
    fn a_source_point_is_marked_where_it_is() {
        let mut p = params("cell", None);
        p.view.pixels = [40, 10];
        p.source.size = 1;
        let mut rgba = vec![0; 40 * 10 * 4];
        // x = 1 is 3/4 of the way across, y = 0 half way up; the second point
        // is too far from the slice plane.
        let points = [[1.0, 0.0, 0.5], [-1.0, 0.0, 1.5]];
        draw_source_points(&mut rgba, &p.view, &p.source, &points);
        let marked: Vec<_> = (0..400).filter(|k| rgba[4 * k + 3] != 0).collect();
        // The four pixels that meet at the point.
        assert_eq!(marked, [4 * 40 + 29, 4 * 40 + 30, 5 * 40 + 29, 5 * 40 + 30]);
    }

    #[test]
    fn the_legend_lists_what_the_slice_shows_in_id_order() {
        let labels = |legend: &[([u8; 3], String)]| -> Vec<String> {
            legend.iter().map(|(_, l)| l.clone()).collect()
        };
        let names = Names::from([(2, "steel".to_string())]);
        let by_material = legend_entries(&grid(), "material", &HashMap::new(), &names);
        assert_eq!(labels(&by_material), ["Void", "steel"]);
        assert_eq!(by_material[1].0, auto_color(2, "material"));

        let cell_names = Names::from([(9, "pipe".to_string())]);
        let custom = HashMap::from([(3, "#ff0000".to_string())]);
        let by_cell = legend_entries(&grid(), "cell", &custom, &cell_names);
        assert_eq!(labels(&by_cell), ["Cell 3", "Cell 7", "pipe"]);
        assert_eq!(by_cell[0].0, [255, 0, 0]);
    }

    #[test]
    fn a_legend_widens_the_png_and_names_fit() {
        let p = params("material", None);
        let rgba = grid_rgba(&p, &grid());
        let plain = with_axes(&rgba, &p.view, "cm", 2, &[]).unwrap();
        let legend = legend_entries(&grid(), "material", &HashMap::new(), &Names::new());
        let with = with_axes(&rgba, &p.view, "cm", 2, &legend).unwrap();
        assert!(with.1 > plain.1 + text_width("Material 2", 2) as u32);
        assert_eq!(with.2, plain.2);
    }
}
