//! The colours plots give cells and materials, in the PNG and the interactive
//! viewers alike.

use std::collections::HashMap;

/// 16-color discrete palette
pub const DISCRETE_COLORS: &[&str] = &[
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94",
];

/// Parse a color string to [r, g, b].
/// Accepts "#rrggbb" hex codes and CSS named colors.
pub fn parse_hex_color(color: &str) -> [u8; 3] {
    let s = color.trim();
    let hex = s.trim_start_matches('#');
    if hex.len() >= 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        let r = u8::from_str_radix(&hex[0..2], 16).unwrap_or(128);
        let g = u8::from_str_radix(&hex[2..4], 16).unwrap_or(128);
        let b = u8::from_str_radix(&hex[4..6], 16).unwrap_or(128);
        return [r, g, b];
    }
    // CSS named colors (common subset)
    match s.to_ascii_lowercase().as_str() {
        "black" => [0, 0, 0],
        "white" => [255, 255, 255],
        "red" => [255, 0, 0],
        "green" => [0, 128, 0],
        "blue" => [0, 0, 255],
        "yellow" => [255, 255, 0],
        "cyan" | "aqua" => [0, 255, 255],
        "magenta" | "fuchsia" => [255, 0, 255],
        "orange" => [255, 165, 0],
        "purple" => [128, 0, 128],
        "brown" => [165, 42, 42],
        "grey" | "gray" => [128, 128, 128],
        "pink" => [255, 192, 203],
        "lime" => [0, 255, 0],
        "navy" => [0, 0, 128],
        "teal" => [0, 128, 128],
        "maroon" => [128, 0, 0],
        "olive" => [128, 128, 0],
        "silver" => [192, 192, 192],
        "coral" => [255, 127, 80],
        "salmon" => [250, 128, 114],
        "gold" => [255, 215, 0],
        "violet" => [238, 130, 238],
        "indigo" => [75, 0, 130],
        "tan" => [210, 180, 140],
        "crimson" => [220, 20, 60],
        "turquoise" => [64, 224, 208],
        "khaki" => [240, 230, 140],
        "tomato" => [255, 99, 71],
        "orchid" => [218, 112, 214],
        "sienna" => [160, 82, 45],
        "plum" => [221, 160, 221],
        "peru" => [205, 133, 63],
        "chocolate" => [210, 105, 30],
        "firebrick" => [178, 34, 34],
        "steelblue" => [70, 130, 180],
        "slategray" | "slategrey" => [112, 128, 144],
        "darkgreen" => [0, 100, 0],
        "darkblue" => [0, 0, 139],
        "darkred" => [139, 0, 0],
        "darkorange" => [255, 140, 0],
        "lightblue" => [173, 216, 230],
        "lightgreen" => [144, 238, 144],
        "lightgray" | "lightgrey" => [211, 211, 211],
        "darkgray" | "darkgrey" => [169, 169, 169],
        _ => [128, 128, 128],
    }
}

/// Colour of void (a cell with no material) when colouring by material, in
/// the PNG and the interactive viewer alike.
pub const VOID_COLOR: &str = "#e6e6e6";

/// The colour a cell or material id gets when no custom colour is given.
///
/// It comes from the id alone, `DISCRETE_COLORS[(id - 1) mod 16]`, so a
/// material or cell keeps its colour from one plot to the next, whatever
/// else the slice shows and in which order it meets it. The interactive
/// viewer (viewer.js `getColor`) uses the same rule. Void, material id -1
/// when colouring by material, is [`VOID_COLOR`].
pub fn auto_color(id: i32, color_by: &str) -> [u8; 3] {
    if color_by != "cell" && id == -1 {
        return parse_hex_color(VOID_COLOR);
    }
    let n = DISCRETE_COLORS.len() as i64;
    parse_hex_color(DISCRETE_COLORS[(i64::from(id) - 1).rem_euclid(n) as usize])
}

/// The colour of a cell or material id: the one given for it in `custom`, else
/// its automatic one.
pub(crate) fn id_color(id: i32, color_by: &str, custom: &HashMap<i32, String>) -> [u8; 3] {
    custom
        .get(&id)
        .map_or_else(|| auto_color(id, color_by), |c| parse_hex_color(c))
}
