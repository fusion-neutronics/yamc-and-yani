//! `Tally.plot()`: from a mesh tally and an optional geometry to the page that
//! shows them.

use std::collections::HashMap;

use yamc_geo::geometry::CsgGeometry;
use yamc_geo::GeoMesh;
use yamc_tallies::tally::Tally;

use crate::mesh_engine::MeshEngine;
use crate::slice::{basis_axes, generate_presampled_grid, IdMapParams};
use crate::surfaces::{build_surface_table, SurfaceTableEntry};
use crate::tally_html::{
    build_interactive_tally_html, EmbeddedSlice, ExtraValueSlices, InteractiveTallyParams, MeshMeta,
};
use crate::viewer_html::{axis_unit_scale, ContourParams, PresampledGrid};

/// A page above this size, in MB, draws a warning.
const LARGE_PAGE_MB: f64 = 16.0;

/// The `(cell_id, material_id)` at a point, -1 for none.
pub type FindIds = Box<dyn Fn((f64, f64, f64)) -> (i32, i32)>;

/// Which mesh bins along the fixed axis are embedded in the page.
pub enum SliceBins {
    /// Only the slice the plot opens at.
    Initial,
    All,
    Bins(Vec<usize>),
}

/// What `Tally.plot()` is asked for.
pub struct TallyPlotOptions {
    pub basis: String,
    /// Where the plot opens along the fixed axis, the mesh centre when `None`.
    pub slice_coord: Option<f64>,
    pub slices: SliceBins,
    pub score_index: usize,
    /// `None` sums over energy.
    pub energy_index: Option<usize>,
    /// The first is drawn, the others are shown in the tooltip.
    pub values: Vec<String>,
    pub colorscale: String,
    pub log_scale: bool,
    pub outline: Option<String>,
    pub contour: ContourParams,
    /// Pixels the outline is sampled at.
    pub resolution: usize,
    pub axis_units: String,
    pub title: Option<String>,
    pub colorbar_title: Option<String>,
    pub scaling_factor: f64,
    pub font_size: usize,
    pub show_colorbar: bool,
}

/// The geometry whose outline is drawn over the tally.
pub struct PlotGeometry {
    pub kind: &'static str,
    json: String,
    cell_names: HashMap<i32, String>,
    material_names: HashMap<i32, String>,
    surface_table: Option<Vec<SurfaceTableEntry>>,
    has_bodies: bool,
    find: Option<FindIds>,
}

/// The names by id. An id of -1 stands for "none", so it names nothing.
fn names<'a>(rows: impl Iterator<Item = (i32, Option<&'a str>)>) -> HashMap<i32, String> {
    let mut out = HashMap::new();
    for (id, name) in rows {
        if let Some(name) = name.filter(|_| id != -1) {
            out.entry(id).or_insert_with(|| name.to_string());
        }
    }
    out
}

impl PlotGeometry {
    /// `find` samples the outline of the first view; without it the browser
    /// does, which it cannot for a geometry with bodies.
    pub fn csg(csg: &CsgGeometry, has_bodies: bool, find: Option<FindIds>) -> Self {
        let cells = &csg.cells;
        Self {
            kind: "csg",
            json: serde_json::to_string(csg).expect("a geometry is plain data"),
            cell_names: names(cells.iter().map(|c| (c.cell_id, c.name.as_deref()))),
            material_names: names(
                cells
                    .iter()
                    .map(|c| (c.material_id, c.material_name.as_deref())),
            ),
            surface_table: Some(build_surface_table(csg)),
            has_bodies,
            find,
        }
    }

    /// `cells` gives the id and name of each cell, which a `GeoMesh` lacks.
    pub fn mesh<'a>(mesh: &GeoMesh, cells: impl Iterator<Item = (i32, Option<&'a str>)>) -> Self {
        Self {
            kind: "mesh",
            json: serde_json::to_string(mesh).expect("a mesh is plain data"),
            cell_names: names(cells),
            material_names: names(
                mesh.volumes
                    .iter()
                    .map(|v| (v.material_id, v.material_name.as_deref())),
            ),
            surface_table: None,
            has_bodies: false,
            find: None,
        }
    }
}

/// A tally plot, worked out and ready to be written as a page.
pub struct TallyPlot {
    params: InteractiveTallyParams,
    mesh: MeshMeta,
    slices: Vec<EmbeddedSlice>,
    extra_values: Vec<ExtraValueSlices>,
    outline: Option<PresampledGrid>,
}

impl TallyPlot {
    pub fn new(
        tally: &Tally,
        geometry: Option<&PlotGeometry>,
        options: TallyPlotOptions,
    ) -> Result<Self, String> {
        let o = options;
        let (_, _, axis, _, _, axis_name) = basis_axes(&o.basis)?;
        let length_scale = axis_unit_scale(&o.axis_units)?;
        if let Some(outline) = &o.outline
            && !["cell", "material"].contains(&outline.as_str())
        {
            return Err(format!(
                "outline must be \"cell\" or \"material\", not {outline:?}"
            ));
        }
        let (display_value, tooltip_values) = o
            .values
            .split_first()
            .ok_or("value list must not be empty")?;

        let mesh = tally
            .get_mesh_filter()
            .ok_or("tally has no mesh (pass mesh= to the Tally constructor)")?
            .rectangular_mesh()
            .ok_or("mesh slice plotting requires a rectangular mesh")?;
        let wanted = Tally::slice_bin(mesh, &o.basis, o.slice_coord)?;
        let mesh = MeshMeta {
            lower_left: mesh.lower_left(),
            upper_right: mesh.upper_right(),
            shape: mesh.shape(),
            width: mesh.width(),
        };
        let bins = match o.slices {
            SliceBins::Initial => vec![wanted],
            SliceBins::All => (0..mesh.shape[axis]).collect(),
            SliceBins::Bins(bins) => bins,
        };
        let initial = *bins
            .iter()
            .min_by_key(|bin| bin.abs_diff(wanted))
            .ok_or("slices must not be empty")?;

        let embed = |value: &str| -> Result<Vec<EmbeddedSlice>, String> {
            let slices =
                tally.extract_mesh_slices(&o.basis, &bins, o.score_index, o.energy_index, value)?;
            Ok(slices
                .into_iter()
                .map(|(bin_index, data)| EmbeddedSlice {
                    basis: o.basis.clone(),
                    bin_index,
                    data,
                })
                .collect())
        };
        let slices = embed(display_value)?;
        let extra_values = tooltip_values
            .iter()
            .map(|value| {
                Ok(ExtraValueSlices {
                    value_name: value.clone(),
                    slices: embed(value)?,
                })
            })
            .collect::<Result<_, String>>()?;

        let position = mesh.lower_left[axis] + mesh.width[axis] * (initial as f64 + 0.5);
        let outline = geometry
            .filter(|_| o.outline.is_some())
            .and_then(|g| g.find.as_ref())
            .map(|find| sample_outline(&mesh, &o.basis, position, o.resolution, find));

        // The viewer remakes this title as the slice changes: `titleText`.
        let auto_title = format!(
            "Tally {display_value} ({} plane at {axis_name} = {:.4} {})",
            o.basis.to_uppercase(),
            position * length_scale,
            o.axis_units
        );
        let params = InteractiveTallyParams {
            initial_slice_index: initial,
            title_auto: o.title.is_none(),
            title: o.title.unwrap_or(auto_title),
            colorbar_auto: o.colorbar_title.is_none(),
            colorbar_title: o
                .colorbar_title
                .unwrap_or_else(|| colorbar_label(tally, o.score_index, display_value)),
            has_bodies: geometry.is_some_and(|g| g.has_bodies),
            display_value: display_value.clone(),
            initial_basis: o.basis,
            colorscale: o.colorscale,
            log_scale: o.log_scale,
            outline: o.outline,
            outline_color: o.contour.colors,
            outline_thickness: o.contour.linewidths,
            axis_units: o.axis_units,
            outline_pixels: o.resolution,
            scaling_factor: o.scaling_factor,
            font_size: o.font_size,
            show_colorbar: o.show_colorbar,
        };
        Ok(Self {
            params,
            mesh,
            slices,
            extra_values,
            outline,
        })
    }

    /// Says so when the embedded slices make a page too large to be handy.
    pub fn size_warning(&self) -> Option<String> {
        let extra = self.extra_values.iter().flat_map(|v| &v.slices);
        let bytes: usize = self
            .slices
            .iter()
            .chain(extra)
            .map(|s| s.data.len() * 8)
            .sum();
        // base64 is 4/3 of the data; the rest is the viewer itself.
        let page_mb = bytes as f64 / (1024.0 * 1024.0) * 1.4 + 0.5;
        (page_mb > LARGE_PAGE_MB).then(|| {
            format!(
                "Embedding {} slices will produce ~{page_mb:.0} MB HTML. Consider reducing slices.",
                self.slices.len()
            )
        })
    }

    /// The self-contained page. `mesh_engine` re-slices the outline of a mesh
    /// geometry.
    pub fn html(
        &self,
        geometry: Option<&PlotGeometry>,
        mesh_engine: Option<&MeshEngine>,
    ) -> String {
        let none = HashMap::new();
        build_interactive_tally_html(
            geometry.map(|g| g.json.as_str()),
            geometry.map(|g| g.kind),
            mesh_engine,
            &self.mesh,
            &self.slices,
            &self.extra_values,
            &self.params,
            geometry.map_or(&none, |g| &g.cell_names),
            geometry.map_or(&none, |g| &g.material_names),
            self.outline.as_ref(),
            geometry.and_then(|g| g.surface_table.as_deref()),
        )
    }
}

/// The tally's name and the unit of what is drawn. A relative error has none.
fn colorbar_label(tally: &Tally, score_index: usize, value: &str) -> String {
    let name = tally.name.as_deref().unwrap_or("Tally");
    if value == "relative_error" {
        return format!("{name} relative error");
    }
    let units = tally.derive_units();
    let unit = units
        .get(score_index)
        .map_or("per source-particle", String::as_str);
    format!("{name} [{unit}]")
}

/// The geometry under the whole mesh, on the plane at `position`, in about
/// `resolution` pixels as near square as they come.
fn sample_outline(
    mesh: &MeshMeta,
    basis: &str,
    position: f64,
    resolution: usize,
    find: &FindIds,
) -> PresampledGrid {
    let (h, v, axis, _, _, _) = basis_axes(basis).expect("the basis was checked");
    let (ll, ur) = (mesh.lower_left, mesh.upper_right);
    let width = (ur[h] - ll[h], ur[v] - ll[v]);
    let total = resolution as f64;
    let pv = ((total * width.1 / width.0).sqrt().round() as usize).max(1);
    let ph = ((total / pv as f64).round() as usize).max(1);
    let mut origin: [f64; 3] = std::array::from_fn(|i| (ll[i] + ur[i]) / 2.0);
    origin[axis] = position;
    generate_presampled_grid(
        &IdMapParams {
            origin: origin.into(),
            width,
            pixels: (ph, pv),
            basis: basis.to_string(),
        },
        find,
    )
}
