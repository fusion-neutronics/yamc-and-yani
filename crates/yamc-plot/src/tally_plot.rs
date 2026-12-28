//! `Tally.plot()`: from a mesh tally and an optional geometry to the page that
//! shows them.

use yamc_geo::{Basis, SliceGrid};
use yamc_tallies::tally::Tally;

use crate::geometry::PlotGeometry;
use crate::png::axis_unit_scale;
use crate::tally_html::{
    build_interactive_tally_html, InteractiveTallyParams, MeshMeta, ValueSlices,
};
use crate::viewer_html::{ContourParams, PresampledGrid};

/// A page above this size, in MB, draws a warning.
const LARGE_PAGE_MB: f64 = 16.0;

/// Which mesh bins along the normal of the plane are embedded in the page.
pub enum SliceBins {
    /// Only the slice the plot opens at.
    Initial,
    All,
    Bins(Vec<usize>),
}

/// What `Tally.plot()` is asked for.
pub struct TallyPlotOptions {
    pub basis: Basis,
    /// Where the plot opens along the normal of `basis`, by default the middle
    /// of the mesh.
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

/// A tally plot, worked out and ready to be written as a page.
pub struct TallyPlot {
    params: InteractiveTallyParams,
    mesh: MeshMeta,
    /// At least one: `new` refuses none.
    values: Vec<ValueSlices>,
    view: SliceGrid,
}

impl TallyPlot {
    pub fn new(tally: &Tally, options: TallyPlotOptions) -> Result<Self, String> {
        let o = options;
        let length_scale = axis_unit_scale(&o.axis_units)?;
        if let Some(outline) = &o.outline
            && !["cell", "material"].contains(&outline.as_str())
        {
            return Err(format!(
                "outline must be \"cell\" or \"material\", not {outline:?}"
            ));
        }
        let shown = o.values.first().ok_or("value list must not be empty")?;

        let mesh = tally
            .get_mesh_filter()
            .ok_or("tally has no mesh (pass mesh= to the Tally constructor)")?
            .rectangular_mesh()
            .ok_or("mesh slice plotting requires a rectangular mesh")?;
        let mesh = MeshMeta {
            lower_left: mesh.lower_left(),
            upper_right: mesh.upper_right(),
            shape: mesh.shape(),
            width: mesh.width(),
        };
        let [_, _, normal] = o.basis.axes();
        let wanted = tally.mesh_slice_bin(o.basis.name(), o.slice_coord)?;
        let bins = match o.slices {
            SliceBins::Initial => vec![wanted],
            SliceBins::All => (0..mesh.shape[normal]).collect(),
            SliceBins::Bins(bins) => bins,
        };
        let slice = *bins
            .iter()
            .min_by_key(|bin| bin.abs_diff(wanted))
            .ok_or("slices must not be empty")?;

        // The viewer remakes this title as the slice changes: `titleText`.
        let auto_title = || {
            format!(
                "Tally {shown} ({} plane at {} = {:.4} {})",
                o.basis.name().to_uppercase(),
                o.basis.labels()[2],
                mesh.slice_position(o.basis, slice) * length_scale,
                o.axis_units
            )
        };
        let params = InteractiveTallyParams {
            basis: o.basis,
            slice,
            title_auto: o.title.is_none(),
            title: o.title.unwrap_or_else(auto_title),
            colorbar_auto: o.colorbar_title.is_none(),
            colorbar_title: o
                .colorbar_title
                .unwrap_or_else(|| colorbar_label(tally, o.score_index, shown)),
            colorscale: o.colorscale,
            log_scale: o.log_scale,
            outline: o.outline,
            contour: o.contour,
            axis_units: o.axis_units,
            outline_pixels: o.resolution,
            scaling_factor: o.scaling_factor,
            font_size: o.font_size,
            show_colorbar: o.show_colorbar,
        };
        let view = mesh.slice_view(o.basis, slice, o.resolution)?;
        let values = o
            .values
            .into_iter()
            .map(|name| {
                let slices = tally.extract_mesh_slices(
                    o.basis.name(),
                    &bins,
                    o.score_index,
                    o.energy_index,
                    &name,
                )?;
                Ok(ValueSlices { name, slices })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            params,
            mesh,
            values,
            view,
        })
    }

    /// The slice the plot opens at, for `PresampledGrid::sample` to outline a
    /// geometry over.
    pub fn view(&self) -> &SliceGrid {
        &self.view
    }

    /// Says so when the embedded slices make a page too large to be handy.
    pub fn size_warning(&self) -> Option<String> {
        let slices = &self.values[0].slices;
        let doubles: usize = self
            .values
            .iter()
            .flat_map(|value| &value.slices)
            .map(|(_, data)| data.len())
            .sum();
        // In base64, and the page around them.
        let page_mb = (doubles * 8) as f64 * 4.0 / 3.0 / (1024.0 * 1024.0) + 0.5;
        (page_mb > LARGE_PAGE_MB).then(|| {
            format!(
                "Embedding {} slices will produce ~{page_mb:.0} MB HTML. Consider reducing slices.",
                slices.len()
            )
        })
    }

    /// The self-contained page. `sampled` is `geometry` over [`Self::view`],
    /// which the page shows until (or unless) the browser can sample it.
    pub fn html(
        &self,
        geometry: Option<&PlotGeometry>,
        sampled: Option<&PresampledGrid>,
    ) -> String {
        build_interactive_tally_html(
            geometry,
            &self.mesh,
            &self.values[0],
            &self.values[1..],
            &self.params,
            sampled.filter(|_| self.params.outline.is_some()),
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
