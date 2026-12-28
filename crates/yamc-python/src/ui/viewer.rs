//! The plots `plot()` returns, around the pages and images `yamc-plot` makes.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use yamc::geo::BoundingBox;
use yamc::geometry::backend::GeometryKind;
use yamc::geometry::conversion::geometry_to_csg;
use yamc_plot::{ContourParams, InteractiveViewParams, PlotGeometry, PresampledGrid, SourceParams};
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

use crate::slice::ResolutionArg;

/// The engine a mesh plot is re-sliced with, read from `yamc/_wasm/` in the
/// installed package. `None` where the files are absent: a source checkout that
/// has not built them, or the Pyodide wheel, which leaves them out.
#[cfg(feature = "mesh")]
fn mesh_engine(py: Python<'_>) -> PyResult<Option<yamc_plot::MeshEngine>> {
    let package: String = py.import("yamc")?.getattr("__file__")?.extract()?;
    let dir = std::path::Path::new(&package).with_file_name("_wasm");
    let (wasm, glue) = (dir.join("yamt_bg.wasm"), dir.join("yamt.js"));
    if !wasm.is_file() || !glue.is_file() {
        return Ok(None);
    }
    Ok(Some(yamc_plot::MeshEngine {
        wasm: std::fs::read(wasm)?,
        glue: std::fs::read_to_string(glue)?,
    }))
}

/// A CSG geometry as a plot page holds it.
pub fn csg_plot_geometry(geometry: &yamc::geometry::Geometry) -> PlotGeometry {
    PlotGeometry::csg(&geometry_to_csg(geometry), geometry.has_bodies())
}

/// A mesh geometry as a plot page holds it.
#[cfg(feature = "mesh")]
pub fn mesh_plot_geometry(
    py: Python<'_>,
    geometry: &yamc::geometry::mesh::MeshGeometry,
) -> PyResult<PlotGeometry> {
    let mesh = yamc::geometry::conversion::mesh_geometry_to_geo_mesh(geometry);
    Ok(PlotGeometry::mesh(&mesh, mesh_engine(py)?))
}

/// A geometry as a plot page holds it.
#[cfg_attr(
    not(feature = "mesh"),
    allow(unused_variables, clippy::unnecessary_wraps)
)]
pub fn plot_geometry(py: Python<'_>, geometry: &GeometryKind) -> PyResult<PlotGeometry> {
    match geometry {
        GeometryKind::Csg(g) => Ok(csg_plot_geometry(g)),
        #[cfg(feature = "mesh")]
        GeometryKind::Mesh(g) => mesh_plot_geometry(py, g),
    }
}

/// Refuse a key of the dict `name` that is not one of `keys`.
fn check_keys(kwargs: &Bound<'_, PyDict>, name: &str, keys: [&str; 2]) -> PyResult<()> {
    for key in kwargs.keys() {
        if !keys.contains(&key.extract::<String>()?.as_str()) {
            return Err(PyValueError::new_err(format!(
                "{name} takes the keys {keys:?}, not {}",
                key.repr()?
            )));
        }
    }
    Ok(())
}

/// Read a `contour_kwargs` dict.
pub fn parse_contour_kwargs(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<ContourParams> {
    let mut p = ContourParams::default();
    if let Some(d) = kwargs {
        check_keys(d, "contour_kwargs", ["colors", "linewidths"])?;
        if let Some(v) = d.get_item("colors")? {
            p.colors = v.extract()?;
        }
        if let Some(v) = d.get_item("linewidths")? {
            p.linewidths = v.extract()?;
        }
    }
    Ok(p)
}

/// Read a `source_kwargs` dict.
pub fn parse_source_kwargs(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<SourceParams> {
    let mut p = SourceParams::default();
    if let Some(d) = kwargs {
        check_keys(d, "source_kwargs", ["color", "size"])?;
        if let Some(v) = d.get_item("color")? {
            p.color = v.extract()?;
        }
        if let Some(v) = d.get_item("size")? {
            p.size = v.extract()?;
        }
    }
    Ok(p)
}

/// The arguments every geometry `plot()` takes, checked. No source points.
#[allow(clippy::too_many_arguments)]
pub fn view_params(
    bbox: &BoundingBox,
    origin: Option<[f64; 3]>,
    width: Option<[f64; 2]>,
    resolution: Option<ResolutionArg>,
    basis: &str,
    color_by: &str,
    outline: Option<&str>,
    axis_units: &str,
    colors: Option<Bound<'_, PyDict>>,
    contour_kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<InteractiveViewParams> {
    yamc_plot::axis_unit_scale(axis_units).map_err(PyValueError::new_err)?;
    crate::slice::check_plot_colors(color_by, outline)?;
    Ok(InteractiveViewParams {
        view: crate::slice::slice_grid(
            origin,
            width,
            resolution,
            basis,
            bbox,
            crate::slice::PLOT_PIXELS,
        )?,
        color_by: color_by.to_string(),
        outline: outline.map(String::from),
        axis_units: axis_units.to_string(),
        bbox_widths: bbox.width(),
        colors: super::parse_colors_ids_cells_materials(colors)?,
        contour: parse_contour_kwargs(contour_kwargs)?,
        source: SourceParams::default(),
    })
}

/// Result of ``.plot()`` -- renders inline in Jupyter and
/// supports saving to ``.html`` or ``.png``.
///
/// In a Jupyter notebook the plot renders automatically via
/// ``_repr_html_()``.
///
/// Examples:
///     >>> plot = geometry.plot(basis="xy")
///     >>> plot.to_html("geometry.html")   # interactive HTML
///     >>> plot.to_png("geometry.png")     # static PNG snapshot
#[gen_stub_pyclass]
#[pyclass(name = "InteractivePlot", module = "yamc._core", unsendable)]
pub struct PyInteractivePlot {
    html: String,
    /// Pre-rendered PNG RGBA data (with axes, border, ticks).
    png_rgba: Vec<u8>,
    png_w: u32,
    png_h: u32,
    /// Horizontal and vertical pixel counts of the slice, without margins.
    pixels: [usize; 2],
}

#[gen_stub_pymethods]
#[pymethods]
impl PyInteractivePlot {
    /// Jupyter rich display -- renders the interactive viewer inline.
    fn _repr_html_(&self) -> &str {
        &self.html
    }

    /// Rich display as an *isolated* output. The viewer is a full standalone
    /// HTML document, so we flag `text/html` as `isolated` -- Jupyter and
    /// myst-nb then sandbox it in an iframe instead of inlining the nested
    /// document (which would be invalid HTML). Takes precedence over
    /// `_repr_html_` where supported.
    #[pyo3(signature = (include=None, exclude=None))]
    fn _repr_mimebundle_<'py>(
        &self,
        py: pyo3::prelude::Python<'py>,
        include: Option<&pyo3::prelude::Bound<'py, pyo3::types::PyAny>>,
        exclude: Option<&pyo3::prelude::Bound<'py, pyo3::types::PyAny>>,
    ) -> pyo3::prelude::PyResult<(
        pyo3::prelude::Bound<'py, pyo3::types::PyDict>,
        pyo3::prelude::Bound<'py, pyo3::types::PyDict>,
    )> {
        let _ = (include, exclude);
        let data = pyo3::types::PyDict::new(py);
        data.set_item("text/html", &self.html)?;
        let html_meta = pyo3::types::PyDict::new(py);
        html_meta.set_item("isolated", true)?;
        let metadata = pyo3::types::PyDict::new(py);
        metadata.set_item("text/html", html_meta)?;
        Ok((data, metadata))
    }

    fn __str__(&self) -> &str {
        &self.html
    }

    fn __repr__(&self) -> String {
        format!(
            "InteractivePlot({}x{} px, {} bytes HTML)",
            self.pixels[0],
            self.pixels[1],
            self.html.len()
        )
    }

    /// The raw HTML string.
    #[getter]
    fn html(&self) -> &str {
        &self.html
    }

    /// Save the plot as a self-contained interactive HTML page, or return
    /// its bytes when ``path`` is None.
    ///
    /// Args:
    ///     path (str | os.PathLike | None): Where to write.
    ///
    /// Returns:
    ///     bytes | None: The page when ``path`` is None.
    #[pyo3(signature = (path=None))]
    fn to_html(
        &self,
        py: Python<'_>,
        path: Option<std::path::PathBuf>,
    ) -> PyResult<Option<Py<pyo3::types::PyBytes>>> {
        yani_python::file_io::write_or_return(py, path, self.html.as_bytes())
    }

    /// Save the plot as a static PNG image with axes, border and tick
    /// marks, or return its bytes when ``path`` is None.
    ///
    /// Args:
    ///     path (str | os.PathLike | None): Where to write.
    ///
    /// Returns:
    ///     bytes | None: The image when ``path`` is None.
    #[pyo3(signature = (path=None))]
    fn to_png(
        &self,
        py: Python<'_>,
        path: Option<std::path::PathBuf>,
    ) -> PyResult<Option<Py<pyo3::types::PyBytes>>> {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, self.png_w, self.png_h);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder
                .write_header()
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
            writer
                .write_image_data(&self.png_rgba)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        }
        yani_python::file_io::write_or_return(py, path, &bytes)
    }
}

impl PyInteractivePlot {
    /// Plot `geometry`, whose cell and material ids `ids_at` gives, as a page
    /// and as an image. `sources` is what the page samples source points from,
    /// `source_points` those of the image.
    pub fn new(
        geometry: &PlotGeometry,
        params: &InteractiveViewParams,
        ids_at: impl Fn((f64, f64, f64)) -> [i32; 2] + Sync,
        sources: Option<&serde_json::Value>,
        source_points: &[[f64; 3]],
        font_size: usize,
    ) -> PyResult<Self> {
        let grid = PresampledGrid::sample(&params.view, ids_at);
        let (png_rgba, png_w, png_h) =
            yamc_plot::render_png(geometry, params, &grid, source_points, font_size)
                .map_err(PyValueError::new_err)?;
        Ok(PyInteractivePlot {
            html: yamc_plot::build_interactive_html(geometry, params, sources, &grid),
            png_rgba,
            png_w,
            png_h,
            pixels: params.view.pixels,
        })
    }
}
