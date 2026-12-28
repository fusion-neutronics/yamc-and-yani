//! `WasmSimulation` -- the wasm-bindgen entry point for running the
//! transport loop from JavaScript.
//!
//! ## Flow
//!
//! 1. `new WasmSimulation()` -- installs an in-memory `Storage` backend
//!    as the process-global `yamc_nuclide` storage.
//! 2. `sim.load_model_json(json)` -- deserializes a `Model` from a JSON
//!    string (the one produced by Python's `model.to_json()` or
//!    `model.to_html()`). The model fully describes geometry,
//!    materials, source, and tallies; the wasm side just executes it.
//! 3. `sim.fetchNuclearData(library_url, on_progress)` fetches every
//!    section object the model's nuclides need under `<Nuclide>.arrow/`
//!    (nuclide.arrow, reactions.arrow, version.json, ...) and registers it
//!    in the store, ranging `reactions.arrow` and `energy.arrow` to the
//!    material temperatures (see `fetch_wasm`). A host that holds the bytes
//!    already (embedded data) registers them itself with
//!    `sim.add_file("/<Nuclide>.arrow/<file>", bytes)`, once per section.
//!    The lz4-compressed sections decode transparently in the arrow reader.
//!    The model's materials reference these paths as `/<Nuclide>.arrow`.
//! 4. `sim.simulate_transport(particles, batches, seed)` -- runs the
//!    loaded model. Returns JSON: `{status, tritium_mean, tritium_std,
//!    particles, batches, seed}` on success, `{status: "error",
//!    message}` on failure.
//!
//! `particles` / `batches` / `seed` passed to `simulate_transport`
//! override whatever the model JSON had; the engineer's exported model
//! supplies the geometry and tally definitions, while the recipient
//! controls run size.
//!
//! ## Single-instance assumption
//!
//! `yamc_nuclide::storage::set_storage` swaps a process-global backend,
//! so constructing a second `WasmSimulation` would wipe the first one's
//! nuclide data. JS hosts should keep one instance.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use wasm_bindgen::prelude::*;

use yamc_geo::{Basis, Resolution, SliceGrid};
use yamc_nuclide::in_memory_storage::InMemoryStorage;
use yamc_nuclide::storage;

use crate::geometry::backend::GeometryKind;
use crate::model::Model;

/// Browser-facing handle. Owns the in-memory `Storage` backend plus the
/// currently-loaded model (if any).
#[wasm_bindgen]
pub struct WasmSimulation {
    /// Cheaply cloneable; the process-global `Storage` holds a twin
    /// pointing at the same backing store.
    storage: InMemoryStorage,
    /// `None` until [`WasmSimulation::load_model_json`] is called.
    model: Arc<RwLock<Option<Model>>>,
}

/// The model's CSG geometry, or why `what` cannot use it: mesh-backed models do
/// not plot in the browser yet.
#[cfg_attr(
    not(feature = "mesh"),
    allow(clippy::unnecessary_wraps, unused_variables)
)]
fn csg_geometry<'a>(
    model: &'a Model,
    what: &str,
) -> Result<&'a crate::geometry::csg::Geometry, String> {
    match &model.geometry {
        GeometryKind::Csg(g) => Ok(g),
        #[cfg(feature = "mesh")]
        GeometryKind::Mesh(_) => Err(format!(
            "{what}: mesh-geometry models are not supported in the wasm viewer yet"
        )),
    }
}

/// `geometry` as a plot page holds it.
fn plot_geometry(geometry: &crate::geometry::csg::Geometry) -> yamc_plot::PlotGeometry {
    yamc_plot::PlotGeometry::csg(
        &crate::geometry::conversion::geometry_to_csg(geometry),
        geometry.has_bodies(),
    )
}

/// A JSON argument object; an empty string stands for an empty one.
fn parse_params<T: Default + serde::de::DeserializeOwned>(
    json: &str,
    what: &str,
) -> Result<T, String> {
    if json.trim().is_empty() {
        return Ok(T::default());
    }
    serde_json::from_str(json).map_err(|e| format!("{what} params: {e}"))
}

/// Pixels a slice is sampled at for the first view of a page.
const PLOT_PIXELS: usize = 40_000;

#[wasm_bindgen]
impl WasmSimulation {
    /// Construct a new simulation. Installs a fresh in-memory `Storage`
    /// backend as the process-global `yamc_nuclide` storage.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        let storage = InMemoryStorage::new();
        storage::set_storage(Box::new(storage.clone()));
        WasmSimulation {
            storage,
            model: Arc::new(RwLock::new(None)),
        }
    }

    // --- File / storage API ---

    /// Add a single virtual file at `path`. Called once per option-D
    /// section object under a nuclide's `.arrow/` prefix before
    /// `simulate_transport`.
    #[wasm_bindgen]
    pub fn add_file(&self, path: String, bytes: Vec<u8>) {
        self.storage.add_file(path, bytes);
    }

    /// Number of files currently held in the in-memory backend.
    #[wasm_bindgen]
    pub fn file_count(&self) -> usize {
        self.storage.len()
    }

    // --- Model API ---

    /// Load a model from its JSON representation (as produced by Python's
    /// `model.to_json()` / `model.to_html()`). Replaces any previously
    /// loaded model. Returns an error string on parse failure.
    #[wasm_bindgen]
    pub fn load_model_json(&self, json: String) -> Result<(), String> {
        let model: Model =
            serde_json::from_str(&json).map_err(|e| format!("model JSON parse failed: {e}"))?;
        *self.model.write().unwrap_or_else(|p| p.into_inner()) = Some(model);
        Ok(())
    }

    /// Diagnostic: list of nuclide names referenced by the loaded model's
    /// materials. JS uses this to know which `<Nuclide>.arrow/` section
    /// sets to fetch. Returns a comma-joined string; empty if no model is
    /// loaded.
    #[wasm_bindgen]
    pub fn model_required_nuclides(&self) -> String {
        let model = self.model.read().unwrap_or_else(|p| p.into_inner());
        let Some(model) = model.as_ref() else {
            return String::new();
        };
        if model.has_neutrons() {
            model.required_nuclides().join(",")
        } else {
            String::new()
        }
    }

    /// Element symbols the loaded model needs *photon* data for, comma-
    /// joined. Empty when the model has no photons in flight (no photon
    /// source and no secondary-photon production), or no model loaded.
    /// Photon data is per-element (`Fe`, not `Fe56`); the JS host fetches
    /// the option-D section objects under `endf-b8.1/photon/<El>.arrow/`
    /// for each and registers the files under `/<El>.arrow/`, mirroring the
    /// neutron convention.
    #[wasm_bindgen]
    pub fn model_required_elements(&self) -> String {
        let model = self.model.read().unwrap_or_else(|p| p.into_inner());
        let Some(model) = model.as_ref() else {
            return String::new();
        };
        model.required_elements().join(",")
    }

    /// The required nuclides whose section set is not in the store yet,
    /// comma-joined; empty when transport can run. What the host's
    /// Simulate gate reads, so that the answer comes from the store itself
    /// rather than from bookkeeping the host keeps beside it.
    #[wasm_bindgen]
    pub fn model_missing_nuclides(&self) -> String {
        let model = self.model.read().unwrap_or_else(|p| p.into_inner());
        let Some(model) = model.as_ref() else {
            return String::new();
        };
        if !model.has_neutrons() {
            return String::new();
        }
        model
            .required_nuclides()
            .into_iter()
            .filter(|name| !self.holds(&format!("/{name}.arrow/nuclide.arrow")))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// The required photon elements whose section set is not in the store
    /// yet, comma-joined. See [`Self::model_missing_nuclides`].
    #[wasm_bindgen]
    pub fn model_missing_elements(&self) -> String {
        let model = self.model.read().unwrap_or_else(|p| p.into_inner());
        let Some(model) = model.as_ref() else {
            return String::new();
        };
        model
            .required_elements()
            .into_iter()
            .filter(|element| !self.holds(&format!("/{element}.arrow/element.arrow")))
            .collect::<Vec<_>>()
            .join(",")
    }

    // --- Plotting API ---

    /// Build the full interactive-viewer HTML for the currently loaded
    /// model -- same shape Python's `model.plot()._repr_html_()` produces.
    /// The editor mounts this in an iframe; on every Apply it re-calls
    /// `plotHtml` and rewrites `iframe.srcdoc` so the viewer reflects the
    /// post-edit geometry/source.
    ///
    /// `params_json` may give the first view: `origin` (3 numbers), `width` (2)
    /// and `basis` ("xy", "xz" or "yz"). An empty string or "{}" shows the whole
    /// geometry.
    #[wasm_bindgen(js_name = plotHtml)]
    pub fn plot_html(&self, params_json: String) -> Result<String, String> {
        #[derive(serde::Deserialize, Default)]
        struct Params {
            origin: Option<[f64; 3]>,
            width: Option<[f64; 2]>,
            basis: Option<String>,
        }
        let p: Params = parse_params(&params_json, "plotHtml")?;
        let model = self.model.read().unwrap_or_else(|p| p.into_inner());
        let model = model.as_ref().ok_or("no model loaded")?;
        let geometry = csg_geometry(model, "plotHtml")?;
        let bbox = geometry.bounding_box();
        let view = SliceGrid::fit(
            p.basis.as_deref().unwrap_or("xy").parse()?,
            &bbox,
            p.origin,
            p.width,
            Resolution::Total(PLOT_PIXELS),
        )?;
        let sources = model.source_distributions();
        let params = yamc_plot::InteractiveViewParams {
            view,
            color_by: "cell".into(),
            outline: Some("cell".into()),
            axis_units: "cm".into(),
            bbox_widths: bbox.width(),
            colors: Default::default(),
            contour: Default::default(),
            // Shown from the start: whoever opens an exported page needs to see
            // where the source is to understand the geometry.
            source: yamc_plot::SourceParams {
                n_samples: sources.is_some().then_some(1000),
                ..Default::default()
            },
        };
        let rendered = yamc_plot::PresampledGrid::sample(&view, |point| geometry.ids_at(point));
        Ok(yamc_plot::build_interactive_html(
            &plot_geometry(geometry),
            &params,
            sources.as_ref(),
            &rendered,
        ))
    }

    /// Build an interactive mesh-tally plot HTML from the currently
    /// loaded model's *current* tally state. Used by the editor's
    /// Simulate handler to refresh the tally-plot iframe after each
    /// in-browser run.
    ///
    /// Args (all in `params_json`):
    /// - `tally_index` (usize): which tally to plot (default 0)
    /// - `basis` ("xy" | "xz" | "yz", default "xz")
    /// - `score_index` (usize, default 0)
    /// - `outline` ("cell" | "material" | "none", default "cell")
    ///
    /// Returns the full self-contained interactive tally viewer HTML --
    /// same shape Python's `tally.plot()._repr_html_()` produces.
    /// Errors if the tally has no MeshFilter or no model is loaded.
    #[wasm_bindgen(js_name = tallyPlotHtml)]
    pub fn tally_plot_html(&self, params_json: String) -> Result<String, String> {
        #[derive(serde::Deserialize, Default)]
        struct Params {
            #[serde(default)]
            tally_index: usize,
            #[serde(default)]
            basis: Option<String>,
            #[serde(default)]
            score_index: usize,
            #[serde(default)]
            outline: Option<String>,
        }
        let p: Params = parse_params(&params_json, "tallyPlotHtml")?;
        let basis: Basis = p.basis.as_deref().unwrap_or("xz").parse()?;
        let outline = p.outline.unwrap_or_else(|| "cell".to_string());

        let model = self.model.read().unwrap_or_else(|p| p.into_inner());
        let model = model
            .as_ref()
            .ok_or_else(|| "no model loaded".to_string())?;
        let tally = model
            .tallies
            .get(p.tally_index)
            .ok_or_else(|| format!("tally_index {} out of range", p.tally_index))?;
        let mesh_filter = tally
            .get_mesh_filter()
            .ok_or_else(|| format!("tally {} has no MeshFilter", p.tally_index))?;
        let mesh = match mesh_filter.kind() {
            yamc_tallies::MeshKind::Rectangular(m) => m,
            yamc_tallies::MeshKind::Cylindrical(_) => {
                return Err(format!(
                    "tally {} uses a cylindrical mesh, which tallyPlotHtml does not support",
                    p.tally_index
                ));
            }
        };
        let mesh = yamc_plot::MeshMeta {
            lower_left: mesh.lower_left(),
            upper_right: mesh.upper_right(),
            shape: mesh.shape(),
            width: mesh.width(),
        };
        // Every slice, as Python's tally.plot(slices="all").
        let bins: Vec<usize> = (0..mesh.shape[basis.axes()[2]]).collect();
        let values = |name: &str| {
            tally
                .extract_mesh_slices(basis.name(), &bins, p.score_index, None, name)
                .map(|slices| yamc_plot::ValueSlices {
                    name: name.to_string(),
                    slices,
                })
                .map_err(|e| format!("extract_mesh_slices({name}): {e}"))
        };
        let geometry = csg_geometry(model, "tallyPlotHtml")?;
        let params = yamc_plot::InteractiveTallyParams {
            basis,
            slice: 0,
            colorscale: "Viridis".into(),
            log_scale: true,
            outline: (outline != "none").then_some(outline),
            contour: Default::default(),
            axis_units: "cm".into(),
            outline_pixels: PLOT_PIXELS,
            title: tally.name.clone().unwrap_or_else(|| "tally".to_string()),
            colorbar_title: "value".into(),
            colorbar_auto: false,
            scaling_factor: 1.0,
            font_size: 18,
            show_colorbar: true,
        };
        Ok(yamc_plot::build_interactive_tally_html(
            Some(&plot_geometry(geometry)),
            &mesh,
            &values("mean")?,
            &[values("standard_deviation")?, values("relative_error")?],
            &params,
            None,
        ))
    }

    /// Run the loaded model. `particles`, `batches`, `seed` override the
    /// model's defaults. Returns a JSON result string with per-tally,
    /// per-score breakdown:
    ///
    /// ```json
    /// {
    ///   "status": "ok",
    ///   "particles": ..., "batches": ..., "seed": ...,
    ///   "tallies": [
    ///     {
    ///       "name": "tritium",
    ///       "scores": [{ "name": "105", "mean": ..., "std": ..., "fom": ... }, ...]
    ///     },
    ///     ...
    ///   ]
    /// }
    /// ```
    ///
    /// On failure: `{"status":"error","message":...}`.
    #[wasm_bindgen]
    pub fn simulate_transport(&self, particles: u32, batches: u32, seed: u64) -> String {
        match self.run(particles as usize, batches as usize, seed) {
            Ok(tallies) => {
                // Hand-build JSON to keep this allocation-light. The Tally /
                // Score names are well-formed strings; we escape via serde_json
                // for safety against odd characters.
                let mut parts = String::new();
                parts.push_str(&format!(
                    r#"{{"status":"ok","particles":{particles},"batches":{batches},"seed":{seed},"tallies":["#
                ));
                for (ti, t) in tallies.iter().enumerate() {
                    if ti > 0 {
                        parts.push(',');
                    }
                    let name_json = serde_json::to_string(&t.name).unwrap();
                    parts.push_str(&format!(r#"{{"name":{name_json},"scores":["#));
                    for (si, s) in t.scores.iter().enumerate() {
                        if si > 0 {
                            parts.push(',');
                        }
                        let score_name_json = serde_json::to_string(&s.name).unwrap();
                        parts.push_str(&format!(
                            r#"{{"name":{},"mean":{:.6e},"std":{:.6e},"fom":{:.6e}}}"#,
                            score_name_json, s.mean, s.std, s.fom
                        ));
                    }
                    parts.push_str("]}");
                }
                parts.push_str("]}");
                parts
            }
            Err(e) => {
                let msg = serde_json::to_string(&e).unwrap_or_else(|_| "\"<unprintable>\"".into());
                format!(r#"{{"status":"error","message":{msg}}}"#)
            }
        }
    }
}

/// Per-score result row carried out of [`WasmSimulation::run`].
struct ScoreResult {
    name: String,
    mean: f64,
    std: f64,
    /// Figure of merit `1 / (rel_err² × elapsed_secs)`; 0 when the score has
    /// no signal or the run was too fast to time.
    fom: f64,
}

/// Per-tally result, with one [`ScoreResult`] per score in the tally.
struct TallyResult {
    name: Option<String>,
    scores: Vec<ScoreResult>,
}

impl WasmSimulation {
    /// Internal helper -- not exported to JS.
    ///
    /// Pulls the loaded model, clones it (so each run starts with fresh
    /// tally state), loads nuclear data from the in-memory `Storage` for
    /// each material, applies the JS-supplied `particles` / `batches` /
    /// `seed`, runs `simulate_transport`, then returns per-tally and
    /// per-score means + stds.
    fn run(&self, particles: usize, batches: usize, seed: u64) -> Result<Vec<TallyResult>, String> {
        let mut model = {
            let guard = self.model.read().unwrap_or_else(|p| p.into_inner());
            guard
                .as_ref()
                .ok_or_else(|| "no model loaded -- call load_model_json first".to_string())?
                .clone()
        };

        // Run parameters come from the caller, not the loaded model JSON.
        let settings = crate::model::TransportSettings {
            total_particles: Some(particles * batches),
            seed,
            // Single-threaded: rayon thread pools aren't available on wasm.
            threads: Some(1),
            max_runtime: None,
            data_uncertainty: None,
            convergence: Default::default(),
            weight_window_maps: false,
            record_surfaces: Vec::new(),
        };

        // Captured before the &mut borrow of `geometry` below. Photon data
        // is needed whenever photons will be in flight -- a photon source
        // counts even with transport_secondary_photons off.
        let photon_on = model.has_photons();
        let neutron_on = model.has_neutrons();

        // For each material in the geometry, re-load nuclide data from
        // the in-memory storage. The path convention is `/<Name>.arrow`
        // matching what the JS host registered via `add_file`.
        match &mut model.geometry {
            GeometryKind::Csg(geom) => {
                let mut new_materials = Vec::with_capacity(geom.materials.len());
                for mat_arc in &geom.materials {
                    let mut mat = (**mat_arc).clone();
                    // Photon transport needs per-element photon data. Mirror
                    // the neutron convention: files live at /<El>.arrow/<file>,
                    // so point each element at that virtual directory.
                    let photon_map: Option<HashMap<String, String>> = if photon_on {
                        let mut m = HashMap::new();
                        for nuc in mat.nuclides.keys() {
                            let el: String =
                                nuc.chars().take_while(|c| c.is_alphabetic()).collect();
                            m.entry(el.clone())
                                .or_insert_with(|| format!("/{el}.arrow"));
                        }
                        Some(m)
                    } else {
                        None
                    };
                    if neutron_on {
                        // Each nuclide sits in a folder of its own, so the
                        // thermal tables are read from the store's `thermal/`.
                        if !mat.s_alpha_beta().is_empty() {
                            mat.pin_thermal_source(super::fetch_plan::THERMAL_STORE_ROOT);
                        }
                        let nuclide_map: HashMap<String, String> = mat
                            .nuclides
                            .keys()
                            .map(|name| (name.clone(), format!("/{name}.arrow")))
                            .collect();
                        mat.read_nuclear_data(&nuclide_map, photon_map.as_ref())
                            .map_err(|e| format!("read_nuclear_data: {e}"))?;
                    } else if let Some(paths) = photon_map {
                        mat.photon_data_paths = paths;
                    }
                    new_materials.push(Arc::new(mat));
                }
                geom.materials = new_materials;
            }
            #[cfg(feature = "mesh")]
            GeometryKind::Mesh(_) => {
                return Err("mesh-geometry models are not yet supported in the wasm path".into());
            }
        }

        // Clear any accumulation left over from a previous run.
        for tally in &model.tallies {
            tally.reset_accumulation_shared();
        }

        // Wall-clock around transport, for the figure of merit. The shared
        // `Timer` is a 0.0 stub under wasm32, so measure the elapsed time
        // directly here. On wasm32 use the JS millisecond clock; on a
        // native target (the `--features wasm-test` integration test) use
        // `std::time::Instant` -- calling `js_sys::Date::now()` natively
        // panics ("cannot call wasm-bindgen imported functions on non-wasm
        // targets").
        #[cfg(target_arch = "wasm32")]
        let t0 = js_sys::Date::now();
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();

        model.simulate_transport(&settings)?;

        #[cfg(target_arch = "wasm32")]
        let elapsed_secs = (js_sys::Date::now() - t0) / 1000.0;
        #[cfg(not(target_arch = "wasm32"))]
        let elapsed_secs = t0.elapsed().as_secs_f64();

        let mut results = Vec::with_capacity(model.tallies.len());
        for tally in &model.tallies {
            let means = tally.get_mean();
            let stds = tally.get_standard_deviation();
            // `means.len()` == `stds.len()` == `tally.scores.len()` by
            // construction of the accumulator.
            let scores = tally
                .scores
                .iter()
                .zip(means.iter().copied().chain(std::iter::repeat(0.0)))
                .zip(stds.iter().copied().chain(std::iter::repeat(0.0)))
                .map(|((score, mean), std)| {
                    let fom = if mean > 0.0 && std > 0.0 && elapsed_secs > 0.0 {
                        let re = std / mean;
                        1.0 / (re * re * elapsed_secs)
                    } else {
                        0.0
                    };
                    ScoreResult {
                        name: score.name(),
                        mean,
                        std,
                        fom,
                    }
                })
                .take(tally.scores.len())
                .collect();
            results.push(TallyResult {
                name: tally.name.clone(),
                scores,
            });
        }
        Ok(results)
    }
}

// `storage` and `with_model` serve the wasm32-only fetcher in `fetch_wasm`, so
// on the native `--features wasm-test` build nothing calls them.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
impl WasmSimulation {
    /// The in-memory store this simulation reads from. Cheap to clone; the
    /// process-global `Storage` is a twin over the same backing map.
    pub(crate) fn storage(&self) -> &InMemoryStorage {
        &self.storage
    }

    /// Whether the store holds a file at `path`.
    fn holds(&self, path: &str) -> bool {
        use yamc_nuclide::storage::Storage;
        self.storage.exists(std::path::Path::new(path))
    }

    /// Run `f` against the loaded model, or say that there is none.
    pub(crate) fn with_model<R>(&self, f: impl FnOnce(&Model) -> R) -> Result<R, String> {
        let model = self.model.read().unwrap_or_else(|p| p.into_inner());
        model
            .as_ref()
            .map(f)
            .ok_or_else(|| "no model loaded -- call load_model_json first".to_string())
    }
}

impl Default for WasmSimulation {
    fn default() -> Self {
        Self::new()
    }
}

/// The published library `fetchNuclearData` reads from unless the host names
/// another: the neutron and photon section objects of ENDF/B-VIII.1 on the yamc
/// data CDN. Exposed so an exported page has one source for the URL.
#[wasm_bindgen]
pub fn default_library_url() -> String {
    super::fetch_plan::DEFAULT_LIBRARY_URL.to_string()
}
