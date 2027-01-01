//! CAD meshing: the Python binding of transport-mesher's `cad` module, which reads a STEP file
//! with springrep, imprints it unless asked not to, and meshes and checks it.
//!
//! STEP files are read in millimetres and yamc works in centimetres. `cm_per_file_mm` says how many
//! cm a millimetre of the file is: 0.1 for a STEP file read as it is, and the unit the model was
//! drawn in for a cadquery assembly, whose STEP export writes the numbers it was drawn with as
//! millimetres.

use std::collections::{BTreeMap, HashMap};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use transport_mesher::cad::{CadModel, Imprint, MeshOptions, Overlap};
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

use super::cad::{cad_mesh_to_arrow, on_threads};

fn value_error(e: transport_mesher::cad::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A STEP file read, tagged and (unless asked not to) imprinted by springrep, ready to mesh.
///
/// Args:
///     step (bytes): The STEP file.
///     cm_per_file_mm (float): Centimetres per millimetre of the file, as read.
///     material_tags (str | list[str]): ``"step_names"`` tags each solid with the name of the
///         product holding it, ``"step_instances"`` with the name of the assembly instance that
///         places it, ``"step_materials"`` with the material the file gives it, and a list gives
///         one tag per solid in file order.
///     imprint (bool): Imprint the solids, so that touching solids share their contact faces.
///
/// Raises:
///     ValueError: For a file springrep cannot read, a solid it refuses, tags that do not match
///         the solids, or an imprint that fails.
#[gen_stub_pyclass]
#[pyclass(name = "_SpringrepModel", module = "yamc._core")]
pub struct SpringrepModel {
    model: CadModel,
    tags: Vec<String>,
}

#[gen_stub_pymethods]
#[pymethods]
impl SpringrepModel {
    #[new]
    #[pyo3(signature = (step, cm_per_file_mm, material_tags, imprint=true))]
    fn new(
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "bytes"))] step: &[u8],
        cm_per_file_mm: f64,
        #[gen_stub(override_type(type_repr = "str | list[str]"))] material_tags: &Bound<'_, PyAny>,
        imprint: bool,
    ) -> PyResult<Self> {
        let step = step.to_vec();
        let imprint = if imprint {
            Imprint::Partial
        } else {
            Imprint::None
        };
        let mode = material_tags.extract::<String>().ok();
        if let Some(m) = &mode
            && !matches!(
                m.as_str(),
                "step_names" | "step_instances" | "step_materials"
            )
        {
            return Err(PyValueError::new_err(format!(
                "material_tags must be 'step_names', 'step_instances', 'step_materials' or a \
                 list, got {m:?}"
            )));
        }
        let given: Option<Vec<String>> = match mode {
            Some(_) => None,
            None => Some(material_tags.extract()?),
        };
        let mut model = py
            .detach(|| CadModel::read(&step, imprint, 1.0 / cm_per_file_mm))
            .map_err(value_error)?;
        let n = model.names.len();
        let tags = match (given, mode.as_deref()) {
            (Some(given), _) if given.len() != n => {
                return Err(PyValueError::new_err(format!(
                    "{} material tags for {n} solids",
                    given.len()
                )));
            }
            (Some(given), _) => given,
            (None, mode) => {
                let (named, what, others) = match mode {
                    Some("step_names") => (
                        &model.names,
                        "has no product name",
                        "'step_instances', 'step_materials'",
                    ),
                    Some("step_instances") => (
                        &model.instances,
                        "is not placed by an assembly instance",
                        "'step_names', 'step_materials'",
                    ),
                    _ => (
                        &model.materials,
                        "has no material",
                        "'step_names', 'step_instances'",
                    ),
                };
                (named.iter().enumerate())
                    .map(|(i, tag)| {
                        tag.clone().ok_or_else(|| {
                            PyValueError::new_err(format!(
                                "solid {} of the STEP file{} {what}: use \
                                 material_tags={others} or a list",
                                i + 1,
                                (model.names[i].as_deref())
                                    .map_or(String::new(), |name| format!(" ({name})"))
                            ))
                        })
                    })
                    .collect::<PyResult<_>>()?
            }
        };
        if let Some(i) = tags.iter().position(|t| t.trim().is_empty()) {
            return Err(PyValueError::new_err(format!(
                "solid {} of the STEP file has an empty material tag: give every solid a tag, one \
                 that materials leaves out for void",
                i + 1
            )));
        }
        // What the mesher calls the solids in its messages.
        model.names = tags.iter().cloned().map(Some).collect();
        Ok(SpringrepModel { model, tags })
    }

    /// The material tag of each solid, in solid id order.
    #[getter]
    fn tags(&self) -> Vec<String> {
        self.tags.clone()
    }

    /// Mesh every face once with transport-mesher, check the mesh, and write it as Arrow.
    ///
    /// Each solid is meshed at its own chordal and angular deflection. A face two solids share
    /// takes the finer of their values and an edge the finest of its faces', so the mesh stays
    /// watertight. A solid whose curved faces end up at different values is held to a fiftieth
    /// of 3V/A, so its own facets cannot sag through a thin wall, and takes the finest of those
    /// values if thinner still. A face whose facets fold against its CAD surface is meshed again
    /// at half its tolerances, up to four times.
    ///
    /// Args:
    ///     tolerance (list[float]): Chordal deflection of each solid, cm.
    ///     angular_tolerance (list[float]): Angular deflection of each solid, radians.
    ///     boundary_tags (dict[str, list[int] | str] | None): Boundary conditions by name, each
    ///         to 1-based surface ids or to ``"exterior"`` for the faces only one solid has.
    ///     overlaps (str): ``"error"`` and ``"smaller_wins"`` look for solids that overlap
    ///         in the CAD deeper than their facetings explain (twice the larger deflection of the
    ///         two), or deeper than *contact_tolerance* when it is given; ``"smaller_wins"`` then
    ///         gives each overlap to the smaller solid of the pair. ``"ignore"`` skips the check.
    ///     contact_tolerance (float | None): For a model not imprinted, the distance (cm) within
    ///         which two solids count as touching. Defaults to twice the largest deflection.
    ///     fidelity_check (bool): Compare the mesh with the CAD and list what is far off.
    ///     threads (int | None): Threads for the meshing and its checks, or ``None`` for all.
    ///     preserve_face_volumes (bool): Move the vertices of each curved face and edge, by no
    ///         more than its deflection, so the face encloses its CAD volume. Off only to compare
    ///         against.
    ///
    /// Returns:
    ///     dict: ``overlaps`` (``(solid_a, solid_b, depth_cm, shared_cm3)``, 1-based, deeper
    ///     than allowed), ``smaller_wins`` (``(low, high)`` pairs, ``high`` taking the overlap) with
    ///     ``smaller_wins_lines``, ``problems`` (what the fidelity check found),
    ///     ``contact_tolerance`` (cm, for a model not imprinted), ``folds_refined`` (faces meshed
    ///     again), ``face_volumes`` (what keeping the face volumes did, or None when it was off)
    ///     and ``arrow``, the mesh as Arrow IPC bytes, or None when solids overlap and
    ///     ``overlaps`` is ``"error"``.
    #[pyo3(signature = (tolerance, angular_tolerance, boundary_tags=None, overlaps="error", contact_tolerance=None, fidelity_check=true, threads=None, preserve_face_volumes=true))]
    #[allow(clippy::too_many_arguments)]
    fn mesh<'py>(
        &self,
        py: Python<'py>,
        tolerance: Vec<f64>,
        angular_tolerance: Vec<f64>,
        #[gen_stub(override_type(type_repr = "dict[str, list[int] | str] | None"))]
        boundary_tags: Option<&Bound<'py, PyDict>>,
        overlaps: &str,
        contact_tolerance: Option<f64>,
        fidelity_check: bool,
        threads: Option<usize>,
        preserve_face_volumes: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if !matches!(overlaps, "error" | "smaller_wins" | "ignore") {
            return Err(PyValueError::new_err(format!(
                "overlaps must be 'error', 'smaller_wins' or 'ignore', got {overlaps:?}"
            )));
        }
        let imprinted = self.model.imprinted();
        if imprinted && overlaps == "smaller_wins" {
            return Err(PyValueError::new_err(
                "overlaps='smaller_wins' needs a model that is not imprinted",
            ));
        }
        let no_tets = vec![None; self.tags.len()];
        let options = MeshOptions {
            tolerance: &tolerance,
            angular_tolerance: &angular_tolerance,
            target_edge_length: &no_tets,
            check: fidelity_check,
            preserve_face_volumes,
            contact_tolerance,
        };
        let meshed = py
            .detach(|| on_threads(threads, || self.model.mesh(&options)))?
            .map_err(value_error)?;
        // Two facetings of one surface sit at most twice their deflection apart: an overlap no
        // deeper than that, or than the slack the caller accepts, changes no transport.
        let deep: Vec<Overlap> = (meshed.overlaps.into_iter())
            .filter(|o| {
                let tol = |s: u32| tolerance[s as usize - 1];
                let explained = 2.0 * tol(o.solids.0).max(tol(o.solids.1));
                overlaps != "ignore" && o.depth > contact_tolerance.unwrap_or(explained)
            })
            .collect();
        let (mut pairs, mut lines, mut volumes, mut refused) = (vec![], vec![], None, vec![]);
        if overlaps == "smaller_wins" && !deep.is_empty() {
            let cad = self.model.volumes();
            let wins = self.model.smaller_wins(&deep);
            let name = |s: u32| format!("solid {s} ('{}')", self.tags[s as usize - 1]);
            for (o, &(low, high)) in deep.iter().zip(&wins.pairs) {
                lines.push(format!(
                    "{} takes its overlap with {} ({:.4} deep; shared {:.4}; volume of {} {:.6} \
                     -> {:.6})",
                    name(high),
                    name(low),
                    o.depth,
                    o.volume,
                    name(low),
                    cad[low as usize - 1],
                    wins.volumes[low as usize - 1]
                ));
            }
            pairs = wins.pairs;
            volumes = Some(wins.volumes);
        } else {
            refused = (deep.iter())
                .map(|o| (o.solids.0, o.solids.1, o.depth, o.volume))
                .collect();
        }
        let out = PyDict::new(py);
        out.set_item("overlaps", &refused)?;
        out.set_item("smaller_wins", &pairs)?;
        out.set_item("smaller_wins_lines", &lines)?;
        let problems: Vec<_> = meshed.problems.iter().chain(&meshed.crossing).collect();
        out.set_item("problems", problems)?;
        out.set_item("folds_refined", meshed.folds_refined)?;
        out.set_item("face_volumes", py.None())?;
        if let Some(r) = &meshed.face_volumes {
            let d = PyDict::new(py);
            for (key, n) in [
                ("edges_moved", r.stats.edges_moved),
                ("edges_capped", r.stats.edges_capped),
                ("edges_unmatched", r.edges_unmatched),
                ("faces_moved", r.stats.faces_moved),
                ("faces_capped", r.stats.faces_capped),
                ("faces_no_interior", r.stats.faces_no_interior),
                ("faces_unmatched", r.stats.faces_unmatched),
                ("faces_integration_failed", r.faces_integration_failed),
            ] {
                d.set_item(key, n)?;
            }
            out.set_item("face_volumes", d)?;
        }
        out.set_item("contact_tolerance", meshed.contact_tolerance)?;
        if !refused.is_empty() {
            out.set_item("arrow", py.None())?;
            return Ok(out);
        }
        // One surface for each face that has triangles, in face order.
        let mut surface_of: BTreeMap<u32, u32> =
            meshed.triangle_face_ids.iter().map(|&f| (f, 0)).collect();
        (surface_of.values_mut().zip(1..)).for_each(|(s, id)| *s = id);
        let owners = &meshed.face_owners;
        let exterior = (surface_of.iter())
            .filter(|(f, _)| owners[**f as usize - 1].len() == 1)
            .map(|(_, &s)| s)
            .collect();
        let boundary = resolve_boundary_tags(boundary_tags, exterior)?;
        let mut solid_faces: Vec<(u32, Vec<i64>)> =
            (1..=self.tags.len() as u32).map(|s| (s, vec![])).collect();
        let mut reversed = HashMap::new();
        for (f, bounded) in (1i64..).zip(owners) {
            for &(s, flip) in bounded {
                solid_faces[s as usize - 1].1.push(f);
                reversed.insert((s, f), flip);
            }
        }
        let arrow = cad_mesh_to_arrow(
            py,
            None,
            meshed.vertices,
            meshed.triangles,
            meshed
                .triangle_face_ids
                .iter()
                .map(|f| surface_of[f])
                .collect(),
            meshed.triangle_face_ids.iter().map(|&f| f as i64).collect(),
            solid_faces,
            self.tags.clone(),
            surface_of.iter().map(|(&f, &s)| (f as i64, s)).collect(),
            reversed,
            vec![],
            boundary,
            imprinted,
            meshed.contact_tolerance,
            pairs,
            volumes,
            meshed.separated,
        )?;
        out.set_item("arrow", arrow)?;
        Ok(out)
    }
}

/// Boundary tags as the Arrow writer takes them, with ``"exterior"`` turned into the surfaces
/// of the faces only one solid has.
fn resolve_boundary_tags(
    boundary_tags: Option<&Bound<'_, PyDict>>,
    mut exterior: Vec<u32>,
) -> PyResult<Vec<(String, Vec<u32>)>> {
    let Some(tags) = boundary_tags else {
        return Ok(vec![]);
    };
    exterior.sort_unstable();
    exterior.dedup();
    let mut out = Vec::new();
    for (name, ids) in tags.iter() {
        let name: String = name.extract()?;
        let ids = match ids.extract::<String>() {
            Ok(word) if word == "exterior" => exterior.clone(),
            Ok(word) => {
                return Err(PyValueError::new_err(format!(
                    "boundary tag {name:?} takes surface ids or 'exterior', got {word:?}"
                )));
            }
            Err(_) => {
                let mut ids: Vec<u32> = ids.extract()?;
                ids.sort_unstable();
                ids
            }
        };
        out.push((name, ids));
    }
    Ok(out)
}
