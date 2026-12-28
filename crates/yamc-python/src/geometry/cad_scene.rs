//! Bindings over the `yamm` meshing core: the scene surface mesher (replacing
//! OCC `BRepMesh`) and the Rust tet mesher.
//!
//! yamc owns its OCP extraction in Python. It dedups edges and
//! discretizes them once (in OCP), then evaluates each face's pcurve at the
//! shared parameters to get UV polylines. So the Rust side only needs the
//! *pre-resolved* scene path - no curve serialization, no size-field plumbing:
//! every boundary edge arrives as `(edge_id, reversed, uv_points)` and the
//! edge table is empty. Conformality across shared edges is achieved upstream
//! by feeding both faces the identical UV samples for the shared edge.

use std::collections::BTreeMap;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use yani_python::stub::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use super::cad::on_threads;
use yamm::mesher::{mesh_faces_scene, MeshMode, SceneFace, SceneFaceEdge};
use yamm::volume::solids::{mesh_solids, Fill, Solid};

/// Output from meshing one face in UV space (new scene mesher).
///
/// Triangle indices `0..num_boundary_vertices` reference `boundary_uv_vertices`;
/// indices `>= num_boundary_vertices` reference `interior_uv_vertices`. The
/// caller evaluates UV -> 3D on the OCC surface itself.
#[gen_stub_pyclass]
#[pyclass(name = "_SceneFaceOutput", module = "yamc._core")]
pub struct SceneFaceOutput {
    #[pyo3(get)]
    pub face_id: u64,
    #[pyo3(get)]
    pub boundary_uv_vertices: Vec<[f64; 2]>,
    #[pyo3(get)]
    pub interior_uv_vertices: Vec<[f64; 2]>,
    #[pyo3(get)]
    pub triangles: Vec<[usize; 3]>,
    #[pyo3(get)]
    pub num_boundary_vertices: usize,
}

#[gen_stub_pymethods]
#[pymethods]
impl SceneFaceOutput {
    fn __repr__(&self) -> String {
        format!(
            "SceneFaceOutput(face_id={}, boundary={}, interior={}, triangles={})",
            self.face_id,
            self.boundary_uv_vertices.len(),
            self.interior_uv_vertices.len(),
            self.triangles.len()
        )
    }
}

/// One pre-resolved boundary edge: `(edge_id, reversed, uv_points)`.
type PreEdge = (u64, bool, Vec<[f64; 2]>);

/// One face: `(face_id, boundary, holes, is_planar, mode)`.
/// `mode` is `"coarse"` or `"fine:<edge_length>"`.
type PreFace = (u64, Vec<PreEdge>, Vec<Vec<PreEdge>>, bool, String);

/// Takes the edge by value, so its UV points move into the mesher's input
/// rather than being copied.
fn pre_edge(e: PreEdge) -> SceneFaceEdge {
    SceneFaceEdge {
        edge: None,
        edge_id: e.0,
        reversed: e.1,
        pcurve: None,
        uv_points: e.2,
    }
}

fn parse_mode(mode: &str) -> PyResult<MeshMode> {
    if mode == "coarse" {
        Ok(MeshMode::Coarse)
    } else if let Some(s) = mode.strip_prefix("fine:") {
        let target_edge_length: f64 = s
            .parse()
            .map_err(|e| PyValueError::new_err(format!("invalid fine length: {e}")))?;
        Ok(MeshMode::Fine { target_edge_length })
    } else {
        Err(PyValueError::new_err(format!(
            "invalid mesh mode '{mode}'; use 'coarse' or 'fine:<length>'"
        )))
    }
}

/// Mesh faces from pre-resolved UV boundary loops (empty edge table; yamc owns
/// edge discretization in OCP). Returns one output per input face, in order.
/// The faces are meshed in parallel on ``threads`` threads, or on rayon's
/// global pool when ``threads`` is ``None`` (the default).
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "_mesh_faces_scene_resolved", signature = (faces, tolerance=0.01, angular_tolerance=0.3, threads=None))]
pub fn mesh_faces_scene_resolved(
    py: Python<'_>,
    faces: Vec<PreFace>,
    tolerance: f64,
    angular_tolerance: f64,
    threads: Option<usize>,
) -> PyResult<Vec<SceneFaceOutput>> {
    let scene_faces: Vec<SceneFace> = faces
        .into_iter()
        .map(|(face_id, boundary, holes, is_planar, mode)| {
            Ok(SceneFace {
                face_id,
                boundary: boundary.into_iter().map(pre_edge).collect(),
                holes: holes
                    .into_iter()
                    .map(|h| h.into_iter().map(pre_edge).collect())
                    .collect(),
                is_planar,
                mode: parse_mode(&mode)?,
                boundary_snaps: vec![],
                hole_snaps: vec![],
            })
        })
        .collect::<PyResult<_>>()?;

    let outputs = py
        .detach(|| {
            on_threads(threads, || {
                mesh_faces_scene(vec![], scene_faces, tolerance, angular_tolerance)
            })
        })?
        .map_err(|e| PyRuntimeError::new_err(format!("mesh_faces_scene failed: {e}")))?;

    Ok(outputs
        .into_iter()
        .map(|o| SceneFaceOutput {
            face_id: o.face_id,
            boundary_uv_vertices: o.boundary_uv_vertices,
            interior_uv_vertices: o.interior_uv_vertices,
            triangles: o.triangles,
            num_boundary_vertices: o.num_boundary_vertices,
        })
        .collect())
}

// The "pre-oriented to positive volume" claim below is an INVARIANT yamm
// enforces and re-checks at its own emission boundary (see
// `yamm::volume::VolumeOutput::first_non_positive_tet`), not an incidental
// property: transport reads tet face normals off a fixed face table that only
// points outward for positively oriented tets, and an inverted tet makes the
// element walk pick an entry face as its exit, so unstructured track-length
// tallies read far too low. A violation surfaces here as a
// RuntimeError out of `mesh_solids`. Connectivity then reaches the Arrow file
// unchanged apart from a constant per-solid vertex offset
// (`yamt::mesh::cad_build::flatten_tet_blocks`), so the invariant survives
// export.
/// A solid to tet-mesh: its name, its triangle indices and its target edge
/// length.
type ToMesh = (String, Vec<usize>, f64);
/// A solid that has tets: its triangle indices and those.
type Meshed = (Vec<usize>, Vec<[usize; 4]>);

/// Fill the solids ``to_mesh`` of a surface with tets, conformal with each
/// other, with the tets of the solids already ``meshed`` and with the surface,
/// which is refined to match. ``labels`` gives each triangle's surface.
///
/// Returns ``(vertices, triangles, parent, tets, conform, unmatched)``: the
/// input vertices keep their indices, ``parent`` is the input triangle each
/// triangle is part of, ``tets`` holds each solid's, those of ``to_mesh``
/// first, ``conform`` says what the repair did and ``unmatched`` is how many
/// triangles are not a face of the tets of every solid they bound. The work runs on
/// ``threads`` threads, or all of them when it is ``None``. A solid that
/// cannot be meshed raises an error naming it.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "_tet_mesh_solids", signature = (vertices, triangles, labels, to_mesh, meshed, threads=None))]
#[allow(clippy::type_complexity)]
pub fn tet_mesh_solids(
    py: Python<'_>,
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    labels: Vec<usize>,
    to_mesh: Vec<ToMesh>,
    meshed: Vec<Meshed>,
    threads: Option<usize>,
) -> PyResult<(
    Vec<[f64; 3]>,
    Vec<[usize; 3]>,
    Vec<usize>,
    Vec<Vec<[usize; 4]>>,
    BTreeMap<&'static str, usize>,
    usize,
)> {
    let mut names = Vec::with_capacity(to_mesh.len());
    let mut solids = Vec::with_capacity(to_mesh.len() + meshed.len());
    for (name, surface, target) in to_mesh {
        names.push(name);
        let fill = Fill::ToMesh(target);
        solids.push(Solid { surface, fill });
    }
    for (surface, tets) in meshed {
        let fill = Fill::Meshed(tets);
        solids.push(Solid { surface, fill });
    }
    let out = py
        .detach(|| {
            on_threads(threads, || {
                mesh_solids(&vertices, &triangles, &labels, &solids)
            })
        })?
        .map_err(|(solid, e)| {
            let name = &names[solid];
            PyRuntimeError::new_err(format!(
                "volume '{name}' could not be tet-meshed: {e}. To keep the rest, leave '{name}' \
                 out of the volumes to tet-mesh, so it is meshed surface-only"
            ))
        })?;
    let c = out.conform;
    let conform = BTreeMap::from([
        ("edges_split", c.edges_split),
        ("cones", c.cones),
        ("surface_triangles_refined", c.surface_triangles_refined),
        ("conflicts", c.conflicts),
        ("skipped_solids", c.skipped_solids),
        ("reverted", c.reverted as usize),
        ("patches_adopted", c.patches_adopted),
    ]);
    Ok((
        out.vertices,
        out.triangles,
        out.parent,
        out.tets,
        conform,
        out.unmatched,
    ))
}
