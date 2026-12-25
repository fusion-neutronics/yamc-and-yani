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

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use super::cad::on_threads;
use yamm::mesher::{mesh_faces_scene, MeshMode, SceneFace, SceneFaceEdge};
use yamm::volume::conform::{make_conformal, SolidTets};
use yamm::volume::{mesh_volume, VolumeInput};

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
// RuntimeError out of `mesh_volume`. Connectivity then reaches the Arrow file
// unchanged apart from a constant per-solid vertex offset
// (`yamt::mesh::cad_build::flatten_tet_blocks`), so the invariant survives
// export.
/// Tetrahedralize a solid from its conformal boundary surface mesh.
/// Returns `(interior_vertices, tetrahedra)`. Boundary vertices are
/// preserved exactly (tet indices `0..len(boundary_vertices)` reference them,
/// `>=` reference the returned interior vertices), and tets are pre-oriented
/// to positive volume - so no winding swap or face remapping is needed. The
/// work runs on ``threads`` threads, or on rayon's global pool when
/// ``threads`` is ``None`` (the default).
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "_mesh_volume_rs", signature = (boundary_vertices, boundary_triangles, target_edge_length, threads=None))]
pub fn mesh_volume_rs(
    py: Python<'_>,
    boundary_vertices: Vec<[f64; 3]>,
    boundary_triangles: Vec<[usize; 3]>,
    target_edge_length: f64,
    threads: Option<usize>,
) -> PyResult<(Vec<[f64; 3]>, Vec<[usize; 4]>)> {
    let input = VolumeInput {
        boundary_vertices,
        boundary_triangles,
        target_edge_length,
    };
    let out = py
        .detach(|| on_threads(threads, || mesh_volume(&input)))?
        .map_err(|e| PyRuntimeError::new_err(format!("mesh_volume failed: {e}")))?;
    Ok((out.interior_vertices, out.tetrahedra))
}

/// Split the long edges of the surface bounding the tet-meshed ``solids``
/// before they are meshed. Each solid is ``(its triangle indices, its target
/// edge length)``; ``groups`` labels each triangle's surface, and edges are
/// only flipped within one. Returns the new ``(vertices, triangles,
/// parent)``: the input vertices keep their indices, and ``parent`` is the
/// input triangle each output triangle takes its surface from.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "_refine_tet_boundary")]
pub fn refine_tet_boundary(
    py: Python<'_>,
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    groups: Vec<usize>,
    solids: Vec<(Vec<usize>, f64)>,
) -> PyResult<(Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<usize>)> {
    let bad = |m: String| Err(pyo3::exceptions::PyValueError::new_err(m));
    if triangles.len() != groups.len() {
        return bad(format!(
            "{} triangles but {} groups",
            triangles.len(),
            groups.len()
        ));
    }
    if let Some(t) = triangles
        .iter()
        .find(|t| t.iter().any(|&v| v >= vertices.len()))
    {
        return bad(format!(
            "triangle {t:?} indexes past the {} vertices",
            vertices.len()
        ));
    }
    if let Some(t) = solids
        .iter()
        .flat_map(|s| &s.0)
        .find(|&&t| t >= triangles.len())
    {
        return bad(format!(
            "solid triangle {t} is past the {} triangles",
            triangles.len()
        ));
    }
    if let Some((_, target)) = solids.iter().find(|s| s.1.is_nan() || s.1 <= 0.0) {
        return bad(format!(
            "target edge lengths must be positive, got {target}"
        ));
    }
    Ok(
        py.detach(|| {
            yamm::volume::refine_solid_boundaries(&vertices, &triangles, &groups, &solids)
        }),
    )
}

/// One solid for [`conform_tet_meshes`]: `(surface triangle indices, tets)`.
type ConformSolid = (Vec<usize>, Vec<[usize; 4]>);

/// Make per-solid tet meshes conformal with each other and with their surface.
///
/// ``vertices`` is the shared vertex array, ``surface`` the surface triangles
/// bounding the tet-meshed solids (over ``vertices``), and ``solids`` one
/// ``(surface triangle indices, tets)`` pair per solid. Returns the refined
/// surface triangles, the index in ``surface`` each came from, the solids with
/// their refined surface lists and repaired tets, and
/// ``(edges_split, cones, surface_triangles_refined, conflicts, skipped_solids,
/// reverted, patches_adopted)``. ``labels``, one per surface triangle (its CAD
/// face), lets a flat patch of one face that a solid's tets triangulate their
/// own way take that triangulation whole; a ``surface`` index can then be
/// missing from the returned origins, its triangle gone into the patch.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "_conform_tet_meshes", signature = (vertices, surface, solids, labels=None))]
pub fn conform_tet_meshes(
    py: Python<'_>,
    vertices: Vec<[f64; 3]>,
    surface: Vec<[usize; 3]>,
    solids: Vec<ConformSolid>,
    labels: Option<Vec<usize>>,
) -> (
    Vec<[usize; 3]>,
    Vec<usize>,
    Vec<ConformSolid>,
    (usize, usize, usize, usize, usize, bool, usize),
) {
    py.detach(|| {
        let mut surface = surface;
        let mut parent: Vec<usize> = (0..surface.len()).collect();
        let mut solids: Vec<SolidTets> = solids
            .into_iter()
            .map(|(surface, tets)| SolidTets { tets, surface })
            .collect();
        let st = make_conformal(
            &vertices,
            &mut surface,
            &mut parent,
            &mut solids,
            labels.as_deref(),
        );
        (
            surface,
            parent,
            solids.into_iter().map(|s| (s.surface, s.tets)).collect(),
            (
                st.edges_split,
                st.cones,
                st.surface_triangles_refined,
                st.conflicts,
                st.skipped_solids,
                st.reverted,
                st.patches_adopted,
            ),
        )
    })
}
