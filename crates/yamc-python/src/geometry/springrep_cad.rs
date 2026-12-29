//! CAD meshing: springrep reads and imprints, transport-mesher meshes.
//!
//! springrep, a CAD kernel written in Rust, reads a STEP file, tags its solids and imprints them
//! so that touching solids share their contact faces. transport-mesher, the mesher yamc shares with
//! cad-to-dagmc, then meshes each face once in its parameter plane from springrep's geometry:
//! every edge is sampled once for all the faces on it, whichever solid they bound, so the mesh is
//! watertight and touching solids conformal. A plane is meshed from its boundary alone and a
//! curved face is refined to a size field worked out from its surface's curvature. The mesh is
//! then checked against the exact CAD and for solids that overlap, and written through the same
//! Arrow writer as every other CAD mesh.
//!
//! springrep works in millimetres and yamc in centimetres. `cm_per_file_mm` says how many cm a
//! millimetre of the file is: 0.1 for a STEP file read as it is, and the unit the model was
//! drawn in for a cadquery assembly, whose STEP export writes the numbers it was drawn with as
//! millimetres.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use springrep::geom::{Curve, Surface};
use springrep::math::Vec3;
use springrep::mesh::{edge_params, MeshOptions};
use springrep::rays::Rays;
use springrep::topo::{Brep, EdgeId, FaceId};
use springrep::{boolean, measure, step};
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

/// How far apart, in the file's millimetres, two solids' faces may lie and still be imprinted as
/// one: solids modelled separately each carry their own fit of the surface they share. Fits of one
/// profile lie up to a few 1e-5 apart, and no layer that is meant to be there is this thin.
const CONTACT_TOLERANCE: f64 = 1e-4;
use transport_mesher::mesher::{mesh_faces_scene, MeshMode, SceneFace, SceneFaceEdge};
use yamt::mesh::face_volumes::{FaceVolumeMesh, FaceVolumeStats};

use super::cad::{assemble_face_meshes, cad_mesh_to_arrow, on_threads};

/// A face whose facets fold against its CAD surface is meshed again at half its tolerances, this
/// many times at most: down to a sixteenth of the tolerances asked for.
const FOLD_REFINEMENTS: usize = 4;

/// A solid whose curved faces are meshed at different values is meshed no coarser than this
/// fraction of 3V/A (a measure of its thickness), so its own facets cannot sag through a thin
/// wall toward its finer ones; a solid too thin for that takes the finest values of its curved
/// faces.
const THIN_WALL_FRACTION: f64 = 0.02;

/// The welds of the surface assembler: the copies two faces hold of a point on their common edge
/// merge within the first fraction of the model's extent, and two vertices of one face (on its
/// seam or at a pole) within the third. Triangles whose squared cross product is below the second
/// are dropped.
const WELD_REL_TOL: f64 = 1e-6;
const MIN_TRI_CROSS_SQ: f64 = 1e-24;
const SEAM_WELD_REL_TOL: f64 = 1e-9;

/// The most grid columns (or rows) a curved face gets, and the samples of its surface each way
/// its spacing is worked out from.
const MAX_GRID: usize = 256;
const SPACING_SAMPLES: usize = 16;
/// Points along each arc of edge between two mesh vertices, for the sliver between the arc and
/// its chord. The sliver is close to a parabolic segment, whose area this resolves to about 1e-3
/// of itself, far inside the mesh error.
const ARC_SAMPLES: usize = 8;
/// How far (relative to the model's size) a mesh vertex may lie from the edge point it was meshed
/// at: the point comes back from the face's surface at its parameters, not from the curve.
const EDGE_MATCH_REL_TOL: f64 = 1e-5;

/// How each solid of the file is tagged.
enum Tags {
    /// The name of the product that holds it.
    Names,
    /// The name of the assembly instance that places it.
    Instances,
    /// The name of the material the file gives it.
    Materials,
    /// One tag per solid, in file order.
    Given(Vec<String>),
}

/// One yamc face: a face of a part, meshed once, with the solids it bounds.
struct MeshFace {
    part: usize,
    face: FaceId,
    /// Each solid it bounds (1-based) with whether its triangles, wound along the surface's
    /// parametric normal, point into that solid.
    owners: Vec<(u32, bool)>,
    planar: bool,
    /// Its CAD area, cm².
    area: f64,
}

/// The faces and edges of the imprinted parts, numbered for meshing.
struct Topology {
    /// Indexed by yamc face id less one.
    faces: Vec<MeshFace>,
    /// `[part][face index]`: the yamc face id (1-based) of each face of each part. Both faces of
    /// a contact have the first's.
    face_of: Vec<Vec<u32>>,
    /// `[part][edge index]`: the edge's class. The edges a contact pairs are one class, sampled
    /// once.
    class_of: Vec<Vec<usize>>,
    /// The edge each class is sampled on.
    classes: Vec<(usize, EdgeId)>,
}

/// The surface mesh of the parts, in cm.
struct SurfaceMesh {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    triangle_face_ids: Vec<u32>,
    triangle_surface_ids: Vec<u32>,
    face_surface_ids: Vec<(u32, u32)>,
    /// The parameters each edge class was sampled at, which are its mesh vertices.
    edge_params: Vec<Vec<f64>>,
}

/// What keeping each curved face's volume did: [`FaceVolumeStats`], the edges whose samples could
/// not be matched to a chain of mesh vertices, the faces springrep could not integrate, and the
/// time it took.
struct FaceVolumeReport {
    stats: FaceVolumeStats,
    edges_unmatched: usize,
    faces_integration_failed: usize,
    seconds: f64,
}

/// An edge class whose mesh vertices were found: they move along it, and its arcs close each
/// face's boundary off to the CAD.
struct CadEdge<'a> {
    curve: &'a Curve,
    params: &'a [f64],
    chain: Vec<u32>,
    faces: Vec<u32>,
    index: usize,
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
    parts: Vec<Brep>,
    contacts: Vec<boolean::Contact>,
    tags: Vec<String>,
    cm_per_file_mm: f64,
    imprinted: bool,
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
        positive(cm_per_file_mm, "cm_per_file_mm")?;
        let tags = if let Ok(mode) = material_tags.extract::<String>() {
            match mode.as_str() {
                "step_names" => Tags::Names,
                "step_instances" => Tags::Instances,
                "step_materials" => Tags::Materials,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "material_tags must be 'step_names', 'step_instances', 'step_materials' \
                         or a list, got {other:?}"
                    )));
                }
            }
        } else {
            Tags::Given(material_tags.extract::<Vec<String>>()?)
        };
        let step = step.to_vec();
        py.detach(|| {
            let (parts, tags) = read(&step, &tags)?;
            let (parts, contacts) = if imprint && parts.len() > 1 {
                let refs: Vec<_> = parts.iter().collect();
                let glue = boolean::Glue::Partial;
                // The tolerant imprint refuses some models the exact one takes, such as one
                // where a face with a seam would have to move.
                let imprinted = boolean::imprint_within(&refs, glue, CONTACT_TOLERANCE)
                    .or_else(|_| boolean::imprint(&refs, glue))
                    .map_err(springrep_error)?;
                (imprinted.parts, imprinted.contacts)
            } else {
                (parts, Vec::new())
            };
            Ok(SpringrepModel {
                parts,
                contacts,
                tags,
                cm_per_file_mm,
                imprinted: imprint,
            })
        })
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
    ///     overlaps (str): ``"error"`` and ``"smaller_wins"`` look for solids whose meshes
    ///         overlap deeper than their facetings explain (twice the larger deflection of the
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
    ///     dict: ``overlaps`` (``(solid_a, solid_b, depth_cm, exposure)``, 1-based, deeper than
    ///     allowed), ``smaller_wins`` (``(low, high)`` pairs, ``high`` taking the overlap) with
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
        let n = self.parts.len();
        for (values, name) in [
            (&tolerance, "tolerance"),
            (&angular_tolerance, "angular_tolerance"),
        ] {
            if values.len() != n {
                return Err(PyValueError::new_err(format!(
                    "{} {name} values for {n} solids",
                    values.len()
                )));
            }
            for &v in values {
                positive(v, name)?;
            }
        }
        if !matches!(overlaps, "error" | "smaller_wins" | "ignore") {
            return Err(PyValueError::new_err(format!(
                "overlaps must be 'error', 'smaller_wins' or 'ignore', got {overlaps:?}"
            )));
        }
        if self.imprinted && (overlaps == "smaller_wins" || contact_tolerance.is_some()) {
            return Err(PyValueError::new_err(
                "overlaps='smaller_wins' and contact_tolerance need a model that is not imprinted",
            ));
        }
        if let Some(c) = contact_tolerance
            && !(c >= 0.0 && c.is_finite())
        {
            return Err(PyValueError::new_err(format!(
                "contact_tolerance must be a non-negative distance, got {c}"
            )));
        }
        let overlaps = overlaps.to_string();
        let meshed = py.detach(|| {
            on_threads(threads, || {
                self.mesh_and_check(
                    &tolerance,
                    &angular_tolerance,
                    &overlaps,
                    contact_tolerance,
                    fidelity_check,
                    preserve_face_volumes,
                )
            })
        })??;
        let out = PyDict::new(py);
        out.set_item("overlaps", &meshed.overlaps)?;
        out.set_item("smaller_wins", &meshed.smaller_wins)?;
        out.set_item("smaller_wins_lines", &meshed.smaller_wins_lines)?;
        out.set_item("problems", &meshed.problems)?;
        out.set_item("folds_refined", meshed.folds_refined)?;
        match &meshed.face_volumes {
            Some(r) => {
                let d = PyDict::new(py);
                let st = &r.stats;
                for (key, n) in [
                    ("edges_moved", st.edges_moved),
                    ("edges_capped", st.edges_capped),
                    ("edges_unmatched", r.edges_unmatched),
                    ("faces_moved", st.faces_moved),
                    ("faces_capped", st.faces_capped),
                    ("faces_no_interior", st.faces_no_interior),
                    ("faces_unmatched", st.faces_unmatched),
                    ("faces_integration_failed", r.faces_integration_failed),
                ] {
                    d.set_item(key, n)?;
                }
                d.set_item("seconds", r.seconds)?;
                out.set_item("face_volumes", d)?;
            }
            None => out.set_item("face_volumes", py.None())?,
        }
        out.set_item("contact_tolerance", meshed.contact_tolerance)?;
        if !meshed.overlaps.is_empty() {
            out.set_item("arrow", py.None())?;
            return Ok(out);
        }
        let boundary = resolve_boundary_tags(boundary_tags, &meshed)?;
        let Meshed {
            mesh,
            solid_faces,
            face_solid_reversed,
            smaller_wins,
            volume_measures,
            separated,
            contact_tolerance,
            ..
        } = meshed;
        let arrow = cad_mesh_to_arrow(
            py,
            None,
            mesh.vertices,
            mesh.triangles,
            mesh.triangle_surface_ids,
            mesh.triangle_face_ids.iter().map(|&f| f as i64).collect(),
            solid_faces,
            self.tags.clone(),
            mesh.face_surface_ids
                .iter()
                .map(|&(f, s)| (f as i64, s))
                .collect(),
            face_solid_reversed,
            vec![],
            boundary,
            self.imprinted,
            contact_tolerance,
            smaller_wins,
            volume_measures,
            separated,
        )?;
        out.set_item("arrow", arrow)?;
        Ok(out)
    }
}

/// What [`SpringrepModel::mesh_and_check`] gives back.
struct Meshed {
    mesh: SurfaceMesh,
    solid_faces: Vec<(u32, Vec<i64>)>,
    face_solid_reversed: HashMap<(u32, i64), bool>,
    /// Faces only one solid has: the model's outer shell.
    exterior_faces: BTreeSet<u32>,
    /// Overlaps refused, deeper than allowed: none when they are resolved or ignored.
    overlaps: Vec<(u32, u32, f64, f64)>,
    smaller_wins: Vec<(u32, u32)>,
    smaller_wins_lines: Vec<String>,
    volume_measures: Option<Vec<f64>>,
    separated: Vec<(u32, u32)>,
    contact_tolerance: Option<f64>,
    problems: Vec<String>,
    folds_refined: usize,
    /// What keeping the face volumes did on the last meshing, when it was on.
    face_volumes: Option<FaceVolumeReport>,
}

impl SpringrepModel {
    fn mesh_and_check(
        &self,
        tolerance: &[f64],
        angular_tolerance: &[f64],
        overlaps: &str,
        contact_tolerance: Option<f64>,
        fidelity_check: bool,
        preserve_face_volumes: bool,
    ) -> PyResult<Meshed> {
        let topo = self.topology();
        let (lin, ang) = self.cap_thin_solids(&topo, tolerance, angular_tolerance);
        // A face two solids share is meshed at the finer of their values, the deflection and
        // the angle each on its own.
        let mut face_tol: Vec<(f64, f64)> = topo
            .faces
            .iter()
            .map(|f| {
                f.owners
                    .iter()
                    .fold((f64::INFINITY, f64::INFINITY), |(l, a), &(s, _)| {
                        (l.min(lin[s as usize - 1]), a.min(ang[s as usize - 1]))
                    })
            })
            .collect();
        // A face whose facets fold against its CAD surface is meshed again at half its
        // tolerances, a fixed number of times, so the same inputs always give the same mesh.
        let mut folds_refined = 0;
        let mut refinement = 0;
        let mut face_volumes = None;
        let (mesh, folds) = loop {
            let mut mesh = self.mesh_surfaces(&topo, &face_tol)?;
            if preserve_face_volumes {
                face_volumes = Some(self.preserve_face_volumes(&topo, &mut mesh, &face_tol)?);
            }
            let folds = self.find_folds(&topo, &mesh);
            if folds.is_empty() || refinement == FOLD_REFINEMENTS {
                break (mesh, folds);
            }
            for &f in folds.keys() {
                let (l, a) = face_tol[f as usize - 1];
                face_tol[f as usize - 1] = (0.5 * l, 0.5 * a);
            }
            folds_refined += folds.len();
            refinement += 1;
        };

        let mut solid_faces: Vec<(u32, Vec<i64>)> = (1..=self.parts.len() as u32)
            .map(|s| (s, Vec::new()))
            .collect();
        let mut face_solid_reversed = HashMap::new();
        for (i, f) in topo.faces.iter().enumerate() {
            let fid = i as i64 + 1;
            for &(s, flip) in &f.owners {
                solid_faces[s as usize - 1].1.push(fid);
                face_solid_reversed.insert((s, fid), flip);
            }
        }
        let exterior_faces = topo
            .faces
            .iter()
            .enumerate()
            .filter(|(_, f)| f.owners.len() == 1)
            .map(|(i, _)| i as u32 + 1)
            .collect();
        let solids = solid_triangles(&mesh, &solid_faces);

        let mut problems = Vec::new();
        if fidelity_check {
            problems.extend(self.check_fidelity(
                &topo,
                &mesh,
                &solid_faces,
                &face_solid_reversed,
                &lin,
            ));
            problems.extend(self.check_self_crossing(&mesh, &solids, &ang));
            problems.extend(self.describe_folds(&folds, &face_tol, &solid_faces));
        }

        // Two facetings of one CAD surface each stay within the coarser of their chordal
        // deflections of it, so they sit at most twice that apart. An overlap between two solids
        // deeper than that is in the CAD, unless the caller accepts slack up to the contact
        // tolerance.
        let largest = lin.iter().copied().fold(0.0, f64::max);
        let contact = (!self.imprinted).then(|| contact_tolerance.unwrap_or(2.0 * largest));
        let mut found: Vec<(u32, u32, f64, f64)> = Vec::new();
        if overlaps != "ignore" && solids.len() > 1 {
            let (depth, per_solid) = match contact_tolerance {
                None => (
                    2.0 * lin.iter().copied().fold(f64::INFINITY, f64::min),
                    true,
                ),
                Some(c) => (c, false),
            };
            found =
                transport_mesher::overlap::find_solid_overlaps(&mesh.vertices, &solids, &[], depth)
                    .into_iter()
                    .filter(|o| {
                        !per_solid || o.max_depth > 2.0 * lin[o.solid_a - 1].max(lin[o.solid_b - 1])
                    })
                    .map(|o| (o.solid_a as u32, o.solid_b as u32, o.max_depth, o.exposure))
                    .collect();
        }
        let (mut smaller_wins, mut smaller_wins_lines, mut volume_measures) =
            (Vec::new(), Vec::new(), None);
        if overlaps == "smaller_wins" && !found.is_empty() {
            let (pairs, measures, lines) = self.resolve_smaller_wins(
                &mesh,
                &solids,
                &solid_faces,
                &face_solid_reversed,
                &found,
                contact.expect("smaller_wins needs a model that is not imprinted"),
            );
            smaller_wins = pairs;
            volume_measures = Some(measures);
            smaller_wins_lines = lines;
            found.clear();
        }
        let separated = match contact {
            Some(c) if solids.len() > 1 => self.find_separated(&mesh, &solids, c),
            _ => Vec::new(),
        };
        Ok(Meshed {
            mesh,
            solid_faces,
            face_solid_reversed,
            exterior_faces,
            overlaps: found,
            smaller_wins,
            smaller_wins_lines,
            volume_measures,
            separated,
            contact_tolerance: contact,
            problems,
            folds_refined,
            face_volumes,
        })
    }

    /// Number the faces and edges: one yamc face for both faces of a contact, and one edge class
    /// for the edges a contact pairs.
    fn topology(&self) -> Topology {
        let mut offset = vec![0];
        for part in &self.parts {
            offset.push(offset[offset.len() - 1] + part.edge_ids().count());
        }
        fn find(root: &mut [usize], mut i: usize) -> usize {
            while root[i] != i {
                root[i] = root[root[i]];
                i = root[i];
            }
            i
        }
        let mut root: Vec<usize> = (0..offset[offset.len() - 1]).collect();
        let mut twin = HashMap::new();
        for c in &self.contacts {
            twin.insert((c.b.0, c.b.1.index()), (c.a.0, c.a.1));
            for (ea, eb) in &c.edges {
                let x = find(&mut root, offset[c.a.0] + ea.index());
                let y = find(&mut root, offset[c.b.0] + eb.index());
                root[x.max(y)] = x.min(y);
            }
        }
        let mut class_index: HashMap<usize, usize> = HashMap::new();
        let mut classes = Vec::new();
        let mut class_of = Vec::new();
        for (p, part) in self.parts.iter().enumerate() {
            let mut of = Vec::new();
            for e in part.edge_ids() {
                let r = find(&mut root, offset[p] + e.index());
                let k = *class_index.entry(r).or_insert_with(|| {
                    classes.push((p, e));
                    classes.len() - 1
                });
                of.push(k);
            }
            class_of.push(of);
        }
        let cm2 = self.cm_per_file_mm * self.cm_per_file_mm;
        let mut faces: Vec<MeshFace> = Vec::new();
        let mut face_of: Vec<Vec<u32>> = Vec::new();
        for (p, part) in self.parts.iter().enumerate() {
            let sid = p as u32 + 1;
            let mut of = vec![0; part.face_count()];
            for f in part.face_ids() {
                let face = part.face(f);
                if let Some(&(ap, af)) = twin.get(&(p, f.index())) {
                    // The triangles are wound along the first face's parametric normal, which
                    // points into this solid exactly where it points out of the first.
                    let id = face_of[ap][af.index()];
                    let first = self.parts[ap].face(af).reversed;
                    faces[id as usize - 1].owners.push((sid, !first));
                    of[f.index()] = id;
                    continue;
                }
                faces.push(MeshFace {
                    part: p,
                    face: f,
                    owners: vec![(sid, face.reversed)],
                    planar: matches!(face.surface, Surface::Plane(_)),
                    area: measure::face_area(part, f) * cm2,
                });
                of[f.index()] = faces.len() as u32;
            }
            face_of.push(of);
        }
        Topology {
            faces,
            face_of,
            class_of,
            classes,
        }
    }

    /// The deflection and angle of each solid, with every solid whose curved faces are meshed at
    /// different values held to a fraction of its thickness (see [`THIN_WALL_FRACTION`]).
    fn cap_thin_solids(&self, topo: &Topology, lin: &[f64], ang: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut lin, mut ang) = (lin.to_vec(), ang.to_vec());
        let cm3 = self.cm_per_file_mm.powi(3);
        let mut thickness: HashMap<usize, f64> = HashMap::new();
        let mut changed = true;
        while changed {
            changed = false;
            for s in 0..self.parts.len() {
                let sid = s as u32 + 1;
                let mut curved: Vec<(f64, f64)> = Vec::new();
                let mut area = 0.0;
                for f in topo
                    .faces
                    .iter()
                    .filter(|f| f.owners.iter().any(|o| o.0 == sid))
                {
                    area += f.area;
                    if f.planar {
                        continue;
                    }
                    let v = f
                        .owners
                        .iter()
                        .fold((f64::INFINITY, f64::INFINITY), |(l, a), o| {
                            (l.min(lin[o.0 as usize - 1]), a.min(ang[o.0 as usize - 1]))
                        });
                    if !curved.contains(&v) {
                        curved.push(v);
                    }
                }
                if curved.len() < 2 {
                    continue;
                }
                let t = *thickness.entry(s).or_insert_with(|| {
                    3.0 * (measure::volume(&self.parts[s]) * cm3).abs() / area.max(1e-300)
                });
                let cap = THIN_WALL_FRACTION * t;
                let finest = curved.iter().map(|v| v.0).fold(f64::INFINITY, f64::min);
                let capped = if cap > finest {
                    (lin[s].min(cap), ang[s])
                } else {
                    (
                        lin[s].min(finest),
                        curved.iter().map(|v| v.1).fold(ang[s], f64::min),
                    )
                };
                if capped != (lin[s], ang[s]) {
                    (lin[s], ang[s]) = capped;
                    changed = true;
                }
            }
        }
        (lin, ang)
    }

    /// Mesh every face at its `(deflection cm, angle)` and weld the faces into one surface.
    fn mesh_surfaces(&self, topo: &Topology, face_tol: &[(f64, f64)]) -> PyResult<SurfaceMesh> {
        // An edge is sampled once for every face on it, at the finest of their values.
        let mut edge_tol = vec![(f64::INFINITY, f64::INFINITY); topo.classes.len()];
        for (p, part) in self.parts.iter().enumerate() {
            for f in part.face_ids() {
                let (l, a) = face_tol[topo.face_of[p][f.index()] as usize - 1];
                for &lp in &part.face(f).loops {
                    for &c in &part.lp(lp).coedges {
                        let t = &mut edge_tol[topo.class_of[p][part.coedge(c).edge.index()]];
                        *t = (t.0.min(l), t.1.min(a));
                    }
                }
            }
        }
        let params: Vec<Vec<f64>> = topo
            .classes
            .par_iter()
            .zip(&edge_tol)
            .map(|(&(p, e), &(l, a))| {
                let edge = self.parts[p].edge(e);
                match &edge.curve {
                    Some(curve) if l.is_finite() => {
                        let lin =
                            (l / self.cm_per_file_mm).min(a * tightest_radius(curve, edge.range));
                        edge_params(curve, edge.range.0, edge.range.1, &MeshOptions::new(lin, a))
                    }
                    _ => Vec::new(),
                }
            })
            .collect();

        let (scene, scales): (Vec<SceneFace>, Vec<[f64; 2]>) = topo
            .faces
            .par_iter()
            .enumerate()
            .map(|(i, f)| self.scene_face(topo, &params, i as u64 + 1, f, face_tol[i]))
            .unzip();
        // The tolerances are the mesher's for the edges it samples itself, and it samples none.
        let outputs = mesh_faces_scene(vec![], scene, 1.0, 1.0).map_err(|e| {
            PyValueError::new_err(format!("transport-mesher could not mesh a face: {e}"))
        })?;

        let per_face: Vec<(u32, Vec<[f64; 3]>, Vec<[u32; 3]>)> = outputs
            .into_par_iter()
            .map(|o| {
                let i = o.face_id as usize - 1;
                let f = &topo.faces[i];
                let surface = &self.parts[f.part].face(f.face).surface;
                let [su, sv] = scales[i];
                let verts: Vec<[f64; 3]> = o
                    .boundary_uv_vertices
                    .iter()
                    .chain(&o.interior_uv_vertices)
                    .map(|&[u, v]| self.at(surface, u * su, v * sv))
                    .collect();
                let tris: Vec<[u32; 3]> = o
                    .triangles
                    .iter()
                    .filter(|t| cross_sq(&verts, t) >= MIN_TRI_CROSS_SQ)
                    .map(|t| t.map(|k| k as u32))
                    .collect();
                (o.face_id as u32, verts, tris)
            })
            .filter(|(_, _, t)| !t.is_empty())
            .collect();
        let (vertices, triangles, triangle_face_ids, triangle_surface_ids, face_surface_ids) =
            assemble_face_meshes(per_face, WELD_REL_TOL, MIN_TRI_CROSS_SQ, SEAM_WELD_REL_TOL)?;
        Ok(SurfaceMesh {
            vertices,
            triangles,
            triangle_face_ids,
            triangle_surface_ids,
            face_surface_ids,
            edge_params: params,
        })
    }

    /// Move the vertices of `mesh` so each curved face encloses the volume of its CAD face,
    /// without adding a triangle.
    ///
    /// A chordal mesh inscribes a curved surface, so a curved solid comes out a few percent small,
    /// and a flux through it low by as much. First the vertices inside each curved edge move
    /// along its outward principal normal, all by one distance, until the polyline cuts off the
    /// arc's area; then those inside each curved face move along their normal, until its facets
    /// enclose what springrep's [`measure::face_volume`] gives, measured against the arcs its
    /// boundary spans. A vertex moves for every face it is on, so the mesh stays watertight and
    /// conformal, and none moves further than the deflection its face or edge was meshed at.
    fn preserve_face_volumes(
        &self,
        topo: &Topology,
        mesh: &mut SurfaceMesh,
        face_tol: &[(f64, f64)],
    ) -> PyResult<FaceVolumeReport> {
        let start = Instant::now();
        let err = |e: String| PyValueError::new_err(format!("keeping the face volumes: {e}"));
        let mut fvm = FaceVolumeMesh::new(
            mesh.vertices.clone(),
            &mesh.triangles,
            &mesh.triangle_face_ids,
        )
        .map_err(err)?;
        let curved: Vec<u32> = fvm
            .faces()
            .iter()
            .copied()
            .filter(|&f| !topo.faces[f as usize - 1].planar)
            .collect();
        let (mut edges_unmatched, mut faces_integration_failed) = (0, 0);
        if !curved.is_empty() {
            let s = self.cm_per_file_mm;
            let cm = |p: Vec3| [p.x * s, p.y * s, p.z * s];

            // The edge classes of every face next to a curved one, with the faces each bounds. A
            // seam, which bounds its face on both sides, lies inside it and stays put.
            let mut on: BTreeMap<usize, (Vec<u32>, bool)> = BTreeMap::new();
            for fid in fvm.neighbours(&curved) {
                let f = &topo.faces[fid as usize - 1];
                let part = &self.parts[f.part];
                for &lp in &part.face(f.face).loops {
                    for &c in &part.lp(lp).coedges {
                        let k = topo.class_of[f.part][part.coedge(c).edge.index()];
                        let (faces, seam) = on.entry(k).or_default();
                        if faces.contains(&fid) {
                            *seam = true;
                        } else {
                            faces.push(fid);
                        }
                    }
                }
            }

            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for p in &mesh.vertices {
                for i in 0..3 {
                    lo[i] = lo[i].min(p[i]);
                    hi[i] = hi[i].max(p[i]);
                }
            }
            let size = (0..3).map(|i| (hi[i] - lo[i]).powi(2)).sum::<f64>().sqrt();
            let tol = EDGE_MATCH_REL_TOL * size;
            let mut edges: Vec<CadEdge> = Vec::new();
            let mut by_chain: HashMap<Vec<u32>, usize> = HashMap::new();
            for (k, (faces, seam)) in on {
                let (p, e) = topo.classes[k];
                let params = &mesh.edge_params[k];
                let Some(curve) = &self.parts[p].edge(e).curve else {
                    continue;
                };
                if seam || params.len() < 2 {
                    continue;
                }
                let points: Vec<[f64; 3]> = params.iter().map(|&t| cm(curve.eval(t))).collect();
                let Some(chain) = match_chain(&fvm, &faces, &points, tol) else {
                    edges_unmatched += 1;
                    continue;
                };
                // Without the imprint, two solids that touch have an edge each where they meet,
                // and the weld can give both the same vertices: those are one edge here.
                let reversed: Vec<u32> = chain.iter().rev().copied().collect();
                if let Some(&i) = by_chain.get(&chain).or_else(|| by_chain.get(&reversed)) {
                    for f in faces {
                        if !edges[i].faces.contains(&f) {
                            edges[i].faces.push(f);
                        }
                    }
                    continue;
                }
                by_chain.insert(chain.clone(), edges.len());
                edges.push(CadEdge {
                    curve,
                    params,
                    chain,
                    faces,
                    index: 0,
                });
            }

            for e in &mut edges {
                let arcs = e
                    .params
                    .windows(2)
                    .map(|w| {
                        (0..=ARC_SAMPLES)
                            .map(|j| {
                                cm(e.curve
                                    .eval(w[0] + (w[1] - w[0]) * j as f64 / ARC_SAMPLES as f64))
                            })
                            .collect()
                    })
                    .collect();
                e.index = fvm.add_edge(e.chain.clone(), arcs).map_err(err)?;
            }
            for e in &edges {
                if matches!(e.curve, Curve::Line(_)) || e.chain.len() < 3 {
                    continue;
                }
                let outward: Vec<Option<[f64; 3]>> = e.params[1..e.params.len() - 1]
                    .iter()
                    .map(|&t| outward(e.curve, t))
                    .collect();
                let cap = e
                    .faces
                    .iter()
                    .map(|&f| face_tol[f as usize - 1].0)
                    .fold(f64::INFINITY, f64::min);
                fvm.move_edge(e.index, &e.faces, &outward, cap)
                    .map_err(err)?;
            }

            for &fid in &curved {
                let Some(apex) = fvm.face_apex(fid).map_err(err)? else {
                    continue;
                };
                let f = &topo.faces[fid as usize - 1];
                let part = &self.parts[f.part];
                let apex = Vec3::new(apex[0] / s, apex[1] / s, apex[2] / s);
                // springrep takes the volume about the face's outward normal; the triangles are
                // wound along the surface's parametric normal, which a reversed face points
                // against.
                let mut volume = measure::face_volume(part, f.face, apex) * s * s * s;
                if part.face(f.face).reversed {
                    volume = -volume;
                }
                if !volume.is_finite() {
                    faces_integration_failed += 1;
                    continue;
                }
                fvm.move_face(volume, face_tol[fid as usize - 1].0)
                    .map_err(err)?;
            }
            mesh.vertices = fvm.vertices().to_vec();
        }
        Ok(FaceVolumeReport {
            stats: fvm.stats().clone(),
            edges_unmatched,
            faces_integration_failed,
            seconds: start.elapsed().as_secs_f64(),
        })
    }

    /// The point of `surface` at `(u, v)`, in cm.
    fn at(&self, surface: &Surface, u: f64, v: f64) -> [f64; 3] {
        let p = surface.eval(u, v);
        let s = self.cm_per_file_mm;
        [p.x * s, p.y * s, p.z * s]
    }

    /// A face for transport-mesher, with the scale of each parameter its points are given in.
    ///
    /// The loops are polylines in the face's parameter plane, each edge at the parameters its
    /// class was sampled at, so every face on an edge meets the others on the same points. A
    /// plane needs nothing more. A curved face gets a grid of points inside it at the spacing its
    /// surface needs (see [`spacing`]), clear of its loops, and its parameters are given in units
    /// of that spacing, so the triangulation of the loops and the grid is as even on the surface
    /// as it is in the plane. An edge with no curve is a pole, all of it one point: it is laid
    /// along its side of the plane at the same spacing, so the grid's columns run into it.
    fn scene_face(
        &self,
        topo: &Topology,
        params: &[Vec<f64>],
        face_id: u64,
        f: &MeshFace,
        (lin, ang): (f64, f64),
    ) -> (SceneFace, [f64; 2]) {
        let part = &self.parts[f.part];
        let face = part.face(f.face);
        let mut wires: Vec<Vec<SceneFaceEdge>> = Vec::new();
        let mut poles = 0;
        for (k, &lp) in face.loops.iter().enumerate() {
            if part.is_vertex_loop(lp) {
                continue;
            }
            let mut wire = Vec::new();
            for &c in &part.lp(lp).coedges {
                let co = part.coedge(c);
                if part.edge(co.edge).curve.is_none() {
                    // Filled in below, once its neighbours' ends are known.
                    poles += 1;
                    wire.push(SceneFaceEdge {
                        edge: None,
                        edge_id: u64::MAX - poles,
                        reversed: false,
                        pcurve: None,
                        uv_points: vec![],
                    });
                    continue;
                }
                let class = topo.class_of[f.part][co.edge.index()];
                let ts = &params[class];
                if ts.len() < 2 {
                    continue;
                }
                // The parameters go in the coedge's own direction, and the polyline back in the
                // edge's, which `reversed` turns round.
                let uv = if co.reversed {
                    let back: Vec<f64> = ts.iter().rev().copied().collect();
                    let mut uv = part.coedge_uvs(c, &back);
                    uv.reverse();
                    uv
                } else {
                    part.coedge_uvs(c, ts)
                };
                wire.push(SceneFaceEdge {
                    edge: None,
                    edge_id: class as u64,
                    reversed: co.reversed,
                    pcurve: None,
                    uv_points: uv.iter().map(|q| [q.x, q.y]).collect(),
                });
            }
            if wire.iter().all(|e| e.uv_points.is_empty()) {
                continue;
            }
            // The first loop is the outer one.
            if k == 0 {
                wires.insert(0, wire);
            } else {
                wires.push(wire);
            }
        }
        let scale = if f.planar {
            [1.0, 1.0]
        } else {
            spacing(&face.surface, &wires, lin / self.cm_per_file_mm, ang)
        };
        for wire in &mut wires {
            for e in wire.iter_mut() {
                for p in &mut e.uv_points {
                    *p = [p[0] / scale[0], p[1] / scale[1]];
                }
            }
            fill_poles(wire);
        }
        snap_isolines(&mut wires);
        let (points, lines) = if f.planar {
            Default::default()
        } else {
            interior_points(&wires)
        };
        let mode = if points.is_empty() {
            MeshMode::Coarse
        } else {
            MeshMode::Steiner { points, lines }
        };
        let mut wires = wires.into_iter();
        let face = SceneFace {
            face_id,
            boundary: wires.next().unwrap_or_default(),
            holes: wires.collect(),
            is_planar: f.planar,
            mode,
            boundary_snaps: vec![],
            hole_snaps: vec![],
        };
        (face, scale)
    }

    /// Faces with facets folded against the CAD, as `{face_id: count}`.
    ///
    /// Every face's facets are wound along its surface's parametric normal. A facet is folded
    /// when it faces against that normal at each of its three vertices and at its centroid, each
    /// point projected onto the surface. A facet spanning a bend it does not resolve faces
    /// against the normal at some of these points but not all, and a point where the normal
    /// vanishes (a sphere's pole) faces neither way.
    fn find_folds(&self, topo: &Topology, mesh: &SurfaceMesh) -> HashMap<u32, usize> {
        let mut by_face: HashMap<u32, Vec<usize>> = HashMap::new();
        for (t, &f) in mesh.triangle_face_ids.iter().enumerate() {
            by_face.entry(f).or_default().push(t);
        }
        let mm = 1.0 / self.cm_per_file_mm;
        let normal_at = |surface: &Surface, p: [f64; 3]| {
            let uv = surface.project(Vec3::new(p[0] * mm, p[1] * mm, p[2] * mm));
            let (_, du, dv) = surface.d1(uv.x, uv.y);
            du.cross(dv)
        };
        by_face
            .into_par_iter()
            .filter_map(|(fid, own)| {
                let f = &topo.faces[fid as usize - 1];
                let surface = &self.parts[f.part].face(f.face).surface;
                let mut at_vertex: HashMap<u32, Vec3> = HashMap::new();
                let mut folded = 0;
                for t in own {
                    let tri = mesh.triangles[t];
                    let [a, b, c] = tri.map(|k| mesh.vertices[k as usize]);
                    let n = Vec3::new(
                        (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
                        (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
                        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]),
                    );
                    if f.planar {
                        if n.dot(normal_at(surface, a)) < 0.0 {
                            folded += 1;
                        }
                        continue;
                    }
                    let against = tri.iter().all(|&k| {
                        let m = *at_vertex
                            .entry(k)
                            .or_insert_with(|| normal_at(surface, mesh.vertices[k as usize]));
                        n.dot(m) < 0.0
                    });
                    let centroid = [0, 1, 2].map(|i| (a[i] + b[i] + c[i]) / 3.0);
                    if against && n.dot(normal_at(surface, centroid)) < 0.0 {
                        folded += 1;
                    }
                }
                (folded > 0).then_some((fid, folded))
            })
            .collect()
    }

    fn name(&self, sid: u32) -> String {
        format!("solid {sid} ('{}')", self.tags[sid as usize - 1])
    }

    /// The mesh against the exact CAD: every face's area, every solid's volume, and every
    /// solid's boundary closed. The allowances grow with the deflection asked for, so a coarse
    /// mesh of a small part passes; a solid whose mesh encloses next to nothing has collapsed
    /// whatever the deflection.
    fn check_fidelity(
        &self,
        topo: &Topology,
        mesh: &SurfaceMesh,
        solid_faces: &[(u32, Vec<i64>)],
        reversed: &HashMap<(u32, i64), bool>,
        lin: &[f64],
    ) -> Vec<String> {
        let mut problems = Vec::new();
        let mut area: HashMap<u32, f64> = HashMap::new();
        let mut signed: HashMap<u32, f64> = HashMap::new();
        let mut tris_of: HashMap<u32, Vec<[u32; 3]>> = HashMap::new();
        for (t, &f) in mesh.triangles.iter().zip(&mesh.triangle_face_ids) {
            let [a, b, c] = t.map(|i| mesh.vertices[i as usize]);
            *area.entry(f).or_default() += 0.5 * cross_sq(&[a, b, c], &[0, 1, 2]).sqrt();
            let bxc = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            *signed.entry(f).or_default() += (a[0] * bxc[0] + a[1] * bxc[1] + a[2] * bxc[2]) / 6.0;
            tris_of.entry(f).or_default().push(*t);
        }
        for (i, f) in topo.faces.iter().enumerate() {
            let fid = i as u32 + 1;
            if f.area <= 0.0 {
                continue;
            }
            let tolerance = f
                .owners
                .iter()
                .map(|o| lin[o.0 as usize - 1])
                .fold(f64::INFINITY, f64::min);
            let got = area.get(&fid).copied().unwrap_or(0.0);
            let allowed = (4.0 * tolerance / f.area.sqrt()).max(0.02);
            let rel = (got - f.area).abs() / f.area;
            if rel > allowed {
                problems.push(format!(
                    "face {fid} of {}: mesh area {got:.6} vs CAD {:.6} ({:.1}% off, allowed \
                     {:.1}%)",
                    self.name(f.owners[0].0),
                    f.area,
                    rel * 100.0,
                    allowed * 100.0
                ));
            }
        }
        let cm3 = self.cm_per_file_mm.powi(3);
        for (sid, fids) in solid_faces {
            let cad = measure::volume(&self.parts[*sid as usize - 1]) * cm3;
            let tolerance = lin[*sid as usize - 1];
            let mut total = 0.0;
            let mut area_sum = 0.0;
            let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
            for &f in fids {
                let flip = reversed.get(&(*sid, f)).copied().unwrap_or(false);
                let f = f as u32;
                total += if flip { -1.0 } else { 1.0 } * signed.get(&f).copied().unwrap_or(0.0);
                area_sum += area.get(&f).copied().unwrap_or(0.0);
                for t in tris_of.get(&f).map(Vec::as_slice).unwrap_or(&[]) {
                    for k in 0..3 {
                        let (u, v) = (t[k], t[(k + 1) % 3]);
                        *edges.entry((u.min(v), u.max(v))).or_default() += 1;
                    }
                }
            }
            let open = edges.values().filter(|&&n| n != 2).count();
            if open > 0 {
                problems.push(format!(
                    "{}: its surface is open along {open} mesh edge(s): transport loses \
                     particles that cross there",
                    self.name(*sid)
                ));
            }
            if cad <= 0.0 {
                continue;
            }
            if total.abs() < 0.01 * cad {
                problems.push(format!(
                    "{}: collapsed, its mesh encloses {total:.3} of its CAD volume of {cad:.6}",
                    self.name(*sid)
                ));
                continue;
            }
            if total < 0.0 {
                problems.push(format!(
                    "{}: mesh volume {total:.6} vs CAD {cad:.6} is negative: its surfaces cross, \
                     or its facets point into it",
                    self.name(*sid)
                ));
                continue;
            }
            let r_eff = 3.0 * cad / area_sum.max(1e-12);
            let allowed = (8.0 * tolerance / r_eff.max(1e-12)).max(0.02);
            let rel = (total - cad).abs() / cad;
            if rel > allowed {
                problems.push(format!(
                    "{}: mesh volume {total:.6} vs CAD {cad:.6} ({:.1}% off, allowed {:.1}%)",
                    self.name(*sid),
                    rel * 100.0,
                    allowed * 100.0
                ));
            }
        }
        problems
    }

    /// Solids whose surface crosses itself: a wall thinner than the faceting whose two faces
    /// have been meshed through each other.
    fn check_self_crossing(
        &self,
        mesh: &SurfaceMesh,
        solids: &[(usize, Vec<[usize; 3]>)],
        ang: &[f64],
    ) -> Vec<String> {
        match transport_mesher::self_intersection::find_self_intersections(
            &mesh.vertices,
            solids,
            WELD_REL_TOL,
            4,
        ) {
            Err(e) => vec![format!("the self-crossing check failed: {e}")],
            Ok(found) => found
                .into_iter()
                .map(|s| {
                    let p = s.samples.first().map_or([0.0; 3], |c| c.point);
                    format!(
                        "{}: its surface crosses itself ({} pairs of facets, up to {:.3} deep, \
                         near ({:.4}, {:.4}, {:.4})): a wall thinner than the faceting has had \
                         its faces meshed through each other; mesh it at an angular_tolerance \
                         tighter than {}",
                        self.name(s.solid as u32),
                        s.pairs,
                        s.max_depth,
                        p[0],
                        p[1],
                        p[2],
                        ang[s.solid - 1]
                    )
                })
                .collect(),
        }
    }

    /// One problem per solid holding a face in `folds`, quoting the tolerances its faces were
    /// last meshed at.
    fn describe_folds(
        &self,
        folds: &HashMap<u32, usize>,
        face_tol: &[(f64, f64)],
        solid_faces: &[(u32, Vec<i64>)],
    ) -> Vec<String> {
        solid_faces
            .iter()
            .filter_map(|(sid, fids)| {
                let fids: Vec<u32> = fids
                    .iter()
                    .map(|&f| f as u32)
                    .filter(|f| folds.contains_key(f))
                    .collect();
                if fids.is_empty() {
                    return None;
                }
                let count: usize = fids.iter().map(|f| folds[f]).sum();
                let faces: Vec<String> = fids
                    .iter()
                    .map(|&f| {
                        let (l, a) = face_tol[f as usize - 1];
                        format!("{f} (meshed at {l}, {a} rad)")
                    })
                    .collect();
                Some(format!(
                    "{}: {count} of its facets fold against the CAD surface they approximate, \
                     on faces {}: transport crosses them without losing a particle and scores \
                     the wrong side of them; mesh the solid at a tighter tolerance",
                    self.name(*sid),
                    faces.join(", ")
                ))
            })
            .collect()
    }

    /// Rank each overlapping pair so the smaller solid takes the shared region. Returns the
    /// `(low, high)` pairs (`high` takes the overlap), the volume of every solid with what the
    /// larger of each pair gives up taken off, and a line per pair.
    fn resolve_smaller_wins(
        &self,
        mesh: &SurfaceMesh,
        solids: &[(usize, Vec<[usize; 3]>)],
        solid_faces: &[(u32, Vec<i64>)],
        reversed: &HashMap<(u32, i64), bool>,
        found: &[(u32, u32, f64, f64)],
        contact_tolerance: f64,
    ) -> (Vec<(u32, u32)>, Vec<f64>, Vec<String>) {
        let volumes = solid_volumes(mesh, solid_faces, reversed);
        let vol = |s: u32| volumes[s as usize - 1];
        let mut given_up = vec![0.0; volumes.len()];
        let mut pairs = Vec::new();
        let mut lines = Vec::new();
        let mut shared_with: HashMap<(u32, u32), f64> = HashMap::new();
        let mut inside: BTreeSet<(u32, u32)> = BTreeSet::new();
        for &(a, b, depth, _) in found {
            let (low, high) = if (-vol(a), a) <= (-vol(b), b) {
                (a, b)
            } else {
                (b, a)
            };
            let shared = transport_mesher::overlap::shared_volume(
                &mesh.vertices,
                &solids[low as usize - 1].1,
                &solids[high as usize - 1].1,
                contact_tolerance,
                200_000,
                1,
            );
            let (shared, how) = match shared {
                transport_mesher::overlap::SharedVolume::Embedded(i) => {
                    let (outer, inner) = if i == 0 { (high, low) } else { (low, high) };
                    inside.insert((outer, inner));
                    (
                        vol(inner),
                        format!("{} lies wholly inside", self.name(inner)),
                    )
                }
                transport_mesher::overlap::SharedVolume::Estimate { volume, std_err } => (
                    volume,
                    format!("shared {volume:.4} +- {std_err:.2} (sampled)"),
                ),
            };
            given_up[low as usize - 1] += shared;
            shared_with.insert((low, high), shared);
            pairs.push((low, high));
            lines.push(format!(
                "{} takes its overlap with {} ({depth:.4} deep; {how}; volume of {} {:.6} -> \
                 {:.6})",
                self.name(high),
                self.name(low),
                self.name(low),
                vol(low),
                vol(low) - given_up[low as usize - 1]
            ));
        }
        // A solid giving up overlaps to two solids one of which lies wholly inside the other
        // would have the inner one's share taken off twice.
        let mut winners: HashMap<u32, Vec<u32>> = HashMap::new();
        for &(low, high) in &pairs {
            winners.entry(low).or_default().push(high);
        }
        for (low, highs) in winners {
            for &h in &highs {
                if highs.iter().any(|&o| o != h && inside.contains(&(o, h))) {
                    given_up[low as usize - 1] -= shared_with[&(low, h)];
                }
            }
        }
        let measures = volumes
            .iter()
            .zip(&given_up)
            .map(|(v, g)| (v - g).max(0.0))
            .collect();
        (pairs, measures, lines)
    }

    /// Solid pairs within the contact tolerance in the mesh whose CAD solids do not touch. A
    /// mesh vertex lies on its solid's CAD surface, so its exact distance to the other CAD solid
    /// is zero where the two touch and the real gap where they do not.
    fn find_separated(
        &self,
        mesh: &SurfaceMesh,
        solids: &[(usize, Vec<[usize; 3]>)],
        contact_tolerance: f64,
    ) -> Vec<(u32, u32)> {
        let samples = transport_mesher::overlap::contact_samples(
            &mesh.vertices,
            solids,
            contact_tolerance,
            8,
        );
        let mm = 1.0 / self.cm_per_file_mm;
        let eps = 1e-3 * contact_tolerance * mm;
        let mut separated: Vec<(u32, u32)> = samples
            .par_iter()
            .filter(|(_, _, points)| !points.is_empty())
            .filter_map(|(a, b, points)| {
                let part = &self.parts[b - 1];
                let rays = Rays::new(part).ok();
                let touches = points.iter().any(|p| {
                    let q = Vec3::new(p[0] * mm, p[1] * mm, p[2] * mm);
                    measure::face_at(part, q).is_some_and(|(_, d)| d <= eps)
                        || rays.as_ref().is_some_and(|r| r.holds(q) != Some(false))
                });
                (!touches).then_some(((*a).min(*b) as u32, (*a).max(*b) as u32))
            })
            .collect();
        separated.sort_unstable();
        separated.dedup();
        separated
    }
}

/// The mesh vertex at each of an edge's sample points (cm), among the boundary vertices of the
/// faces it bounds: the nearest within `tol`. None unless every point has one and each two in a
/// row share a mesh edge.
fn match_chain(
    fvm: &FaceVolumeMesh,
    faces: &[u32],
    points: &[[f64; 3]],
    tol: f64,
) -> Option<Vec<u32>> {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in points {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i] - tol);
            hi[i] = hi[i].max(p[i] + tol);
        }
    }
    let mut near = fvm.boundary_points(faces, lo, hi);
    near.sort_by(|a, b| a.1[0].total_cmp(&b.1[0]));
    let chain = points
        .iter()
        .map(|p| {
            let from = near.partition_point(|q| q.1[0] < p[0] - tol);
            near[from..]
                .iter()
                .take_while(|q| q.1[0] <= p[0] + tol)
                .map(|&(v, q)| ((0..3).map(|i| (q[i] - p[i]).powi(2)).sum::<f64>(), v))
                .filter(|&(d, _)| d <= tol * tol)
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, v)| v)
        })
        .collect::<Option<Vec<u32>>>()?;
    fvm.is_chain(&chain).then_some(chain)
}

/// The smallest radius of curvature of `curve` over `range`, sampled as a face's grid spacing is,
/// or infinity where it is straight.
///
/// springrep's edge sampler lets a chord no longer than the deflection turn through any angle, so
/// an edge whose radius is under the deflection over the angle was sampled further apart than the
/// grid of its faces, which honours the angle. The faces then fanned from a pole along a column of
/// their grid, in slivers lying on one meridian. With the deflection held to the angle times this
/// radius, the angle binds on the edges as on the faces.
fn tightest_radius(curve: &Curve, (t0, t1): (f64, f64)) -> f64 {
    let n = SPACING_SAMPLES;
    let curvature = (0..=n)
        .map(|i| {
            let (_, d1, d2) = curve.d2(t0 + (t1 - t0) * i as f64 / n as f64);
            d1.cross(d2).norm() / d1.norm().powi(3)
        })
        .filter(|k| k.is_finite())
        .fold(0.0, f64::max);
    1.0 / curvature
}

/// The unit vector away from the centre of curvature of `curve` at `t`, or None where it is
/// straight.
fn outward(curve: &Curve, t: f64) -> Option<[f64; 3]> {
    let (_, d1, d2) = curve.d2(t);
    let speed_sq = d1.dot(d1);
    let normal = d2 - d1 * (d2.dot(d1) / speed_sq);
    let length = normal.norm();
    // A NaN (a point where the curve stops) is no curvature either.
    (length / speed_sq > 1e-12).then_some([
        -normal.x / length,
        -normal.y / length,
        -normal.z / length,
    ])
}

fn positive(value: f64, name: &str) -> PyResult<()> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be a positive number, got {value}"
        )))
    }
}

fn springrep_error(e: springrep::Error) -> PyErr {
    PyValueError::new_err(format!("springrep: {e}"))
}

/// The squared cross product of triangle `t`'s sides.
fn cross_sq(verts: &[[f64; 3]], t: &[usize; 3]) -> f64 {
    let [a, b, c] = t.map(|k| verts[k]);
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let x = e1[1] * e2[2] - e1[2] * e2[1];
    let y = e1[2] * e2[0] - e1[0] * e2[2];
    let z = e1[0] * e2[1] - e1[1] * e2[0];
    x * x + y * y + z * z
}

/// The parameter steps `[du, dv]` of a curved face's grid: the longest each way that keeps every
/// edge of the mesh within the angle (radians) and the deflection (mm) of the surface, from the
/// normal curvature along each parameter over the box the face's loops span. A direction the
/// surface does not curve in (along a cylinder) gets no grid lines: its step is the box's extent.
fn spacing(surface: &Surface, wires: &[Vec<SceneFaceEdge>], lin: f64, ang: f64) -> [f64; 2] {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in wires.iter().flatten().flat_map(|e| &e.uv_points) {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let extent = [hi[0] - lo[0], hi[1] - lo[1]];
    if !(extent[0] > 0.0 && extent[1] > 0.0) {
        return [1.0, 1.0];
    }
    // The longest chord within the angle and the deflection where the curvature is `k`.
    let chord = |k: f64| {
        if k > 0.0 {
            (ang / k).min((8.0 * lin / k).sqrt())
        } else {
            f64::INFINITY
        }
    };
    let n = SPACING_SAMPLES;
    let mut step = [f64::INFINITY; 2];
    for i in 0..=n {
        for j in 0..=n {
            let u = lo[0] + extent[0] * i as f64 / n as f64;
            let v = lo[1] + extent[1] * j as f64 / n as f64;
            let (_, su, sv) = surface.d1(u, v);
            let normal = su.cross(sv);
            let area = normal.norm();
            // A pole, where the normal is not the cross product's.
            if area.is_nan() || area <= 0.0 {
                continue;
            }
            let (suu, _, svv) = surface.d2(u, v);
            for (k, d, dd) in [(0, su, suu), (1, sv, svv)] {
                let speed = d.norm();
                if speed > 0.0 {
                    let curvature = (normal.dot(dd) / area).abs() / (speed * speed);
                    step[k] = step[k].min(chord(curvature) / speed);
                }
            }
        }
    }
    // Each cell of the grid is split into two triangles along a diagonal, which spans both
    // directions: on a surface curved both ways it sags as much as a step each way together, and
    // turns through the angles of both. Steps shorter by √2 hold the diagonal to one step's
    // allowance.
    if step[0] < extent[0] && step[1] < extent[1] {
        step = step.map(|h| h * std::f64::consts::FRAC_1_SQRT_2);
    }
    [0, 1].map(|k| step[k].min(extent[k]).max(extent[k] / MAX_GRID as f64))
}

/// Lay each pole of a loop (an edge with no points yet) from the end of the edge before it to the
/// start of the edge after, at unit spacing. A pole with nothing to lay it by is dropped.
fn fill_poles(wire: &mut Vec<SceneFaceEdge>) {
    let n = wire.len();
    let start = |e: &SceneFaceEdge| {
        if e.reversed {
            e.uv_points.last()
        } else {
            e.uv_points.first()
        }
        .copied()
    };
    let end = |e: &SceneFaceEdge| {
        if e.reversed {
            e.uv_points.first()
        } else {
            e.uv_points.last()
        }
        .copied()
    };
    for i in 0..n {
        if !wire[i].uv_points.is_empty() {
            continue;
        }
        let laid = |d: usize| !wire[d % n].uv_points.is_empty();
        let a = (1..n)
            .map(|d| i + n - d)
            .find(|&d| laid(d))
            .and_then(|d| end(&wire[d % n]));
        let b = (1..n)
            .map(|d| i + d)
            .find(|&d| laid(d))
            .and_then(|d| start(&wire[d % n]));
        let (Some(a), Some(b)) = (a, b) else {
            continue;
        };
        let length = (b[0] - a[0]).hypot(b[1] - a[1]);
        if length > 1e-9 {
            let m = length.ceil() as usize;
            wire[i].uv_points = (0..=m)
                .map(|k| {
                    let t = k as f64 / m as f64;
                    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
                })
                .collect();
        }
    }
    wire.retain(|e| e.uv_points.len() >= 2);
}

/// Put every point of a face's loops that lies on one of its isolines exactly on it.
///
/// An edge along an isoline (a cylinder's rim, a sphere's meridian) comes back from its surface
/// with that parameter off by an ulp or two from point to point. The triangulation, whose
/// predicates are exact, then sees the edge as a row of very slight bends and fans thin
/// triangles along it, which on the curved surface lie over the neighbouring face. Each edge
/// whose points share a parameter to within a billionth of the face's extent, and every loop
/// point that close to it, is given that parameter exactly.
fn snap_isolines(wires: &mut [Vec<SceneFaceEdge>]) {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in wires.iter().flatten().flat_map(|e| &e.uv_points) {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let tolerance = 1e-9 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
    let mut isolines: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for e in wires.iter().flatten() {
        for (k, values) in isolines.iter_mut().enumerate() {
            let first = e.uv_points[0][k];
            if e.uv_points
                .iter()
                .all(|p| (p[k] - first).abs() <= tolerance)
                && !values.iter().any(|c| (c - first).abs() <= tolerance)
            {
                values.push(first);
            }
        }
    }
    for p in wires
        .iter_mut()
        .flatten()
        .flat_map(|e| e.uv_points.iter_mut())
    {
        for (k, values) in isolines.iter().enumerate() {
            if let Some(&c) = values.iter().find(|c| (*c - p[k]).abs() <= tolerance) {
                p[k] = c;
            }
        }
    }
}

/// The nodes of a unit grid over a face's loops (given in units of its spacing) that lie inside
/// them, at least half a step from every loop so that no triangle along one is a sliver, and the
/// grid's lines.
fn interior_points(wires: &[Vec<SceneFaceEdge>]) -> (Vec<[f64; 2]>, [Vec<f64>; 2]) {
    let mut segments: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for wire in wires {
        let mut polyline: Vec<[f64; 2]> = Vec::new();
        for e in wire {
            let mut points = e.uv_points.clone();
            if e.reversed {
                points.reverse();
            }
            for p in points {
                if polyline.last() != Some(&p) {
                    polyline.push(p);
                }
            }
        }
        let m = polyline.len();
        segments.extend((0..m).map(|k| (polyline[k], polyline[(k + 1) % m])));
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for &(p, _) in &segments {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let nx = (hi[0] - lo[0]).ceil() as usize;
    let ny = (hi[1] - lo[1]).ceil() as usize;
    // No grid line one way: the surface is straight that way, and its loops alone mesh it.
    if segments.is_empty() || nx < 2 || ny < 2 {
        return Default::default();
    }
    let step = [(hi[0] - lo[0]) / nx as f64, (hi[1] - lo[1]) / ny as f64];
    let node = |i: usize, j: usize| [lo[0] + i as f64 * step[0], lo[1] + j as f64 * step[1]];
    let line = |k: usize, n: usize| (0..=n).map(|i| lo[k] + i as f64 * step[k]).collect();
    let lines = [line(0, nx), line(1, ny)];
    let clear = 0.5 * step[0].min(step[1]);
    let mut near = vec![false; (nx + 1) * (ny + 1)];
    for &(a, b) in &segments {
        let i0 = ((a[0].min(b[0]) - clear - lo[0]) / step[0])
            .floor()
            .max(0.0) as usize;
        let i1 = (((a[0].max(b[0]) + clear - lo[0]) / step[0]).ceil() as usize).min(nx);
        let j0 = ((a[1].min(b[1]) - clear - lo[1]) / step[1])
            .floor()
            .max(0.0) as usize;
        let j1 = (((a[1].max(b[1]) + clear - lo[1]) / step[1]).ceil() as usize).min(ny);
        for i in i0..=i1 {
            for j in j0..=j1 {
                if distance_to_segment(node(i, j), a, b) < clear {
                    near[i * (ny + 1) + j] = true;
                }
            }
        }
    }
    let mut points = Vec::new();
    for j in 1..ny {
        let v = node(0, j)[1];
        // Where the loops cross this row; a node is inside when an odd number lie left of it.
        let mut crossings: Vec<f64> = segments
            .iter()
            .filter(|(a, b)| (a[1] > v) != (b[1] > v))
            .map(|(a, b)| a[0] + (v - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
            .collect();
        crossings.sort_by(f64::total_cmp);
        for i in 1..nx {
            let p = node(i, j);
            if crossings.partition_point(|&x| x < p[0]) % 2 == 1 && !near[i * (ny + 1) + j] {
                points.push(p);
            }
        }
    }
    (points, lines)
}

fn distance_to_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let length_sq = d[0] * d[0] + d[1] * d[1];
    let t = if length_sq > 0.0 {
        (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / length_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p[0] - a[0] - t * d[0]).hypot(p[1] - a[1] - t * d[1])
}

/// Each solid's closed boundary, `(solid id, triangles)`, in solid id order.
fn solid_triangles(
    mesh: &SurfaceMesh,
    solid_faces: &[(u32, Vec<i64>)],
) -> Vec<(usize, Vec<[usize; 3]>)> {
    let mut of_face: HashMap<u32, Vec<[usize; 3]>> = HashMap::new();
    for (t, &f) in mesh.triangles.iter().zip(&mesh.triangle_face_ids) {
        of_face.entry(f).or_default().push(t.map(|k| k as usize));
    }
    solid_faces
        .iter()
        .map(|(sid, fids)| {
            let tris = fids
                .iter()
                .flat_map(|&f| of_face.get(&(f as u32)).into_iter().flatten().copied())
                .collect();
            (*sid as usize, tris)
        })
        .collect()
}

/// Each solid's mesh volume, by the divergence theorem over its faces, each face signed by
/// whether it is reversed in that solid.
fn solid_volumes(
    mesh: &SurfaceMesh,
    solid_faces: &[(u32, Vec<i64>)],
    reversed: &HashMap<(u32, i64), bool>,
) -> Vec<f64> {
    let mut face_vol: HashMap<u32, f64> = HashMap::new();
    for (t, &f) in mesh.triangles.iter().zip(&mesh.triangle_face_ids) {
        let [a, b, c] = t.map(|k| mesh.vertices[k as usize]);
        let bxc = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        *face_vol.entry(f).or_default() += (a[0] * bxc[0] + a[1] * bxc[1] + a[2] * bxc[2]) / 6.0;
    }
    solid_faces
        .iter()
        .map(|(sid, fids)| {
            fids.iter()
                .map(|&f| {
                    let sign = if reversed.get(&(*sid, f)).copied().unwrap_or(false) {
                        -1.0
                    } else {
                        1.0
                    };
                    sign * face_vol.get(&(f as u32)).copied().unwrap_or(0.0)
                })
                .sum::<f64>()
                .abs()
        })
        .collect()
}

/// Read the file and tag its solids, one part per solid.
fn read(step: &[u8], tags: &Tags) -> PyResult<(Vec<Brep>, Vec<String>)> {
    let import = step::read(step, "part").map_err(springrep_error)?;
    if !import.rejected.is_empty() {
        return Err(PyValueError::new_err(format!(
            "springrep refused {} solid(s) of the STEP file: {}",
            import.rejected.len(),
            import.rejected.join("; ")
        )));
    }
    if import.bodies.is_empty() {
        return Err(PyValueError::new_err("the STEP file holds no solid"));
    }
    let tags: Vec<String> = match tags {
        Tags::Given(given) => {
            if given.len() != import.bodies.len() {
                return Err(PyValueError::new_err(format!(
                    "{} material tags for {} solids",
                    given.len(),
                    import.bodies.len()
                )));
            }
            given.clone()
        }
        Tags::Names => import
            .bodies
            .iter()
            .enumerate()
            .map(|(i, b)| {
                b.name
                    .clone()
                    .filter(|n| !n.trim().is_empty())
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "solid {} of the STEP file has no product name: use \
                             material_tags='step_instances', 'step_materials' or a list",
                            i + 1
                        ))
                    })
            })
            .collect::<PyResult<_>>()?,
        // The instance that places the solid's own product, the last on the route from the root.
        Tags::Instances => import
            .bodies
            .iter()
            .enumerate()
            .map(|(i, b)| {
                b.instance
                    .last()
                    .filter(|n| !n.trim().is_empty())
                    .cloned()
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "solid {} of the STEP file ({}) is not placed by an assembly \
                             instance: use material_tags='step_names', 'step_materials' or a list",
                            i + 1,
                            b.name.as_deref().unwrap_or("unnamed")
                        ))
                    })
            })
            .collect::<PyResult<_>>()?,
        Tags::Materials => import
            .bodies
            .iter()
            .enumerate()
            .map(|(i, b)| {
                b.material.as_ref().map(|m| m.name.clone()).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "solid {} of the STEP file ({}) has no material: use \
                         material_tags='step_names', 'step_instances' or a list",
                        i + 1,
                        b.name.as_deref().unwrap_or("unnamed")
                    ))
                })
            })
            .collect::<PyResult<_>>()?,
    };
    // Every solid needs a material, or void where `materials` leaves its tag out: a solid with
    // no tag has neither, whichever way the tags were given.
    if let Some(i) = tags.iter().position(|t| t.trim().is_empty()) {
        return Err(PyValueError::new_err(format!(
            "solid {} of the STEP file has an empty material tag: give every solid a tag, one \
             that materials leaves out for void",
            i + 1
        )));
    }
    let parts: Vec<_> = import
        .bodies
        .iter()
        .map(|b| boolean::solids_of(&import.brep, &[b.solid]))
        .collect();
    Ok((parts, tags))
}

/// Boundary tags as the Arrow writer takes them, with ``"exterior"`` turned into the surfaces
/// of the faces only one solid has.
fn resolve_boundary_tags(
    boundary_tags: Option<&Bound<'_, PyDict>>,
    meshed: &Meshed,
) -> PyResult<Vec<(String, Vec<u32>)>> {
    let Some(tags) = boundary_tags else {
        return Ok(vec![]);
    };
    let mut exterior: Vec<u32> = meshed
        .mesh
        .face_surface_ids
        .iter()
        .filter(|(f, _)| meshed.exterior_faces.contains(f))
        .map(|(_, s)| *s)
        .collect();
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
