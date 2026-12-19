//! CAD meshing through springrep, a CAD kernel written in Rust.
//!
//! A STEP file is read, its solids are imprinted so that touching solids share their contact
//! faces, every face is meshed once, and the mesh is checked for solids that overlap and against
//! the exact CAD. The surface mesh comes out through the same Arrow writer as every other CAD
//! mesh, ready for `MeshGeometry.from_arrow`.
//!
//! springrep works in millimetres and yamc in centimetres. `cm_per_file_mm` says how many cm a
//! millimetre of the file is: 0.1 for a STEP file read as it is, and the unit the model was
//! drawn in for a cadquery assembly, whose STEP export writes the numbers it was drawn with as
//! millimetres.

use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use springrep::{boolean, measure, mesh, step};

use super::cad::{assemble_face_meshes, cad_mesh_to_arrow};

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

/// The surface mesh of an imprinted file, in cm, with what the fidelity check found.
struct Meshed {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    triangle_face_ids: Vec<i64>,
    triangle_surface_ids: Vec<u32>,
    face_surface_ids: Vec<(i64, u32)>,
    solid_faces: Vec<(u32, Vec<i64>)>,
    face_solid_reversed: HashMap<(u32, i64), bool>,
    /// Pairs of solids, 1-based, whose meshes overlap, with the deepest penetration in cm.
    overlaps: Vec<(u32, u32, f64)>,
    problems: Vec<String>,
}

/// Read, imprint, mesh and check a STEP file with springrep.
///
/// Args:
///     step (bytes): The STEP file.
///     cm_per_file_mm (float): Centimetres per millimetre of the file, as read.
///     tolerance (float): Chordal deflection of the mesh, cm.
///     angular_tolerance (float): Angular deflection of the mesh, radians.
///     material_tags (str | list[str]): ``"step_names"`` tags each solid with the name of the
///         product holding it, ``"step_instances"`` with the name of the assembly instance that
///         places it, ``"step_materials"`` with the material the file gives it, and a list gives
///         one tag per solid in file order.
///     boundary_tags (dict[str, list[int] | str] | None): Boundary conditions by name, each to
///         1-based surface ids or to ``"exterior"`` for the faces only one solid has.
///     check_overlaps (bool): Look for solids whose meshes overlap deeper than twice the
///         chordal deflection, which no faceting explains. An imprint takes the solids at
///         their word that they share no material, so only this finds an overlap.
///
/// Returns:
///     dict: ``tags`` (one per solid), ``overlaps`` (``(solid_a, solid_b, depth_cm)``,
///     1-based), ``problems`` (the fidelity check's findings), and ``arrow``, the mesh as Arrow
///     IPC bytes, or None when solids overlap.
///
/// Raises:
///     ValueError: For a file springrep cannot read, a solid it refuses, tags that do not
///         match the solids, or an imprint or mesh that fails.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (step, cm_per_file_mm, tolerance, angular_tolerance, material_tags, boundary_tags=None, check_overlaps=true))]
#[allow(clippy::too_many_arguments)]
pub fn springrep_mesh_step<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(type_repr = "bytes"))] step: &[u8],
    cm_per_file_mm: f64,
    tolerance: f64,
    angular_tolerance: f64,
    #[gen_stub(override_type(type_repr = "str | list[str]"))] material_tags: &Bound<'py, PyAny>,
    #[gen_stub(override_type(type_repr = "dict[str, list[int] | str] | None"))]
    boundary_tags: Option<&Bound<'py, PyDict>>,
    check_overlaps: bool,
) -> PyResult<Bound<'py, PyDict>> {
    for (value, name) in [
        (cm_per_file_mm, "cm_per_file_mm"),
        (tolerance, "tolerance"),
        (angular_tolerance, "angular_tolerance"),
    ] {
        if !(value > 0.0 && value.is_finite()) {
            return Err(PyValueError::new_err(format!(
                "{name} must be a positive number, got {value}"
            )));
        }
    }
    let tags = if let Ok(mode) = material_tags.extract::<String>() {
        match mode.as_str() {
            "step_names" => Tags::Names,
            "step_instances" => Tags::Instances,
            "step_materials" => Tags::Materials,
            other => {
                return Err(PyValueError::new_err(format!(
                    "material_tags must be 'step_names', 'step_instances', 'step_materials' or a \
                     list, got {other:?}"
                )));
            }
        }
    } else {
        Tags::Given(material_tags.extract::<Vec<String>>()?)
    };
    let step = step.to_vec();
    let out = PyDict::new(py);

    let (parts, tags) = py.detach(|| read(&step, &tags))?;
    out.set_item("tags", &tags)?;
    let meshed = py.detach(|| {
        imprint_and_mesh(
            parts,
            cm_per_file_mm,
            tolerance / cm_per_file_mm,
            angular_tolerance,
            tolerance,
            check_overlaps,
        )
    })?;
    out.set_item("overlaps", &meshed.overlaps)?;
    out.set_item("problems", &meshed.problems)?;
    if !meshed.overlaps.is_empty() {
        out.set_item("arrow", py.None())?;
        return Ok(out);
    }

    let boundary = resolve_boundary_tags(boundary_tags, &meshed)?;
    let arrow = cad_mesh_to_arrow(
        py,
        None,
        meshed.vertices,
        meshed.triangles,
        meshed.triangle_surface_ids,
        meshed.triangle_face_ids,
        meshed.solid_faces,
        tags,
        meshed.face_surface_ids,
        meshed.face_solid_reversed,
        vec![],
        boundary,
        true,
        None,
        vec![],
        None,
        vec![],
    )?;
    out.set_item("arrow", arrow)?;
    Ok(out)
}

fn springrep_error(e: springrep::Error) -> PyErr {
    PyValueError::new_err(format!("springrep: {e}"))
}

/// Read the file and tag its solids, one part per solid.
fn read(step: &[u8], tags: &Tags) -> PyResult<(Vec<springrep::topo::Brep>, Vec<String>)> {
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

/// Imprint the parts and mesh each face once, then check the mesh for overlaps and against
/// the exact CAD.
///
/// `linear_mm` is the chordal deflection in the file's millimetres, `tolerance_cm` the same in
/// cm, for the checks.
fn imprint_and_mesh(
    parts: Vec<springrep::topo::Brep>,
    cm_per_file_mm: f64,
    linear_mm: f64,
    angular: f64,
    tolerance_cm: f64,
    check_overlaps: bool,
) -> PyResult<Meshed> {
    // A contact's second face covers its first turned over: both become one yamc face,
    // meshed once from the first part's side.
    let (parts, twin): (_, HashMap<(usize, usize), (usize, usize)>) = if parts.len() > 1 {
        let refs: Vec<_> = parts.iter().collect();
        let imprinted = boolean::imprint(&refs, boolean::Glue::Partial).map_err(springrep_error)?;
        let twin = imprinted
            .contacts
            .iter()
            .map(|c| ((c.b.0, c.b.1.index()), (c.a.0, c.a.1.index())))
            .collect();
        (imprinted.parts, twin)
    } else {
        (parts, HashMap::new())
    };
    let options = mesh::MeshOptions::new(linear_mm, angular);
    let cm2 = cm_per_file_mm * cm_per_file_mm;
    let mut face_id: HashMap<(usize, usize), u32> = HashMap::new();
    let mut per_face: Vec<(u32, Vec<[f64; 3]>, Vec<[u32; 3]>)> = Vec::new();
    let mut cad_area: HashMap<u32, f64> = HashMap::new();
    let mut solid_faces: Vec<(u32, Vec<i64>)> = Vec::new();
    let mut face_solid_reversed: HashMap<(u32, i64), bool> = HashMap::new();
    for (p, part) in parts.iter().enumerate() {
        let sid = p as u32 + 1;
        let m = mesh::tessellate(part, &options).map_err(springrep_error)?;
        let mut faces = Vec::with_capacity(m.faces.len());
        for (f, range) in &m.faces {
            let own = (p, f.index());
            let key = twin.get(&own).copied().unwrap_or(own);
            let next = face_id.len() as u32 + 1;
            let fid = *face_id.entry(key).or_insert(next);
            faces.push(fid as i64);
            // springrep winds every face outward from its own part, so the triangles kept
            // (the first part's) point into the second.
            face_solid_reversed.insert((sid, fid as i64), key != own);
            if key != own {
                continue;
            }
            let mut local: HashMap<u32, u32> = HashMap::new();
            let mut verts = Vec::new();
            let tris = m.triangles[range.clone()]
                .iter()
                .map(|t| {
                    t.map(|v| {
                        *local.entry(v).or_insert_with(|| {
                            let q = m.positions[v as usize];
                            verts.push([
                                q.x * cm_per_file_mm,
                                q.y * cm_per_file_mm,
                                q.z * cm_per_file_mm,
                            ]);
                            verts.len() as u32 - 1
                        })
                    })
                })
                .collect();
            cad_area.insert(fid, measure::face_area(part, *f) * cm2);
            per_face.push((fid, verts, tris));
        }
        solid_faces.push((sid, faces));
    }
    let cad_volume: Vec<f64> = parts
        .iter()
        .map(|p| measure::volume(p) * cm2 * cm_per_file_mm)
        .collect();
    let (vertices, triangles, tri_face, tri_surface, face_surface) =
        assemble_face_meshes(per_face, 1e-6, 1e-24, 1e-9)?;
    let overlaps = if check_overlaps && parts.len() > 1 {
        find_overlaps(
            &vertices,
            &triangles,
            &tri_face,
            &solid_faces,
            &face_solid_reversed,
            2.0 * tolerance_cm,
        )
    } else {
        vec![]
    };
    let problems = check_fidelity(
        &vertices,
        &triangles,
        &tri_face,
        &solid_faces,
        &face_solid_reversed,
        &cad_area,
        &cad_volume,
        tolerance_cm,
    );
    Ok(Meshed {
        vertices,
        triangles,
        triangle_face_ids: tri_face.iter().map(|&f| f as i64).collect(),
        triangle_surface_ids: tri_surface,
        face_surface_ids: face_surface
            .into_iter()
            .map(|(f, s)| (f as i64, s))
            .collect(),
        solid_faces,
        face_solid_reversed,
        overlaps,
        problems,
    })
}

/// Pairs of solids whose closed meshes reach into each other deeper than `depth` (cm): the
/// mesh-level check, which tells a faceting sliver from material two solids both claim. The
/// vertices of faces two solids share lie on both, so they are left out of it.
fn find_overlaps(
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
    tri_face: &[u32],
    solid_faces: &[(u32, Vec<i64>)],
    reversed: &HashMap<(u32, i64), bool>,
    depth: f64,
) -> Vec<(u32, u32, f64)> {
    let mut tris_of: HashMap<u32, Vec<[usize; 3]>> = HashMap::new();
    for (t, &f) in triangles.iter().zip(tri_face) {
        tris_of.entry(f).or_default().push(t.map(|i| i as usize));
    }
    let mut owners: HashMap<i64, u32> = HashMap::new();
    for (_, fids) in solid_faces {
        for f in fids {
            *owners.entry(*f).or_default() += 1;
        }
    }
    let mut shared: Vec<usize> = owners
        .iter()
        .filter(|(_, n)| **n > 1)
        .flat_map(|(f, _)| {
            tris_of
                .get(&(*f as u32))
                .into_iter()
                .flatten()
                .flatten()
                .copied()
        })
        .collect();
    shared.sort_unstable();
    shared.dedup();
    let boundaries: Vec<(usize, Vec<[usize; 3]>)> = solid_faces
        .iter()
        .map(|(sid, fids)| {
            let tris = fids
                .iter()
                .flat_map(|&f| {
                    let flip = reversed.get(&(*sid, f)).copied().unwrap_or(false);
                    tris_of
                        .get(&(f as u32))
                        .into_iter()
                        .flatten()
                        .map(move |&[a, b, c]| if flip { [a, c, b] } else { [a, b, c] })
                })
                .collect();
            (*sid as usize, tris)
        })
        .collect();
    yamm::overlap::find_solid_overlaps(vertices, &boundaries, &shared, depth)
        .into_iter()
        .map(|o| (o.solid_a as u32, o.solid_b as u32, o.max_depth))
        .collect()
}

/// The mesh against the exact CAD: every face's area, every solid's volume, and every solid's
/// boundary closed. The allowances grow with the deflection asked for, so a coarse mesh of a
/// small part passes; a solid whose mesh encloses next to nothing has collapsed whatever the
/// deflection.
#[allow(clippy::too_many_arguments)]
fn check_fidelity(
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
    tri_face: &[u32],
    solid_faces: &[(u32, Vec<i64>)],
    reversed: &HashMap<(u32, i64), bool>,
    cad_area: &HashMap<u32, f64>,
    cad_volume: &[f64],
    tolerance: f64,
) -> Vec<String> {
    let mut problems = Vec::new();
    let mut area: HashMap<u32, f64> = HashMap::new();
    let mut signed: HashMap<u32, f64> = HashMap::new();
    let mut tris_of: HashMap<u32, Vec<[u32; 3]>> = HashMap::new();
    for (t, &f) in triangles.iter().zip(tri_face) {
        let [a, b, c] = t.map(|i| vertices[i as usize]);
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        *area.entry(f).or_default() += 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let bxc = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        *signed.entry(f).or_default() += (a[0] * bxc[0] + a[1] * bxc[1] + a[2] * bxc[2]) / 6.0;
        tris_of.entry(f).or_default().push(*t);
    }
    let mut faces: Vec<_> = cad_area.iter().collect();
    faces.sort_by_key(|(f, _)| **f);
    for (&f, &cad) in faces {
        if cad <= 0.0 {
            continue;
        }
        let got = area.get(&f).copied().unwrap_or(0.0);
        let allowed = (4.0 * tolerance / cad.sqrt()).max(0.02);
        let rel = (got - cad).abs() / cad;
        if rel > allowed {
            problems.push(format!(
                "face {f}: mesh area {got:.6} vs CAD {cad:.6} ({:.1}% off, allowed {:.1}%)",
                rel * 100.0,
                allowed * 100.0
            ));
        }
    }
    for (sid, fids) in solid_faces {
        let cad = cad_volume[*sid as usize - 1];
        let mut total = 0.0;
        let mut area_sum = 0.0;
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        for &f in fids {
            let f = f as u32;
            let flip = reversed.get(&(*sid, f as i64)).copied().unwrap_or(false);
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
                "solid {sid}: its surface is open along {open} mesh edge(s)"
            ));
        }
        if cad <= 0.0 {
            continue;
        }
        if total.abs() < 0.01 * cad {
            problems.push(format!(
                "solid {sid}: collapsed, its mesh encloses {total:.3} of its CAD volume of {cad:.6}"
            ));
            continue;
        }
        if total < 0.0 {
            problems.push(format!(
                "solid {sid}: mesh volume {total:.6} vs CAD {cad:.6} is negative: its surfaces \
                 cross, or its facets point into it"
            ));
            continue;
        }
        let r_eff = 3.0 * cad / area_sum.max(1e-12);
        let allowed = (8.0 * tolerance / r_eff.max(1e-12)).max(0.02);
        let rel = (total - cad).abs() / cad;
        if rel > allowed {
            problems.push(format!(
                "solid {sid}: mesh volume {total:.6} vs CAD {cad:.6} ({:.1}% off, allowed {:.1}%)",
                rel * 100.0,
                allowed * 100.0
            ));
        }
    }
    problems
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
    let mut owners: HashMap<i64, u32> = HashMap::new();
    for (_, fids) in &meshed.solid_faces {
        for f in fids {
            *owners.entry(*f).or_default() += 1;
        }
    }
    let mut exterior: Vec<u32> = meshed
        .face_surface_ids
        .iter()
        .filter(|(f, _)| owners.get(f) == Some(&1))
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
