use crate::geometry::mesh_geometry::physical_groups_json;
use std::collections::HashMap;
use std::path::PathBuf;

use pyo3::prelude::*;
use yani_python::stub::gen_stub_pyfunction;

use yamt::io::arrow::{write_arrow_mesh, MeshData};

/// Run `work` on a pool of `threads` threads made for it, or on rayon's
/// global pool when `threads` is `None`.
///
/// The global pool can only be sized once per process, so a caller limiting
/// the threads of one mesh gets a pool of its own, dropped afterwards. Rayon
/// work started inside runs on that pool, nested `par_iter`s included.
pub(crate) fn on_threads<T: Send>(
    threads: Option<usize>,
    work: impl FnOnce() -> T + Send,
) -> PyResult<T> {
    let Some(n) = threads else {
        return Ok(work());
    };
    if n == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "threads must be a positive integer, got 0",
        ));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "could not start a pool of {n} threads: {e}"
            ))
        })?;
    Ok(pool.install(work))
}

/// Compute adjacency/AABBs from the flat arrays and write the Arrow file.
#[allow(clippy::too_many_arguments)]
fn write_mesh_file(
    path: Option<&str>,
    vertices: Vec<f64>,
    triangles: Vec<u32>,
    triangle_surface_ids: Vec<u32>,
    triangle_physical_groups: Vec<i32>,
    tetrahedra: Vec<u32>,
    tet_volume_ids: Vec<u32>,
    tet_physical_groups: Vec<i32>,
    physical_groups_json: String,
    surface_volumes_json: String,
    volume_measures_json: String,
    imprinted: Option<bool>,
    contact_tolerance: Option<f64>,
    overlaps: Vec<[u32; 2]>,
    separated: Vec<[u32; 2]>,
) -> PyResult<Option<Vec<u8>>> {
    use yamt::mesh::cad_build::tet_adjacency_flat;

    if !overlaps.is_empty() && imprinted != Some(false) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "overlaps only apply to a mesh written with imprinted=False: an imprinted \
             mesh has already split overlapping solids apart",
        ));
    }
    if !separated.is_empty() && imprinted != Some(false) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "separated only applies to a mesh written with imprinted=False",
        ));
    }
    if let Some(tol) = contact_tolerance {
        if !(tol.is_finite() && tol >= 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "contact_tolerance must be a non-negative number of cm, got {tol}"
            )));
        }
        if imprinted != Some(false) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "contact_tolerance only applies to a mesh written with imprinted=False: an \
                 imprinted mesh shares the surface between touching solids, so there is no \
                 contact to resolve",
            ));
        }
    }

    let tet_adjacency = tet_adjacency_flat(&tetrahedra);

    let data = MeshData {
        vertices,
        triangles,
        triangle_surface_ids,
        triangle_physical_groups,
        tetrahedra,
        tet_volume_ids,
        tet_physical_groups,
        tet_adjacency,
        physical_groups_json,
        surface_volumes_json,
        volume_measures_json,
        imprinted,
        contact_tolerance,
        overlaps,
        separated,
        tet_fields: Default::default(),
    };

    let failed =
        |e| pyo3::exceptions::PyIOError::new_err(format!("Failed to write Arrow file: {e}"));
    match path {
        Some(path) => write_arrow_mesh(data, &PathBuf::from(path))
            .map(|()| None)
            .map_err(failed),
        None => {
            let mut bytes = Vec::new();
            yamt::write_arrow_mesh_to(data, &mut bytes).map_err(failed)?;
            Ok(Some(bytes))
        }
    }
}

/// Write mesh data to an Arrow IPC file.
///
/// Tet adjacency is computed here from the flat connectivity, so the caller
/// does not supply it. Bounding boxes are not stored; they are computed from
/// the vertices when the file is read.
///
/// ``surface_volumes_json`` gives, for each surface, the 0-based ids of the
/// volume its triangles' normals point out of and of the one they point into,
/// ``null`` for the implicit complement. A surface with the same volume in
/// both is an internal face of that volume: it bounds nothing, and particles
/// pass it as if it were not there.
///
/// ``imprinted=False`` records that the solids were meshed one by one, so
/// touching solids each have their own surface where they meet;
/// :class:`MeshGeometry` then tracks the mesh discontinuously, with
/// ``contact_tolerance`` (cm) as the distance within which two solids'
/// surfaces count as touching. Both are left out of the file when ``None``.
/// ``overlaps`` lists ``(low, high)`` pairs of 0-based volume ids whose
/// solids overlap; where they do, the cell is ``high``.
/// ``separated`` lists ``(a, b)`` pairs of 0-based volume ids whose surfaces
/// come within the contact tolerance although the solids do not touch, so the
/// gap between them is kept rather than filled.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "_mesh_to_arrow", signature = (
    path,
    vertices,
    triangles,
    triangle_surface_ids,
    triangle_physical_groups,
    tetrahedra=vec![],
    tet_volume_ids=vec![],
    tet_physical_groups=vec![],
    physical_groups_json="{}".to_string(),
    surface_volumes_json="[]".to_string(),
    volume_measures_json="".to_string(),
    imprinted=None,
    contact_tolerance=None,
    overlaps=vec![],
    separated=vec![],
))]
#[allow(clippy::too_many_arguments)]
pub fn mesh_to_arrow(
    path: String,
    vertices: Vec<f64>,
    triangles: Vec<u32>,
    triangle_surface_ids: Vec<u32>,
    triangle_physical_groups: Vec<i32>,
    tetrahedra: Vec<u32>,
    tet_volume_ids: Vec<u32>,
    tet_physical_groups: Vec<i32>,
    physical_groups_json: String,
    surface_volumes_json: String,
    volume_measures_json: String,
    imprinted: Option<bool>,
    contact_tolerance: Option<f64>,
    overlaps: Vec<(u32, u32)>,
    separated: Vec<(u32, u32)>,
) -> PyResult<()> {
    write_mesh_file(
        Some(&path),
        vertices,
        triangles,
        triangle_surface_ids,
        triangle_physical_groups,
        tetrahedra,
        tet_volume_ids,
        tet_physical_groups,
        physical_groups_json,
        surface_volumes_json,
        volume_measures_json,
        imprinted,
        contact_tolerance,
        overlaps.into_iter().map(|(l, h)| [l, h]).collect(),
        separated.into_iter().map(|(a, b)| [a, b]).collect(),
    )
    .map(|_| ())
}

/// Physical group id for a solid: group ids equal solid ids, and a solid
/// without a material tag maps to the -1 sentinel.
fn pg_of(solid_id: u32, n_tags: usize) -> i32 {
    if solid_id >= 1 && solid_id as usize <= n_tags {
        solid_id as i32
    } else {
        -1
    }
}

/// Finalize the CAD pipeline's mesh and write it to an Arrow IPC file, or
/// return the file's bytes when ``path`` is ``None``.
///
/// Runs the whole export in the compiled core: assigns each
/// triangle and tet the physical group of its first owning solid, offsets the
/// per-solid tet blocks into the global vertex array, builds the physical-group
/// and surface-to-volume topology metadata, and writes the file. The Python
/// exporter does no per-element work.
///
/// Args:
///     path: Output file path, or ``None`` to return the bytes.
///     vertices: Global ``[x, y, z]`` vertex array (tet vertex blocks appended).
///     triangles: Per-triangle global vertex indices.
///     triangle_surface_ids: 1-based surface id per triangle.
///     triangle_face_ids: BRep face id per triangle.
///     solid_faces: ``(solid_id, face_ids)`` pairs in ascending solid order.
///     material_tags: Material tag per solid; solid ``i + 1`` carries tag ``i``.
///     face_to_surface_id: ``(face_id, surface_id)`` pairs (surface ids 1-based).
///     face_solid_reversed: ``(solid_id, face_id) -> reversed`` orientation map.
///     tet_blocks: ``(solid_id, vertex_offset, tets)`` per tetrahedralized solid.
///     boundary_tags: ``(boundary_name, surface_ids)`` pairs written as
///         ``dim=2`` ``boundary:<name>`` physical groups (surface ids 1-based).
///     imprinted: Whether the assembly was imprinted before meshing. ``False``
///         makes :class:`MeshGeometry` track the mesh discontinuously.
///     contact_tolerance: For a mesh that was not imprinted, the distance
///         (cm) within which two solids' surfaces count as touching.
///     overlaps: For a mesh that was not imprinted, ``(low, high)`` solid
///         pairs (1-based solid ids) that overlap; where they do, the cell is
///         ``high``.
///     volume_measures: Optional volume (cm³) per solid, in solid order,
///         written instead of the volumes the reader would compute from the
///         surfaces (for solids that give up an overlap).
///     separated: For a mesh that was not imprinted, ``(a, b)`` solid pairs
///         (1-based solid ids) within the contact tolerance in the mesh that
///         do not touch in the CAD, so the gap between them is kept.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "_cad_mesh_to_arrow", signature = (
    path,
    vertices,
    triangles,
    triangle_surface_ids,
    triangle_face_ids,
    solid_faces,
    material_tags,
    face_to_surface_id,
    face_solid_reversed,
    tet_blocks=vec![],
    boundary_tags=vec![],
    imprinted=true,
    contact_tolerance=None,
    overlaps=vec![],
    volume_measures=None,
    separated=vec![],
))]
#[allow(clippy::too_many_arguments)]
pub fn cad_mesh_to_arrow(
    py: Python<'_>,
    path: Option<String>,
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    triangle_surface_ids: Vec<u32>,
    triangle_face_ids: Vec<i64>,
    solid_faces: Vec<(u32, Vec<i64>)>,
    material_tags: Vec<String>,
    face_to_surface_id: Vec<(i64, u32)>,
    face_solid_reversed: HashMap<(u32, i64), bool>,
    tet_blocks: Vec<(u32, usize, Vec<[u32; 4]>)>,
    boundary_tags: Vec<(String, Vec<u32>)>,
    imprinted: bool,
    contact_tolerance: Option<f64>,
    overlaps: Vec<(u32, u32)>,
    volume_measures: Option<Vec<f64>>,
    separated: Vec<(u32, u32)>,
) -> PyResult<Option<Py<pyo3::types::PyBytes>>> {
    use yamt::mesh::cad_build::{
        face_owners, flatten_tet_blocks, surface_volume_pairs, triangle_owner_ids,
    };

    let owners = face_owners(&solid_faces);
    let n_tags = material_tags.len();

    let triangle_physical_groups: Vec<i32> = triangle_owner_ids(&triangle_face_ids, &owners)
        .into_iter()
        .map(|s| if s > 0 { pg_of(s as u32, n_tags) } else { -1 })
        .collect();

    let (tets, tet_volume_ids) = flatten_tet_blocks(&tet_blocks);
    let tet_physical_groups: Vec<i32> = tet_volume_ids.iter().map(|&s| pg_of(s, n_tags)).collect();

    let surface_volumes = surface_volume_pairs(&face_to_surface_id, &owners, &face_solid_reversed);

    let bytes = write_mesh_file(
        path.as_deref(),
        vertices.into_iter().flatten().collect(),
        triangles.into_iter().flatten().collect(),
        triangle_surface_ids,
        triangle_physical_groups,
        tets.into_iter().flatten().collect(),
        tet_volume_ids,
        tet_physical_groups,
        physical_groups_json(&material_tags, &boundary_tags),
        serde_json::to_string(&surface_volumes).expect("serializing surface_volumes"),
        volume_measures
            .map(|v| serde_json::to_string(&v).expect("serializing volume_measures"))
            .unwrap_or_default(),
        Some(imprinted),
        contact_tolerance,
        overlaps
            .into_iter()
            .map(|(low, high)| {
                if low == 0 || high == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "overlaps take 1-based solid ids",
                    ));
                }
                Ok([low - 1, high - 1])
            })
            .collect::<PyResult<_>>()?,
        separated
            .into_iter()
            .map(|(a, b)| {
                if a == 0 || b == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "separated takes 1-based solid ids",
                    ));
                }
                Ok([a - 1, b - 1])
            })
            .collect::<PyResult<_>>()?,
    )?;
    Ok(bytes.map(|b| pyo3::types::PyBytes::new(py, &b).unbind()))
}

/// Per-cell volume and material labels for the CAD VTKHDF export.
///
/// Returns ``(tri_volume_ids, tri_material_ids, tets, tet_volume_ids)``: the
/// owning solid id (1-based, -1 when unowned) and material tag index (0-based,
/// -1 when unowned) per triangle, plus the per-solid tet blocks flattened into
/// the global vertex array with the owning solid id per tet.
///
/// Args:
///     triangle_face_ids: BRep face id per triangle.
///     solid_faces: ``(solid_id, face_ids)`` pairs in ascending solid order.
///     tet_blocks: ``(solid_id, vertex_offset, tets)`` per tetrahedralized solid.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "_cad_mesh_labels", signature = (triangle_face_ids, solid_faces, tet_blocks=vec![]))]
#[allow(clippy::type_complexity)]
pub fn cad_mesh_labels(
    triangle_face_ids: Vec<i64>,
    solid_faces: Vec<(u32, Vec<i64>)>,
    tet_blocks: Vec<(u32, usize, Vec<[u32; 4]>)>,
) -> (Vec<i32>, Vec<i32>, Vec<[u32; 4]>, Vec<u32>) {
    use yamt::mesh::cad_build::{face_owners, flatten_tet_blocks, triangle_owner_ids};

    let owners = face_owners(&solid_faces);
    let tri_volume_ids = triangle_owner_ids(&triangle_face_ids, &owners);
    let tri_material_ids: Vec<i32> = tri_volume_ids
        .iter()
        .map(|&s| if s > 0 { s - 1 } else { -1 })
        .collect();
    let (tets, tet_volume_ids) = flatten_tet_blocks(&tet_blocks);
    (tri_volume_ids, tri_material_ids, tets, tet_volume_ids)
}

/// Pairs of solids whose surface meshes overlap deeper than ``depth_tolerance``.
///
/// Every vertex, edge and face interior of each solid's closed boundary is
/// tested against every other solid whose bounding box it reaches (the
/// compiled mesh-level overlap check). Contact is not overlap: a point within
/// ``depth_tolerance`` of the other surface counts as touching it.
///
/// Args:
///     vertices: Global ``[x, y, z]`` vertex array.
///     solids: ``(solid_id, triangles)`` per solid, each its full closed
///         boundary as ``[i, j, k]`` indices into ``vertices``.
///     depth_tolerance: Penetration (3D units) at or below which a feature
///         counts as touching rather than inside.
///     threads: Threads to run the check on, or ``None`` (the default) for
///         rayon's global pool.
///
/// Returns:
///     ``[(solid_a, solid_b, max_depth, exposure), ...]`` for every
///     overlapping pair, ``max_depth`` the deepest penetration found and
///     ``exposure`` an order-of-magnitude estimate of the fraction of
///     isotropic tracks through the model that cross the overlap.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "_solid_overlaps", signature = (vertices, solids, depth_tolerance, threads=None))]
pub fn solid_overlaps(
    vertices: Vec<[f64; 3]>,
    solids: Vec<(usize, Vec<[usize; 3]>)>,
    depth_tolerance: f64,
    threads: Option<usize>,
) -> PyResult<Vec<(usize, usize, f64, f64)>> {
    let found = on_threads(threads, || {
        transport_mesher::overlap::find_solid_overlaps(&vertices, &solids, &[], depth_tolerance)
    })?;
    Ok(found
        .into_iter()
        .map(|o| (o.solid_a, o.solid_b, o.max_depth, o.exposure))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::physical_groups_json;

    #[test]
    fn physical_groups_json_materials_only() {
        let json = physical_groups_json(&["fuel".into(), "moderator".into()], &[]);
        assert_eq!(
            json,
            r#"{"1":{"dim":3,"name":"mat:fuel"},"2":{"dim":3,"name":"mat:moderator"}}"#
        );
    }

    #[test]
    fn physical_groups_json_appends_boundary_groups_after_materials() {
        let json = physical_groups_json(
            &["fuel".into(), "moderator".into()],
            &[("vacuum".into(), vec![2, 3, 4, 5, 6, 7])],
        );
        assert_eq!(
            json,
            r#"{"1":{"dim":3,"name":"mat:fuel"},"2":{"dim":3,"name":"mat:moderator"},"3":{"dim":2,"name":"boundary:vacuum","surface_ids":[2,3,4,5,6,7]}}"#
        );
    }
}
