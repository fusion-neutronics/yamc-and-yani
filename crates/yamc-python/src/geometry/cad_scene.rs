//! The Python binding of transport-mesher's tet mesher.

use std::collections::BTreeMap;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use yani_python::stub::gen_stub_pyfunction;

use super::cad::on_threads;
use transport_mesher::volume::solids::{mesh_solids, Fill, Solid};

// The "pre-oriented to positive volume" claim below is an INVARIANT transport-mesher
// enforces and re-checks at its own emission boundary (see
// `transport_mesher::volume::VolumeOutput::first_non_positive_tet`), not an incidental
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
/// Returns ``(vertices, triangles, parent, tets, conform, unmatched, too_thin)``: the
/// input vertices keep their indices, ``parent`` is the input triangle each
/// triangle is part of, ``tets`` holds each solid's, those of ``to_mesh``
/// first, ``conform`` says what the repair did, ``unmatched`` is how many
/// triangles are not a face of the tets of every solid they bound and ``too_thin``
/// names the solids whose walls are too thin for their target edge length, so that
/// the tets there are flat. The work runs on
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
    Vec<String>,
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
    let too_thin = out.too_thin.iter().map(|&s| names[s].clone()).collect();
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
        too_thin,
    ))
}
