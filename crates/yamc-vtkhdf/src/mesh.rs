//! Triangle and tet meshes.

use std::path::Path;

use crate::file::{dataset, write, Result};
use crate::layout::{unstructured_grid, VTK_TETRA, VTK_TRIANGLE};

/// The point indices of `cells`, one cell after another.
fn corners<const N: usize>(cells: &[[u32; N]]) -> impl Iterator<Item = i64> {
    cells.iter().flatten().map(|&i| i.into())
}

/// Write `mesh`'s tets, each with the arrays `cell_data`, after its triangles
/// where `with_triangles`.
fn write_mesh(
    path: &Path,
    mesh: &yamt::MeshGeometry,
    with_triangles: bool,
    cell_data: Vec<(&str, Vec<i64>)>,
    length_unit: &str,
) -> Result<()> {
    let topology = &mesh.topology;
    let triangles: &[_] = if with_triangles {
        &topology.triangles
    } else {
        &[]
    };
    let tets = &topology.tetrahedra;
    write(path, length_unit, |root, unit| {
        let cells = [(VTK_TRIANGLE, triangles.len()), (VTK_TETRA, tets.len())];
        let connectivity = corners(triangles).chain(corners(tets)).collect();
        unstructured_grid(root, &topology.vertices, connectivity, &cells, unit)?;
        let mut group = root.create_group("CellData");
        for (name, values) in cell_data {
            dataset(&mut group, name, &[values.len()], values)?;
        }
        root.add_group(group.finish());
        Ok(())
    })
}

/// The 0-based volume of each tet, -1 for a tet in none.
fn tet_volumes(mesh: &yamt::MeshGeometry) -> impl Iterator<Item = i64> {
    let volumes = mesh.topology.tet_volume_ids.iter();
    volumes.map(|v| v.map_or(-1, i64::from))
}

/// Write a geometry's triangles and tets. Each has `volume_id`, the 1-based
/// volume it belongs to, and `material_id`, the 0-based one, both -1 where it
/// is in no volume. A triangle two volumes share has the first of them.
pub fn write_mesh_geometry(
    path: &Path,
    mesh: &yamt::MeshGeometry,
    length_unit: &str,
) -> Result<()> {
    let topology = &mesh.topology;
    let mut volumes = vec![-1; topology.triangles.len()];
    for (volume, surfaces) in topology.volume_surfaces.iter().enumerate() {
        for &(surface, _) in surfaces {
            for i in topology.surface_tri_ranges[surface as usize].clone() {
                let owner = &mut volumes[topology.surface_tri_indices[i as usize] as usize];
                if *owner < 0 {
                    *owner = volume as i64;
                }
            }
        }
    }
    volumes.extend(tet_volumes(mesh));
    let from_one = |&v: &i64| if v < 0 { -1 } else { v + 1 };
    let volume_ids = volumes.iter().map(from_one).collect();
    let cell_data = vec![("volume_id", volume_ids), ("material_id", volumes)];
    write_mesh(path, mesh, true, cell_data, length_unit)
}

/// Write the tets of a tally mesh, each with its 0-based `region_id`.
pub fn write_tally_mesh(path: &Path, mesh: &yamt::MeshGeometry, length_unit: &str) -> Result<()> {
    let cell_data = vec![("region_id", tet_volumes(mesh).collect())];
    write_mesh(path, mesh, false, cell_data, length_unit)
}
