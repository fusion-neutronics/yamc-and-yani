//! Particle tracks, one polyline each.

use std::path::Path;

use bytemuck::Pod;
use hdf5_pure::{AttrValue, GroupBuilder, H5Element};
use yamc::track::{ParticleType, TrackEventType, TrackStorage};

use crate::file::{dataset, vtk_type, write, Result};
use crate::layout::{add_count, add_points};

fn column<T: Pod + Send + Sync + H5Element>(
    group: &mut GroupBuilder,
    name: &str,
    values: Vec<T>,
) -> Result<()> {
    dataset(group, name, &[values.len()], values)?;
    Ok(())
}

/// Codes and ids as the 64-bit integers they are written as.
fn integers<T: TryInto<i64>>(values: Vec<T>) -> Vec<i64> {
    let to_i64 = |value: T| value.try_into().unwrap_or(i64::MAX);
    values.into_iter().map(to_i64).collect()
}

/// Write one polyline per track. Each point has `energy` (eV, after the
/// event), `weight`, `event_type` and `cell_id`; each line `particle_type`,
/// `particle_id`, `parent_id`, `generation` and `history`. What the type codes
/// mean is in the root attributes `event_type_names` and
/// `particle_type_names`.
pub fn write_tracks(path: &Path, tracks: &TrackStorage, length_unit: &str) -> Result<()> {
    let lines = tracks.polylines();
    let n_points = lines.points.len();
    write(path, length_unit, |root, unit| {
        vtk_type(root, "PolyData", [2, 1], unit);
        let mut names = |attribute, names: Vec<String>| {
            root.set_attr(attribute, AttrValue::VarLenAsciiStringArray(names));
        };
        names(
            "event_type_names",
            TrackEventType::ALL.map(|t| t.to_string()).to_vec(),
        );
        names(
            "particle_type_names",
            [ParticleType::Neutron, ParticleType::Photon]
                .map(|p| p.to_string())
                .to_vec(),
        );
        add_count(root, "NumberOfPoints", n_points)?;
        add_points(root, &lines.points, unit)?;
        // PolyData has all four kinds of cell; only the lines are used.
        for kind in ["Vertices", "Lines", "Polygons", "Strips"] {
            let (offsets, n_points) = match kind {
                "Lines" => (lines.offsets.clone(), n_points),
                _ => (vec![0], 0),
            };
            let mut group = root.create_group(kind);
            add_count(&mut group, "NumberOfCells", offsets.len() - 1)?;
            add_count(&mut group, "NumberOfConnectivityIds", n_points)?;
            column(&mut group, "Offsets", offsets)?;
            column(&mut group, "Connectivity", (0..n_points as i64).collect())?;
            root.add_group(group.finish());
        }

        let mut points = root.create_group("PointData");
        column(&mut points, "energy", lines.energy)?;
        column(&mut points, "weight", lines.weight)?;
        column(&mut points, "event_type", integers(lines.event_type))?;
        column(&mut points, "cell_id", lines.cell_id)?;
        root.add_group(points.finish());

        let mut cells = root.create_group("CellData");
        column(&mut cells, "particle_type", integers(lines.particle_type))?;
        column(&mut cells, "particle_id", integers(lines.particle_id))?;
        column(&mut cells, "parent_id", lines.parent_id)?;
        column(&mut cells, "generation", integers(lines.generation))?;
        column(&mut cells, "history", integers(lines.history))?;
        root.add_group(cells.finish());
        Ok(())
    })
}
