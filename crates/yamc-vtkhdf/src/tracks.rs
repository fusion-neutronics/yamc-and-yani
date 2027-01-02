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
            let group = root.create_group(kind);
            add_count(group, "NumberOfCells", offsets.len() - 1)?;
            add_count(group, "NumberOfConnectivityIds", n_points)?;
            column(group, "Offsets", offsets)?;
            column(group, "Connectivity", (0..n_points as i64).collect())?;
        }

        let points = root.create_group("PointData");
        column(points, "energy", lines.energy)?;
        column(points, "weight", lines.weight)?;
        column(points, "event_type", integers(lines.event_type))?;
        column(points, "cell_id", lines.cell_id)?;

        let cells = root.create_group("CellData");
        column(cells, "particle_type", integers(lines.particle_type))?;
        column(cells, "particle_id", integers(lines.particle_id))?;
        column(cells, "parent_id", lines.parent_id)?;
        column(cells, "generation", integers(lines.generation))?;
        column(cells, "history", integers(lines.history))?;
        Ok(())
    })
}
