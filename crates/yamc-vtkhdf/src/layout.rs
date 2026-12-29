//! The VTK data sets the files hold.

use hdf5_pure::{AttrValue, GroupBuilder};

use crate::file::{dataset, vtk_type, Result, Unit};

pub(crate) const VTK_VERTEX: u8 = 1;
pub(crate) const VTK_TRIANGLE: u8 = 5;
pub(crate) const VTK_TETRA: u8 = 10;

/// `points`, as rows of three in `unit`.
pub(crate) fn add_points(group: &mut GroupBuilder, points: &[[f64; 3]], unit: Unit) -> Result<()> {
    let values = points.iter().flatten().map(|x| x * unit.scale).collect();
    dataset(group, "Points", &[points.len(), 3], values)?;
    Ok(())
}

/// A count, which VTK-HDF keeps in an array of one.
pub(crate) fn add_count(group: &mut GroupBuilder, name: &str, count: usize) -> Result<()> {
    dataset(group, name, &[1], vec![count as i64])?;
    Ok(())
}

/// A regular grid of `shape` boxes. Its cell data are indexed `[iz, iy, ix]`.
pub(crate) fn image_data(
    group: &mut GroupBuilder,
    lower_left: [f64; 3],
    spacing: [f64; 3],
    shape: [usize; 3],
    unit: Unit,
) {
    vtk_type(group, "ImageData", [2, 1], unit);
    let scaled = |v: [f64; 3]| AttrValue::F64Array(v.map(|x| x * unit.scale).to_vec());
    group.set_attr(
        "Direction",
        AttrValue::F64Array(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
    );
    group.set_attr("Origin", scaled(lower_left));
    group.set_attr("Spacing", scaled(spacing));
    let extent = shape.iter().flat_map(|&n| [0, n as i32]).collect();
    group.set_attr("WholeExtent", AttrValue::I32Array(extent));
}

/// Cells on shared `points`: `connectivity` lists the points of each in turn,
/// and `cells` says how many there are of each VTK type, in order.
pub(crate) fn unstructured_grid(
    group: &mut GroupBuilder,
    points: &[[f64; 3]],
    connectivity: Vec<i64>,
    cells: &[(u8, usize)],
    unit: Unit,
) -> Result<()> {
    vtk_type(group, "UnstructuredGrid", [2, 1], unit);
    let mut offsets = vec![0i64];
    let mut types = Vec::new();
    for &(kind, count) in cells {
        let corners = match kind {
            VTK_VERTEX => 1,
            VTK_TRIANGLE => 3,
            _ => 4,
        };
        let start = offsets[offsets.len() - 1];
        offsets.extend((1..=count as i64).map(|i| start + i * corners));
        types.resize(types.len() + count, kind);
    }
    add_count(group, "NumberOfPoints", points.len())?;
    add_count(group, "NumberOfCells", types.len())?;
    add_count(group, "NumberOfConnectivityIds", connectivity.len())?;
    add_points(group, points, unit)?;
    dataset(group, "Connectivity", &[connectivity.len()], connectivity)?;
    dataset(group, "Offsets", &[offsets.len()], offsets)?;
    dataset(group, "Types", &[types.len()], types)?;
    Ok(())
}
