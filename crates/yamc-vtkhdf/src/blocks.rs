//! Voxelized geometries and sampled sources, apart or in one file.
//!
//! A file with both is a VTK-HDF `PartitionedDataSetCollection`: a group for
//! each block, and an `Assembly` group with a soft link to each. All of them
//! track the order their links were made in, which is the order of the blocks.

use std::path::Path;

use hdf5_pure::{AttrValue, CreationOrder, GroupBuilder, SoftLink};
use yamc_geo::{BoundingBox, VoxelGrid};
use yamc_source::source::ParticleSource;

use crate::file::{dataset, vtk_type, write, Error, Result, Unit};
use crate::layout::{image_data, unstructured_grid, VTK_VERTEX};

type Point = (f64, f64, f64);

/// A geometry or a source, sampled and ready to write.
pub enum Block {
    Voxels {
        grid: VoxelGrid,
        /// Cell data by name, in [`VoxelGrid::sample`]'s order.
        arrays: Vec<(&'static str, Vec<i32>)>,
    },
    Points {
        points: Vec<[f64; 3]>,
        energies: Vec<f64>,
        source_ids: Vec<i32>,
    },
}

/// About `resolution` voxels over `bounds`, which are `what`'s.
fn voxel_grid(what: &str, bounds: &BoundingBox, resolution: usize) -> Result<VoxelGrid> {
    if !bounds.is_finite() {
        return Err(Error::Invalid(format!(
            "{what} bounding box is infinite. Use a finite geometry or provide bounds explicitly."
        )));
    }
    Ok(VoxelGrid::fit(bounds, resolution)?)
}

impl Block {
    /// The cell and material ids `ids_at` gives at the centre of each of about
    /// `resolution` voxels over `bounds`, or those of the two that `datasets`
    /// names. `what` they belong to is for error messages.
    pub fn ids(
        what: &str,
        bounds: &BoundingBox,
        resolution: usize,
        datasets: Option<&[String]>,
        ids_at: impl Fn(Point) -> [i32; 2] + Sync,
    ) -> Result<Self> {
        const NAMES: [&str; 2] = ["cell_id", "material_id"];
        let wanted = |name: &str| datasets.is_none_or(|d| d.iter().any(|d| d == name));
        if let Some(unknown) = datasets
            .into_iter()
            .flatten()
            .find(|name| !NAMES.contains(&name.as_str()))
        {
            return Err(Error::Invalid(format!(
                "Unknown dataset(s) {unknown:?}. Valid options: 'material_id', 'cell_id'"
            )));
        }
        let grid = voxel_grid(what, bounds, resolution)?;
        let ids = grid.sample(ids_at);
        let arrays = (0..2)
            .filter(|&i| wanted(NAMES[i]))
            .map(|i| (NAMES[i], ids.iter().map(|ids| ids[i]).collect()))
            .collect();
        Ok(Block::Voxels { grid, arrays })
    }

    /// Which voxels over `bounds` are inside a region: 1, or 0 outside.
    pub fn region(
        bounds: &BoundingBox,
        resolution: usize,
        inside: impl Fn(Point) -> bool + Sync,
    ) -> Result<Self> {
        let grid = voxel_grid("Region", bounds, resolution)?;
        let mask = grid.sample(|point| i32::from(inside(point)));
        Ok(Block::Voxels {
            grid,
            arrays: vec![("region", mask)],
        })
    }

    /// `samples` points in all, each from one of the `sources` picked by
    /// strength as transport picks them.
    pub fn source(sources: &[ParticleSource], samples: usize) -> Result<Self> {
        let (points, energies, source_ids) =
            yamc_source::source::sample_by_strength(sources, samples, None)?;
        Ok(Block::Points {
            points,
            energies,
            source_ids: source_ids.into_iter().map(|id| id as i32).collect(),
        })
    }

    /// The block's name in a file that holds several.
    fn name(&self) -> &'static str {
        match self {
            Block::Voxels { .. } => "geometry",
            Block::Points { .. } => "source",
        }
    }

    fn fill(self, group: &mut GroupBuilder, unit: Unit) -> Result<()> {
        match self {
            Block::Voxels { grid, arrays } => {
                image_data(group, grid.lower_left, grid.spacing, grid.shape, unit);
                let [nx, ny, nz] = grid.shape;
                let cell_data = group.create_group("CellData");
                for (name, values) in arrays {
                    dataset(cell_data, name, &[nz, ny, nx], values)?;
                }
            }
            Block::Points {
                points,
                energies,
                source_ids,
            } => {
                let n = points.len();
                let connectivity = (0..n as i64).collect();
                unstructured_grid(group, &points, connectivity, &[(VTK_VERTEX, n)], unit)?;
                let point_data = group.create_group("PointData");
                dataset(point_data, "energy", &[n], energies)?;
                dataset(point_data, "source_id", &[n], source_ids)?;
            }
        }
        Ok(())
    }
}

/// Write one block as a plain data set, or several, in the order given, as a
/// collection.
pub fn write_blocks(path: &Path, blocks: Vec<Block>, length_unit: &str) -> Result<()> {
    let names: Vec<&str> = blocks.iter().map(Block::name).collect();
    let repeated = (1..names.len()).any(|i| names[..i].contains(&names[i]));
    if names.is_empty() || repeated {
        return Err(Error::Invalid(format!(
            "a file holds one block or more, each of another kind, got {names:?}"
        )));
    }
    write(path, length_unit, |root, unit| {
        if names.len() == 1 {
            return blocks
                .into_iter()
                .try_for_each(|block| block.fill(root, unit));
        }
        vtk_type(root, "PartitionedDataSetCollection", [2, 2], unit);
        root.with_link_creation_order(CreationOrder::Indexed);
        for (index, block) in blocks.into_iter().enumerate() {
            let group = root.create_group(names[index]);
            group.with_link_creation_order(CreationOrder::Indexed);
            group.set_attr("Index", AttrValue::I64(index as i64));
            block.fill(group, unit)?;
        }
        let assembly = root.create_group("Assembly");
        assembly.with_link_creation_order(CreationOrder::Indexed);
        for name in names {
            assembly.create_soft_link(name, SoftLink::new(&format!("/VTKHDF/{name}"))?);
        }
        Ok(())
    })
}
