//! Voxelized geometries and sampled sources, apart or in one file.
//!
//! A file with both is a VTK-HDF `PartitionedDataSetCollection`. That needs
//! groups that track link creation order, and an `Assembly` group with a soft
//! link to each block. `hdf5-pure` creates the first ([`CreationOrder`]) but
//! not yet the second (<https://github.com/hdf5-pure/hdf5-pure/issues/1541>). It
//! can copy a group holding soft links from another file, though, so
//! `Assembly` is copied in from a skeleton made once with h5py and embedded
//! below.
//!
//! Once soft links can be created, `Assembly` can be written with the rest of
//! the file, and `templates/` and
//! `scripts/make_vtkhdf_collection_templates.py` can go.

use std::path::Path;

use hdf5_pure::{
    AttrValue, CreationOrder, File, FileAccessProperties, FileLocking, GroupBuilder, SyncPolicy,
};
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
                let mut cell_data = group.create_group("CellData");
                for (name, values) in arrays {
                    dataset(&mut cell_data, name, &[nz, ny, nx], values)?;
                }
                group.add_group(cell_data.finish());
            }
            Block::Points {
                points,
                energies,
                source_ids,
            } => {
                let n = points.len();
                let connectivity = (0..n as i64).collect();
                unstructured_grid(group, &points, connectivity, &[(VTK_VERTEX, n)], unit)?;
                let mut point_data = group.create_group("PointData");
                dataset(&mut point_data, "energy", &[n], energies)?;
                dataset(&mut point_data, "source_id", &[n], source_ids)?;
                group.add_group(point_data.finish());
            }
        }
        Ok(())
    }
}

/// Write one block as a plain data set, or a geometry and a source, in either
/// order, as a collection of two.
pub fn write_blocks(path: &Path, blocks: Vec<Block>, length_unit: &str) -> Result<()> {
    let names: Vec<&str> = blocks.iter().map(Block::name).collect();
    let assembly: &[u8] = match names[..] {
        [_] => &[],
        ["geometry", "source"] => include_bytes!("templates/geometry_source.h5"),
        ["source", "geometry"] => include_bytes!("templates/source_geometry.h5"),
        _ => {
            return Err(Error::Invalid(format!(
                "a file holds a geometry, a source, or one of each, got {names:?}"
            )));
        }
    };
    write(path, length_unit, |root, unit| {
        if assembly.is_empty() {
            return blocks
                .into_iter()
                .try_for_each(|block| block.fill(root, unit));
        }
        vtk_type(root, "PartitionedDataSetCollection", [2, 2], unit);
        root.with_link_creation_order(CreationOrder::Indexed);
        for (index, block) in blocks.into_iter().enumerate() {
            let mut group = root.create_group(block.name());
            group.with_link_creation_order(CreationOrder::Indexed);
            group.set_attr("Index", AttrValue::I64(index as i64));
            block.fill(&mut group, unit)?;
            root.add_group(group.finish());
        }
        Ok(())
    })?;
    if !assembly.is_empty()
        && let Err(error) = add_assembly(path, assembly)
    {
        // Not left looking like a finished file.
        let _ = std::fs::remove_file(path);
        return Err(error.into());
    }
    Ok(())
}

/// Copy a collection's `Assembly` group, soft links and all, from `skeleton`
/// into the file at `path`.
fn add_assembly(path: &Path, skeleton: &[u8]) -> std::result::Result<(), hdf5_pure::Error> {
    let source = File::from_bytes(skeleton.to_vec())?;
    // The file has just been created and nothing else knows it yet, so there
    // is no one to lock it against. Skipping the lock also keeps this working
    // on filesystems that have none.
    let access = FileAccessProperties::new()
        .with_locking(FileLocking::Disabled)
        .with_sync_policy(SyncPolicy::OnClose);
    let file = File::open_rw_with_options(path, access)?;
    file.copy_from(&source, "/VTKHDF/Assembly", "/VTKHDF/Assembly")?;
    file.commit()?;
    // Closing synchronizes the file to disk, so a write the system had only
    // buffered can still fail here.
    file.close()
}
