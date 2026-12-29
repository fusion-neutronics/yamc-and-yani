//! Writing the HDF5 file: datasets, and the group every VTK-HDF file is.

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::path::Path;

use bytemuck::Pod;
use hdf5_pure::{
    AttrValue, DatasetBlock, DatasetBuilder, DatasetDataProducer, FileBuilder, FormatError,
    GroupBuilder, H5Element,
};

/// Why a file was not written.
#[derive(Debug)]
pub enum Error {
    /// Something asked for that the object does not have, or that is unknown.
    Invalid(String),
    /// Something VTK-HDF or these writers cannot represent.
    Unsupported(String),
    Io(std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Invalid(message) | Error::Unsupported(message) => f.write_str(message),
            Error::Io(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Error::Invalid(message)
    }
}

impl From<hdf5_pure::Error> for Error {
    fn from(error: hdf5_pure::Error) -> Self {
        Error::Io(match error {
            hdf5_pure::Error::Io(io) => io,
            other => std::io::Error::other(format!("could not write the HDF5 file: {other}")),
        })
    }
}

impl From<FormatError> for Error {
    fn from(error: FormatError) -> Self {
        hdf5_pure::Error::Format(error).into()
    }
}

/// The values of a dataset, handed over a block at a time while the file is
/// written, so they are never copied whole.
struct Values<T>(Vec<T>);

/// How many bytes of a dataset are handed over at a time.
const BLOCK_BYTES: usize = 1 << 20;

impl<T: Pod + Send + Sync> DatasetDataProducer for Values<T> {
    fn block_bytes(
        &self,
        block: DatasetBlock,
        out: &mut Vec<u8>,
    ) -> std::result::Result<(), FormatError> {
        let start = block.first_element() as usize;
        let values = &self.0[start..start + block.element_count() as usize];
        if cfg!(target_endian = "little") {
            out.extend_from_slice(bytemuck::cast_slice(values));
        } else {
            for value in values {
                out.extend(bytemuck::bytes_of(value).iter().rev());
            }
        }
        Ok(())
    }
}

/// Add a dataset of `shape`. What `T` is fixes the type on disk, and VTK's
/// reader wants particular ones.
pub(crate) fn dataset<'a, T: Pod + Send + Sync + H5Element>(
    group: &'a mut GroupBuilder,
    name: &str,
    shape: &[usize],
    values: Vec<T>,
) -> Result<&'a mut DatasetBuilder> {
    debug_assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
    let shape: Vec<u64> = shape.iter().map(|&n| n as u64).collect();
    let block = NonZeroU64::new((BLOCK_BYTES / size_of::<T>()) as u64)
        .expect("a value is smaller than a block");
    let dataset = group.create_dataset(name);
    dataset.with_data_producer(T::datatype()?, &shape, block, Box::new(Values(values)))?;
    Ok(dataset)
}

/// One array of a `CellData` or `PointData` group.
pub(crate) struct Array {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
    pub attrs: Vec<(&'static str, AttrValue)>,
}

/// Add the group `kind` holding `arrays`; of two with one name, the first.
pub(crate) fn data_group(
    parent: &mut GroupBuilder,
    kind: &str,
    arrays: impl IntoIterator<Item = Array>,
) -> Result<()> {
    let mut group = parent.create_group(kind);
    let mut names = HashSet::new();
    for array in arrays {
        if names.insert(array.name.clone()) {
            let dataset = dataset(&mut group, &array.name, &array.shape, array.values)?;
            for (name, value) in array.attrs {
                dataset.set_attr(name, value);
            }
        }
    }
    parent.add_group(group.finish());
    Ok(())
}

/// The unit positions are written in, and the factor to it from cm.
#[derive(Clone, Copy)]
pub(crate) struct Unit<'a> {
    pub name: &'a str,
    pub scale: f64,
}

/// Name the VTK data set type `group` holds, and its unit of length.
pub(crate) fn vtk_type(group: &mut GroupBuilder, kind: &str, version: [i64; 2], unit: Unit) {
    group.set_attr(
        "length_units",
        AttrValue::AsciiString(unit.name.to_string()),
    );
    group.set_attr("Version", AttrValue::I64Array(version.to_vec()));
    group.set_attr("Type", AttrValue::AsciiString(kind.to_string()));
}

/// Write the file at `path` that `fill` lays out in its `VTKHDF` group, with
/// positions in `length_unit`. Missing directories are made.
pub(crate) fn write(
    path: &Path,
    length_unit: &str,
    fill: impl FnOnce(&mut GroupBuilder, Unit) -> Result<()>,
) -> Result<()> {
    let unit = Unit {
        name: length_unit,
        scale: yamc_geo::length_unit_scale("length_unit", length_unit)?,
    };
    let mut file = FileBuilder::new();
    let mut root = file.create_group("VTKHDF");
    fill(&mut root, unit)?;
    file.add_group(root.finish());
    if let Some(directory) = path.parent() {
        std::fs::create_dir_all(directory).map_err(Error::Io)?;
    }
    Ok(file.write(path)?)
}
