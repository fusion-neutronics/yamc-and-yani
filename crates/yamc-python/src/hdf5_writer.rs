//! HDF5 output for the VTK-HDF exporters, written by the pure-Rust `hdf5-pure`
//! crate so the wheel needs neither the HDF5 C library nor h5py.
//!
//! The Python `to_vtkhdf` writers (`yamc/vtkhdf.py`, `yamc/_vtkhdf_writer.py`)
//! decide what a file holds. They describe it through the two classes here,
//! [`PyHdf5File`] and [`PyHdf5Group`].
//!
//! # When the file is written
//!
//! A file is described in memory, each dataset as the numpy array it holds,
//! and written in one go when it is closed. `hdf5-pure` reads each array while
//! it writes the file, [`BLOCK_BYTES`] at a time
//! (`DatasetBuilder::with_data_producer`), so no array is copied whole and the
//! memory the write adds is about one block, whatever the size of the file.
//!
//! The arrays are held until the file is closed. An array the caller keeps
//! anyway costs nothing extra, but a temporary handed over (`points * scale`)
//! stays alive until then too.
//!
//! # The multi-block workaround
//!
//! A VTK-HDF `PartitionedDataSetCollection` (the two-block `Model.to_vtkhdf`
//! file) needs groups that track link creation order, and an `Assembly` group
//! with a soft link to each block. `hdf5-pure` creates the first
//! ([`CreationOrder`]) but not yet the second
//! (<https://github.com/CramBL/hdf5-pure/issues/1541>). It can copy a group
//! holding soft links from another file, though. So a collection is written
//! like any other file, with creation-order tracking on `VTKHDF` and on each
//! block, and its `Assembly` group is then copied in from a skeleton made once
//! with h5py and embedded below.
//!
//! Once soft links can be created, `Assembly` can be written with the rest of
//! the file, and the skeletons in `vtkhdf_templates/`,
//! `scripts/make_vtkhdf_collection_templates.py` and the limit to the blocks
//! they were made for can go.

use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use hdf5_pure::{
    AttrValue, CreationOrder, DatasetBlock, DatasetBuilder, DatasetDataProducer, Datatype, File,
    FileAccessProperties, FileBuilder, FileLocking, FormatError, GroupBuilder, SyncPolicy,
};
use numpy::{Element, PyArray1, PyArrayDyn, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyString};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// How many bytes of an array are read at a time while the file is written.
const BLOCK_BYTES: usize = 1 << 20;

/// The block names a collection may hold, and for each order the skeleton its
/// `Assembly` group is copied from.
const COLLECTION_SKELETONS: [(&[&str], &[u8]); 2] = [
    (
        &["geometry", "source"],
        include_bytes!("vtkhdf_templates/geometry_source.h5"),
    ),
    (
        &["source", "geometry"],
        include_bytes!("vtkhdf_templates/source_geometry.h5"),
    ),
];

/// Hands a numpy array's elements to the file, a block at a time, while it is
/// written.
struct ArrayProducer<T: Element> {
    array: Py<PyArrayDyn<T>>,
}

impl<T: Element + bytemuck::Pod> DatasetDataProducer for ArrayProducer<T> {
    fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError> {
        Python::attach(|py| {
            let array = self.array.bind(py);
            let view = array.try_readonly().map_err(|e| {
                FormatError::Internal(format!(
                    "a dataset's array is being modified while it is written: {e}"
                ))
            })?;
            let elements = view.as_slice().map_err(|e| {
                FormatError::Internal(format!("a dataset's array is no longer contiguous: {e}"))
            })?;
            let start = usize::try_from(block.first_element()).ok();
            let count = usize::try_from(block.element_count()).ok();
            let wanted = start
                .zip(count)
                .and_then(|(start, count)| elements.get(start..start.checked_add(count)?))
                .ok_or_else(|| {
                    FormatError::Internal(
                        "a dataset's array changed size before it was written".to_string(),
                    )
                })?;
            extend_le(out, wanted);
            Ok(())
        })
    }
}

/// Appends `elements` to `out` in little-endian byte order, the order every
/// dataset is declared with.
fn extend_le<T: bytemuck::Pod>(out: &mut Vec<u8>, elements: &[T]) {
    if cfg!(target_endian = "little") {
        out.extend_from_slice(bytemuck::cast_slice(elements));
    } else {
        for element in elements {
            out.extend(bytemuck::bytes_of(element).iter().rev());
        }
    }
}

/// Generates [`ArrayData`], one variant per element type a dataset can have.
macro_rules! array_data {
    ($($variant:ident: $ty:ty => $datatype:ident,)*) => {
        /// A C-contiguous numpy array kept alive until it is written.
        enum ArrayData {
            $($variant(Py<PyArrayDyn<$ty>>),)*
        }

        impl ArrayData {
            /// Wraps `array` if its dtype is one a dataset can be written as.
            fn from_array(array: &Bound<'_, PyAny>) -> Option<Self> {
                $(
                    if let Ok(typed) = array.cast::<PyArrayDyn<$ty>>() {
                        return Some(Self::$variant(typed.clone().unbind()));
                    }
                )*
                None
            }

            /// Has `builder` read the array while the file is written.
            fn stage(self, py: Python<'_>, builder: &mut DatasetBuilder) -> Result<(), FormatError> {
                match self {
                    $(
                        Self::$variant(array) => {
                            let shape: Vec<u64> =
                                array.bind(py).shape().iter().map(|&n| n as u64).collect();
                            let block = NonZeroU64::new(
                                (BLOCK_BYTES / std::mem::size_of::<$ty>()) as u64,
                            )
                            .expect("an element is smaller than a block");
                            builder.with_data_producer(
                                Datatype::$datatype(),
                                &shape,
                                block,
                                Box::new(ArrayProducer { array }),
                            )?;
                        }
                    )*
                }
                Ok(())
            }
        }
    };
}

array_data! {
    F64: f64 => f64,
    F32: f32 => f32,
    I64: i64 => i64,
    I32: i32 => i32,
    I16: i16 => i16,
    I8: i8 => i8,
    U64: u64 => u64,
    U32: u32 => u32,
    U16: u16 => u16,
    U8: u8 => u8,
}

/// A dataset waiting to be written.
struct DatasetNode {
    data: ArrayData,
    attrs: Vec<(String, AttrValue)>,
}

enum Child {
    /// A group, by its index in [`Writer::groups`].
    Group(usize),
    Dataset(DatasetNode),
}

/// A group of the file. Attributes and children keep the order they were added
/// in.
#[derive(Default)]
struct GroupNode {
    attrs: Vec<(String, AttrValue)>,
    children: Vec<(String, Child)>,
    /// Whether the group tracks and indexes the creation order of its members.
    track_order: bool,
}

fn check_name(name: &str) -> PyResult<()> {
    if name.is_empty() || name == "." || name.contains('/') {
        return Err(PyValueError::new_err(format!(
            "invalid HDF5 name {name:?}: it must be non-empty, not '.', and contain no '/'"
        )));
    }
    Ok(())
}

impl GroupNode {
    fn check_free(&self, name: &str) -> PyResult<()> {
        check_name(name)?;
        if self.children.iter().any(|(existing, _)| existing == name) {
            return Err(PyValueError::new_err(format!(
                "the group already has a member named {name:?}"
            )));
        }
        Ok(())
    }

    fn set_attr(&mut self, name: &str, value: AttrValue) -> PyResult<()> {
        check_name(name)?;
        match self.attrs.iter_mut().find(|(existing, _)| existing == name) {
            Some((_, existing)) => *existing = value,
            None => self.attrs.push((name.to_string(), value)),
        }
        Ok(())
    }
}

/// Turns a Python attribute value into the HDF5 attribute it is stored as.
///
/// The mapping follows what h5py does with the same values, so files keep the
/// attribute types they had when h5py wrote them: a `str` is a variable-length
/// UTF-8 string, an integer a 64-bit integer, a float a 64-bit float, and a 1-D
/// numpy array of int64, int32 or float64 an array of that type.
fn attr_value(value: &Bound<'_, PyAny>) -> PyResult<AttrValue> {
    if let Ok(text) = value.cast::<PyString>() {
        return Ok(AttrValue::VarLenString(text.to_string()));
    }
    if let Ok(array) = value.cast::<PyArray1<i64>>() {
        return Ok(AttrValue::I64Array(array.to_vec()?));
    }
    if let Ok(array) = value.cast::<PyArray1<i32>>() {
        return Ok(AttrValue::I32Array(array.to_vec()?));
    }
    if let Ok(array) = value.cast::<PyArray1<f64>>() {
        return Ok(AttrValue::F64Array(array.to_vec()?));
    }
    // Refuse the values Python or numpy would quietly turn into a number:
    // bool is an int in Python, and older numpy converts a one-element array
    // of any type to a scalar, which would drop its dtype and its shape.
    let is_array = value.cast::<PyUntypedArray>().is_ok();
    if !is_array && !value.is_instance_of::<PyBool>() {
        if value.is_instance_of::<PyFloat>() {
            return Ok(AttrValue::F64(value.extract()?));
        }
        if let Ok(integer) = value.extract::<i64>() {
            return Ok(AttrValue::I64(integer));
        }
        if let Ok(float) = value.extract::<f64>() {
            return Ok(AttrValue::F64(float));
        }
    }
    Err(PyTypeError::new_err(format!(
        "unsupported HDF5 attribute value of type {}: expected a str, an int, a float, \
         or a contiguous 1-D numpy array of int64, int32 or float64",
        value.get_type().name()?
    )))
}

fn ascii(value: &str, what: &str) -> PyResult<String> {
    if !value.is_ascii() {
        return Err(PyValueError::new_err(format!(
            "{what} must be ASCII, got {value:?}"
        )));
    }
    Ok(value.to_string())
}

/// Collects the `attrs` argument of `create_dataset`.
fn dataset_attrs(attrs: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<(String, AttrValue)>> {
    let Some(attrs) = attrs else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(attrs.len());
    for (key, value) in attrs.iter() {
        let name: String = key.extract()?;
        check_name(&name)?;
        out.push((name, attr_value(&value)?));
    }
    Ok(out)
}

/// An I/O failure keeps its own Python exception (`FileNotFoundError`,
/// `PermissionError`, ...); anything else is a file `hdf5-pure` refused to
/// build.
fn hdf5_error(error: hdf5_pure::Error) -> PyErr {
    match error {
        hdf5_pure::Error::Io(io) => io.into(),
        other => PyOSError::new_err(format!("could not write the HDF5 file: {other}")),
    }
}

/// A collection file: the blocks it will hold, in order, and its skeleton.
struct Collection {
    blocks: &'static [&'static str],
    skeleton: &'static [u8],
}

/// Where a file is in its life.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Open,
    Closed,
    /// Given up after a failure or an explicit abort. Nothing more is written.
    Abandoned,
}

/// A file being described, to be written when it is closed.
struct Writer {
    path: PathBuf,
    /// Every group, the root first. Groups refer to each other by index.
    groups: Vec<GroupNode>,
    collection: Option<Collection>,
    stage: Stage,
}

type SharedWriter = Arc<Mutex<Writer>>;

fn lock(writer: &SharedWriter) -> MutexGuard<'_, Writer> {
    // A panic while the lock is held leaves the tree as it was, so a poisoned
    // lock is still safe to use.
    writer
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

const ROOT: usize = 0;

/// Checks that a collection holds its blocks and nothing else, and marks the
/// groups VTK's reader walks in creation order: `VTKHDF` and each block.
fn check_collection(groups: &mut [GroupNode], blocks: &[&str]) -> PyResult<()> {
    let vtkhdf = match groups[ROOT].children.as_slice() {
        [(name, Child::Group(index))] if name == "VTKHDF" => *index,
        _ => {
            return Err(PyValueError::new_err(
                "a block collection needs exactly one top-level group, 'VTKHDF'",
            ));
        }
    };
    let mut present = Vec::with_capacity(blocks.len());
    for (name, child) in &groups[vtkhdf].children {
        match child {
            Child::Group(index) => present.push((name.as_str(), *index)),
            Child::Dataset(_) => {
                return Err(PyValueError::new_err(format!(
                    "a block collection's 'VTKHDF' group may hold only block groups, \
                     but {name:?} is a dataset"
                )));
            }
        }
    }
    let names: Vec<&str> = present.iter().map(|(name, _)| *name).collect();
    if names != blocks {
        return Err(PyValueError::new_err(format!(
            "this block collection was opened for the blocks {blocks:?}, in that order, \
             but holds {names:?}"
        )));
    }
    let indices: Vec<usize> = present.iter().map(|(_, index)| *index).collect();
    groups[vtkhdf].track_order = true;
    for index in indices {
        groups[index].track_order = true;
    }
    Ok(())
}

/// Moves group `index` of `groups`, and everything below it, into `builder`.
fn build_group(
    py: Python<'_>,
    groups: &mut [GroupNode],
    index: usize,
    builder: &mut GroupBuilder,
) -> PyResult<()> {
    let node = std::mem::take(&mut groups[index]);
    if node.track_order {
        // Tracked and indexed, as h5py's `track_order=True` makes a group.
        builder.with_link_creation_order(CreationOrder::Indexed);
    }
    for (name, value) in node.attrs {
        builder.set_attr(&name, value);
    }
    for (name, child) in node.children {
        match child {
            Child::Dataset(dataset) => {
                let target = builder.create_dataset(&name);
                dataset
                    .data
                    .stage(py, target)
                    .map_err(|error| hdf5_error(hdf5_pure::Error::Format(error)))?;
                for (attr, value) in dataset.attrs {
                    target.set_attr(&attr, value);
                }
            }
            Child::Group(group) => {
                let mut sub = builder.create_group(&name);
                build_group(py, groups, group, &mut sub)?;
                builder.add_group(sub.finish());
            }
        }
    }
    Ok(())
}

/// Copies a collection's `Assembly` group, soft links and all, from
/// `skeleton` into the file at `path`.
fn add_assembly(path: &Path, skeleton: &[u8]) -> Result<(), hdf5_pure::Error> {
    let source = File::from_bytes(skeleton.to_vec())?;
    // This writer has just created the file and nothing else knows it yet, so
    // there is no one to lock it against. Skipping the lock also keeps this
    // working on filesystems that have none.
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

impl Writer {
    fn check_open(&self) -> PyResult<()> {
        match self.stage {
            Stage::Open => Ok(()),
            Stage::Closed => Err(PyValueError::new_err("the HDF5 file is closed")),
            Stage::Abandoned => Err(PyValueError::new_err("the HDF5 file was abandoned")),
        }
    }

    fn create_group(&mut self, parent: usize, name: &str) -> PyResult<usize> {
        self.check_open()?;
        self.groups[parent].check_free(name)?;
        let index = self.groups.len();
        self.groups.push(GroupNode::default());
        self.groups[parent]
            .children
            .push((name.to_string(), Child::Group(index)));
        Ok(index)
    }

    fn set_attr(&mut self, group: usize, name: &str, value: AttrValue) -> PyResult<()> {
        self.check_open()?;
        self.groups[group].set_attr(name, value)
    }

    fn create_dataset(&mut self, group: usize, name: &str, dataset: DatasetNode) -> PyResult<()> {
        self.check_open()?;
        self.groups[group].check_free(name)?;
        self.groups[group]
            .children
            .push((name.to_string(), Child::Dataset(dataset)));
        Ok(())
    }

    /// Writes the file described by `groups`.
    ///
    /// If the write itself fails, whatever is at `path` is left alone: it may
    /// be a file this writer was not able to replace. If a collection's
    /// `Assembly` cannot be added afterwards, the file is this writer's but
    /// incomplete, so it is removed rather than left looking like a finished
    /// one.
    fn write(&self, py: Python<'_>, mut groups: Vec<GroupNode>) -> PyResult<()> {
        if let Some(collection) = &self.collection {
            check_collection(&mut groups, collection.blocks)?;
        }
        let mut builder = FileBuilder::new();
        for (name, child) in std::mem::take(&mut groups[ROOT].children) {
            // `create_group` is the only way to add to the root, so every
            // member is a group.
            if let Child::Group(index) = child {
                let mut top = builder.create_group(&name);
                build_group(py, &mut groups, index, &mut top)?;
                builder.add_group(top.finish());
            }
        }
        builder.write(&self.path).map_err(hdf5_error)?;
        if let Some(collection) = &self.collection
            && let Err(error) = add_assembly(&self.path, collection.skeleton)
        {
            let _ = std::fs::remove_file(&self.path);
            return Err(hdf5_error(error));
        }
        Ok(())
    }

    /// Gives the file up. Nothing is on disk yet, as nothing is written
    /// before the file is closed.
    fn abandon(&mut self) {
        if self.stage == Stage::Open {
            self.stage = Stage::Abandoned;
            // Release the arrays; nothing will read them now.
            self.groups = vec![GroupNode::default()];
        }
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        match self.stage {
            Stage::Open => {}
            Stage::Closed => return Ok(()),
            Stage::Abandoned => return self.check_open(),
        }
        // Whatever happens, this is the one write, and the arrays are
        // released once it is done.
        let groups = std::mem::replace(&mut self.groups, vec![GroupNode::default()]);
        let written = self.write(py, groups);
        self.stage = if written.is_ok() {
            Stage::Closed
        } else {
            Stage::Abandoned
        };
        written
    }
}

/// An HDF5 file being written to `filename`, replacing any file already there.
///
/// Use it as a context manager: leaving the block closes the file, and
/// leaving it on an exception gives it up instead. Nothing is written until
/// the file is closed, and then all of it at once.
///
/// With `blocks`, the file is a VTK-HDF PartitionedDataSetCollection. It must
/// then hold one top-level group, `VTKHDF`, whose member groups are exactly
/// those blocks in that order. The writer adds what the collection layout
/// needs around them: link creation-order tracking on `VTKHDF` and on each
/// block, and an `Assembly` group with a soft link to each block. Only
/// `geometry` and `source`, one of each in either order, are supported,
/// because `Assembly` is copied from a skeleton made for those two. The
/// comment at the top of `hdf5_writer.rs` explains why, and when that limit
/// can go.
///
/// Private to yamc: the VTK-HDF exporters are its only users, and it covers
/// only what they need.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "_Hdf5File")]
pub struct PyHdf5File {
    writer: SharedWriter,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyHdf5File {
    #[new]
    #[pyo3(signature = (filename, blocks=None))]
    fn new(filename: PathBuf, blocks: Option<Vec<String>>) -> PyResult<Self> {
        let collection = match blocks {
            None => None,
            Some(blocks) => {
                let found = COLLECTION_SKELETONS
                    .iter()
                    .find(|(order, _)| order.iter().copied().eq(blocks.iter().map(String::as_str)));
                let Some((order, skeleton)) = found else {
                    return Err(PyValueError::new_err(format!(
                        "a block collection must hold the blocks 'geometry' and 'source', \
                         one of each, got {blocks:?}"
                    )));
                };
                Some(Collection {
                    blocks: order,
                    skeleton,
                })
            }
        };
        Ok(Self {
            writer: Arc::new(Mutex::new(Writer {
                path: filename,
                groups: vec![GroupNode::default()],
                collection,
                stage: Stage::Open,
            })),
        })
    }

    /// Add a group at the top of the file and return it.
    fn create_group(&self, name: &str) -> PyResult<PyHdf5Group> {
        let index = lock(&self.writer).create_group(ROOT, name)?;
        Ok(PyHdf5Group {
            writer: self.writer.clone(),
            index,
        })
    }

    /// Write the file and finish it.
    ///
    /// Closing a closed file does nothing. Nothing can be added afterwards.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        lock(&self.writer).close(py)
    }

    /// Give the file up: write nothing, and release its arrays.
    fn abort(&self) {
        lock(&self.writer).abandon();
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (exc_type, _exc_value, _traceback))]
    fn __exit__(
        &self,
        py: Python<'_>,
        exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if exc_type.is_some() {
            self.abort();
        } else {
            self.close(py)?;
        }
        Ok(false)
    }
}

/// A group of an HDF5 file being written (see `_Hdf5File`).
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "_Hdf5Group")]
pub struct PyHdf5Group {
    writer: SharedWriter,
    index: usize,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyHdf5Group {
    /// Add a group inside this one and return it.
    fn create_group(&self, name: &str) -> PyResult<PyHdf5Group> {
        let index = lock(&self.writer).create_group(self.index, name)?;
        Ok(PyHdf5Group {
            writer: self.writer.clone(),
            index,
        })
    }

    /// Add a dataset holding `data`.
    ///
    /// `data` is anything `numpy.ascontiguousarray` accepts, converted to
    /// `dtype` when one is given. Pass `dtype` whenever `data` is not already
    /// an array of the intended type: it is what fixes the type on disk, and
    /// VTK-HDF readers require particular ones. The supported types are
    /// float64, float32 and the 8, 16, 32 and 64-bit signed and unsigned
    /// integers.
    ///
    /// The array is held, and read when the file is closed, so it must not be
    /// modified until then. `attrs` maps attribute names to values, with the
    /// types `set_attr` accepts. A dataset's attributes can only be given here.
    #[pyo3(signature = (name, data, dtype=None, attrs=None))]
    fn create_dataset(
        &self,
        py: Python<'_>,
        name: &str,
        data: &Bound<'_, PyAny>,
        dtype: Option<&str>,
        attrs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let numpy = py.import("numpy")?;
        let array = match dtype {
            Some(dtype) => numpy.call_method1("ascontiguousarray", (data, dtype))?,
            None => numpy.call_method1("ascontiguousarray", (data,))?,
        };
        let Some(data) = ArrayData::from_array(&array) else {
            return Err(PyTypeError::new_err(format!(
                "dataset {name:?} has unsupported dtype {}: expected float64, float32, \
                 or an 8, 16, 32 or 64-bit signed or unsigned integer in native byte order",
                array.getattr("dtype")?.str()?
            )));
        };
        let attrs = dataset_attrs(attrs)?;
        lock(&self.writer).create_dataset(self.index, name, DatasetNode { data, attrs })
    }

    /// Set an attribute on this group, replacing one of the same name.
    ///
    /// A `str` is stored as a variable-length UTF-8 string, an `int` as a
    /// 64-bit integer, a `float` as a 64-bit float, and a contiguous 1-D numpy
    /// array of int64, int32 or float64 as an array of that type.
    fn set_attr(&self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        lock(&self.writer).set_attr(self.index, name, attr_value(value)?)
    }

    /// Set a fixed-length ASCII string attribute, as wide as `value`.
    ///
    /// This is the form VTK-HDF requires for a group's `Type`.
    fn set_fixed_ascii_attr(&self, name: &str, value: &str) -> PyResult<()> {
        let value = ascii(value, &format!("attribute {name:?}"))?;
        lock(&self.writer).set_attr(self.index, name, AttrValue::AsciiString(value))
    }

    /// Set an attribute holding an array of variable-length ASCII strings.
    fn set_ascii_strings_attr(&self, name: &str, values: Vec<String>) -> PyResult<()> {
        let what = format!("each string of attribute {name:?}");
        let values = values
            .iter()
            .map(|value| ascii(value, &what))
            .collect::<PyResult<Vec<_>>>()?;
        lock(&self.writer).set_attr(self.index, name, AttrValue::VarLenAsciiStringArray(values))
    }
}
