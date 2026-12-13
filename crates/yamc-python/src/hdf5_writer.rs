//! HDF5 output for the VTK-HDF exporters, written by the pure-Rust `hdf5-pure`
//! crate so the wheel needs neither the HDF5 C library nor h5py.
//!
//! The Python `to_vtkhdf` writers (`yamc/vtkhdf.py`, `yamc/_vtkhdf_writer.py`)
//! decide what a file holds. They describe it through the two classes here,
//! [`PyHdf5File`] and [`PyHdf5Group`].
//!
//! # When the file is written
//!
//! A small file is recorded in memory and written in one go when it is closed.
//! `hdf5-pure` copies each array while it stages a file, so doing that for a
//! large file would hold every array twice at the peak. To avoid it, once the
//! datasets waiting to be written reach [`FLUSH_BYTES`] they are written and
//! their arrays released, and the same happens each time that much has
//! gathered again. The first of those writes creates the file from what has
//! been described so far, and the later ones add to it in place. The peak is
//! then about `FLUSH_BYTES` plus twice the largest dataset, whatever the size
//! of the file.
//!
//! The file stays open for editing between those writes and is synchronized
//! to disk once, when it is closed. Synchronizing at every write would cost
//! about as much again in time and protect nothing: a file whose writer
//! stopped part way is incomplete whichever of its parts are durable.
//!
//! The remaining copy of each dataset is `hdf5-pure`'s: its public API takes a
//! slice and copies it. It has an input that produces a dataset's bytes while
//! the file is written, but that is not public in 0.48.
//!
//! So this staging is a stopgap. From 0.49 that input is public
//! (`DatasetBuilder::with_data_producer`), and with it a file of any size can
//! be written in one go with no copy. Moving to it and removing the staging is
//! the follow-up once 0.49 is released.
//!
//! # The multi-block workaround
//!
//! A VTK-HDF `PartitionedDataSetCollection` (the two-block `Model.to_vtkhdf`
//! file) needs two HDF5 features that `hdf5-pure` 0.48 cannot produce when it
//! creates a file:
//!
//! - groups that track link creation order
//!   (<https://github.com/CramBL/hdf5-pure/issues/1540>)
//! - soft links (<https://github.com/CramBL/hdf5-pure/issues/1541>)
//!
//! It can add to a file that already has them. So a file opened with `blocks`
//! starts from a skeleton made once with h5py and embedded below, which holds
//! only those parts, and everything else is added in place.
//!
//! Once both issues are resolved, a collection can be created through
//! `FileBuilder` like any other file, and `blocks`, the skeletons in
//! `vtkhdf_templates/` and `scripts/make_vtkhdf_collection_templates.py` can go.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use hdf5_pure::{
    AttrValue, DatasetBuilder, File, FileAccessProperties, FileBuilder, FileLocking, Group,
    GroupBuilder, SyncPolicy,
};
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyString};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// How many bytes of datasets may wait in memory before they are written.
///
/// Files smaller than this are written in one go, exactly as they would be
/// with no limit. It is also about how much memory a write adds on top of the
/// largest dataset, so it trades memory for fewer, larger writes.
const FLUSH_BYTES: u64 = 32 * 1024 * 1024;

/// The block names a collection may hold, and the skeleton for each order.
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

/// Generates [`ArrayData`], one variant per element type a dataset can have.
macro_rules! array_data {
    ($($variant:ident: $ty:ty => $stage:ident,)*) => {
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

            /// The size of the array's elements in bytes.
            fn nbytes(&self, py: Python<'_>) -> u64 {
                match self {
                    $(
                        Self::$variant(array) => {
                            (array.bind(py).len() * std::mem::size_of::<$ty>()) as u64
                        }
                    )*
                }
            }

            /// Hands the array's elements and shape to `builder`.
            fn stage(&self, py: Python<'_>, builder: &mut DatasetBuilder) -> PyResult<()> {
                match self {
                    $(
                        Self::$variant(array) => {
                            let array = array.bind(py);
                            let shape: Vec<u64> =
                                array.shape().iter().map(|&n| n as u64).collect();
                            let view = array.try_readonly().map_err(|e| {
                                PyRuntimeError::new_err(format!(
                                    "a dataset's array is being modified while it is written: {e}"
                                ))
                            })?;
                            builder.$stage(view.as_slice()?).with_shape(&shape);
                        }
                    )*
                }
                Ok(())
            }
        }
    };
}

array_data! {
    F64: f64 => with_f64_data,
    F32: f32 => with_f32_data,
    I64: i64 => with_i64_data,
    I32: i32 => with_i32_data,
    I16: i16 => with_i16_data,
    I8: i8 => with_i8_data,
    U64: u64 => with_u64_data,
    U32: u32 => with_u32_data,
    U16: u16 => with_u16_data,
    U8: u8 => with_u8_data,
}

/// A dataset waiting to be written.
struct DatasetNode {
    data: ArrayData,
    attrs: Vec<(String, AttrValue)>,
}

enum Child {
    /// A group, by its index in [`Writer::groups`].
    Group(usize),
    /// A dataset that is still in memory.
    Dataset(DatasetNode),
    /// A dataset already in the file. Its array has been released, and the
    /// entry stays so the name cannot be used twice.
    WrittenDataset,
}

struct Attr {
    name: String,
    value: AttrValue,
    /// Whether the file already holds this value.
    on_disk: bool,
}

/// A group of the file. Attributes and children keep the order they were added
/// in.
#[derive(Default)]
struct GroupNode {
    attrs: Vec<Attr>,
    children: Vec<(String, Child)>,
    /// Whether the group exists in the file.
    on_disk: bool,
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
        match self.attrs.iter_mut().find(|attr| attr.name == name) {
            Some(attr) => {
                attr.value = value;
                attr.on_disk = false;
            }
            None => self.attrs.push(Attr {
                name: name.to_string(),
                value,
                on_disk: false,
            }),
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

fn stage_dataset(
    py: Python<'_>,
    dataset: &DatasetNode,
    builder: &mut DatasetBuilder,
) -> PyResult<()> {
    dataset.data.stage(py, builder)?;
    for (name, value) in &dataset.attrs {
        builder.set_attr(name, value.clone());
    }
    Ok(())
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

/// A file being written: the tree of what it holds, and how much of that has
/// reached the disk.
struct Writer {
    path: PathBuf,
    /// Every group, the root first. Groups refer to each other by index.
    groups: Vec<GroupNode>,
    collection: Option<Collection>,
    flush_bytes: u64,
    /// Bytes of datasets still in memory.
    pending_bytes: u64,
    /// Whether anything has been added since the last write.
    dirty: bool,
    /// Whether this writer has put a file at `path`.
    file_exists: bool,
    /// The file, open for editing, from the first time something is added in
    /// place until it is closed.
    session: Option<File>,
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
        self.dirty = true;
        Ok(index)
    }

    fn set_attr(&mut self, group: usize, name: &str, value: AttrValue) -> PyResult<()> {
        self.check_open()?;
        self.groups[group].set_attr(name, value)?;
        self.dirty = true;
        Ok(())
    }

    fn create_dataset(
        &mut self,
        py: Python<'_>,
        group: usize,
        name: &str,
        dataset: DatasetNode,
    ) -> PyResult<()> {
        self.check_open()?;
        self.groups[group].check_free(name)?;
        self.pending_bytes += dataset.data.nbytes(py);
        self.groups[group]
            .children
            .push((name.to_string(), Child::Dataset(dataset)));
        self.dirty = true;
        if self.pending_bytes >= self.flush_bytes {
            self.flush(py, false)?;
        }
        Ok(())
    }

    /// Writes everything not yet in the file. `closing` says the description
    /// is complete, which a collection needs to know to check its blocks.
    ///
    /// A failure abandons the file: what is on disk may be incomplete, so it
    /// is removed if this writer is known to have put it there.
    fn flush(&mut self, py: Python<'_>, closing: bool) -> PyResult<()> {
        let written = self.write_pending(py, closing);
        match written {
            Ok(()) => self.mark_written(),
            Err(_) => self.abandon(),
        }
        written
    }

    fn write_pending(&mut self, py: Python<'_>, closing: bool) -> PyResult<()> {
        if self.collection.is_some() {
            self.prepare_collection(closing)?;
        }
        if !self.file_exists {
            // Nothing is on disk yet, so this is the whole file so far.
            self.create_file(py)
        } else if self.dirty {
            self.add_to_file(py)
        } else {
            Ok(())
        }
    }

    /// Checks that a collection holds its blocks and nothing else, and marks
    /// the groups its skeleton already has as being in the file.
    fn prepare_collection(&mut self, closing: bool) -> PyResult<()> {
        let Some(collection) = &self.collection else {
            return Ok(());
        };
        let blocks = collection.blocks;
        let vtkhdf = match self.groups[ROOT].children.as_slice() {
            [] if !closing => return Ok(()),
            [(name, Child::Group(index))] if name == "VTKHDF" => *index,
            _ => {
                return Err(PyValueError::new_err(
                    "a block collection needs exactly one top-level group, 'VTKHDF'",
                ));
            }
        };
        let mut present = Vec::with_capacity(blocks.len());
        for (name, child) in &self.groups[vtkhdf].children {
            match child {
                Child::Group(index) => present.push((name.as_str(), *index)),
                Child::Dataset(_) | Child::WrittenDataset => {
                    return Err(PyValueError::new_err(format!(
                        "a block collection's 'VTKHDF' group may hold only block groups, \
                         but {name:?} is a dataset"
                    )));
                }
            }
        }
        let names: Vec<&str> = present.iter().map(|(name, _)| *name).collect();
        let expected = if closing {
            blocks
        } else {
            &blocks[..names.len().min(blocks.len())]
        };
        if names != expected {
            return Err(PyValueError::new_err(format!(
                "this block collection was opened for the blocks {blocks:?}, in that order, \
                 but holds {names:?}"
            )));
        }
        let indices: Vec<usize> = present.iter().map(|(_, index)| *index).collect();
        self.groups[vtkhdf].on_disk = true;
        for index in indices {
            self.groups[index].on_disk = true;
        }
        Ok(())
    }

    /// Creates the file from everything described so far.
    ///
    /// `file_exists` becomes true only once a file of this writer's is known
    /// to be at `path`. If creating it fails before that, whatever is there is
    /// left alone: it may be a file this writer was not able to replace.
    fn create_file(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(collection) = &self.collection {
            std::fs::write(&self.path, collection.skeleton)?;
            self.file_exists = true;
            return self.add_to_file(py);
        }
        let mut builder = FileBuilder::new();
        for (name, child) in &self.groups[ROOT].children {
            // `create_group` is the only way to add to the root, so every
            // member is a group.
            if let Child::Group(index) = child {
                let mut top = builder.create_group(name);
                self.build_group(py, *index, &mut top)?;
                builder.add_group(top.finish());
            }
        }
        builder.write(&self.path).map_err(hdf5_error)?;
        self.file_exists = true;
        Ok(())
    }

    /// Copies group `index` into `builder`, depth first.
    fn build_group(
        &self,
        py: Python<'_>,
        index: usize,
        builder: &mut GroupBuilder,
    ) -> PyResult<()> {
        let node = &self.groups[index];
        for attr in &node.attrs {
            builder.set_attr(&attr.name, attr.value.clone());
        }
        for (name, child) in &node.children {
            match child {
                Child::Dataset(dataset) => {
                    stage_dataset(py, dataset, builder.create_dataset(name))?
                }
                Child::Group(group) => {
                    let mut sub = builder.create_group(name);
                    self.build_group(py, *group, &mut sub)?;
                    builder.add_group(sub.finish());
                }
                Child::WrittenDataset => {}
            }
        }
        Ok(())
    }

    /// Adds everything not yet in the file to it, in place.
    fn add_to_file(&mut self, py: Python<'_>) -> PyResult<()> {
        let file = match self.session.take() {
            Some(file) => file,
            None => {
                // This writer created the file and nothing else knows it yet,
                // so there is no one to lock it against. Skipping the lock
                // also keeps this working on filesystems that have none.
                let access = FileAccessProperties::new()
                    .with_locking(FileLocking::Disabled)
                    .with_sync_policy(SyncPolicy::OnClose);
                File::open_rw_with_options(&self.path, access).map_err(hdf5_error)?
            }
        };
        let root = file.root();
        for (name, child) in &self.groups[ROOT].children {
            if let Child::Group(index) = child {
                self.add_group(py, *index, name, &root)?;
            }
        }
        file.commit().map_err(hdf5_error)?;
        self.session = Some(file);
        Ok(())
    }

    /// Whether group `index` or anything below it is not yet in the file.
    fn has_pending(&self, index: usize) -> bool {
        let node = &self.groups[index];
        !node.on_disk
            || node.attrs.iter().any(|attr| !attr.on_disk)
            || node.children.iter().any(|(_, child)| match child {
                Child::Dataset(_) => true,
                Child::Group(group) => self.has_pending(*group),
                Child::WrittenDataset => false,
            })
    }

    /// Brings group `index`, the member `name` of `parent`, up to date in a
    /// file open for editing.
    fn add_group(&self, py: Python<'_>, index: usize, name: &str, parent: &Group) -> PyResult<()> {
        if !self.has_pending(index) {
            return Ok(());
        }
        let node = &self.groups[index];
        let target = if node.on_disk {
            parent.group(name)
        } else {
            parent.create_group(name)
        }
        .map_err(hdf5_error)?;
        for attr in node.attrs.iter().filter(|attr| !attr.on_disk) {
            target
                .set_attr(&attr.name, attr.value.clone())
                .map_err(hdf5_error)?;
        }
        for (child_name, child) in &node.children {
            match child {
                Child::Dataset(dataset) => {
                    let mut staged = Ok(());
                    target
                        .create_dataset(child_name, |builder| {
                            staged = stage_dataset(py, dataset, builder)
                        })
                        .map_err(hdf5_error)?;
                    staged?;
                }
                Child::Group(group) => self.add_group(py, *group, child_name, &target)?,
                Child::WrittenDataset => {}
            }
        }
        Ok(())
    }

    /// Records that everything described so far is in the file, and releases
    /// the arrays.
    fn mark_written(&mut self) {
        for node in &mut self.groups[1..] {
            node.on_disk = true;
            for attr in &mut node.attrs {
                attr.on_disk = true;
            }
            for (_, child) in &mut node.children {
                if matches!(child, Child::Dataset(_)) {
                    *child = Child::WrittenDataset;
                }
            }
        }
        self.pending_bytes = 0;
        self.dirty = false;
    }

    /// Gives the file up, removing what this writer put on disk so that an
    /// incomplete file is not left looking like a finished one.
    fn abandon(&mut self) {
        if self.stage == Stage::Open {
            // Let go of the file before removing it: Windows does not remove
            // an open file.
            self.session = None;
            if self.file_exists {
                let _ = std::fs::remove_file(&self.path);
            }
            self.stage = Stage::Abandoned;
            // Release the arrays; nothing will read them now.
            self.groups.truncate(1);
            self.groups[ROOT].children.clear();
        }
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        match self.stage {
            Stage::Open => {}
            Stage::Closed => return Ok(()),
            Stage::Abandoned => return self.check_open(),
        }
        // A file that was never written is written now even if it is empty,
        // and a collection is always checked for its blocks.
        if self.dirty || !self.file_exists || self.collection.is_some() {
            self.flush(py, true)?;
        }
        if let Some(file) = self.session.take() {
            // This is where the file is synchronized, so where a write the
            // system had only buffered can still fail.
            if let Err(error) = file.close() {
                self.abandon();
                return Err(hdf5_error(error));
            }
        }
        self.stage = Stage::Closed;
        Ok(())
    }
}

/// An HDF5 file being written to `filename`, replacing any file already there.
///
/// Use it as a context manager: leaving the block closes the file, and
/// leaving it on an exception removes a partly written one instead. Nothing
/// is on disk for certain until then. A small file is written when it is
/// closed, and a large one in stages as its datasets are added.
///
/// With `blocks`, the file is a VTK-HDF PartitionedDataSetCollection. It must
/// then hold one top-level group, `VTKHDF`, whose member groups are exactly
/// those blocks in that order. The writer adds what the collection layout
/// needs around them: link creation-order tracking on `VTKHDF` and on each
/// block, and an `Assembly` group with a soft link to each block. Only
/// `geometry` and `source`, one of each in either order, are supported,
/// because the file starts from a skeleton made for those two. The comment at
/// the top of `hdf5_writer.rs` explains why, and when that limit can go.
///
/// `flush_bytes` is how many bytes of datasets may wait in memory before they
/// are written. It is for tests; leave it out otherwise.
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
    #[pyo3(signature = (filename, blocks=None, flush_bytes=None))]
    fn new(
        filename: PathBuf,
        blocks: Option<Vec<String>>,
        flush_bytes: Option<u64>,
    ) -> PyResult<Self> {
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
                flush_bytes: flush_bytes.unwrap_or(FLUSH_BYTES),
                pending_bytes: 0,
                dirty: false,
                file_exists: false,
                session: None,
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

    /// Write whatever is not yet in the file and finish it.
    ///
    /// Closing a closed file does nothing. Nothing can be added afterwards.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        lock(&self.writer).close(py)
    }

    /// Give the file up: remove what has been written of it and write no more.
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
    /// The array is read at some point between this call and the file being
    /// closed, so it must not be modified until then. `attrs` maps attribute
    /// names to values, with the types `set_attr` accepts. A dataset's
    /// attributes can only be given here.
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
        lock(&self.writer).create_dataset(py, self.index, name, DatasetNode { data, attrs })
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
