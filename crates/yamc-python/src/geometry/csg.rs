use crate::geometry::PyCell;
use crate::material::PyMaterial;
use std::collections::{HashMap, HashSet};
use yamc::geometry;

use crate::geometry::PyBoundingBox;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// Result of a volume calculation.
///
/// Attributes:
///     volume: The volume (cm³).
///     standard_deviation: Its standard deviation. For ``stop_reason="no_hits"``, the
///         95% upper bound on the volume instead: ``3 / samples`` of the box
///         sampled.
///     num_hits: Samples that landed inside.
///     samples: Points drawn in the box this volume was sampled in.
///     stop_reason: ``"analytical"`` for an exact volume (``standard_deviation`` 0,
///         nothing sampled), ``"samples"`` (the sample count was taken),
///         ``"relative_error"`` (the target was reached), ``"max_runtime"``
///         (time ran out) or ``"no_hits"`` (no sample landed inside: the
///         volume is 0, below ``standard_deviation``).
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "VolumeResult", from_py_object)]
#[derive(Clone)]
pub struct PyVolumeResult {
    #[pyo3(get)]
    pub volume: f64,
    #[pyo3(get)]
    pub standard_deviation: f64,
    #[pyo3(get)]
    pub num_hits: u64,
    #[pyo3(get)]
    pub samples: u64,
    #[pyo3(get)]
    pub stop_reason: &'static str,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyVolumeResult {
    fn __repr__(&self) -> String {
        format!(
            "VolumeResult(volume={}, standard_deviation={}, num_hits={}, samples={}, stop_reason='{}')",
            self.volume, self.standard_deviation, self.num_hits, self.samples, self.stop_reason
        )
    }
}

impl PyVolumeResult {
    /// An exact volume.
    pub fn analytical(volume: f64) -> Self {
        Self {
            volume,
            standard_deviation: 0.0,
            num_hits: 0,
            samples: 0,
            stop_reason: "analytical",
        }
    }

    /// A sampled volume.
    pub fn sampled(r: &yamc::stochastic_volume::VolumeResult) -> Self {
        Self {
            volume: r.volume,
            standard_deviation: r.standard_deviation,
            num_hits: r.num_hits,
            samples: r.samples,
            stop_reason: r.stop_reason.as_str(),
        }
    }
}

/// The stop conditions of a volume call, checked.
pub fn stop_conditions(
    samples: Option<u64>,
    max_runtime: Option<&Bound<'_, PyAny>>,
    relative_error: Option<f64>,
) -> PyResult<yamc::stochastic_volume::StopConditions> {
    if samples == Some(0) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "samples must be positive",
        ));
    }
    if let Some(r) = relative_error
        && !(r > 0.0 && r.is_finite())
    {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "relative_error must be a positive number, got {r}"
        )));
    }
    Ok(yamc::stochastic_volume::StopConditions {
        samples,
        max_runtime: max_runtime
            .map(crate::distribution::parse_duration)
            .transpose()?,
        relative_error,
    })
}

/// One pair of overlapping cells found by :meth:`Geometry.check_overlaps`:
/// their ids, the estimated `volume` (cm³) they share, its `standard_deviation`, and the
/// number of sampled points (`num_hits`) found in both.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "CellOverlap", from_py_object)]
#[derive(Clone)]
pub struct PyCellOverlap {
    #[pyo3(get)]
    pub cell_ids: (u32, u32),
    #[pyo3(get)]
    pub volume: f64,
    #[pyo3(get)]
    pub standard_deviation: f64,
    #[pyo3(get)]
    pub num_hits: u64,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyCellOverlap {
    fn __repr__(&self) -> String {
        format!(
            "CellOverlap(cell_ids={:?}, volume={}, standard_deviation={}, num_hits={})",
            self.cell_ids, self.volume, self.standard_deviation, self.num_hits
        )
    }
}

/// What :meth:`Geometry.check_overlaps` found.
///
/// Attributes:
///     overlaps: Each overlapping pair of cells, as a :class:`CellOverlap`.
///     gap_volume: Estimated volume (cm³) inside the geometry's vacuum
///         boundary that no cell holds, or None when the geometry has no
///         vacuum boundary to test against.
///     gap_standard_deviation: Standard deviation of ``gap_volume``, or None.
///     missed_volume: An overlap or gap smaller than this (cm³) may have
///         gone unseen: ``3 / samples`` of the geometry's box, the 95% bound
///         for no hits. 0 when exact volumes settled the check.
///     samples: Points sampled, over every box.
///     stop_reason: ``"analytical"`` (the cells' exact volumes add up to the
///         volume inside the vacuum boundary, so nothing was sampled),
///         ``"samples"`` or ``"max_runtime"``.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "OverlapReport", from_py_object)]
#[derive(Clone)]
pub struct PyOverlapReport {
    #[pyo3(get)]
    pub overlaps: Vec<PyCellOverlap>,
    #[pyo3(get)]
    pub gap_volume: Option<f64>,
    #[pyo3(get)]
    pub gap_standard_deviation: Option<f64>,
    #[pyo3(get)]
    pub missed_volume: f64,
    #[pyo3(get)]
    pub samples: u64,
    #[pyo3(get)]
    pub stop_reason: &'static str,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyOverlapReport {
    fn __repr__(&self) -> String {
        format!(
            "OverlapReport(overlaps={}, gap_volume={:?}, missed_volume={}, samples={}, stop_reason='{}')",
            self.overlaps.len(),
            self.gap_volume,
            self.missed_volume,
            self.samples,
            self.stop_reason
        )
    }
}

/// A single volume: `exact` where known, else sampled in `bounding_box`
/// (or `default_bbox`) until `stop`.
pub fn compute_single_volume(
    exact: Option<f64>,
    stop: yamc::stochastic_volume::StopConditions,
    bounding_box: Option<&PyBoundingBox>,
    seed: Option<u64>,
    default_bbox: yamc::geo::BoundingBox,
    label: &str,
    contains: impl Fn((f64, f64, f64)) -> bool + Sync,
) -> pyo3::PyResult<PyVolumeResult> {
    if let Some(volume) = exact {
        return Ok(PyVolumeResult::analytical(volume));
    }
    let bbox = match bounding_box {
        Some(b) => yamc::geo::BoundingBox::new(b.lower_left(), b.upper_right()),
        None => default_bbox,
    };
    if !bbox.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{label} bounding box is infinite. Provide an explicit bounding_box."
        )));
    }
    let r = yamc::stochastic_volume::estimate_volume(&bbox, stop, seed.unwrap_or(1), contains);
    Ok(PyVolumeResult::sampled(&r))
}

/// A CSG geometry: a list of cells defining the simulation domain.
///
/// A Geometry collects :class:`Cell` objects into a complete spatial
/// description for transport. Every :class:`Cell` and :class:`Material`
/// already has an ID from construction, which the geometry keeps. The
/// geometry validates that cell and surface IDs are unique, and that no two
/// different Material objects share an ID, across the cells and their bodies,
/// on construction. A :class:`Body` is given to its host
/// cell (``Cell(bodies=[...])``), not to the Geometry.
///
/// For mesh-based geometry (an Arrow IPC mesh, e.g. from CAD), use
/// :class:`MeshGeometry` instead.
///
/// Examples:
///     >>> import yamc
///     >>> sphere = yamc.Sphere(radius=10.0, boundary='vacuum')
///     >>> iron = yamc.Material(composition={"Fe": 1.0}, density=7.874)
///     >>> cell = yamc.Cell(region=sphere.below, material=iron)
///     >>> geometry = yamc.Geometry([cell])
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "Geometry", from_py_object)]
#[derive(Clone)]
pub struct PyGeometry {
    pub inner: geometry::Geometry,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyGeometry {
    #[new]
    pub fn new(
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Cell | typing.Sequence[Cell]"))] cells: &Bound<
            '_,
            pyo3::types::PyAny,
        >,
    ) -> pyo3::PyResult<Self> {
        let items = yani_python::args::one_or_many(cells)?;
        if items.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a Geometry needs at least one cell",
            ));
        }

        // Collect references to original PyCell objects
        let mut py_cell_refs: Vec<Bound<'_, PyCell>> = Vec::with_capacity(items.len());

        for item in items {
            py_cell_refs.push(item.cast_into().map_err(|e| {
                pyo3::exceptions::PyTypeError::new_err(format!(
                    "a Geometry takes cells, not {}",
                    e.into_inner().get_type()
                ))
            })?);
        }

        // The cells of every body, after the top-level cells: each cell is
        // in one place only, so a cell given both to the geometry and to a
        // body (or to two bodies) is refused.
        let mut placed: HashSet<usize> = py_cell_refs.iter().map(|c| c.as_ptr() as usize).collect();
        let mut seen_bodies: HashSet<usize> = HashSet::new();
        let mut body_cell_refs: Vec<Bound<'_, PyCell>> = Vec::new();
        for py_cell_ref in &py_cell_refs {
            let cell = py_cell_ref.try_borrow()?;
            for body in &cell.py_bodies {
                if !seen_bodies.insert(body.as_ptr() as usize) {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "{} is placed in more than one cell: a body has one host",
                        body.bind(py).try_borrow()?.label()
                    )));
                }
                let body = body.bind(py).try_borrow()?;
                for member in &body.py_cells {
                    if !placed.insert(member.as_ptr() as usize) {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "a cell of {} is also given to the Geometry or to another \
                             body: give each cell to one place only (a body's cells belong \
                             to the body alone)",
                            body.label()
                        )));
                    }
                    body_cell_refs.push(member.bind(py).clone());
                }
            }
        }

        // Step 1: cell ids must be unique. Every Python-built Cell has one
        // from construction; any cell that still has none gets a fresh one
        // from the same allocator.
        let mut used_cell_ids: HashSet<u32> = HashSet::new();
        let mut cells_needing_ids: Vec<&Bound<'_, PyCell>> = Vec::new();

        for py_cell_ref in py_cell_refs.iter().chain(&body_cell_refs) {
            let cell = py_cell_ref.try_borrow()?;
            // Cell views returned by geometry.cells / find_cell on a
            // geometry with bodies do not carry the bodies; rebuilding a
            // geometry from them would silently drop them.
            if cell.inner.in_body() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "cells taken from a geometry with bodies cannot seed a new \
                     Geometry: the bodies are not carried by the cell views. \
                     Construct a fresh Cell(region=..., bodies=[...]) instead",
                ));
            }
            match cell.inner.cell_id {
                None => cells_needing_ids.push(py_cell_ref),
                Some(id) => {
                    if used_cell_ids.contains(&id) {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Duplicate Cell id {} found. All cell IDs must be unique.",
                            id
                        )));
                    }
                    used_cell_ids.insert(id);
                }
            }
        }

        for py_cell_ref in cells_needing_ids {
            py_cell_ref
                .try_borrow_mut()?
                .inner
                .assign_cell_id(None)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }

        // Step 2: two different Material objects with one id are refused
        // wherever they meet, in the cells or in their bodies: a
        // tally tells materials apart by id. The same object in several
        // places is one material, so materials are told apart by Python
        // object identity.
        let mut material_ids = super::DistinctMaterialIds::default();
        for py_cell_ref in py_cell_refs.iter().chain(&body_cell_refs) {
            let cell = py_cell_ref.try_borrow()?;
            if let Some(material) = &cell.py_material {
                material_ids.check(material.bind(py))?;
            }
            #[cfg(feature = "mesh")]
            for body in &cell.py_bodies {
                if let Some(mesh) = &body.bind(py).try_borrow()?.py_mesh {
                    for material in mesh.bind(py).try_borrow()?.py_materials.iter() {
                        material_ids.check(material.bind(py))?;
                    }
                }
            }
        }

        // Step 3: Collect unique materials into a flat Vec (dedup by Python object
        // pointer so shared Python Materials share a single slot) and assign each
        // cell the corresponding `material_idx`.
        let mut material_slot: std::collections::HashMap<usize, u32> =
            std::collections::HashMap::new();
        let mut materials: Vec<std::sync::Arc<yamc_materials::material::Material>> = Vec::new();
        let mut rust_cell = |cell: &PyCell| -> PyResult<yamc::geometry::cell::Cell> {
            let material_idx = match cell.py_material.as_ref() {
                Some(py_mat_ref) => {
                    let ptr = py_mat_ref.as_ptr() as usize;
                    let slot = match material_slot.get(&ptr) {
                        Some(&slot) => slot,
                        None => {
                            // Borrow with `?` so a re-entrant BorrowError surfaces
                            // as a clean PyResult instead of panicking.
                            let arc = std::sync::Arc::new(
                                py_mat_ref.bind(py).try_borrow()?.internal.clone(),
                            );
                            let slot = materials.len() as u32;
                            materials.push(arc);
                            material_slot.insert(ptr, slot);
                            slot
                        }
                    };
                    Some(slot)
                }
                None => None,
            };
            let mut rust_cell = yamc::geometry::cell::Cell::new(
                cell.inner.cell_id,
                cell.inner.region.clone(),
                cell.inner.name.clone(),
                material_idx,
            );
            rust_cell.volume = cell.inner.volume;
            Ok(rust_cell)
        };

        let mut rust_cells = Vec::with_capacity(py_cell_refs.len());
        let mut body_specs: Vec<yamc::geometry::body::BodySpec> = Vec::new();
        for (host_cell_index, py_cell_ref) in py_cell_refs.iter().enumerate() {
            let cell = py_cell_ref.try_borrow()?;
            for body in &cell.py_bodies {
                let body = body.bind(py).try_borrow()?;
                #[cfg(feature = "mesh")]
                let mesh = match &body.py_mesh {
                    Some(mesh) => {
                        let mesh = mesh.bind(py).try_borrow()?;
                        if mesh.get_graveyard_offset().is_some() {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "the MeshGeometry of {} has a graveyard_offset: the \
                                 graveyard box is a standalone-transport boundary, and the \
                                 host cell's region already bounds the body",
                                body.label()
                            )));
                        }
                        Some(yamc::geometry::body::BodyGeometry::Mesh(mesh.inner.clone()))
                    }
                    None => None,
                };
                #[cfg(not(feature = "mesh"))]
                let mesh: Option<yamc::geometry::body::BodyGeometry> = None;
                let geometry = match mesh {
                    Some(mesh) => mesh,
                    None => yamc::geometry::body::BodyGeometry::Cells(
                        body.py_cells
                            .iter()
                            .map(|c| {
                                let c = c.bind(py).try_borrow()?;
                                rust_cell(&c)
                            })
                            .collect::<PyResult<Vec<_>>>()?,
                    ),
                };
                body_specs.push(yamc::geometry::body::BodySpec {
                    name: body.name.clone(),
                    host_cell_index,
                    geometry,
                    translation: body.translation,
                    rotation_degrees: body.rotation,
                    allow_clipping: body.allow_clipping,
                });
            }
            rust_cells.push(rust_cell(&cell)?);
        }

        // Create geometry (validation only: every material has an id).
        // Cells with bodies route through new_with_bodies,
        // which expands the bodies' cells and validates them (bounded own
        // surfaces, watertightness, containment unless allow_clipping, no
        // overlap).
        let geometry = if body_specs.is_empty() {
            geometry::Geometry::new(rust_cells, materials)
        } else {
            geometry::Geometry::new_with_bodies(rust_cells, materials, body_specs)
        }
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

        Ok(PyGeometry { inner: geometry })
    }

    #[gen_stub(skip)]
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<yani_python::pickle::Reduced<'py>> {
        let state = yani_python::pickle::to_state(&slf.borrow().inner)?;
        yani_python::pickle::reduce(slf.as_any(), "_from_state", &state)
    }

    #[gen_stub(skip)]
    #[staticmethod]
    fn _from_state(state: &[u8]) -> PyResult<Self> {
        Ok(PyGeometry {
            inner: yani_python::pickle::from_state(state)?,
        })
    }

    pub fn __repr__(&self) -> String {
        format!("Geometry(cells={})", self.inner.cells.len())
    }

    /// Find the cell containing a given point in space.
    ///
    /// Args:
    ///     x: X coordinate
    ///     y: Y coordinate
    ///     z: Z coordinate
    ///
    /// Returns:
    ///     Cell object if found, None if the point is outside all cells
    pub fn find_cell(
        &self,
        x: f64,
        y: f64,
        z: f64,
        py: Python<'_>,
    ) -> pyo3::PyResult<Option<PyCell>> {
        let Some(cell) = self.inner.find_cell((x, y, z)).cloned() else {
            return Ok(None);
        };
        let py_material = if let Some(idx) = cell.material_idx {
            self.inner
                .materials
                .get(idx as usize)
                .map(|arc| {
                    Py::new(
                        py,
                        PyMaterial {
                            internal: arc.as_ref().clone(),
                        },
                    )
                })
                .transpose()?
        } else {
            None
        };
        Ok(Some(PyCell::from_parts(cell, py_material)))
    }

    /// Get the axis-aligned bounding box containing all cells in the geometry.
    ///
    /// Returns:
    ///     BoundingBox object with lower_left and upper_right coordinates
    pub fn bounding_box(&self) -> PyBoundingBox {
        use yamc::geo::BoundingBox;
        let bbox: BoundingBox = self.inner.bounding_box();
        PyBoundingBox::new(bbox.lower_left, bbox.upper_right)
    }

    /// List of all cells in the geometry.
    ///
    /// Returns:
    ///     Tuple of Cell objects: the cells are fixed when the geometry is
    ///     built
    #[getter]
    #[gen_stub(override_return_type(type_repr = "tuple[Cell, ...]"))]
    pub fn cells<'py>(
        &self,
        py: Python<'py>,
    ) -> pyo3::PyResult<pyo3::Bound<'py, pyo3::types::PyTuple>> {
        // Reconstruct each cell's Python-visible material from the flat
        // `materials` store. Each call creates a fresh `PyMaterial` cloned
        // from the Arc'd Material; object identity with the caller's original
        // Python Material is not preserved, but `.id` / `.volume` / etc. are.
        let mut out = Vec::with_capacity(self.inner.cells.len());
        for cell in &self.inner.cells {
            let py_material = if let Some(idx) = cell.material_idx {
                self.inner
                    .materials
                    .get(idx as usize)
                    .map(|arc| {
                        Py::new(
                            py,
                            PyMaterial {
                                internal: arc.as_ref().clone(),
                            },
                        )
                    })
                    .transpose()?
            } else {
                None
            };
            out.push(PyCell::from_parts(cell.clone(), py_material));
        }
        pyo3::types::PyTuple::new(py, out)
    }

    /// Volumes of all cells: exact where a cell's region has a provable
    /// closed form, otherwise estimated by stochastic sampling.
    ///
    /// Populates each cell's `volume` attribute, and the volume of each
    /// cell's material. A material held by several cells (cells given the
    /// same Material, or the volumes of a mesh body that share one) gets the
    /// total of those cells. When every cell's volume is exact, nothing is
    /// sampled.
    ///
    /// Each sampled cell is sampled either in the whole box, where one point
    /// serves every cell, or in its own bounding box, where a small cell is
    /// hit far more often; the split is chosen from the box volumes. Each
    /// cell stops on the first condition met. With none given, each cell
    /// takes 100,000 samples.
    ///
    /// Cells are assumed not to overlap: a point in two cells counts for the
    /// one found first. :meth:`check_overlaps` looks for overlaps.
    ///
    /// Args:
    ///     samples_per_cell: Samples each cell takes.
    ///     max_runtime: Wall-time limit for the whole call: seconds, or a
    ///         ``(value, unit)`` tuple. A run stopped by time is not
    ///         reproducible.
    ///     relative_error: Relative standard deviation every cell is to
    ///         reach, such as 0.01. Alone, a cell that no sample lands in
    ///         stops after 100,000 samples with ``stop_reason="no_hits"``.
    ///     bounding_box: Optional BoundingBox to sample within. Defaults to
    ///         the geometry's bounding box.
    ///     seed: Optional RNG seed (default 1). The result does not depend
    ///         on the thread count, and a cell sampled in its own box keeps
    ///         its volume when other cells change.
    ///
    /// Returns:
    ///     Dictionary mapping cell id -> VolumeResult
    ///
    /// Raises:
    ///     ValueError: If sampling is needed, the bounding box is infinite
    ///         and none is given.
    #[pyo3(signature = (samples_per_cell=None, max_runtime=None, relative_error=None, bounding_box=None, seed=None))]
    pub fn calculate_volume(
        &mut self,
        py: Python<'_>,
        samples_per_cell: Option<u64>,
        #[gen_stub(override_type(type_repr = "float | tuple[float, str] | None"))]
        max_runtime: Option<&Bound<'_, PyAny>>,
        relative_error: Option<f64>,
        bounding_box: Option<&PyBoundingBox>,
        seed: Option<u64>,
    ) -> pyo3::PyResult<HashMap<u32, PyVolumeResult>> {
        let stop = stop_conditions(samples_per_cell, max_runtime, relative_error)?;
        let exact: Vec<Option<f64>> = self.inner.cells.iter().map(|c| c.exact_volume()).collect();
        // The cells to sample, by index.
        let sampled: Vec<usize> = (0..exact.len()).filter(|&i| exact[i].is_none()).collect();
        let mut results: Vec<PyVolumeResult> = exact
            .iter()
            .map(|v| PyVolumeResult::analytical(v.unwrap_or(0.0)))
            .collect();
        if !sampled.is_empty() {
            let bbox = match bounding_box {
                Some(b) => yamc::geo::BoundingBox::new(b.lower_left(), b.upper_right()),
                None => self.inner.bounding_box(),
            };
            if !bbox.is_finite() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Geometry bounding box is infinite. Provide an explicit bounding_box.",
                ));
            }
            let geometry = &self.inner;
            let mut unit_of = vec![None; exact.len()];
            let units: Vec<yamc::stochastic_volume::Unit> = sampled
                .iter()
                .enumerate()
                .map(|(u, &i)| {
                    unit_of[i] = Some(u);
                    yamc::stochastic_volume::Unit {
                        key: geometry.cells[i].cell_id.unwrap_or(i as u32),
                        own_box: geometry
                            .cell_bounds_in(i, 0)
                            .map(|b| b.intersection(&bbox))
                            .filter(|b| b.is_finite()),
                    }
                })
                .collect();
            let estimates = py.detach(|| {
                yamc::stochastic_volume::estimate_volumes(
                    &bbox,
                    &units,
                    stop,
                    seed.unwrap_or(1),
                    |p| geometry.find_cell_index(p).and_then(|i| unit_of[i]),
                    |u, p| geometry.find_cell_index(p) == Some(sampled[u]),
                )
            });
            for (&i, r) in sampled.iter().zip(&estimates) {
                results[i] = PyVolumeResult::sampled(r);
            }
        }

        // Total volume of the cells holding each material slot.
        let mut slot_volumes: HashMap<usize, f64> = HashMap::new();
        let mut output = HashMap::new();
        for (i, result) in results.into_iter().enumerate() {
            self.inner.cells[i].volume = Some(result.volume);
            if let Some(slot) = self.inner.cells[i].material_idx {
                *slot_volumes.entry(slot as usize).or_insert(0.0) += result.volume;
            }
            if let Some(cell_id) = self.inner.cells[i].cell_id {
                output.insert(cell_id, result);
            }
        }
        // Propagate volume to the materials so that transmutation can read
        // material.volume without the user having to set it manually. A
        // material slot held by several cells (the volumes of a mesh body
        // that share it, or cells given the same Material) gets their total,
        // not the volume of whichever cell came last. A transmutable material
        // in several slots is normalized by the total over its slots.
        for (slot, volume) in slot_volumes {
            let mut mat = (*self.inner.materials[slot]).clone();
            mat.volume = Some(volume);
            self.inner.materials[slot] = std::sync::Arc::new(mat);
        }

        Ok(output)
    }

    /// Check the geometry for overlapping cells and for gaps.
    ///
    /// Each sampled point is tested against every cell that could hold it,
    /// so every overlap at that point is seen. Points are drawn in the
    /// geometry's box and in each cell's own box, so an overlap involving a
    /// small cell is found about as easily as one between large cells. A gap
    /// is a point inside the geometry's vacuum boundary that no cell holds.
    ///
    /// When every cell and the space inside the vacuum boundary have exact
    /// volumes, their sums are compared first: if they agree, nothing is
    /// sampled. Otherwise sampling finds where the difference is.
    ///
    /// The check is statistical: "no overlaps" means none larger than
    /// ``missed_volume`` was seen.
    ///
    /// Args:
    ///     samples: Points to sample in each box. Defaults to 100,000 when
    ///         ``max_runtime`` is not given either.
    ///     max_runtime: Wall-time limit: seconds, or a ``(value, unit)``
    ///         tuple. A run stopped by time is not reproducible.
    ///     bounding_box: Optional BoundingBox to sample within. Defaults to
    ///         the geometry's bounding box.
    ///     seed: Optional RNG seed (default 1).
    ///
    /// Returns:
    ///     An :class:`OverlapReport`.
    ///
    /// Raises:
    ///     ValueError: If the bounding box is infinite and none is given.
    #[pyo3(signature = (samples=None, max_runtime=None, bounding_box=None, seed=None))]
    pub fn check_overlaps(
        &self,
        py: Python<'_>,
        samples: Option<u64>,
        #[gen_stub(override_type(type_repr = "float | tuple[float, str] | None"))]
        max_runtime: Option<&Bound<'_, PyAny>>,
        bounding_box: Option<&PyBoundingBox>,
        seed: Option<u64>,
    ) -> pyo3::PyResult<PyOverlapReport> {
        let max_runtime = max_runtime
            .map(crate::distribution::parse_duration)
            .transpose()?;
        if samples == Some(0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "samples must be positive",
            ));
        }
        let bbox = match bounding_box {
            Some(b) => yamc::geo::BoundingBox::new(b.lower_left(), b.upper_right()),
            None => self.inner.bounding_box(),
        };
        if !bbox.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Geometry bounding box is infinite. Provide an explicit bounding_box.",
            ));
        }
        let geometry = &self.inner;
        let r = py.detach(|| {
            yamc::overlap_check::check_overlaps(
                geometry,
                &bbox,
                samples,
                max_runtime,
                seed.unwrap_or(1),
            )
        });
        let id = |i: usize| geometry.cells[i].cell_id.unwrap_or(i as u32);
        Ok(PyOverlapReport {
            overlaps: r
                .overlaps
                .iter()
                .map(|((a, b), e)| PyCellOverlap {
                    cell_ids: (id(*a), id(*b)),
                    volume: e.volume,
                    standard_deviation: e.standard_deviation,
                    num_hits: e.hits,
                })
                .collect(),
            gap_volume: r.gap.map(|e| e.volume),
            gap_standard_deviation: r.gap.map(|e| e.standard_deviation),
            missed_volume: r.missed_volume,
            samples: r.samples,
            stop_reason: r.stop_reason.as_str(),
        })
    }

    /// Generate 2D maps of cell IDs and material IDs for a slice through the geometry.
    ///
    /// Args:
    ///     origin: Origin of the plot (tuple of 3 floats). If unspecified, defaults to
    ///         the center of the bounding box, or (0.0, 0.0, 0.0) if bounding box contains inf.
    ///     width: Width of the plot in each basis direction (tuple of 2 floats). If unspecified,
    ///         defaults to the width of the bounding box, or (10.0, 10.0) if bounding box contains inf.
    ///     resolution: Raster resolution as a total pixel budget (int, default 40000) or an explicit (h, v) tuple.
    ///         If a single int, resolution in each direction are calculated from the aspect ratio.
    ///     basis: The plane to slice - "xy", "xz", or "yz". Defaults to "xy".
    ///
    /// Returns:
    ///     A :class:`GeometrySliceData` with ``cell_ids``, ``material_ids``,
    ///     ``h_edges``, ``v_edges``, ``extent``, ``h_label``, ``v_label``, and
    ///     an ``edges()`` method.  Also supports tuple unpacking:
    ///     ``cell_ids, material_ids = geometry.sample_slice(...)``.
    #[pyo3(signature = (origin=None, width=None, resolution=None, basis="xy"))]
    pub fn sample_slice(
        &self,
        origin: Option<pyo3::Py<pyo3::PyAny>>,
        width: Option<pyo3::Py<pyo3::PyAny>>,
        resolution: Option<pyo3::Py<pyo3::PyAny>>,
        basis: &str,
        py: pyo3::Python<'_>,
    ) -> pyo3::PyResult<crate::id_map_helper::PyGeometrySliceData> {
        use crate::id_map_helper::{cell_to_ids, compute_sample_slice};

        let geometry = &self.inner;
        compute_sample_slice(
            origin,
            width,
            resolution,
            basis,
            &geometry.bounding_box(),
            py,
            |point| {
                geometry
                    .find_cell(point)
                    .map(|c| cell_to_ids(c, &geometry.materials))
                    .unwrap_or((-1, -1))
            },
        )
    }

    /// Rasterize this geometry onto a 3D voxel grid (the compiled core of
    /// ``Geometry.to_vtkhdf``).
    ///
    /// Args:
    ///     lower_left: Grid minimum corner ``(x, y, z)``.
    ///     spacing: Voxel size ``(dx, dy, dz)``.
    ///     shape: Voxel counts ``(nx, ny, nz)``.
    ///
    /// Returns:
    ///     VoxelData with flat ``cell_ids`` / ``material_ids`` in (nz, ny, nx)
    ///     C-order (``-1`` where no cell is present).
    #[pyo3(signature = (lower_left, spacing, shape))]
    pub fn voxelize(
        &self,
        lower_left: [f64; 3],
        spacing: [f64; 3],
        shape: (usize, usize, usize),
    ) -> crate::id_map_helper::PyVoxelData {
        use crate::id_map_helper::{cell_to_ids, generate_voxel_grid, PyVoxelData, VoxelParams};

        let geometry = &self.inner;
        let params = VoxelParams {
            lower_left,
            spacing,
            shape: [shape.0, shape.1, shape.2],
        };
        let (cell_ids, material_ids) = generate_voxel_grid(&params, |point| {
            geometry
                .find_cell(point)
                .map(|c| cell_to_ids(c, &geometry.materials))
                .unwrap_or((-1, -1))
        });
        PyVoxelData {
            cell_ids,
            material_ids,
            shape,
        }
    }

    /// Generate an interactive 2D geometry viewer as a self-contained HTML page.
    ///
    /// Produces an interactive viewer where you can switch slice planes (xy/xz/yz),
    /// pan with mouse drag, zoom with scroll wheel, and adjust all parameters
    /// in real time. The geometry is re-sampled in the browser using a JavaScript
    /// CSG engine.
    ///
    /// Args:
    ///     origin: Origin of the plot (tuple/list of 3 floats). Defaults to bbox center or (0,0,0).
    ///     width: Width of the plot (tuple/list of 2 floats). Defaults to bbox width or (10,10).
    ///     resolution: Raster resolution as a total pixel budget (int) or an explicit (h, v) tuple. Defaults to 400000, a picture about 630 pixels square.
    ///     basis: The plane to slice - "xy", "xz", or "yz". Defaults to "xy".
    ///     color_by: What to color by - "cell" or "material". Defaults to "cell".
    ///     outline: Add outline around regions - "material", "cell", or None. Defaults to "cell".
    ///     axis_units: Units for axis labels - "mm", "cm", "m", or "km". Defaults to "cm".
    ///     colors: Dictionary mapping integer IDs to color strings. Defaults to None.
    ///     font_size: Font scale for PNG axis labels (1=tiny, 2=normal, 3=large).
    ///         Defaults to 2.
    ///     contour_kwargs: Outline appearance options. Supported keys:
    ///         ``"colors"`` (hex string, default ``"#000000"``),
    ///         ``"linewidths"`` (int, default ``1``).
    ///
    /// Returns:
    ///     InteractivePlot: Result object that renders in Jupyter and supports
    ///         ``.to_html("file.html")`` and ``.to_png("file.png")``.
    #[gen_stub(skip)] // FIXME(stub): pyo3-stub-gen mishandles Option<&str> default; hand-add in stub patch-merge
    #[pyo3(signature = (origin=None, width=None, resolution=None, basis="xy", color_by="cell", outline="cell", axis_units="cm", colors=None, font_size=2, contour_kwargs=None))]
    pub fn plot(
        &self,
        origin: Option<pyo3::Py<pyo3::PyAny>>,
        width: Option<pyo3::Py<pyo3::PyAny>>,
        resolution: Option<pyo3::Py<pyo3::PyAny>>,
        basis: &str,
        color_by: &str,
        outline: Option<&str>,
        axis_units: &str,
        colors: Option<Bound<'_, PyDict>>,
        font_size: usize,
        contour_kwargs: Option<Bound<'_, PyDict>>,
        py: pyo3::Python<'_>,
    ) -> pyo3::PyResult<crate::ui::PyInteractivePlot> {
        yamc_plot::axis_unit_scale(axis_units).map_err(pyo3::exceptions::PyValueError::new_err)?;
        crate::id_map_helper::check_plot_colors(color_by, outline)?;
        use crate::id_map_helper::parse_sample_slice_params;
        use crate::ui::parse_colors_ids_cells_materials;
        use crate::ui::{
            build_interactive_html, parse_contour_kwargs, InteractiveViewParams, PyInteractivePlot,
            SourceParams,
        };
        use yamc::geometry::conversion::geometry_to_csg;

        let color_map = parse_colors_ids_cells_materials(colors)?;
        let contour = parse_contour_kwargs(contour_kwargs.as_ref())?;
        let source = SourceParams::default();
        let bbox = self.inner.bounding_box();
        let params = parse_sample_slice_params(
            origin,
            width,
            resolution,
            basis,
            &bbox,
            crate::id_map_helper::PLOT_PIXELS,
            py,
        )?;

        // Convert geometry to serializable form
        let csg = geometry_to_csg(&self.inner);
        let geometry_json = serde_json::to_string(&csg)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        // Build name maps
        let mut cell_names = std::collections::HashMap::new();
        let mut material_names = std::collections::HashMap::new();
        for cell in &csg.cells {
            if let Some(ref name) = cell.name {
                cell_names.insert(cell.cell_id, name.clone());
            }
            if cell.material_id != -1
                && let Some(ref name) = cell.material_name
            {
                material_names.insert(cell.material_id, name.clone());
            }
        }

        let view_params = InteractiveViewParams {
            origin: params.origin,
            width: params.width,
            total_pixels: params.pixels.0 * params.pixels.1,
            basis: params.basis.clone(),
            color_by: color_by.to_string(),
            outline: outline.map(|s| s.to_string()),
            axis_units: axis_units.to_string(),
            bbox_widths: bbox.width(),
            outline_color: contour.colors.clone(),
            outline_thickness: contour.linewidths,
            n_samples: None,
            plane_tolerance: 1.0,
            source_color: source.color.clone(),
            source_size: source.size,
        };

        // Pre-sample the initial view with native Rust
        let presampled = {
            use crate::id_map_helper::{cell_to_ids, generate_presampled_grid};
            let geometry = &self.inner;
            generate_presampled_grid(&params, |point| {
                geometry
                    .find_cell(point)
                    .map(|c| cell_to_ids(c, &geometry.materials))
                    .unwrap_or((-1, -1))
            })
        };

        // Skip embedding the pre-sample for CSG -- the browser sampler (Patch 2
        // worker pool) is fast enough to render the initial view directly,
        // and the ~3-4 MB base64-encoded grid was the dominant file-size cost.
        // We still generate `presampled` above because PyInteractivePlot::new
        // uses it for PNG rendering.
        //
        // A geometry with bodies is the exception: the browser sampler
        // cannot resolve a body from `geometry_json` (bodies serialize as an
        // identity fingerprint), so it would draw the bare CSG frame. Ship the
        // body-aware raster and let `viewer.js` refuse to re-sample. So is a
        // surface kind the browser cannot evaluate (e.g. a flux surface):
        // `viewer.js` then keeps this raster rather than re-sample.
        let has_bodies = self.inner.has_bodies();
        let presampled_for_html = if has_bodies || !yamc_plot::browser_can_sample(&csg) {
            Some(&presampled)
        } else {
            None
        };
        let csg = yamc::geometry::conversion::geometry_to_csg(&self.inner);
        let surface_table = yamc_plot::build_surface_table(&csg);
        let html = build_interactive_html(
            &geometry_json,
            "csg",
            None,
            &view_params,
            &cell_names,
            &material_names,
            color_map.as_ref(),
            None,
            presampled_for_html,
            has_bodies,
            Some(&surface_table),
        );

        PyInteractivePlot::new(
            html,
            &presampled,
            color_by,
            outline,
            color_map.as_ref(),
            params.origin,
            params.width,
            basis,
            axis_units,
            font_size,
            &contour.colors,
            contour.linewidths,
            None,
            &cell_names,
            &material_names,
        )
    }
}
