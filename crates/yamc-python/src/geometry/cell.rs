use crate::geometry::PyRegion;
use crate::material::PyMaterial;
use pyo3::prelude::*;
use pyo3::types::PyAny;
use pyo3::types::PyDict;
use yamc::geometry::cell::Cell;
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

/// A region of space filled with an optional material.
///
/// A Cell pairs a CSG :class:`Region` (built from surfaces via the
/// boolean operators ``&``, ``|``, ``~`` and the halfspace operators
/// ``+``, ``-``) with an optional :class:`Material`. Cells with no
/// material are void -- particles free-stream through them with no
/// interactions. Every cell has an integer id from construction: the
/// ``id=`` given, or else a fresh one, as materials and surfaces do, so a
/// :class:`Tally` can filter on a cell before its :class:`Geometry` is
/// built. A cell may also carry a string name.
///
/// A cell may also host *bodies* (see :class:`Body`): geometry in its
/// own frame, CSG cells or a CAD mesh, placed inside the cell's region.
/// A point inside a body's cells belongs to them; anywhere else in the
/// region belongs to this cell, whose ``material`` fills the space around
/// the bodies.
///
/// Examples:
///     >>> import yamc
///     >>> sphere = yamc.Sphere(radius=10.0)
///     >>> iron = yamc.Material(composition={"Fe": 1.0}, density=7.874)
///     >>> cell = yamc.Cell(region=sphere.below, material=iron, name="iron_ball")
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "Cell", from_py_object)]
pub struct PyCell {
    pub inner: Cell,
    /// Reference to the original Python Material object (for ID propagation)
    pub py_material: Option<Py<PyMaterial>>,
    /// Bodies placed in this cell, consumed by PyGeometry::new.
    pub py_bodies: Vec<Py<crate::geometry::PyBody>>,
}

impl PyCell {
    /// Wrap an existing Rust cell (no bodies: reconstructed views of a
    /// geometry's cells carry the bodies on the geometry itself).
    pub(crate) fn from_parts(inner: Cell, py_material: Option<Py<PyMaterial>>) -> Self {
        PyCell {
            inner,
            py_material,
            py_bodies: Vec::new(),
        }
    }

    /// Views of this cell's bodies at their own placement, for point
    /// queries off the Python thread.
    fn body_views(&self, py: Python<'_>) -> PyResult<Vec<BodyView>> {
        let mut views = Vec::new();
        for body in &self.py_bodies {
            let body = body.bind(py).try_borrow()?;
            let placement = body.placement();
            #[cfg(feature = "mesh")]
            if let Some(mesh) = &body.py_mesh {
                views.push(BodyView::Mesh(
                    std::sync::Arc::clone(&mesh.bind(py).try_borrow()?.inner.mesh),
                    placement,
                ));
                continue;
            }
            let cells = body
                .py_cells
                .iter()
                .map(|c| Ok(c.bind(py).try_borrow()?.inner.clone()))
                .collect::<PyResult<Vec<_>>>()?;
            views.push(BodyView::Cells(cells, placement));
        }
        Ok(views)
    }

    /// The id of the cell's material, -1 for none.
    fn material_id(&self, py: Python<'_>) -> PyResult<i32> {
        match &self.py_material {
            Some(material) => Ok(material.borrow(py).material_id()? as i32),
            None => Ok(-1),
        }
    }
}

impl Clone for PyCell {
    fn clone(&self) -> Self {
        Python::attach(|py| PyCell {
            inner: self.inner.clone(),
            py_material: self.py_material.as_ref().map(|p| p.clone_ref(py)),
            py_bodies: self.py_bodies.iter().map(|b| b.clone_ref(py)).collect(),
        })
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyCell {
    pub fn __repr__(&self, py: Python<'_>) -> String {
        let id = self
            .inner
            .cell_id
            .map_or("None".to_string(), |id| id.to_string());
        let name = self.inner.name.as_deref().unwrap_or("None");
        // Its name, or that it has one: a void cell says None.
        let material = match &self.py_material {
            None => "None".to_string(),
            Some(m) => match m.bind(py).try_borrow() {
                Ok(m) => m.internal.name.clone().unwrap_or("unnamed".to_string()),
                Err(_) => "unnamed".to_string(),
            },
        };
        format!("Cell(id={id}, name={name}, material={material})")
    }

    /// Compute the distance to the closest surface from a point in a direction (if any)
    pub fn distance_to_surface(
        &self,
        point: (f64, f64, f64),
        direction: (f64, f64, f64),
    ) -> Option<f64> {
        let point_arr = [point.0, point.1, point.2];
        let dir_arr = [direction.0, direction.1, direction.2];
        self.inner.distance_to_surface(point_arr, dir_arr)
    }

    /// Return the boundary type and distance to the closest surface, or None if no intersection
    pub fn closest_surface(
        &self,
        point: (f64, f64, f64),
        direction: (f64, f64, f64),
    ) -> Option<(String, f64)> {
        let point_arr = [point.0, point.1, point.2];
        let dir_arr = [direction.0, direction.1, direction.2];
        if let Some((boundary, dist, _surface_id)) =
            self.inner.closest_surface(point_arr, dir_arr, None)
        {
            return Some((format!("{:?}", boundary), dist));
        }
        None
    }
    /// Create a cell from a region, with an optional material and optional
    /// bodies.
    ///
    /// Args:
    ///     region: CSG region bounding the cell.
    ///     id: Optional unique integer id. Without one the cell gets a
    ///         fresh id that no other cell in the process has used.
    ///     name: Optional name label.
    ///     material: Material for the cell. With ``bodies`` it fills the
    ///         region around them.
    ///     volume: Optional known volume in cm^3. When not given, a cell
    ///         without bodies whose region has a provable closed form (a
    ///         sphere, torus, cylinder or cone closed by planes across its
    ///         axis, a polyhedron of planes, or shells, pipes and holes made
    ///         from these) takes its exact volume.
    ///     bodies: Optional list of :class:`Body` objects placed in the
    ///         cell: CSG cells or a CAD :class:`MeshGeometry`, each in its
    ///         own frame. The cell's surfaces still bound everything.
    #[new]
    #[pyo3(signature = (region, *, id=None, name=None, material=None, volume=None, bodies=None))]
    pub fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = cell_region)] region: PyRegion,
        id: Option<u32>,
        name: Option<String>,
        material: Option<Py<PyMaterial>>,
        volume: Option<f64>,
        bodies: Option<Vec<Py<crate::geometry::PyBody>>>,
    ) -> PyResult<Self> {
        let py_bodies = bodies.unwrap_or_default();
        let mut seen = std::collections::HashSet::new();
        for body in &py_bodies {
            if !seen.insert(body.as_ptr() as usize) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{} is given to the cell twice",
                    body.bind(py).try_borrow()?.label()
                )));
            }
        }
        // The Cell itself only carries a `material_idx` assigned when it's
        // placed into a Geometry; keep the original PyMaterial reference so
        // PyGeometry::new can dedupe and flatten materials at construction.
        let mut inner = Cell::new(None, region.region, name, None);
        inner
            .assign_cell_id(id)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        // A cell with bodies holds its material in the region around them,
        // so only a cell without bodies takes its region's exact volume.
        inner.volume = volume.or_else(|| {
            py_bodies
                .is_empty()
                .then(|| inner.region.exact_volume())
                .flatten()
        });
        Ok(PyCell {
            inner,
            py_material: material,
            py_bodies,
        })
    }

    /// Unique numeric identifier for the cell.
    ///
    /// Returns:
    ///     Integer ID or None if not set
    #[getter]
    pub fn id(&self) -> Option<u32> {
        self.inner.cell_id
    }

    #[setter(id)]
    pub fn set_id(&mut self, id: u32) {
        self.inner.set_cell_id(id);
    }

    /// Volume of the cell in cm^3: the one given, the exact one for a
    /// region with a provable closed form, or the last calculated.
    ///
    /// Returns:
    ///     Float volume or None if not known
    #[getter]
    pub fn volume(&self) -> Option<f64> {
        self.inner.volume
    }

    #[setter]
    pub fn set_volume(&mut self, volume: Option<f64>) {
        self.inner.volume = volume;
    }

    /// Optional name for the cell.
    ///
    /// Returns:
    ///     String name or None
    #[getter]
    pub fn name(&self) -> Option<String> {
        self.inner.name.clone()
    }

    /// Material assigned to this cell.
    ///
    /// Returns:
    ///     The Material object the cell was given (not a copy), or None for
    ///     void cells
    #[getter]
    pub fn material(&self, py: Python<'_>) -> Option<Py<PyMaterial>> {
        self.py_material.as_ref().map(|m| m.clone_ref(py))
    }

    /// Bodies placed in this cell.
    ///
    /// Returns:
    ///     List of Body objects (empty for a cell without bodies)
    #[getter]
    pub fn bodies(&self, py: Python<'_>) -> Vec<Py<crate::geometry::PyBody>> {
        self.py_bodies.iter().map(|b| b.clone_ref(py)).collect()
    }

    /// Get the axis-aligned bounding box for this cell's region.
    ///
    /// Returns:
    ///     BoundingBox object with lower_left and upper_right coordinates
    pub fn bounding_box(&self) -> crate::geometry::PyBoundingBox {
        let bbox = self.inner.region.bounding_box();
        crate::geometry::PyBoundingBox::new(bbox.lower_left, bbox.upper_right)
    }

    /// Check if a point is inside this cell.
    ///
    /// Args:
    ///     x: X coordinate
    ///     y: Y coordinate
    ///     z: Z coordinate
    ///
    /// Returns:
    ///     True if the point is inside the cell, False otherwise
    pub fn contains(&self, x: f64, y: f64, z: f64) -> bool {
        self.inner.contains((x, y, z))
    }

    /// The volume of this cell: exact where its region has a provable closed
    /// form and it hosts no bodies, otherwise estimated by stochastic sampling.
    ///
    /// Sets `cell.volume` to the result and returns a VolumeResult.
    /// For a cell with bodies the estimate covers the space around them
    /// only (the region minus the bodies at their own placement), which is
    /// the space the cell's own material occupies.
    ///
    /// Args:
    ///     samples: Samples to take.
    ///     max_runtime: Wall-time limit: seconds, or a ``(value, unit)``
    ///         tuple. A run stopped by time is not reproducible.
    ///     relative_error: Relative standard deviation to reach, such as
    ///         0.01. Alone, a volume no sample lands in stops after 100,000
    ///         samples with ``stop_reason="no_hits"``.
    ///     bounding_box: Optional BoundingBox to sample within. Defaults to the cell's region bounding box.
    ///     seed: Optional RNG seed for reproducibility (default 1)
    ///
    /// The first condition met stops the run; with none given, it takes
    /// 100,000 samples.
    ///
    /// Returns:
    ///     VolumeResult with volume, standard_deviation, num_hits, samples and stop_reason
    #[pyo3(signature = (samples=None, max_runtime=None, relative_error=None, bounding_box=None, seed=None))]
    pub fn calculate_volume(
        &mut self,
        py: Python<'_>,
        samples: Option<u64>,
        #[gen_stub(override_type(type_repr = "float | tuple[float, str] | None"))]
        max_runtime: Option<&Bound<'_, PyAny>>,
        relative_error: Option<f64>,
        bounding_box: Option<&crate::geometry::PyBoundingBox>,
        seed: Option<u64>,
    ) -> pyo3::PyResult<crate::geometry::PyVolumeResult> {
        let cell = &self.inner;
        // Points inside a placed body do not belong to this cell's
        // material. The rayon classifier needs Sync views, not Python
        // borrows, so it takes copies of the body cells and shares of the
        // meshes.
        let bodies = self.body_views(py)?;
        let exact = bodies
            .is_empty()
            .then(|| cell.region.exact_volume())
            .flatten();
        let result = crate::geometry::compute_single_volume(
            exact,
            crate::geometry::stop_conditions(samples, max_runtime, relative_error)?,
            bounding_box,
            seed,
            cell.region.bounding_box(),
            "Cell",
            |point| cell.contains(point) && !bodies.iter().any(|b| b.contains(point)),
        )?;
        self.inner.volume = Some(result.volume);
        Ok(result)
    }

    /// Generate 2D maps of cell ID and material ID for this cell.
    ///
    /// Bodies are not resolved here (the whole region maps to the cell's
    /// own ids); use ``Geometry.sample_slice`` to see them.
    ///
    /// Args:
    ///     origin: Origin of the plot (tuple/list of 3 floats). Defaults to bbox center or (0,0,0).
    ///     width: Width of the plot (tuple/list of 2 floats). Defaults to bbox width or (10,10).
    ///     resolution: Raster resolution as a total pixel budget (int) or an explicit (h, v) tuple. Defaults to 40000.
    ///     basis: The plane to slice - "xy", "xz", or "yz". Defaults to "xy".
    ///
    /// Returns:
    ///     GeometrySliceData
    #[pyo3(signature = (origin=None, width=None, resolution=None, basis="xy"))]
    pub fn sample_slice(
        &self,
        origin: Option<[f64; 3]>,
        width: Option<[f64; 2]>,
        resolution: Option<crate::slice::ResolutionArg>,
        basis: &str,
        py: pyo3::Python<'_>,
    ) -> pyo3::PyResult<crate::slice::PyGeometrySliceData> {
        let cell = &self.inner;
        let ids = [
            cell.cell_id.map_or(-1, |id| id as i32),
            self.material_id(py)?,
        ];
        let grid = crate::slice::slice_grid(
            origin,
            width,
            resolution,
            basis,
            &cell.region.bounding_box(),
            crate::slice::SLICE_PIXELS,
        )?;
        Ok(crate::slice::PyGeometrySliceData::sample(&grid, |point| {
            if cell.region.contains(point) {
                ids
            } else {
                [-1; 2]
            }
        }))
    }

    /// Write the cell to a VTK-HDF file for ParaView: a regular grid of
    /// voxels over its bounding box, each with the cell's id and its
    /// material's where the voxel's centre is in the cell, or -1.
    ///
    /// Args:
    ///     path: Output file path (recommended extension: ``.vtkhdf``).
    ///     resolution: About how many voxels, in all.
    ///     datasets: The arrays to write: ``"material_id"``, ``"cell_id"`` or
    ///         both, the default.
    ///     length_unit: Unit of the written positions, which files written
    ///         with the same unit share when they are opened together. The
    ///         data arrays do not change with it.
    #[pyo3(signature = (path, *, resolution=10000, datasets=None, length_unit="cm"))]
    pub fn to_vtkhdf(
        &self,
        py: Python<'_>,
        path: std::path::PathBuf,
        #[pyo3(from_py_with = yani_python::args::voxel_count)] resolution: usize,
        datasets: Option<Vec<String>>,
        #[gen_stub(override_type(type_repr = "typing.Literal['mm', 'cm', 'm', 'km']"))]
        length_unit: &str,
    ) -> PyResult<()> {
        let cell = &self.inner;
        let ids = [
            cell.cell_id.map_or(1, |id| id as i32),
            self.material_id(py)?,
        ];
        let ids_at = |point| if cell.contains(point) { ids } else { [-1; 2] };
        let bounds = cell.region.bounding_box();
        yamc_vtkhdf::Block::ids("Cell", &bounds, resolution, datasets.as_deref(), ids_at)
            .and_then(|block| yamc_vtkhdf::write_blocks(&path, vec![block], length_unit))
            .map_err(yani_python::vtkhdf_error)
    }

    /// Rasterize this cell onto a 3D voxel grid.
    ///
    /// Args:
    ///     lower_left: Grid minimum corner ``(x, y, z)``.
    ///     spacing: Voxel size ``(dx, dy, dz)``.
    ///     shape: Voxel counts ``(nx, ny, nz)``.
    ///
    /// Returns:
    ///     Flat mask in (nz, ny, nx) C-order: 1 inside, 0 outside.
    #[pyo3(signature = (lower_left, spacing, shape))]
    pub fn voxelize(
        &self,
        lower_left: [f64; 3],
        spacing: [f64; 3],
        shape: (usize, usize, usize),
    ) -> Vec<i32> {
        crate::slice::voxel_mask(lower_left, spacing, shape, |point| {
            self.inner.contains(point)
        })
    }

    /// Generate an interactive 2D plot of this cell.
    ///
    /// Creates a single-cell Geometry and delegates to Geometry.plot().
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
        origin: Option<[f64; 3]>,
        width: Option<[f64; 2]>,
        resolution: Option<crate::slice::ResolutionArg>,
        basis: &str,
        color_by: &str,
        outline: Option<&str>,
        axis_units: &str,
        colors: Option<Bound<'_, PyDict>>,
        font_size: usize,
        contour_kwargs: Option<Bound<'_, PyDict>>,
        py: pyo3::Python<'_>,
    ) -> pyo3::PyResult<crate::ui::PyInteractivePlot> {
        use crate::geometry::PyGeometry;
        // Build a single-cell Geometry and delegate. Materialise the cell's
        // PyMaterial into the flat Vec that Geometry::new now expects.
        let cell_id = self.inner.cell_id.unwrap_or(1);
        let (material_idx, materials) = if let Some(py_mat) = &self.py_material {
            let arc = std::sync::Arc::new(py_mat.bind(py).borrow().internal.clone());
            (Some(0u32), vec![arc])
        } else {
            (None, Vec::new())
        };
        let rust_cell = yamc::geometry::cell::Cell::new(
            Some(cell_id),
            self.inner.region.clone(),
            self.inner.name.clone(),
            material_idx,
        );
        let geometry = yamc::geometry::Geometry::new(vec![rust_cell], materials)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let py_geom = PyGeometry { inner: geometry };
        py_geom.plot(
            origin,
            width,
            resolution,
            basis,
            color_by,
            outline,
            axis_units,
            colors,
            font_size,
            contour_kwargs,
        )
    }
}

/// A body of a cell at its own placement, for point queries.
enum BodyView {
    Cells(Vec<Cell>, yamc::geometry::body::Placement),
    #[cfg(feature = "mesh")]
    Mesh(
        std::sync::Arc<yamt::MeshGeometry>,
        yamc::geometry::body::Placement,
    ),
}

impl BodyView {
    fn contains(&self, point: (f64, f64, f64)) -> bool {
        let p = [point.0, point.1, point.2];
        match self {
            BodyView::Cells(cells, placement) => {
                let [x, y, z] = placement.to_local(p);
                cells.iter().any(|c| c.contains((x, y, z)))
            }
            #[cfg(feature = "mesh")]
            BodyView::Mesh(mesh, placement) => {
                mesh.find_volume(placement.to_local(p)) != mesh.topology.implicit_complement
            }
        }
    }
}

/// A cell's region, with the way to write one when a bare surface is given.
fn cell_region(value: &Bound<'_, PyAny>) -> PyResult<PyRegion> {
    if value.is_instance_of::<crate::geometry::PySurface>() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "a cell's region is a side of a surface: use surface.below (inside) or \
             surface.above (outside)",
        ));
    }
    Ok(value.extract()?)
}
