impl PyRegionExpr {
    pub fn to_region_expr(&self) -> yamc::geo::RegionExpr {
        match self {
            PyRegionExpr::Halfspace(hs) => {
                // Convert PyHalfspace to HalfspaceType using the existing Arc
                Python::attach(|py| {
                    let surface = hs.surface.bind(py);
                    let arc_surface = surface.borrow().inner.clone(); // This now clones the Arc, not the Surface
                    if hs.is_above {
                        yamc::geo::RegionExpr::Halfspace(yamc::geo::HalfspaceType::Above(
                            arc_surface,
                        ))
                    } else {
                        yamc::geo::RegionExpr::Halfspace(yamc::geo::HalfspaceType::Below(
                            arc_surface,
                        ))
                    }
                })
            }
            PyRegionExpr::Union(a, b) => yamc::geo::RegionExpr::Union(
                Box::new(a.to_region_expr()),
                Box::new(b.to_region_expr()),
            ),
            PyRegionExpr::Intersection(a, b) => yamc::geo::RegionExpr::Intersection(
                Box::new(a.to_region_expr()),
                Box::new(b.to_region_expr()),
            ),
            PyRegionExpr::Complement(inner) => {
                yamc::geo::RegionExpr::Complement(Box::new(inner.to_region_expr()))
            }
        }
    }
}

use crate::geometry::PyBoundingBox;
use crate::geometry::PySurface;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

/// A CSG region -- half-spaces combined with boolean operators
/// (`&` intersection, `|` union, `~` complement) -- used to define a `Cell`.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "Region", from_py_object)]
#[derive(Clone)]
pub struct PyRegion {
    pub expr: PyRegionExpr,
    pub region: yamc::geo::Region,
}

#[derive(Clone)]
pub enum PyRegionExpr {
    Halfspace(PyHalfspace),
    Union(Box<PyRegionExpr>, Box<PyRegionExpr>),
    Intersection(Box<PyRegionExpr>, Box<PyRegionExpr>),
    Complement(Box<PyRegionExpr>),
}

#[gen_stub_pymethods]
#[pymethods]
impl PyRegion {
    pub fn __repr__(&self) -> String {
        fn fmt_expr(e: &PyRegionExpr) -> String {
            match e {
                PyRegionExpr::Halfspace(hs) => {
                    let sign = if hs.is_above { "+" } else { "-" };
                    Python::attach(|py| {
                        let surface = hs.surface.bind(py);
                        let s = surface.borrow();
                        let id = s
                            .inner
                            .surface_id
                            .map_or("?".to_string(), |id| id.to_string());
                        format!("{sign}S{id}")
                    })
                }
                PyRegionExpr::Union(a, b) => {
                    format!("({} | {})", fmt_expr(a), fmt_expr(b))
                }
                PyRegionExpr::Intersection(a, b) => {
                    format!("({} & {})", fmt_expr(a), fmt_expr(b))
                }
                PyRegionExpr::Complement(inner) => {
                    format!("~{}", fmt_expr(inner))
                }
            }
        }
        format!("Region({})", fmt_expr(&self.expr))
    }

    fn __invert__(self_: PyRef<'_, Self>) -> PyResult<Self> {
        let expr = PyRegionExpr::Complement(Box::new(self_.expr.clone()));
        let region = yamc::geo::Region {
            expr: expr.to_region_expr(),
        };
        Ok(PyRegion { expr, region })
    }

    /// Check if a point is inside this region.
    ///
    /// Args:
    ///     point: Tuple of 3 floats (x, y, z)
    ///
    /// Returns:
    ///     True if the point satisfies the region's Boolean expression
    pub fn contains(&self, point: (f64, f64, f64)) -> bool {
        self.region.contains(point)
    }

    /// Get the axis-aligned bounding box for this region.
    ///
    /// Returns:
    ///     BoundingBox object containing the region
    pub fn bounding_box(&self) -> PyBoundingBox {
        use yamc::geo::BoundingBox;
        let bbox: BoundingBox = self.region.bounding_box();
        PyBoundingBox::new(bbox.lower_left, bbox.upper_right)
    }

    /// The volume of this region: exact where it has a provable closed form
    /// (a sphere, torus, cylinder or cone closed by planes across its axis, a
    /// polyhedron of planes, or shells, pipes and holes made from these),
    /// otherwise estimated by stochastic sampling.
    ///
    /// Args:
    ///     samples: Samples to take.
    ///     max_runtime: Wall-time limit: seconds, or a ``(value, unit)``
    ///         tuple. A run stopped by time is not reproducible.
    ///     relative_error: Relative standard deviation to reach, such as
    ///         0.01. Alone, a volume no sample lands in stops after 100,000
    ///         samples with ``stop_reason="no_hits"``.
    ///     bounding_box: Optional BoundingBox to sample within. Defaults to the region's bounding box.
    ///     seed: Optional RNG seed for reproducibility (default 1)
    ///
    /// The first condition met stops the run; with none given, it takes
    /// 100,000 samples.
    ///
    /// Returns:
    ///     VolumeResult with volume, standard_deviation, num_hits, samples and stop_reason
    #[pyo3(signature = (samples=None, max_runtime=None, relative_error=None, bounding_box=None, seed=None))]
    pub fn calculate_volume(
        &self,
        samples: Option<u64>,
        #[gen_stub(override_type(type_repr = "float | tuple[float, str] | None"))]
        max_runtime: Option<&Bound<'_, PyAny>>,
        relative_error: Option<f64>,
        bounding_box: Option<&PyBoundingBox>,
        seed: Option<u64>,
    ) -> pyo3::PyResult<crate::geometry::PyVolumeResult> {
        let region = &self.region;
        crate::geometry::compute_single_volume(
            region.exact_volume(),
            crate::geometry::stop_conditions(samples, max_runtime, relative_error)?,
            bounding_box,
            seed,
            region.bounding_box(),
            "Region",
            |point| region.contains(point),
        )
    }

    /// Generate a 2D map showing which points are inside the region.
    ///
    /// Args:
    ///     origin: Origin of the plot (tuple/list of 3 floats). Defaults to bbox center or (0,0,0).
    ///     width: Width of the plot (tuple/list of 2 floats). Defaults to bbox width or (10,10).
    ///     resolution: Raster resolution as a total pixel budget (int) or an explicit (h, v) tuple. Defaults to 40000.
    ///     basis: The plane to slice - "xy", "xz", or "yz". Defaults to "xy".
    ///
    /// Returns:
    ///     A 2D list of ints where 1 means inside, -1 means outside.
    #[pyo3(signature = (origin=None, width=None, resolution=None, basis="xy"))]
    pub fn sample_slice(
        &self,
        origin: Option<[f64; 3]>,
        width: Option<[f64; 2]>,
        resolution: Option<crate::slice::ResolutionArg>,
        basis: &str,
    ) -> pyo3::PyResult<Vec<Vec<i32>>> {
        let grid = crate::slice::slice_grid(
            origin,
            width,
            resolution,
            basis,
            &self.region.bounding_box(),
            crate::slice::SLICE_PIXELS,
        )?;
        let inside = grid.sample(|point| if self.region.contains(point) { 1 } else { -1 });
        Ok(crate::slice::rows(inside, grid.pixels[0]))
    }

    /// Write the region to a VTK-HDF file for ParaView: a regular grid of
    /// voxels over its bounding box, whose ``region`` is 1 where the voxel's
    /// centre is inside and 0 outside.
    ///
    /// Args:
    ///     path: Output file path (recommended extension: ``.vtkhdf``).
    ///     resolution: About how many voxels, in all.
    ///     length_unit: Unit of the written positions, which files written
    ///         with the same unit share when they are opened together. The
    ///         data arrays do not change with it.
    #[pyo3(signature = (path, *, resolution=10000, length_unit="cm"))]
    pub fn to_vtkhdf(
        &self,
        path: std::path::PathBuf,
        #[pyo3(from_py_with = yani_python::args::voxel_count)] resolution: usize,
        #[gen_stub(override_type(type_repr = "typing.Literal['mm', 'cm', 'm', 'km']"))]
        length_unit: &str,
    ) -> PyResult<()> {
        let region = &self.region;
        let bounds = region.bounding_box();
        yamc_vtkhdf::Block::region(&bounds, resolution, |point| region.contains(point))
            .and_then(|block| yamc_vtkhdf::write_blocks(&path, vec![block], length_unit))
            .map_err(yani_python::vtkhdf_error)
    }

    /// Rasterize this region onto a 3D voxel grid.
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
            self.region.contains(point)
        })
    }

    /// Generate an interactive 2D plot of this region.
    ///
    /// Creates a temporary Cell + Geometry and delegates to Geometry.plot().
    ///
    /// Args:
    ///     origin: Origin of the plot (tuple/list of 3 floats). Defaults to bbox center or (0,0,0).
    ///     width: Width of the plot (tuple/list of 2 floats). Defaults to bbox width or (10,10).
    ///     resolution: Raster resolution as a total pixel budget (int) or an explicit (h, v) tuple. Defaults to 400000, a picture about 630 pixels square.
    ///     basis: The plane to slice - "xy", "xz", or "yz". Defaults to "xy".
    ///     outline: Add outline around regions - "cell" or None. Defaults to "cell".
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
    #[pyo3(signature = (origin=None, width=None, resolution=None, basis="xy", outline="cell", axis_units="cm", colors=None, font_size=2, contour_kwargs=None))]
    pub fn plot(
        &self,
        origin: Option<[f64; 3]>,
        width: Option<[f64; 2]>,
        resolution: Option<crate::slice::ResolutionArg>,
        basis: &str,
        outline: Option<&str>,
        axis_units: &str,
        colors: Option<Bound<'_, PyDict>>,
        font_size: usize,
        contour_kwargs: Option<Bound<'_, PyDict>>,
    ) -> pyo3::PyResult<crate::ui::PyInteractivePlot> {
        use crate::geometry::PyGeometry;
        // Build a temporary Cell + Geometry and delegate
        let rust_cell = yamc::geometry::cell::Cell::new(Some(1), self.region.clone(), None, None);
        let geometry = yamc::geometry::Geometry::new(vec![rust_cell], Vec::new())
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let py_geom = PyGeometry { inner: geometry };
        py_geom.plot(
            origin,
            width,
            resolution,
            basis,
            "cell",
            outline,
            axis_units,
            colors,
            font_size,
            contour_kwargs,
        )
    }

    fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyRegion> {
        let expr = if let Ok(other_region) = other.extract::<PyRef<PyRegion>>() {
            PyRegionExpr::Intersection(
                Box::new(self.expr.clone()),
                Box::new(other_region.expr.clone()),
            )
        } else if let Ok(other_halfspace) = other.extract::<PyRef<PyHalfspace>>() {
            PyRegionExpr::Intersection(
                Box::new(self.expr.clone()),
                Box::new(PyRegionExpr::Halfspace(other_halfspace.clone())),
            )
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Operand must be PyRegion or PyHalfspace",
            ));
        };
        let region = yamc::geo::Region {
            expr: expr.to_region_expr(),
        };
        Ok(PyRegion { expr, region })
    }

    fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyRegion> {
        let expr = if let Ok(other_region) = other.extract::<PyRef<PyRegion>>() {
            PyRegionExpr::Union(
                Box::new(self.expr.clone()),
                Box::new(other_region.expr.clone()),
            )
        } else if let Ok(other_halfspace) = other.extract::<PyRef<PyHalfspace>>() {
            PyRegionExpr::Union(
                Box::new(self.expr.clone()),
                Box::new(PyRegionExpr::Halfspace(other_halfspace.clone())),
            )
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Operand must be PyRegion or PyHalfspace",
            ));
        };
        let region = yamc::geo::Region {
            expr: expr.to_region_expr(),
        };
        Ok(PyRegion { expr, region })
    }
}

/// One side of a `Surface` (positive or negative half-space); the atom from
/// which `Region`s are composed via boolean operators.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "Halfspace", from_py_object)]
pub struct PyHalfspace {
    pub surface: Py<PySurface>,
    pub is_above: bool,
}

impl Clone for PyHalfspace {
    fn clone(&self) -> Self {
        Python::attach(|py| PyHalfspace {
            surface: self.surface.clone_ref(py),
            is_above: self.is_above,
        })
    }
}

impl PyHalfspace {
    pub fn new_above(surface: Py<PySurface>) -> Self {
        PyHalfspace {
            surface,
            is_above: true,
        }
    }
    pub fn new_below(surface: Py<PySurface>) -> Self {
        PyHalfspace {
            surface,
            is_above: false,
        }
    }

    /// Whether `point` is on this side of `surface`, which is the halfspace's.
    fn is_inside(&self, surface: &yamc::geo::Surface, point: (f64, f64, f64)) -> bool {
        let value = surface.evaluate(point);
        if self.is_above {
            value > 0.0
        } else {
            value < 0.0
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyHalfspace {
    pub fn __repr__(&self) -> String {
        let sign = if self.is_above { "+" } else { "-" };
        Python::attach(|py| {
            let surface = self.surface.bind(py);
            let s = surface.borrow();
            let id = s
                .inner
                .surface_id
                .map_or("?".to_string(), |id| id.to_string());
            format!("Halfspace({sign}S{id})")
        })
    }

    fn __invert__(slf: PyRef<'_, Self>) -> PyResult<PyRegion> {
        let expr = PyRegionExpr::Complement(Box::new(PyRegionExpr::Halfspace(slf.clone())));
        let region = yamc::geo::Region {
            expr: expr.to_region_expr(),
        };
        Ok(PyRegion { expr, region })
    }
    pub fn contains(&self, point: (f64, f64, f64)) -> bool {
        Python::attach(|py| {
            let surface = self.surface.bind(py);
            self.is_inside(&surface.borrow().inner, point)
        })
    }

    pub fn bounding_box(&self) -> PyBoundingBox {
        Python::attach(|py| {
            let surface = self.surface.bind(py);
            let bbox = surface.borrow().inner.halfspace_bounding_box(self.is_above);
            PyBoundingBox::new(bbox.lower_left, bbox.upper_right)
        })
    }

    /// Write the halfspace to a VTK-HDF file for ParaView: a regular grid of
    /// voxels over its bounding box, whose ``region`` is 1 where the voxel's
    /// centre is inside and 0 outside.
    ///
    /// Args:
    ///     path: Output file path (recommended extension: ``.vtkhdf``).
    ///     resolution: About how many voxels, in all.
    ///     length_unit: Unit of the written positions, which files written
    ///         with the same unit share when they are opened together. The
    ///         data arrays do not change with it.
    #[pyo3(signature = (path, *, resolution=10000, length_unit="cm"))]
    pub fn to_vtkhdf(
        &self,
        py: Python<'_>,
        path: std::path::PathBuf,
        #[pyo3(from_py_with = yani_python::args::voxel_count)] resolution: usize,
        #[gen_stub(override_type(type_repr = "typing.Literal['mm', 'cm', 'm', 'km']"))]
        length_unit: &str,
    ) -> PyResult<()> {
        let surface = std::sync::Arc::clone(&self.surface.borrow(py).inner);
        let bounds = surface.halfspace_bounding_box(self.is_above);
        yamc_vtkhdf::Block::region(&bounds, resolution, |point| self.is_inside(&surface, point))
            .and_then(|block| yamc_vtkhdf::write_blocks(&path, vec![block], length_unit))
            .map_err(yani_python::vtkhdf_error)
    }

    /// Rasterize this halfspace onto a 3D voxel grid.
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
        Python::attach(|py| {
            let surface = std::sync::Arc::clone(&self.surface.borrow(py).inner);
            crate::slice::voxel_mask(lower_left, spacing, shape, |point| {
                self.is_inside(&surface, point)
            })
        })
    }

    fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyRegion> {
        let expr = if let Ok(other_halfspace) = other.extract::<PyRef<PyHalfspace>>() {
            PyRegionExpr::Intersection(
                Box::new(PyRegionExpr::Halfspace(self.clone())),
                Box::new(PyRegionExpr::Halfspace(other_halfspace.clone())),
            )
        } else if let Ok(other_region) = other.extract::<PyRef<PyRegion>>() {
            PyRegionExpr::Intersection(
                Box::new(PyRegionExpr::Halfspace(self.clone())),
                Box::new(other_region.expr.clone()),
            )
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Operand must be PyRegion or PyHalfspace",
            ));
        };
        let region = yamc::geo::Region {
            expr: expr.to_region_expr(),
        };
        Ok(PyRegion { expr, region })
    }
    fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyRegion> {
        let expr = if let Ok(other_halfspace) = other.extract::<PyRef<PyHalfspace>>() {
            PyRegionExpr::Union(
                Box::new(PyRegionExpr::Halfspace(self.clone())),
                Box::new(PyRegionExpr::Halfspace(other_halfspace.clone())),
            )
        } else if let Ok(other_region) = other.extract::<PyRef<PyRegion>>() {
            PyRegionExpr::Union(
                Box::new(PyRegionExpr::Halfspace(self.clone())),
                Box::new(other_region.expr.clone()),
            )
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Operand must be PyRegion or PyHalfspace",
            ));
        };
        let region = yamc::geo::Region {
            expr: expr.to_region_expr(),
        };
        Ok(PyRegion { expr, region })
    }
}
