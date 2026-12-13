use crate::geometry::PyCell;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// A body: geometry in its own local frame, placed inside a host cell.
///
/// A body is either a list of :class:`Cell` objects (a CSG universe,
/// defined in the body's own frame) or a :class:`MeshGeometry` (a CAD
/// body). Give it to a host cell with ``Cell(bodies=[...])``. The placed
/// body overlays its host: a point inside one of the body's cells belongs
/// to that cell, and anywhere else inside the host region belongs to the
/// host, whose own material fills the space around the body. No region
/// has to be cut to make room for it.
///
/// ``translation`` and ``rotation`` place the body in the host's frame.
/// A named body can be moved, or taken out, between the configurations of
/// a model (for example between the steps of a shutdown dose schedule).
///
/// The geometry checks that the body lies inside its host (unless
/// ``allow_clipping``), and that bodies sharing a host do not overlap.
/// A CSG body's cells must be bounded, and their surfaces must transmit
/// (the host's surfaces bound the problem) and belong to this body alone.
///
/// Examples:
///     >>> import yamc
///     >>> steel = yamc.Material(composition={"Fe": 1.0}, density=7.874)
///     >>> ball = yamc.Sphere(radius=10.0)
///     >>> plug = yamc.Body(
///     ...     name="port plug",
///     ...     cells=[yamc.Cell(region=ball.below, material=steel)],
///     ...     translation=(0.0, 0.0, 50.0),
///     ... )
///     >>> hall_box = yamc.Sphere(radius=500.0, boundary="vacuum")
///     >>> hall = yamc.Cell(region=hall_box.below, name="hall", bodies=[plug])
///     >>> geometry = yamc.Geometry([hall])
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "Body")]
pub struct PyBody {
    pub name: Option<String>,
    /// The body's cells, in its local frame (a CSG body).
    pub py_cells: Vec<Py<PyCell>>,
    /// The body's mesh (a CAD body).
    #[cfg(feature = "mesh")]
    pub py_mesh: Option<Py<crate::geometry::PyMeshGeometry>>,
    pub translation: [f64; 3],
    pub rotation: [f64; 3],
    pub allow_clipping: bool,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyBody {
    /// Create a body from cells or a mesh.
    ///
    /// Args:
    ///     name: Optional name. A body is moved between configurations
    ///         by its name, so a body that moves needs one; names must be
    ///         unique within a geometry. A mesh body's cells are named
    ///         after it (``"name/volume"``), or after the host cell when
    ///         it has none.
    ///     cells: The body's cells, in its local frame (a CSG body). Each
    ///         must be bounded. Give these cells to the body only, not to
    ///         the :class:`Geometry` as well.
    ///     mesh: A :class:`MeshGeometry` (a CAD body). Its volumes keep
    ///         their own materials; it must not set an implicit complement
    ///         material, since the host cell's material fills the space
    ///         around the body.
    ///     translation: Optional (x, y, z) placement of the body in the
    ///         host's frame, in cm.
    ///     rotation: Optional (rx, ry, rz) rotation of the body in degrees
    ///         about the x, then y, then z axes, applied before the
    ///         translation.
    ///     allow_clipping: Permit the body to protrude past its host
    ///         region; the protruding part is clipped by the host's
    ///         surfaces. Without it, a protruding body is an error. A
    ///         clipped body's cells, and materials only they hold, have no
    ///         volume until ``Geometry.calculate_volume`` estimates it.
    #[new]
    #[pyo3(signature = (name=None, cells=None, mesh=None, translation=None, rotation=None, allow_clipping=false))]
    pub fn new(
        name: Option<String>,
        cells: Option<Vec<Py<PyCell>>>,
        #[gen_stub(override_type(type_repr = "MeshGeometry | None"))] mesh: Option<
            &Bound<'_, PyAny>,
        >,
        translation: Option<(f64, f64, f64)>,
        rotation: Option<(f64, f64, f64)>,
        allow_clipping: bool,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let value_error = pyo3::exceptions::PyValueError::new_err;
        let label = body_label(name.as_deref());
        let py_cells = cells.unwrap_or_default();
        match (py_cells.is_empty(), mesh.is_some()) {
            (true, false) => {
                return Err(value_error(format!(
                    "{label} needs cells=[...] or mesh=..."
                )));
            }
            (false, true) => {
                return Err(value_error(format!(
                    "{label} takes cells or a mesh, not both"
                )));
            }
            _ => {}
        }
        for cell in &py_cells {
            let cell = cell.bind(py).try_borrow()?;
            if !cell.py_bodies.is_empty() {
                return Err(value_error(format!(
                    "a cell of {label} has bodies of its own: bodies do not nest"
                )));
            }
        }
        #[cfg(feature = "mesh")]
        let py_mesh: Option<Py<crate::geometry::PyMeshGeometry>> = match mesh {
            Some(obj) => Some(obj.extract().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err("Body mesh must be a MeshGeometry")
            })?),
            None => None,
        };
        #[cfg(not(feature = "mesh"))]
        if mesh.is_some() {
            return Err(value_error(
                "a mesh Body requires yamc built with the 'mesh' feature".to_string(),
            ));
        }
        let translation = translation.map_or([0.0; 3], |t| [t.0, t.1, t.2]);
        let rotation = rotation.map_or([0.0; 3], |r| [r.0, r.1, r.2]);
        yamc::geometry::body::Placement::from_translation_rotation(translation, rotation)
            .map_err(|e| value_error(format!("{label}: {e}")))?;
        Ok(PyBody {
            name,
            py_cells,
            #[cfg(feature = "mesh")]
            py_mesh,
            translation,
            rotation,
            allow_clipping,
        })
    }

    pub fn __repr__(&self) -> String {
        let content = if self.py_cells.is_empty() {
            "mesh".to_string()
        } else {
            format!("{} cells", self.py_cells.len())
        };
        match &self.name {
            Some(name) => format!("Body(name={name:?}, {content})"),
            None => format!("Body({content})"),
        }
    }

    /// The body's name, or None.
    #[getter]
    pub fn name(&self) -> Option<String> {
        self.name.clone()
    }

    /// The body's cells, in its local frame, or an empty list for a mesh
    /// body.
    #[getter]
    pub fn cells(&self, py: Python<'_>) -> Vec<Py<PyCell>> {
        self.py_cells.iter().map(|c| c.clone_ref(py)).collect()
    }

    /// The body's MeshGeometry, or None for a CSG body.
    // Type-erased signature: the stub macro resolves signature types
    // outside the method's cfg, so naming PyMeshGeometry here breaks
    // non-mesh builds. The returned object IS the MeshGeometry.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "MeshGeometry | None"))]
    pub fn mesh(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        #[cfg(feature = "mesh")]
        {
            self.py_mesh.as_ref().map(|m| m.clone_ref(py).into_any())
        }
        #[cfg(not(feature = "mesh"))]
        {
            let _ = py;
            None
        }
    }

    /// Placement of the body in the host's frame, in cm.
    ///
    /// Returns:
    ///     (x, y, z) tuple
    #[getter]
    pub fn translation(&self) -> (f64, f64, f64) {
        (
            self.translation[0],
            self.translation[1],
            self.translation[2],
        )
    }

    /// Rotation of the body in degrees about the x, y, z axes, applied in
    /// that order before the translation.
    ///
    /// Returns:
    ///     (rx, ry, rz) tuple
    #[getter]
    pub fn rotation(&self) -> (f64, f64, f64) {
        (self.rotation[0], self.rotation[1], self.rotation[2])
    }

    /// Whether the body may protrude past its host region (clipped by the
    /// host's surfaces).
    #[getter]
    pub fn allow_clipping(&self) -> bool {
        self.allow_clipping
    }
}

/// How a message names a body.
fn body_label(name: Option<&str>) -> String {
    match name {
        Some(name) => format!("Body {name:?}"),
        None => "an unnamed Body".to_string(),
    }
}

impl PyBody {
    /// How a message names this body.
    pub(crate) fn label(&self) -> String {
        body_label(self.name.as_deref())
    }

    /// The body's placement as given (its placement in configuration 0).
    pub(crate) fn placement(&self) -> yamc::geometry::body::Placement {
        yamc::geometry::body::Placement::from_translation_rotation(self.translation, self.rotation)
            .expect("checked when the Body was made")
    }
}
