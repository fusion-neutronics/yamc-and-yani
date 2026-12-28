use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use std::sync::Arc;
use yamc_particle::particle::ParticleType;
use yamc_tallies::filter::Filter;
use yamc_tallies::tally::{
    DoseCoefficients, EnergyBins, EnergyFunction, Response, Score, Tally, TallyInputs,
};
use yamc_tallies::{CellFilter, MaterialFilter, MeshFilter};
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

use crate::geometry::PyCell;
use crate::geometry::PyGeometry;
#[cfg(feature = "mesh")]
use crate::geometry::PyMeshGeometry;
use crate::geometry::PySurface;
use crate::geometry::{PyRegularCylindricalMesh, PyRegularRectangularMesh};
use crate::material::PyMaterial;

use super::mesh_slice::{parse_scores_arg, PyMeshSliceData};

/// A tally used to score physical quantities during particle transport simulation.
///
/// Tallies accumulate per-history statistics over all source particles for
/// quantities like flux, heating, or reaction rates (via MT numbers). Results
/// include mean values, standard deviations, and relative errors.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "Tally", unsendable, from_py_object)]
#[derive(Clone)]
pub struct PyTally {
    pub inner: Arc<Tally>,
}

/// Resolve a `Cell` or sequence of `Cell`s into the cell ids a `CellFilter`
/// bins over.
///
/// Every cell built in Python has an id from construction, so a tally can be
/// made before its geometry. A cell with none came from somewhere that set
/// none, and is refused with a normal Python exception rather than a panic
/// crossing the FFI boundary.
pub fn cell_filter_ids(cells: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    let py_cells: Vec<pyo3::PyRef<'_, PyCell>> =
        if let Ok(list) = cells.extract::<Vec<pyo3::PyRef<'_, PyCell>>>() {
            list
        } else if let Ok(single) = cells.extract::<pyo3::PyRef<'_, PyCell>>() {
            vec![single]
        } else {
            return Err(PyTypeError::new_err(
                "cells must be a Cell or a list of Cell instances",
            ));
        };
    if py_cells.is_empty() {
        return Err(PyValueError::new_err(
            "cells must contain at least one Cell",
        ));
    }
    py_cells
        .iter()
        .map(|c| {
            c.inner.cell_id.ok_or_else(|| {
                let label = match c.inner.name.as_deref() {
                    Some(name) => format!(" (name={name:?})"),
                    None => String::new(),
                };
                PyValueError::new_err(format!(
                    "cannot filter on a Cell with no id{label}: give it one with Cell(id=...)"
                ))
            })
        })
        .collect()
}

/// Resolve a `Surface` or sequence of `Surface`s into the surface ids a
/// `SurfaceFilter` bins over. Every surface built in Python has an id (one is
/// handed out when none is given), so a missing id means the surface came
/// from somewhere that set none.
fn surface_filter_ids(surfaces: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    surface_ids(surfaces, "surfaces")
}

/// The ids of the `Surface` or sequence of them given as `argument`.
pub(crate) fn surface_ids(surfaces: &Bound<'_, PyAny>, argument: &str) -> PyResult<Vec<usize>> {
    let py_surfaces: Vec<pyo3::PyRef<'_, PySurface>> =
        if let Ok(list) = surfaces.extract::<Vec<pyo3::PyRef<'_, PySurface>>>() {
            list
        } else if let Ok(single) = surfaces.extract::<pyo3::PyRef<'_, PySurface>>() {
            vec![single]
        } else {
            return Err(PyTypeError::new_err(format!(
                "{argument} must be a Surface or a list of Surface instances"
            )));
        };
    if py_surfaces.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{argument} must contain at least one Surface"
        )));
    }
    py_surfaces
        .iter()
        .map(|s| {
            s.inner.surface_id.ok_or_else(|| {
                PyValueError::new_err(format!(
                    "{argument} holds a Surface with no id: give it one with surface_id="
                ))
            })
        })
        .collect()
}

/// Resolve a `Material` or sequence of `Material`s into the `MaterialFilter`
/// that bins over them, with the core's reason as a `ValueError` when it
/// cannot (an empty list, or two materials sharing an id).
fn material_filter(materials: &Bound<'_, PyAny>) -> PyResult<MaterialFilter> {
    let py_mats: Vec<pyo3::PyRef<'_, PyMaterial>> =
        if let Ok(list) = materials.extract::<Vec<pyo3::PyRef<'_, PyMaterial>>>() {
            list
        } else if let Ok(single) = materials.extract::<pyo3::PyRef<'_, PyMaterial>>() {
            vec![single]
        } else {
            return Err(PyTypeError::new_err(
                "materials must be a Material or a list of Material instances",
            ));
        };
    let mat_refs: Vec<&yamc_materials::material::Material> =
        py_mats.iter().map(|m| &m.internal).collect();
    MaterialFilter::from_materials(&mat_refs).map_err(PyValueError::new_err)
}

/// Read `response=`: nuclide names, or a material's atom densities.
fn read_response(response: &Bound<'_, PyAny>) -> PyResult<Response> {
    if let Ok(name) = response.extract::<String>() {
        return Ok(Response::Nuclides(vec![name]));
    }
    if let Ok(names) = response.extract::<Vec<String>>() {
        return Ok(Response::Nuclides(names));
    }
    let material = response
        .extract::<PyRef<'_, PyMaterial>>()
        .map_err(|_| PyTypeError::new_err("response must be a str, list[str], or Material"))?;
    let densities = material
        .internal
        .get_atoms_per_barn_cm()
        .map_err(PyValueError::new_err)?;
    Ok(Response::Material(densities.into_iter().collect()))
}

fn read_energy_bins(bins: &Bound<'_, PyAny>) -> PyResult<EnergyBins> {
    if let Ok(name) = bins.extract::<String>() {
        return Ok(EnergyBins::Named(name));
    }
    bins.extract().map(EnergyBins::Edges).map_err(|_| {
        PyTypeError::new_err(
            "energy_bins must be a list of energy edges (eV, ascending) or the name \
             of a built-in group structure (e.g. 'CCFE-709', 'VITAMIN-J-175')",
        )
    })
}

/// The items of a tuple argument, whose length must be one of `lengths`.
fn tuple_items<'py>(
    value: &Bound<'py, PyAny>,
    lengths: std::ops::RangeInclusive<usize>,
    expected: &str,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let items: Vec<_> = value
        .extract()
        .map_err(|_| PyTypeError::new_err(format!("{expected}, as a tuple")))?;
    if lengths.contains(&items.len()) {
        Ok(items)
    } else {
        Err(PyValueError::new_err(format!(
            "{expected}, not {} items",
            items.len()
        )))
    }
}

fn read_energy_function(function: &Bound<'_, PyAny>) -> PyResult<EnergyFunction> {
    let items = tuple_items(
        function,
        2..=4,
        "energy_function must be (energy, y[, units[, interpolation]])",
    )?;
    let name = |i: usize| {
        items.get(i).map_or(Ok(None), |item| {
            item.extract::<Option<String>>().map_err(|_| {
                PyTypeError::new_err(
                    "the units and interpolation of energy_function must be strings",
                )
            })
        })
    };
    Ok(EnergyFunction {
        energy: items[0].extract()?,
        y: items[1].extract()?,
        units: name(2)?,
        interpolation: name(3)?,
    })
}

fn read_dose_coefficients(dose: &Bound<'_, PyAny>) -> PyResult<DoseCoefficients> {
    let items = tuple_items(
        dose,
        2..=3,
        "dose_coefficients must be (particle, geometry[, data_source])",
    )?;
    Ok(DoseCoefficients {
        particle: items[0].extract()?,
        geometry: items[1].extract()?,
        data_source: items.get(2).map(|item| item.extract()).transpose()?,
    })
}

/// Read `mesh=`: a regular mesh bins on its grid, anything else is an
/// unstructured mesh with a bin per cell.
fn mesh_filter(mesh: &Bound<'_, PyAny>) -> PyResult<Filter> {
    if let Ok(rect) = mesh.extract::<PyRegularRectangularMesh>() {
        return Ok(Filter::Mesh(MeshFilter::new(rect.internal)));
    }
    if let Ok(cyl) = mesh.extract::<PyRegularCylindricalMesh>() {
        return Ok(Filter::Mesh(MeshFilter::new_cylindrical(cyl.internal)));
    }
    #[cfg(feature = "mesh")]
    return unstructured_mesh_filter(mesh).map(Filter::UnstructuredMesh);
    #[cfg(not(feature = "mesh"))]
    Err(PyValueError::new_err(
        "an unstructured mesh needs the 'mesh' feature",
    ))
}

#[gen_stub_pymethods]
#[pymethods]
impl PyTally {
    /// Create a new Tally.
    ///
    /// Args:
    ///     scores (list, optional): Scores to tally (e.g., ['flux'], [101, 'heating']).
    ///         ``"leakage"`` is the weight of every particle that leaves through
    ///         any vacuum boundary, per source particle, scored at the exit with
    ///         the energy it leaves with; it needs no surfaces and works on CSG
    ///         and CAD models with any tracking mode. A leakage tally takes
    ///         ``energy_bins``, ``particle``, an energy function, and ``cells`` or
    ///         ``materials`` for the cell or material the particle leaked from,
    ///         and only leakage scores. CPU only.
    ///     name (str, optional): Name for the tally
    ///     id (int, optional): Numeric ID for the tally
    ///     nuclides (list, optional): Nuclides for per-nuclide *macroscopic*
    ///         breakdown at their real in-material density (e.g. ['Li6', 'Li7',
    ///         'total']). Mutually exclusive with ``response``.
    ///     response (str | list[str] | Material, optional): Score a *virtual*
    ///         response across the whole geometry (including void), decoupled
    ///         from the cell material:
    ///           * ``str`` / ``list[str]`` -- microscopic cross sections (barns)
    ///             for those nuclide(s) at unit density; one bin per nuclide.
    ///           * ``Material`` -- the material's *macroscopic* response,
    ///             weighting each nuclide's microscopic XS by its real atom
    ///             density; one combined bin (e.g. a SiO2 dose map).
    ///         Mutually exclusive with ``nuclides``.
    ///     cells (Cell | list[Cell], optional): Cell(s) to bin over -- one result bin
    ///         per cell. A single cell (not in a list) is also accepted.
    ///     materials (Material | list[Material], optional): Material(s) to bin over --
    ///         one result bin per material. A single material (not in a list) is also
    ///         accepted.
    ///     surfaces (Surface | list[Surface], optional): Make this a surface-current
    ///         tally: it scores each time a particle crosses one of these surfaces,
    ///         rather than along tracks or at collisions, with one result bin per
    ///         surface in the order given. Its scores count crossings per source
    ///         particle, by the side of the surface they cross to:
    ///
    ///           * ``"current-above"`` -- crossings towards the surface's ``.above``
    ///             side, each adding the particle weight.
    ///           * ``"current-below"`` -- crossings towards ``.below``, each adding
    ///             the particle weight.
    ///           * ``"current-net"`` -- above minus below: the weight with a plus
    ///             sign towards ``.above`` and a minus sign towards ``.below``.
    ///
    ///         Which side is ``.above`` is the same as for regions: outside a
    ///         ``Sphere``, ``Cylinder``, ``Cone`` or ``Torus``, and the positive side
    ///         of a ``Plane`` (``x > offset`` for ``axis="x"``). So on a sphere
    ///         ``"current-above"`` is the outward current and ``"current-below"``
    ///         the inward one; on an x plane they are the currents towards +x and
    ///         -x. For the outer surface of a body in vacuum nothing comes back, so
    ///         ``"current-above"`` and ``"current-net"`` are both the leakage, and
    ///         ``"current-below"`` is zero. Inside a model a particle can cross the
    ///         same surface several times, and each crossing counts.
    ///
    ///         A surface tally takes ``energy_bins`` (the crossing energy),
    ///         ``cosine_bins``, ``particle`` and an energy function, and no cells,
    ///         materials, mesh, nuclides, response or estimator. It needs surface
    ///         tracking (not ``"woodcock"`` or ``"hybrid"``) and CSG surfaces. It
    ///         also runs with ``compute="gpu"``, except with ``cosine_bins``. Units
    ///         are particles per source particle.
    ///     cosine_bins (list[float], optional): Bin a surface tally by the cosine of
    ///         the angle between the particle's direction and the surface normal at
    ///         the crossing, the normal pointing to ``.above`` (outwards on a
    ///         sphere). Ascending edges within ``[-1, 1]``: a cosine of 1 is
    ///         straight along the normal, 0 is grazing, and negative cosines are
    ///         crossings towards ``.below``. ``[-1.0, 0.0, 1.0]`` splits crossings
    ///         by direction; ``[math.cos(math.radians(17.28)), 1.0]`` keeps only
    ///         particles leaving within 17.28 degrees of the normal, as a detector
    ///         that views part of a surface sees. Needs ``surfaces``.
    ///     mesh (optional): A mesh to bin on. A ``RegularRectangularMesh`` or
    ///         ``RegularCylindricalMesh`` bins on its grid. A ``MeshGeometry``
    ///         (its own tets) or an ``UnstructuredMesh`` (a tally-only mesh)
    ///         gives a bin per cell, in the order of ``tetrahedra`` or
    ///         ``cells``; with a region name, ``(geometry, "breeder")``, only
    ///         that volume's cells score.
    ///     energy_bins (list[float] | str, optional): Energy bin boundaries in
    ///         eV, ascending, or the name of a built-in group structure such as
    ///         ``"VITAMIN-J-175"`` or ``"CCFE-709"`` (all names are in
    ///         ``group_structure_names()``).
    ///     energy_function (tuple, optional): ``(energy, y[, units[, interpolation]])``
    ///         for energy-dependent weighting. The optional fourth item names the
    ///         interpolation, as ``as_energy_function()`` returns it.
    ///     interpolation (str, optional): How ``energy_function`` interpolates
    ///         between its points: ``"cubic"`` (natural cubic spline in linear
    ///         energy, the default, needs 4 points), ``"linear"``, or
    ///         ``"log-log"`` (linear in log energy and log value, the convention
    ///         for tabulated coefficients and how contact dose reads them; an
    ///         interval with a zero value falls back to linear). Only valid with
    ///         ``energy_function``.
    ///     dose_coefficients (tuple, optional): (particle, geometry[, data_source]) for dose.
    ///         The coefficients are interpolated log-log, as contact dose reads
    ///         the same tables. The tally scores only the particle the
    ///         coefficients are for, so ``particle`` need not be passed as well.
    ///         The particle is ``"neutron"``, ``"photon"`` or
    ///         ``"neutron_photon"``. The last is the total dose of a coupled
    ///         run: neutrons and photons are each weighted by their own
    ///         coefficients and scored into the same bin, so the standard
    ///         deviation is that of the total. Two tallies added afterwards
    ///         cannot give it, because the photons of a history are correlated
    ///         with the neutrons that produced them. It takes no ``particle``
    ///         and runs on the CPU only.
    ///     particle (str, optional): "neutron" or "photon". With
    ///         ``dose_coefficients`` it defaults to their particle, and naming
    ///         the other one raises ``ValueError``.
    ///     parent_nuclides (list[str], optional): Nuclides for N1S parent binning
    ///     covariance (bool): Also accumulate the covariance of the bin means,
    ///         history by history, read back as :attr:`covariance`. Off by
    ///         default. A per-bin ``standard_deviation`` treats the bins as
    ///         independent, which they are not: bins scored by the same
    ///         histories move together, so anything summed over them, a
    ///         reaction rate over a spectrum, inherits an understated error
    ///         from the standard deviations alone. Meant for spectra: it is
    ///         limited to 2048 bins, and CPU only.
    ///
    /// Notes:
    ///     ``cells`` and ``materials`` are mutually exclusive -- a single tally
    ///     binning over both cells and materials is not supported (use separate
    ///     tallies).
    ///
    ///     When multiple cells or materials are provided, the ``mean``/``standard_deviation``
    ///     arrays grow to hold one bin per cell/material, in the order given.
    ///     Flat bin layout (slowest → fastest varying) is:
    ///     ``score → cell → material → nuclide → parent_nuclide → energy → mesh``.
    #[new]
    #[pyo3(signature = (
        scores=None, name=None, id=None, nuclides=None, response=None,
        cells=None, materials=None, surfaces=None, cosine_bins=None,
        mesh=None,
        energy_bins=None, energy_function=None,
        interpolation=None, dose_coefficients=None, particle=None, parent_nuclides=None,
        estimator=None, covariance=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        #[gen_stub(override_type(
            type_repr = "typing.Sequence[builtins.str | builtins.int] | None"
        ))]
        scores: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
        id: Option<u32>,
        nuclides: Option<Vec<String>>,
        #[gen_stub(override_type(type_repr = "str | typing.Sequence[str] | Material | None"))]
        response: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Cell | typing.Sequence[Cell] | None"))] cells: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "Material | typing.Sequence[Material] | None"))]
        materials: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Surface | typing.Sequence[Surface] | None"))]
        surfaces: Option<&Bound<'_, PyAny>>,
        cosine_bins: Option<Vec<f64>>,
        #[gen_stub(override_type(
            type_repr = "RegularRectangularMesh | RegularCylindricalMesh | MeshGeometry | UnstructuredMesh | tuple[MeshGeometry | UnstructuredMesh, builtins.str] | tuple[MeshGeometry, builtins.int] | None"
        ))]
        mesh: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(
            type_repr = "typing.Sequence[builtins.float] | builtins.str | None"
        ))]
        energy_bins: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(
            type_repr = "tuple[typing.Sequence[builtins.float], typing.Sequence[builtins.float]] | tuple[typing.Sequence[builtins.float], typing.Sequence[builtins.float], builtins.str] | tuple[typing.Sequence[builtins.float], typing.Sequence[builtins.float], builtins.str, builtins.str] | None"
        ))]
        energy_function: Option<&Bound<'_, PyAny>>,
        interpolation: Option<String>,
        #[gen_stub(override_type(
            type_repr = "tuple[builtins.str, builtins.str] | tuple[builtins.str, builtins.str, builtins.str] | None"
        ))]
        dose_coefficients: Option<&Bound<'_, PyAny>>,
        particle: Option<String>,
        parent_nuclides: Option<Vec<String>>,
        estimator: Option<String>,
        covariance: bool,
    ) -> PyResult<Self> {
        // Only reading the arguments happens here: what they may be, together
        // and alone, is `TallyInputs::build`'s to say.
        TallyInputs {
            scores: scores.map(parse_scores_arg).transpose()?,
            name,
            id,
            nuclides,
            response: response.map(read_response).transpose()?,
            cells: cells.map(cell_filter_ids).transpose()?,
            materials: materials.map(material_filter).transpose()?,
            surfaces: surfaces.map(surface_filter_ids).transpose()?,
            cosine_bins,
            mesh: mesh.map(mesh_filter).transpose()?,
            energy_bins: energy_bins.map(read_energy_bins).transpose()?,
            energy_function: energy_function.map(read_energy_function).transpose()?,
            interpolation,
            dose_coefficients: dose_coefficients.map(read_dose_coefficients).transpose()?,
            particle: particle
                .map(|p| p.parse())
                .transpose()
                .map_err(PyValueError::new_err)?,
            parent_nuclides,
            estimator,
            covariance,
        }
        .build()
        .map(|tally| PyTally {
            inner: Arc::new(tally),
        })
        .map_err(PyValueError::new_err)
    }

    /// List of scores to tally.
    ///
    /// Scores can be specified as:
    /// - Integers representing ENDF MT numbers (e.g., 1 for total cross section)
    /// - String "flux" for neutron flux
    /// - String "heating" for heating/energy deposition
    ///
    /// Returns:
    ///     List of scores (integers or strings)
    #[getter]
    pub fn scores(&self) -> Vec<Py<PyAny>> {
        Python::attach(|py| {
            self.inner
                .scores
                .iter()
                .map(|score| match score {
                    // Unnamed MT → return as Python int
                    Score::ReactionRate(r) if r.display_name.is_none() => {
                        r.mt.as_i32().into_pyobject(py).unwrap().into_any().unbind()
                    }
                    // Everything else → return as Python string
                    _ => score.name().into_pyobject(py).unwrap().into_any().unbind(),
                })
                .collect()
        })
    }

    /// List of nuclides for per-nuclide tally breakdown.
    ///
    /// When set, each score is broken down by the individual contribution
    /// of each listed nuclide. The special string "total" gives the
    /// material-total (macroscopic cross section summed over all nuclides).
    ///
    /// Compatible with the ``tally.nuclides`` property.
    ///
    /// Returns:
    ///     list[str]: Nuclide names (e.g., ['Li6', 'Li7', 'total']).
    ///         Empty list means material-total only (the default).
    ///
    /// Examples:
    ///     >>> tally.nuclides = ['Li6', 'Li7', 'Be9']
    ///     >>> tally.nuclides = ['U235', 'total']
    #[getter]
    pub fn nuclides(&self) -> Vec<String> {
        self.inner.nuclides.iter().map(|n| n.to_string()).collect()
    }

    /// Tally estimator: "track-length" (default) or "collision".
    ///
    /// "track-length" scores at every cell crossing, weighted by the
    /// segment length in each crossed bin. "collision" scores at every
    /// collision site as `weight / Σ_t`. Both converge to the same
    /// physical flux for a given history budget, with different
    /// variance characteristics -- collision is lower variance in
    /// optically-thick regions and touches fewer bins per history,
    /// which helps cache pressure on large mesh tallies.
    ///
    /// Returns:
    ///     str: "track-length" or "collision".
    #[getter]
    pub fn estimator(&self) -> &'static str {
        self.inner.estimator.as_str()
    }

    /// The virtual response target, or ``None`` for a normal
    /// macroscopic tally.
    ///
    /// Mirrors the ``response=`` constructor argument, so one of:
    ///
    /// - ``dict[str, float]`` (nuclide -> atoms/barn-cm) for a material
    ///   response (the tally scores that material's macroscopic response).
    /// - ``list[str]`` of nuclide names for a unit-density nuclide overlay.
    /// - ``None`` for a normal (density-multiplied) macroscopic tally.
    #[getter]
    pub fn response(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        if let Some(mat) = &self.inner.overlay_material {
            let dict = pyo3::types::PyDict::new(py);
            for (nuc, dens) in mat {
                dict.set_item(nuc, *dens).unwrap();
            }
            Some(dict.into_any().unbind())
        } else if !self.inner.multiply_density {
            let names: Vec<String> = self
                .inner
                .nuclides
                .iter()
                .filter_map(|n| match n {
                    yamc_tallies::NuclideBin::Specific(name) => Some(name.clone()),
                    yamc_tallies::NuclideBin::Total => None,
                })
                .collect();
            Some(names.into_pyobject(py).unwrap().into_any().unbind())
        } else {
            None
        }
    }

    /// Optional name for the tally.
    ///
    /// Returns:
    ///     String name or None
    #[getter]
    pub fn name(&self) -> Option<String> {
        self.inner.name.clone()
    }

    /// Set the tally's name label.
    #[setter(name)]
    pub fn set_name(&mut self, name: Option<String>) -> PyResult<()> {
        let tally = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "Cannot modify tally: multiple references exist",
            )
        })?;
        tally.name = name;
        Ok(())
    }

    /// Optional numeric identifier for the tally.
    ///
    /// Returns:
    ///     Integer ID or None
    #[getter]
    pub fn id(&self) -> Option<u32> {
        self.inner.tally_id
    }

    /// Set the tally's numeric identifier.
    #[setter(id)]
    pub fn set_id(&mut self, id: u32) -> PyResult<()> {
        let tally = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "Cannot modify tally: multiple references exist",
            )
        })?;
        tally.tally_id = Some(id);
        Ok(())
    }

    /// Units of each score's results per source particle.
    ///
    /// Derived from the score type and filters:
    /// - Flux: ``"cm/source-particle"`` (a track length; mesh tallies are per
    ///   element, not per cm3, until ``TallyResult.to`` divides by volume)
    /// - Heating: ``"eV/source-particle"``
    /// - Reactions: ``"reactions/source-particle"``
    /// - With an ``energy_function=`` argument: its units times the score's,
    ///   e.g. ``"pSv·cm²·cm/source-particle"``
    ///
    /// Returns:
    ///     list[str]: Units string for each score
    #[getter]
    pub fn units(&self) -> Vec<String> {
        self.inner.derive_units()
    }

    // -----------------------------------------------------------------------
    // Filter keyword properties (read-write)
    // -----------------------------------------------------------------------

    /// The RegularRectangularMesh used for spatial binning, or None (also None
    /// when the tally uses a cylindrical mesh -- see :attr:`cylindrical_mesh`).
    #[getter]
    pub fn mesh(&self) -> Option<PyRegularRectangularMesh> {
        self.inner.filters.iter().find_map(|f| {
            if let Filter::Mesh(mf) = f {
                mf.rectangular_mesh().map(|m| PyRegularRectangularMesh {
                    internal: m.clone(),
                })
            } else {
                None
            }
        })
    }

    /// The RegularCylindricalMesh used for spatial binning, or None.
    #[getter]
    pub fn cylindrical_mesh(&self) -> Option<PyRegularCylindricalMesh> {
        self.inner.filters.iter().find_map(|f| {
            if let Filter::Mesh(mf) = f {
                mf.cylindrical_mesh().map(|m| PyRegularCylindricalMesh {
                    internal: m.clone(),
                })
            } else {
                None
            }
        })
    }

    /// The particle the tally scores: "neutron" or "photon" from its particle
    /// filter, "neutron_photon" for a total dose tally, or None for every
    /// particle.
    #[getter]
    pub fn particle(&self) -> Option<String> {
        if let Some(ef) = self.inner.get_energy_function_filter()
            && ef.is_particle_specific()
        {
            let names: Vec<&str> = ef
                .particles()
                .into_iter()
                .map(ParticleType::as_str)
                .collect();
            return Some(names.join("_"));
        }
        self.inner.filters.iter().find_map(|f| {
            if let Filter::ParticleType(pf) = f {
                Some(pf.particle_type.to_string())
            } else {
                None
            }
        })
    }

    /// Parent nuclide names for N1S binning, or None.
    #[getter]
    pub fn parent_nuclides(&self) -> Option<Vec<String>> {
        self.inner.filters.iter().find_map(|f| {
            if let Filter::ParentNuclide(pnf) = f {
                Some(pnf.nuclides.clone())
            } else {
                None
            }
        })
    }

    /// Energy bin boundaries in eV, or None.
    #[getter]
    pub fn energy_bins(&self) -> Option<Vec<f64>> {
        self.inner.filters.iter().find_map(|f| {
            if let Filter::Energy(ef) = f {
                Some(ef.bins.clone())
            } else {
                None
            }
        })
    }

    /// Energy function filter data as an ``(energy, y, units, interpolation)``
    /// tuple, or None. Passing it back as ``energy_function=`` rebuilds the
    /// same filter. For a ``"neutron_photon"`` dose tally this is the neutron
    /// curve alone.
    #[getter]
    pub fn energy_function(&self) -> Option<(Vec<f64>, Vec<f64>, Option<String>, String)> {
        self.inner.filters.iter().find_map(|f| {
            if let Filter::EnergyFunction(ef) = f {
                Some((
                    ef.energy().to_vec(),
                    ef.y().to_vec(),
                    ef.units.clone(),
                    ef.interpolation().name().to_string(),
                ))
            } else {
                None
            }
        })
    }

    /// Cell IDs of the cell filter, or None if no cell filter is set.
    #[getter]
    pub fn cells(&self) -> Option<Vec<u32>> {
        self.inner.filters.iter().find_map(|f| {
            if let Filter::Cell(cf) = f {
                Some(cf.cell_ids.clone())
            } else {
                None
            }
        })
    }

    /// Surface ids of the surface filter, or None for a tally that is not a
    /// surface tally.
    #[getter]
    pub fn surfaces(&self) -> Option<Vec<usize>> {
        self.inner
            .get_surface_filter()
            .map(|f| f.surface_ids.clone())
    }

    /// Cosine bin edges of a surface tally, or None if it has none.
    #[getter]
    pub fn cosine_bins(&self) -> Option<Vec<f64>> {
        self.inner.get_cosine_filter().map(|f| f.edges.clone())
    }

    /// Set the cell filter. Accepts a single Cell or a list of Cells. A value
    /// that is refused leaves the filter as it was.
    #[setter]
    pub fn set_cells(&mut self, cells: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let tally = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "Cannot modify tally: multiple references exist",
            )
        })?;
        let cell_ids = cells.map(cell_filter_ids).transpose()?;
        tally.filters.retain(|f| !matches!(f, Filter::Cell(_)));
        if let Some(cell_ids) = cell_ids {
            tally
                .filters
                .push(Filter::Cell(CellFilter::from_ids(cell_ids)));
        }
        Ok(())
    }

    /// Material IDs of the material filter, or None if no material filter is set.
    #[getter]
    pub fn materials(&self) -> Option<Vec<u32>> {
        self.inner.filters.iter().find_map(|f| {
            if let Filter::Material(mf) = f {
                Some(mf.material_ids.clone())
            } else {
                None
            }
        })
    }

    /// Set the material filter. Accepts a single Material or a list of
    /// Materials. A value that is refused leaves the filter as it was.
    #[setter]
    pub fn set_materials(&mut self, materials: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let tally = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "Cannot modify tally: multiple references exist",
            )
        })?;
        let filter = materials.map(material_filter).transpose()?;
        tally.filters.retain(|f| !matches!(f, Filter::Material(_)));
        if let Some(filter) = filter {
            tally.filters.push(Filter::Material(filter));
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal helpers for vtkhdf.py
    // -----------------------------------------------------------------------

    /// Number of energy bins (1 if no energy filter).
    #[getter]
    pub fn n_energy_bins(&self) -> usize {
        self.inner
            .filters
            .iter()
            .find_map(|f| {
                if let Filter::Energy(ef) = f {
                    Some(ef.num_bins())
                } else {
                    None
                }
            })
            .unwrap_or(1)
    }

    /// Number of parent nuclide bins (1 if no parent nuclide filter).
    #[getter]
    pub fn n_parent_bins(&self) -> usize {
        self.inner
            .filters
            .iter()
            .find_map(|f| {
                if let Filter::ParentNuclide(pnf) = f {
                    Some(pnf.num_bins())
                } else {
                    None
                }
            })
            .unwrap_or(1)
    }

    /// Number of mesh bins (0 if no mesh filter).
    #[getter]
    pub fn n_mesh_bins(&self) -> usize {
        self.inner
            .filters
            .iter()
            .find_map(|f| match f {
                Filter::Mesh(mf) => Some(mf.num_bins()),
                #[cfg(feature = "mesh")]
                Filter::UnstructuredMesh(umf) => Some(umf.num_bins()),
                _ => None,
            })
            .unwrap_or(0)
    }

    /// Whether this tally uses an unstructured mesh.
    #[getter]
    pub fn has_unstructured_mesh(&self) -> bool {
        self.inner.filters.iter().any(|f| {
            #[cfg(feature = "mesh")]
            if matches!(f, Filter::UnstructuredMesh(_)) {
                return true;
            }
            let _ = f;
            false
        })
    }

    /// Unstructured mesh vertices (for vtkhdf export). None if no unstructured mesh.
    #[getter]
    pub fn unstructured_mesh_vertices(&self) -> Option<Vec<[f64; 3]>> {
        #[cfg(feature = "mesh")]
        for f in &self.inner.filters {
            if let Filter::UnstructuredMesh(umf) = f {
                return Some(umf.mesh().topology.vertices.clone());
            }
        }
        None
    }

    /// Unstructured mesh connectivity (for vtkhdf export), one tet per bin.
    /// None if no unstructured mesh.
    #[getter]
    pub fn unstructured_mesh_connectivity(&self) -> Option<Vec<[u32; 4]>> {
        #[cfg(feature = "mesh")]
        for f in &self.inner.filters {
            if let Filter::UnstructuredMesh(umf) = f {
                return Some(umf.tets());
            }
        }
        None
    }

    /// Volumes of every mesh cell in cm³, in one call, for any mesh filter
    /// (rectangular, cylindrical, or unstructured). ``None`` if the tally has
    /// no mesh filter.
    pub fn mesh_element_volumes(&self) -> Option<Vec<f64>> {
        for f in &self.inner.filters {
            if let Filter::Mesh(mf) = f {
                return Some(
                    (0..mf.num_bins())
                        .map(|b| mf.get_element_volume(b))
                        .collect(),
                );
            }
            #[cfg(feature = "mesh")]
            if let Filter::UnstructuredMesh(umf) = f {
                return Some(
                    (0..umf.num_bins())
                        .map(|b| umf.get_element_volume(b))
                        .collect(),
                );
            }
        }
        None
    }

    /// Volume of mesh cell ``bin`` in cm³, for any mesh filter (rectangular,
    /// cylindrical, or unstructured). ``None`` if the tally has no mesh.
    ///
    /// For a rectangular mesh every cell shares the same volume; for a
    /// cylindrical mesh outer radial rings are larger; for an unstructured
    /// mesh each tetrahedron has its own volume.
    #[pyo3(signature = (bin))]
    pub fn mesh_element_volume(&self, bin: usize) -> Option<f64> {
        for f in &self.inner.filters {
            if let Filter::Mesh(mf) = f {
                return Some(mf.get_element_volume(bin));
            }
            #[cfg(feature = "mesh")]
            if let Filter::UnstructuredMesh(umf) = f {
                return Some(umf.get_element_volume(bin));
            }
        }
        None
    }

    // -----------------------------------------------------------------------
    // Accumulated results (populated by `simulate_transport`)
    // -----------------------------------------------------------------------

    /// Per-bin mean value, flat over
    /// ``[score][cell][material][nuclide][parent][energy][mesh]``
    /// (mesh fastest; dimensions without a filter have a single bin).
    ///
    /// Returns:
    ///     list[float]: Mean per bin. All zeros before a simulation has run.
    #[getter]
    pub fn mean(&self) -> Vec<f64> {
        self.inner.get_mean()
    }

    /// Per-bin standard error of the mean, flat in the same bin order
    /// as :attr:`mean`.
    ///
    /// Returns:
    ///     list[float]: Standard error of the mean per bin. All zeros
    ///         before a simulation has run.
    #[getter]
    pub fn standard_deviation(&self) -> Vec<f64> {
        self.inner.get_standard_deviation()
    }

    /// Covariance of the bin means, a ``num_bins x num_bins`` nested list in the
    /// same bin order as :attr:`mean`, or ``None`` unless the tally was built
    /// with ``covariance=True`` and a simulation has run.
    ///
    /// Its diagonal is ``standard_deviation`` squared. For an energy-binned
    /// flux tally it is what ``Pulse(flux_covariance=...)`` takes, so a
    /// transmutation gets the spectrum's error with its correlations.
    #[getter]
    pub fn covariance(&self) -> Option<Vec<Vec<f64>>> {
        let n = self.inner.num_bins();
        self.inner
            .get_covariance()
            .map(|c| c.chunks(n).map(|row| row.to_vec()).collect())
    }

    /// Per-bin relative error (``standard_deviation / abs(mean)``, 0 for a
    /// zero mean), flat in the same bin order as :attr:`mean`.
    ///
    /// Returns:
    ///     list[float]: Relative error per bin.
    #[getter]
    pub fn relative_error(&self) -> Vec<f64> {
        self.inner.get_rel_error()
    }

    /// Extract a 2D slice of mesh tally data for plotting.
    ///
    /// Returns a 2D list of tally values for the slice plane. The shape
    /// is ``[n_vertical][n_horizontal]`` matching the mesh dimensions for
    /// the chosen basis.
    ///
    /// Args:
    ///     basis: Slice plane - "xy", "xz", or "yz"
    ///     slice_coord: Float position along the fixed axis (default: mesh center)
    ///     score_index: Which score to extract, 0-indexed (default: 0)
    ///     energy_index: Which energy bin (default: sum over all)
    ///     value: Which statistic - "mean", "standard_deviation", or "relative_error" (default: "mean")
    ///
    /// Returns:
    ///     A :class:`MeshSliceData` with ``values``, ``h_edges``, ``v_edges``,
    ///     ``extent``, ``h_label``, ``v_label``.
    ///     Also behaves like a 2D list for backward compatibility
    ///     (``np.array(tally.extract_mesh_slice(...))`` still works).
    ///
    /// Raises:
    ///     ValueError: If the tally has no mesh or parameters are invalid
    ///     NotImplementedError: If summing errors without recorded covariance.
    #[pyo3(signature = (basis="xy", slice_coord=None, score_index=0, energy_index=None, value="mean"))]
    pub fn extract_mesh_slice(
        &self,
        basis: &str,
        slice_coord: Option<f64>,
        score_index: usize,
        energy_index: Option<usize>,
        value: &str,
    ) -> PyResult<PyMeshSliceData> {
        let values = self
            .inner
            .extract_mesh_slice(basis, slice_coord, score_index, energy_index, value)
            .map_err(super::mesh_error)?;
        super::mesh_slice::mesh_slice_data(&self.inner, values, basis)
    }

    /// Create an interactive WASM-based mesh tally viewer.
    ///
    /// Returns an :class:`InteractiveTallyPlot` that renders inline in Jupyter
    /// and can be saved as a self-contained HTML file.
    ///
    /// Args:
    ///     geometry: Optional Geometry or MeshGeometry for outline overlay.
    ///     basis: Initial slice plane ("xy", "xz", or "yz").
    ///     slice_coord: Initial slice coordinate (default: mesh center).
    ///     slices: Which slices to embed. ``None`` = just the initial slice,
    ///         a list of ints = specific bin indices, ``"all"`` = every bin.
    ///     score_index: Which score to display.
    ///     energy_index: Energy bin (``None`` = sum over energy).
    ///     value: "mean", "standard_deviation", or "relative_error".
    ///     colorscale: Colorscale name (Viridis, Cividis, Hot, etc.).
    ///     log_scale: Use logarithmic color scale.
    ///     outline: "material", "cell", or ``None``.
    ///     resolution: Total pixel budget for geometry outline sampling.
    ///     axis_units: "mm", "cm", "m", or "km".
    ///     contour_kwargs: Dict with "colors" and "linewidths" for outlines.
    ///     title: Plot title (auto-generated if None).
    ///     colorbar_title: Colorbar label (auto-generated if None).
    ///     scaling_factor: Multiply all tally values by this factor (default 1.0).
    ///     font_size: Base font size in pixels for labels and ticks (default 12).
    ///
    /// Returns:
    ///     InteractiveTallyPlot
    #[gen_stub(skip)] // FIXME(stub): pyo3-stub-gen mishandles Option<&str> default; hand-add in stub patch-merge
    #[pyo3(signature = (geometry=None, basis="xy", slice_coord=None, slices=None, score_index=0, energy_index=None, value=None, colorscale="Viridis", log_scale=true, outline="material", resolution=400000, axis_units="cm", contour_kwargs=None, title=None, colorbar_title=None, scaling_factor=1.0, font_size=18, show_colorbar=true))]
    pub fn plot(
        &self,
        py: Python<'_>,
        geometry: Option<&Bound<'_, PyAny>>,
        basis: &str,
        slice_coord: Option<f64>,
        slices: Option<&Bound<'_, PyAny>>,
        score_index: usize,
        energy_index: Option<usize>,
        value: Option<&Bound<'_, PyAny>>,
        colorscale: &str,
        log_scale: bool,
        outline: Option<&str>,
        resolution: Option<usize>,
        axis_units: &str,
        contour_kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
        title: Option<&str>,
        colorbar_title: Option<&str>,
        scaling_factor: f64,
        font_size: usize,
        show_colorbar: bool,
    ) -> PyResult<crate::ui::PyInteractiveTallyPlot> {
        use crate::ui::parse_contour_kwargs;
        use crate::ui::{
            build_interactive_tally_html, EmbeddedSlice, InteractiveTallyParams, MeshMeta,
            PyInteractiveTallyPlot,
        };

        // Validate basis
        if !["xy", "xz", "yz"].contains(&basis) {
            return Err(PyValueError::new_err("basis must be 'xy', 'xz', or 'yz'"));
        }
        let length_scale = yamc_plot::axis_unit_scale(axis_units).map_err(PyValueError::new_err)?;

        // Get mesh info
        let mesh_filter = self.inner.get_mesh_filter().ok_or_else(|| {
            PyValueError::new_err("tally has no mesh (pass mesh= to the Tally constructor)")
        })?;
        let mesh = mesh_filter.rectangular_mesh().ok_or_else(|| {
            PyValueError::new_err("mesh slice plotting requires a rectangular mesh")
        })?;
        let ll = mesh.lower_left();
        let ur = mesh.upper_right();
        let dim = mesh.shape();
        let width = mesh.width();

        let (_, _, fixed_axis, _, _, _) = crate::id_map_helper::basis_axes(basis).unwrap();
        let fixed_dim = dim[fixed_axis];

        // Determine which slice bin indices to embed
        let slice_indices: Vec<usize> = if let Some(s) = slices {
            if let Ok(s_str) = s.extract::<String>() {
                if s_str == "all" {
                    (0..fixed_dim).collect()
                } else {
                    return Err(PyValueError::new_err(
                        "slices must be None, 'all', or a list of ints",
                    ));
                }
            } else if let Ok(s_list) = s.extract::<Vec<usize>>() {
                s_list
            } else {
                return Err(PyValueError::new_err(
                    "slices must be None, 'all', or a list of ints",
                ));
            }
        } else {
            // Default: single center slice
            let coord = slice_coord.unwrap_or((ll[fixed_axis] + ur[fixed_axis]) / 2.0);
            let idx = ((coord - ll[fixed_axis]) / width[fixed_axis]).floor() as usize;
            vec![idx.min(fixed_dim - 1)]
        };

        // Parse value: str, list of str, or None (default: "mean")
        let values: Vec<String> = if let Some(val) = value {
            if let Ok(s) = val.extract::<String>() {
                vec![s]
            } else if let Ok(list) = val.extract::<Vec<String>>() {
                if list.is_empty() {
                    return Err(PyValueError::new_err("value list must not be empty"));
                }
                list
            } else {
                return Err(PyValueError::new_err(
                    "value must be a string or list of strings ('mean', 'standard_deviation', 'relative_error')",
                ));
            }
        } else {
            vec!["mean".to_string()]
        };
        let display_value = &values[0];

        // Extract slices for the display value (heatmap)
        let raw_slices = self
            .inner
            .extract_mesh_slices(
                basis,
                &slice_indices,
                score_index,
                energy_index,
                display_value,
            )
            .map_err(super::mesh_error)?;

        // Extract slices for extra values (tooltip only)
        let mut extra_value_slices: Vec<(String, Vec<(usize, Vec<f64>)>)> = Vec::new();
        for v in &values[1..] {
            let extra = self
                .inner
                .extract_mesh_slices(basis, &slice_indices, score_index, energy_index, v)
                .map_err(super::mesh_error)?;
            extra_value_slices.push((v.clone(), extra));
        }

        // Size warning
        let extra_bytes: usize = extra_value_slices
            .iter()
            .flat_map(|(_, slices)| slices.iter().map(|(_, d)| d.len() * 8))
            .sum();
        let total_bytes: usize =
            raw_slices.iter().map(|(_, d)| d.len() * 8).sum::<usize>() + extra_bytes;
        let total_mb = total_bytes as f64 / (1024.0 * 1024.0);
        // base64 is ~4/3 of raw + HTML overhead
        let est_html_mb = total_mb * 1.4 + 0.5;
        if est_html_mb > 16.0 {
            pyo3::Python::attach(|py| {
                let warnings = py.import("warnings").ok();
                if let Some(w) = warnings {
                    let _ = w.call_method1(
                        "warn",
                        (format!(
                            "Embedding {} slices will produce ~{:.0} MB HTML. Consider reducing slices.",
                            slice_indices.len(),
                            est_html_mb
                        ),),
                    );
                }
            });
        }

        let embedded_slices: Vec<EmbeddedSlice> = raw_slices
            .into_iter()
            .map(|(bin_idx, data)| EmbeddedSlice {
                basis: basis.to_string(),
                bin_index: bin_idx,
                data,
            })
            .collect();

        // Build extra value slices for tooltip
        let extra_values: Vec<crate::ui::ExtraValueSlices> = extra_value_slices
            .into_iter()
            .map(|(vname, raw)| crate::ui::ExtraValueSlices {
                value_name: vname,
                slices: raw
                    .into_iter()
                    .map(|(bin_idx, data)| EmbeddedSlice {
                        basis: basis.to_string(),
                        bin_index: bin_idx,
                        data,
                    })
                    .collect(),
            })
            .collect();

        let initial_slice_index = slice_indices[0].min(fixed_dim - 1);

        // Parse contour kwargs
        let contour = parse_contour_kwargs(contour_kwargs)?;

        // Build geometry JSON if provided. The optional surface_table
        // carries names for the surface-hover tooltip; only populated for
        // CSG geometries (mesh has no CSG surfaces to walk).
        let (geometry_json, geometry_kind, cell_names, material_names, surface_table) = {
            let csg_geom: Option<pyo3::PyRef<'_, PyGeometry>> =
                geometry.and_then(|g| g.extract().ok());
            #[cfg(feature = "mesh")]
            let mesh_geom: Option<pyo3::PyRef<'_, PyMeshGeometry>> = if csg_geom.is_none() {
                geometry.and_then(|g| g.extract().ok())
            } else {
                None
            };
            #[cfg(not(feature = "mesh"))]
            let mesh_geom: Option<()> = None;

            if geometry.is_some() && csg_geom.is_none() && mesh_geom.is_none() {
                return Err(PyTypeError::new_err(
                    "geometry must be a Geometry or MeshGeometry instance",
                ));
            }

            if let Some(ref g) = csg_geom {
                use yamc::geometry::conversion::geometry_to_csg;
                let csg = geometry_to_csg(&g.inner);
                let json = serde_json::to_string(&csg)
                    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
                // Collect names
                let mut cn = std::collections::HashMap::new();
                let mut mn = std::collections::HashMap::new();
                for cell in &g.inner.cells {
                    let cid = cell.cell_id.map(|id| id as i32).unwrap_or(-1);
                    if let Some(name) = &cell.name {
                        cn.entry(cid).or_insert_with(|| name.clone());
                    }
                    if let Some(mat) = cell
                        .material_idx
                        .and_then(|i| g.inner.materials.get(i as usize))
                    {
                        let mid = mat.get_material_id().map(|id| id as i32).unwrap_or(-1);
                        if let Some(name) = mat.get_name() {
                            mn.entry(mid).or_insert_with(|| name.to_string());
                        }
                    }
                }
                let surface_table = yamc_plot::build_surface_table(&csg);
                (Some(json), Some("csg"), cn, mn, Some(surface_table))
            } else if let Some(ref _m) = mesh_geom {
                #[cfg(feature = "mesh")]
                {
                    use yamc::geometry::conversion::mesh_geometry_to_geo_mesh;
                    let geo_mesh = mesh_geometry_to_geo_mesh(&_m.inner);
                    let json = serde_json::to_string(&geo_mesh)
                        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
                    let mut cn = std::collections::HashMap::new();
                    let mut mn = std::collections::HashMap::new();
                    for cell in &_m.inner.cells {
                        let cid = cell.cell_id.map(|id| id as i32).unwrap_or(-1);
                        if let Some(name) = &cell.name {
                            cn.entry(cid).or_insert_with(|| name.clone());
                        }
                        if let Some(mat) = cell
                            .material_idx
                            .and_then(|i| _m.inner.materials.get(i as usize))
                        {
                            let mid = mat.get_material_id().map(|id| id as i32).unwrap_or(-1);
                            if let Some(name) = mat.get_name() {
                                mn.entry(mid).or_insert_with(|| name.to_string());
                            }
                        }
                    }
                    // Mesh has no CSG surfaces -- no surface_table.
                    (Some(json), Some("mesh"), cn, mn, None)
                }
                #[cfg(not(feature = "mesh"))]
                {
                    (
                        None,
                        None,
                        std::collections::HashMap::new(),
                        std::collections::HashMap::new(),
                        None,
                    )
                }
            } else {
                (
                    None,
                    None,
                    std::collections::HashMap::new(),
                    std::collections::HashMap::new(),
                    None,
                )
            }
        };

        // Build title
        let fixed_label = match basis {
            "xy" => "z",
            "xz" => "y",
            "yz" => "x",
            _ => "?",
        };
        let slice_pos = slice_coord.unwrap_or((ll[fixed_axis] + ur[fixed_axis]) / 2.0);
        let auto_title = format!(
            "Tally {} ({} plane at {} = {:.4} {})",
            display_value,
            basis.to_uppercase(),
            fixed_label,
            slice_pos * length_scale,
            axis_units
        );
        let title = title.unwrap_or(&auto_title).to_string();

        let units = self.inner.derive_units();
        let score_unit = units
            .get(score_index)
            .cloned()
            .unwrap_or_else(|| "per source-particle".to_string());
        let auto_cb_title = format!(
            "{} [{}]",
            self.inner
                .name
                .clone()
                .unwrap_or_else(|| "Tally".to_string()),
            score_unit
        );
        let colorbar_auto = colorbar_title.is_none();
        let colorbar_title = colorbar_title.unwrap_or(&auto_cb_title).to_string();

        let mesh_meta = MeshMeta {
            lower_left: ll,
            upper_right: ur,
            shape: dim,
            width,
        };

        // Precompute outline grid for the initial slice (instant first render)
        let presampled_outline = if outline.is_some() {
            use crate::id_map_helper::{cell_to_ids, generate_presampled_grid, IdMapParams};
            let csg_geom: Option<pyo3::PyRef<'_, PyGeometry>> =
                geometry.and_then(|g| g.extract().ok());
            if let Some(ref g) = csg_geom {
                let op = resolution.unwrap_or(400000);
                let (h_idx, v_idx, _, _, _, _) = crate::id_map_helper::basis_axes(basis).unwrap();
                let mesh_w_h = ur[h_idx] - ll[h_idx];
                let mesh_w_v = ur[v_idx] - ll[v_idx];
                let aspect = mesh_w_h / mesh_w_v;
                let pv = (((op as f64) / aspect).sqrt().round() as usize).max(1);
                let ph = (((op as f64) / (pv as f64)).round() as usize).max(1);
                let center_h = (ll[h_idx] + ur[h_idx]) / 2.0;
                let center_v = (ll[v_idx] + ur[v_idx]) / 2.0;
                let fixed_coord =
                    ll[fixed_axis] + width[fixed_axis] * (initial_slice_index as f64 + 0.5);
                let origin = match basis {
                    "xy" => (center_h, center_v, fixed_coord),
                    "xz" => (center_h, fixed_coord, center_v),
                    _ => (fixed_coord, center_h, center_v),
                };
                let params = IdMapParams {
                    origin,
                    width: (mesh_w_h, mesh_w_v),
                    pixels: (ph, pv),
                    basis: basis.to_string(),
                };
                let geom = &g.inner;
                Some(generate_presampled_grid(&params, |point| {
                    geom.find_cell(point)
                        .map(|c| cell_to_ids(c, &geom.materials))
                        .unwrap_or((-1, -1))
                }))
            } else {
                None // Mesh geometry -- WASM handles it
            }
        } else {
            None
        };

        let tally_params = InteractiveTallyParams {
            initial_basis: basis.to_string(),
            initial_slice_index,
            colorscale: colorscale.to_string(),
            log_scale,
            outline: outline.map(|s| s.to_string()),
            outline_color: contour.colors.clone(),
            outline_thickness: contour.linewidths,
            axis_units: axis_units.to_string(),
            outline_pixels: resolution.unwrap_or(400000),
            title,
            colorbar_title,
            colorbar_auto,
            scaling_factor,
            font_size,
            show_colorbar,
            display_value: display_value.clone(),
        };

        let mesh_engine = if geometry_kind == Some("mesh") {
            crate::ui::mesh_engine(py)?
        } else {
            None
        };
        let html = build_interactive_tally_html(
            geometry_json.as_deref(),
            geometry_kind,
            mesh_engine.as_ref(),
            &mesh_meta,
            &embedded_slices,
            &extra_values,
            &tally_params,
            &cell_names,
            &material_names,
            presampled_outline.as_ref(),
            surface_table.as_deref(),
        );

        Ok(PyInteractiveTallyPlot::new(html))
    }

    #[gen_stub(skip)]
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<yani_python::pickle::Reduced<'py>> {
        let state = yani_python::pickle::to_state(&*slf.borrow().inner)?;
        yani_python::pickle::reduce(slf.as_any(), "_from_state", &state)
    }

    #[gen_stub(skip)]
    #[staticmethod]
    fn _from_state(state: &[u8]) -> PyResult<Self> {
        Ok(PyTally {
            inner: Arc::new(yani_python::pickle::from_state(state)?),
        })
    }

    fn __repr__(&self) -> String {
        // Format scores as Python list: integers for unnamed MT, strings for named scores
        let scores_str = self
            .inner
            .scores
            .iter()
            .map(|score| match score {
                Score::ReactionRate(r) if r.display_name.is_none() => r.mt.as_i32().to_string(),
                _ => format!("\"{}\"", score.name()),
            })
            .collect::<Vec<_>>()
            .join(", ");

        let units = self.inner.derive_units();
        let units_str = units
            .iter()
            .map(|u| format!("\"{}\"", u))
            .collect::<Vec<_>>()
            .join(", ");

        let name_str = match &self.inner.name {
            Some(n) => format!("\"{}\"", n),
            None => "None".to_string(),
        };
        let id_str = match self.inner.tally_id {
            Some(id) => id.to_string(),
            None => "None".to_string(),
        };

        format!(
            "Tally(scores=[{}], name={}, id={}, units=[{}])",
            scores_str, name_str, id_str, units_str
        )
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }
}

impl From<Tally> for PyTally {
    fn from(tally: Tally) -> Self {
        PyTally {
            inner: Arc::new(tally),
        }
    }
}

pub fn register_tally_classes(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTally>()?;
    Ok(())
}

/// The filter an unstructured `mesh=` makes: an `UnstructuredMesh` or a
/// `MeshGeometry`'s own tets, whole or one region of it.
#[cfg(feature = "mesh")]
fn unstructured_mesh_filter(
    mesh: &Bound<'_, PyAny>,
) -> PyResult<yamc_tallies::UnstructuredMeshFilter> {
    use crate::geometry::{PyMeshGeometry, PyUnstructuredMesh};
    use yamc_tallies::UnstructuredMeshFilter;

    let whole = |m: PyUnstructuredMesh| {
        UnstructuredMeshFilter::over_volumes(Arc::clone(&m.mesh), m.all_regions())
    };
    if let Ok(m) = mesh.cast::<PyUnstructuredMesh>() {
        return Ok(whole(m.get().clone()));
    }
    if let Ok(geometry) = mesh.cast::<PyMeshGeometry>() {
        return geometry.borrow().tally_mesh().map(whole);
    }
    let (mesh, region) = mesh
        .extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()
        .map_err(|_| {
            PyTypeError::new_err(
                "mesh must be a RegularRectangularMesh, a RegularCylindricalMesh, \
                 a MeshGeometry, an UnstructuredMesh, or (MeshGeometry or \
                 UnstructuredMesh, region name)",
            )
        })?;
    if let Ok(m) = mesh.cast::<PyUnstructuredMesh>() {
        let m = m.get();
        let region = m.region_id(&region.extract::<String>()?)?;
        return Ok(UnstructuredMeshFilter::new(Arc::clone(&m.mesh), region));
    }
    let geometry = mesh.cast::<PyMeshGeometry>().map_err(|_| {
        PyTypeError::new_err("mesh[0] must be a MeshGeometry or an UnstructuredMesh")
    })?;
    let mesh = Arc::clone(&geometry.borrow().inner.mesh);
    let volume = if let Ok(id) = region.extract::<u32>() {
        id
    } else if let Ok(name) = region.extract::<String>() {
        resolve_volume_name(&mesh, &name)?
    } else {
        return Err(PyTypeError::new_err(
            "mesh[1] must be an int (volume ID) or str (volume name)",
        ));
    };
    UnstructuredMeshFilter::on_volume(mesh, volume).map_err(PyValueError::new_err)
}

#[cfg(feature = "mesh")]
fn resolve_volume_name(mesh: &yamt::MeshGeometry, name: &str) -> PyResult<u32> {
    for vol_id in 0..mesh.topology.num_volumes {
        if mesh.material_name(vol_id) == Some(name) {
            return Ok(vol_id);
        }
    }
    // Build list of known names for the error message
    let known: Vec<String> = (0..mesh.topology.num_volumes)
        .filter_map(|v| mesh.material_name(v).map(|n| format!("\"{n}\"")))
        .collect();
    Err(PyValueError::new_err(format!(
        "No volume with material name \"{name}\". Known names: [{}]",
        known.join(", ")
    )))
}
