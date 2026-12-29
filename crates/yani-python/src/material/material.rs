use crate::stub::{gen_stub_pyclass, gen_stub_pymethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use std::collections::HashMap;
use yamc_materials::material::{CompositionEntry, CompositionRange, Material};
use yamc_nuclide::config::ChainUse;
use yani_transmute::intake_dose::Intake;

/// `s_alpha_beta` as given from Python: one name, a list of names, or a dict
/// of name to bound fraction.
fn s_alpha_beta_tables(value: &Bound<'_, PyAny>) -> PyResult<Vec<(String, f64)>> {
    if let Ok(name) = value.extract::<String>() {
        return Ok(vec![(name, 1.0)]);
    }
    if let Ok(dict) = value.cast::<pyo3::types::PyDict>() {
        return dict
            .iter()
            .map(|(k, v)| Ok((k.extract::<String>()?, v.extract::<f64>()?)))
            .collect();
    }
    if let Ok(names) = value.extract::<Vec<String>>() {
        return Ok(names.into_iter().map(|n| (n, 1.0)).collect());
    }
    Err(PyValueError::new_err(
        "s_alpha_beta must be a table name, a list of names, or a dict of name to bound fraction",
    ))
}

/// A homogeneous mixture of nuclides at a fixed density and temperature.
///
/// A Material is built from a composition dictionary whose keys may be
/// nuclide names (``"Fe56"``), element symbols (``"Fe"``), chemical formulas
/// (``"H2O"``), or :class:`Nuclide` objects, and whose values are atom or
/// weight fractions (or :func:`enriched` specifications). Density is always a
/// float; ``density_units`` sets its meaning (``g/cm3`` by default, or
/// ``atom/barn-cm`` for a total atom density). For absolute per-nuclide atom
/// densities use :meth:`Material.from_atom_densities`.
///
/// Every Material has an ``id`` from construction: the one passed to the
/// constructor, or else a fresh one that no earlier material in the process
/// was given, so a ``yamc.Tally`` can filter on it before any geometry exists.
/// Materials may also carry a name, volume (cm³), temperature (K), and a
/// ``transmutable`` flag that marks them for depletion by
/// ``Model.simulate_transmutation`` (not needed for ``Material.transmute()``).
///
/// Examples:
///     >>> import yamc
///     >>> water = yamc.Material(composition={"H2O": 1.0}, density=1.0)
///     >>> iron = yamc.Material(
///     ...     composition={"Fe54": 0.0585, "Fe56": 0.9175,
///     ...                  "Fe57": 0.0212, "Fe58": 0.0028},
///     ...     density=7.874, name="iron")
#[gen_stub_pyclass]
#[pyclass(name = "Material", from_py_object)]
#[derive(Clone)]
pub struct PyMaterial {
    pub internal: Material,
}

/// Process a single composition entry, classifying the key as element/nuclide/formula.
/// Returns a map of nuclides to add to the composition.
fn expand_composition_entry(
    key: &str,
    fraction: f64,
    fraction_type: &str,
    enrichment: Option<(f64, &str, &str)>, // (percent, target, enrich_type)
) -> PyResult<HashMap<String, f64>> {
    use yamc_nuclide::composition;

    // A second capital starts another element even without subscripts (SiC, CO).
    if key.chars().all(char::is_alphabetic) && key.chars().skip(1).all(char::is_lowercase) {
        match enrichment {
            Some((percent, target, etype)) => composition::expand_element_enriched(
                key,
                fraction,
                percent,
                target,
                etype,
                fraction_type,
            )
            .map_err(PyValueError::new_err),
            None => composition::expand_element(key, fraction, fraction_type)
                .map_err(PyValueError::new_err),
        }
    } else if endf::zam(key.strip_suffix('m').unwrap_or(key)).is_ok()
        || composition::misspelled_isomer(key).is_some()
    {
        // Diagnose a malformed isomer (Tc99m, Tc99m1) as one, not as a
        // chemical formula.
        composition::validate_nuclide_name(key).map_err(PyValueError::new_err)?;
        // No measured or extrapolated mass: no such nuclide (Fe999).
        composition::atomic_mass(key).map_err(PyValueError::new_err)?;
        if enrichment.is_some() {
            return Err(PyValueError::new_err(format!(
                "enrichment is not supported for nuclide '{key}' -- enrich the parent element instead"
            )));
        }
        Ok(HashMap::from([(key.to_string(), fraction)]))
    } else {
        // Formula (e.g. H2O, Li4SiO4) -- expand_formula normalizes to sum=1.0,
        // so we scale the resulting nuclides by `fraction` afterwards.
        let nuclides = match enrichment {
            Some((percent, target, etype)) => composition::expand_formula(
                key,
                fraction_type,
                Some(percent),
                Some(target),
                Some(etype),
            )
            .map_err(PyValueError::new_err)?,
            None => composition::expand_formula(key, fraction_type, None, None, None)
                .map_err(PyValueError::new_err)?,
        };
        // Scale by the user's fraction
        Ok(nuclides
            .into_iter()
            .map(|(nuc, frac)| (nuc, frac * fraction))
            .collect())
    }
}

/// Nuclides a printed material lists before "... and N more".
const SHOWN_NUCLIDES: usize = 20;

impl PyMaterial {
    /// The largest fractions first, as many as are printed, and how many
    /// are left out.
    fn largest_fractions(&self) -> (Vec<(&str, f64)>, usize) {
        let mut all: Vec<(&str, f64)> = self
            .internal
            .nuclides
            .iter()
            .map(|(n, f)| (n.as_str(), *f))
            .collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        let left_out = all.len().saturating_sub(SHOWN_NUCLIDES);
        all.truncate(SHOWN_NUCLIDES);
        (all, left_out)
    }
    /// The material's id. Every constructor assigns one and copies keep it, so
    /// this fails only for a material that reached Python some other way.
    pub fn material_id(&self) -> PyResult<u32> {
        self.internal
            .get_material_id()
            .ok_or_else(|| PyValueError::new_err("material has no id"))
    }

    /// Load the neutron cross sections a neutron query needs, or say why
    /// there are none.
    ///
    /// The core loads on demand too, but where a query cannot return an error
    /// it panics, which reaches Python as a ``PanicException`` that ``except
    /// Exception`` does not catch. Loading here first turns a missing
    /// library into a ``ValueError`` naming how to configure one.
    fn load_neutron_data(&mut self) -> PyResult<()> {
        Python::attach(|py| {
            crate::warnings::warned(py, || {
                self.internal
                    .ensure_nuclides_loaded()
                    .map_err(|e| PyValueError::new_err(e.to_string()))
            })
        })
    }

    /// The body of ``ingestion_dose`` and ``inhalation_dose``.
    fn intake_dose(
        &self,
        py: Python<'_>,
        intake: Intake,
        by_nuclide: bool,
        units: &str,
    ) -> PyResult<Py<PyAny>> {
        let quantity = format!("{}_dose", intake.as_str());
        let scale = self
            .internal
            .unit_scale("Sv", units, &quantity)
            .map_err(PyValueError::new_err)?;
        let atom_densities = self
            .internal
            .get_atoms_per_barn_cm()
            .map_err(PyValueError::new_err)?;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        crate::intake_dose::warn_uncovered(py, [&atom_densities], &chain, intake)?;
        let doses =
            yani_transmute::intake_dose::intake_dose(&atom_densities, scale, &chain, intake)
                .by_nuclide;
        if by_nuclide {
            Ok(doses.into_pyobject(py)?.into_any().unbind())
        } else {
            let total = yani_decay::total(&doses);
            Ok(total.into_pyobject(py)?.into_any().unbind())
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyMaterial {
    /// Get the name of the material
    #[getter]
    fn name(&self) -> Option<String> {
        self.internal.name.as_deref().map(|s| s.to_string())
    }

    /// Set the name of the material
    #[setter]
    fn set_name(&mut self, name: Option<String>) {
        self.internal.name = name;
    }

    /// The thermal scattering tables this material uses, as a dict of table
    /// name to the fraction of its nuclides that is bound.
    #[getter]
    fn s_alpha_beta(&self) -> HashMap<String, f64> {
        self.internal.s_alpha_beta().iter().cloned().collect()
    }

    /// Set the thermal scattering tables: a table name, a list of names, or a
    /// dict of name to bound fraction. Read the nuclear data again to load
    /// them.
    #[setter(s_alpha_beta)]
    fn set_s_alpha_beta(
        &mut self,
        #[gen_stub(override_type(type_repr = "str | list[str] | dict[str, float]"))] tables: &Bound<
            '_,
            PyAny,
        >,
    ) -> PyResult<()> {
        self.internal
            .set_s_alpha_beta(s_alpha_beta_tables(tables)?)
            .map_err(PyValueError::new_err)
    }

    /// The nuclides each loaded thermal scattering table applies to, as a dict
    /// of table name to nuclide names. Empty until the nuclear data is read.
    #[getter]
    fn thermal_bindings(&self) -> HashMap<String, Vec<String>> {
        self.internal
            .thermal
            .iter()
            .map(|t| (t.table.name.clone(), t.nuclides.clone()))
            .collect()
    }

    /// The material's ID.
    ///
    /// Assigned when the material is built: the ``id`` given to the
    /// constructor, or else a fresh one that no earlier material in the
    /// process was given. Copies keep it, as do the materials a transmutation
    /// result returns, which keep their original's. Setting it replaces it,
    /// but a tally keeps the IDs it was built with. Two different Material
    /// objects with one ID are refused where they meet, in a ``yamc.Geometry``
    /// (its cells and their bodies) or a ``yamc.MeshGeometry``, and a
    /// ``yamc.Tally`` refuses one ID listed twice.
    #[getter]
    fn id(&self) -> PyResult<u32> {
        self.material_id()
    }

    /// Set the material ID
    #[setter(id)]
    fn set_id(&mut self, id: u32) {
        self.internal.set_material_id(id);
    }

    /// Whether this material is marked for depletion by ``Model.simulate_transmutation``.
    ///
    /// Only the coupled model driver reads this: in a geometry of many materials
    /// it selects which ones to deplete. ``Material.transmute()`` ignores it, so
    /// you do not need to set it for a standalone transmutation.
    #[getter]
    fn transmutable(&self) -> bool {
        self.internal.transmutable
    }

    /// Mark this material for depletion by ``Model.simulate_transmutation``.
    ///
    /// Not needed for ``Material.transmute()``.
    #[setter]
    fn set_transmutable(&mut self, transmutable: bool) {
        self.internal.transmutable = transmutable;
    }

    #[cfg(feature = "transport")]
    /// Sample a distance to the next neutron collision.
    ///
    /// Uses the macroscopic total cross section (calculating it first if missing)
    /// and an exponential distribution to sample a path length. A deterministic
    /// RNG seed can be supplied for reproducibility.
    ///
    /// Args:
    ///     energy (float): Neutron energy in eV.
    ///     seed (Optional[int]): RNG seed; if omitted a fixed internal seed is used.
    ///
    /// Returns:
    ///     Optional[float]: Sampled distance in cm, or None if total XS unavailable.
    #[pyo3(signature = (energy, seed=None))]
    fn sample_distance_to_collision_neutron(
        &mut self,
        energy: f64,
        seed: Option<u64>,
    ) -> PyResult<Option<f64>> {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        self.load_neutron_data()?;
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::seed_from_u64(12345),
        };
        self.internal.calculate_macroscopic_xs(&vec![1], false);
        Ok(self
            .internal
            .sample_distance_to_collision_neutron(energy, &mut rng))
    }

    #[cfg(feature = "transport")]
    /// Sample a distance to the next photon collision.
    ///
    /// Drawn from an exponential distribution whose mean is
    /// ``mean_free_path_photon(energy)``. Loads the photon data if it is not
    /// loaded yet; neutron data is not needed.
    ///
    /// Args:
    ///     energy (float): Photon energy in eV.
    ///     seed (Optional[int]): RNG seed; if omitted a fixed internal seed is used.
    ///
    /// Returns:
    ///     float: Sampled distance in cm.
    ///
    /// Raises:
    ///     ValueError: As for ``mean_free_path_photon``.
    #[pyo3(signature = (energy, seed=None))]
    fn sample_distance_to_collision_photon(
        &mut self,
        py: Python<'_>,
        energy: f64,
        seed: Option<u64>,
    ) -> PyResult<f64> {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        let mut rng = StdRng::seed_from_u64(seed.unwrap_or(12345));
        crate::warnings::warned(py, || {
            self.internal
                .sample_distance_to_collision_photon(energy, &mut rng)
                .map_err(PyValueError::new_err)
        })
    }

    /// Create a new material with a declarative composition and density.
    ///
    /// Args:
    ///     composition (dict[str | Nuclide, float | Enriched | Range]): Material composition.
    ///         Keys are element symbols ("Fe"), nuclide names ("Fe56"),
    ///         chemical formulas ("H2O"), or ``yamc.Nuclide`` objects.
    ///         Values are fractions (float), enriched() objects, or a
    ///         ``Range`` where only the limits of a fraction are known.
    ///     density (float): Density value, interpreted per ``density_units``. For
    ///         ``density_units="atom/barn-cm"`` it is the total atom density and the
    ///         composition values are relative atom fractions.
    ///     density_units (str): Density units: "g/cm3", "g/cc", "kg/m3", or
    ///         "atom/barn-cm" (total atom density; requires fraction_type="atom").
    ///     name (Optional[str]): Name for the material.
    ///     id (Optional[int]): ID for the material. Defaults to a fresh one,
    ///         which no earlier material was given.
    ///     fraction_type (str): "atom" for atom fractions or "mass" for mass fractions.
    ///     transmutable (bool): Mark this material for depletion by
    ///         ``Model.simulate_transmutation``. Not needed for
    ///         ``Material.transmute()``, which depletes whatever it is called on.
    ///     volume (Optional[float]): Material volume in cm³.
    ///     temperature (Optional[float]): Temperature in Kelvin. If omitted,
    ///         294 K is used, or the only temperature the nuclear data carries
    ///         when it carries just one.
    ///     s_alpha_beta (str | list[str] | dict[str, float] | None): Thermal
    ///         scattering tables for bound nuclides, by name, such as
    ///         ``"c_H_in_H2O"`` or ``["c_Li_in_FLiBe", "c_Be_in_FLiBe",
    ///         "c_F_in_FLiBe"]``. A dict gives the fraction of each table's
    ///         nuclides that is bound (``{"c_H_in_ZrH": 0.6}``); otherwise all
    ///         of them are. Which nuclides a table applies to is the table's
    ///         own data. The tables come from the library the cross sections
    ///         are read from, at the material's temperature (the table it sits
    ///         on, or the two it falls between); a library without thermal
    ///         tables, or a temperature outside a table's range, is refused.
    ///
    /// Returns:
    ///     Material: A new material.
    #[new]
    #[pyo3(
        signature = (composition, density, *, density_units="g/cm3".to_string(), name=None, id=None, fraction_type="atom".to_string(), transmutable=false, volume=None, temperature=None, s_alpha_beta=None),
        text_signature = "(composition, density, *, density_units='g/cm3', name=None, id=None, fraction_type='atom', transmutable=False, volume=None, temperature=None, s_alpha_beta=None)"
    )]
    fn new(
        // `Enriched` is a pyclass in this crate, so it needs no package
        // qualifier and no cross-package import: naming one wheel here made the
        // other wheel's stub depend on a package it does not install.
        #[gen_stub(override_type(type_repr = "dict[str | Nuclide, float | Enriched | Range]"))]
        composition: &Bound<'_, pyo3::types::PyDict>,
        density: f64,
        density_units: String,
        name: Option<String>,
        id: Option<u32>,
        fraction_type: String,
        transmutable: bool,
        volume: Option<f64>,
        temperature: Option<f64>,
        #[gen_stub(override_type(type_repr = "str | list[str] | dict[str, float] | None"))]
        s_alpha_beta: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if composition.is_empty() {
            return Err(PyValueError::new_err(
                "Relative fractions must have a positive sum; for an empty tank use Material.from_atom_densities({})",
            ));
        }
        // Build nuclides map from composition dict using composition module.
        // Also track nuclide insertion order: each user-input key contributes
        // its expanded nuclides (sorted alphabetically within the key) to a
        // Vec, in the order the user listed the keys. Nuclides already seen
        // earlier are skipped to keep names unique.
        let mut nuclides: HashMap<String, f64> = HashMap::new();
        let mut input_order: Vec<String> = Vec::new();
        let mut entries: Vec<CompositionEntry> = Vec::new();

        for (key_obj, value_obj) in composition.iter() {
            let key: String = if let Ok(s) = key_obj.extract::<String>() {
                s
            } else if let Ok(nuc) = key_obj.extract::<pyo3::PyRef<'_, crate::material::PyNuclide>>()
            {
                nuc.name.clone().ok_or_else(|| {
                    PyValueError::new_err("Nuclide used as composition key has no name set")
                })?
            } else {
                return Err(PyValueError::new_err(
                    "composition keys must be str (nuclide/element/formula) or Nuclide",
                ));
            };

            // A plain fraction, a Range or an Enriched. The latter two are not
            // read by `getattr`, which would accept any object carrying their
            // attributes and report a missing one as an AttributeError from
            // inside the constructor.
            let mut range = None;
            let (fraction, entry_nuclides) = if let Ok(frac_val) = value_obj.extract::<f64>() {
                (
                    frac_val,
                    expand_composition_entry(&key, frac_val, &fraction_type, None)?,
                )
            } else if let Ok(super::PyRange { limits }) = value_obj.extract() {
                range = Some(limits);
                let middle = 0.5 * (limits.0 + limits.1);
                (
                    middle,
                    expand_composition_entry(&key, middle, &fraction_type, None)?,
                )
            } else {
                let spec = value_obj.extract::<super::PyEnriched>().map_err(|_| {
                    PyValueError::new_err(format!(
                        "composition value for '{key}' must be a float, a Range or an enriched() object, got {}",
                        value_obj.get_type().name().map(|n| n.to_string())
                            .unwrap_or_else(|_| "an unknown type".to_string())
                    ))
                })?;
                let (frac_val, percent, target, etype) = spec.as_entry();

                (
                    frac_val,
                    expand_composition_entry(
                        &key,
                        frac_val,
                        &fraction_type,
                        Some((percent, target, etype)),
                    )?,
                )
            };

            // Append this entry's nuclides (sorted alphabetically) to the
            // input-order vec, skipping any already-seen names.
            let mut entry_keys: Vec<&String> = entry_nuclides.keys().collect();
            entry_keys.sort();
            for n in entry_keys {
                if !input_order.contains(n) {
                    input_order.push(n.clone());
                }
            }

            yamc_nuclide::composition::merge_nuclides(&mut nuclides, &entry_nuclides);
            entries.push(CompositionEntry {
                key,
                fraction,
                range,
                nuclides: entry_nuclides,
            });
        }

        // `density` is always a numeric value; its meaning is set by `density_units`.
        // (Absolute per-nuclide atom densities go through
        // Material.from_atom_densities instead.)
        let mut internal = Material::new(nuclides, &fraction_type, &density_units, Some(density))
            .map_err(PyValueError::new_err)?;
        internal.nuclide_input_order = Some(input_order);
        internal
            .set_composition_ranges(CompositionRange::of(&entries).map_err(PyValueError::new_err)?);

        // Set optional fields
        if let Some(n) = name {
            internal.name = Some(n);
        }
        internal.transmutable = transmutable;
        if let Some(v) = volume {
            internal.volume(Some(v)).map_err(PyValueError::new_err)?;
        }
        if let Some(t) = temperature {
            internal
                .set_temperature_k(t)
                .map_err(PyValueError::new_err)?;
        }
        if let Some(tables) = s_alpha_beta {
            internal
                .set_s_alpha_beta(s_alpha_beta_tables(tables)?)
                .map_err(PyValueError::new_err)?;
        }
        // Last, so a material that fails validation takes no id.
        internal
            .assign_material_id(id)
            .map_err(PyValueError::new_err)?;

        Ok(PyMaterial { internal })
    }

    /// Build a material directly from absolute per-nuclide atom densities.
    ///
    /// Stores the given atoms/barn-cm values verbatim (no normalize-then-recombine
    /// round-trip), so callers that already hold raw number densities -- e.g. the
    /// transmutation stepper -- keep full precision. ``density`` then reports the
    /// sum of the values.
    ///
    /// An empty dict is a material holding nothing yet: a ``Processing``
    /// destination such as a tank that only receives what is extracted, with
    /// a volume and no made-up composition.
    ///
    /// Args:
    ///     atom_densities (dict[str, float]): nuclide name -> atoms/barn-cm.
    ///     name (Optional[str]): Name for the material.
    ///     id (Optional[int]): ID for the material. Defaults to a fresh one,
    ///         which no earlier material was given.
    ///     transmutable (bool): Mark this material for depletion by
    ///         ``Model.simulate_transmutation``. Not needed for
    ///         ``Material.transmute()``, which depletes whatever it is called on.
    ///     volume (Optional[float]): Material volume in cm³.
    ///     temperature (Optional[float]): Temperature in Kelvin. If omitted,
    ///         294 K is used, or the only temperature the nuclear data carries
    ///         when it carries just one.
    ///
    /// Returns:
    ///     Material: A material whose composition is absolute atom densities.
    #[staticmethod]
    #[pyo3(
        signature = (atom_densities, *, name=None, id=None, transmutable=false, volume=None, temperature=None),
        text_signature = "(atom_densities, *, name=None, id=None, transmutable=False, volume=None, temperature=None)"
    )]
    fn from_atom_densities(
        atom_densities: &Bound<'_, pyo3::types::PyDict>,
        name: Option<String>,
        id: Option<u32>,
        transmutable: bool,
        volume: Option<f64>,
        temperature: Option<f64>,
    ) -> PyResult<Self> {
        let mut densities: HashMap<String, f64> = HashMap::new();
        let mut input_order: Vec<String> = Vec::new();
        for (key_obj, value_obj) in atom_densities.iter() {
            let nuclide: String = key_obj.extract().map_err(|_| {
                PyValueError::new_err("from_atom_densities keys must be nuclide-name strings")
            })?;
            let value: f64 = value_obj.extract().map_err(|_| {
                PyValueError::new_err(format!("atom density for '{nuclide}' must be a float"))
            })?;
            if !input_order.contains(&nuclide) {
                input_order.push(nuclide.clone());
            }
            densities.insert(nuclide, value);
        }
        // "sum" mode stores composition values as absolute atom densities.
        let mut internal =
            Material::new(densities, "atom", "sum", None).map_err(PyValueError::new_err)?;
        internal.nuclide_input_order = Some(input_order);
        if let Some(n) = name {
            internal.name = Some(n);
        }
        internal.transmutable = transmutable;
        if let Some(v) = volume {
            internal.volume(Some(v)).map_err(PyValueError::new_err)?;
        }
        if let Some(t) = temperature {
            internal
                .set_temperature_k(t)
                .map_err(PyValueError::new_err)?;
        }
        internal
            .assign_material_id(id)
            .map_err(PyValueError::new_err)?;
        Ok(PyMaterial { internal })
    }

    /// Get the percent type ("atom" or "mass") for this material's nuclide fractions.
    #[getter]
    fn fraction_type(&self) -> String {
        self.internal.fraction_type.as_str().to_string()
    }

    /// Get the material nuclides as a tuple of (name, fraction) pairs.
    ///
    /// When the Material was constructed via the Python API, the order matches
    /// the user's composition dict (with each input key's expanded nuclides
    /// sorted alphabetically). Nuclides added later (e.g. by transmutation) appear
    /// alphabetically at the end. When no input order is tracked, all nuclides
    /// are alphabetical.
    #[getter]
    fn nuclides(&self) -> Vec<(String, f64)> {
        if let Some(order) = &self.internal.nuclide_input_order {
            let mut out: Vec<(String, f64)> = Vec::with_capacity(self.internal.nuclides.len());
            // First, listed nuclides in user-input order
            for n in order {
                if let Some(v) = self.internal.nuclides.get(n) {
                    out.push((n.clone(), *v));
                }
            }
            // Then any nuclides not in input_order (e.g. from transmutation), alphabetical
            let mut extras: Vec<(String, f64)> = self
                .internal
                .nuclides
                .iter()
                .filter(|(k, _)| !order.contains(k))
                .map(|(k, v)| (k.clone(), *v))
                .collect();
            extras.sort_by(|a, b| a.0.cmp(&b.0));
            out.extend(extras);
            return out;
        }

        // No input order tracked: alphabetical
        let mut nuclide_vec: Vec<(String, f64)> = self
            .internal
            .nuclides
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        nuclide_vec.sort_by(|a, b| a.0.cmp(&b.0));

        nuclide_vec
    }

    /// Material volume in cm^3, if set.
    #[getter]
    fn volume(&self) -> Option<f64> {
        self.internal.volume
    }

    /// Set the material volume (cm^3), or clear it with None.
    #[setter]
    fn set_volume(&mut self, value: Option<f64>) -> PyResult<()> {
        match value {
            Some(_) => {
                self.internal.volume(value).map_err(PyValueError::new_err)?;
            }
            None => self.internal.volume = None,
        }
        Ok(())
    }

    /// Return a list of nuclide names currently present in the material.
    #[pyo3(text_signature = "(self)")]
    fn get_nuclide_names(&self) -> Vec<String> {
        self.internal.get_nuclides()
    }

    /// String representation of the Material
    fn __str__(&self) -> String {
        use crate::html_repr::num;
        let m = &self.internal;
        let mut out = "Material:\n".to_string();
        if let Some(name) = &m.name {
            out.push_str(&format!("  Name: {name}\n"));
        }
        if let Some(id) = m.get_material_id() {
            out.push_str(&format!("  ID: {id}\n"));
        }
        out.push_str(&match self.density() {
            Ok(d) => format!("  Density: {} {}\n", num(d), self.density_units()),
            Err(_) => "  Density: not set\n".to_string(),
        });
        if let Some(kelvin) = self.temperature() {
            out.push_str(&format!("  Temperature: {kelvin} K\n"));
        }
        out.push_str(&match m.volume {
            Some(v) => format!("  Volume: {} cm³\n", num(v)),
            None => "  Volume: not set\n".to_string(),
        });
        out.push_str("  Composition:\n");
        let (shown, left_out) = self.largest_fractions();
        for (nuclide, fraction) in shown {
            out.push_str(&format!("    {nuclide}: {}\n", num(fraction)));
        }
        if left_out > 0 {
            out.push_str(&format!("    ... and {left_out} more\n"));
        }
        for r in m.composition_ranges() {
            out.push_str(&format!(
                "  Range: {} {} to {}, balanced by {}\n",
                r.key,
                num(r.low),
                num(r.high),
                r.balance
            ));
        }
        out
    }

    #[gen_stub(skip)]
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<crate::pickle::Reduced<'py>> {
        let state = crate::pickle::to_state(&slf.borrow().internal)?;
        crate::pickle::reduce(slf.as_any(), "_from_state", &state)
    }

    #[gen_stub(skip)]
    #[staticmethod]
    fn _from_state(state: &[u8]) -> PyResult<Self> {
        Ok(PyMaterial {
            internal: crate::pickle::from_state(state)?,
        })
    }

    #[gen_stub(skip)]
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Unlike a pickle, keeps the nuclear data already read.
    #[gen_stub(skip)]
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Return the same string as __str__
    fn __repr__(&self) -> String {
        self.__str__()
    }

    /// Rich Jupyter display: material metadata (id, density, temperature,
    /// volume) beside the per-nuclide composition table.
    fn _repr_html_(&self) -> String {
        use crate::html_repr::{card, esc, kv, num, table};
        let name = self
            .internal
            .name
            .clone()
            .unwrap_or_else(|| "Material".to_string());

        let mut meta: Vec<(&str, String)> = Vec::new();
        if let Some(id) = self.internal.get_material_id() {
            meta.push(("id", format!("{id}")));
        }
        match self.density() {
            Ok(d) => meta.push((
                "density",
                format!("{} {}", num(d), esc(&self.density_units())),
            )),
            Err(_) => meta.push((
                "density",
                "<em style=\"color:#656d76;\">not set</em>".to_string(),
            )),
        }
        let temp = self.internal.temperature().to_string();
        if !temp.is_empty() {
            meta.push(("temperature", format!("{} K", esc(&temp))));
        }
        if let Some(v) = self.internal.volume {
            meta.push(("volume", format!("{} cm³", num(v))));
        }
        for r in self.internal.composition_ranges() {
            let limits = format!("{} {} to {}", esc(&r.key), num(r.low), num(r.high));
            meta.push(("range", limits));
        }

        let mut comp_rows: Vec<Vec<String>> = Vec::new();
        let (shown, left_out) = self.largest_fractions();
        for (nuclide, fraction) in shown {
            comp_rows.push(vec![esc(nuclide), num(fraction)]);
        }
        if left_out > 0 {
            comp_rows.push(vec![format!("... and {left_out} more"), String::new()]);
        }
        let comp = if comp_rows.is_empty() {
            "<em style=\"color:#656d76;\">no composition</em>".to_string()
        } else {
            table(&["nuclide", "fraction"], &comp_rows, 1)
        };

        let body = format!(
            "<div style=\"display:flex;gap:22px;flex-wrap:wrap;align-items:flex-start;\">\
             <div>{}</div><div>{comp}</div></div>",
            kv(&meta)
        );
        card(&format!("Material: {name}"), "", &body)
    }

    /// Density value, in the material's ``density_units``. Always a float: for
    /// ``"atom/barn-cm"`` (and transmuted materials) it is the total atom
    /// density, otherwise the mass density.
    #[getter]
    fn density(&self) -> PyResult<f64> {
        match self.internal.density {
            Some(d) => Ok(d),
            // Raw per-nuclide ("sum") materials store no scalar density; report
            // the total atom density (the sum of the per-nuclide values).
            None => self
                .internal
                .total_atom_density()
                .map_err(PyValueError::new_err),
        }
    }

    /// Density units string ("g/cm3", "kg/m3", or "atom/barn-cm").
    #[getter]
    fn density_units(&self) -> String {
        match self.internal.density_units {
            // The internal raw-per-nuclide representation (from transmutation)
            // is reported with the public atom-density unit, never bare "sum".
            yamc_materials::DensityUnits::Sum => "atom/barn-cm".to_string(),
            other => other.as_str().to_string(),
        }
    }

    #[pyo3(name = "read_nuclear_data")]
    /// Bulk load nuclear data from a mapping of nuclide -> file path or a keyword string.
    ///
    /// Args:
    ///     nuclide_path_map (Optional[Dict[str,str] | str]): Mapping of nuclide names to file paths or a keyword string.
    ///     photon_data (Optional[Dict[str,str]]): Mapping of element symbols to photon Arrow data paths.
    ///
    /// Raises:
    ///     ValueError: If any file cannot be read / parsed.
    #[pyo3(signature = (nuclide_path_map=None, photon_data=None))]
    fn read_nuclear_data(
        &mut self,
        py: Python,
        nuclide_path_map: Option<&Bound<'_, pyo3::types::PyAny>>,
        photon_data: Option<HashMap<String, String>>,
    ) -> PyResult<()> {
        crate::warnings::warned(py, || {
            // Extract Python data to Rust types
            let (dict_data, keyword_data) = if let Some(obj) = nuclide_path_map {
                if obj.is_instance_of::<pyo3::types::PyDict>() {
                    let d = obj.cast::<pyo3::types::PyDict>()?;
                    let mut rust_map = HashMap::new();
                    for (k, v) in d.iter() {
                        rust_map.insert(k.extract::<String>()?, v.extract::<String>()?);
                    }
                    (Some(rust_map), None)
                } else if obj.is_instance_of::<pyo3::types::PyString>() {
                    let keyword: String = obj.extract()?;
                    (None, Some(keyword))
                } else {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "nuclide_path_map must be a dict or a str keyword",
                    ));
                }
            } else {
                (None, None)
            };

            // Call pure Rust function
            self.internal
                .load_nuclear_data_from_input(dict_data, keyword_data, photon_data)
                .map_err(|e| PyValueError::new_err(e.to_string()))
        })
    }

    #[cfg(feature = "transport")]
    /// Return raw pointer address of an internal shared Nuclide (debug only).
    ///
    /// Args:
    ///     nuclide (str): Nuclide name.
    ///
    /// Returns:
    ///     Optional[int]: Address value (process-local) or None if not present.
    fn _nuclide_ptr_addr(&self, nuclide: &str) -> Option<usize> {
        self.internal.nuclide_data.get(nuclide).map(|arc| {
            let ptr: *const yamc_nuclide::nuclide::Nuclide = std::sync::Arc::as_ptr(arc);
            ptr as usize
        })
    }

    /// Temperature in kelvin, or None when it is not set: the material then
    /// uses the only temperature its data has, else 294 K.
    #[getter]
    fn temperature(&self) -> Option<f64> {
        yamc_nuclide::temperature::label_to_kelvin(self.internal.temperature())
    }

    #[setter]
    fn set_temperature(&mut self, kelvin: f64) -> PyResult<()> {
        self.internal
            .set_temperature_k(kelvin)
            .map_err(PyValueError::new_err)
    }

    #[cfg(feature = "transport")]
    /// Return (and build if needed) the unified neutron energy grid.
    ///
    /// Returns:
    ///     List[float]: Energy grid in eV.
    #[pyo3(text_signature = "(self)")]
    fn unified_energy_grid_neutron(&mut self) -> PyResult<Vec<f64>> {
        self.load_neutron_data()?;
        Ok(self.internal.unified_energy_grid_neutron())
    }

    /// Calculate microscopic neutron cross sections on the unified energy grid.
    ///
    /// Args:
    ///     mt_filter (Optional[List[int]]): Restrict to these MT numbers.
    ///
    /// Returns:
    ///     Dict[str, Dict[int, List[float]]]: nuclide -> MT -> xs array
    #[pyo3(signature = (mt_filter=None))]
    fn calculate_microscopic_xs_neutron(
        &mut self,
        mt_filter: Option<Vec<i32>>,
    ) -> PyResult<HashMap<String, HashMap<i32, Vec<f64>>>> {
        self.load_neutron_data()?;
        Ok(self
            .internal
            .calculate_microscopic_xs_neutron(mt_filter.as_ref()))
    }

    /// Number density (atoms / barn-cm) per nuclide.
    ///
    /// Returns:
    ///     Dict[str, float]: nuclide -> atoms / b-cm
    fn get_atoms_per_barn_cm(&self) -> PyResult<HashMap<String, f64>> {
        self.internal
            .get_atoms_per_barn_cm()
            .map_err(PyValueError::new_err)
    }

    /// How much of the material, or of each nuclide, there is.
    ///
    /// Args:
    ///     by_nuclide (bool): Return a ``dict[str, float]`` by nuclide instead
    ///         of the total.
    ///     units (str): A mass (``"g"``, the default, or ``"kg"``), a count
    ///         (``"atoms"``) or an amount of substance (``"mol"``, ``"mmol"``).
    ///         Alone it is a total, which needs ``volume``. Per volume, such as
    ///         ``"g/cm3"`` or ``"atoms/cm3"``, needs nothing. Per mass, such as
    ///         ``"mol/kg"``, or ``"g/kg"`` for a mass fraction in thousandths,
    ///         needs only ``density``.
    ///
    /// Returns:
    ///     float | dict[str, float]: The amount in ``units``. Masses are
    ///     AME2020 atomic masses.
    ///
    /// Examples:
    ///     >>> results.get_material(tank.id, step).amount(units="g", by_nuclide=True)["H3"]
    ///     >>> steel.amount(units="kg")
    #[pyo3(signature = (*, by_nuclide=false, units="g"))]
    fn amount(&self, py: Python<'_>, by_nuclide: bool, units: &str) -> PyResult<Py<PyAny>> {
        let amounts = self
            .internal
            .amount_by_nuclide(units)
            .map_err(PyValueError::new_err)?;
        Ok(if by_nuclide {
            amounts.into_pyobject(py)?.into_any().unbind()
        } else {
            // Summed in name order, so the total does not depend on hashing.
            let named: std::collections::BTreeMap<_, _> = amounts.into_iter().collect();
            let total: f64 = named.values().sum();
            total.into_pyobject(py)?.into_any().unbind()
        })
    }

    /// Calculate the radioactive activity of the current material inventory.
    ///
    /// A total (the default, Bq) needs the material's ``volume`` in cm³: atom
    /// densities are converted to total atoms using
    /// ``atoms/barn-cm * 1e24 * volume``. The decay data
    /// (``transmutation_decay_data``, which has no default) provides
    /// half-lives; each nuclide's activity is ``N * ln(2) / half_life``.
    /// Stable nuclides are omitted.
    ///
    /// Args:
    ///     by_nuclide (bool): Return a ``dict[str, float]`` by nuclide instead
    ///         of the total.
    ///     units (str): The unit of the result. A total, ``"Bq"`` (the
    ///         default) or a scaled one such as ``"TBq"`` or ``"Ci"``, needs
    ///         ``volume``. Per volume, such as ``"Bq/cm3"`` or ``"GBq/m3"``,
    ///         needs nothing. Per mass, such as ``"Bq/kg"`` or ``"kBq/g"``,
    ///         needs only ``density``.
    ///
    /// Returns:
    ///     float | dict[str, float]: Activity in ``units``. The unit of a
    ///     ``by_nuclide`` dict's values is the same.
    ///
    /// Examples:
    ///     >>> activated.activity(units="Bq/kg")
    ///     >>> activated.activity(units="TBq")
    #[pyo3(signature = (*, by_nuclide=false, units="Bq"))]
    fn activity(&self, py: Python<'_>, by_nuclide: bool, units: &str) -> PyResult<Py<PyAny>> {
        let volume = self
            .internal
            .unit_scale("Bq", units, "activity")
            .map_err(PyValueError::new_err)?;
        let atom_densities = self
            .internal
            .get_atoms_per_barn_cm()
            .map_err(PyValueError::new_err)?;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;

        let activities = yani_decay::activity_by_nuclide(&atom_densities, volume, &chain);

        if by_nuclide {
            let breakdown = PyDict::new(py);
            for (nuclide, activity) in &activities {
                breakdown.set_item(nuclide, activity)?;
            }
            Ok(breakdown.into())
        } else {
            let total = yani_decay::total(&activities);
            Ok(total.into_pyobject(py)?.into_any().unbind())
        }
    }

    /// Calculate decay heat from the current material inventory.
    ///
    /// A total (the default, W) needs the material's ``volume`` in cm³: atom
    /// densities are converted to total atoms using
    /// ``atoms/barn-cm * 1e24 * volume``. The decay data
    /// (``transmutation_decay_data``, which has no default) provides
    /// half-lives and mean decay energies.
    ///
    /// Args:
    ///     by_nuclide (bool): Return a ``dict[str, float]`` by nuclide instead
    ///         of the total.
    ///     units (str): The unit of the result. A total, ``"W"`` (the
    ///         default) or a scaled one such as ``"kW"`` or ``"MeV/s"``, needs
    ///         ``volume``. Per volume, such as ``"W/cm3"`` or ``"MW/m3"``,
    ///         needs nothing. Per mass, such as ``"W/kg"`` or ``"mW/g"``,
    ///         needs only ``density``.
    ///     component (str | None): ``None`` (default) for the whole decay heat;
    ///         ``"beta"``, ``"gamma"`` or ``"alpha"`` for one recoverable-heat
    ///         component alone (the ENDF MT=457 light-particle, electromagnetic
    ///         and heavy-particle energies). The gamma heat is the part that
    ///         leaves a thin component; the beta and alpha heat stays put.
    ///         Raises if a nuclide making decay heat carries no split, rather
    ///         than understating the component by its share.
    ///
    /// Returns:
    ///     float | dict[str, float]: Decay heat in ``units``. The unit of a
    ///     ``by_nuclide`` dict's values is the same.
    #[pyo3(signature = (*, by_nuclide=false, units="W", component=None))]
    fn decay_heat(
        &self,
        py: Python<'_>,
        by_nuclide: bool,
        units: &str,
        component: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let volume = self
            .internal
            .unit_scale("W", units, "decay_heat")
            .map_err(PyValueError::new_err)?;
        let atom_densities = self
            .internal
            .get_atoms_per_barn_cm()
            .map_err(PyValueError::new_err)?;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;

        let heats = match component {
            None => yani_decay::decay_heat_by_nuclide(&atom_densities, volume, &chain),
            Some(name) => {
                let index = yani::DECAY_ENERGY_COMPONENTS
                    .iter()
                    .position(|c| *c == name)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "component must be one of {:?} or None, got {name:?}",
                            yani::DECAY_ENERGY_COMPONENTS
                        ))
                    })?;
                yani_decay::decay_heat_component_by_nuclide(&atom_densities, volume, &chain, index)
                    .map_err(|missing| {
                        PyValueError::new_err(format!(
                            "no decay-energy split for {} nuclide(s) that make decay heat \
                         ({}{}); their decay data gives none, so their {name} heat is \
                         unknown",
                            missing.len(),
                            missing
                                .iter()
                                .take(8)
                                .cloned()
                                .collect::<Vec<_>>()
                                .join(", "),
                            if missing.len() > 8 { ", ..." } else { "" },
                        ))
                    })?
            }
        };

        if by_nuclide {
            let breakdown = PyDict::new(py);
            for (nuclide, heat) in &heats {
                breakdown.set_item(nuclide, heat)?;
            }
            Ok(breakdown.into())
        } else {
            let total = yani_decay::total(&heats);
            Ok(total.into_pyobject(py)?.into_any().unbind())
        }
    }

    /// The decay photon line spectrum of the current inventory.
    ///
    /// A total (the default) needs the material's ``volume`` in cm³. Each
    /// nuclide's atom count
    /// multiplies the line intensities the transmutation chain records for it,
    /// which are per atom per second (the emission probability already times
    /// the decay constant), so the values are photons per second rather than
    /// probabilities. Lines at the same energy are summed and the result is
    /// ascending in energy. Stable nuclides, nuclides the chain does not know
    /// and non-photon sources contribute nothing.
    ///
    /// Lines only. Part of some decay spectra is a continuum, a density per eV
    /// rather than a set of lines, and ``decay_photon_continua()`` returns it.
    ///
    /// The two lists are the ``(x, p)`` pair the source distributions take, so
    /// the lines round-trip straight into a photon transport source:
    ///
    ///     >>> energies, rates = activated.decay_photon_spectrum()
    ///     >>> source = PhotonSource(energy=sources.Discrete(energies, rates))
    ///
    /// ``Discrete`` normalizes the weights, so the shape is what transport
    /// samples. ``sum(rates)`` is the line emission rate (photons/s) only,
    /// the rate that scales tallies from this source. That source leaves out
    /// every continuum, which for a continuum emitter can be most of its
    /// photons (all of them for Sm158 in ENDF/B-VIII.1); the continua emit
    /// ``sum(c.emission_rate for c in activated.decay_photon_continua())``
    /// more. No ``sources`` distribution yet holds a linear-linear continuum
    /// exactly, so a transport source cannot yet carry every continuum.
    ///
    /// Args:
    ///     units (str): The unit of the emission rates. A total, ``"1/s"``
    ///         (photons/s, the default), needs ``volume``. Per volume, such as
    ///         ``"1/(s cm3)"``, needs nothing. Per mass, such as
    ///         ``"1/(s kg)"``, needs only ``density``. Energies are always eV.
    ///
    /// Returns:
    ///     tuple[list[float], list[float]]: Line energies (eV) and their
    ///     emission rates in ``units``.
    #[pyo3(signature = (*, units="1/s"))]
    fn decay_photon_spectrum(&self, units: &str) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let volume = self
            .internal
            .unit_scale("1/s", units, "decay_photon_spectrum")
            .map_err(PyValueError::new_err)?;
        let atom_densities = self
            .internal
            .get_atoms_per_barn_cm()
            .map_err(PyValueError::new_err)?;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        let lines = yani_decay::decay_photon_lines(&atom_densities, volume, &chain);
        Ok(lines.into_iter().unzip())
    }

    /// The decay photon continua of the current inventory, one per nuclide
    /// and continuum, in nuclide-name order.
    ///
    /// The part of a decay spectrum ENDF gives as a density over energy rather
    /// than as lines, which ``decay_photon_spectrum()`` does not include. Each
    /// continuum keeps its own energy grid and interpolation law, and its
    /// rates are photons/s/eV (or per volume or per mass, following
    /// ``units``), so they are not line rates; ``emission_rate`` is the
    /// integral, in ``units`` times eV. A material whose nuclides have no
    /// continuum returns an empty list.
    ///
    /// Args:
    ///     units (str): The unit of the rates, a density per eV. A total,
    ///         ``"1/(s eV)"`` (the default), needs ``volume``. Per volume,
    ///         such as ``"1/(s eV cm3)"``, needs nothing. Per mass, such as
    ///         ``"1/(s eV kg)"``, needs only ``density``. Energies are always
    ///         eV, so the energy in ``units`` must be too.
    ///
    /// Returns:
    ///     list[PhotonContinuum]: The continua, each with its nuclide,
    ///     energies, rates, interpolation law and emission rate.
    ///
    /// Examples:
    ///     >>> for continuum in activated.decay_photon_continua():
    ///     ...     print(continuum.nuclide, continuum.emission_rate)
    #[pyo3(signature = (*, units="1/(s eV)"))]
    fn decay_photon_continua(
        &self,
        units: &str,
    ) -> PyResult<Vec<super::photon_continuum::PyPhotonContinuum>> {
        let volume = self
            .internal
            .unit_scale("1/(s eV)", units, "decay_photon_continua")
            .map_err(PyValueError::new_err)?;
        let atom_densities = self
            .internal
            .get_atoms_per_barn_cm()
            .map_err(PyValueError::new_err)?;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        Ok(
            yani_decay::decay_photon_continua(&atom_densities, volume, &chain)
                .into_iter()
                .map(Into::into)
                .collect(),
        )
    }

    /// Contact dose rate from the material's own decay photons.
    ///
    /// The dose someone receives with a hand on the material. It is a slab
    /// estimate rather than a transport result: the material is taken to be a
    /// half-space, so half the photons emitted at any depth head for the
    /// surface and the ones that arrive are the ones the material did not
    /// attenuate itself. That leaves no distance and no volume in the answer --
    /// unlike ``activity`` and ``decay_heat``, this needs no ``material.volume``
    /// and a bigger lump of the same material reads the same.
    ///
    /// Per photon line of energy ``E`` and per-atom emission rate ``S`` the
    /// estimate is ``(B(E) / 2) * (response(E) / mu_material(E)) * S * E``
    /// for the absorbed dose in air, and the same without the trailing ``E``
    /// for the effective dose. ``mu_material`` is the material's own linear
    /// attenuation coefficient, built from the NIST XCOM mass attenuation
    /// coefficients of the elements present; the response is the NIST-126
    /// mass energy-absorption coefficient of air, or the ICRP-116 photon
    /// effective-dose coefficient for anterior-posterior irradiation.
    ///
    /// ``B(E)`` is the build-up factor for the photons that scatter in the
    /// material and still reach the surface. By default it is taken per line
    /// energy and per material from a table made by photon transport of this
    /// half-space for every element from H to Pu, with a material that is not
    /// one element taking the build-up of its equivalent atomic number. Lines
    /// below 10 keV or above 20 MeV take the table's value at its end.
    ///
    /// With ``build_up`` a number it is that constant instead, the
    /// FISPACT-II estimate (UKAEA-CCFE-RE(21)02, Appendix C.7.1).
    /// The constant 2 the FISPACT-II manual suggests is 16 to 18% high for
    /// Co60 in steel. A photon continuum is integrated exactly under its
    /// evaluated interpolation law either way.
    ///
    /// Bremsstrahlung from decay electrons is not modelled, and nuclides whose
    /// radiation the chain file does not describe contribute nothing. Photon
    /// lines outside the tabulated range (1 keV to 20 MeV for the absorbed-air
    /// quantity, 10 keV to 20 MeV for the effective dose) are dropped, and a
    /// continuum is integrated over its part of that range.
    ///
    /// Args:
    ///     units (str): The dose rate, and through it the dose quantity: a
    ///         rate in Sv (``"uSv/h"``, ``"mSv/h"``) is the ICRP-116 effective
    ///         dose, and a rate in Gy (``"Gy/h"``, the default, following
    ///         FISPACT-II, or ``"uGy/h"``) the absorbed dose in air.
    ///     build_up (float | None): ``None`` (the default) for the tabulated
    ///         build-up per line and material, or a constant factor for every
    ///         line, such as the 2.0 FISPACT-II suggests, to force a value or
    ///         reproduce earlier results.
    ///     by_nuclide (bool): Return a ``dict[str, float]`` by nuclide instead
    ///         of the total. Nuclides that contribute nothing are left out.
    ///
    /// Returns:
    ///     float | dict[str, float]: Contact dose rate in ``units``.
    ///
    /// Raises:
    ///     ValueError: If a nuclide in the material has a photon continuum
    ///         in the dose tables' range that this build cannot integrate: one
    ///         tabulated under a law other than histogram or linear-linear, or
    ///         one whose energy and rate lists are unpaired, whose energies are
    ///         not finite or descend, or whose rates are negative or not
    ///         finite. Its integral is unknown, and leaving it out would
    ///         understate the dose.
    ///
    /// Examples:
    ///     >>> activated.contact_dose()
    ///     380.088...
    ///     >>> activated.contact_dose(by_nuclide=True)
    ///     {'Co60': 380.088...}
    ///     >>> activated.contact_dose(units='Sv/h')
    ///     380.728...
    ///     >>> activated.contact_dose(units='mSv/h')
    ///     380728.0...
    #[pyo3(signature = (*, units="Gy/h", build_up=None, by_nuclide=false))]
    fn contact_dose(
        &self,
        py: Python<'_>,
        units: &str,
        build_up: Option<f64>,
        by_nuclide: bool,
    ) -> PyResult<Py<PyAny>> {
        let (quantity, factor) =
            yani_decay::DoseQuantity::from_units(units).map_err(PyValueError::new_err)?;
        let build_up = yani_decay::BuildUp::new(build_up).map_err(PyValueError::new_err)?;
        let atom_densities = self
            .internal
            .get_atoms_per_barn_cm()
            .map_err(PyValueError::new_err)?;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;

        if by_nuclide {
            let doses =
                yani_decay::contact_dose_by_nuclide(&atom_densities, &chain, quantity, build_up)
                    .map_err(PyValueError::new_err)?;
            let breakdown = PyDict::new(py);
            for (nuclide, dose) in &doses {
                breakdown.set_item(nuclide, dose * factor)?;
            }
            Ok(breakdown.into())
        } else {
            let total = yani_decay::contact_dose_total(&atom_densities, &chain, quantity, build_up)
                .map_err(PyValueError::new_err)?;
            Ok((total * factor).into_pyobject(py)?.into_any().unbind())
        }
    }

    /// Committed effective dose from swallowing the material.
    ///
    /// Each radionuclide's activity times its ingestion dose coefficient: the
    /// committed effective dose to an adult member of the public per becquerel
    /// swallowed, from ICRP Publication 72 as ICRP Publication 119 compiles
    /// it. Where ICRP gives a nuclide more than one, for different gut
    /// transfer factors or chemical forms, the largest is used, since an
    /// activated material's chemical form is rarely known.
    ///
    /// ICRP gives no coefficient for any nuclide living under ten minutes, nor
    /// for some that live longer. They add nothing, and a ``UserWarning``
    /// names them when they hold 0.1% or more of the activity (whatever they
    /// hold, with ``verbose`` ``"data_gaps"``).
    ///
    /// Args:
    ///     by_nuclide (bool): Return a ``dict[str, float]`` by nuclide instead
    ///         of the total. Nuclides that contribute nothing are left out.
    ///     units (str): The unit of the result. A total, ``"Sv"`` (the
    ///         default) or a scaled one such as ``"mSv"``, is the dose from
    ///         swallowing all of the material and needs ``volume``. Per
    ///         volume, such as ``"Sv/cm3"``, needs nothing. Per mass, such as
    ///         ``"Sv/kg"`` or ``"uSv/g"``, needs only ``density``.
    ///
    /// Returns:
    ///     float | dict[str, float]: Committed effective dose in ``units``.
    ///
    /// Examples:
    ///     >>> activated.ingestion_dose(units="Sv/kg")
    ///     >>> activated.ingestion_dose(units="uSv/g", by_nuclide=True)
    #[pyo3(signature = (*, by_nuclide=false, units="Sv"))]
    fn ingestion_dose(&self, py: Python<'_>, by_nuclide: bool, units: &str) -> PyResult<Py<PyAny>> {
        self.intake_dose(py, Intake::Ingestion, by_nuclide, units)
    }

    /// Committed effective dose from breathing the material in.
    ///
    /// As ``ingestion_dose``, with ICRP's inhalation dose coefficients for
    /// particulates of 1 um activity median aerodynamic diameter, the size
    /// ICRP recommends for members of the public. Where ICRP gives a nuclide
    /// more than one, for its lung absorption types (F, M and S) or chemical
    /// forms, the largest is used, since an activated material's chemical
    /// form is rarely known.
    ///
    /// Args:
    ///     by_nuclide (bool): Return a ``dict[str, float]`` by nuclide instead
    ///         of the total. Nuclides that contribute nothing are left out.
    ///     units (str): The unit of the result, as for ``ingestion_dose``:
    ///         ``"Sv"`` (the default) for breathing in all of the material,
    ///         or per volume or per mass, such as ``"uSv/g"``.
    ///
    /// Returns:
    ///     float | dict[str, float]: Committed effective dose in ``units``.
    ///
    /// Examples:
    ///     >>> activated.inhalation_dose(units="Sv/kg")
    #[pyo3(signature = (*, by_nuclide=false, units="Sv"))]
    fn inhalation_dose(
        &self,
        py: Python<'_>,
        by_nuclide: bool,
        units: &str,
    ) -> PyResult<Py<PyAny>> {
        self.intake_dose(py, Intake::Inhalation, by_nuclide, units)
    }

    /// Clearance index of the current inventory against one regulatory limit set.
    ///
    /// Each radionuclide's activity is divided by its limit in the set and the
    /// ratios are summed; the material meets the limits when the sum is below
    /// the set's threshold, normally 1. The limit sets cover UK, German, US, EU
    /// and IAEA clearance, exemption and disposal tables, and the UK LLW and
    /// VLLW waste categories (``"UK_LLW"``, ``"UK_VLLW"``), which limit gross
    /// activity rather than each nuclide, so their ``index`` is the largest
    /// of their limits' ratios and ``ClearanceResult.gross`` gives each. They
    /// come from the
    /// ``radiological-material-clearance-finder`` crate, whose documentation
    /// describes each one and where its numbers come from.
    ///
    /// Half-lives come from the configured transmutation chain, the same ones
    /// ``activity()`` and ``decay_heat()`` use, so a nuclide the chain calls
    /// stable contributes nothing. Specific activities (Bq/g) need nothing
    /// beyond the composition, and the volumetric US sets (Ci/m3) use the mass
    /// density the atom densities imply. Only the total activity sets (Bq)
    /// need ``material.volume``.
    ///
    /// Stable isotopes have to stay in the material: they are most of its
    /// mass, and so most of the Bq/g denominator.
    ///
    /// Args:
    ///     limit_set (str): Name of the limit set, such as
    ///         ``"UK_EPR16_out_of_scope"`` or ``"StrlSchV_unrestricted"``.
    ///         ``clearance_indices()`` assesses against every set at once.
    ///     metal (bool): Whether the material is activated metal, which
    ///         changes some NRC limits and adds others.
    ///     apply_default_limit (bool): Whether to apply the set's catch-all
    ///         limit to nuclides its table does not list. The UK regulations
    ///         define one, so leaving this on is what they say.
    ///     exclude_daughters (bool): Whether to leave out daughters whose
    ///         parent's limit already covers them, as the regulation's own
    ///         table directs. Turning it off double counts them.
    ///
    /// Returns:
    ///     ClearanceResult: The index, whether it clears, each nuclide's
    ///     contribution, and any activity no limit in the set covers.
    ///
    /// Raises:
    ///     KeyError: If no limit set has that name.
    ///     ValueError: If the set is in Bq and the material has no volume.
    ///
    /// Examples:
    ///     >>> result = material.clearance_index("UK_EPR16_out_of_scope")
    ///     >>> result.index
    ///     11.24...
    ///     >>> result.clearable
    ///     False
    #[pyo3(signature = (limit_set, *, metal=false, apply_default_limit=true, exclude_daughters=true))]
    fn clearance_index(
        &self,
        limit_set: &str,
        metal: bool,
        apply_default_limit: bool,
        exclude_daughters: bool,
    ) -> PyResult<super::clearance::PyClearanceResult> {
        use radiological_material_clearance_finder as clearance;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        let inventory = super::clearance::inventory(&self.internal, &chain)?;
        let set = clearance::get_limit_set(limit_set).map_err(super::clearance::to_py_err)?;
        let options = super::clearance::options(metal, apply_default_limit, exclude_daughters);
        let inner = clearance::clearance_index(&inventory, &set, options)
            .map_err(super::clearance::to_py_err)?;
        Ok(super::clearance::PyClearanceResult { inner })
    }

    /// Clearance indexes of the current inventory against many limit sets.
    ///
    /// The same assessment as ``clearance_index()``, once per set. Sets the
    /// material cannot be assessed against are skipped rather than raising,
    /// which in practice means the total activity sets (Bq) when the material
    /// has no ``volume``.
    ///
    /// Args:
    ///     limit_sets (list[str] | None): Names of the limit sets. ``None``
    ///         (the default) assesses against every available set, which is
    ///         also the way to see their names.
    ///     metal (bool): As for ``clearance_index()``.
    ///     apply_default_limit (bool): As for ``clearance_index()``.
    ///     exclude_daughters (bool): As for ``clearance_index()``.
    ///
    /// Returns:
    ///     dict[str, ClearanceResult]: Results keyed by limit set name.
    ///
    /// Raises:
    ///     KeyError: If a named limit set does not exist.
    ///
    /// Examples:
    ///     >>> results = material.clearance_indices()
    ///     >>> [name for name, r in results.items() if r.clearable]
    ///     ['Fetter', 'NRC_long', ...]
    #[pyo3(signature = (limit_sets=None, *, metal=false, apply_default_limit=true, exclude_daughters=true))]
    fn clearance_indices(
        &self,
        limit_sets: Option<Vec<String>>,
        metal: bool,
        apply_default_limit: bool,
        exclude_daughters: bool,
    ) -> PyResult<HashMap<String, super::clearance::PyClearanceResult>> {
        use radiological_material_clearance_finder as clearance;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        let inventory = super::clearance::inventory(&self.internal, &chain)?;
        let names: Option<Vec<&str>> = limit_sets
            .as_ref()
            .map(|names| names.iter().map(String::as_str).collect());
        let options = super::clearance::options(metal, apply_default_limit, exclude_daughters);
        let results = clearance::clearance_indices(&inventory, names.as_deref(), options)
            .map_err(super::clearance::to_py_err)?;
        Ok(results
            .into_iter()
            .map(|inner| {
                (
                    inner.limit_set.clone(),
                    super::clearance::PyClearanceResult { inner },
                )
            })
            .collect())
    }

    /// How long this material must decay before a quantity stays below a
    /// limit.
    ///
    /// The unit says which quantity: an activity for a unit such as ``"Bq"``,
    /// ``"Bq/g"`` or ``"Ci"``, a decay heat for ``"W"``, ``"W/kg"`` or
    /// ``"MeV/s"``, and a contact dose rate for ``"Sv/h"`` (effective dose) or
    /// ``"Gy/h"`` (absorbed dose in air), with any SI prefix. The values are
    /// those ``activity``, ``decay_heat`` and ``contact_dose`` give (contact
    /// dose with the tabulated build-up). A sievert unit followed by
    /// ``ingested`` or ``inhaled``, such as ``"uSv/g ingested"``, is the
    /// committed dose ``ingestion_dose`` or ``inhalation_dose`` gives.
    ///
    /// The inventory is decayed exactly, on the configured transmutation
    /// chain, to whatever time it takes, so the answer does not depend on a
    /// cooling schedule's steps and is never cut off at the last of them.
    /// Call it on the material at shutdown, such as the irradiated step of
    /// ``results.step_materials(...)``.
    ///
    /// The time returned is the one after which the limit holds for good. A
    /// daughter growing in can lift a quantity back over a limit it had passed,
    /// and passing it only to fail it later is not meeting it. Every
    /// radionuclide decays away in the end, so a positive limit is always met.
    ///
    /// Args:
    ///     limit (float): The limit, in ``units``.
    ///     units (str): The unit of ``limit``, which also picks the quantity.
    ///         A total (``"Bq"``, ``"W"``) needs the material's ``volume``.
    ///     time_units (str): The unit of the time returned: ``"s"`` (the
    ///         default), ``"min"``, ``"h"``, ``"d"`` or ``"a"``.
    ///
    /// Returns:
    ///     float: The decay time, zero if the limit holds from the start.
    ///
    /// Examples:
    ///     >>> shutdown = results.step_materials(material_id=tile.id)[1]
    ///     >>> shutdown.time_below(10, "uSv/h", time_units="a")
    ///     1.1...e+05
    #[pyo3(signature = (limit, units, *, time_units="s"))]
    fn time_below(
        &self,
        py: Python<'_>,
        limit: f64,
        units: &str,
        time_units: &str,
    ) -> PyResult<f64> {
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        let seconds =
            yani_transmute::cooling_time::time_below(&self.internal, limit, units, &chain)
                .map_err(PyValueError::new_err)?;
        crate::intake_dose::warn_if_intake(py, units, &[&self.internal], &chain)?;
        Ok(seconds * yamc_units::convert("s", time_units).map_err(PyValueError::new_err)?)
    }

    /// How long this material must decay before it meets a clearance limit
    /// set for good.
    ///
    /// The assessment is ``clearance_index``'s, made on the inventory decayed
    /// exactly on the configured transmutation chain, so the answer does not
    /// depend on a cooling schedule's steps. As for ``time_below``, the time is
    /// the one after which the material stays clear.
    ///
    /// Args:
    ///     limit_set (str): Name of the limit set, such as
    ///         ``"UK_EPR16_out_of_scope"``.
    ///     metal (bool): As for ``clearance_index()``.
    ///     apply_default_limit (bool): As for ``clearance_index()``.
    ///     exclude_daughters (bool): As for ``clearance_index()``.
    ///     time_units (str): The unit of the time returned, as for
    ///         ``time_below``.
    ///
    /// Returns:
    ///     float: The decay time, zero if the material is clear from the start.
    ///
    /// Raises:
    ///     KeyError: If no limit set has that name.
    ///
    /// Examples:
    ///     >>> shutdown.time_to_clear("UK_EPR16_out_of_scope", time_units="a")
    #[pyo3(signature = (limit_set, *, metal=false, apply_default_limit=true, exclude_daughters=true, time_units="s"))]
    fn time_to_clear(
        &self,
        limit_set: &str,
        metal: bool,
        apply_default_limit: bool,
        exclude_daughters: bool,
        time_units: &str,
    ) -> PyResult<f64> {
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        let options = super::clearance::options(metal, apply_default_limit, exclude_daughters);
        let seconds =
            yani_transmute::cooling_time::time_to_clear(&self.internal, limit_set, options, &chain)
                .map_err(super::clearance::to_py_err)?;
        Ok(seconds * yamc_units::convert("s", time_units).map_err(PyValueError::new_err)?)
    }

    #[cfg(feature = "transport")]
    /// Compute neutron mean free path at a given energy.
    ///
    /// Loads the material's neutron data if it is not loaded yet.
    ///
    /// Args:
    ///     energy (float): Neutron energy in eV.
    ///
    /// Returns:
    ///     float: Mean free path in cm.
    ///
    /// Raises:
    ///     ValueError: If the loaded data has no total cross section.
    fn mean_free_path_neutron(&mut self, energy: f64) -> PyResult<f64> {
        self.load_neutron_data()?;
        self.internal.mean_free_path_neutron(energy).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "the material's neutron data has no total cross section (MT 1), \
                 so it has no mean free path",
            )
        })
    }

    #[cfg(feature = "transport")]
    /// Compute photon mean free path at a given energy.
    ///
    /// One over the total photon cross section, coherent scattering included,
    /// that photon transport uses. Loads the photon data of the material's
    /// elements if it is not loaded yet, from ``yamc.photon_cross_section_data``
    /// or the ``photon_data`` given to ``read_nuclear_data``. Neutron data is
    /// not needed.
    ///
    /// Args:
    ///     energy (float): Photon energy in eV.
    ///
    /// Returns:
    ///     float: Mean free path in cm.
    ///
    /// Raises:
    ///     ValueError: If the energy is not positive or is outside the data's
    ///         range, or no photon data is selected for an element.
    fn mean_free_path_photon(&mut self, py: Python<'_>, energy: f64) -> PyResult<f64> {
        crate::warnings::warned(py, || {
            self.internal
                .mean_free_path_photon(energy)
                .map_err(PyValueError::new_err)
        })
    }

    /// Sorted list of all unique MT reaction numbers present.
    #[getter]
    fn reaction_mts(&mut self) -> PyResult<Vec<i32>> {
        self.internal
            .reaction_mts()
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[cfg(feature = "transport")]
    /// Sample which nuclide a neutron interacts with at a given energy.
    ///
    /// Uses per-nuclide macroscopic total cross sections as weights.
    ///
    /// Args:
    ///     energy (float): Neutron energy in eV.
    ///     seed (Optional[int]): RNG seed for reproducibility.
    ///
    /// Returns:
    ///     str: Selected nuclide name.
    #[pyo3(signature = (energy, seed=None))]
    fn sample_interacting_nuclide_neutron(
        &mut self,
        energy: f64,
        seed: Option<u64>,
    ) -> PyResult<String> {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        self.load_neutron_data()?;
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::seed_from_u64(12345),
        };
        self.internal.calculate_macroscopic_xs(&vec![1], true);
        Ok(self
            .internal
            .sample_interacting_nuclide_neutron(energy, &mut rng))
    }

    #[cfg(feature = "transport")]
    /// Sample which element a photon interacts with at a given energy.
    ///
    /// Photons interact with an element's electrons and field, so their data
    /// is per element, not per nuclide. Uses each element's macroscopic total
    /// photon cross section as its weight. Loads the photon data if it is not
    /// loaded yet; neutron data is not needed.
    ///
    /// Args:
    ///     energy (float): Photon energy in eV.
    ///     seed (Optional[int]): RNG seed; if omitted a fixed internal seed is used.
    ///
    /// Returns:
    ///     str: Selected element symbol.
    ///
    /// Raises:
    ///     ValueError: As for ``mean_free_path_photon``.
    #[pyo3(signature = (energy, seed=None))]
    fn sample_interacting_element_photon(
        &mut self,
        py: Python<'_>,
        energy: f64,
        seed: Option<u64>,
    ) -> PyResult<String> {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        let mut rng = StdRng::seed_from_u64(seed.unwrap_or(12345));
        crate::warnings::warned(py, || {
            self.internal
                .sample_interacting_element_photon(energy, &mut rng)
                .map_err(PyValueError::new_err)
        })
    }

    /// Calculate macroscopic cross section for a specific reaction.
    ///
    /// This method accepts either an integer MT number or a string reaction name
    /// (like "(n,gamma)", "fission", etc.) and returns the macroscopic cross section
    /// for that reaction.
    ///
    /// Args:
    ///     reaction (Union[int, str]): An MT number, an ENDF reaction name such
    ///         as ``"(n,gamma)"``, or a tally score name such as
    ///         ``"H3-production"`` (MT 205, which ENDF calls ``"(n,Xt)"``).
    ///     temperature (Optional[str]): Temperature key (e.g., "294"). If not provided,
    ///         uses material.temperature, else the only available temperature if
    ///         there is just one, else 294 K.
    ///
    /// Returns:
    ///     Tuple[List[float], List[float]]: (energy, cross_section):
    ///     the energy grid in eV, and the macroscopic cross section on it in 1/cm.
    ///
    /// Raises:
    ///     ValueError: If the reaction name is unknown, or no nuclide of the
    ///         material has data for the reaction.
    #[pyo3(text_signature = "(self, reaction, temperature=None)")]
    #[pyo3(signature = (reaction, temperature=None))]
    fn macroscopic_cross_section(
        &mut self,
        #[gen_stub(override_type(type_repr = "builtins.int | builtins.str"))] reaction: &Bound<
            '_,
            pyo3::PyAny,
        >,
        temperature: Option<String>,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        self.load_neutron_data()?;
        let temp_ref = temperature.as_deref();
        // Handle both int and str inputs
        if let Ok(mt_number) = reaction.extract::<i32>() {
            self.internal
                .macroscopic_cross_section(mt_number, temp_ref)
                .map(|(xs, energy)| (energy, xs))
                .map_err(PyValueError::new_err)
        } else if let Ok(reaction_name) = reaction.extract::<String>() {
            self.internal
                .macroscopic_cross_section(reaction_name, temp_ref)
                .map(|(xs, energy)| (energy, xs))
                .map_err(PyValueError::new_err)
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err(
                "reaction must be an integer MT number or a string reaction name",
            ))
        }
    }

    /// Transmute this material over an irradiation/cooling schedule, without
    /// re-running transport.
    ///
    /// Each irradiation ``Pulse`` carries a ``NeutronSource`` whose energy is
    /// the spectrum: a ``sources.Histogram`` of groups, or a single energy; the
    /// pulse ``rate`` is the total
    /// flux magnitude [n/cm²/s]. The spectrum collapses cross sections into
    /// one-group reaction rates, scaled by ``rate``. A ``Cooldown`` is a
    /// decay-only step. Different pulses may carry different spectra (e.g. a DD
    /// and a DT campaign).
    ///
    /// Args:
    ///     schedule (PulseSchedule): The irradiation/cooling timeline. Every
    ///         irradiation ``Pulse`` must carry a ``NeutronSource``; its ``rate`` is the flux magnitude [n/cm²/s].
    ///         The source's position/direction are ignored (no transport runs).
    ///         Use ``Cooldown`` for decay-only steps.
    ///
    /// The transmutation network is assembled from the configured per-subsection
    /// sources (``yamc.transmutation_decay_data`` / ``_reactions`` /
    /// ``_fission_yields``); decay-only schedules need only the decay source.
    /// There is no default library: a source the schedule reads that is unset
    /// raises ``ValueError`` before any work, naming each such setting.
    /// ``_reactions`` and ``_fission_yields`` can be set to ``False`` instead,
    /// for a material with no reaction rates or one in which nothing fissions.
    ///
    /// The material does **not** need ``transmutable=True``. That flag exists so
    /// ``Model.simulate_transmutation`` can pick which materials in a geometry to
    /// deplete; here you have already named the one you mean.
    ///
    /// The cross sections this needs are loaded **into the material** and kept,
    /// so calling it again on the same material does no file reading at all.
    /// Only the composition's and those of the products the schedule populates
    /// are loaded (see ``product_threshold``), not every nuclide the chain can
    /// reach. The composition is not modified. A sweep over thousands of
    /// *distinct* compositions should call ``release_nuclear_data()`` on each
    /// material when it is done with it, since otherwise every one of them
    /// holds its nuclides' data for as long as it lives.
    ///
    /// Returns:
    ///     TransmutationResults: The same object ``Model.simulate_transmutation``
    ///         returns, keyed by this material's ``id``.
    ///         ``get_material(id, step)`` takes step 0 as the initial
    ///         composition and step ``i`` as the state after schedule step
    ///         ``i - 1``; ``get_reaction_rates(id, step)`` indexes the schedule
    ///         steps directly, so its step 0 is the first step.
    ///
    ///     data_uncertainty (DataUncertainty, optional): Ask for nuclear-data
    ///         uncertainty on the result. Each source ``DataUncertainty`` names
    ///         is sampled where it applies (``statistical`` needs a transport
    ///         run, ``flux_spectrum`` a supplied flux sigma), and the schedule
    ///         is re-solved until every tracked standard deviation is known to
    ///         ``DataUncertainty.convergence`` (5% by default).
    ///         Omit it (the default) and nothing is read, folded or sampled:
    ///         the inventories are bit-identical either way. Read the sigmas
    ///         with ``get_nuclide_uncertainty``, and what was and was not
    ///         covered with ``get_data_uncertainty_info(id)``.
    ///
    ///     self_shielding_chord (float, optional): Mean chord length ``4V/S`` of
    ///         this material's lump, in cm, which is twice the thickness for a
    ///         thin slab and ``4R/3`` for a sphere. Given one, the flux inside
    ///         each energy group is depressed where the total cross section is
    ///         large, and the reaction rates come back shielded. Omit it (the
    ///         default) and nothing is shielded: the rates are bit-identical to
    ///         a run without it, and no shape is inferred from a geometry this
    ///         material does not have. Read what was done with
    ///         ``get_self_shielding_info(id)``.
    ///
    ///         The flux inside the lump comes from a slowing-down solve, which
    ///         assumes nothing about resonances being narrow and matches an
    ///         infinite-medium Monte Carlo of the same problem (the
    ///         W186(n,gamma) group factor over 15 to 25 eV at a 1 cm chord of
    ///         tungsten metal is 0.079 against 0.074). The cheaper
    ///         narrow-resonance approximation is not offered, because whether
    ///         it holds depends on the field and the composition.
    ///
    ///     self_shielding_shape (SphereLump | CubeLump | FoilLump | CylinderLump | WireLump, optional):
    ///         The lump's form, from ``shapes``, as an alternative to stating the
    ///         chord yourself. The chord is ``4V/S``, so the shape decides how
    ///         much surface a volume hides behind: ``SphereLump()`` and ``CubeLump()``
    ///         are fixed by ``Material(volume=...)`` and take no arguments,
    ///         while ``FoilLump(thickness=)``, ``CylinderLump(radius=)``
    ///         and ``WireLump(radius=)`` carry the one dimension a volume cannot imply.
    ///         Give this or ``self_shielding_chord``, not both.
    ///
    ///         A sphere has the least surface for its volume, so it has the
    ///         longest chord and shields more than any other shape of the same
    ///         size. It is an upper bound rather than a safe default, which is
    ///         why there is no default here at all.
    ///
    ///     displacement_damage (bool): Also compute displacement damage over the
    ///         schedule: the damage energy deposited per atom (eV) and NRT
    ///         displacements per atom, per element and for the material, read
    ///         with ``get_dpa``, ``get_damage_energy`` and
    ///         ``get_displacement_damage_info``. Each nuclide's MT=444
    ///         damage-energy cross section is folded against the pulse spectrum
    ///         by the same collapse as the reaction rates (self-shielding
    ///         included), using each step's composition and flux; cooldowns
    ///         add nothing. dpa is ``0.8 * E_damage / (2 * E_d)`` per element,
    ///         and the material total weights the elements by atom fraction.
    ///         Off by default, and then MT=444 is not fetched and nothing about
    ///         the solve changes. With ``data_uncertainty``, read its spread with
    ///         ``get_dpa_uncertainty`` and ``get_damage_energy_uncertainty``.
    ///
    ///     displacement_energies (dict[str, float], optional): Displacement
    ///         threshold energies ``E_d`` in eV by element symbol, e.g.
    ///         ``{"Fe": 40.0}``, replacing the defaults (ASTM E521, and the
    ///         OECD-NEA 2015 report "Primary Radiation Damage in Materials"
    ///         for elements it does not cover). An element of the material in
    ///         neither source must be given here; it is never guessed. Needs
    ///         ``displacement_damage=True``.
    ///
    ///     product_threshold (float): The atom fraction, or share of the
    ///         activity, decay heat or decay photon power, a transmutation
    ///         product must reach at some state of the schedule for its cross
    ///         sections to be downloaded and its own neutron reactions solved.
    ///         Default 1e-12. The schedule is solved with the composition's
    ///         cross sections, every product crossing this is loaded, and the
    ///         solve is repeated until nothing new crosses it, so a run fetches
    ///         the few dozen nuclides an irradiation populates rather than the
    ///         hundreds its chain can reach. A product below it is still
    ///         produced, decays and is reported; only its reactions are
    ///         dropped, which moves its own atom fraction and decay-quantity
    ///         shares by less than the threshold and what it would have made
    ///         by less than the summed peak fraction of the products left out.
    ///         What was loaded and left out is in
    ///         ``get_product_screening_info(id)``. 0 loads every product the
    ///         solve populates, which is exact.
    ///
    /// Raises:
    ///     ValueError: If an irradiation pulse lacks a NeutronSource, a transmutation source the schedule reads is
    ///         unset, or on other invalid inputs.
    ///
    /// Examples:
    ///     >>> spectrum = yamc.NeutronSource(energy=yamc.sources.Histogram("CCFE-709", flux_709))
    ///     >>> sched = yamc.PulseSchedule([
    ///     ...     yamc.Pulse(rate=1e14, duration=(1, "h"), source=spectrum),
    ///     ...     yamc.Cooldown(duration=(7, "d")),
    ///     ... ])
    ///     >>> results = iron.transmute(schedule=sched)
    ///     >>> final = results.get_final_material(iron.id)
    ///     >>> # the isomeric split of the dominant channel, as two edges of one
    ///     >>> # reaction: the sum is sigma * phi * N and the ratio is f_m
    ///     >>> results.get_reaction_rates(iron.id, 0)["W186"]["(n,2n)"]
    ///     [('W185', 1.1e-08), ('W185_m1', 4.6e-07)]
    #[pyo3(signature = (schedule, data_uncertainty = None, self_shielding_chord = None, self_shielding_shape = None, displacement_damage = false, displacement_energies = None, product_threshold = 1e-12))]
    #[allow(clippy::too_many_arguments)]
    fn transmute(
        &mut self,
        py: Python<'_>,
        schedule: &Bound<'_, pyo3::types::PyAny>,
        data_uncertainty: Option<crate::data_uncertainty::PyDataUncertainty>,
        self_shielding_chord: Option<f64>,
        self_shielding_shape: Option<Bound<'_, PyAny>>,
        displacement_damage: bool,
        displacement_energies: Option<HashMap<String, f64>>,
        product_threshold: f64,
    ) -> PyResult<crate::transmutation_results::PyTransmutationResults> {
        crate::warnings::warned(py, || {
            yani_transmute::screening::check_threshold(product_threshold)
                .map_err(PyValueError::new_err)?;
            let damage = damage_request(displacement_damage, displacement_energies)?;
            let sched = schedule
                .cast::<crate::distribution::PyPulseSchedule>()
                .map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err("schedule must be a PulseSchedule")
                })?;
            let sched = sched.borrow();
            // Each irradiation pulse carries its spectrum (a Histogram-energy
            // NeutronSource) and a magnitude (rate); cooldowns are decay-only.
            let (spectra, steps) = sched.transmute_plan(py)?;

            let loaded = crate::distribution::resolve_chain(ChainUse::transmutation(
                steps.iter().any(|step| step.irradiation.is_some()),
                self.internal.nuclides.keys().map(String::as_str),
            ))?;
            let shielding = shielding_request(
                &self.internal,
                self_shielding_chord,
                self_shielding_shape.as_ref(),
            )?;

            // Everything the solve needs, owned and free of the GIL, before it is
            // released. `sched` is a `PyRef` and must go first; the chain is three
            // `Arc`s, and the uncertainty request is a plain struct.
            //
            // `Model.transmute` has released the GIL for as long as it has existed
            // and this was the outlier: one `Material.transmute` froze the whole
            // interpreter for the length of the solve, so a Python-level
            // `ThreadPoolExecutor` over cases could not overlap them at all.
            drop(sched);
            let uncertainty = data_uncertainty.map(|u| u.inner);
            let material = &mut self.internal;
            let results = py.detach(move || {
                yani_transmute::transmute_materials(
                    vec![yani_transmute::TransmuteCase {
                        material,
                        spectra,
                        steps,
                        shielding,
                        product_threshold,
                    }],
                    loaded.chain,
                    &loaded.branch,
                    loaded.parts,
                    uncertainty.as_ref(),
                    damage.as_ref(),
                    None,
                )
                // `Box<dyn Error>` is not `Send`, so it cannot come back out
                // through `detach`; the message is what the caller sees anyway.
                .map_err(|e| e.to_string())
            });
            let results = results.map_err(PyValueError::new_err)?;

            crate::transmutation_results::PyTransmutationResults::from_run(py, results)
        })
    }

    /// Drop the nuclear data this material has loaded.
    ///
    /// ``transmute()`` loads the cross sections it needs into the material and
    /// leaves them there, so calling it again on the same material does no file
    /// reading at all. That is the composition and the products the
    /// irradiation populates, a few dozen nuclides for a pure metal and up to a
    /// couple of hundred for a steel, held for as long as the material is.
    ///
    /// That is the right trade for a material you transmute more than once, and
    /// the wrong one for a sweep over thousands of *distinct* compositions --
    /// so releasing is explicit rather than automatic. The material stays
    /// usable: the next call that needs the data loads it again.
    ///
    /// Examples:
    ///     >>> for composition in many_compositions:
    ///     ...     mat = yamc.Material(composition=composition, density=7.9)
    ///     ...     results = mat.transmute(schedule=sched)
    ///     ...     mat.release_nuclear_data()
    #[pyo3(text_signature = "(self)")]
    fn release_nuclear_data(&mut self) {
        self.internal.release_nuclear_data();
    }

    /// Return the average molar mass of this material (g/mol).
    #[pyo3(text_signature = "(self)")]
    fn average_molar_mass(&self) -> PyResult<f64> {
        self.internal
            .average_molar_mass()
            .map_err(PyValueError::new_err)
    }

    /// Return the mass density in g/cm³ regardless of stored units.
    #[pyo3(text_signature = "(self)")]
    fn get_mass_density(&self) -> PyResult<f64> {
        self.internal
            .get_mass_density()
            .map_err(PyValueError::new_err)
    }

    /// Create a new material by mixing multiple materials.
    ///
    /// Args:
    ///     materials (List[Material]): Materials to mix. One with a ``Range`` in
    ///         its composition is refused.
    ///     fractions (List[float]): Mixing fractions (one per material).
    ///     fraction_type (str): "atom", "mass", or "volume".
    ///     name (Optional[str]): Name for the new material. If omitted, one
    ///         is built from the components' names and fractions, such as
    ///         ``"steel(0.9000)_unnamed(0.1000)"``.
    ///     id (Optional[int]): ID for the new material. Defaults to a fresh
    ///         one, which no earlier material was given.
    ///
    /// Returns:
    ///     Material: A new material with the mixed composition and density.
    #[classmethod]
    #[pyo3(
        signature = (materials, fractions, fraction_type="atom".to_string(), *, name=None, id=None),
        text_signature = "(materials, fractions, fraction_type='atom', *, name=None, id=None)"
    )]
    fn mix_materials(
        cls: &Bound<'_, PyType>,
        materials: Vec<PyRef<'_, PyMaterial>>,
        fractions: Vec<f64>,
        fraction_type: String,
        name: Option<String>,
        id: Option<u32>,
    ) -> PyResult<Self> {
        crate::warnings::warned(cls.py(), || {
            let mat_refs: Vec<&Material> = materials.iter().map(|m| &m.internal).collect();
            let mut internal = Material::mix_materials(&mat_refs, &fractions, &fraction_type, name)
                .map_err(PyValueError::new_err)?;
            let filled: f64 = fractions.iter().sum();
            if fraction_type == "volume" && filled < 1.0 - 1e-8 {
                yamc_nuclide::output::warn(format!(
                    "the volume fractions sum to {filled:.6}, so the rest of the mixture is void"
                ));
            }
            internal
                .assign_material_id(id)
                .map_err(PyValueError::new_err)?;
            Ok(PyMaterial { internal })
        })
    }
}

/// The displacement damage request, validated at the boundary.
///
/// Threshold energies alone turn it on.
pub fn damage_request(
    displacement_damage: bool,
    displacement_energies: Option<HashMap<String, f64>>,
) -> PyResult<Option<yani_transmute::DamageRequest>> {
    if !displacement_damage && displacement_energies.is_none() {
        return Ok(None);
    }
    yani_transmute::DamageRequest::new(displacement_energies.unwrap_or_default())
        .map(Some)
        .map_err(PyValueError::new_err)
}

/// The self-shielding request for `material`, from a chord or a shape.
///
/// A chord or a shape, never both: they would be two statements of the same
/// length, and nothing good comes of deciding which one wins. A shape turns
/// into a chord through the material's own volume, so one shape given to many
/// materials gives each its own chord.
pub(crate) fn shielding_request(
    material: &yamc_materials::material::Material,
    chord: Option<f64>,
    shape: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<yani_transmute::Shielding>> {
    let chord = match (chord, shape) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "give self_shielding_chord or self_shielding_shape, not both: a shape \
                 already determines the chord",
            ));
        }
        (Some(chord), None) => Some(chord),
        (None, Some(shape)) => {
            let shape = crate::shapes::shape_of(shape)?;
            Some(
                shape
                    .chord_cm(material.volume)
                    .map_err(PyValueError::new_err)?,
            )
        }
        (None, None) => None,
    };
    chord
        .map(|c| yani_transmute::Shielding::new(c).map_err(PyValueError::new_err))
        .transpose()
}
