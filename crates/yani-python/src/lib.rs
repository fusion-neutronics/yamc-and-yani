//! PyO3 bindings for the transmutation stack, shared by two wheels.
//!
//! Materials, nuclides, reactions, chains, elements, irradiation schedules and
//! the inventories a transmutation produces. Everything here is transport-free:
//! the crate graph stops at `yani-transmute` / `yamc-materials` and never
//! reaches geometry, tallies, meshing or the `yamc` crate.
//!
//! Two consumers register the same classes:
//!
//! * the `yani` wheel, whose `_core` is the `_core` function below, built
//!   with the `entry-point` feature; and
//! * the `yamc` wheel, whose own `#[pymodule]` calls [`register_classes`] and
//!   then re-homes the classes' `__module__` onto `yamc._core`.
//!
//! The entry point is feature-gated so the `_core` symbol exists in exactly one
//! of the two cdylibs and the wheels can never collide.
#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::new_without_default,
    clippy::format_in_format_args,
    clippy::manual_range_contains
)]
// Most doc comments here are Python docstrings, rendered by mkdocstrings and
// copied into the .pyi stubs. In them `list[float]` is a type, not an
// intra-doc link, and text indented under a section such as `Returns:` or
// `Examples:` is not a Rust code block.
#![allow(rustdoc::broken_intra_doc_links, rustdoc::invalid_rust_codeblocks)]

use pyo3::prelude::*;

/// The attributes that record the `.pyi` metadata, which only `stub_gen` reads.
#[cfg(not(feature = "stub-gen"))]
pub use no_stub_gen as stub;
use pyo3::wrap_pyfunction;
#[cfg(feature = "stub-gen")]
pub use pyo3_stub_gen::derive as stub;

pub mod args;
pub mod build_identity;
pub mod config;
pub mod contributors;
#[cfg(not(target_os = "emscripten"))]
pub mod convert;
pub mod data_uncertainty;
pub mod distribution;
pub mod element;
pub mod file_io;
pub mod group_structures;
pub mod html_repr;
pub mod intake_dose;
pub mod library;
pub mod material;
pub mod particle;
pub mod pickle;
pub mod processing;
pub mod read;
mod shapes;
pub mod transmutation_results;
pub mod transmute;
pub mod warnings;

pub use transmutation_results::PyTransmutationResults;

/// Every class and function both wheels expose, added to `module`.
///
/// Also builds the runtime submodules (`sources`, `data`, `materials`,
/// `_decay_photons`) and registers them under `<package>._core.<name>` in
/// `sys.modules`, which is what makes `from yani._core.data import ...` work.
/// `package` is the wheel's import name (`"yamc"` or `"yani"`), and is the only
/// thing that differs between the two registrations.
pub fn register_classes(py: Python<'_>, m: &Bound<'_, PyModule>, package: &str) -> PyResult<()> {
    set_wheel(package);
    // Transport-only surface. These are reachable from the shared types
    // (`Nuclide.reactions` -> `Reaction` -> `ReactionProduct` ->
    // `AngleDistribution`), so they must remain *usable* in both wheels, but
    // there is nothing an inventory calculation does with a scattering cosine.
    // Registering them top-level on the transmutation wheel would put them in
    // its documented API.
    let transport = package == "yamc";
    if transport {
        m.add_class::<material::PyAngleDistribution>()?;
        m.add_class::<material::PyReactionProduct>()?;
        m.add_class::<material::PyTabulated>()?;
        m.add_class::<particle::PyParticle>()?;
        m.add_function(wrap_pyfunction!(material::create_test_reaction_product, m)?)?;
    }
    m.add_class::<material::PyDoseCoefficients>()?;
    m.add_class::<material::PyPhotonCoefficients>()?;
    m.add_class::<material::PyMaterial>()?;
    m.add_class::<material::PyClearanceResult>()?;
    m.add_class::<material::PyPhotonContinuum>()?;
    m.add_class::<material::PyEnriched>()?;
    m.add_function(wrap_pyfunction!(material::enriched, m)?)?;
    m.add_class::<material::PyNuclide>()?;
    m.add_class::<material::PyReaction>()?;
    m.add_class::<material::PyChain>()?;
    m.add_class::<element::PyElement>()?;
    m.add_class::<PyTransmutationResults>()?;
    m.add_function(wrap_pyfunction!(transmute::transmute, m)?)?;
    m.add_class::<transmutation_results::PyEstimate>()?;
    m.add_class::<transmutation_results::PyLineEstimate>()?;
    m.add_class::<data_uncertainty::PyDataUncertainty>()?;
    m.add_class::<processing::PyProcessing>()?;

    m.add_class::<distribution::PyNeutronSource>()?;
    // PhotonSource takes the (x, p) pair `decay_photon_spectrum()` returns, but
    // the round-trip it exists for is a transport run, which this wheel cannot
    // do. Exposing it here would only advertise a dead end.
    if transport {
        m.add_class::<distribution::PyPhotonSource>()?;
    }
    // Irradiation/cooling timeline.
    m.add_class::<distribution::PyPulse>()?;
    m.add_class::<distribution::PyCooldown>()?;
    m.add_class::<distribution::PyPulseSchedule>()?;
    m.add_function(wrap_pyfunction!(distribution::cooldown_steps, m)?)?;
    m.add_function(wrap_pyfunction!(distribution::cooldown_to, m)?)?;
    m.add_function(wrap_pyfunction!(distribution::pulse_train, m)?)?;
    m.add_function(wrap_pyfunction!(contributors::largest_contributors, m)?)?;
    // What `PulseSchedule.time_correct_tally` returns, which needs a yamc tally.
    if transport {
        m.add_class::<distribution::PyDoseResult>()?;
    }

    // The built-in energy group structures as data, not just as a name that can
    // be passed somewhere: the edges behind `"CCFE-709"`.
    m.add_function(wrap_pyfunction!(group_structures::group_structure, m)?)?;
    m.add_function(wrap_pyfunction!(
        group_structures::group_structure_names,
        m
    )?)?;

    // Nuclear-data configuration: which library, and which chain subsections.
    // The converters read evaluated files and write a library, which is work
    // for a native install: the Pyodide build leaves them out, since every
    // visitor to a page downloads the whole wheel.
    #[cfg(not(target_os = "emscripten"))]
    {
        m.add_function(wrap_pyfunction!(convert::convert_transmutation, m)?)?;
        m.add_function(wrap_pyfunction!(convert::convert_branching, m)?)?;
        m.add_function(wrap_pyfunction!(convert::radionuclide_production, m)?)?;
        m.add_function(wrap_pyfunction!(convert::convert_neutron_xs, m)?)?;
        m.add_function(wrap_pyfunction!(convert::convert_neutron_transport, m)?)?;
        m.add_function(wrap_pyfunction!(convert::convert_photon, m)?)?;
        m.add_function(wrap_pyfunction!(convert::convert_photonuclear, m)?)?;
        m.add_function(wrap_pyfunction!(read::read_photonuclear_from_arrow, m)?)?;
    }
    // Outside the `transport` gate: reading a written directory back through the
    // real loader is the gate on a conversion, and both wheels convert.
    m.add_function(wrap_pyfunction!(read::read_nuclide_from_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(read::read_element_from_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(config::cache_dir, m)?)?;
    m.add_function(wrap_pyfunction!(library::verify_library, m)?)?;
    m.add_function(wrap_pyfunction!(
        library::available_nuclear_data_libraries,
        m
    )?)?;
    // Building runs NJOY and writes a folder, and a whole library is more than
    // a browser holds, so neither is in the Pyodide build.
    #[cfg(not(target_os = "emscripten"))]
    m.add_function(wrap_pyfunction!(library::download_library, m)?)?;
    #[cfg(not(target_os = "emscripten"))]
    m.add_function(wrap_pyfunction!(library::generate_library, m)?)?;
    // The host's downloader on Pyodide, which has no sockets. Registered here
    // so the yamc and yani wheels share the one hook.
    #[cfg(target_os = "emscripten")]
    m.add_function(wrap_pyfunction!(config::_set_data_fetcher, m)?)?;
    m.add_function(wrap_pyfunction!(config::get_neutron_cross_section_data, m)?)?;
    m.add_function(wrap_pyfunction!(config::set_neutron_cross_section_data, m)?)?;
    m.add_function(wrap_pyfunction!(
        config::lookup_neutron_cross_section_data,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        config::set_neutron_cross_section_data_entry,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(config::get_photon_cross_section_data, m)?)?;
    m.add_function(wrap_pyfunction!(config::set_photon_cross_section_data, m)?)?;
    m.add_function(wrap_pyfunction!(
        config::lookup_photon_cross_section_data,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(config::get_verbose, m)?)?;
    m.add_function(wrap_pyfunction!(config::set_verbose, m)?)?;
    m.add_function(wrap_pyfunction!(config::get_transmutation_decay_data, m)?)?;
    m.add_function(wrap_pyfunction!(config::set_transmutation_decay_data, m)?)?;
    m.add_function(wrap_pyfunction!(config::get_transmutation_reactions, m)?)?;
    m.add_function(wrap_pyfunction!(config::set_transmutation_reactions, m)?)?;
    m.add_function(wrap_pyfunction!(
        config::get_transmutation_fission_yields,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        config::set_transmutation_fission_yields,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        config::get_transmutation_branch_ratios,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        config::set_transmutation_branch_ratios,
        m
    )?)?;

    // The source-building distributions live under `<package>.sources`;
    // NeutronSource/PhotonSource stay top level as the primary builders.
    let sources = PyModule::new(py, "sources")?;
    distribution::register_distribution_classes(py, &sources, transport)?;
    // The meshes it spreads over are yamc's, which also supplies the reader.
    if transport {
        sources.add_class::<distribution::PyMeshDistribution>()?;
    }
    add_submodule(py, m, &sources, package, "sources")?;

    // Lump shapes for self-shielding live under `<package>.shapes`, beside the
    // source distributions, for the same reason: they are small value types the
    // caller constructs and hands in.
    let shapes = PyModule::new(py, "shapes")?;
    shapes::register_shape_classes(py, &shapes)?;
    add_submodule(py, m, &shapes, package, "shapes")?;

    let data = PyModule::new(py, "data")?;
    data.add_function(wrap_pyfunction!(material::dose_coefficients, &data)?)?;
    data.add_function(wrap_pyfunction!(
        material::mass_attenuation_coefficient,
        &data
    )?)?;
    data.add_function(wrap_pyfunction!(
        material::mass_energy_absorption_coefficient_air,
        &data
    )?)?;
    data.add_function(wrap_pyfunction!(material::natural_abundance, &data)?)?;
    data.add_function(wrap_pyfunction!(
        material::natural_abundance_records,
        &data
    )?)?;
    data.add_function(wrap_pyfunction!(material::split_nuclide, &data)?)?;
    data.add_function(wrap_pyfunction!(material::element_nuclides, &data)?)?;
    data.add_function(wrap_pyfunction!(material::element_names, &data)?)?;
    data.add_function(wrap_pyfunction!(material::reaction_names, &data)?)?;
    data.add_function(wrap_pyfunction!(material::clear_nuclide_cache, &data)?)?;
    data.add_function(wrap_pyfunction!(material::atomic_symbol, &data)?)?;
    data.add_function(wrap_pyfunction!(material::atomic_number, &data)?)?;
    add_submodule(py, m, &data, package, "data")?;

    // Curated material collections. Each is an object, not a submodule, so
    // it can be subscripted with the source document's verbatim names.
    let materials = PyModule::new(py, "materials")?;
    materials.add_class::<material::PyMaterialCollection>()?;
    add_collections(&materials)?;
    materials.add_function(wrap_pyfunction!(material::collections, &materials)?)?;
    add_submodule(py, m, &materials, package, "materials")?;

    // Private: the chain walk behind Model.radionuclides().
    let decay_photons = PyModule::new(py, "_decay_photons")?;
    decay_photons.add_function(wrap_pyfunction!(
        distribution::get_radionuclides_from_chain,
        &decay_photons
    )?)?;
    add_submodule(py, m, &decay_photons, package, "_decay_photons")?;

    finish(m, package)
}

/// What a wheel sets up at import beyond its classes: the converters stamp
/// what they write with the wheel that wrote it, and Ctrl-C ends a
/// DataUncertainty run at its next block boundary with the replicas done.
fn set_wheel(package: &str) {
    build_identity::set_wheel(package);
    // Only the thread that imported the module asks: Python delivers
    // signals there alone, and a worker taking the GIL while that thread
    // holds it would never get it.
    static MAIN: std::sync::OnceLock<std::thread::ThreadId> = std::sync::OnceLock::new();
    MAIN.get_or_init(|| std::thread::current().id());
    yani_transmute::uncertainty::set_interrupt_check(|| {
        MAIN.get() == Some(&std::thread::current().id())
            && Python::attach(|py| py.check_signals().is_err())
    });
}

/// The curated material collections, one instance per collection, which
/// `materials` carries as attributes so they subscript with the source
/// document's verbatim names.
fn add_collections(materials: &Bound<'_, PyModule>) -> PyResult<()> {
    for c in yamc_materials::collections::all() {
        materials.add(
            c.key,
            Py::new(materials.py(), material::PyMaterialCollection::new(c))?,
        )?;
    }
    Ok(())
}

/// The last of a wheel's import: the git commit this extension was built
/// from and whether a tracked file differed from it (both None outside a git
/// checkout of this repository, see build.rs), and every class re-homed onto
/// the importing package.
fn finish(m: &Bound<'_, PyModule>, package: &str) -> PyResult<()> {
    m.add("__commit__", build_identity::COMMIT)?;
    m.add("__commit_dirty__", build_identity::dirty())?;
    rehome(m, package)
}

/// Attach `child` to `parent` and register it in `sys.modules` under
/// `<package>._core.<name>`, which is what lets Python import from it.
fn add_submodule(
    py: Python<'_>,
    parent: &Bound<'_, PyModule>,
    child: &Bound<'_, PyModule>,
    package: &str,
    name: &str,
) -> PyResult<()> {
    parent.add_submodule(child)?;
    register_submodule(py, child, package, name)
}

/// Re-home `child`'s classes and register it in `sys.modules` under
/// `<package>._core.<name>` and `<package>.<name>`.
fn register_submodule(
    py: Python<'_>,
    child: &Bound<'_, PyModule>,
    package: &str,
    name: &str,
) -> PyResult<()> {
    rehome(child, package)?;
    let modules = py.import("sys")?.getattr("modules")?;
    modules.set_item(format!("{package}._core.{name}"), child)?;
    // Also register the public path, so `from yani.sources import Histogram`
    // resolves and not just the attribute access `yani.sources.Histogram`. Repeating
    // this in each wheel's `__init__.py` would let that list drift from the one
    // above; here a
    // submodule cannot be added without getting both names. `_decay_photons` is
    // private but registered the same way: hiding the dotted path would
    // buy nothing, since the attribute is reachable regardless.
    modules.set_item(format!("{package}.{name}"), child)?;
    Ok(())
}

/// Point every class in `m` at the importing package.
///
/// The `#[pyclass]` attributes here deliberately name no module: there are two,
/// and a literal in the source could only ever be one of them (it would also
/// make stub generation for the other wheel refuse to run). pyo3 pyclasses are
/// heap types, so `__module__` is writable, and every class this function
/// registers is ours to set. Submodule classes get the same
/// `<package>._core`, matching where the generated stubs declare them.
fn rehome(m: &Bound<'_, PyModule>, package: &str) -> PyResult<()> {
    let core = format!("{package}._core");
    let names: Vec<String> = m
        .dict()
        .keys()
        .iter()
        .map(|k| k.extract::<String>())
        .collect::<PyResult<_>>()?;
    for name in names {
        let obj = m.getattr(name.as_str())?;
        if obj.is_instance_of::<pyo3::types::PyType>() {
            let _ = obj.setattr("__module__", core.as_str());
        }
    }
    Ok(())
}

/// The `yani` wheel's extension module, declared inline so that everything it
/// exports is known at compile time, which PyO3's introspection reads.
///
/// It is `register_classes(.., "yani")` written out: the transport-only
/// surface is not in it. Only compiled with the `entry-point` feature, which
/// the `yani` wheel turns on and the `yamc` wheel does not, so the two cdylibs
/// never both define `PyInit__core`.
#[cfg(feature = "entry-point")]
#[pyo3::pymodule]
mod _core {
    #[cfg(target_os = "emscripten")]
    #[pymodule_export]
    use crate::config::_set_data_fetcher;
    #[pymodule_export]
    use crate::config::{
        cache_dir, get_neutron_cross_section_data, get_photon_cross_section_data,
        get_transmutation_branch_ratios, get_transmutation_decay_data,
        get_transmutation_fission_yields, get_transmutation_reactions, get_verbose,
        lookup_neutron_cross_section_data, lookup_photon_cross_section_data,
        set_neutron_cross_section_data, set_neutron_cross_section_data_entry,
        set_photon_cross_section_data, set_transmutation_branch_ratios,
        set_transmutation_decay_data, set_transmutation_fission_yields,
        set_transmutation_reactions, set_verbose,
    };
    #[pymodule_export]
    use crate::contributors::largest_contributors;
    #[cfg(not(target_os = "emscripten"))]
    #[pymodule_export]
    use crate::convert::{
        convert_branching, convert_neutron_transport, convert_neutron_xs, convert_photon,
        convert_photonuclear, convert_transmutation, radionuclide_production,
    };
    #[pymodule_export]
    use crate::data_uncertainty::PyDataUncertainty;
    #[pymodule_export]
    use crate::distribution::{
        cooldown_steps, cooldown_to, pulse_train, PyCooldown, PyNeutronSource, PyPulse,
        PyPulseSchedule,
    };
    #[pymodule_export]
    use crate::element::PyElement;
    #[pymodule_export]
    use crate::group_structures::{group_structure, group_structure_names};
    #[pymodule_export]
    use crate::library::{available_nuclear_data_libraries, verify_library};
    #[cfg(not(target_os = "emscripten"))]
    #[pymodule_export]
    use crate::library::{download_library, generate_library};
    #[pymodule_export]
    use crate::material::{
        enriched, PyChain, PyClearanceResult, PyDoseCoefficients, PyEnriched, PyMaterial,
        PyNuclide, PyPhotonCoefficients, PyPhotonContinuum, PyReaction,
    };
    #[pymodule_export]
    use crate::processing::PyProcessing;
    #[cfg(not(target_os = "emscripten"))]
    #[pymodule_export]
    use crate::read::read_photonuclear_from_arrow;
    #[pymodule_export]
    use crate::read::{read_element_from_arrow, read_nuclide_from_arrow};
    #[pymodule_export]
    use crate::transmutation_results::{PyEstimate, PyLineEstimate, PyTransmutationResults};
    #[pymodule_export]
    use crate::transmute::transmute;

    /// The source-building distributions. NeutronSource stays top level as
    /// the primary builder.
    #[pymodule]
    mod sources {
        #[pymodule_export]
        use crate::distribution::PyHistogram;
    }

    /// Lump shapes for self-shielding: small value types the caller
    /// constructs and hands in.
    #[pymodule]
    mod shapes {
        #[pymodule_export]
        use crate::shapes::{PyCube, PyCylinder, PyFoil, PySphere, PyWire};
    }

    #[pymodule]
    mod data {
        #[pymodule_export]
        use crate::material::{
            atomic_number, atomic_symbol, clear_nuclide_cache, dose_coefficients, element_names,
            element_nuclides, mass_attenuation_coefficient, mass_energy_absorption_coefficient_air,
            natural_abundance, natural_abundance_records, reaction_names, split_nuclide,
        };
    }

    /// Curated material collections. Each is an object, not a submodule, so
    /// it can be subscripted with the source document's verbatim names.
    #[pymodule]
    mod materials {
        use pyo3::prelude::*;

        #[pymodule_export]
        use crate::material::{collections, PyMaterialCollection};

        #[pymodule_init]
        fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
            crate::add_collections(m)
        }
    }

    /// Private: the chain walk behind Model.radionuclides().
    #[pymodule]
    mod _decay_photons {
        #[pymodule_export]
        use crate::distribution::get_radionuclides_from_chain;
    }

    use pyo3::prelude::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        crate::set_wheel("yani");
        for name in ["sources", "shapes", "data", "materials", "_decay_photons"] {
            let child = m.getattr(name)?.cast_into::<PyModule>()?;
            crate::register_submodule(m.py(), &child, "yani", name)?;
        }
        crate::finish(m, "yani")
    }
}

/// Build the [`pyo3_stub_gen::StubInfo`] the `stub_gen` binary uses to emit
/// `packages/yani/python/yani/_core.pyi`. The pyproject lives in the wheel's
/// package directory, not in this crate, so this cannot use
/// `define_stub_info_gatherer!`. Defining it in the lib (and calling it from
/// the bin) also forces the rlib, and thus the `inventory`-registered stub
/// metadata, to be linked.
#[cfg(feature = "stub-gen")]
pub fn gen_stub_info() -> pyo3_stub_gen::Result<pyo3_stub_gen::StubInfo> {
    let crate_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = crate_dir
        .parent()
        .and_then(std::path::Path::parent)
        .expect("crate is at <workspace>/crates/yani-python");
    pyo3_stub_gen::StubInfo::from_pyproject_toml(
        workspace_root.join("packages/yani/pyproject.toml"),
    )
}
