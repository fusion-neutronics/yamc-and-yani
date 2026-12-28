//! The settings both wheels have as attributes of their package.

/// Private: the functions behind the settings, and the class that makes them
/// attributes of the package.
#[pyo3::pymodule]
pub mod _settings {
    #[pymodule_export]
    use crate::config::{
        get_neutron_cross_section_data, get_photon_cross_section_data,
        get_transmutation_branch_ratios, get_transmutation_decay_data,
        get_transmutation_fission_yields, get_transmutation_reactions, get_verbose,
        set_neutron_cross_section_data, set_photon_cross_section_data,
        set_transmutation_branch_ratios, set_transmutation_decay_data,
        set_transmutation_fission_yields, set_transmutation_reactions, set_verbose,
    };
    use pyo3::prelude::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        let code = std::ffi::CString::new(include_str!("settings.py"))?;
        m.py().run(&code, Some(&m.dict()), None)
    }
}
