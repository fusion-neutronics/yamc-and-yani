//! The photon kernel's interaction samplers, one per file: each is a `#[cube]`
//! function the transport kernel calls, with a test that launches it alone and
//! compares it with the CPU's.

pub mod atomic_relaxation;
pub mod compton_doppler;
pub mod compton_scatter;
pub mod incoherent_sf;
pub mod pe_subshell;
pub mod photon_element_select;
pub mod photon_select;
pub mod rayleigh_scatter;
pub mod rotate_mu_phi;
pub mod sauter_direction;
