//! Neutron transport on the GPU.
//!
//! - `xs` -- cross-section preparation (pure CPU data prep, always built).
//! - `transport` -- the production multi-cell multi-step transport kernel
//!   plus its bit-for-bit CPU mirrors (cubecl, macOS-gated).

pub mod xs;

/// Host-side GPU input-parameter structs (plain data, no cubecl). Always
/// built so the translate/dispatch layers can reference them on macOS, where
/// the kernel modules below are `#[cfg(not(target_os = "macos"))]`-gated.
pub mod fission_bank_inputs;
pub mod nuclide_select_inputs;
pub mod thermal_inputs;
pub mod transport_inputs;
pub mod variance_reduction;

/// The kernel's bound thermal scattering sampler.
#[cfg(not(target_os = "macos"))]
pub mod thermal_sab;
#[cfg(not(target_os = "macos"))]
pub mod transport;
