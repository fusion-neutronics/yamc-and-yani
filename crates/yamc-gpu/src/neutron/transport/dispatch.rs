//! Host-side dispatcher for inelastic-collision angle / E_out
//! sampling.
//!
//! The implementation lives in
//! `yamc_physics::gpu::flat::inelastic_dispatch` so the CPU production
//! transport, which builds without the `gpu` feature, and this host-side
//! twin call one single-source-of-truth dispatcher. Re-exported here under
//! the name `shared.rs` and the tests call it by.

pub(super) use yamc_physics::gpu::flat::inelastic_dispatch::sample_inelastic_kinematics as sample_inelastic_angle;
