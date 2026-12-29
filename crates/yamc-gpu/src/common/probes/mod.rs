//! Tests of what the device and its driver can do: f64 arithmetic and
//! transcendentals, 64-bit atomics, and the fixed-point tally built on them.

mod atomic_f64;
mod atomic_u64_add;
mod atomic_u64_cas;
mod f64_arith;
mod f64_sin_cos;
mod f64_transcendentals;
mod fixed_point_tally;
mod grouped_buffers;
