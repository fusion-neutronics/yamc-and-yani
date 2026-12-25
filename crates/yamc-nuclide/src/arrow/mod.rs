//! Apache Arrow IPC reader for neutron nuclear data.
//!
//! `arrow_helpers` holds the shared column-getter primitives; `nuclide_arrow`
//! is the full `.arrow/` directory loader built on them. Re-exported at the
//! crate root as `yamc_nuclide::arrow_helpers` and
//! `yamc_nuclide::nuclide_arrow`.

pub mod arrow_helpers;
pub mod covariance_arrow;
pub mod nuclide_arrow;
