//! One module per ENDF file (MF), each turning a section's records into a
//! typed struct.
//!
//! [`mf3`] is the shortest example: a struct, and a function that reads it from a
//! [`crate::records::Reader`]. [`crate::material::Section`] has a variant for each
//! and keeps the text of any other section.

pub mod atomic;
pub mod covariance;
pub mod mf1;
pub mod mf2;
pub mod mf3;
pub mod mf32;
pub mod mf4;
pub mod mf5;
pub mod mf6;
pub mod mf7;
pub mod mf8;
pub mod photon;

/// The rows of `N` numbers a LIST record is made of. A last row that the record
/// cuts short is completed with zeros, which is what a blank field means.
fn rows<const N: usize>(values: &[f64]) -> Vec<[f64; N]> {
    let row = |short: &[f64]| std::array::from_fn(|i| short.get(i).copied().unwrap_or(0.0));
    values.chunks(N).map(row).collect()
}
