//! What the tests that relaunch themselves under `mpirun` share.

use std::path::{Path, PathBuf};

/// Whether this process is one of the ranks.
pub fn under_mpi_launcher() -> bool {
    std::env::var("OMPI_COMM_WORLD_SIZE").is_ok() || std::env::var("PMI_SIZE").is_ok()
}

/// Write `values` bit for bit, for another process to compare.
pub fn write_bits(path: &Path, values: &[f64]) {
    let text: Vec<String> = values
        .iter()
        .map(|b| format!("{:016x}", b.to_bits()))
        .collect();
    std::fs::write(path, text.join("\n")).expect("write rank values");
}

/// What [`write_bits`] wrote.
pub fn read_bits(path: &Path) -> Vec<f64> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .lines()
        .map(|l| f64::from_bits(u64::from_str_radix(l, 16).expect("hex f64 bits")))
        .collect()
}

/// Where `rank` leaves its result.
pub fn rank_file(dir: &Path, rank: i32) -> PathBuf {
    dir.join(format!("rank{rank}.txt"))
}
