//! Move the union energy grids of already-converted nuclide folders out of
//! `nuclide.arrow` into `energy.arrow`, and reindex them.
//!
//! A library published with the grids inside `nuclide.arrow` makes a client
//! that wants one temperature read all six, and makes a client that wants only
//! to know what a nuclide IS read 6.33 MB of U238 grids to find out. This
//! rewrites each folder into the version 2 layout, copying the grids rather
//! than recomputing them, so NJOY does not run
//! again and every value is what it was. `version.json` is then set to the
//! current `format_version` (3, whose nuclide folders keep the version 2
//! layout) and given an `energy_ranges` index.
//!
//! Each file is staged beside its target and renamed into place, and
//! `energy.arrow` is written before `nuclide.arrow` loses its columns, so an
//! interrupted run leaves a folder with its grids in one file or the other,
//! never in neither. The marker is written last: a folder whose marker still
//! says 1 is re-migrated correctly on a rerun.
//!
//! Publishing the result needs a data-version bump, and every client has to be
//! on a build that reads the version it stamps, since that build does not read version 1
//! and vice versa. Pair it with `split_reactions` so users take one cache
//! eviction rather than two.
//!
//! ```text
//! cargo run --release -p yamc-convert --bin split_energy -- DIR [DIR ...]
//! ```
//!
//! Each DIR either is a `{Name}.arrow` folder or holds them. A folder with no
//! `nuclide.arrow` is skipped, which covers a photon element (whose layout this
//! does not change) and a folder already migrated.
//!
//! `--data-version VERSION` additionally stamps `data_version` on every folder
//! walked, skipped ones included. That is the field a cache compares against
//! the origin's to decide whether to refetch, so a release wants one value
//! across the whole tree: a folder left on the previous stamp is one no client
//! will refetch. Photon elements need it as much as the nuclides do, which is
//! why the stamp is not tied to whether there was anything to migrate.

use std::path::Path;
use std::process::ExitCode;

use nuclear_data_schema::FORMAT_VERSION;
use yamc_convert::energy_ranges::write_energy_ranges;
use yamc_convert::marker;
use yamc_convert::nuclide::migrate_energy_out_of_nuclide;

// The migration produces the format 2 layout, which format 3 keeps for
// nuclide folders (format 3 changed only a transmutation chain's
// `branching.arrow`), so it stamps 3. A newer format changes something this
// binary does not do, so it has to learn that change, or be retired, before it
// may stamp the newer number.
const _: () = assert!(
    FORMAT_VERSION == 3,
    "split_energy migrates format 1 folders to format 3: extend it to the new format or retire it"
);

/// Migrate one folder. `Ok(false)` when it has nothing to move.
fn migrate(dir: &Path) -> Result<bool, Box<dyn std::error::Error>> {
    if !migrate_energy_out_of_nuclide(dir)? {
        return Ok(false);
    }
    write_energy_ranges(dir)?;
    marker::update(
        dir,
        &[("format_version", serde_json::json!(FORMAT_VERSION))],
    )?;
    Ok(true)
}

fn main() -> ExitCode {
    yamc_convert::folders::run("split_energy", "migrated", migrate)
}
