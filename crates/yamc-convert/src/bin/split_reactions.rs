//! Rewrite already-converted nuclide folders one record batch per (MT,
//! temperature), and reindex them.
//!
//! A library published one batch per MT makes a client that wants one
//! temperature of one reaction download all six.
//! This rewrites each `{Name}.arrow/reactions.arrow` so every (MT, temperature)
//! is its own batch, copying the cross sections rather than recomputing them,
//! so NJOY does not run again and every value is what it was. `version.json`
//! is then reindexed, since every batch offset moves.
//!
//! The rewrite is staged beside the file and renamed into place, so an
//! interrupted run leaves either the old file or the new one, never a torn
//! one; `version.json` is rewritten the same way. Between the two renames the
//! folder holds a split `reactions.arrow` beside a `version.json` indexing the
//! file it replaced; rerunning this over the folder repairs it, since a file
//! already in this shape rewrites to the same rows and is reindexed after.
//!
//! Publishing the result needs a data-version bump, unlike a plain reindex:
//! every offset moves, so a client still holding the old `version.json` would
//! range-fetch the new object at the old boundaries and splice a stream of the
//! wrong bytes. The bump is what makes a cache evict both objects together.
//!
//! ```text
//! cargo run --release -p yamc-convert --bin split_reactions -- DIR [DIR ...]
//! ```
//!
//! Each DIR either is a `{Name}.arrow` folder or holds them. A folder with no
//! `reactions.arrow` (a photon element) is skipped.
//!
//! `--data-version VERSION` additionally stamps `data_version` on every folder
//! walked, skipped ones included. That is the field a cache compares against
//! the origin's to decide whether to refetch, so a release wants one value
//! across the whole tree: a folder left on the previous stamp is one no client
//! will refetch. Photon elements need it as much as the nuclides do, which is
//! why the stamp is not tied to whether there was anything to split.

use std::path::Path;
use std::process::ExitCode;

use yamc_convert::reaction_ranges::write_reaction_ranges;
use yamc_convert::reactions::rewrite_per_temperature;

/// Rewrite one folder's `reactions.arrow` and reindex it. `Ok(false)` when
/// the folder has no reactions table.
fn split(dir: &Path) -> Result<bool, Box<dyn std::error::Error>> {
    let reactions = dir.join("reactions.arrow");
    if !reactions.exists() {
        return Ok(false);
    }
    let staged = dir.join("reactions.arrow.tmp");
    rewrite_per_temperature(&reactions, &staged)?;
    std::fs::rename(&staged, &reactions)?;
    write_reaction_ranges(dir)?;
    Ok(true)
}

fn main() -> ExitCode {
    yamc_convert::folders::run("split_reactions", "split", split)
}
