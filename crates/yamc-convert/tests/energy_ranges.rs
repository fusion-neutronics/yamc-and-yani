//! The union energy grids as their own section, one batch per temperature.
//!
//! Two claims, in order of how much they would cost to get wrong:
//!
//! 1. One temperature's batch can be spliced out on its own and read back,
//!    which is the whole point of the index.
//! 2. The real fixture loads through the reader a run uses, and the grid it
//!    hands out at each temperature is the one the section holds.

use std::path::{Path, PathBuf};

use arrow_array::cast::AsArray;
use arrow_array::types::Float64Type;
use arrow_array::RecordBatch;
use arrow_ipc::reader::StreamReader;
use nuclear_data_schema::reaction_ranges::splice_spans;
use yamc_convert::energy_ranges::index_energy;
use yamc_convert::sections::{float_list, strings, write_section_per_row};

fn fixture(nuclide: &str) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../yamc/tests")
        .join(format!("{nuclide}.arrow"));
    dir.join("energy.arrow").exists().then_some(dir)
}

fn range(bytes: &[u8], (off, len): (u64, u64)) -> Vec<u8> {
    bytes[off as usize..(off + len) as usize].to_vec()
}

/// The grids a folder's `energy.arrow` holds, by label.
fn grids_of(dir: &Path) -> Vec<(String, Vec<f64>)> {
    let batch = yamc_nuclide::arrow_helpers::read_arrow_file(&dir.join("energy.arrow")).unwrap();
    (0..batch.num_rows())
        .map(|row| {
            let label = batch
                .column_by_name("temperature")
                .unwrap()
                .as_string::<i32>()
                .value(row)
                .to_string();
            let cell = batch
                .column_by_name("energy_values")
                .unwrap()
                .as_list::<i32>()
                .value(row);
            let grid = cell
                .as_primitive::<Float64Type>()
                .iter()
                .flatten()
                .collect();
            (label, grid)
        })
        .collect()
}

#[test]
fn the_index_names_one_batch_per_temperature() {
    let labels = ["294K", "600K"];
    let grids = vec![vec![1.0e-5, 1.0, 2.0e7], vec![1.0e-5, 2.0, 3.0, 2.0e7]];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("energy.arrow");
    let rows = labels
        .iter()
        .zip(&grids)
        .map(|(label, grid)| vec![strings(&[label.to_string()]), float_list(grid)])
        .collect();
    write_section_per_row(&path, "energy.arrow", rows).unwrap();

    let index = index_energy(&path).unwrap();
    assert_eq!(
        index.temperatures.keys().cloned().collect::<Vec<_>>(),
        vec!["294K".to_string(), "600K".to_string()]
    );
    // Distinct batches, or the index would name the same bytes twice and a
    // single-temperature fetch would be a whole-file fetch wearing a hat.
    assert_ne!(index.temperatures["294K"], index.temperatures["600K"]);

    // And the splice reads back that one grid, which is the claim the whole
    // index exists to support.
    let bytes = std::fs::read(&path).unwrap();
    let spans = index.spans_for(|t| t == "600K");
    let stream = splice_spans(&spans.iter().map(|s| range(&bytes, *s)).collect::<Vec<_>>());
    let batches: Vec<RecordBatch> = StreamReader::try_new(std::io::Cursor::new(stream), None)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(batches.len(), 1, "one temperature is one batch");
    let only = &batches[0];
    assert_eq!(
        only.column_by_name("temperature")
            .unwrap()
            .as_string::<i32>()
            .value(0),
        "600K"
    );
    let cell = only
        .column_by_name("energy_values")
        .unwrap()
        .as_list::<i32>()
        .value(0);
    let got: Vec<f64> = cell
        .as_primitive::<Float64Type>()
        .iter()
        .flatten()
        .collect();
    assert_eq!(got, grids[1]);

    // Each entry carries the sha256 of its bytes, the schema's included.
    for r in std::iter::once(index.schema).chain(index.temperatures.values().copied()) {
        assert_eq!(
            index.sha256[&r],
            yamc_nuclide::storage::release::sha256_hex(&range(&bytes, r))
        );
    }
    assert_eq!(index.sha256.len(), 3);
}

/// The real fixture, end to end through the loader, and the saving measured.
///
/// Self-skips without the downloaded fixtures, like every other test here that
/// needs them.
#[test]
fn the_fe56_fixture_serves_one_temperature_from_its_own_batch() {
    let Some(dir) = fixture("Fe56") else {
        eprintln!("skipping: run scripts/fetch_test_fixtures.py first");
        return;
    };
    let path = dir.join("energy.arrow");
    let index = index_energy(&path).unwrap();
    let whole = std::fs::metadata(&path).unwrap().len();
    let one: u64 = index
        .spans_for(|t| t == "294K")
        .iter()
        .map(|(_, l)| l)
        .sum();
    eprintln!(
        "Fe56 energy.arrow: {whole} bytes for {} grids, {one} bytes for 294K alone ({:.1}x less)",
        index.temperatures.len(),
        whole as f64 / one as f64
    );
    assert!(
        one * 3 < whole,
        "one of {} grids should be a small fraction of the file, got {one} of {whole}",
        index.temperatures.len()
    );

    // nuclide.arrow is metadata now, so the identity of a nuclide is cheap to
    // ask for.
    let meta = std::fs::metadata(dir.join("nuclide.arrow")).unwrap().len();
    eprintln!("Fe56 nuclide.arrow: {meta} bytes");
    assert!(
        meta < 100_000,
        "nuclide.arrow is metadata only and should be small, got {meta} bytes"
    );

    // Through the reader a real run uses: every temperature the file publishes
    // resolves to a grid, at the same lengths the section holds.
    let scope = yamc_nuclide::LoadScope::activation((1..1000).collect());
    let nuclide = yamc_nuclide::nuclide_loader::load_nuclide(&dir, &scope).expect("loads");
    let energy = nuclide.energy.as_ref().expect("energy grids");
    for (label, grid) in grids_of(&dir) {
        let key = label.trim_end_matches('K');
        let loaded = energy
            .get(key)
            .unwrap_or_else(|| panic!("{label} is in energy.arrow and not in the loaded map"));
        assert_eq!(loaded.len(), grid.len(), "{label}: grid length");
        assert_eq!(loaded.first(), grid.first(), "{label}: first point");
        assert_eq!(loaded.last(), grid.last(), "{label}: last point");
    }
}
