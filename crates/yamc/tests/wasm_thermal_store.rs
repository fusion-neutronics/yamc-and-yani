//! A thermal scattering table filled into the in-memory store the way the
//! browser fetcher fills it, run on the native target.
//!
//! `fetchNuclearData` fetches a table's `version.json` and `thermal.arrow`
//! whole, then its per-temperature sections as the byte ranges of the
//! temperatures the materials read, registered under `/thermal/<name>.arrow`.
//! This does the same from a table converted here (ENDF/B-VIII.1 SiO2 with a
//! stand-in ACE), and checks the loader reads the same table from the store
//! as from the whole folder on disk, having fetched a fraction of its bytes.
//!
//! Runs as part of `cargo test -p yamc --features wasm-test`.

#![cfg(all(feature = "wasm", not(target_arch = "wasm32")))]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use endf::njoy::ThermrIncoherentGrid;
use endf::{Material, ThermalAce, ThermalScattering};
use nuclear_data_schema::reaction_ranges::splice_spans;
use yamc::wasm::fetch_plan::{plan_thermal_sections, thermal_store_dir, THERMAL_STORE_ROOT};
use yamc::wasm::simulation_wasm::WasmSimulation;
use yamc_convert::entry::Provenance;
use yamc_convert::thermal::{write_version, Prepared};
use yamc_nuclide::thermal_scattering::{
    labels_for_temperature, load_thermal, read_thermal_from_arrow, thermal_temperatures,
};

const SIO2: &[u8] = include_bytes!("../../endf/fixtures/tsl-SiO2-beta.endf.xz");
const SYNTHETIC: &[u8] = include_bytes!("../../endf/fixtures/synthetic-thermal.ace.xz");
const NAME: &str = "c_Test";

fn xz(bytes: &[u8]) -> String {
    let mut out = Vec::new();
    lzma_rs::xz_decompress(&mut std::io::BufReader::new(bytes), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

/// SiO2's law with the synthetic ACE at each of its temperatures, written as
/// the converter publishes it.
fn table(tmp: &Path) -> PathBuf {
    let law = ThermalScattering::from_endf(&Material::from_str(&xz(SIO2)).unwrap()).unwrap();
    let ace = endf::ace::tables_from_str(&xz(SYNTHETIC), None).unwrap();
    let aces = law
        .temperatures
        .iter()
        .map(|&t| {
            let mut table = ace[0].clone();
            table.kt = endf::data::K_BOLTZMANN * t / 1e6;
            ThermalAce::from_ace(&table).unwrap()
        })
        .collect();
    let grids: Vec<ThermrIncoherentGrid> = Vec::new();
    let prepared = Prepared::new(
        NAME,
        &["Si28".into()],
        "t.endf",
        1,
        vec![law],
        vec![aces],
        vec![grids],
    )
    .unwrap();
    let dir = tmp.join(format!("{NAME}.arrow"));
    prepared.write(&dir).unwrap();
    write_version(
        &dir,
        &Provenance {
            library: "test".into(),
            data_version: "2026-12-14".into(),
            created_utc: "now".into(),
            ..Default::default()
        },
    )
    .unwrap();
    dir
}

#[test]
fn a_ranged_thermal_table_in_the_store_loads_as_the_whole_one_does() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = table(tmp.path());
    let available = thermal_temperatures(&dir).unwrap();
    assert!(available.len() > 1, "the fixture has {available:?}");
    // The material on the second table, so the first is never fetched.
    let kelvin = available[1].1;
    let wanted: BTreeSet<String> = labels_for_temperature(&available, kelvin)
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(wanted.len(), 1);

    let sim = WasmSimulation::new();
    let store = thermal_store_dir(NAME);
    for name in ["version.json", "thermal.arrow"] {
        sim.add_file(
            format!("{store}/{name}"),
            std::fs::read(dir.join(name)).unwrap(),
        );
    }
    let version: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("version.json")).unwrap()).unwrap();
    let (mut ranged, mut whole) = (0, 0);
    for section in plan_thermal_sections(&version, &wanted).unwrap() {
        let path = dir.join(section.name);
        if !path.is_file() {
            assert!(!section.required, "{}", section.name);
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let spans = section
            .spans
            .expect("every section of this table is ranged");
        let bodies: Vec<Vec<u8>> = spans
            .iter()
            .map(|&(at, len)| bytes[at as usize..(at + len) as usize].to_vec())
            .collect();
        ranged += bodies.iter().map(Vec::len).sum::<usize>();
        whole += bytes.len();
        sim.add_file(format!("{store}/{}", section.name), splice_spans(&bodies));
    }
    assert!(ranged < whole, "fetched {ranged} of {whole} bytes");

    // Through the storage backend, from the root a pinned material reads.
    let from_store = load_thermal(THERMAL_STORE_ROOT, NAME, kelvin).unwrap();
    let labels: Vec<String> = wanted.into_iter().collect();
    let from_disk = {
        // The disk is read through the same backend, so swap it back.
        yamc_nuclide::storage::set_storage(Box::new(yamc_nuclide::storage::NativeStorage));
        read_thermal_from_arrow(&dir, Some(&labels)).unwrap()
    };
    assert_eq!(from_store, from_disk);
}
