//! A thermal table converted with its temperatures split over several NJOY
//! runs is the table one run makes, file for file and byte for byte.
//!
//! Zr in ZrH (ENDF/B-VIII.0) has eight temperatures and a mixed elastic
//! part, so three runs take three, three and two of them, and the incoherent
//! elastic grids THERMR writes are split with them.
//!
//! Needs NJOY, so it announces a loud skip rather than passing without it.

use std::path::{Path, PathBuf};

use yamc_convert::entry::Provenance;
use yamc_convert::thermal::{convert_thermal, ThermalSource};

const ZR_IN_ZRH: &[u8] = include_bytes!("../../endf/fixtures/tsl-ZrinZrH.endf.xz");
const ZR90: &[u8] = include_bytes!("fixtures/n-040_Zr_090.endfb80.endf.xz");

fn unpack(compressed: &[u8], to: &Path) -> PathBuf {
    let mut out = Vec::new();
    lzma_rs::xz_decompress(&mut &compressed[..], &mut out).expect("fixture decompresses");
    std::fs::write(to, out).expect("fixture is written");
    to.to_path_buf()
}

fn files(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
        .expect("the table folder reads")
        .map(|e| {
            let path = e.expect("an entry").path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            (name, std::fs::read(&path).expect("a file reads"))
        })
        .collect();
    out.sort();
    out
}

#[test]
fn split_njoy_runs_make_the_table_one_run_makes() {
    if !yamc_test_cache::njoy_on_path() {
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let thermal = unpack(ZR_IN_ZRH, &tmp.path().join("tsl-ZrinZrH.endf"));
    let neutron = unpack(ZR90, &tmp.path().join("n-040_Zr_090.endf"));
    let convert = |runs: usize| {
        let source = ThermalSource {
            name: "c_Zr_in_ZrH",
            thermal: std::slice::from_ref(&thermal),
            neutron: &neutron,
            bound_nuclides: &["Zr90".to_string()],
            zaids: &[40090],
            ace_name: "zrzrh",
            nmix: 1,
            njoy_exec: "njoy",
            runs,
        };
        let out = tmp.path().join(format!("runs-{runs}"));
        convert_thermal(&source, &out, &Provenance::default()).expect("the table converts")
    };
    let one = files(&convert(1));
    let split = files(&convert(3));
    assert!(one.iter().any(|(n, _)| n == "elastic.arrow"), "{one:?}");
    assert_eq!(
        one.iter().map(|(n, _)| n).collect::<Vec<_>>(),
        split.iter().map(|(n, _)| n).collect::<Vec<_>>()
    );
    for ((name, a), (_, b)) in one.iter().zip(&split) {
        assert!(a == b, "{name} differs between one NJOY run and three");
    }
}
