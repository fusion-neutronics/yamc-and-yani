//! A thermal evaluation whose later temperatures are copies of its first
//! (JEFF-4.0's T+1 K records) is handed to NJOY cut to its first temperature,
//! so THERMR, which takes any coherent elastic LIST within `temp/1000 + 5` K
//! of the temperature asked for, cannot use the copy in its place.
//!
//! NJOY runs for real here: the table it makes has the first temperature
//! alone, and the evaluation file is left as it was.

use std::path::{Path, PathBuf};

use yamc_convert::entry::Provenance;
use yamc_convert::thermal::{convert_thermal, inspect_thermal, ThermalSource};

/// JEFF-4.0's Zr90 in Zircaloy-4 at 350 K, cut to three betas, with a 351 K
/// copy after every TAB1.
const ZY4_350K: &[u8] = include_bytes!("../../endf/fixtures/tsl-Zr90inZy4-350K.jeff40.endf.xz");
/// The principal atom's neutron evaluation, which THERMR adds the law to.
const ZR90: &[u8] = include_bytes!("fixtures/n-040_Zr_090.endfb80.endf.xz");

fn unpack(compressed: &[u8], to: &Path) -> PathBuf {
    let mut out = Vec::new();
    lzma_rs::xz_decompress(&mut &compressed[..], &mut out).expect("fixture decompresses");
    std::fs::write(to, out).expect("fixture is written");
    to.to_path_buf()
}

#[test]
fn njoy_is_handed_the_first_temperature_only() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let thermal = unpack(ZY4_350K, &tmp.path().join("tsl_Zr90_Zy4_350K.jeff"));
    let neutron = unpack(ZR90, &tmp.path().join("n-040_Zr_090.endf"));
    let source = ThermalSource {
        name: "c_Zr90_in_Zy4",
        thermal: std::slice::from_ref(&thermal),
        neutron: &neutron,
        bound_nuclides: &["Zr90".to_string()],
        zaids: &[40090],
        ace_name: "zr90z",
        nmix: 1,
        threads: 1,
        runs: 1,
    };

    let dir = convert_thermal(&source, &tmp.path().join("out"), &Provenance::default())
        .expect("the table converts");
    let summary = inspect_thermal(&dir).expect("the table reads");
    assert_eq!(
        summary.temperatures,
        ["350K"],
        "NJOY was asked for the copy"
    );

    // The evaluation file itself is untouched: its 351 K copy is still there.
    let original = endf::Material::from_file(&thermal).expect("the fixture reads");
    let coherent = original.mf7_mt2().unwrap().coherent.as_ref().unwrap();
    assert_eq!(coherent.others.len(), 1);
}
