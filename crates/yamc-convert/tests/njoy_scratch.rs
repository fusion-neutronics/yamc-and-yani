//! Where NJOY's tapes go during an ENDF conversion, and what is left behind.
//!
//! One evaluation's NJOY tapes can run to hundreds of MB, so they go in a
//! hidden directory inside the output directory, not in the system temporary
//! directory, which on many build machines is a small tmpfs or under a
//! per-user quota. The conversion removes that directory however it ends
//! (`endf::njoy::Scratch`, whose own tests cover an early return and a
//! panic), so only the nuclide's folder is left.

use std::path::{Path, PathBuf};

use yamc_convert::entry::{convert_neutron_xs, Provenance, Source};

const LI6_ENDF: &[u8] = include_bytes!("../../endf/fixtures/n-003_Li_006_trimmed.endf.xz");

fn unpack(compressed: &[u8], to: &Path) -> PathBuf {
    let mut out = Vec::new();
    lzma_rs::xz_decompress(&mut &compressed[..], &mut out).expect("fixture decompresses");
    std::fs::write(to, out).expect("fixture is written");
    to.to_path_buf()
}

/// What a directory holds, sorted.
fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("the output directory exists")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn a_conversion_leaves_only_the_nuclide_in_the_output_directory() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let evaluation = unpack(LI6_ENDF, &tmp.path().join("n-003_Li_006.endf"));
    let out = tmp.path().join("neutron");

    let dir = convert_neutron_xs(
        &Source::Endf {
            path: &evaluation,
            temperatures: vec![293.6],
            threads: 1,
        },
        &out,
        &Provenance::default(),
        false,
    )
    .expect("NJOY converts the evaluation");

    assert_eq!(dir, out.join("Li6.arrow"));
    assert_eq!(entries(&out), ["Li6.arrow"]);
}
