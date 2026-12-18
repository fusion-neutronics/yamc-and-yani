//! An MF=9 list that splits its reaction evenly at the bottom of its grid,
//! where the evaluation's own split above says otherwise, is written holding
//! that split below it, and listed. JEFF-4.0's Ta181 (n,gamma) is the case:
//! 0.5 to Ta182 and 0.5 to its 16-minute isomer up to thermal, 2.4e-5 to the
//! isomer from 1 keV.

use endf::radionuclide_production::ISOMER_ENERGY_TOLERANCE;
use endf::Material;
use yani_convert::branching::{
    extract_branching, BranchingRow, BranchingStats, DEFAULT_LINEARIZE_TOL,
};

/// The Ta181 file is JEFF-4.0's with MF=1, MF=3 MT=1 and 102, and MF=8 and 9
/// MT=102 kept; the Ta182 isomers are JEFF-4.0's decay records.
macro_rules! local_fixture {
    ($name:literal) => {
        include_bytes!(concat!("fixtures/", $name))
    };
}

fn text(compressed: &[u8]) -> String {
    let mut out = Vec::new();
    lzma_rs::xz_decompress(&mut &compressed[..], &mut out).expect("fixture decompresses");
    String::from_utf8(out).expect("fixture is UTF-8")
}

fn extract(neutron: &str, decay: &[&[u8]]) -> (Vec<BranchingRow>, BranchingStats) {
    let decay: Vec<Material> = decay
        .iter()
        .map(|compressed| Material::from_str(&text(compressed)).expect("decay parses"))
        .collect();
    let extracted = extract_branching(
        &[Material::from_str(neutron).expect("neutron evaluation parses")],
        &decay,
        ISOMER_ENERGY_TOLERANCE,
        DEFAULT_LINEARIZE_TOL,
    )
    .expect("branching extracts");
    (extracted.rows, extracted.stats)
}

fn capture(rows: &[BranchingRow], target: &str) -> Vec<f64> {
    rows.iter()
        .find(|r| r.reaction == "(n,gamma)" && r.target == target)
        .unwrap_or_else(|| panic!("no (n,gamma) -> {target} row"))
        .values
        .clone()
}

/// TENDL-2025's Nb93 with the first data line of each MF=9 MT=102 state
/// replaced as `lines` says: the line as the file has it, and what to put
/// there.
fn nb93(lines: &[(&str, &str)]) -> (Vec<BranchingRow>, BranchingStats) {
    let mut nb93 = text(local_fixture!("n-041_Nb_093_tendl-2025_trimmed.endf.xz"));
    for (from, to) in lines {
        assert_eq!(nb93.matches(from).count(), 1, "{from} is not in Nb93 once");
        nb93 = nb93.replacen(from, to, 1);
    }
    extract(
        &nb93,
        &[
            local_fixture!("dec-041_Nb_092m1.endf.xz"),
            local_fixture!("dec-041_Nb_093m1.endf.xz"),
            local_fixture!("dec-041_Nb_094m1.endf.xz"),
        ],
    )
}

/// JEFF-4.0's own Ta181 capture list is written holding its 1 keV split below
/// 1 keV, the isomer matched to its 519.6 keV level, and listed.
#[test]
fn jeff40_ta181_capture_holds_its_1_kev_split() {
    let (rows, stats) = extract(
        &text(local_fixture!("n-073_Ta_181_jeff-4.0_trimmed.endf.xz")),
        &[
            local_fixture!("dec-073_Ta_182m1.jeff40.endf.xz"),
            local_fixture!("dec-073_Ta_182m2.jeff40.endf.xz"),
        ],
    );
    assert_eq!(
        capture(&rows, "Ta182")[..4],
        [0.9999762, 0.9999762, 0.9999762, 0.9999736]
    );
    assert_eq!(
        capture(&rows, "Ta182_m2")[..4],
        [2.361595e-5, 2.361595e-5, 2.361595e-5, 2.578456e-5]
    );
    assert_eq!(
        stats.even_split_placeholders,
        [
            "Ta181 MT102 (n,gamma) MF=9 -> Ta182: LFS 0, 29 each 1/2 from 1.0000e-5 to 2.5300e-2 eV, \
             held at the evaluation's own split at 1.0000e3 eV (LFS 0 9.9998e-1, LFS 29 2.3616e-5)"
        ]
    );
}

/// Nb93's capture list as TENDL-2025 gives it, computed from the bottom of the
/// grid with 0.5 each only from 30 MeV up, is written as given.
#[test]
fn a_list_computed_from_the_bottom_is_written_as_evaluated() {
    let (rows, stats) = nb93(&[]);
    assert!(
        stats.even_split_placeholders.is_empty(),
        "{:?}",
        stats.even_split_placeholders
    );
    assert_eq!(
        capture(&rows, "Nb94_m1")[..3],
        [0.4258612, 0.4258611, 0.4258612]
    );
}

/// An even split the evaluation's own split stays near, 0.5 each under
/// TENDL's 0.574 and 0.426, is the evaluation's to give and is kept.
#[test]
fn an_even_split_near_the_computed_one_is_kept() {
    let (rows, stats) = nb93(&[
        (
            " 1.000000-5 5.741388-1 2.530000-2 5.741387-1 1.000000+0 5.741389-1",
            " 1.000000-5 5.000000-1 2.530000-2 5.000000-1 1.000000+0 5.741389-1",
        ),
        (
            " 1.000000-5 4.258612-1 2.530000-2 4.258611-1 1.000000+0 4.258612-1",
            " 1.000000-5 5.000000-1 2.530000-2 5.000000-1 1.000000+0 4.258612-1",
        ),
    ]);
    assert!(stats.even_split_placeholders.is_empty());
    assert_eq!(capture(&rows, "Nb94_m1")[..3], [0.5, 0.5, 0.4258612]);
}
