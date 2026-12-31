//! Constants, the names of nuclides and temperatures, and which reactions are sums of
//! others.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use crate::error::{Error, Result};

/// Boltzmann's constant in eV/K (CODATA 2018).
pub const K_BOLTZMANN: f64 = 8.617333262e-5;

/// eV per MeV.
pub const EV_PER_MEV: f64 = 1.0e6;

/// Chemical symbol by atomic number. Index 0 is the neutron, `n`.
pub const ATOMIC_SYMBOL: [&str; 119] = [
    "n", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// The reactions that are sums of others: of neutrons (ENDF-102 table 14), and of photons
/// with atoms (figure 23.1). The parts are given by the first and the last MT of each run.
const SUMS: [(i32, &[(i32, i32)]); 15] = [
    // All that can happen: elastic scattering, and everything else.
    (1, &[(2, 3)]),
    (
        3,
        &[
            (4, 5),
            (11, 11),
            (16, 17),
            (22, 37),
            (41, 42),
            (44, 45),
            (152, 154),
            (156, 181),
            (183, 190),
            (194, 196),
            (198, 200),
        ],
    ),
    // One neutron out, by the level of the nucleus. Then two of them.
    (4, &[(50, 91)]),
    (16, &[(875, 891)]),
    (18, &[(19, 21), (38, 38)]),
    // No neutron out, with fission and without.
    (27, &[(18, 18), (101, 101)]),
    (
        101,
        &[(102, 117), (155, 155), (182, 182), (191, 193), (197, 197)],
    ),
    // One charged particle out, by the level of the nucleus.
    (103, &[(600, 649)]),
    (104, &[(650, 699)]),
    (105, &[(700, 749)]),
    (106, &[(750, 799)]),
    (107, &[(800, 849)]),
    // Photons: all, pair production, and the photoelectric effect by shell.
    (501, &[(502, 502), (504, 504), (516, 516), (522, 522)]),
    (516, &[(515, 515), (517, 517)]),
    (522, &[(534, 572)]),
];

/// The atomic number of a chemical symbol, e.g. `"Am"` gives 95.
pub fn atomic_number(symbol: &str) -> Option<u32> {
    ATOMIC_SYMBOL
        .iter()
        .position(|&s| s == symbol)
        .map(|z| z as u32)
}

/// The reactions that MT is the sum of, or `None` if it is not a sum.
pub fn sum_rule(mt: i32) -> Option<&'static [i32]> {
    static PARTS: LazyLock<BTreeMap<i32, Vec<i32>>> = LazyLock::new(|| {
        let parts = |runs: &[(i32, i32)]| runs.iter().flat_map(|&(a, b)| a..=b).collect();
        SUMS.iter().map(|&(mt, runs)| (mt, parts(runs))).collect()
    });
    PARTS.get(&mt).map(Vec::as_slice)
}

/// The reactions to add up for MT, of those that there are, which `has` tells. A part that
/// is a sum itself counts as its own parts, if there are any. MT alone if there is nothing
/// to add up.
pub(crate) fn sum_components(mt: i32, has: &impl Fn(i32) -> bool) -> Vec<i32> {
    let of_part = |&part| sum_components(part, has);
    let parts: Vec<i32> = sum_rule(mt)
        .into_iter()
        .flatten()
        .flat_map(of_part)
        .collect();
    if parts.is_empty() && has(mt) {
        return vec![mt];
    }
    parts
}

/// The name of a nuclide as GNDS has it: `gnds_name(95, 242, 1)` is `"Am242_m1"`.
pub fn gnds_name(z: u32, a: u32, m: u32) -> String {
    let symbol = ATOMIC_SYMBOL.get(z as usize).unwrap_or(&"?");
    match m {
        0 => format!("{symbol}{a}"),
        _ => format!("{symbol}{a}_m{m}"),
    }
}

/// Z, A and the isomeric state that a nuclide's name stands for: `"Am242_m1"` is
/// `(95, 242, 1)`.
pub fn zam(name: &str) -> Result<(u32, u32, u32)> {
    let bad = || Error::BadNuclideName {
        name: name.to_string(),
    };
    let number = |digits: &str| match digits.bytes().all(|c| c.is_ascii_digit()) {
        true => digits.parse().map_err(|_| bad()),
        false => Err(bad()),
    };
    let (nuclide, state) = name.split_once("_m").unwrap_or((name, "0"));
    let mass = nuclide.find(|c: char| c.is_ascii_digit()).ok_or_else(bad)?;
    let (symbol, mass) = nuclide.split_at(mass);
    let (a, state) = (number(mass)?, number(state)?);
    if symbol.is_empty() || !symbol.bytes().all(|c| c.is_ascii_alphabetic()) {
        return Err(bad());
    }
    let z = atomic_number(symbol).ok_or_else(|| Error::UnknownElement {
        symbol: symbol.to_string(),
    })?;
    Ok((z, a, state))
}

/// The label of a temperature in kelvin, a whole number: `"294K"` for 293.6 K.
///
/// Halfway between two, it is the even one: 1200.5 K is `"1200K"`. The data files are
/// looked up by these labels, also from Python, which rounds the same way.
pub fn temperature_str(t: f64) -> String {
    format!("{}K", t.round_ties_even() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbols_and_numbers_round_trip() {
        assert_eq!(ATOMIC_SYMBOL[0], "n");
        assert_eq!(ATOMIC_SYMBOL[95], "Am");
        assert_eq!(ATOMIC_SYMBOL[118], "Og");
        for (z, &symbol) in ATOMIC_SYMBOL.iter().enumerate() {
            assert_eq!(atomic_number(symbol), Some(z as u32), "{symbol}");
        }
        assert_eq!(atomic_number("Xx"), None);
    }

    #[test]
    fn gnds_names_round_trip() {
        for (z, a, m, name) in [
            (95, 242, 1, "Am242_m1"),
            (95, 244, 0, "Am244"),
            (1, 1, 0, "H1"),
            (0, 1, 0, "n1"),
        ] {
            assert_eq!(gnds_name(z, a, m), name);
            assert_eq!(zam(name).unwrap(), (z, a, m));
        }
    }

    #[test]
    fn zam_rejects_what_is_not_a_nuclide() {
        for bad in [
            "",
            "Am",
            "242",
            "_m1",
            "Am242_x1",
            "Am242_m",
            "Xx242",
            "Am+242",
            "Am242_m1_m1",
            "Am242_e2",
        ] {
            assert!(zam(bad).is_err(), "{bad:?} should not parse");
        }
    }

    #[test]
    fn sum_rules_are_looked_up_by_mt() {
        assert_eq!(sum_rule(1), Some(&[2, 3][..]));
        assert_eq!(sum_rule(18), Some(&[19, 20, 21, 38][..]));
        assert_eq!(sum_rule(4).unwrap().len(), 42);
        assert_eq!(sum_rule(2), None);
        // Every part of a sum comes after it or is in another sum, so none is its own part.
        for (mt, _) in SUMS {
            assert!(
                !sum_components(mt, &|part| part != mt).contains(&mt),
                "{mt}"
            );
        }
    }

    #[test]
    fn a_sum_is_of_the_parts_there_are() {
        let components = |mt, there: &[i32]| sum_components(mt, &|mt| there.contains(&mt));
        // Levels, and not the sum of them as well.
        assert_eq!(components(1, &[2, 4, 51, 91, 102]), [2, 51, 91, 102]);
        assert_eq!(components(1, &[2, 4, 102]), [2, 4, 102]);
        // A sum that comes without its parts, and one that is not there at all.
        assert_eq!(components(103, &[103]), [103]);
        assert!(components(103, &[2]).is_empty());
        assert_eq!(components(2, &[2]), [2]);
    }

    #[test]
    fn temperatures_are_named_as_the_data_files_name_them() {
        assert_eq!(temperature_str(293.6), "294K");
        assert_eq!(temperature_str(900.0), "900K");
        assert_eq!(temperature_str(294.4), "294K");
        assert_eq!(temperature_str(1200.5), "1200K");
        assert_eq!(temperature_str(1201.5), "1202K");
        assert_eq!(temperature_str(-0.5), "0K");
    }
}
