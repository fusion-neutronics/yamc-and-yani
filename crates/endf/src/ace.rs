//! The tables of an ACE file, as its specification describes them (LA-UR-19-29016,
//! chapter 2).
//!
//! NJOY writes a nuclide's processed data as an ACE table: a header, which gives the
//! places of its parts, and one long array that holds them. This reads the text form
//! (type 1). [`crate::IncidentNeutron`] and [`crate::ThermalScattering`] are what the two
//! kinds of table this crate knows mean.

use std::path::Path;
use std::str::{FromStr, Lines};

use crate::ace_blocks::bad;
use crate::data::{EV_PER_MEV, K_BOLTZMANN};
use crate::error::Result;

/// The class of a table, which the last letter of its name gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableType {
    /// `c`: neutrons of any energy on a nuclide.
    NeutronContinuous,
    /// `t`: thermal neutrons on a material.
    ThermalScattering,
    /// Any other, which this crate does not read.
    Other(char),
}

/// One table.
///
/// The specification counts the elements of NXS, JXS and XSS from one, so each of them has
/// a zero in front here, and can be indexed as the specification does.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    /// The identifier, e.g. `"92235.70c"`.
    pub name: String,
    pub atomic_weight_ratio: f64,
    /// Temperature in MeV, as the file has it.
    pub kt: f64,
    /// The 16 pairs of a ZA and an atomic weight ratio (IZAW). Thermal tables have the
    /// nuclides they are for here.
    pub pairs: Vec<(i64, f64)>,
    /// How much there is of each part.
    pub nxs: Vec<i64>,
    /// Where in XSS each part is.
    pub jxs: Vec<i64>,
    pub xss: Vec<f64>,
}

impl Table {
    /// The class of the table.
    pub fn data_type(&self) -> Result<TableType> {
        match self.name.chars().last() {
            Some('c') => Ok(TableType::NeutronContinuous),
            Some('t') => Ok(TableType::ThermalScattering),
            Some(class) if class.is_ascii_alphabetic() => Ok(TableType::Other(class)),
            _ => Err(bad(format!(
                "a table named {:?}, without a class",
                self.name
            ))),
        }
    }

    /// The nuclide the table is for: Z, A and the isomeric state.
    ///
    /// The name starts with 1000 Z + A. An isomeric state is given in one of three ways,
    /// all of which are read:
    /// - 1000000 S is added (the SZAID of newer tables).
    /// - 300 + 100 S is added to A (MCNP).
    /// - 100 S is added to A (NNDC).
    ///
    /// No nuclide has more than 3 Z nucleons once Z is above 1, which tells how many
    /// hundreds were added. In MCNP's tables the numbers of Am-242 and its first isomeric
    /// state are swapped, in both of the first two ways.
    pub fn nuclide(&self) -> Result<(u32, u32, u32)> {
        let unknown = || bad(format!("a table named {:?}, not for a nuclide", self.name));
        let number = self.name.split('.').next().unwrap_or_default();
        let number: u32 = number.parse().map_err(|_| unknown())?;
        let (state, za) = (number / 1_000_000, number % 1_000_000);
        let (z, a) = (za / 1000, za % 1000);
        let added = a.saturating_sub((3 * z).max(3)).div_ceil(100);
        if z == 0 || a < 100 * added {
            return Err(unknown());
        }
        let state = state + if added > 3 { added - 3 } else { added };
        Ok(match (z, a - 100 * added, state, number) {
            (95, 242, 0, 95242) => (95, 242, 1),
            (95, 242, 1, 95642 | 1_095_242) => (95, 242, 0),
            (z, a, state, _) => (z, a, state),
        })
    }

    /// Temperature in kelvin.
    pub fn temperature(&self) -> f64 {
        self.kt * EV_PER_MEV / K_BOLTZMANN
    }
}

/// The number a word is. A number with an exponent of three digits has no room for the
/// letter in front of it, so `1.234567-120` is one too.
fn real(word: &str) -> Option<f64> {
    word.parse().ok().or_else(|| {
        let (number, exponent) = word.split_at(word.rfind(['+', '-'])?);
        format!("{number}e{exponent}").parse().ok()
    })
}

/// The number a word is, or an error that says which one is not.
fn number<T>(word: Option<&str>, read: impl Fn(&str) -> Option<T>) -> Result<T> {
    let word = word.unwrap_or_default();
    read(word).ok_or_else(|| bad(format!("{word:?} where a number should be")))
}

/// The lines of an ACE file, from which its tables are taken one after the other.
struct AceFile<'a> {
    lines: Lines<'a>,
}

impl<'a> AceFile<'a> {
    fn line(&mut self) -> Result<&'a str> {
        self.lines
            .next()
            .ok_or_else(|| bad("the file ends in the middle of a table"))
    }

    /// The words of the next `n` lines, of which there have to be `count`.
    fn words(&mut self, n: usize, count: usize, what: &str) -> Result<Vec<&'a str>> {
        let mut words = Vec::with_capacity(count);
        for _ in 0..n {
            words.extend(self.line()?.split_whitespace());
        }
        if words.len() != count {
            let found = words.len();
            return Err(bad(format!("{found} numbers in {what}, which has {count}")));
        }
        Ok(words)
    }

    /// An array of whole numbers, eight to a line, with a zero in front.
    fn integers(&mut self, count: usize, what: &str) -> Result<Vec<i64>> {
        let words = self.words(count / 8, count, what)?.into_iter();
        let numbers = words.map(|word| number(Some(word), |w| i64::from_str(w).ok()));
        [Ok(0)].into_iter().chain(numbers).collect()
    }

    /// The next table, or `None` at the end of the file.
    fn table(&mut self) -> Result<Option<Table>> {
        let Some(first) = self.lines.by_ref().find(|line| !line.trim().is_empty()) else {
            return Ok(None);
        };
        let mut words = first.split_whitespace();
        let mut name = words.next().unwrap_or_default();
        // The older of the two openings starts with the name of the table, which ends with
        // the letter of its class. The newer one has a version there, and the name after it.
        let versioned = name.ends_with(|c: char| c.is_ascii_digit());
        if versioned {
            name = words.next().unwrap_or_default();
            words = self.line()?.split_whitespace();
        }
        let atomic_weight_ratio = number(words.next(), real)?;
        let kt = number(words.next(), real)?;
        // The date, if there is one, and then the number of lines of comment, which can
        // hold an opening of the older kind. That kind always has one line of comment.
        let comment = if versioned {
            number(words.last(), |word| usize::from_str(word).ok())?
        } else {
            1
        };
        for _ in 0..comment {
            self.line()?;
        }

        let words = self.words(4, 32, "IZAW")?;
        let pair = |pair: &[&str]| {
            let za = number(Some(pair[0]), |word| i64::from_str(word).ok())?;
            Ok((za, number(Some(pair[1]), real)?))
        };
        let pairs = words.chunks(2).map(pair).collect::<Result<_>>()?;
        let nxs = self.integers(16, "NXS")?;
        let jxs = self.integers(32, "JXS")?;

        let length = usize::try_from(nxs[1]).map_err(|_| bad("an XSS of negative length"))?;
        let mut xss = Vec::with_capacity(length + 1);
        xss.push(0.0);
        for _ in 0..length.div_ceil(4) {
            for word in self.line()?.split_whitespace() {
                xss.push(number(Some(word), real)?);
            }
        }
        if xss.len() != length + 1 {
            let found = xss.len() - 1;
            return Err(bad(format!(
                "{found} numbers in the XSS of {name}, which has {length}"
            )));
        }
        Ok(Some(Table {
            name: name.to_string(),
            atomic_weight_ratio,
            kt,
            pairs,
            nxs,
            jxs,
            xss,
        }))
    }
}

/// Every table in the text of an ACE file.
pub fn tables_from_str(text: &str) -> Result<Vec<Table>> {
    let lines = text.lines();
    let mut file = AceFile { lines };
    std::iter::from_fn(|| file.table().transpose()).collect()
}

/// Every table in an ACE file.
pub fn get_tables(path: impl AsRef<Path>) -> Result<Vec<Table>> {
    tables_from_str(&std::fs::read_to_string(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const THERMAL: &[u8] = include_bytes!("../fixtures/synthetic-thermal.ace.xz");

    /// A table with nothing but a name.
    fn named(name: &str) -> Table {
        Table {
            name: name.to_string(),
            atomic_weight_ratio: 1.0,
            kt: 0.0,
            pairs: Vec::new(),
            nxs: Vec::new(),
            jxs: Vec::new(),
            xss: Vec::new(),
        }
    }

    #[test]
    fn a_name_gives_the_nuclide_in_every_scheme() {
        for (name, nuclide) in [
            ("1001.00c", (1, 1, 0)),
            ("1003.00c", (1, 3, 0)),
            ("2006.00c", (2, 6, 0)),
            ("3006.01c", (3, 6, 0)),
            ("92235.710nc", (92, 235, 0)),
            ("94238.70c", (94, 238, 0)),
            // MCNP's isomers: Co-58m, Ag-110m, U-235m and Hf-178m2.
            ("27458.80c", (27, 58, 1)),
            ("47510.80c", (47, 110, 1)),
            ("92635.80c", (92, 235, 1)),
            ("72678.80c", (72, 178, 2)),
            // NNDC's.
            ("47210.00c", (47, 110, 1)),
            ("95342.00c", (95, 242, 1)),
            // By SZAID.
            ("1047110.800nc", (47, 110, 1)),
            ("2072178.800nc", (72, 178, 2)),
            // The two that are swapped, and one that is not.
            ("95242.80c", (95, 242, 1)),
            ("95642.80c", (95, 242, 0)),
            ("1095242.800nc", (95, 242, 0)),
            ("95644.80c", (95, 244, 1)),
        ] {
            assert_eq!(named(name).nuclide().unwrap(), nuclide, "{name}");
        }
        for name in ["lwtr.10t", "", "242.00c", "1.00c"] {
            assert!(named(name).nuclide().is_err(), "{name}");
        }
    }

    #[test]
    fn a_name_ends_with_the_class_of_the_table() {
        let class = |name| named(name).data_type();
        assert_eq!(class("92235.70c").unwrap(), TableType::NeutronContinuous);
        assert_eq!(class("1001.710nc").unwrap(), TableType::NeutronContinuous);
        assert_eq!(class("k.01t").unwrap(), TableType::ThermalScattering);
        assert_eq!(class("1000.12p").unwrap(), TableType::Other('p'));
        assert!(class("92235.70").is_err());
    }

    #[test]
    fn a_number_can_have_an_exponent_without_its_letter() {
        for (word, value) in [
            ("1.5", 1.5),
            ("-2.5E-3", -2.5e-3),
            ("1.234567-120", 1.234567e-120),
            ("-9.8+100", -9.8e100),
            // Below what a normal f64 can hold, which some TENDL-2025 tables have.
            ("6.10562372605-318", 6.10562372605e-318),
            ("-6.10562372605-318", -6.10562372605e-318),
            ("9.99999999999-323", 1.0e-322),
        ] {
            assert_eq!(real(word), Some(value), "{word}");
        }
        for word in ["banana", "", "-", "1.5-", "1-2-3"] {
            assert_eq!(real(word), None, "{word}");
        }
    }

    /// The lines of a file with one table, with some of them changed.
    fn with_lines(change: impl Fn(&mut Vec<String>)) -> Result<Vec<Table>> {
        let text = crate::testdata::text(THERMAL);
        let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
        change(&mut lines);
        tables_from_str(&lines.join("\n"))
    }

    /// The names of some thermal tables are one letter and a dot, like a version starts.
    #[test]
    fn a_table_can_be_named_for_one_letter() {
        let original = with_lines(|_| {}).unwrap();
        let renamed = with_lines(|lines| {
            assert!(lines[0].starts_with("  cont.10t"));
            lines[0] = lines[0].replacen("  cont.10t", "     k.01t", 1);
        })
        .unwrap();
        assert_eq!(renamed[0].name, "k.01t");
        assert_eq!(renamed[0].xss, original[0].xss);
    }

    /// The newer opening goes before all of the older table, whose first two lines are then
    /// its comment, or in place of those two lines.
    #[test]
    fn both_openings_give_the_same_table() {
        let original = with_lines(|_| {}).unwrap();
        for old_opening in [2, 0] {
            let versioned = with_lines(|lines| {
                let words: Vec<String> = lines[0].split_whitespace().map(str::to_string).collect();
                lines.drain(..2 - old_opening);
                let first = format!("2.0.1 {:>24} a library", words[0]);
                let second = format!("{} {} 2018-05-02 {old_opening:4}", words[1], words[2]);
                lines.splice(..0, [first, second]);
            })
            .unwrap();
            assert_eq!(versioned, original);
        }
    }

    #[test]
    fn a_file_has_its_tables_in_order() {
        let text = crate::testdata::text(THERMAL);
        // A second file at the end of the first, and empty lines after both.
        let tables = tables_from_str(&format!("{text}\n{text}\n\n")).unwrap();
        let names: Vec<&str> = tables.iter().map(|t| t.name.as_str()).collect();
        let once = ["cont.10t", "disc.10t", "mixd.10t"];
        assert_eq!(names, [once, once].concat());
        assert_eq!(tables[..3], tables[3..]);
        assert_eq!(tables_from_str("").unwrap(), []);
    }

    #[test]
    fn a_table_that_is_not_whole_is_refused() {
        let error = |change: &dyn Fn(&mut Vec<String>)| with_lines(change).unwrap_err().to_string();
        let short = error(&|lines| {
            lines.pop();
        });
        assert!(short.contains("ends in the middle"), "{short}");
        let missing = error(&|lines| lines[7].truncate(63));
        assert!(missing.contains("15 numbers in NXS"), "{missing}");
        let bad = error(&|lines| lines[12] = lines[12].replacen('.', "?", 1));
        assert!(bad.contains("where a number should be"), "{bad}");
    }
}
