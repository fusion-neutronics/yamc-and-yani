//! The records of an ENDF-6 file (ENDF-102 section 0.6).
//!
//! A line is six fields of eleven columns, then the material (MAT), file (MF) and
//! section (MT) it belongs to, which [`crate::material`] reads. A record is one such
//! line, or one and the lines of numbers it says there are.

use std::str::Lines;

use crate::error::{Error, Result};
use crate::function::{Tabulated1D, Tabulated2D};

/// The columns of a field.
const WIDTH: usize = 11;

/// Columns `start` to `end` of a line, as far as it goes: blanks at the end of a line
/// are often left out.
///
/// Columns are characters. On an ASCII line, which is every line the format
/// itself writes, they are bytes too. A line with another character, such as
/// a Latin-1 byte in a description that `read_text` decoded as one character,
/// is counted in characters, so the "è" in "Bruyères" (two bytes in a `str`)
/// does not push MAT, MF and MT one column right of where they are.
#[inline]
pub fn field(line: &str, start: usize, end: usize) -> &str {
    if line.is_ascii() {
        &line[start.min(line.len())..end.min(line.len())]
    } else {
        let at = |column| {
            let mut characters = line.char_indices();
            characters.nth(column).map_or(line.len(), |(at, _)| at)
        };
        &line[at(start)..at(end)]
    }
}

/// The number in a floating-point field, or `None` if there is something else in it.
///
/// The exponent can be without its letter, as in `-1.23481+10`. Spaces mean nothing, and
/// a field of only spaces is zero. The format does not allow the letter `d` for the
/// exponent, but some files have it.
pub fn real(field: &str) -> Option<f64> {
    // Each sign can need a letter in front of it.
    let mut text = [0; 2 * WIDTH];
    let mut n = 0;
    for c in field.bytes().take(WIDTH).filter(|&c| c != b' ') {
        let c = if matches!(c, b'E' | b'd' | b'D') {
            b'e'
        } else {
            c
        };
        if matches!(c, b'+' | b'-') && n > 0 && text[n - 1] != b'e' {
            text[n] = b'e';
            n += 1;
        }
        text[n] = c;
        n += 1;
    }
    if n == 0 {
        return Some(0.0);
    }
    let number: f64 = std::str::from_utf8(&text[..n]).ok()?.parse().ok()?;
    number.is_finite().then_some(number)
}

/// The number in an integer field, zero if it is blank, or `None` if there is something
/// else in it.
pub fn integer(field: &str) -> Option<i64> {
    match field.trim() {
        "" => Some(0),
        number => number.parse().ok(),
    }
}

/// The six fields of a CONT record.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Cont {
    pub c1: f64,
    pub c2: f64,
    pub l1: i64,
    pub l2: i64,
    pub n1: i64,
    pub n2: i64,
}

/// A HEAD record, the first of a section: a CONT record that starts with ZA and AWR.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Head {
    pub za: i64,
    pub awr: f64,
    pub l1: i64,
    pub l2: i64,
    pub n1: i64,
    pub n2: i64,
}

/// A LIST record: six fields, of which N1 is the number of values, and the values.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ListRecord {
    pub cont: Cont,
    pub values: Vec<f64>,
}

/// A TAB1 record: a function in a table, and four other fields.
#[derive(Debug, Clone, PartialEq)]
pub struct Tab1 {
    pub c1: f64,
    pub c2: f64,
    pub l1: i64,
    pub l2: i64,
    pub table: Tabulated1D,
}

/// A TAB2 record: how to interpolate between the N2 records that follow it.
#[derive(Debug, Clone, PartialEq)]
pub struct Tab2 {
    pub cont: Cont,
    pub table: Tabulated2D,
}

/// One line of an INTG record, exactly as written.
///
/// `ii` and `jj` are the 1-based row and first column the format puts at the
/// start of the line, and `kij` holds every packed correlation field on it,
/// blanks included as zero. The field at position `n` belongs to column
/// `jj + n`; fields at or past the diagonal (`jj + n >= ii`) are padding the
/// format tells a reader to ignore, but they are kept here all the same.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IntgLine {
    pub ii: i64,
    pub jj: i64,
    pub kij: Vec<i64>,
}

/// The layout of one INTG line for each NDIGIT, from the FORMAT statements in
/// ENDF-102 section 32.2.3: fields per line, the column the first starts at,
/// and the width of each.
fn intg_layout(ndigit: i64) -> Result<(usize, usize, usize)> {
    match ndigit {
        2 => Ok((18, 11, 3)),
        3 => Ok((13, 11, 4)),
        4 => Ok((11, 11, 5)),
        5 => Ok((9, 11, 6)),
        // The one layout with no blank column after JJ.
        6 => Ok((8, 10, 7)),
        _ => Err(Error::BadNdigit { ndigit }),
    }
}

/// The first and second of each pair of values.
fn unzip<T: Copy>(values: &[T]) -> (Vec<T>, Vec<T>) {
    let (pairs, _) = values.as_chunks::<2>();
    pairs.iter().map(|&[first, second]| (first, second)).unzip()
}

/// Field `n` of a line, from 0 to 5.
fn number<T>(line: &str, n: usize, read: impl Fn(&str) -> Option<T>) -> Result<T> {
    let text = field(line, WIDTH * n, WIDTH * (n + 1));
    read(text).ok_or_else(|| Error::BadNumber {
        field: text.to_string(),
        line: line.to_string(),
    })
}

/// Reads the records of one section, in order.
pub struct Reader<'a> {
    lines: Lines<'a>,
}

impl<'a> Reader<'a> {
    pub fn new(text: &'a str) -> Self {
        Reader {
            lines: text.lines(),
        }
    }

    /// How many lines are left.
    pub fn remaining(&self) -> usize {
        self.lines.clone().count()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.clone().next().is_none()
    }

    fn line(&mut self, expected: &'static str) -> Result<&'a str> {
        self.lines.next().ok_or(Error::UnexpectedEof { expected })
    }

    /// The lines of `count` numbers, six to a line.
    fn numbers<T>(
        &mut self,
        count: i64,
        read: impl Fn(&str) -> Option<T>,
        expected: &'static str,
    ) -> Result<Vec<T>> {
        let mut left = count.max(0) as usize;
        let mut numbers = Vec::new();
        while left > 0 {
            let line = self.line(expected)?;
            // A count can be wrong, so only what is there takes memory.
            if numbers.is_empty() {
                numbers.reserve(left.min(1 << 16));
            }
            let here = left.min(6);
            for n in 0..here {
                numbers.push(number(line, n, &read)?);
            }
            left -= here;
        }
        Ok(numbers)
    }

    /// The text of a TEXT record.
    pub fn text_record(&mut self) -> Result<&'a str> {
        Ok(field(self.line("a TEXT record")?, 0, 6 * WIDTH))
    }

    pub fn cont_record(&mut self) -> Result<Cont> {
        let line = self.line("a CONT record")?;
        Ok(Cont {
            c1: number(line, 0, real)?,
            c2: number(line, 1, real)?,
            l1: number(line, 2, integer)?,
            l2: number(line, 3, integer)?,
            n1: number(line, 4, integer)?,
            n2: number(line, 5, integer)?,
        })
    }

    pub fn head_record(&mut self) -> Result<Head> {
        let Cont {
            c1,
            c2,
            l1,
            l2,
            n1,
            n2,
        } = self.cont_record()?;
        Ok(Head {
            za: c1.round() as i64,
            awr: c2,
            l1,
            l2,
            n1,
            n2,
        })
    }

    pub fn list_record(&mut self) -> Result<ListRecord> {
        let cont = self.cont_record()?;
        let values = self.numbers(cont.n1, real, "the values of a LIST record")?;
        Ok(ListRecord { cont, values })
    }

    /// The last points of `count` interpolation ranges (NBT) and their laws (INT).
    fn ranges(&mut self, count: i64) -> Result<(Vec<i32>, Vec<i32>)> {
        let integer = |text: &str| integer(text)?.try_into().ok();
        let expected = "the interpolation ranges of a TAB record";
        Ok(unzip(&self.numbers(2 * count, integer, expected)?))
    }

    pub fn tab1_record(&mut self) -> Result<Tab1> {
        let head = self.cont_record()?;
        let (breakpoints, interpolation) = self.ranges(head.n1)?;
        let values = self.numbers(2 * head.n2, real, "the points of a TAB1 record")?;
        let (x, y) = unzip(&values);
        Ok(Tab1 {
            c1: head.c1,
            c2: head.c2,
            l1: head.l1,
            l2: head.l2,
            table: Tabulated1D::with_regions(x, y, breakpoints, interpolation),
        })
    }

    pub fn tab2_record(&mut self) -> Result<Tab2> {
        let cont = self.cont_record()?;
        let (breakpoints, interpolation) = self.ranges(cont.n1)?;
        Ok(Tab2 {
            cont,
            table: Tabulated2D {
                breakpoints,
                interpolation,
            },
        })
    }

    /// One line of an INTG record, read without interpretation.
    ///
    /// This follows the FORMAT statements in ENDF-102 section 32.2.3 for every
    /// NDIGIT, and drops nothing: a row index outside the matrix is returned as
    /// written for the caller to judge.
    pub fn intg_line(&mut self, ndigit: i64) -> Result<IntgLine> {
        let (nrow, start, width) = intg_layout(ndigit)?;
        let line = self.line("a line of an INTG record")?;
        let number = |start: usize, width: usize| {
            let text = field(line, start, start + width);
            integer(text).ok_or_else(|| Error::BadNumber {
                field: text.to_string(),
                line: line.to_string(),
            })
        };
        let kij = (0..nrow).map(|n| number(start + width * n, width));
        Ok(IntgLine {
            ii: number(0, 5)?,
            jj: number(5, 5)?,
            kij: kij.collect::<Result<_>>()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every form ENDF-102 section 0.6.2 gives, and the letter d. The numbers are read to
    /// the last digit, so they are equal.
    #[test]
    fn reads_every_form_of_a_number() {
        for (text, number) in [
            ("-1.23481+10", -1.23481e10),
            (" 9.524400+4", 95244.0),
            ("1.234567-12", 1.234567e-12),
            ("+3.2146", 3.2146),
            (".12345", 0.12345),
            ("-12", -12.0),
            ("1+2", 100.0),
            ("-1.+2", -100.0),
            ("6.022e23", 6.022e23),
            ("6.022E-23", 6.022e-23),
            ("6.022D+3", 6022.0),
            ("+ 2 . 3+ 1", 23.0),
            ("-7 .8 -1", -0.78),
            ("           ", 0.0),
            ("", 0.0),
            // Only the eleven columns of the field count.
            ("1.23456789012345", 1.234567890),
        ] {
            assert_eq!(real(text), Some(number), "{text:?}");
        }
        for text in [
            "1.0x0000+0",
            "1.5.2",
            "+",
            "1.0+",
            "1+-+-+-+-+-",
            "nan",
            "inf",
            "1.0+400",
        ] {
            assert_eq!(real(text), None, "{text:?}");
        }
    }

    /// A number written in the format and read again is the same, to the digits written.
    #[test]
    fn numbers_survive_writing_and_reading() {
        for power in -30..=30 {
            for digits in [1.0f64, 1.23456, 9.99999, -4.625, -7.65432] {
                let written = format!("{digits:.5}{power:+}");
                assert!(written.len() <= WIDTH);
                let want: f64 = format!("{digits:.5}e{power}").parse().unwrap();
                assert_eq!(real(&written), Some(want), "{written}");
            }
        }
    }

    #[test]
    fn reads_an_integer() {
        for (text, number) in [
            ("", 0),
            ("           ", 0),
            ("        145", 145),
            ("  -1", -1),
        ] {
            assert_eq!(integer(text), Some(number), "{text:?}");
        }
        assert_eq!((integer("1 2"), integer("1.0")), (None, None));
    }

    /// The count of a record decides how many lines it has, and a line how many numbers.
    #[test]
    fn records_take_the_lines_they_count() {
        let numbers = |from: i32, to: i32| -> String {
            let line = |n: &[i32]| n.iter().map(|n| format!("{n:>11}")).collect::<String>() + "\n";
            (from..to).collect::<Vec<_>>().chunks(6).map(line).collect()
        };
        for count in 0..14 {
            let text = format!("{:44}{count:>11}{:>11}\n{}next\n", "", 7, numbers(0, count));
            let mut reader = Reader::new(&text);
            let list = reader.list_record().unwrap();
            assert_eq!((list.cont.n1, list.cont.n2), (count as i64, 7));
            assert_eq!(list.values, (0..count).map(f64::from).collect::<Vec<_>>());
            assert_eq!(reader.text_record().unwrap(), "next");
            assert!(reader.is_empty());
            let cut = &text[..text.len() - 5];
            let short = cut[..cut.len() - 1].rfind('\n').map(|end| &cut[..=end]);
            if count > 0 {
                assert!(Reader::new(short.unwrap()).list_record().is_err());
            }
        }
    }

    #[test]
    fn field_tolerates_short_lines() {
        assert_eq!(field("abc", 0, 11), "abc");
        assert_eq!(field("abc", 5, 11), "");
        assert_eq!(field("abè", 0, 11), "abè");
        assert_eq!(field("abè", 5, 11), "");
    }

    /// A UKDD-12 description line (Ag119m, Bi198 and Y097 carry it): its
    /// Latin-1 "è" and "â" are one column each, so MAT, MF and MT stay put.
    #[test]
    fn field_counts_a_non_ascii_line_in_characters() {
        let line =
            "Converted by 0. BERSILLON and J. BLACHOT (CEA, Bruyères-le-Châtel)4754 1451   11";
        assert_eq!(line.chars().count(), 80);
        assert_eq!(field(line, 66, 70), "4754");
        assert_eq!(field(line, 70, 72), " 1");
        assert_eq!(field(line, 72, 75), "451");
        assert!(field(line, 0, 66).ends_with("Châtel)"));
    }

    #[test]
    fn reads_a_head_record() {
        let text = " 9.524400+4 2.419680+2          0          1          0          29552 1451\n";
        let mut r = Reader::new(text);
        let head = r.head_record().unwrap();
        assert_eq!(head.za, 95244);
        assert_eq!(head.awr, 241.968);
        assert_eq!(head.l2, 1);
        assert_eq!(head.n2, 2);
        assert!(r.is_empty());
    }

    #[test]
    fn reads_a_tab1_record() {
        let text = concat!(
            " 0.000000+0 0.000000+0          0          0          1          3\n",
            "          3          2\n",
            " 1.000000+0 2.000000+0 3.000000+0 4.000000+0 5.000000+0 6.000000+0\n",
        );
        let mut r = Reader::new(text);
        let tab = r.tab1_record().unwrap();
        assert_eq!(tab.table.x, vec![1.0, 3.0, 5.0]);
        assert_eq!(tab.table.y, vec![2.0, 4.0, 6.0]);
        assert_eq!(tab.table.breakpoints, vec![3]);
        assert_eq!(tab.table.interpolation, vec![2]);
    }

    #[test]
    fn reads_an_intg_line_for_every_ndigit() {
        // One line per NDIGIT, each with its first and last field set, so a
        // wrong start column or width shows up as a wrong value at either end.
        // (NDIGIT, fields per line, blank columns after JJ, field width)
        let cases: [(i64, usize, usize, usize); 5] = [
            (2, 18, 1, 3),
            (3, 13, 1, 4),
            (4, 11, 1, 5),
            (5, 9, 1, 6),
            (6, 8, 0, 7),
        ];
        for (ndigit, nrow, gap, width) in cases {
            let big = 10i64.pow(ndigit as u32) - 1;
            let (first, last) = (-(big / 10), big);
            let middle = " ".repeat(width * (nrow - 2));
            let line = format!(
                "{:>5}{:>5}{}{first:>width$}{middle}{last:>width$}",
                10,
                1,
                " ".repeat(gap)
            );
            let mut r = Reader::new(&line);
            let row = r.intg_line(ndigit).unwrap();
            assert_eq!((row.ii, row.jj), (10, 1), "NDIGIT={ndigit}");
            assert_eq!(row.kij.len(), nrow, "NDIGIT={ndigit}");
            assert_eq!(row.kij[0], first, "NDIGIT={ndigit}");
            assert_eq!(row.kij[nrow - 1], last, "NDIGIT={ndigit}");
            assert!(row.kij[1..nrow - 1].iter().all(|&k| k == 0));
        }
        assert!(Reader::new("").intg_line(7).is_err());
    }

    #[test]
    fn running_off_the_end_is_an_error() {
        let mut r = Reader::new("");
        assert!(r.cont_record().is_err());
    }
}
