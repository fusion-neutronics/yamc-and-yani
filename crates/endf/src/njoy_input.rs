//! What an evaluation needs changed before NJOY reads it.
//!
//! RECONR (reconr.f90) loses evaluated data from two kinds of file, without a
//! message:
//!
//! - **A table that stops below the top of the evaluation.** `lunion` builds
//!   one energy grid for every reaction, a table at a time, and ends it where
//!   the table it is on ends. One short table so takes the points above its
//!   end from every reaction read before it, and they become one straight line
//!   to the highest energy. Radiative capture of Nd142 in JEFF-4.0 stops at
//!   30 MeV in a file that goes to 200 MeV, which put elastic scattering 35%
//!   out at 80 MeV. A cross section is zero outside its table, so the table
//!   is given that zero up to the top.
//! - **Fission partials that are not the whole of fission.** Where a file has
//!   MT 19, RECONR leaves out MT 18 and writes the sum of MT 19, 20, 21 and
//!   38 in its place. TALYS-based files give the first four chances only, so
//!   above some tens of MeV most of MT 18 is missing from that sum, and from
//!   the total. The evaluation's own total has MT 18 in it. Partials with no
//!   distributions of their own say nothing MT 18 does not, so they are left
//!   out and NJOY takes MT 18 as evaluated.
//!
//! Any other evaluation is passed on as it is.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use rustjoy::endf::a11s;
use rustjoy::tape::{Mode, Tape};

use crate::data::sum_rule;
use crate::function::Tabulated1D;
use crate::material::Material;
use crate::records::{field, integer, real};

/// Two energies closer than this fraction are the same.
const SAME_ENERGY: f64 = 1e-6;
/// How far the partials may be from MT 18, as a fraction of it and in barns:
/// the tolerance NJOY runs to, and the rounding of small values.
const FISSION_TOLERANCE: f64 = 0.001;
const FISSION_ROUNDING: f64 = 1e-6;

/// The integer in a field, or zero if there is none. The evaluation has been read
/// already, which refuses a field that is not a number.
fn int(text: &str) -> i64 {
    integer(text).unwrap_or(0)
}

/// The number in a field, or zero if there is none.
fn float(text: &str) -> f64 {
    real(text).unwrap_or(0.0)
}

/// The evaluation NJOY is given for `material`: `evaluation`, the tape it was
/// read from, with the two kinds of file above put right.
pub(crate) fn completed<'a>(evaluation: &'a Tape, material: &Material) -> Cow<'a, Tape> {
    let left_out: BTreeSet<(i32, i32)> = incomplete_fission_partials(material)
        .into_iter()
        .map(|mt| (3, mt))
        .collect();
    let extended = extended_sections(material, &left_out);
    if left_out.is_empty() && extended.is_empty() {
        return Cow::Borrowed(evaluation);
    }
    let bytes = rewritten(&evaluation.to_bytes(), material.mat, &left_out, &extended);
    Cow::Owned(Tape::from_bytes(Mode::Text, &bytes))
}

/// The partial fission reactions to leave out: all that are present, when they
/// have a cross section and nothing else and their sum is not MT 18.
fn incomplete_fission_partials(material: &Material) -> Vec<i32> {
    let partials: Vec<i32> = sum_rule(18)
        .unwrap_or_default()
        .iter()
        .copied()
        .filter(|&mt| material.contains(3, mt))
        .collect();
    // MF=4 to 6 and 12 to 15 are what a reaction emits. Covariances (MF=31
    // and up) are not NJOY's business here.
    let emits = |mt: i32| (4..=15).any(|mf| material.contains(mf, mt));
    let Some(total) = material.mf3(18).map(|s| &s.sigma) else {
        return Vec::new();
    };
    if partials.iter().any(|&mt| emits(mt)) {
        return Vec::new();
    }
    let parts: Vec<&Tabulated1D> = partials
        .iter()
        .filter_map(|&mt| material.mf3(mt).map(|s| &s.sigma))
        .collect();
    let x = &total.x;
    let differs = (0..x.len()).any(|i| {
        // At a step the table has two values, and one lookup gives one.
        let step = (i > 0 && x[i - 1] == x[i]) || x.get(i + 1) == Some(&x[i]);
        let sum: f64 = parts.iter().map(|part| value_at(part, x[i])).sum();
        !step && (total.y[i] - sum).abs() > FISSION_ROUNDING + FISSION_TOLERANCE * total.y[i].abs()
    });
    if differs {
        partials
    } else {
        Vec::new()
    }
}

/// A cross section at `energy`: zero outside its table.
fn value_at(table: &Tabulated1D, energy: f64) -> f64 {
    match (table.x.first(), table.x.last()) {
        (Some(&first), Some(&last)) if (first..=last).contains(&energy) => table.eval(energy),
        _ => 0.0,
    }
}

/// The sections with a table `lunion` reads that stops below the top of the
/// evaluation, each with that table carried on to the top.
fn extended_sections(
    material: &Material,
    left_out: &BTreeSet<(i32, i32)>,
) -> BTreeMap<(i32, i32), String> {
    let Some(&top) = material.mf3(1).and_then(|s| s.sigma.x.last()) else {
        return BTreeMap::new();
    };
    material
        .section_text
        .iter()
        .filter(|(key, _)| matches!(key.0, 3 | 10 | 12 | 13) && !left_out.contains(key))
        .filter_map(|(&key, text)| Some((key, extended(key.0, text, top)?)))
        .collect()
}

/// A section with its short tables carried on to `top` as zero, or `None` if
/// none is short.
fn extended(mf: i32, section: &str, top: f64) -> Option<String> {
    let lines: Vec<&str> = section.lines().collect();
    let head = lines.first()?;
    // `lunion` reads every table of MF=10, and the first one of the others:
    // for photons (MF=12 as multiplicities, and MF=13) that is their total.
    let tables = match mf {
        10 => int(field(head, 44, 55)),
        12 if int(field(head, 22, 33)) != 1 => 0,
        _ => 1,
    };
    let mut out: Vec<Cow<str>> = vec![Cow::Borrowed(field(head, 0, 66))];
    let mut at = 1;
    let mut any = false;
    for _ in 0..tables {
        let first = lines.get(at)?;
        let count = |start: usize| int(field(first, start, start + 11)).max(0) as usize;
        let (regions, points) = (count(44), count(55));
        let data = at + 1 + regions.div_ceil(3);
        let end = data + points.div_ceil(3);
        let table = lines.get(at..end)?;
        match extended_table(table, regions, points, top) {
            Some(new) => {
                any = true;
                out.extend(new.into_iter().map(Cow::Owned));
            }
            None => out.extend(table.iter().map(|line| Cow::Borrowed(field(line, 0, 66)))),
        }
        at = end;
    }
    if !any {
        return None;
    }
    out.extend(
        lines[at..]
            .iter()
            .map(|line| Cow::Borrowed(field(line, 0, 66))),
    );
    let control = field(head, 66, 75);
    Some(
        out.iter()
            .enumerate()
            .map(|(i, text)| format!("{text:<66}{control}{:>5}\n", (i + 1) % 100_000))
            .collect(),
    )
}

/// The lines (without their control columns) of a TAB1 record carried on to
/// `top` as zero, or `None` if it reaches it. The values it has stay as they
/// are written.
fn extended_table(lines: &[&str], regions: usize, points: usize, top: f64) -> Option<Vec<String>> {
    let fields = |first: usize, n: usize| {
        (0..n).map(move |i| field(lines[first + i / 6], i % 6 * 11, i % 6 * 11 + 11))
    };
    let mut values: Vec<String> = fields(1 + regions.div_ceil(3), 2 * points)
        .map(|v| format!("{v:>11}"))
        .collect();
    let energy = |values: &[String], i: usize| float(&values[2 * i]);
    // JEFF-4.0's short tables count two more points than they have. The
    // energies missing at the end are blank, and so read as zero.
    let present = (1..points)
        .find(|&i| energy(&values, i) < energy(&values, i - 1))
        .unwrap_or(points);
    values.truncate(2 * present);
    let last = present.checked_sub(1)?;
    if energy(&values, last) >= top * (1.0 - SAME_ENERGY) {
        return None;
    }

    let zero = a11s(0.0);
    if float(&values[2 * last + 1]) != 0.0 {
        values.extend([values[2 * last].clone(), zero.clone()]);
    }
    values.extend([a11s(top), zero]);

    // The regions the points it has are in, then a linear one.
    let laws: Vec<i64> = fields(1, 2 * regions).map(int).collect();
    let mut law: Vec<i64> = Vec::new();
    for region in laws.as_chunks::<2>().0 {
        law.extend([region[0].min(present as i64), region[1]]);
        if region[0] >= present as i64 {
            break;
        }
    }
    law.extend([values.len() as i64 / 2, 2]);

    let start = field(lines[0], 0, 44);
    let mut out = vec![format!(
        "{start:<44}{:>11}{:>11}",
        law.len() / 2,
        values.len() / 2
    )];
    let law: Vec<String> = law.iter().map(|v| format!("{v:>11}")).collect();
    out.extend(
        law.chunks(6)
            .chain(values.chunks(6))
            .map(|six| six.concat()),
    );
    Some(out)
}

/// A tape with sections of one material left out, from its MF=1 MT=451
/// directory too (which is where NJOY looks for MT 19), or replaced.
fn rewritten(
    tape: &[u8],
    mat: i32,
    left_out: &BTreeSet<(i32, i32)>,
    replaced: &BTreeMap<(i32, i32), String>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(tape.len());
    let mut section = (0, 0);
    let mut card = 0;
    let mut directory = usize::MAX;
    for line in tape.split_inclusive(|&b| b == b'\n') {
        let number = |start: usize, end: usize| -> i32 {
            line.get(start..end)
                .and_then(|b| std::str::from_utf8(b).ok())
                .map_or(0, |s| int(s) as i32)
        };
        let here = (number(70, 72), number(72, 75));
        let ours = number(66, 70) == mat;
        // A section's SEND record goes with it.
        if ours && here.1 == 0 && left_out.contains(&section) {
            section = (0, 0);
            continue;
        }
        card = if here == section { card + 1 } else { 1 };
        section = if ours { here } else { (0, 0) };
        if left_out.contains(&section) {
            continue;
        }
        if let Some(new) = replaced.get(&section) {
            if card == 1 {
                out.extend_from_slice(new.as_bytes());
            }
            continue;
        }
        if section == (1, 451) && !left_out.is_empty() {
            // ENDF-6's fourth card: the number of description cards, then of
            // directory cards, which follow the description.
            if card == 4 {
                directory = 4 + number(44, 55) as usize;
                out.extend_from_slice(&line[..55]);
                out.extend_from_slice(
                    format!("{:>11}", number(55, 66) - left_out.len() as i32).as_bytes(),
                );
                out.extend_from_slice(&line[66..]);
                continue;
            }
            if card > directory && left_out.contains(&(number(22, 33), number(33, 44))) {
                continue;
            }
        }
        out.extend_from_slice(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::njoy::{tape_from_str, tape_text};
    use rustjoy::api::{reconr, ReconrOpts};
    use rustjoy::deck::Options;

    const AM244: &[u8] = include_bytes!("../fixtures/n-095_Am_244.endf.xz");

    /// The text of a one-region, linear MF=3 section of Am-244.
    fn section(mt: i32, points: &[(f64, f64)]) -> String {
        let n = points.len();
        let mut texts = vec![
            format!("{}{}{:>44}", a11s(95244.0), a11s(241.966), ""),
            format!("{:>44}{:>11}{n:>11}", "", 1),
            format!("{n:>11}{:>11}{:>44}", 2, ""),
        ];
        texts.extend(points.chunks(3).map(|three| {
            three
                .iter()
                .map(|&(x, y)| a11s(x) + &a11s(y))
                .collect::<String>()
        }));
        texts
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{t:<66}9552 3{mt:3}{:5}\n", i + 1))
            .collect()
    }

    /// The pointwise cross section RECONR makes of a tape.
    fn pointwise(tape: &Tape, mat: i32, mt: i32) -> Tabulated1D {
        let options = ReconrOpts {
            output: Mode::Text,
            ..ReconrOpts::new(mat, 0.001)
        };
        let pendf = reconr(tape, &options, &Options { threads: 1 }).unwrap();
        let pendf = Material::from_str(&tape_text(&pendf.tape)).unwrap();
        pendf.mf3(mt).unwrap().sigma.clone()
    }

    #[test]
    fn a_whole_evaluation_is_passed_on_as_it_is() {
        let text = crate::testdata::text(AM244);
        let material = Material::from_str(&text).unwrap();
        let tape = tape_from_str(&text);
        assert!(matches!(completed(&tape, &material), Cow::Borrowed(_)));
    }

    /// Capture that stops at 1 MeV, in an evaluation that goes to 20 MeV.
    /// Elastic scattering has nothing to do with it, so it must be what it is
    /// with the capture whole.
    #[test]
    fn a_short_table_costs_the_other_reactions_nothing() {
        let text = crate::testdata::text(AM244);
        let whole = Material::from_str(&text).unwrap();
        let capture = &whole.mf3(102).unwrap().sigma;
        let kept: Vec<(f64, f64)> = std::iter::zip(&capture.x, &capture.y)
            .map(|(&x, &y)| (x, y))
            .filter(|p| p.0 <= 1e6)
            .collect();
        let end = *kept.last().unwrap();
        let short = text.replace(&whole.section_text[&(3, 102)], &section(102, &kept));
        assert_ne!(short, text);
        let material = Material::from_str(&short).unwrap();
        let tape = tape_from_str(&short);

        let elastic = |tape: &Tape| pointwise(tape, material.mat, 2);
        let above = |xs: &Tabulated1D| xs.x.iter().filter(|&&e| e > 2e6).count();
        let expected = elastic(&tape_from_str(&text));
        assert!(above(&expected) > 10);
        // What NJOY does with it by itself, which is what this is here for.
        assert!(above(&elastic(&tape)) <= 2);

        let completed = completed(&tape, &material);
        let found = elastic(&completed);
        for (&e, &xs) in std::iter::zip(&expected.x, &expected.y) {
            assert!((found.eval(e) - xs).abs() <= 1e-3 * xs, "{e} eV");
        }
        // Capture is what the table has, and zero above it.
        let capture = pointwise(&completed, material.mat, 102);
        assert!(
            (capture.eval(0.99 * end.0) / whole.mf3(102).unwrap().sigma.eval(0.99 * end.0) - 1.0)
                .abs()
                < 1e-2
        );
        assert_eq!(capture.eval(1.01 * end.0), 0.0);
    }

    /// First-chance fission that is not all of MT 18 is taken off the tape
    /// and out of its directory, which leaves the evaluation without it.
    #[test]
    fn incomplete_fission_partials_are_left_out() {
        let text = crate::testdata::text(AM244);
        let whole = Material::from_str(&text).unwrap();
        let fission = &whole.section_text[&(3, 18)];
        let send = format!("{:66}9552 3  099999\n", "");
        let with_partial = |points: &[(f64, f64)]| {
            let mut lines: Vec<String> = Vec::new();
            for (i, line) in text.lines().enumerate() {
                // The directory's count, on the material's fourth card.
                if i == 4 {
                    let n = int(field(line, 55, 66)) + 1;
                    lines.push(format!("{}{n:>11}{}", &line[..55], &line[66..]));
                    continue;
                }
                lines.push(line.to_string());
                if &line[66..75] == "9552 1451"
                    && line[..44].trim().ends_with(" 18")
                    && line[22..33].trim() == "3"
                    && line[..22].trim().is_empty()
                {
                    let entry = format!("{:22}{:>11}{:>11}{:>11}{:>11}", "", 3, 19, 4, 0);
                    lines.push(format!("{entry}{}", &line[66..]));
                }
            }
            let text = lines.join("\n") + "\n";
            let at = text.find(fission.as_str()).unwrap() + fission.len();
            let at = at + text[at..].find('\n').unwrap() + 1;
            format!(
                "{}{}{send}{}",
                &text[..at],
                section(19, points),
                &text[at..]
            )
        };

        let text_with = with_partial(&[(1e-5, 0.1), (2e7, 0.1)]);
        let material = Material::from_str(&text_with).unwrap();
        assert!(material.contains(3, 19));
        let tape = tape_from_str(&text_with);
        // By itself, NJOY makes fission of the partial alone.
        assert!((pointwise(&tape, material.mat, 18).eval(1e7) - 0.1).abs() < 1e-6);
        let completed = completed(&tape, &material);
        assert_eq!(completed.to_bytes(), tape_from_str(&text).to_bytes());
    }

    #[test]
    fn a_table_is_carried_on_to_the_top_as_zero() {
        // A log-log region, and two points counted but blank.
        let table = [
            format!("{:>44}{:>11}{:>11}", "", 1, 4),
            format!("{:>11}{:>11}{:>44}", 4, 5, ""),
            format!("{:<66}", " 1.000000+0 3.000000+0 2.000000+7 1.500000-4"),
            format!("{:66}", ""),
        ];
        let lines: Vec<&str> = table.iter().map(String::as_str).collect();
        let new = extended_table(&lines, 1, 4, 2e8).unwrap();
        assert_eq!(
            new,
            [
                format!("{:>44}{:>11}{:>11}", "", 2, 4),
                format!("{:>11}{:>11}{:>11}{:>11}", 2, 5, 4, 2),
                " 1.000000+0 3.000000+0 2.000000+7 1.500000-4 2.000000+7 0.000000+0".to_string(),
                " 2.000000+8 0.000000+0".to_string(),
            ]
        );
        // One that gets to the top is left alone.
        assert_eq!(extended_table(&lines, 1, 2, 2e7), None);
    }
}
