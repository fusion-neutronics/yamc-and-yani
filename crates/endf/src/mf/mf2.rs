//! File 2: resonance parameters.
//!
//! ENDF-102 (2023), chapter 2. The names of the fields are the manual's. A list of the
//! manual that has a row for each resonance, channel or energy is a list of rows here.

use super::rows;
use crate::error::{Error, Result};
use crate::function::Tabulated1D;
use crate::records::Reader;

/// MT=151, which is all of the file.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf2 {
    pub za: i64,
    pub awr: f64,
    pub isotopes: Vec<Isotope>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Isotope {
    pub zai: f64,
    /// The share of the atoms of the material.
    pub abn: f64,
    /// 1 if fission widths are given in the unresolved range.
    pub lfw: i64,
    pub ranges: Vec<ResonanceRange>,
}

/// The parameters over a range of energies.
#[derive(Debug, Clone, PartialEq)]
pub struct ResonanceRange {
    pub el: f64,
    pub eh: f64,
    /// 0 for a scattering radius only, 1 for resolved and 2 for unresolved resonances.
    pub lru: i64,
    pub lrf: i64,
    /// How the channel radius and the scattering radius are used.
    pub naps: i64,
    /// The scattering radius against energy, if NRO is not 0.
    pub ape: Option<Tabulated1D>,
    pub parameters: ResonanceParameters,
}

/// SPI is the spin of the target and AP the scattering radius, in 1e-12 cm.
#[derive(Debug, Clone, PartialEq)]
pub enum ResonanceParameters {
    /// LRU=0
    ScatteringRadius { spi: f64, ap: f64 },
    /// LRU=1 with LRF=1, single-level, or LRF=2, multilevel.
    BreitWigner(BreitWigner),
    /// LRU=1 with LRF=3.
    ReichMoore(ReichMoore),
    /// LRU=1 with LRF=7.
    RMatrixLimited(Box<RMatrixLimited>),
    /// LRU=2
    Unresolved(Unresolved),
}

/// Section 2.2.1.1.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BreitWigner {
    pub spi: f64,
    pub ap: f64,
    pub sections: Vec<BreitWignerSection>,
}

/// The resonances of one orbital angular momentum.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BreitWignerSection {
    pub awri: f64,
    pub qx: f64,
    pub l: i64,
    /// 1 if there is a competitive width, which is what GT has besides the others.
    pub lrx: i64,
    pub resonances: Vec<BreitWignerResonance>,
}

/// The energy, the spin and the total, neutron, radiation and fission widths.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BreitWignerResonance {
    pub er: f64,
    pub aj: f64,
    pub gt: f64,
    pub gn: f64,
    pub gg: f64,
    pub gf: f64,
}

/// Section 2.2.1.2.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ReichMoore {
    pub spi: f64,
    pub ap: f64,
    pub sections: Vec<ReichMooreSection>,
}

/// The resonances of one orbital angular momentum.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ReichMooreSection {
    pub awri: f64,
    /// The scattering radius for this angular momentum, or 0 if it is AP.
    pub apl: f64,
    pub l: i64,
    pub resonances: Vec<ReichMooreResonance>,
}

/// The energy, the spin and the neutron, radiation and two fission widths. The sign of
/// the spin gives the channel spin, and that of a fission width the sign of its amplitude.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ReichMooreResonance {
    pub er: f64,
    pub aj: f64,
    pub gn: f64,
    pub gg: f64,
    pub gfa: f64,
    pub gfb: f64,
}

/// Section 2.2.1.6.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RMatrixLimited {
    /// 1 if GAM are amplitudes and not widths.
    pub ifg: i64,
    /// Which R-matrix formula to use: 3 is Reich-Moore.
    pub krm: i64,
    /// 1 for relativistic kinematics.
    pub krl: i64,
    pub particle_pairs: Vec<ParticlePair>,
    pub spin_groups: Vec<SpinGroup>,
}

/// The masses, charges and spins of two particles, and the reaction they come from.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ParticlePair {
    pub ma: f64,
    pub mb: f64,
    pub za: f64,
    pub zb: f64,
    pub ia: f64,
    pub ib: f64,
    pub q: f64,
    /// Whether a penetrability is calculated: 1 yes, -1 no and 0 as usual for MT.
    pub pnt: f64,
    /// 1 if a shift factor is calculated.
    pub shf: f64,
    pub mt: i32,
    pub pa: f64,
    pub pb: f64,
}

/// The channels and resonances of one spin and parity.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpinGroup {
    pub aj: f64,
    pub pj: f64,
    /// The number of channels with a background R-matrix, which is not kept.
    pub kbk: i64,
    /// Not 0 if phase shifts are tabulated, which are not kept either.
    pub kps: i64,
    pub channels: Vec<Channel>,
    pub resonances: Vec<RMatrixResonance>,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Channel {
    /// The place of its two particles in [`RMatrixLimited::particle_pairs`], PPI - 1.
    pub pair: usize,
    pub l: i64,
    /// The channel spin.
    pub sch: f64,
    /// The boundary condition.
    pub bnd: f64,
    /// The radius for the phase shift.
    pub ape: f64,
    /// The radius for the penetrability and the shift factor.
    pub apt: f64,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct RMatrixResonance {
    pub er: f64,
    /// The width of each channel.
    pub gam: Vec<f64>,
}

/// Section 2.3.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Unresolved {
    pub spi: f64,
    pub ap: f64,
    /// 1 if file 3 has the whole cross section, and this is only for self-shielding.
    pub lssf: i64,
    pub sections: Vec<UnresolvedSection>,
}

/// The mean parameters for one orbital angular momentum.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UnresolvedSection {
    pub awri: f64,
    pub l: i64,
    pub spins: Vec<UnresolvedSpin>,
}

/// Those of one spin. The manual has three layouts, which are read into this one.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UnresolvedSpin {
    pub aj: f64,
    /// The interpolation law, which is 2, linear, where the layout has none.
    pub int: i64,
    /// The degrees of freedom of the competitive, neutron and fission widths: 1 where
    /// the layout has none, because it has no such width either.
    pub amux: f64,
    pub amun: f64,
    pub amuf: f64,
    /// One for each energy. Parameters that do not depend on energy are repeated, and if
    /// none do there is one row, at the bottom of the range.
    pub rows: Vec<UnresolvedRow>,
}

/// The mean spacing, and the mean competitive, reduced neutron, radiation and fission
/// widths at an energy.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UnresolvedRow {
    pub e: f64,
    pub d: f64,
    pub gx: f64,
    pub gn0: f64,
    pub gg: f64,
    pub gf: f64,
}

fn malformed(what: String) -> Error {
    Error::MalformedEndf { what }
}

pub fn parse_mf2(reader: &mut Reader) -> Result<Mf2> {
    let head = reader.head_record()?;
    let mut isotopes = Vec::new();
    for _ in 0..head.n1 {
        let isotope = reader.cont_record()?;
        let mut ranges = Vec::new();
        for _ in 0..isotope.n1 {
            ranges.push(range(reader, isotope.l2)?);
        }
        isotopes.push(Isotope {
            zai: isotope.c1,
            abn: isotope.c2,
            lfw: isotope.l2,
            ranges,
        });
    }
    Ok(Mf2 {
        za: head.za,
        awr: head.awr,
        isotopes,
    })
}

fn range(reader: &mut Reader, lfw: i64) -> Result<ResonanceRange> {
    let range = reader.cont_record()?;
    let (lru, lrf) = (range.l1, range.l2);
    let ape = match range.n1 {
        0 => None,
        _ => Some(reader.tab1_record()?.table),
    };
    let parameters = match (lru, lrf) {
        (0, _) => {
            let radius = reader.cont_record()?;
            ResonanceParameters::ScatteringRadius {
                spi: radius.c1,
                ap: radius.c2,
            }
        }
        (1, 1 | 2) => ResonanceParameters::BreitWigner(breit_wigner(reader)?),
        (1, 3) => ResonanceParameters::ReichMoore(reich_moore(reader)?),
        (1, 4) => {
            return Err(Error::Unsupported {
                what: "the Adler-Adler resonance formalism (MF=2, LRF=4)",
            });
        }
        (1, 7) => ResonanceParameters::RMatrixLimited(Box::new(r_matrix_limited(reader)?)),
        (2, 1) if lfw == 1 => ResonanceParameters::Unresolved(fission_by_energy(reader)?),
        (2, 1) => ResonanceParameters::Unresolved(constant(reader, range.c1)?),
        (2, 2) => ResonanceParameters::Unresolved(all_by_energy(reader)?),
        _ => {
            return Err(malformed(format!(
                "a resonance range with LRU={lru} and LRF={lrf}"
            )));
        }
    };
    Ok(ResonanceRange {
        el: range.c1,
        eh: range.c2,
        lru,
        lrf,
        naps: range.n2,
        ape,
        parameters,
    })
}

fn breit_wigner(reader: &mut Reader) -> Result<BreitWigner> {
    let target = reader.cont_record()?;
    let mut sections = Vec::new();
    for _ in 0..target.n1 {
        let list = reader.list_record()?;
        let resonance = |[er, aj, gt, gn, gg, gf]: [f64; 6]| BreitWignerResonance {
            er,
            aj,
            gt,
            gn,
            gg,
            gf,
        };
        sections.push(BreitWignerSection {
            awri: list.cont.c1,
            qx: list.cont.c2,
            l: list.cont.l1,
            lrx: list.cont.l2,
            resonances: rows(&list.values).into_iter().map(resonance).collect(),
        });
    }
    Ok(BreitWigner {
        spi: target.c1,
        ap: target.c2,
        sections,
    })
}

fn reich_moore(reader: &mut Reader) -> Result<ReichMoore> {
    let target = reader.cont_record()?;
    let mut sections = Vec::new();
    for _ in 0..target.n1 {
        let list = reader.list_record()?;
        let resonance = |[er, aj, gn, gg, gfa, gfb]: [f64; 6]| ReichMooreResonance {
            er,
            aj,
            gn,
            gg,
            gfa,
            gfb,
        };
        sections.push(ReichMooreSection {
            awri: list.cont.c1,
            apl: list.cont.c2,
            l: list.cont.l1,
            resonances: rows(&list.values).into_iter().map(resonance).collect(),
        });
    }
    Ok(ReichMoore {
        spi: target.c1,
        ap: target.c2,
        sections,
    })
}

fn r_matrix_limited(reader: &mut Reader) -> Result<RMatrixLimited> {
    let flags = reader.cont_record()?;
    let pair = |[ma, mb, za, zb, ia, ib, q, pnt, shf, mt, pa, pb]: [f64; 12]| ParticlePair {
        ma,
        mb,
        za,
        zb,
        ia,
        ib,
        q,
        pnt,
        shf,
        mt: mt as i32,
        pa,
        pb,
    };
    let list = reader.list_record()?.values;
    let particle_pairs: Vec<_> = rows(&list).into_iter().map(pair).collect();
    let mut spin_groups = Vec::new();
    for _ in 0..flags.n1 {
        spin_groups.push(spin_group(reader, particle_pairs.len())?);
    }
    Ok(RMatrixLimited {
        ifg: flags.l1,
        krm: flags.l2,
        krl: flags.n2,
        particle_pairs,
        spin_groups,
    })
}

fn spin_group(reader: &mut Reader, pairs: usize) -> Result<SpinGroup> {
    let group = reader.list_record()?;
    let mut channels = Vec::new();
    for [ppi, l, sch, bnd, ape, apt] in rows(&group.values) {
        if !(1.0..=pairs as f64).contains(&ppi) {
            return Err(malformed(format!(
                "a channel of particle pair {ppi}, of {pairs}"
            )));
        }
        channels.push(Channel {
            pair: ppi as usize - 1,
            l: l as i64,
            sch,
            bnd,
            ape,
            apt,
        });
    }

    // A resonance starts on a new line, so what is left of its last one is not data. With
    // no resonances there is still a line.
    let list = reader.list_record()?;
    let on_lines = (1 + channels.len()).next_multiple_of(6);
    let resonances: Vec<_> = (list.values.chunks_exact(on_lines))
        .take(usize::try_from(list.cont.l2).unwrap_or(0))
        .map(|line| RMatrixResonance {
            er: line[0],
            gam: line[1..=channels.len()].to_vec(),
        })
        .collect();
    if resonances.len() as i64 != list.cont.l2 {
        return Err(malformed(format!(
            "{} numbers for {} resonances of {} channels",
            list.values.len(),
            list.cont.l2,
            channels.len()
        )));
    }

    let (kbk, kps) = (group.cont.l1, group.cont.l2);
    for _ in 0..kbk {
        match reader.cont_record()?.l2 {
            0 => {}
            1 => {
                reader.tab1_record()?;
                reader.tab1_record()?;
            }
            2 | 3 => {
                reader.list_record()?;
            }
            lbk => {
                return Err(malformed(format!("a background R-matrix with LBK={lbk}")));
            }
        }
    }
    if kps > 0 {
        for _ in &channels {
            // A LIST record in all but N1, which is LPS and not the length of the list.
            // That is N2, in lines.
            let shift = reader.cont_record()?;
            for _ in 0..shift.n2 {
                reader.text_record()?;
            }
            if shift.n1 == 1 {
                reader.tab1_record()?;
                reader.tab1_record()?;
            }
        }
    }
    Ok(SpinGroup {
        aj: group.cont.c1,
        pj: group.cont.c2,
        kbk,
        kps,
        channels,
        resonances,
    })
}

/// The manual's case A: nothing depends on energy, and there is no fission. `el` is the
/// bottom of the range.
fn constant(reader: &mut Reader, el: f64) -> Result<Unresolved> {
    let target = reader.cont_record()?;
    let mut sections = Vec::new();
    for _ in 0..target.n1 {
        let list = reader.list_record()?;
        let spin = |[d, aj, amun, gn0, gg, _]: [f64; 6]| UnresolvedSpin {
            aj,
            int: 2,
            amux: 1.0,
            amun,
            amuf: 1.0,
            rows: vec![UnresolvedRow {
                e: el,
                d,
                gn0,
                gg,
                ..Default::default()
            }],
        };
        sections.push(UnresolvedSection {
            awri: list.cont.c1,
            l: list.cont.l1,
            spins: rows(&list.values).into_iter().map(spin).collect(),
        });
    }
    Ok(Unresolved {
        spi: target.c1,
        ap: target.c2,
        lssf: target.l1,
        sections,
    })
}

/// Case B: only the fission widths depend on energy.
fn fission_by_energy(reader: &mut Reader) -> Result<Unresolved> {
    let target = reader.list_record()?;
    let energies = &target.values;
    let mut sections = Vec::new();
    for _ in 0..target.cont.n2 {
        let section = reader.cont_record()?;
        let mut spins = Vec::new();
        for _ in 0..section.n1 {
            let list = reader.list_record()?;
            let (&[d, aj, amun, gn0, gg, _], widths) = (list.values.split_first_chunk())
                .filter(|(_, widths)| widths.len() == energies.len())
                .ok_or_else(|| {
                    malformed(format!(
                        "{} numbers for the fission widths at {} energies",
                        list.values.len(),
                        energies.len()
                    ))
                })?;
            let row = |(&e, &gf)| UnresolvedRow {
                e,
                d,
                gx: 0.0,
                gn0,
                gg,
                gf,
            };
            spins.push(UnresolvedSpin {
                aj,
                int: 2,
                amux: 1.0,
                amun,
                amuf: list.cont.l2 as f64,
                rows: energies.iter().zip(widths).map(row).collect(),
            });
        }
        sections.push(UnresolvedSection {
            awri: section.c1,
            l: section.l1,
            spins,
        });
    }
    Ok(Unresolved {
        spi: target.cont.c1,
        ap: target.cont.c2,
        lssf: target.cont.l1,
        sections,
    })
}

/// Case C: every parameter depends on energy.
fn all_by_energy(reader: &mut Reader) -> Result<Unresolved> {
    let target = reader.cont_record()?;
    let mut sections = Vec::new();
    for _ in 0..target.n1 {
        let section = reader.cont_record()?;
        let mut spins = Vec::new();
        for _ in 0..section.n1 {
            let list = reader.list_record()?;
            let mut lines = rows(&list.values).into_iter();
            let [_, _, amux, amun, _, amuf] = lines.next().unwrap_or_default();
            let row = |[e, d, gx, gn0, gg, gf]: [f64; 6]| UnresolvedRow {
                e,
                d,
                gx,
                gn0,
                gg,
                gf,
            };
            spins.push(UnresolvedSpin {
                aj: list.cont.c1,
                int: list.cont.l1,
                amux,
                amun,
                amuf,
                rows: lines.map(row).collect(),
            });
        }
        sections.push(UnresolvedSection {
            awri: section.c1,
            l: section.l1,
            spins,
        });
    }
    Ok(Unresolved {
        spi: target.c1,
        ap: target.c2,
        lssf: target.l1,
        sections,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;

    const FIXTURE: &[u8] = include_bytes!("../../fixtures/n-095_Am_244.endf.xz");

    #[test]
    fn a_range_can_have_only_a_scattering_radius() {
        let material = Material::from_str(&crate::testdata::text(FIXTURE)).unwrap();
        let read = material.mf2().expect("MF=2 MT=151 is present");
        assert_eq!((read.za, read.isotopes.len()), (95244, 1));
        let [range] = &read.isotopes[0].ranges[..] else {
            panic!("one range: {:?}", read.isotopes[0].ranges);
        };
        assert_eq!((range.lru, range.lrf), (0, 0));
        assert!(
            matches!(range.parameters, ResonanceParameters::ScatteringRadius { ap, .. } if ap > 0.0)
        );
    }

    fn numbers(values: &[f64]) -> String {
        let line = |six: &[f64]| six.iter().map(|v| format!("{v:>11}")).collect::<String>() + "\n";
        values.chunks(6).map(line).collect()
    }

    /// What is read from the records of one range, and from those of a Breit-Wigner range
    /// after it, which is only right if the first took all its records and no more.
    fn read(lfw: f64, kind: [f64; 4], records: &[&[f64]]) -> Result<ResonanceRange> {
        let [lru, lrf, nro, naps] = kind;
        let mut text = numbers(&[92235.0, 233.0, 0.0, 0.0, 1.0, 0.0]);
        text += &numbers(&[92235.0, 1.0, 0.0, lfw, 2.0, 0.0]);
        text += &numbers(&[1.0, 100.0, lru, lrf, nro, naps]);
        for record in records {
            text += &numbers(record);
        }
        text += &numbers(&[100.0, 900.0, 1.0, 2.0, 0.0, 0.0]);
        text += &numbers(&[2.5, 0.9, 0.0, 0.0, 1.0, 0.0]);
        text += &numbers(&[233.0, -0.1, 1.0, 1.0, 6.0, 1.0]);
        text += &numbers(&[500.0, 3.0, 1.5, 1.0, 0.25, 0.125]);
        let mut reader = Reader::new(&text);
        let mut isotopes = parse_mf2(&mut reader)?.isotopes;
        assert_eq!(reader.remaining(), 0);
        let after = isotopes[0].ranges.pop().unwrap();
        assert_eq!((after.el, after.eh, after.ape), (100.0, 900.0, None));
        let ResonanceParameters::BreitWigner(after) = after.parameters else {
            panic!("the second range: {:?}", after.parameters);
        };
        let section = BreitWignerSection {
            awri: 233.0,
            qx: -0.1,
            l: 1,
            lrx: 1,
            resonances: vec![BreitWignerResonance {
                er: 500.0,
                aj: 3.0,
                gt: 1.5,
                gn: 1.0,
                gg: 0.25,
                gf: 0.125,
            }],
        };
        assert_eq!((after.spi, after.ap), (2.5, 0.9));
        assert_eq!(after.sections, [section]);
        Ok(isotopes[0].ranges.pop().unwrap())
    }

    #[test]
    fn a_scattering_radius_can_depend_on_energy() {
        let range = read(
            0.0,
            [1.0, 3.0, 1.0, 2.0],
            &[
                &[0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
                &[2.0, 2.0],
                &[1.0, 0.8, 100.0, 0.9],
                &[2.5, 0.7, 0.0, 0.0, 2.0, 2.0],
                &[233.0, 0.0, 0.0, 0.0, 12.0, 2.0],
                &[3.0, -2.0, 0.1, 0.2, 0.3, -0.4],
                &[9.0, 3.0, 0.5, 0.6, 0.7, 0.8],
                &[233.0, 0.6, 1.0, 0.0, 0.0, 0.0],
            ],
        )
        .unwrap();
        assert_eq!((range.lru, range.lrf, range.naps), (1, 3, 2));
        assert_eq!(range.ape.unwrap().y, [0.8, 0.9]);
        let ResonanceParameters::ReichMoore(read) = range.parameters else {
            panic!("{:?}", range.parameters);
        };
        assert_eq!((read.spi, read.ap), (2.5, 0.7));
        let [first, second] = &read.sections[..] else {
            panic!("two sections: {:?}", read.sections);
        };
        assert_eq!((first.l, first.apl, first.resonances.len()), (0, 0.0, 2));
        let resonance = ReichMooreResonance {
            er: 3.0,
            aj: -2.0,
            gn: 0.1,
            gg: 0.2,
            gfa: 0.3,
            gfb: -0.4,
        };
        assert_eq!(first.resonances[0], resonance);
        assert_eq!((second.l, second.apl, second.resonances.len()), (1, 0.6, 0));
    }

    /// Two particle pairs, and a group with the given flags of six channels, so that a
    /// resonance takes two lines, and a group of one channel without resonances.
    fn r_matrix(kbk: f64, kps: f64, extra: &[&[f64]]) -> Result<RMatrixLimited> {
        let channels: Vec<f64> = (0..6)
            .flat_map(|c| [if c == 0 { 1.0 } else { 2.0 }, 1.0, 0.5, 0.0, 0.8, 0.9])
            .collect();
        let widths: Vec<f64> = (0..24).map(f64::from).collect();
        let mut records: Vec<&[f64]> = vec![
            &[0.0, 0.0, 0.0, 3.0, 2.0, 0.0],
            &[0.0, 0.0, 2.0, 0.0, 24.0, 4.0],
            &[0.0, 236.0, 0.0, 92.0, 1.0, 0.0],
            &[6.5, 0.0, 0.0, 102.0, 0.0, 0.0],
            &[1.0, 235.0, 0.0, 92.0, 0.5, 2.5],
            &[0.0, 1.0, 0.0, 2.0, 0.0, 1.0],
        ];
        let group = [3.0, 0.0, kbk, kps, 36.0, 6.0];
        records.extend([&group[..], &channels]);
        records.extend([&[0.0, 0.0, 0.0, 2.0, 24.0, 4.0][..], &widths]);
        records.extend(extra);
        records.extend([
            &[-2.0, 0.0, 0.0, 0.0, 6.0, 1.0][..],
            &[2.0, 0.0, 0.5, 0.0, 0.8, 0.9],
            &[0.0, 0.0, 0.0, 0.0, 6.0, 1.0],
            &[0.0; 6],
        ]);
        match read(0.0, [1.0, 7.0, 0.0, 0.0], &records)?.parameters {
            ResonanceParameters::RMatrixLimited(read) => Ok(*read),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_r_matrix_has_groups_of_channels_and_resonances() {
        let read = r_matrix(0.0, 0.0, &[]).unwrap();
        assert_eq!((read.ifg, read.krm, read.krl), (0, 3, 0));
        let [capture, elastic] = read.particle_pairs[..] else {
            panic!("two pairs: {:?}", read.particle_pairs);
        };
        assert_eq!((capture.mt, capture.q, capture.mb), (102, 6.5, 236.0));
        assert_eq!((elastic.mt, elastic.pnt, elastic.ib), (2, 1.0, 2.5));
        let [full, empty] = &read.spin_groups[..] else {
            panic!("two groups: {:?}", read.spin_groups);
        };
        let channel = Channel {
            pair: 1,
            l: 1,
            sch: 0.5,
            bnd: 0.0,
            ape: 0.8,
            apt: 0.9,
        };
        assert_eq!((full.aj, full.channels.len()), (3.0, 6));
        assert_eq!((full.channels[0].pair, full.channels[5]), (0, channel));
        // The last five numbers of each resonance's second line are not data.
        let resonance = |first: f64| RMatrixResonance {
            er: first,
            gam: (1..=6).map(|c| first + f64::from(c)).collect(),
        };
        assert_eq!(full.resonances, [resonance(0.0), resonance(12.0)]);
        assert_eq!((empty.aj, empty.channels.len()), (-2.0, 1));
        assert!(empty.resonances.is_empty());
    }

    #[test]
    fn a_background_and_phase_shifts_are_passed_over() {
        let table: [&[f64]; 3] = [
            &[0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
            &[2.0, 2.0],
            &[1.0, 0.1, 100.0, 0.2],
        ];
        let mut background: Vec<&[f64]> = vec![&[0.0, 0.0, 2.0, 1.0, 0.0, 0.0]];
        background.extend(table);
        background.extend(table);
        background.extend([
            &[0.0, 0.0, 3.0, 2.0, 0.0, 0.0][..],
            &[1.0, 9.0, 0.0, 0.0, 5.0, 0.0],
            &[0.1, 0.2, 0.3, 0.4, 0.5],
            &[0.0, 0.0, 4.0, 0.0, 0.0, 0.0],
            &[0.0, 0.0, 5.0, 3.0, 0.0, 0.0],
            &[1.0, 9.0, 0.0, 0.0, 3.0, 0.0],
            &[0.1, 0.2, 0.3],
        ]);
        let mut phases: Vec<&[f64]> = Vec::new();
        for channel in 0..6 {
            if channel == 2 {
                phases.extend([&[0.0, 0.0, 0.0, 0.0, 1.0, 1.0], &[0.0; 6][..]]);
                phases.extend(table);
                phases.extend(table);
            } else {
                phases.extend([&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0], &[0.0; 6][..]]);
            }
        }
        let plain = r_matrix(0.0, 0.0, &[]).unwrap();
        let both = [background.clone(), phases.clone()].concat();
        for (kbk, kps, extra) in [(4.0, 0.0, background), (0.0, 1.0, phases), (4.0, 1.0, both)] {
            let read = r_matrix(kbk, kps, &extra).unwrap();
            let group = &read.spin_groups[0];
            assert_eq!((group.kbk as f64, group.kps as f64), (kbk, kps));
            assert_eq!(group.resonances, plain.spin_groups[0].resonances);
            assert_eq!(read.spin_groups[1], plain.spin_groups[1]);
        }
        let unknown = r_matrix(1.0, 0.0, &[&[0.0, 0.0, 1.0, 4.0, 0.0, 0.0]]);
        assert!(unknown.unwrap_err().to_string().contains("LBK=4"));
    }

    fn unresolved(lfw: f64, lrf: f64, records: &[&[f64]]) -> Result<Unresolved> {
        match read(lfw, [2.0, lrf, 0.0, 0.0], records)?.parameters {
            ResonanceParameters::Unresolved(read) => Ok(read),
            other => panic!("{other:?}"),
        }
    }

    fn row([e, d, gx, gn0, gg, gf]: [f64; 6]) -> UnresolvedRow {
        UnresolvedRow {
            e,
            d,
            gx,
            gn0,
            gg,
            gf,
        }
    }

    #[test]
    fn unresolved_parameters_have_three_layouts() {
        let nothing_by_energy = unresolved(
            0.0,
            1.0,
            &[
                &[2.5, 0.9, 1.0, 0.0, 1.0, 0.0],
                &[233.0, 0.0, 2.0, 0.0, 12.0, 2.0],
                &[10.0, 3.0, 1.0, 0.5, 0.04, 0.0],
                &[20.0, 4.0, 2.0, 0.6, 0.05, 0.0],
            ],
        )
        .unwrap();
        assert_eq!((nothing_by_energy.spi, nothing_by_energy.ap), (2.5, 0.9));
        assert_eq!(nothing_by_energy.lssf, 1);
        let [section] = &nothing_by_energy.sections[..] else {
            panic!("one section: {nothing_by_energy:?}");
        };
        assert_eq!((section.awri, section.l), (233.0, 2));
        let spin = UnresolvedSpin {
            aj: 4.0,
            int: 2,
            amux: 1.0,
            amun: 2.0,
            amuf: 1.0,
            rows: vec![row([1.0, 20.0, 0.0, 0.6, 0.05, 0.0])],
        };
        assert_eq!((section.spins.len(), &section.spins[1]), (2, &spin));

        let fission: [&[f64]; 6] = [
            &[2.5, 0.9, 1.0, 0.0, 2.0, 1.0],
            &[1.0, 100.0],
            &[233.0, 0.0, 2.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 2.0, 3.0, 8.0, 0.0],
            &[20.0, 4.0, 2.0, 0.6, 0.05, 0.0],
            &[0.7, 0.8],
        ];
        let read = unresolved(1.0, 1.0, &fission).unwrap();
        let spin = UnresolvedSpin {
            amuf: 3.0,
            rows: vec![
                row([1.0, 20.0, 0.0, 0.6, 0.05, 0.7]),
                row([100.0, 20.0, 0.0, 0.6, 0.05, 0.8]),
            ],
            ..spin
        };
        assert_eq!((read.spi, read.ap, read.lssf), (2.5, 0.9, 1));
        assert_eq!(
            (read.sections[0].l, &read.sections[0].spins[..]),
            (2, &[spin][..])
        );
        let mut short = fission;
        short[3] = &[0.0, 0.0, 2.0, 3.0, 7.0, 0.0];
        assert!(unresolved(1.0, 1.0, &short).is_err());

        for lfw in [0.0, 1.0] {
            let all_by_energy = unresolved(
                lfw,
                2.0,
                &[
                    &[2.5, 0.9, 0.0, 0.0, 1.0, 0.0],
                    &[233.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                    &[3.0, 0.0, 5.0, 0.0, 18.0, 2.0],
                    &[0.0, 0.0, 1.0, 2.0, 0.0, 3.0],
                    &[1.0, 10.0, 0.1, 0.2, 0.3, 0.4],
                    &[100.0, 9.0, 0.5, 0.6, 0.7, 0.8],
                ],
            )
            .unwrap();
            let spin = UnresolvedSpin {
                aj: 3.0,
                int: 5,
                amux: 1.0,
                amun: 2.0,
                amuf: 3.0,
                rows: vec![
                    row([1.0, 10.0, 0.1, 0.2, 0.3, 0.4]),
                    row([100.0, 9.0, 0.5, 0.6, 0.7, 0.8]),
                ],
            };
            assert_eq!(all_by_energy.sections[0].spins, [spin]);
        }
    }

    #[test]
    fn unknown_resonance_formats_are_refused() {
        let error = |lru, lrf| {
            read(0.0, [lru, lrf, 0.0, 0.0], &[])
                .unwrap_err()
                .to_string()
        };
        assert!(error(1.0, 4.0).contains("Adler-Adler"));
        assert!(error(1.0, 5.0).contains("LRF=5"));
        assert!(error(3.0, 1.0).contains("LRU=3"));
    }
}
