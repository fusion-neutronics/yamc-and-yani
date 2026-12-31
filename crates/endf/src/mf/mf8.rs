//! MF=8, what fission and decay leave behind, and the production of isomers in
//! MF=9 and MF=10. The layouts are those of ENDF-102 chapters 8 to 10, whose
//! names the fields keep.

use crate::error::Result;
use crate::function::Tabulated1D;
use crate::records::{ListRecord, Reader};

/// A value and its uncertainty of one standard deviation.
pub type WithUncertainty = (f64, f64);

/// The rows of `N` numbers a LIST record is made of. A last row that the record
/// cuts short is completed with zeros, which is what a blank field means.
fn rows<const N: usize>(values: &[f64]) -> Vec<[f64; N]> {
    let row = |short: &[f64]| std::array::from_fn(|i| short.get(i).copied().unwrap_or(0.0));
    values.chunks(N).map(row).collect()
}

/// The first `count` rows. A file with fewer has zeros for the rest.
fn counted<const N: usize>(values: &[f64], count: i64) -> Vec<[f64; N]> {
    let mut rows = rows(values);
    rows.resize(count.max(0) as usize, [0.0; N]);
    rows
}

/// The radioactive nuclides a reaction makes (section 8.2).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf8 {
    pub za: i64,
    pub awr: f64,
    pub lis: i64,
    pub liso: i64,
    pub subsections: Vec<ProductionSubsection>,
}

/// One state of one nuclide that a reaction makes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ProductionSubsection {
    pub zap: f64,
    /// How far the state is above the ground state, in eV.
    pub elfs: f64,
    /// The file that says how much of it is made: 3, 6, 9 or 10.
    pub lmf: i64,
    pub lfs: i64,
    /// HL, RTYP, ZAN, BR, END and CT of each decay on the way to a stable nuclide.
    /// `None` where the file leaves them to MT=457 of the decay data (NO=1).
    pub decays: Option<Vec<[f64; 6]>>,
}

/// Read what a reaction makes.
pub fn parse_mf8(reader: &mut Reader) -> Result<Mf8> {
    let head = reader.head_record()?;
    let subsection = |_| {
        // Without the decays the record is a CONT, which is a LIST of nothing.
        let list = reader.list_record()?;
        Ok(ProductionSubsection {
            zap: list.cont.c1,
            elfs: list.cont.c2,
            lmf: list.cont.l1,
            lfs: list.cont.l2,
            decays: (head.n2 == 0).then(|| rows(&list.values)),
        })
    };
    Ok(Mf8 {
        za: head.za,
        awr: head.awr,
        lis: head.l1,
        liso: head.l2,
        subsections: (0..head.n1).map(subsection).collect::<Result<_>>()?,
    })
}

/// The yields of the products of fission, before their decay (MT=454) or after it
/// (MT=459), from section 8.3.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf8Mt454 {
    pub za: i64,
    pub awr: f64,
    pub sets: Vec<YieldSet>,
}

/// The yields at one energy.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct YieldSet {
    pub energy: f64,
    /// How to interpolate from the energy before. The first set has none, and the
    /// file has the number of sets after it (LE) in the same place.
    pub interpolation: Option<i64>,
    pub products: Vec<FissionProduct>,
}

/// The yield of one state of one nuclide.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FissionProduct {
    pub zafp: i64,
    /// Which isomer it is, 0 for the ground state.
    pub fps: i64,
    pub y: WithUncertainty,
}

/// Read the yields of the products of fission.
pub fn parse_mf8_mt454(reader: &mut Reader) -> Result<Mf8Mt454> {
    let head = reader.head_record()?;
    let set = |i| {
        let list = reader.list_record()?;
        let product = |[zafp, fps, y, dy]: [f64; 4]| FissionProduct {
            zafp: zafp as i64,
            fps: fps as i64,
            y: (y, dy),
        };
        let products = counted(&list.values, list.cont.n2);
        Ok(YieldSet {
            energy: list.cont.c1,
            interpolation: (i > 0).then_some(list.cont.l1),
            products: products.into_iter().map(product).collect(),
        })
    };
    Ok(Mf8Mt454 {
        za: head.za,
        awr: head.awr,
        sets: (0..head.l1).map(set).collect::<Result<_>>()?,
    })
}

/// The decay of one state of one nuclide (section 8.4).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf8Mt457 {
    pub za: i64,
    pub awr: f64,
    pub lis: i64,
    pub liso: i64,
    pub stable: bool,
    pub spi: f64,
    pub par: f64,
    /// In seconds. `None` for a stable nuclide.
    pub half_life: Option<WithUncertainty>,
    /// The average energy of each kind of radiation, in the order of section 8.4.2:
    /// three kinds, or those three and the fourteen they are made of.
    pub ex: Vec<WithUncertainty>,
    pub modes: Vec<Mode>,
    pub spectra: Vec<Spectrum>,
}

/// One way a nuclide decays.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mode {
    pub rtyp: f64,
    /// Which isomer is left, 0 for the ground state.
    pub rfs: i64,
    pub q: WithUncertainty,
    pub br: WithUncertainty,
}

/// The energies of one kind of radiation: lines, a continuum or both.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Spectrum {
    pub styp: i64,
    /// What the intensities of the lines are multiplied by.
    pub fd: WithUncertainty,
    pub er_av: WithUncertainty,
    /// What the continuum is multiplied by.
    pub fc: WithUncertainty,
    /// `None` where the file has only a continuum (LCON=1).
    pub lines: Option<Vec<Line>>,
    /// `None` where the file has only lines (LCON=0).
    pub continuum: Option<Continuum>,
    /// The covariance of the continuum, as the file has it (LCOV=1 or 3).
    pub continuum_covariance: Option<ListRecord>,
    /// The covariance of the lines, as the file has it (LCOV=2 or 3).
    pub lines_covariance: Option<ListRecord>,
}

/// Radiation of one energy.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Line {
    pub er: WithUncertainty,
    /// The decay it comes from.
    pub rtyp: f64,
    /// 1 for an allowed transition, 2 for a first forbidden one and so on, 0 where
    /// the file does not say.
    pub transition: f64,
    pub ri: WithUncertainty,
    /// The internal pair formation coefficient of a gamma ray, or the intensity of
    /// the positrons.
    pub ris: Option<WithUncertainty>,
    /// The internal conversion coefficients: total, K shell and L shell.
    ///
    /// Each of these is `None` where the record ends before it, which is not the
    /// same as zero. One spectrum can have records of different lengths.
    pub conversion: [Option<WithUncertainty>; 3],
}

/// Radiation of every energy, as a probability per eV.
#[derive(Debug, Clone, PartialEq)]
pub struct Continuum {
    pub rtyp: f64,
    pub rp: Tabulated1D,
}

/// Read the decay of a nuclide.
pub fn parse_mf8_mt457(reader: &mut Reader) -> Result<Mf8Mt457> {
    let head = reader.head_record()?;
    let stable = head.n1 == 1;
    let averages = reader.list_record()?;
    let modes = reader.list_record()?;
    let mut decay = Mf8Mt457 {
        za: head.za,
        awr: head.awr,
        lis: head.l1,
        liso: head.l2,
        stable,
        spi: modes.cont.c1,
        par: modes.cont.c2,
        ..Default::default()
    };
    // The two records of a stable nuclide hold zeros but for its spin and parity.
    if stable {
        return Ok(decay);
    }
    decay.half_life = Some((averages.cont.c1, averages.cont.c2));
    decay.ex = rows(&averages.values)
        .into_iter()
        .map(|[e, de]| (e, de))
        .collect();
    let mode = |[rtyp, rfs, q, dq, br, dbr]: [f64; 6]| Mode {
        rtyp,
        rfs: rfs as i64,
        q: (q, dq),
        br: (br, dbr),
    };
    decay.modes = counted(&modes.values, modes.cont.n2)
        .into_iter()
        .map(mode)
        .collect();
    decay.spectra = (0..head.n2)
        .map(|_| spectrum(reader))
        .collect::<Result<_>>()?;
    Ok(decay)
}

fn spectrum(reader: &mut Reader) -> Result<Spectrum> {
    let list = reader.list_record()?;
    let (lcon, lcov) = (list.cont.l1, list.cont.l2);
    let [[fd, dfd, er_av, der_av, fc, dfc]] = counted(&list.values, 1)[..] else {
        unreachable!("one row was asked for");
    };
    let mut spectrum = Spectrum {
        styp: list.cont.c2 as i64,
        fd: (fd, dfd),
        er_av: (er_av, der_av),
        fc: (fc, dfc),
        ..Default::default()
    };
    // The records follow in this order, each only where the flags say so.
    if lcon != 1 {
        let lines = (0..list.cont.n2).map(|_| line(reader));
        spectrum.lines = Some(lines.collect::<Result<_>>()?);
    }
    if lcon != 0 {
        let tab1 = reader.tab1_record()?;
        spectrum.continuum = Some(Continuum {
            rtyp: tab1.c1,
            rp: tab1.table,
        });
        if lcov == 1 || lcov == 3 {
            spectrum.continuum_covariance = Some(reader.list_record()?);
        }
    }
    if lcov == 2 || lcov == 3 {
        spectrum.lines_covariance = Some(reader.list_record()?);
    }
    Ok(spectrum)
}

fn line(reader: &mut Reader) -> Result<Line> {
    let list = reader.list_record()?;
    // Value and uncertainty `i` after RTYP and TYPE, if the record goes that far.
    let pair = |i: usize| match list.values.get(2 * i + 2..2 * i + 4) {
        Some(&[value, sigma]) => Some((value, sigma)),
        _ => None,
    };
    Ok(Line {
        er: (list.cont.c1, list.cont.c2),
        rtyp: list.values.first().copied().unwrap_or_default(),
        transition: list.values.get(1).copied().unwrap_or_default(),
        ri: pair(0).unwrap_or_default(),
        ris: pair(1),
        conversion: [pair(2), pair(3), pair(4)],
    })
}

/// How much of each state of its products a reaction makes: a number per reaction
/// in MF=9, a cross section in MF=10.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf9Mf10 {
    pub za: i64,
    pub awr: f64,
    pub lis: i64,
    pub levels: Vec<IsomerLevel>,
}

/// One state of one product.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IsomerLevel {
    pub qm: f64,
    pub qi: f64,
    pub izap: i64,
    pub lfs: i64,
    /// The number or the cross section, by the energy of the neutron.
    pub func: Tabulated1D,
}

/// Read an MF=9 or MF=10 section.
pub fn parse_mf9_mf10(reader: &mut Reader) -> Result<Mf9Mf10> {
    let head = reader.head_record()?;
    let level = |_| {
        let tab1 = reader.tab1_record()?;
        Ok(IsomerLevel {
            qm: tab1.c1,
            qi: tab1.c2,
            izap: tab1.l1,
            lfs: tab1.l2,
            func: tab1.table,
        })
    };
    Ok(Mf9Mf10 {
        za: head.za,
        awr: head.awr,
        lis: head.l1,
        levels: (0..head.n1).map(level).collect::<Result<_>>()?,
    })
}

#[cfg(test)]
mod tests {
    use crate::material::Material;

    const IN115: &[u8] = include_bytes!("../../fixtures/n-049_In-115_trimmed.endf.xz");

    #[test]
    fn reads_isomer_production() {
        let m = Material::from_str(&crate::testdata::text(IN115)).unwrap();
        // In-115 (n,gamma) populating the In-116 first isomeric state. This is
        // where an isomeric branching ratio comes from.
        let mf9 = m.mf9(102).expect("MF=9 MT=102 is present");
        assert_eq!(mf9.levels.len(), 1);

        let level = &mf9.levels[0];
        assert_eq!(level.izap, 49116, "the product is In-116");
        assert_eq!(level.lfs, 1, "the first isomeric state");
        // MF=9 gives a multiplicity, so it is bounded by one.
        assert!(!level.func.x.is_empty());
        assert!(level.func.y.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }

    #[test]
    fn reads_isomer_production_cross_sections() {
        let m = Material::from_str(&crate::testdata::text(IN115)).unwrap();
        // MF=10 carries a cross section for the same kind of product.
        let mf10 = m.mf10(16).expect("MF=10 MT=16 is present");
        let level = &mf10.levels[0];
        assert_eq!(level.izap, 49114, "(n,2n) leaves In-114");
        assert!(level.func.y.iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn reads_radioactive_production() {
        let m = Material::from_str(&crate::testdata::text(IN115)).unwrap();
        let mf8 = m.mf8(102).expect("MF=8 MT=102 is present");
        assert!(!mf8.subsections.is_empty());
        // NO=1: the decay chain is in MT=457 rather than here.
        assert_eq!(mf8.subsections[0].decays, None);
    }
}
