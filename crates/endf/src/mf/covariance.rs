//! Covariances: files 31, 33, 34, 35 and 40.
//!
//! ENDF-102 (2023), the chapters of the same numbers. A covariance is a sum of
//! blocks, and in all of these files a block has one of the layouts of section
//! 33.2.2. The names of the fields are the manual's.

use super::rows;
use crate::error::{Error, Result};
use crate::records::Reader;

/// A block that is worked out from the covariances of other reactions, or of a
/// standard (an "NC-type sub-subsection", section 33.2.2.1).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NcSubsection {
    pub lty: i64,
    pub e1: f64,
    pub e2: f64,
    /// LTY=0: the cross section is the sum of `ci` times that of reaction `xmti`.
    pub nci: i64,
    pub ci: Vec<f64>,
    pub xmti: Vec<f64>,
    /// Any other LTY: the standard the cross section was measured against, and the
    /// weight of those measurements from each energy on.
    pub mats: i64,
    pub mts: i64,
    pub nei: i64,
    pub xmfs: f64,
    pub xlfss: f64,
    pub ei: Vec<f64>,
    pub wei: Vec<f64>,
}

impl NcSubsection {
    fn read(reader: &mut Reader) -> Result<NcSubsection> {
        let lty = reader.cont_record()?.l2;
        let list = reader.list_record()?;
        let mut block = NcSubsection {
            lty,
            e1: list.cont.c1,
            e2: list.cont.c2,
            ..Default::default()
        };
        let mut pairs = rows(&list.values).into_iter().map(|[a, b]| (a, b));
        if lty == 0 {
            block.nci = list.cont.n2;
            (block.ci, block.xmti) = pairs.unzip();
        } else {
            (block.mats, block.mts) = (list.cont.l1, list.cont.l2);
            block.nei = list.cont.n2;
            (block.xmfs, block.xlfss) = pairs.next().unwrap_or_default();
            (block.ei, block.wei) = pairs.unzip();
        }
        Ok(block)
    }
}

/// A block that is written out (an "NI-type sub-subsection", section 33.2.2.2).
///
/// LB says how it is laid out. The fields its layout has no use for are zero or
/// empty.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NiSubsection {
    pub lb: i64,
    /// How many numbers the block has.
    pub nt: i64,
    /// LB 0 to 4, 8 and 9: `np` pairs of an energy and a value. The last `lt` of
    /// them are the second table (`el`, `fl`), which LB 3 and 4 have.
    pub lt: i64,
    pub np: i64,
    /// The energies of the first table, or of LB=5 and 7.
    pub ek: Vec<f64>,
    pub fk: Vec<f64>,
    pub el: Vec<f64>,
    pub fl: Vec<f64>,
    /// LB=5 and 7: a matrix on `ne` energies, row by row. With `ls` = 1 it is
    /// symmetric and each row starts at the diagonal.
    pub ls: i64,
    pub ne: i64,
    pub fkk: Vec<f64>,
    /// LB=6: a matrix with `ner` energies for its rows and `nec` for its columns.
    pub ner: i64,
    pub nec: i64,
    pub er: Vec<f64>,
    pub ec: Vec<f64>,
    pub fkl: Vec<f64>,
}

/// The first `count` values and the others. A damaged record may have fewer.
fn split(values: &[f64], count: i64) -> (&[f64], &[f64]) {
    let count = usize::try_from(count).unwrap_or(0);
    values.split_at(count.min(values.len()))
}

fn table(values: &[f64]) -> (Vec<f64>, Vec<f64>) {
    rows(values).into_iter().map(|[e, f]| (e, f)).unzip()
}

impl NiSubsection {
    /// Reads one block, which must have one of the given layouts, and the two
    /// numbers in front of it. Only file 35 has a use for these.
    fn read(reader: &mut Reader, layouts: &[i64]) -> Result<([f64; 2], NiSubsection)> {
        let list = reader.list_record()?;
        let (values, count) = (&list.values, list.cont.n2);
        let (lb, nt) = (list.cont.l2, list.cont.n1);
        if !layouts.contains(&lb) {
            return Err(Error::Unsupported {
                what: "a covariance layout (LB) that the format does not allow there",
            });
        }
        let mut block = NiSubsection {
            lb,
            nt,
            ..Default::default()
        };
        match lb {
            5 | 7 => {
                (block.ls, block.ne) = (list.cont.l1, count);
                let (energies, matrix) = split(values, count);
                (block.ek, block.fkk) = (energies.to_vec(), matrix.to_vec());
            }
            6 => {
                // NT is 1 + NER NEC.
                (block.ner, block.nec) = (count, (nt - 1).checked_div(count).unwrap_or(0));
                let (rows, rest) = split(values, block.ner);
                let (columns, matrix) = split(rest, block.nec);
                (block.er, block.ec) = (rows.to_vec(), columns.to_vec());
                block.fkl = matrix.to_vec();
            }
            _ => {
                (block.lt, block.np) = (list.cont.l1, count);
                // LB 8 and 9 have one table, whatever is in the field of LT.
                let in_second = if lb < 8 { block.lt } else { 0 };
                let (first, second) = split(values, 2 * (block.np - in_second));
                (block.ek, block.fk) = table(first);
                (block.el, block.fl) = table(second);
            }
        }
        Ok(([list.cont.c1, list.cont.c2], block))
    }
}

/// The covariance of one reaction with another (section 33.2.1).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf33Subsection {
    /// The other one's file (0 for the same file), excited state, material and MT.
    pub xmf1: f64,
    pub xlfs1: f64,
    pub mat1: i64,
    pub mt1: i64,
    pub nc_subsections: Vec<NcSubsection>,
    pub ni_subsections: Vec<NiSubsection>,
}

impl Mf33Subsection {
    fn read(reader: &mut Reader) -> Result<Mf33Subsection> {
        let head = reader.cont_record()?;
        let mut subsection = Mf33Subsection {
            xmf1: head.c1,
            xlfs1: head.c2,
            mat1: head.l1,
            mt1: head.l2,
            ..Default::default()
        };
        for _ in 0..head.n1 {
            subsection.nc_subsections.push(NcSubsection::read(reader)?);
        }
        for _ in 0..head.n2 {
            let (_, block) = NiSubsection::read(reader, &[0, 1, 2, 3, 4, 5, 6, 8, 9])?;
            subsection.ni_subsections.push(block);
        }
        Ok(subsection)
    }
}

/// File 33, the covariances of a cross section, or file 31, those of the number of
/// neutrons per fission (section 33.2).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf33 {
    pub za: i64,
    pub awr: f64,
    /// If not zero, the reaction is a part of the lumped reaction MTL, and the
    /// covariances are in that one's section.
    pub mtl: i64,
    pub subsections: Vec<Mf33Subsection>,
}

pub fn parse_mf33(reader: &mut Reader) -> Result<Mf33> {
    let head = reader.head_record()?;
    let subsections = (0..head.n2).map(|_| Mf33Subsection::read(reader));
    Ok(Mf33 {
        za: head.za,
        awr: head.awr,
        mtl: head.l2,
        subsections: subsections.collect::<Result<_>>()?,
    })
}

/// The covariance of two Legendre coefficients.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LegendrePair {
    /// The order of this reaction's coefficient and of the other's.
    pub l: i64,
    pub l1: i64,
    /// The frame: 1 is the laboratory, 2 the centre of mass and 0 that of file 4.
    pub lct: i64,
    pub blocks: Vec<NiSubsection>,
}

/// The covariance of one angular distribution with another.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf34Subsection {
    pub mat1: i64,
    pub mt1: i64,
    /// How many coefficients of this reaction and of the other have covariances.
    pub nl: i64,
    pub nl1: i64,
    pub pairs: Vec<LegendrePair>,
}

/// File 34: the covariances of an angular distribution (section 34.2).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf34 {
    pub za: i64,
    pub awr: f64,
    pub ltt: i64,
    pub subsections: Vec<Mf34Subsection>,
}

/// `mt` is the reaction the section is for.
pub fn parse_mf34(reader: &mut Reader, mt: i64) -> Result<Mf34> {
    let head = reader.head_record()?;
    let mut subsections = Vec::new();
    for _ in 0..head.n2 {
        let c = reader.cont_record()?;
        let (mat1, mt1, nl, nl1) = (c.l1, c.l2, c.n1, c.n2);
        // Of a reaction with itself, only the pairs with L1 >= L are there. Some
        // files have a zero for its own MT.
        let count = if mt1 == mt || mt1 == 0 {
            nl * (nl + 1) / 2
        } else {
            nl * nl1
        };
        let mut pairs = Vec::new();
        for _ in 0..count {
            let c = reader.cont_record()?;
            let blocks = (0..c.n2).map(|_| {
                let (_, mut block) = NiSubsection::read(reader, &[0, 1, 2, 5, 6])?;
                if block.lb < 3 {
                    // What is NP elsewhere is called NE here, and there is no LT.
                    (block.ne, block.np) = (block.np, 0);
                }
                Ok(block)
            });
            pairs.push(LegendrePair {
                l: c.l1,
                l1: c.l2,
                lct: c.n1,
                blocks: blocks.collect::<Result<_>>()?,
            });
        }
        subsections.push(Mf34Subsection {
            mat1,
            mt1,
            nl,
            nl1,
            pairs,
        });
    }
    Ok(Mf34 {
        za: head.za,
        awr: head.awr,
        ltt: head.l2,
        subsections,
    })
}

/// The covariance of the shares of a spectrum in bins of the outgoing energy, for
/// incident energies from `e1` to `e2`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf35Block {
    pub e1: f64,
    pub e2: f64,
    /// Always LB=7: a matrix as that of LB=5, but of absolute covariances.
    pub block: NiSubsection,
}

/// File 35: the covariances of an energy distribution (section 35.2).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf35 {
    pub za: i64,
    pub awr: f64,
    pub blocks: Vec<Mf35Block>,
}

pub fn parse_mf35(reader: &mut Reader) -> Result<Mf35> {
    let head = reader.head_record()?;
    let blocks = (0..head.n1).map(|_| {
        let ([e1, e2], block) = NiSubsection::read(reader, &[7])?;
        Ok(Mf35Block { e1, e2, block })
    });
    Ok(Mf35 {
        za: head.za,
        awr: head.awr,
        blocks: blocks.collect::<Result<_>>()?,
    })
}

/// The covariances of the cross section for making one state of one nuclide.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf40Subsection {
    pub qm: f64,
    pub qi: f64,
    pub izap: i64,
    pub lfs: i64,
    /// Laid out as in file 33.
    pub covariances: Vec<Mf33Subsection>,
}

/// File 40: the covariances of the production of radioactive nuclides (section
/// 40.2).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf40 {
    pub za: i64,
    pub awr: f64,
    pub lis: i64,
    pub subsections: Vec<Mf40Subsection>,
}

pub fn parse_mf40(reader: &mut Reader) -> Result<Mf40> {
    let head = reader.head_record()?;
    let subsections = (0..head.n1).map(|_| {
        let c = reader.cont_record()?;
        let covariances = (0..c.n2).map(|_| Mf33Subsection::read(reader));
        Ok(Mf40Subsection {
            qm: c.c1,
            qi: c.c2,
            izap: c.l1,
            lfs: c.l2,
            covariances: covariances.collect::<Result<_>>()?,
        })
    });
    Ok(Mf40 {
        za: head.za,
        awr: head.awr,
        lis: head.l1,
        subsections: subsections.collect::<Result<_>>()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A LIST record: L1, L2, N1, N2 and the values.
    fn list(head: [i64; 4], values: &[f64]) -> String {
        let [l1, l2, n1, n2] = head.map(i);
        let mut text = line([f(0.5), f(1.5), l1, l2, n1, n2]);
        for row in values.chunks(6) {
            let field = |k: usize| row.get(k).map_or(" ".repeat(11), |v| f(*v));
            text += &line(std::array::from_fn(field));
        }
        text
    }

    fn block(head: [i64; 4], values: &[f64]) -> Result<NiSubsection> {
        let text = list(head, values);
        let every = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        NiSubsection::read(&mut Reader::new(&text), &every).map(|(_, block)| block)
    }

    #[test]
    fn a_table_of_pairs_ends_where_the_second_one_starts() {
        let v = [1.0, 0.1, 2.0, 0.2, 3.0, 0.3];
        let one = block([0, 1, 6, 3], &v).unwrap();
        assert_eq!((one.lb, one.nt, one.lt, one.np), (1, 6, 0, 3));
        assert_eq!((one.ek, one.fk), (vec![1.0, 2.0, 3.0], vec![0.1, 0.2, 0.3]));
        assert!(one.el.is_empty() && one.fl.is_empty());

        let two = block([1, 4, 6, 3], &v).unwrap();
        assert_eq!((two.ek, two.fk), (vec![1.0, 2.0], vec![0.1, 0.2]));
        assert_eq!((two.el, two.fl), (vec![3.0], vec![0.3]));

        // LB=8 has no second table, even if the field of LT has a number.
        let short_range = block([1, 8, 6, 3], &v).unwrap();
        assert_eq!(short_range.ek.len(), 3);
        assert!(short_range.el.is_empty());
    }

    #[test]
    fn a_matrix_follows_its_energies() {
        // NT = 1 + NER NEC = 7: two energies of rows and three of columns.
        let v = [1.0, 2.0, 10.0, 20.0, 30.0, 0.5, 0.6];
        let b = block([0, 6, 7, 2], &v).unwrap();
        assert_eq!((b.ner, b.nec), (2, 3));
        assert_eq!((b.er, b.ec), (vec![1.0, 2.0], vec![10.0, 20.0, 30.0]));
        assert_eq!(b.fkl, vec![0.5, 0.6]);

        let b = block([1, 5, 6, 3], &[1.0, 2.0, 3.0, 0.1, 0.2, 0.3]).unwrap();
        assert_eq!((b.ls, b.ne), (1, 3));
        assert_eq!((b.ek, b.fkk), (vec![1.0, 2.0, 3.0], vec![0.1, 0.2, 0.3]));
    }

    /// Counts that the record cannot have do not make the reader fail. Whoever uses
    /// the block compares the lengths.
    #[test]
    fn impossible_counts_leave_the_tables_short() {
        assert!(block([0, 6, 3, 0], &[1.0, 2.0, 3.0]).unwrap().er.is_empty());
        assert_eq!(block([0, 5, 2, 9], &[1.0, 2.0]).unwrap().ek.len(), 2);
        assert!(block([5, 3, 2, 1], &[1.0, 2.0]).unwrap().ek.is_empty());
        assert_eq!(block([0, 1, 2, -4], &[1.0, 2.0]).unwrap().el.len(), 1);
    }

    #[test]
    fn a_derived_block_names_its_reactions_or_its_standard() {
        let contents = |lty: i64, head, values: &[f64]| {
            let text = line([f(0.0), f(0.0), i(0), i(lty), i(0), i(0)]) + &list(head, values);
            NcSubsection::read(&mut Reader::new(&text)).unwrap()
        };
        let sum = contents(0, [0, 0, 4, 2], &[1.0, 1.0, -1.0, 2.0]);
        assert_eq!((sum.lty, sum.e1, sum.e2, sum.nci), (0, 0.5, 1.5, 2));
        assert_eq!((sum.ci, sum.xmti), (vec![1.0, -1.0], vec![1.0, 2.0]));
        assert!(sum.ei.is_empty());

        let ratio = contents(1, [9228, 18, 6, 2], &[10.0, 1.0, 0.5, 0.9, 1.5, 0.0]);
        assert_eq!((ratio.mats, ratio.mts, ratio.nei), (9228, 18, 2));
        assert_eq!((ratio.xmfs, ratio.xlfss), (10.0, 1.0));
        assert_eq!((ratio.ei, ratio.wei), (vec![0.5, 1.5], vec![0.9, 0.0]));
        assert!(ratio.ci.is_empty());
    }

    #[test]
    fn a_layout_the_file_cannot_have_is_refused() {
        // LB=3 is for file 33 only, 7 for file 35 only, and 10 does not exist.
        for (lb, in_33) in [(3, true), (7, false), (10, false)] {
            let blocks = list([0, lb, 2, 1], &[1.0, 2.0]);
            let head = line([f(1001.0), f(1.0), i(0), i(1), i(0), i(1)]);
            let of_33 = head.clone() + &line([f(0.0), f(0.0), i(0), i(2), i(0), i(1)]) + &blocks;
            let read = parse_mf33(&mut Reader::new(&of_33));
            assert_eq!(read.is_ok(), in_33, "LB={lb}");
            let of_34 = head
                + &line([f(0.0), f(0.0), i(0), i(2), i(1), i(1)])
                + &line([f(0.0), f(0.0), i(1), i(1), i(0), i(1)])
                + &blocks;
            assert!(parse_mf34(&mut Reader::new(&of_34), 2).is_err(), "LB={lb}");
        }
    }

    /// Two reactions have a block for every pair of coefficients. One with itself
    /// has only those with L1 >= L, whether MT1 names it or is zero.
    #[test]
    fn a_reaction_with_itself_has_half_the_pairs() {
        for (mt1, pairs) in [(2, 3), (0, 3), (51, 4)] {
            let mut text = line([f(1001.0), f(1.0), i(0), i(1), i(0), i(1)])
                + &line([f(0.0), f(0.0), i(0), i(mt1), i(2), i(2)]);
            for l in 0..pairs {
                text += &line([f(0.0), f(0.0), i(l), i(9), i(2), i(0)]);
            }
            let read = parse_mf34(&mut Reader::new(&text), 2).unwrap();
            let l: Vec<i64> = read.subsections[0].pairs.iter().map(|p| p.l).collect();
            assert_eq!(l, (0..pairs).collect::<Vec<_>>(), "MT1={mt1}");
        }
    }

    /// An MF=35 section of `lbs.len()` blocks, each with NE=3 energies and so
    /// a 2 by 2 upper triangle of three values.
    fn mf35_text(lbs: &[i64]) -> String {
        let mut text = line([
            f(92235.0),
            f(233.0248),
            i(0),
            i(0),
            i(lbs.len() as i64),
            i(0),
        ]);
        for (k, lb) in lbs.iter().enumerate() {
            let e1 = k as f64;
            text += &line([f(e1), f(e1 + 1.0), i(1), i(*lb), i(6), i(3)]);
            text += &line([f(1.0), f(2.0), f(3.0), f(0.1), f(0.2), f(0.3)]);
        }
        text
    }

    #[test]
    fn an_mf35_section_splits_each_block_into_energies_and_matrix() {
        let mf35 = parse_mf35(&mut Reader::new(&mf35_text(&[7, 7]))).unwrap();
        assert_eq!(mf35.za, 92235);
        assert_eq!(mf35.blocks.len(), 2);
        assert_eq!((mf35.blocks[1].e1, mf35.blocks[1].e2), (1.0, 2.0));
        let b = &mf35.blocks[1].block;
        assert_eq!((b.ls, b.lb, b.ne), (1, 7, 3));
        assert_eq!(b.ek, vec![1.0, 2.0, 3.0]);
        assert_eq!(b.fkk, vec![0.1, 0.2, 0.3]);
    }

    #[test]
    fn an_mf35_block_with_an_lb_other_than_7_is_refused() {
        assert!(parse_mf35(&mut Reader::new(&mf35_text(&[7, 5]))).is_err());
    }

    fn f(v: f64) -> String {
        format!("{v:>11}")
    }
    fn i(v: i64) -> String {
        format!("{v:>11}")
    }
    fn line(fields: [String; 6]) -> String {
        format!("{:<66}9999341251\n", fields.concat())
    }

    /// MF=34 keeps its subsections, and LB holds LB rather than a copy of LS.
    #[test]
    fn mf34_keeps_its_subsections_and_reads_lb() {
        // NMT1=1; one (L, L1) pair; one NI block with LS=7 and LB=5, chosen
        // so that copying one into the other is unmistakable.
        let text = line([f(26000.0), f(55.365), i(0), i(1), i(0), i(1)])
            + &line([f(0.0), f(0.0), i(0), i(0), i(1), i(1)])
            + &line([f(0.0), f(0.0), i(1), i(1), i(1), i(1)])
            + &line([f(0.0), f(0.0), i(7), i(5), i(2), i(1)])
            + &line([f(1.0), f(2.0), f(0.0), f(0.0), f(0.0), f(0.0)]);

        let d = parse_mf34(&mut Reader::new(&text), 251).unwrap();
        assert_eq!(d.subsections.len(), 1, "the parsed subsection is kept");

        let sub = &d.subsections[0];
        assert_eq!(sub.nl, 1);
        assert_eq!(sub.pairs.len(), 1);

        let block = &sub.pairs[0].blocks[0];
        assert_eq!(block.ls, 7, "LS is the symmetry flag");
        assert_eq!(block.lb, 5, "LB is the layout, not a copy of LS");
        assert_eq!(block.nt, 2);
        assert_eq!((&block.ek[..], &block.fkk[..]), (&[1.0][..], &[2.0][..]));
    }

    #[test]
    fn mf33_reads_an_ni_subsection() {
        // NC=0, NI=1, LB=5: a covariance matrix with its energy grid.
        let text = line([f(0.0), f(0.0), i(0), i(2), i(0), i(1)])
            + &line([f(0.0), f(0.0), i(1), i(5), i(5), i(3)])
            + &line([f(1.0), f(2.0), f(3.0), f(10.0), f(20.0), f(0.0)]);

        let sub = Mf33Subsection::read(&mut Reader::new(&text)).unwrap();
        assert_eq!(sub.mt1, 2);
        assert_eq!(sub.ni_subsections.len(), 1);
        let ni = &sub.ni_subsections[0];
        assert_eq!(ni.lb, 5);
        assert_eq!(ni.ne, 3);
        assert_eq!(ni.ek, vec![1.0, 2.0, 3.0]);
        assert_eq!(ni.fkk, vec![10.0, 20.0]);
    }

    /// MF=40 wraps MF=33 sub-subsections in a per-product-state CONT, so what
    /// has to come out is the state's own keys (QM, QI, IZAP, LFS) and the
    /// block beneath them, with the partner state in XMF1 and XLFS1.
    #[test]
    fn mf40_reads_a_product_state_and_its_blocks() {
        // HEAD with NS=1; the Nb92_m1 state of (n,2n), LFS=1, NL=1; one
        // MF=33-format subsection correlating it with itself (XMF1=10,
        // XLFS1=1, MT1=16) holding one LB=5 LS=1 block on three energies.
        let text = line([f(41093.0), f(92.10827), i(0), i(0), i(1), i(0)])
            + &line([f(-8830870.0), f(-8966370.0), i(41092), i(1), i(0), i(1)])
            + &line([f(10.0), f(1.0), i(0), i(16), i(0), i(1)])
            + &line([f(0.0), f(0.0), i(1), i(5), i(6), i(3)])
            + &line([f(1.0e-5), f(1.0e7), f(2.0e7), f(0.04), f(0.01), f(0.09)]);

        let d = parse_mf40(&mut Reader::new(&text)).unwrap();
        assert_eq!(d.za, 41093);
        assert_eq!(d.subsections.len(), 1);

        let state = &d.subsections[0];
        assert_eq!(state.qm, -8830870.0);
        assert_eq!(state.qi, -8966370.0);
        assert_eq!(state.izap, 41092);
        assert_eq!(state.lfs, 1);
        assert_eq!(state.covariances.len(), 1);

        let sub = &state.covariances[0];
        assert_eq!(sub.xmf1, 10.0);
        assert_eq!(sub.xlfs1, 1.0);
        assert_eq!(sub.mat1, 0);
        assert_eq!(sub.mt1, 16);
        assert!(sub.nc_subsections.is_empty());
        assert_eq!(sub.ni_subsections.len(), 1);
        let ni = &sub.ni_subsections[0];
        assert_eq!((ni.lb, ni.ls, ni.nt, ni.ne), (5, 1, 6, 3));
        assert_eq!(ni.ek, vec![1.0e-5, 1.0e7, 2.0e7]);
        assert_eq!(ni.fkk, vec![0.04, 0.01, 0.09]);
    }

    /// LB 0 to 4 split at 2*(NP - LT) values. Splitting at NT - NP agrees only
    /// when LT = NP / 2.
    #[test]
    fn mf33_lb1_keeps_its_one_table_whole() {
        // LT=0, LB=1, NT=6, NP=3: one table. NP is odd, so a split at NT - NP
        // would also start the second array on an F value.
        let text = line([f(0.0), f(0.0), i(0), i(0), i(0), i(1)])
            + &line([f(0.0), f(0.0), i(0), i(1), i(6), i(3)])
            + &line([f(1.0e-5), f(0.0), f(8.0e5), f(0.01125), f(2.0e7), f(0.0)]);

        let sub = Mf33Subsection::read(&mut Reader::new(&text)).unwrap();
        let ni = &sub.ni_subsections[0];
        assert_eq!((ni.lb, ni.lt, ni.np), (1, 0, 3));
        assert_eq!(ni.ek, vec![1.0e-5, 8.0e5, 2.0e7]);
        assert_eq!(ni.fk, vec![0.0, 0.01125, 0.0]);
        assert!(
            ni.el.is_empty() && ni.fl.is_empty(),
            "LT=0 has no second table"
        );
    }

    #[test]
    fn mf33_lb3_splits_at_the_second_tables_own_length() {
        // LT=2, LB=3, NT=10, NP=5: three pairs, then two. NT - NP would have
        // split two and a half pairs in.
        let text = line([f(0.0), f(0.0), i(0), i(0), i(0), i(1)])
            + &line([f(0.0), f(0.0), i(2), i(3), i(10), i(5)])
            + &line([f(1.0), f(0.1), f(2.0), f(0.2), f(3.0), f(0.0)])
            + &line([f(1.0), f(0.3), f(3.0), f(0.0), f(0.0), f(0.0)]);

        let sub = Mf33Subsection::read(&mut Reader::new(&text)).unwrap();
        let ni = &sub.ni_subsections[0];
        assert_eq!(ni.ek, vec![1.0, 2.0, 3.0]);
        assert_eq!(ni.fk, vec![0.1, 0.2, 0.0]);
        assert_eq!(ni.el, vec![1.0, 3.0]);
        assert_eq!(ni.fl, vec![0.3, 0.0]);
    }
}
