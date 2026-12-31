//! MF=6: the products of a reaction, how many of each it makes, and their
//! distributions in energy and angle.
//!
//! Written from ENDF-102 (the ENDF-6 formats manual), chapter 6. Every product
//! opens with a TAB1 record of its yield, and the records of its distribution
//! follow in the layout of its LAW. The transport data takes its distributions
//! from ACE tables, so only LAW=2 is kept here (see
//! `yamc-convert/src/two_body_photon.rs`), and the other laws' records are
//! read past.

use crate::error::{Error, Result};
use crate::function::Tabulated1D;
use crate::records::Reader;

/// The products of one reaction.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf6 {
    pub za: i64,
    pub awr: f64,
    /// Which frame the distributions are in: 1 laboratory, 2 centre of mass,
    /// 3 centre of mass for the products up to A=4 and laboratory for the
    /// heavier ones, 4 centre of mass for the first products of a break-up and
    /// laboratory for what they break up into.
    pub lct: i64,
    pub products: Vec<Product>,
}

/// One product.
#[derive(Debug, Clone, PartialEq)]
pub struct Product {
    /// 1000 Z + A of the product: 0 a photon, 1 a neutron.
    pub zap: i64,
    /// The product's mass in neutron masses, or the energy in eV of a primary
    /// photon.
    pub awp: f64,
    /// Which isomeric state a nuclide is left in, 0 for the ground state. For a
    /// light particle it only tells two products of the same ZAP apart.
    pub lip: i64,
    /// Which law gives its distribution.
    pub law: i64,
    /// How many the reaction makes, against the incident energy.
    pub yield_: Tabulated1D,
    /// The angular distribution of a LAW=2 product, one per incident energy.
    pub two_body: Vec<TwoBodyAngle>,
}

/// The angular distribution of a two-body product (LAW=2) at one incident
/// energy.
#[derive(Debug, Clone, PartialEq)]
pub struct TwoBodyAngle {
    /// The incident energy in eV.
    pub energy: f64,
    /// How the values are to be read: 0 Legendre coefficients from the first
    /// order up, 12 pairs of cosine and density with the density linear in
    /// between, 14 the same with its logarithm linear.
    pub lang: i64,
    pub values: Vec<f64>,
}

/// Read an MF=6 section.
pub fn parse_mf6(reader: &mut Reader) -> Result<Mf6> {
    let head = reader.head_record()?;
    let products = (0..head.n1)
        .map(|_| product(reader))
        .collect::<Result<_>>()?;
    Ok(Mf6 {
        za: head.za,
        awr: head.awr,
        lct: head.l2,
        products,
    })
}

fn product(reader: &mut Reader) -> Result<Product> {
    let first = reader.tab1_record()?;
    let law = first.l2;
    let mut two_body = Vec::new();
    match law {
        // Given in another file, not given, isotropic, or the recoil of
        // another product: no records of its own.
        ..=0 | 3 | 4 => {}
        2 => {
            for _ in 0..reader.tab2_record()?.cont.n2 {
                let list = reader.list_record()?;
                two_body.push(TwoBodyAngle {
                    energy: list.cont.c2,
                    lang: list.cont.l1,
                    values: list.values,
                });
            }
        }
        // One LIST per incident energy.
        1 | 5 => {
            for _ in 0..reader.tab2_record()?.cont.n2 {
                reader.list_record()?;
            }
        }
        // The number of bodies and their mass.
        6 => {
            reader.cont_record()?;
        }
        // A TAB2 over the cosine per incident energy, with a TAB1 at each.
        7 => {
            for _ in 0..reader.tab2_record()?.cont.n2 {
                for _ in 0..reader.tab2_record()?.cont.n2 {
                    reader.tab1_record()?;
                }
            }
        }
        _ => {
            return Err(Error::Unsupported {
                what: "an MF=6 distribution law the format does not define",
            })
        }
    }
    Ok(Product {
        zap: first.c1 as i64,
        awp: first.c2,
        lip: first.l1,
        law,
        yield_: first.table,
        two_body,
    })
}
