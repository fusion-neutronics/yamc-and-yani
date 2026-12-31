//! Probability tables for the unresolved resonances, from an ACE table (LA-UR-19-29016,
//! section 4.3.17).
//!
//! Where resonances are too close to tell apart, an evaluation gives only how they are
//! distributed. NJOY turns that into tables: at each of some energies, a number of bands
//! that the cross sections can be in, and the probability of each.

use crate::ace::Table;
use crate::ace_blocks::{in_ev, Cursor};
use crate::data::EV_PER_MEV;
use crate::error::Result;

/// Where JXS has the place of the tables (LUNR).
const LUNR: usize = 23;

/// What there is for each band: its cumulative probability, the total, elastic, fission and
/// capture cross sections, and the heating.
const QUANTITIES: usize = 6;
const HEATING: usize = 5;

/// Probability tables for the unresolved resonance range.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbabilityTables {
    /// The energies that have a table, in eV.
    pub energy: Vec<f64>,
    /// The tables of all energies: for each energy, for each quantity, the value of each
    /// band.
    pub table: Vec<f64>,
    /// The number of energies, of quantities (six) and of bands.
    pub shape: [usize; 3],
    /// How to interpolate between the energies: 2 for linear, 5 for log-log.
    pub interpolation: i64,
    /// Where the inelastic cross section comes from (ILF). Below zero there is none in the
    /// range. Above, it is that of this MT. At zero it is what the smooth cross sections
    /// leave.
    pub inelastic_flag: i64,
    /// The same for absorption other than capture and fission (IOA).
    pub absorption_flag: i64,
    /// Whether the values are factors on the smooth cross sections (IFF), and not cross
    /// sections.
    pub multiply_smooth: bool,
}

impl ProbabilityTables {
    /// Read the tables of a nuclide, or `None` if it has no unresolved range.
    pub fn from_ace(table: &Table) -> Result<Option<ProbabilityTables>> {
        let start = table.jxs[LUNR];
        if start == 0 {
            return Ok(None);
        }
        let mut at = Cursor::new(table, start, 1)?;
        let (energies, bands) = (at.count()?, at.count()?);
        let interpolation = at.integer()?;
        let (inelastic_flag, absorption_flag) = (at.integer()?, at.integer()?);
        let multiply_smooth = at.integer()? == 1;
        let energy = in_ev(at.values(energies)?);
        let mut table = at.values(energies * QUANTITIES * bands)?.to_vec();
        // The heating is in MeV, unless it is a factor.
        if !multiply_smooth && bands > 0 {
            let heating = table.chunks_mut(bands).skip(HEATING).step_by(QUANTITIES);
            heating.flatten().for_each(|value| *value *= EV_PER_MEV);
        }
        Ok(Some(ProbabilityTables {
            energy,
            table,
            shape: [energies, QUANTITIES, bands],
            interpolation,
            inelastic_flag,
            absorption_flag,
            multiply_smooth,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two energies of three bands, where the value of quantity `j` of band `k` at energy
    /// `i` is `100 i + 10 j + k`, all counted from one.
    fn read(factors: f64) -> ProbabilityTables {
        let mut table = crate::testdata::ace_tables(crate::testdata::LI6_ACE).remove(0);
        let mut block = vec![2.0, 3.0, 5.0, 51.0, -1.0, factors, 0.02, 0.15];
        for i in 1..=2 {
            for j in 1..=6 {
                block.extend((1..=3).map(|k| f64::from(100 * i + 10 * j + k)));
            }
        }
        table.jxs[LUNR] = table.xss.len() as i64;
        table.xss.extend(block);
        ProbabilityTables::from_ace(&table).unwrap().unwrap()
    }

    #[test]
    fn a_light_nuclide_has_none() {
        let table = crate::testdata::ace_tables(crate::testdata::LI6_ACE).remove(0);
        assert_eq!(ProbabilityTables::from_ace(&table).unwrap(), None);
    }

    #[test]
    fn the_flags_and_tables_are_where_the_specification_has_them() {
        let tables = read(0.0);
        assert_eq!(tables.shape, [2, 6, 3]);
        assert_eq!(tables.energy, [2.0e4, 1.5e5]);
        let flags = (tables.inelastic_flag, tables.absorption_flag);
        assert_eq!((tables.interpolation, flags), (5, (51, -1)));
        assert_eq!(tables.table[..4], [111.0, 112.0, 113.0, 121.0]);
        assert_eq!(tables.table[18..20], [211.0, 212.0]);
    }

    #[test]
    fn heating_is_in_ev_unless_it_is_a_factor() {
        let (values, factors) = (read(0.0), read(1.0));
        assert!(!values.multiply_smooth && factors.multiply_smooth);
        assert_eq!(values.table[15..18], [161.0e6, 162.0e6, 163.0e6]);
        assert_eq!(factors.table[15..18], [161.0, 162.0, 163.0]);
        // Nothing else differs.
        assert_eq!(values.table[..15], factors.table[..15]);
        assert_eq!(values.table[18..33], factors.table[18..33]);
    }

    #[test]
    fn a_block_that_ends_early_is_refused() {
        let mut table = crate::testdata::ace_tables(crate::testdata::LI6_ACE).remove(0);
        table.jxs[LUNR] = table.xss.len() as i64;
        table.xss.extend([2.0, 3.0, 2.0, 0.0, 0.0, 0.0, 0.02]);
        assert!(ProbabilityTables::from_ace(&table).is_err());
    }
}
