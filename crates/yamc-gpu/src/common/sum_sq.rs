//! The per-history sum-of-squares flush, shared by the neutron and photon
//! transport kernels.
//!
//! A per-history `tally_out` is [`PER_HISTORY_WORDS`](crate::common::tallies::PER_HISTORY_WORDS)
//! blocks of `total_out_len` words: the sum, then the sum of squares' whole
//! quanta, then its fractions in units of `2^-64` quanta. Holding the
//! fraction keeps a square that is a small part of one quantum (a flux score
//! below about `7e-4` cm at the default scale) from rounding to zero, which
//! understated the errors of bins scored by short tracks (#95).

use cubecl::prelude::*;

/// Add one history's square of its score `x` in flat bin `idx` (a tally of
/// linear fixed-point scale `s`) to a per-history `tally_out`.
///
/// The square `q = x^2 * S_sq` is split into whole quanta and a fraction of
/// `2^-64` quanta, as [`split_square`](crate::common::tallies::split_square)
/// does. The fraction is added to its word first; the atomic returns the
/// word's previous value, so the add that wraps it knows it did and carries
/// one into the whole word with its own whole quanta. Every wrap is carried
/// exactly once, so the pair is the exact sum of the split squares, whatever
/// order the histories flush in. A word with nothing to add is not touched,
/// so a square below one quantum costs one atomic, as the single-word
/// accumulator did.
///
/// `S_sq` is [`sum_sq_fixed_point_scale`](crate::common::tallies::sum_sq_fixed_point_scale)`(s)`,
/// computed inline here.
#[cube]
pub fn flush_square(tally_out: &mut [Atomic<u64>], idx: u32, x: f64, s: f64) {
    let block = (tally_out.len() / 3) as u32;
    let s_sq = if s <= crate::common::tallies::KERMA_FIXED_POINT_SCALE {
        crate::common::tallies::KERMA_SUMSQ_SCALE
    } else {
        let s2 = s * s / crate::common::tallies::SUMSQ_SCALE_ANCHOR;
        if s2 < crate::common::tallies::FIXED_POINT_ACC_CEILING {
            s2
        } else {
            crate::common::tallies::FIXED_POINT_ACC_CEILING
        }
    };
    let q = x * x * s_sq;
    let whole = q as u64;
    let fraction = ((q - whole as f64) * crate::common::tallies::SUM_SQ_FRACTION_SCALE) as u64;
    let mut carry = 0u64;
    if fraction > 0u64 {
        let before = tally_out[(2u32 * block + idx) as usize].fetch_add(fraction);
        // `before + fraction` passed `2^64 - 1`: the fraction word wrapped.
        if before > u64::MAX - fraction {
            carry = 1u64;
        }
    }
    let add = whole + carry;
    if add > 0u64 {
        tally_out[(block + idx) as usize].fetch_add(add);
    }
}
