//! Tables packed back to back in flat arrays, as the GPU kernels read them.

use yamc_nuclide::tables::Table;

/// Interpolation code of a table whose density is linear between points. Any
/// other is a histogram.
const LINEAR: u32 = 1;

/// The tables of one slot. Table `i` is `offset[i] .. offset[i] + len[i]` of
/// each column.
#[derive(Clone, Copy)]
pub(crate) struct Packed<'a> {
    pub x: &'a [f64],
    pub p: &'a [f64],
    pub c: &'a [f64],
    pub offset: &'a [u32],
    pub len: &'a [u32],
    pub interp: &'a [u32],
    /// How many points of each table are discrete lines, `None` for none of any.
    pub n_lines: Option<&'a [u32]>,
}

impl<'a> Packed<'a> {
    #[inline]
    pub fn table(&self, i: usize) -> Table<'a> {
        let from = self.offset[i] as usize;
        let to = from + self.len[i] as usize;
        Table {
            x: &self.x[from..to],
            p: &self.p[from..to],
            c: &self.c[from..to],
            linear: self.interp[i] == LINEAR,
            n_lines: self.n_lines.map_or(0, |n| n[i] as usize),
        }
    }
}
