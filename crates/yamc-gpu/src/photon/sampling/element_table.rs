//! Reading the form factor of one element from the tables of all of them.

use crate::common::launch::kernel_tables;
#[cfg(test)]
use crate::common::launch::Buffer;
use crate::photon::xs::form_factors::ElementTables;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

kernel_tables! {
    /// A table of points for each element ([`ElementTables`]).
    pub struct PointTables(tables: &ElementTables) {
        x: [f64] = tables.x,
        y: [f64] = tables.y,
        first: [u32] = tables.first,
    }
}

/// The lower point of the bin `value` is in, among the points of `grid` from
/// `start` to `end`: the first bin for a value below them all, the last for one
/// above.
#[cube]
pub fn bin_of(grid: &[f64], start: u32, end: u32, value: f64) -> u32 {
    let mut low = start;
    let mut high = end;
    while low + 1u32 < high {
        let middle = (low + high) / 2u32;
        if grid[middle as usize] <= value {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}

/// The value at `x` of the table of `element`, which must have points: straight
/// lines between them, and the end values outside (CPU: `Tabulated1D::evaluate`).
#[cube]
#[allow(clippy::manual_clamp)]
pub fn value_at(tables: &PointTables, element: u32, x: f64) -> f64 {
    let start = tables.first[element as usize];
    let end = tables.first[(element + 1u32) as usize] - 1u32;
    let low = bin_of(&tables.x, start, end, x) as usize;
    let x_low = tables.x[low];
    let y_low = tables.y[low];
    let part = (x - x_low) / (tables.x[low + 1] - x_low);
    y_low + part.max(0.0).min(1.0) * (tables.y[low + 1] - y_low)
}

/// Per-thread test launcher: the value of one element's table at each query.
#[cfg(test)]
#[cube(launch)]
fn value_kernel(x: &[f64], element: u32, tables: &PointTables, out: &mut [f64]) {
    if ABSOLUTE_POS >= x.len() {
        terminate!();
    }
    out[ABSOLUTE_POS] = value_at(tables, element, x[ABSOLUTE_POS]);
}

/// The values of the table of `element` at `x`, from the GPU.
#[cfg(test)]
pub fn run_value_at(ctx: &GpuContext, x: &[f64], element: u32, tables: &ElementTables) -> Vec<f64> {
    let client = ctx.client();
    let x_handle = Buffer::of(&client, x);
    let tables = PointTables::upload(&client, tables);
    let out = Buffer::uninit::<f64>(&client, x.len());

    const WORKGROUP_SIZE: u32 = 64;
    value_kernel::launch(
        &client,
        CubeCount::Static((x.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
        x_handle.arg(),
        element,
        tables.args(),
        out.arg(),
    );
    out.read(&client)
}

#[cfg(test)]
mod tests;
