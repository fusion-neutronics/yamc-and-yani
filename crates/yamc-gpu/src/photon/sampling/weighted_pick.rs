//! Picking one of many by weight on the GPU, with one look-up however many there are.

#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw_uniform;
#[cfg(test)]
use crate::common::pcg32::expand_seed;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// What was picked, with the state after its draw.
#[derive(CubeType)]
pub struct Picked {
    /// Advanced PCG-32 state.
    pub state: u64,
    /// Its place in the tables.
    pub at: u32,
}

/// Pick one of the `n` entries from place `first` on, whose table says what part of its
/// column each keeps and which has the rest (CPU: `yamc_rng::alias::AliasTable::pick`).
#[cube]
pub fn pick_by_weight(state: u64, first: u32, n: u32, keep: &[f64], other: &[u32]) -> Picked {
    let drawn = draw_uniform(state);
    let place = drawn.xi * n as f64;
    // `drawn.xi` is below 1, so this is one of the `n`.
    let column = place as u32;
    let mut at = first + column;
    if place - column as f64 >= keep[at as usize] {
        at = first + other[at as usize];
    }
    Picked {
        state: drawn.state,
        at,
    }
}

/// Per-thread test launcher: the entry picked for each seed.
#[cfg(test)]
#[cube(launch)]
fn pick_kernel(seeds: &[u32], first: u32, n: u32, keep: &[f64], other: &[u32], out_at: &mut [u32]) {
    if ABSOLUTE_POS >= seeds.len() {
        terminate!();
    }
    let state = expand_seed(seeds[ABSOLUTE_POS]);
    out_at[ABSOLUTE_POS] = pick_by_weight(state, first, n, keep, other).at;
}

/// The place picked for each seed, out of the `n` from `first` on.
#[cfg(test)]
pub fn run_pick_by_weight(
    ctx: &GpuContext,
    seeds: &[u32],
    first: u32,
    n: u32,
    keep: &[f64],
    other: &[u32],
) -> Vec<u32> {
    let client = ctx.client();
    let seeds_handle = Buffer::of(&client, seeds);
    let keep_handle = Buffer::of(&client, keep);
    let other_handle = Buffer::of(&client, other);
    let out = Buffer::uninit::<u32>(&client, seeds.len());

    const WORKGROUP_SIZE: u32 = 64;
    pick_kernel::launch(
        &client,
        CubeCount::Static((seeds.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
        seeds_handle.arg(),
        first,
        n,
        keep_handle.arg(),
        other_handle.arg(),
        out.arg(),
    );
    out.read(&client)
}

#[cfg(test)]
mod tests;
