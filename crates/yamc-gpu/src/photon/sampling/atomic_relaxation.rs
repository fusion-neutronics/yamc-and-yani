//! How a vacancy is filled on the GPU: the pick of one transition, tested on its
//! own against the probabilities the CPU picks by. The transport kernel follows the
//! vacancies that opens.

#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw_uniform;
#[cfg(test)]
use crate::common::pcg32::expand_seed;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// A picked transition, with the state after its draw.
#[derive(CubeType)]
pub struct PickedTransition {
    /// Advanced PCG-32 state.
    pub state: u64,
    /// Its place in the tables.
    pub at: u32,
}

/// Pick one of the `n` transitions from place `first` on (CPU:
/// `yamc_rng::alias::AliasTable::pick`).
#[cube]
pub fn pick_transition(
    state: u64,
    first: u32,
    n: u32,
    keep: &[f64],
    other: &[u32],
) -> PickedTransition {
    let drawn = draw_uniform(state);
    let place = drawn.xi * n as f64;
    // `drawn.xi` is below 1, so this is one of the `n`.
    let column = place as u32;
    let mut at = first + column;
    if place - column as f64 >= keep[at as usize] {
        at = first + other[at as usize];
    }
    PickedTransition {
        state: drawn.state,
        at,
    }
}

/// Per-thread test launcher: the transition of one shell picked for each seed.
#[cfg(test)]
#[cube(launch)]
fn pick_kernel(seeds: &[u32], first: u32, n: u32, keep: &[f64], other: &[u32], out_at: &mut [u32]) {
    if ABSOLUTE_POS >= seeds.len() {
        terminate!();
    }
    let state = expand_seed(seeds[ABSOLUTE_POS]);
    out_at[ABSOLUTE_POS] = pick_transition(state, first, n, keep, other).at;
}

/// The place of a transition for each seed, out of the `n` from `first` on.
#[cfg(test)]
pub fn run_pick_transition(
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
