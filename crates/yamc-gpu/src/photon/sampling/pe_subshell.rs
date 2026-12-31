//! Which shell absorbs a photon on the GPU, tested on its own against the CPU's
//! `PhotonInteraction::sample_photoelectric_subshell`.

#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw_uniform;
#[cfg(test)]
use crate::common::pcg32::expand_seed;
use crate::common::polyfills::exp_f64;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// The shell picked, with the state after the one draw.
#[derive(CubeType)]
pub struct PeSubshellSample {
    /// Advanced PCG-32 state.
    pub state: u64,
    /// Index of the shell.
    pub shell: u32,
}

/// Pick the shell that absorbs a photon, each by its share of the cross section.
/// `ln_xs` has a row of shells for each energy (`GpuAtomicRelaxation`): `low` and
/// `high` are where the rows of the photon's energy interval start, `across` how far
/// across it is, and `n_shells`, at least 1, how many shells they hold.
#[cube]
pub fn sample_pe_subshell(
    state: u64,
    n_shells: u32,
    low: u32,
    high: u32,
    across: f64,
    ln_xs: &[f64],
) -> PeSubshellSample {
    let mut total = 0.0_f64;
    let mut s = 0u32;
    while s < n_shells {
        total += shell_xs(low + s, high + s, across, ln_xs);
        s += 1u32;
    }
    let drawn = draw_uniform(state);
    let mut left = drawn.xi * total;
    let mut shell = 0u32;
    s = 0u32;
    while s < n_shells && left >= 0.0 {
        shell = s;
        left -= shell_xs(low + s, high + s, across, ln_xs);
        s += 1u32;
    }
    PeSubshellSample {
        state: drawn.state,
        shell,
    }
}

/// The cross section between the values at two places of `ln_xs`: next to nothing
/// for a shell that is closed.
#[cube]
fn shell_xs(low: u32, high: u32, across: f64, ln_xs: &[f64]) -> f64 {
    let ln_low = ln_xs[low as usize];
    exp_f64(ln_low + across * (ln_xs[high as usize] - ln_low))
}

/// Per-thread test launcher: a table of two rows.
#[cfg(test)]
#[cube(launch)]
fn pe_subshell_kernel(
    seeds: &[u32],
    n_shells: u32,
    across: f64,
    ln_xs: &[f64],
    out_shell: &mut [u32],
) {
    if ABSOLUTE_POS >= seeds.len() {
        terminate!();
    }
    let state = expand_seed(seeds[ABSOLUTE_POS]);
    let high = ln_xs.len() as u32 / 2u32;
    let sample = sample_pe_subshell(state, n_shells, 0u32, high, across, ln_xs);
    out_shell[ABSOLUTE_POS] = sample.shell;
}

/// A shell for each seed. The first and second half of `ln_xs` are the rows of the
/// photon's energy interval.
#[cfg(test)]
pub fn run_pe_subshell(
    ctx: &GpuContext,
    seeds: &[u32],
    n_shells: u32,
    across: f64,
    ln_xs: &[f64],
) -> Vec<u32> {
    let client = ctx.client();
    let seeds_handle = Buffer::of(&client, seeds);
    let xs_handle = Buffer::of(&client, ln_xs);
    let out = Buffer::uninit::<u32>(&client, seeds.len());

    const WORKGROUP_SIZE: u32 = 64;
    pe_subshell_kernel::launch(
        &client,
        CubeCount::Static((seeds.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
        seeds_handle.arg(),
        n_shells,
        across,
        xs_handle.arg(),
        out.arg(),
    );
    out.read(&client)
}

#[cfg(test)]
mod tests;
