//! The kernel's bound thermal scattering sampler: `#[cube]` twins of
//! `yamc_physics::gpu::flat::thermal_sab` reading the flat layout of
//! [`ThermalInputs`], with the draw schedule of the CPU's `sample_bound`. See
//! [`thermal_inputs`] for the layout and the schedule, and
//! [`sample_bound_cpu`] for the CPU twin.
//!
//! `exp`, `ln` and `expm1` go through the f64 polyfills, as everywhere in
//! the kernels.
//!
//! [`ThermalInputs`]: crate::neutron::thermal_inputs::ThermalInputs
//! [`thermal_inputs`]: crate::neutron::thermal_inputs
//! [`sample_bound_cpu`]: crate::neutron::thermal_inputs::sample_bound_cpu

use super::thermal_inputs::{
    SAB_ELASTIC_COHERENT, SAB_ELASTIC_INCOHERENT, SAB_ELASTIC_MIXED, SAB_NONE,
};
#[cfg(test)]
use crate::common::launch::Buffer;
use cubecl::prelude::*;

/// The result of [`sample_bound()`]: `bound == 1` when the table scattered the
/// neutron, with its outgoing energy and lab cosine; `bound == 0` when the
/// slab is free, the energy is at or above energy_max, or the free share of
/// a partly bound nuclide was drawn (the caller then scatters it as a free
/// atom). `state` is the PCG state after the draws made.
#[derive(CubeType)]
pub struct BoundSample {
    pub bound: u32,
    pub e_out: f64,
    pub mu: f64,
    pub state: u64,
}

/// How many of the `n` values at `f[off..]` are `<= x` (they are ascending):
/// `partition_point(|&v| v <= x)`.
#[cube]
fn count_le(f: &[f64], off: u32, n: u32, x: f64) -> u32 {
    let mut lo = 0u32;
    let mut hi = n;
    while lo < hi {
        let mid = (lo + hi) / 2u32;
        if f[(off + mid) as usize] <= x {
            lo = mid + 1u32;
        } else {
            hi = mid;
        }
    }
    lo
}

/// How many of the `n` values at `f[off..]` are `< x`.
#[cube]
fn count_lt(f: &[f64], off: u32, n: u32, x: f64) -> u32 {
    let mut lo = 0u32;
    let mut hi = n;
    while lo < hi {
        let mid = (lo + hi) / 2u32;
        if f[(off + mid) as usize] < x {
            lo = mid + 1u32;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Incoherent elastic cross section `b/2 (1 - e^{-2x}) / x`, `x = 2 E W'`.
#[cube]
fn incoherent_xs(bound_xs: f64, w: f64, e: f64) -> f64 {
    let x = 2.0f64 * e * w;
    let mut out = bound_xs;
    if x != 0.0f64 {
        out = bound_xs / 2.0f64 * -crate::common::polyfills::expm1_f64(-2.0f64 * x) / x;
    }
    out
}

/// Coherent elastic cross section: the cumulative factor of the edges below
/// `e`, over `e`.
#[cube]
fn coherent_xs(f: &[f64], el: u32, n_edges: u32, e: f64) -> f64 {
    let n = count_le(f, el + 2u32, n_edges, e);
    let mut out = e * 0.0f64;
    if n > 0u32 {
        out = f[(el + 2u32 + n_edges + n - 1u32) as usize] / e;
    }
    out
}

/// Table `t`'s (`sab_u32` word base) elastic cross section at `e`.
#[cube]
fn table_elastic_xs(u: &[u32], f: &[f64], t: u32, e: f64) -> f64 {
    let kind = u[(t + 4u32) as usize];
    let n_edges = u[(t + 5u32) as usize];
    let el = u[(t + 6u32) as usize];
    let mut out = e * 0.0f64;
    if kind == SAB_ELASTIC_COHERENT || kind == SAB_ELASTIC_MIXED {
        out += coherent_xs(f, el, n_edges, e);
    }
    if kind == SAB_ELASTIC_INCOHERENT || kind == SAB_ELASTIC_MIXED {
        out += incoherent_xs(f[el as usize], f[(el + 1u32) as usize], e);
    }
    out
}

/// Table `t`'s inelastic cross section at `e`: linear interpolation held at
/// the ends, as `yamc_nuclide::interpolate_linear`.
#[cube]
fn table_inelastic_xs(u: &[u32], f: &[f64], t: u32, e: f64) -> f64 {
    let n = u[t as usize];
    let off = u[(t + 1u32) as usize];
    let ys = off + n;
    let mut out = f[ys as usize];
    if n > 1u32 {
        if e >= f[(off + n - 1u32) as usize] {
            out = f[(ys + n - 1u32) as usize];
        } else if e > f[off as usize] {
            let mut low = 0u32;
            let mut high = n - 1u32;
            while high - low > 1u32 {
                let mid = (low + high) / 2u32;
                if f[(off + mid) as usize] <= e {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            let x1 = f[(off + low) as usize];
            let x2 = f[(off + low + 1u32) as usize];
            let y1 = f[(ys + low) as usize];
            let y2 = f[(ys + low + 1u32) as usize];
            out = y1 + (e - x1) * (y2 - y1) / (x2 - x1);
        }
    }
    out
}

/// Coherent elastic scattering off the Bragg edges below `e` (one draw).
// `clamp` is not a cube op; the bounds are compared by hand.
#[allow(clippy::manual_clamp)]
#[cube]
fn coherent_mu(f: &[f64], el: u32, n_edges: u32, e: f64, state: u64) -> BoundSample {
    let mut n = count_le(f, el + 2u32, n_edges, e);
    if n < 1u32 {
        n = 1u32;
    }
    let d = crate::common::pcg32::draw_uniform(state);
    let fac = el + 2u32 + n_edges;
    let target = d.xi * f[(fac + n - 1u32) as usize];
    let mut k = count_lt(f, fac, n, target);
    if k > n - 1u32 {
        k = n - 1u32;
    }
    BoundSample {
        bound: 1u32,
        e_out: e,
        mu: 1.0f64 - 2.0f64 * f[(el + 2u32 + k) as usize] / e,
        state: d.state,
    }
}

/// Incoherent elastic scattering with Debye-Waller integral `w` (one draw).
// `clamp` is not a cube op; the bounds are compared by hand.
#[allow(clippy::manual_clamp)]
#[cube]
fn incoherent_mu(w: f64, e: f64, state: u64) -> BoundSample {
    let d = crate::common::pcg32::draw_uniform(state);
    let c = 2.0f64 * e * w;
    let mut mu = 2.0f64 * d.xi - 1.0f64;
    if c >= 1e-10f64 {
        let low = crate::common::polyfills::exp_f64(-2.0f64 * c);
        let arg = low + d.xi * -crate::common::polyfills::expm1_f64(-2.0f64 * c);
        mu = -1.0f64;
        if arg > 0.0f64 {
            mu = 1.0f64 + crate::common::polyfills::ln_f64(arg) / c;
        }
        if mu < -1.0f64 {
            mu = -1.0f64;
        }
        if mu > 1.0f64 {
            mu = 1.0f64;
        }
    }
    BoundSample {
        bound: 1u32,
        e_out: e,
        mu,
        state: d.state,
    }
}

/// Where an outgoing distribution has a given share of its probability below.
#[derive(CubeType)]
struct SharePoint {
    /// The outgoing energy.
    e: f64,
    /// Where the cosines of the row it is above start in `sab_mu`.
    row: u32,
    /// The fraction of the way to the next row.
    x: f64,
}

/// `thermal_sab::Outgoing::at_share`, of the distribution whose row descriptor
/// is at `r`.
// `clamp` is not a cube op; the bounds are compared by hand.
#[allow(clippy::manual_clamp)]
#[cube]
fn at_share(u: &[u32], f: &[f64], r: usize, n_mu: u32, share_below: f64) -> SharePoint {
    let m = u[r];
    // Each row has an energy, its pdf and its cdf. The row looked for is the last
    // but one at most, so the search leaves out the first cdf and the last.
    let rows = u[r + 1];
    let mut j = 0u32;
    let mut end = m - 2u32;
    while j < end {
        let mid = (j + end) / 2u32;
        if f[(rows + 3u32 * mid + 5u32) as usize] <= share_below {
            j = mid + 1u32;
        } else {
            end = mid;
        }
    }
    let row = (rows + 3u32 * j) as usize;
    let c0 = f[row + 2];
    let c1 = f[row + 5];
    let mut share = c0 * 0.0f64 + 1.0f64;
    if c1 > c0 {
        share = (share_below - c0) / (c1 - c0);
        if share < 0.0f64 {
            share = 0.0f64;
        }
        if share > 1.0f64 {
            share = 1.0f64;
        }
    }
    let p0 = f[row + 1];
    let p1 = f[row + 4];
    let mut square = p0 * p0 + share * (p1 * p1 - p0 * p0);
    if square < 0.0f64 {
        square = 0.0f64;
    }
    let root = square.sqrt();
    let mut x = share + 0.0f64;
    if p0 + root > 0.0f64 {
        x = share * (p0 + p1) / (p0 + root);
        if x > 1.0f64 {
            x = 1.0f64;
        }
    }
    let e0 = f[row];
    let e1 = f[row + 3];
    SharePoint {
        e: e0 + x * (e1 - e0),
        row: u[r + 2] + j * n_mu,
        x,
    }
}

/// Cosine `k` at fraction `x` of the way from the row at `row` to the next.
#[cube]
fn cosine(mu_tab: &[f32], n_mu: u32, row: u32, x: f64, k: u32) -> f64 {
    let below = mu_tab[(row + k) as usize] as f64;
    let above = mu_tab[(row + n_mu + k) as usize] as f64;
    below + x * (above - below)
}

/// Incoherent inelastic scattering from table `t` (four draws), as
/// `thermal_sab::incoherent_inelastic`, which explains the method.
// `clamp` is not a cube op; the bounds are compared by hand.
#[allow(clippy::manual_clamp)]
#[cube]
fn inelastic_scatter(
    u: &[u32],
    f: &[f64],
    mu_tab: &[f32],
    t: u32,
    row_base: u32,
    e_in: f64,
    state: u64,
) -> BoundSample {
    let n = u[t as usize];
    let off = u[(t + 1u32) as usize];
    let n_mu = u[(t + 2u32) as usize];
    let row_first = u[(t + 3u32) as usize];

    // The grid points around e_in, and the fraction of the way between them.
    let last = n - 1u32;
    let mut above = count_le(f, off, n, e_in);
    if above > last {
        above = last;
    }
    if above < 1u32 {
        above = 1u32;
    }
    let below = above - 1u32;
    if above > last {
        above = last;
    }
    let mut between = e_in * 0.0f64;
    if above > below {
        let e0 = f[(off + below) as usize];
        let e1 = f[(off + above) as usize];
        between = (e_in - e0) / (e1 - e0);
        if between < 0.0f64 {
            between = 0.0f64;
        }
        if between > 1.0f64 {
            between = 1.0f64;
        }
    }

    let d0 = crate::common::pcg32::draw_uniform(state);
    let r_low = (row_base + 3u32 * (row_first + below)) as usize;
    let r_high = (row_base + 3u32 * (row_first + above)) as usize;
    let low = at_share(u, f, r_low, n_mu, d0.xi);
    let high = at_share(u, f, r_high, n_mu, d0.xi);

    let d1 = crate::common::pcg32::draw_uniform(d0.state);
    let mut row = low.row;
    let mut x = low.x + 0.0f64;
    if d1.xi < between {
        row = high.row;
        x = high.x + 0.0f64;
    }
    let d2 = crate::common::pcg32::draw_uniform(d1.state);
    let mut k = (d2.xi * n_mu as f64) as u32;
    if k > n_mu - 1u32 {
        k = n_mu - 1u32;
    }
    let centre = cosine(mu_tab, n_mu, row, x, k);

    // `thermal_sab::spread`.
    let mut down = 1.0f64 + centre;
    let mut up = 1.0f64 - centre;
    if k > 0u32 {
        down = 0.5f64 * (centre - cosine(mu_tab, n_mu, row, x, k - 1u32));
        if down < up {
            up = down;
        }
    }
    if k + 1u32 < n_mu {
        up = 0.5f64 * (cosine(mu_tab, n_mu, row, x, k + 1u32) - centre);
        if k == 0u32 && up < down {
            down = up;
        }
    }
    let d3 = crate::common::pcg32::draw_uniform(d2.state);
    let place = d3.xi * (down + up);
    let mut mu = centre + 0.0f64;
    if place < up {
        mu = centre - down * (place / up);
    } else if down > 0.0f64 {
        mu = centre + up * ((place - up) / down);
    }
    if mu < -1.0f64 {
        mu = -1.0f64;
    }
    if mu > 1.0f64 {
        mu = 1.0f64;
    }
    BoundSample {
        bound: 1u32,
        e_out: low.e + between * (high.e - low.e),
        mu,
        state: d3.state,
    }
}

/// Scatter a neutron at `e_in` off slab `slab` by its thermal table, if one
/// binds it: the twin of `thermal_inputs::sample_bound_cpu`, same draws in the
/// same order. `sigma_el` is the slab's macroscopic elastic cross section at
/// `e_in`, its table applied.
// `slab * 0` seeds a runtime u32 (see below).
#[cube]
#[allow(clippy::too_many_arguments, clippy::erasing_op)]
pub fn sample_bound(
    sab_u32: &[u32],
    sab_f64: &[f64],
    sab_mu: &[f32],
    slab: u32,
    e_in: f64,
    sigma_el: f64,
    state: u64,
) -> BoundSample {
    // The result, field by field: cubecl cannot reassign a struct value.
    let mut bound = 0u32;
    let mut e_out = e_in;
    let mut mu = e_in * 0.0f64;
    let mut st = state;
    // A slab past the map's end (added after the tables were laid out) is
    // free. Seeded from a runtime value so it can take the runtime read below.
    let mut b = slab * 0u32 + SAB_NONE;
    if slab < sab_u32[0] {
        b = sab_u32[(4u32 + slab) as usize];
    }
    if b != SAB_NONE {
        let bind_base = sab_u32[1];
        let table_base = sab_u32[2];
        let row_base = sab_u32[3];
        let bf = b * 4u32;
        let fraction = sab_f64[bf as usize];
        let energy_max = sab_f64[(bf + 1u32) as usize];
        let w = sab_f64[(bf + 2u32) as usize];
        let density = sab_f64[(bf + 3u32) as usize];
        if e_in < energy_max {
            let lo = sab_u32[(bind_base + 2u32 * b) as usize];
            let hi = sab_u32[(bind_base + 2u32 * b + 1u32) as usize];
            let t_lo = table_base + 8u32 * lo;
            let mut is_bound = 1u32;
            if fraction < 1.0f64 {
                let mut blended = table_elastic_xs(sab_u32, sab_f64, t_lo, e_in)
                    + table_inelastic_xs(sab_u32, sab_f64, t_lo, e_in);
                if hi != SAB_NONE {
                    let t_hi = table_base + 8u32 * hi;
                    let both_hi = table_elastic_xs(sab_u32, sab_f64, t_hi, e_in)
                        + table_inelastic_xs(sab_u32, sab_f64, t_hi, e_in);
                    blended = (1.0f64 - w) * blended + w * both_hi;
                }
                let thermal = fraction * blended;
                let total = sigma_el / density;
                if total <= 0.0f64 {
                    is_bound = 0u32;
                } else {
                    let d = crate::common::pcg32::draw_uniform(st);
                    st = d.state;
                    if d.xi * total >= thermal {
                        is_bound = 0u32;
                    }
                }
            }
            if is_bound == 1u32 {
                let mut t = t_lo;
                if hi != SAB_NONE {
                    let d = crate::common::pcg32::draw_uniform(st);
                    st = d.state;
                    if d.xi < w {
                        t = table_base + 8u32 * hi;
                    }
                }
                let inelastic = table_inelastic_xs(sab_u32, sab_f64, t, e_in);
                let elastic = table_elastic_xs(sab_u32, sab_f64, t, e_in);
                let mut choose_elastic = 0u32;
                if elastic > 0.0f64 {
                    let d = crate::common::pcg32::draw_uniform(st);
                    st = d.state;
                    if d.xi * (elastic + inelastic) < elastic {
                        choose_elastic = 1u32;
                    }
                }
                if choose_elastic == 1u32 {
                    let kind = sab_u32[(t + 4u32) as usize];
                    let n_edges = sab_u32[(t + 5u32) as usize];
                    let el = sab_u32[(t + 6u32) as usize];
                    let w_dw = sab_f64[(el + 1u32) as usize];
                    let mut coherent = 0u32;
                    if kind == SAB_ELASTIC_COHERENT {
                        coherent = 1u32;
                    } else if kind == SAB_ELASTIC_MIXED {
                        let coh = coherent_xs(sab_f64, el, n_edges, e_in);
                        let inc = incoherent_xs(sab_f64[el as usize], w_dw, e_in);
                        if coh > 0.0f64 {
                            let d = crate::common::pcg32::draw_uniform(st);
                            st = d.state;
                            if d.xi * (coh + inc) < coh {
                                coherent = 1u32;
                            }
                        }
                    }
                    if coherent == 1u32 {
                        let r = coherent_mu(sab_f64, el, n_edges, e_in, st);
                        e_out = r.e_out;
                        mu = r.mu;
                        st = r.state;
                    } else {
                        let r = incoherent_mu(w_dw, e_in, st);
                        e_out = r.e_out;
                        mu = r.mu;
                        st = r.state;
                    }
                } else {
                    let r = inelastic_scatter(sab_u32, sab_f64, sab_mu, t, row_base, e_in, st);
                    e_out = r.e_out;
                    mu = r.mu;
                    st = r.state;
                }
                bound = 1u32;
            }
        }
    }
    BoundSample {
        bound,
        e_out,
        mu,
        state: st,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neutron::thermal_inputs::{sample_bound_cpu, SlabThermal, ThermalInputs};
    use crate::{GpuContext, GpuInitError};
    use yamc_nuclide::thermal_scattering::{
        Elastic, Inelastic, OutgoingDistribution, ThermalTemperature,
    };

    /// One sample per thread: energy, the slab's elastic, a seed.
    #[cube(launch)]
    fn sample_bound_kernel(
        sab_u32: &[u32],
        sab_f64: &[f64],
        sab_mu: &[f32],
        slab: &[u32],
        e_in: &[f64],
        sigma_el: &[f64],
        seeds: &[u32],
        out_f: &mut [f64],
        out_u: &mut [u32],
    ) {
        if ABSOLUTE_POS >= e_in.len() {
            terminate!();
        }
        let i = ABSOLUTE_POS;
        let r = sample_bound(
            sab_u32,
            sab_f64,
            sab_mu,
            slab[i],
            e_in[i],
            sigma_el[i],
            crate::common::pcg32::expand_seed(seeds[i]),
        );
        out_f[2 * i] = r.e_out;
        out_f[2 * i + 1] = r.mu;
        out_u[3 * i] = r.bound;
        out_u[3 * i + 1] = (r.state & 0xFFFF_FFFFu64) as u32;
        out_u[3 * i + 2] = (r.state >> 32u64) as u32;
    }

    /// A small table with every part the sampler reads: mixed or coherent
    /// elastic, and inelastic rows with a flat cdf bin and a falling pdf.
    fn temperature(kelvin: f64, scale: f64, elastic: Elastic) -> ThermalTemperature {
        let energy = vec![1e-5, 0.01, 0.1, 1.0];
        let n_mu = 4;
        let distributions = energy
            .iter()
            .map(|&e| {
                let mut rows = vec![
                    [0.0, 0.0, 0.0],
                    [0.25 * e, 2.0, 0.0],
                    [0.5 * e, 2.0, 0.0],
                    [e, 1.0, 0.0],
                    [2.0 * e + 0.01, 0.0, 0.0],
                ];
                for j in 1..5 {
                    let ([e0, p0, c0], [e1, p1, _]) = (rows[j - 1], rows[j]);
                    rows[j][2] = c0 + 0.5 * (p1 + p0) * (e1 - e0);
                }
                let mu: Vec<f32> = (0..5)
                    .flat_map(|j| {
                        let s = 0.1 * j as f32;
                        [-0.8 + s, -0.2 + s, 0.3 + s * 0.5, 0.8 + s * 0.2]
                    })
                    .collect();
                OutgoingDistribution::new(rows, mu)
            })
            .collect();
        ThermalTemperature {
            kelvin,
            kt: 8.617333262e-5 * kelvin,
            inelastic: Inelastic {
                energy,
                xs: vec![5.0 * scale, 4.0 * scale, 3.0 * scale, 2.0 * scale],
                distributions,
                n_mu,
            },
            elastic: Some(elastic),
        }
    }

    /// The kernel's bound sampler makes the CPU twin's draws and returns its
    /// outgoing energy and cosine, across both temperatures, mixed and
    /// coherent elastic, inelastic, a partly bound nuclide's free share,
    /// and energies above energy_max and on a free slab.
    #[test]
    fn gpu_sample_bound_matches_cpu_twin() {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(GpuInitError::NoF64Adapter) => {
                println!("no Vulkan f64 adapter -- skipping");
                return;
            }
        };
        let lo = temperature(
            300.0,
            1.0,
            Elastic::Mixed {
                bragg_edges: vec![0.002, 0.004, 0.009],
                factors: vec![0.01, 0.01, 0.04],
                bound_xs: 4.0,
                debye_waller: 2.0,
            },
        );
        let hi = temperature(
            400.0,
            1.5,
            Elastic::Coherent {
                bragg_edges: vec![0.003, 0.006],
                factors: vec![0.02, 0.05],
            },
        );
        let inputs = ThermalInputs::from_slabs(&[
            None,
            Some(SlabThermal {
                fraction: 0.7,
                energy_max: 1.0,
                density: 0.08,
                lo: &lo,
                hi: Some((&hi, 0.35)),
            }),
            Some(SlabThermal {
                fraction: 1.0,
                energy_max: 1.0,
                density: 0.02,
                lo: &lo,
                hi: None,
            }),
        ]);
        assert!(inputs.any_bound());

        let energies = [1e-4, 0.001, 0.0025, 0.005, 0.02, 0.3, 0.99, 1.5];
        let mut slab = Vec::new();
        let mut e_in = Vec::new();
        let mut sigma_el = Vec::new();
        let mut seeds = Vec::new();
        for s in 0..3u32 {
            for &e in &energies {
                for k in 0..64u32 {
                    slab.push(s);
                    e_in.push(e);
                    // An elastic about twice the bound part, so a partly bound
                    // slab draws free about half the time.
                    sigma_el.push(0.08 * 10.0 / (1.0 + e));
                    seeds.push(1_000 * s + 97 * k + (e * 1e4) as u32);
                }
            }
        }
        let n = e_in.len();
        let client = ctx.client();
        let out_f = Buffer::uninit::<f64>(&client, 2 * n);
        let out_u = Buffer::uninit::<u32>(&client, 3 * n);
        sample_bound_kernel::launch(
            &client,
            CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
            CubeDim::new_1d(64),
            Buffer::of(&client, &inputs.sab_u32).arg(),
            Buffer::of(&client, &inputs.sab_f64).arg(),
            Buffer::of(&client, &inputs.sab_mu).arg(),
            Buffer::of(&client, &slab).arg(),
            Buffer::of(&client, &e_in).arg(),
            Buffer::of(&client, &sigma_el).arg(),
            Buffer::of(&client, &seeds).arg(),
            out_f.arg(),
            out_u.arg(),
        );
        let gf: Vec<f64> = out_f.read(&client);
        let gu: Vec<u32> = out_u.read(&client);

        let (mut bound, mut free) = (0, 0);
        for i in 0..n {
            let mut pcg = yamc_rng::expand_seed(seeds[i]);
            let cpu = sample_bound_cpu(
                &inputs.sab_u32,
                &inputs.sab_f64,
                &inputs.sab_mu,
                slab[i] as usize,
                e_in[i],
                sigma_el[i],
                &mut pcg,
            );
            let state = gu[3 * i + 1] as u64 | ((gu[3 * i + 2] as u64) << 32);
            assert_eq!(
                state, pcg,
                "draw count differs at sample {i} (E = {})",
                e_in[i]
            );
            match cpu {
                None => {
                    assert_eq!(gu[3 * i], 0, "GPU scattered bound where the CPU did not");
                    free += 1;
                }
                Some((e, mu)) => {
                    assert_eq!(gu[3 * i], 1, "GPU scattered free where the CPU did not");
                    let (ge, gmu) = (gf[2 * i], gf[2 * i + 1]);
                    assert!(
                        (ge - e).abs() <= 1e-12 * e.abs().max(1e-12),
                        "E' {ge} against {e} at sample {i}"
                    );
                    assert!(
                        (gmu - mu).abs() <= 1e-10,
                        "mu {gmu} against {mu} at sample {i}"
                    );
                    bound += 1;
                }
            }
        }
        // Both outcomes were exercised.
        assert!(bound > n / 3 && free > n / 4, "bound {bound}, free {free}");
    }
}
