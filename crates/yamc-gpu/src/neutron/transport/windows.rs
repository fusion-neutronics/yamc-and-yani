//! The `#[cube]` side of the weight windows: which bin a particle is in and
//! the bounds it is checked against there. The plain-Rust twins the CPU
//! mirror of the kernel uses are `window_bin` and `window_bounds` in
//! `neutron::variance_reduction`, whose module docs give the buffer's layout;
//! `gpu_window_bounds_match_the_cpu_twin` compares the two on real hardware.

use super::kernel::rect_mesh_bin_at_kernel;
use crate::common::polyfills::exp_f64;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// A particle's window; a negative `lower` for none.
#[derive(CubeType)]
pub struct KernelWindow {
    pub lower: f64,
    pub upper: f64,
}

/// Where a position lies between two voxel centres along one axis: the lower
/// one, and how far toward the upper one it is (0 at or beyond the ends).
#[derive(CubeType)]
pub struct BlendAxis {
    pub lo: u32,
    pub t: f64,
}

#[cube]
fn blend_axis(p: f64, ll: f64, width: f64, shape: u32) -> BlendAxis {
    let u = (p - ll) / width - 0.5;
    let mut lo = 0u32;
    // Runtime-typed zero (see rt_zero).
    let mut t = u * 0.0;
    if u > 0.0 {
        let k = u as u32;
        if k >= shape - 1u32 {
            lo = shape - 1u32;
        } else {
            lo = k;
            t = u - (k as f64);
        }
    }
    BlendAxis { lo, t }
}

/// The flat bin (`group * voxels + voxel`) of a particle, or `u32::MAX`
/// outside the mesh or the groups. Twin of `window_bin`.
#[cube]
pub(crate) fn window_bin_kernel(vr: &[f64], px: f64, py: f64, pz: f64, energy: f64) -> u32 {
    let mut out = 4_294_967_295u32;
    let voxel = rect_mesh_bin_at_kernel(vr, 13u32, px, py, pz);
    let groups = vr[8] as u32;
    if voxel != 4_294_967_295u32 && energy >= vr[28] && energy <= vr[(28u32 + groups) as usize] {
        // The group: the edges at or below the energy, less one, within the
        // groups.
        let mut below = 0u32;
        let mut g = 0u32;
        while g <= groups {
            if vr[(28u32 + g) as usize] <= energy {
                below += 1u32;
            }
            g += 1u32;
        }
        if below < 1u32 {
            below = 1u32;
        }
        let mut group = below - 1u32;
        if group > groups - 1u32 {
            group = groups - 1u32;
        }
        out = group * (vr[9] as u32) + voxel;
    }
    out
}

/// The window of bin `bin` for a particle at `p` heading along `d`. Twin of
/// `window_bounds`.
#[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
#[cube]
pub(crate) fn window_bounds_kernel(
    vr: &[f64],
    bin: u32,
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
) -> KernelWindow {
    let groups = vr[8] as u32;
    let voxels = vr[9] as u32;
    let bins = groups * voxels;
    let lo_off = 29u32 + groups;
    let mut lower = vr[(lo_off + bin) as usize];
    let mut upper = vr[(lo_off + bins + bin) as usize];
    let logs = vr[10] as u32;
    if logs != 0u32 && lower > 0.0 {
        let base = bin - bin % voxels;
        let s0 = vr[25] as u32;
        let s1 = vr[26] as u32;
        let ax = blend_axis(px, vr[13], vr[22], s0);
        let ay = blend_axis(py, vr[14], vr[23], s1);
        let az = blend_axis(pz, vr[15], vr[24], vr[27] as u32);
        let mut sum_lower = lower * 0.0;
        let mut sum_upper = lower * 0.0;
        let mut sum_weight = lower * 0.0;
        let mut corner = 0u32;
        while corner < 8u32 {
            let ux = corner & 1u32;
            let uy = (corner >> 1u32) & 1u32;
            let uz = (corner >> 2u32) & 1u32;
            let mut fx = 1.0 - ax.t;
            if ux == 1u32 {
                fx = ax.t;
            }
            let mut fy = 1.0 - ay.t;
            if uy == 1u32 {
                fy = ay.t;
            }
            let mut fz = 1.0 - az.t;
            if uz == 1u32 {
                fz = az.t;
            }
            let w = fx * fy * fz;
            if w > 0.0 {
                let b = base + ((az.lo + uz) * s1 + ay.lo + uy) * s0 + ax.lo + ux;
                if vr[(lo_off + b) as usize] > 0.0 {
                    sum_lower += w * vr[(logs + b) as usize];
                    sum_upper += w * vr[(logs + bins + b) as usize];
                    sum_weight += w;
                }
            }
            corner += 1u32;
        }
        if sum_weight > 0.0 {
            lower = exp_f64(sum_lower / sum_weight);
            upper = exp_f64(sum_upper / sum_weight);
        }
    }
    let lobes = vr[11] as u32;
    if lobes != 0u32 && lower >= 0.0 {
        let l = (lobes + bin * 7u32) as usize;
        let cap = vr[l + 6];
        if cap > 0.0 {
            let c = vr[l] * dx + vr[l + 1] * dy + vr[l + 2] * dz;
            let x = vr[l + 3] * (c - 1.0);
            let mut g = x * 0.0;
            if x > -700.0 {
                g = exp_f64(x);
            }
            let mut factor = 1.0 / (vr[l + 5] + vr[l + 4] * g);
            if factor > cap {
                factor = cap;
            }
            lower = lower * factor;
            if factor > 1.0 {
                upper = upper * factor;
            }
        }
    }
    KernelWindow { lower, upper }
}

/// Whether a check at a crossing acts on `weight` (twin of `crossing_acts`);
/// `split` is false in a void.
#[cube]
pub(crate) fn crossing_acts_kernel(
    vr: &[f64],
    lower: f64,
    upper: f64,
    weight: f64,
    split: bool,
) -> bool {
    let f = vr[12];
    (split && weight > upper * f) || weight <= lower / f || weight < vr[6]
}

/// The window checks due at the start of a step: after a collision, where the
/// flight was stopped at a window face, or on a cell surface just crossed.
pub(crate) const WW_DUE_COLLISION: u32 = 1;
pub(crate) const WW_DUE_STOP: u32 = 2;
pub(crate) const WW_DUE_SURFACE: u32 = 3;

/// What a window does to a particle: the weight a roulette survivor goes on
/// with (0 for no roulette) and how many particles a split leaves (1 for no
/// split).
#[derive(CubeType)]
pub struct KernelDecision {
    pub survive: f64,
    pub copies: u32,
}

/// The decision of `window_action` for a weight checked against bounds
/// `lower` and `upper`, in a history holding `splits` split copies.
#[cube]
pub(crate) fn window_decision_kernel(
    vr: &[f64],
    lower: f64,
    upper: f64,
    weight: f64,
    splits: u32,
) -> KernelDecision {
    let max_split = vr[5];
    // Runtime-typed zero (see rt_zero).
    let mut survive = weight * 0.0;
    let mut copies = 1u32;
    if weight < vr[6] {
        survive = vr[6];
    } else if weight > upper {
        // min(ceil(w / upper), max_split) copies, within what is left of the
        // history's split budget.
        let q = weight / upper;
        let mut needed = max_split as u32;
        if q < max_split {
            needed = q as u32;
            if (needed as f64) < q {
                needed += 1u32;
            }
        }
        if needed < 1u32 {
            needed = 1u32;
        }
        let budget = vr[7] as u32;
        let mut left = 0u32;
        if splits < budget {
            left = budget - splits;
        }
        copies = needed;
        if copies > left + 1u32 {
            copies = left + 1u32;
        }
    } else if weight <= lower {
        let a = weight * max_split;
        let b = vr[4] * lower;
        survive = b;
        if a < b {
            survive = a;
        }
    }
    KernelDecision { survive, copies }
}

/// Whether a check between faces acts where the upper bound is `upper` (the
/// closure of `next_window_stop`).
#[cube]
fn between_acts(f: f64, weight: f64, upper_start: f64, heavy: bool, upper: f64) -> bool {
    let limit = upper * f * 1.000000001;
    let mut acts = weight > limit;
    if heavy {
        acts = limit < upper_start;
    }
    acts
}

/// Where a flight is along one axis of the window mesh: the voxel, the
/// distance to the next face and from each face to the one after.
#[derive(CubeType)]
struct WalkAxis {
    idx: u32,
    t_next: f64,
    t_delta: f64,
}

#[cube]
fn walk_axis(p: f64, d: f64, ll: f64, width: f64, shape: u32, t_in: f64) -> WalkAxis {
    let mut u = (p + d * t_in - ll) / width;
    if u < 0.0 {
        u = 0.0;
    }
    let mut k = u as u32;
    let nearest = (u + 0.5) as u32;
    let mut off = u - (nearest as f64);
    if off < 0.0 {
        off = -off;
    }
    // A position on a face belongs to the voxel the flight is heading into.
    if off < 1e-9 {
        k = nearest;
        if d < -1e-14 && nearest > 0u32 {
            k = nearest - 1u32;
        }
    }
    if k > shape - 1u32 {
        k = shape - 1u32;
    }
    // Runtime-typed (see rt_zero).
    let mut t_next = u * 0.0 + 1e300;
    let mut t_delta = u * 0.0 + 1e300;
    if d > 1e-14 {
        t_next = (ll + ((k + 1u32) as f64) * width - p) / d;
        t_delta = width / d;
    } else if d < -1e-14 {
        t_next = (ll + (k as f64) * width - p) / d;
        t_delta = -width / d;
    }
    WalkAxis {
        idx: k,
        t_next,
        t_delta,
    }
}

/// Where a flight is stopped to check its window; `bin` is `u32::MAX` when it
/// is not.
#[derive(CubeType)]
pub struct KernelStop {
    pub distance: f64,
    pub bin: u32,
}

/// The first place within `max_distance` where the windows are checked
/// between collisions and would act. Twin of `next_window_stop`, whose
/// comments say why each step is as it is.
#[allow(clippy::too_many_arguments)]
#[cube]
pub(crate) fn next_window_stop_kernel(
    vr: &[f64],
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    energy: f64,
    weight: f64,
    max_distance: f64,
    split: bool,
) -> KernelStop {
    let none = 4_294_967_295u32;
    let mut out_bin = 4_294_967_295u32;
    let mut out_t = max_distance;
    let groups = vr[8] as u32;
    let voxels = vr[9] as u32;
    let f = vr[12];

    // Where the flight is inside the mesh's box.
    let zero = px * 0.0;
    let mut t_in = zero;
    let mut t_out = zero + 1e300;
    let mut hits = energy >= vr[28] && energy <= vr[(28u32 + groups) as usize];
    let mut a = 0u32;
    while a < 3u32 {
        let mut p = px;
        let mut d = dx;
        if a == 1u32 {
            p = py;
            d = dy;
        }
        if a == 2u32 {
            p = pz;
            d = dz;
        }
        let ll = vr[(13u32 + a) as usize];
        let ur = vr[(16u32 + a) as usize];
        if d < 1e-14 && d > -1e-14 {
            if p < ll || p > ur {
                hits = false;
            }
        } else {
            let t1 = (ll - p) / d;
            let t2 = (ur - p) / d;
            let mut near = t1;
            let mut far = t2;
            if t2 < t1 {
                near = t2;
                far = t1;
            }
            if near > t_in {
                t_in = near;
            }
            if far < t_out {
                t_out = far;
            }
        }
        a += 1u32;
    }
    if t_in >= t_out || t_out <= 0.0 || t_in >= max_distance {
        hits = false;
    }
    if hits {
        let mut below = 0u32;
        let mut g = 0u32;
        while g <= groups {
            if vr[(28u32 + g) as usize] <= energy {
                below += 1u32;
            }
            g += 1u32;
        }
        if below < 1u32 {
            below = 1u32;
        }
        let mut group = below - 1u32;
        if group > groups - 1u32 {
            group = groups - 1u32;
        }
        let base = group * voxels;
        let s0 = vr[25] as u32;
        let s1 = vr[26] as u32;
        let s2 = vr[27] as u32;
        let wx = walk_axis(px, dx, vr[13], vr[22], s0, t_in);
        let wy = walk_axis(py, dy, vr[14], vr[23], s1, t_in);
        let wz = walk_axis(pz, dz, vr[15], vr[24], s2, t_in);
        let mut ix = wx.idx;
        let mut iy = wy.idx;
        let mut iz = wz.idx;
        let mut tx = wx.t_next;
        let mut ty = wy.t_next;
        let mut tz = wz.t_next;
        let mut bin = base + (iz * s1 + iy) * s0 + ix;
        let mut start = t_in;
        let between = split && vr[10] != 0.0;
        let mut going = true;
        // A crossing to judge at `start` before walking on: entering the mesh
        // from outside at first, then each face entered. One evaluation in
        // the loop serves both, which keeps the kernel small.
        let mut entered = t_in > 1e-9;
        while going {
            let w = window_bounds_kernel(
                vr,
                bin,
                px + dx * start,
                py + dy * start,
                pz + dz * start,
                dx,
                dy,
                dz,
            );
            if entered
                && w.lower >= 0.0
                && crossing_acts_kernel(vr, w.lower, w.upper, weight, split)
            {
                out_t = start;
                out_bin = bin;
                going = false;
            }
            if going {
                // The next face.
                let mut axis = 2u32;
                let mut t = tz;
                let mut leaves = iz == 0u32;
                if dz > 0.0 {
                    leaves = iz + 1u32 == s2;
                }
                if tx <= ty && tx <= tz {
                    axis = 0u32;
                    t = tx;
                    leaves = ix == 0u32;
                    if dx > 0.0 {
                        leaves = ix + 1u32 == s0;
                    }
                } else if ty <= tz {
                    axis = 1u32;
                    t = ty;
                    leaves = iy == 0u32;
                    if dy > 0.0 {
                        leaves = iy + 1u32 == s1;
                    }
                }
                if between && w.lower >= 0.0 {
                    // First the bounds at the far face (`probe` 0), then,
                    // when the stretch is steep and the check acts there, the
                    // halvings.
                    let heavy = weight > w.upper * f;
                    let mut before = start;
                    let mut after = t;
                    let mut probe = 0u32;
                    while probe <= 24u32 {
                        let mut mid = 0.5 * (before + after);
                        if probe == 0u32 {
                            mid = t;
                        }
                        let m = window_bounds_kernel(
                            vr,
                            bin,
                            px + dx * mid,
                            py + dy * mid,
                            pz + dz * mid,
                            dx,
                            dy,
                            dz,
                        );
                        let acts = between_acts(f, weight, w.upper, heavy, m.upper);
                        if probe == 0u32 {
                            if acts && w.upper > m.upper * vr[5] {
                                going = false;
                            } else {
                                probe = 24u32;
                            }
                        } else if acts {
                            after = mid;
                        } else {
                            before = mid;
                        }
                        probe += 1u32;
                    }
                    if !going && after < max_distance {
                        out_t = after;
                        out_bin = bin;
                    }
                }
                if t >= max_distance || leaves {
                    going = false;
                }
                if going {
                    if axis == 0u32 {
                        tx += wx.t_delta;
                        if dx > 0.0 {
                            ix += 1u32;
                        } else {
                            ix -= 1u32;
                        }
                    } else if axis == 1u32 {
                        ty += wy.t_delta;
                        if dy > 0.0 {
                            iy += 1u32;
                        } else {
                            iy -= 1u32;
                        }
                    } else {
                        tz += wz.t_delta;
                        if dz > 0.0 {
                            iz += 1u32;
                        } else {
                            iz -= 1u32;
                        }
                    }
                    bin = base + (iz * s1 + iy) * s0 + ix;
                    start = t;
                    entered = true;
                }
            }
        }
    }
    if out_bin == none {
        out_t = max_distance;
    }
    KernelStop {
        distance: out_t,
        bin: out_bin,
    }
}

/// Validation kernel: the window stop of one flight per thread, from ten
/// words (`position`, `direction`, `energy`, `weight`, the flight's length
/// and 1 where it may split). For tests only.
#[cfg(test)]
#[cube(launch)]
fn window_stop_test_kernel(vr: &[f64], flights: &[f64], out: &mut [f64]) {
    let i = ABSOLUTE_POS * 10;
    if i + 9 >= flights.len() {
        terminate!();
    }
    let stop = next_window_stop_kernel(
        vr,
        flights[i],
        flights[i + 1],
        flights[i + 2],
        flights[i + 3],
        flights[i + 4],
        flights[i + 5],
        flights[i + 6],
        flights[i + 7],
        flights[i + 8],
        flights[i + 9] > 0.0,
    );
    out[ABSOLUTE_POS * 2] = stop.distance;
    out[ABSOLUTE_POS * 2 + 1] = stop.bin as f64;
}

/// Validation kernel: the bin and bounds of one particle per thread, from
/// seven words (`position`, `direction`, `energy`). For tests only.
#[cfg(test)]
#[cube(launch)]
fn window_bounds_test_kernel(vr: &[f64], particles: &[f64], out: &mut [f64]) {
    let i = ABSOLUTE_POS * 7;
    if i + 6 >= particles.len() {
        terminate!();
    }
    let (px, py, pz) = (particles[i], particles[i + 1], particles[i + 2]);
    let bin = window_bin_kernel(vr, px, py, pz, particles[i + 6]);
    let o = ABSOLUTE_POS * 3;
    out[o] = bin as f64;
    out[o + 1] = -1.0;
    out[o + 2] = -1.0;
    if bin != 4_294_967_295u32 {
        let w = window_bounds_kernel(
            vr,
            bin,
            px,
            py,
            pz,
            particles[i + 3],
            particles[i + 4],
            particles[i + 5],
        );
        out[o + 1] = w.lower;
        out[o + 2] = w.upper;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neutron::variance_reduction::{
        next_window_stop, window_bin, window_bounds, KernelWeightWindows, VarianceReductionInputs,
        WindowLobe,
    };
    use crate::GpuInitError;

    fn run(ctx: &GpuContext, vr: &[f64], particles: &[f64]) -> Vec<f64> {
        let n = particles.len() / 7;
        let client = ctx.client();
        let vr_h = client.create_from_slice(bytemuck::cast_slice(vr));
        let p_h = client.create_from_slice(bytemuck::cast_slice(particles));
        let out_h = client.empty(3 * n * core::mem::size_of::<f64>());
        const WG: u32 = 64;
        launch!(
            window_bounds_test_kernel,
            &client,
            CubeCount::Static((n as u32).div_ceil(WG), 1, 1),
            CubeDim::new_1d(WG),
            BufferArg::from_raw_parts(vr_h, vr.len()),
            BufferArg::from_raw_parts(p_h, particles.len()),
            BufferArg::from_raw_parts(out_h.clone(), 3 * n),
        );
        bytemuck::cast_slice::<u8, f64>(&client.read_one(out_h).unwrap()).to_vec()
    }

    fn run_stops(ctx: &GpuContext, vr: &[f64], flights: &[f64]) -> Vec<f64> {
        let n = flights.len() / 10;
        let client = ctx.client();
        let vr_h = client.create_from_slice(bytemuck::cast_slice(vr));
        let f_h = client.create_from_slice(bytemuck::cast_slice(flights));
        let out_h = client.empty(2 * n * core::mem::size_of::<f64>());
        const WG: u32 = 64;
        launch!(
            window_stop_test_kernel,
            &client,
            CubeCount::Static((n as u32).div_ceil(WG), 1, 1),
            CubeDim::new_1d(WG),
            BufferArg::from_raw_parts(vr_h, vr.len()),
            BufferArg::from_raw_parts(f_h, flights.len()),
            BufferArg::from_raw_parts(out_h.clone(), 2 * n),
        );
        bytemuck::cast_slice::<u8, f64>(&client.read_one(out_h).unwrap()).to_vec()
    }

    /// Interpolated windows falling over many decades, with a lobe in some
    /// bins, none in others and one bin without a window: the kernel finds the
    /// same bin and, to the last few bits, the same bounds as the CPU twin, and
    /// stops the same flights at the same places.
    #[test]
    fn gpu_window_bounds_match_the_cpu_twin() {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(GpuInitError::NoF64Adapter) => {
                println!("no Vulkan f64 adapter -- skipping");
                return;
            }
        };
        // 4 x 3 x 2 voxels over [0, 4) x [0, 3) x [0, 2), two groups.
        let mesh = [
            0.0, 0.0, 0.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 3.0, 2.0,
        ];
        let bins = 48usize;
        let mut lower: Vec<f64> = (0..bins)
            .map(|b| 10f64.powf(-((b % 24) as f64) * 0.7 - (b / 24) as f64))
            .collect();
        let mut upper: Vec<f64> = lower.iter().map(|l| l * 5.0).collect();
        (lower[7], upper[7]) = (-1.0, -1.0);
        let lobes: Vec<Option<WindowLobe>> = (0..bins)
            .map(|b| {
                (b % 3 != 0).then(|| {
                    let phi = b as f64;
                    WindowLobe {
                        mean: [0.6 * phi.cos(), 0.6 * phi.sin(), 0.8],
                        concentration: [1.0, 30.0, 1000.0][b % 3],
                        scale: 0.5 + 0.1 * b as f64,
                        share: 0.1 + 0.8 * (b as f64 / bins as f64),
                        max_raise: 2.0,
                    }
                })
            })
            .collect();
        for (interpolated, lobes) in [
            (false, Vec::new()),
            (true, Vec::new()),
            (false, lobes.clone()),
            (true, lobes),
        ] {
            let vr = VarianceReductionInputs::off().with_weight_windows(&KernelWeightWindows {
                mesh,
                edges: vec![0.0, 1.0e6, 2.0e7],
                lower: lower.clone(),
                upper: upper.clone(),
                interpolated,
                lobes,
                crossing_factor: Some(3.0),
                survival_factor: 3.0,
                max_split: 10,
                weight_floor: 1e-38,
                split_budget: 10_000,
            });
            // Points over the mesh and a margin outside it.
            let mut particles = Vec::new();
            for i in 0..2000u32 {
                let u = |k: f64| (i as f64 * k).fract();
                let mu = 2.0 * u(0.754_877_666) - 1.0;
                let (r, phi) = (
                    (1.0 - mu * mu).sqrt(),
                    std::f64::consts::TAU * u(0.569_840_29),
                );
                particles.extend_from_slice(&[
                    4.4 * u(0.819_172_513) - 0.2,
                    3.4 * u(0.671_043_606) - 0.2,
                    2.4 * u(0.549_700_477) - 0.2,
                    r * phi.cos(),
                    r * phi.sin(),
                    mu,
                    2.1e7 * u(0.450_350_2),
                ]);
            }
            let gpu = run(&ctx, &vr.params, &particles);
            let mut windowed = 0;
            for (p, out) in particles.chunks(7).zip(gpu.chunks(3)) {
                let (pos, dir) = ([p[0], p[1], p[2]], [p[3], p[4], p[5]]);
                let bin = window_bin(&vr.params, pos, p[6]);
                assert_eq!(out[0], bin.map_or(u32::MAX as f64, |b| b as f64), "{p:?}");
                match bin.and_then(|b| window_bounds(&vr.params, b, pos, dir)) {
                    Some((lo, up)) => {
                        windowed += 1;
                        assert!(
                            (out[1] / lo - 1.0).abs() < 1e-13 && (out[2] / up - 1.0).abs() < 1e-13,
                            "{p:?}: gpu {:?} cpu {lo} {up}",
                            &out[1..]
                        );
                    }
                    None => assert!(out[1] < 0.0, "{p:?}: gpu {out:?}"),
                }
            }
            assert!(windowed > 1000, "only {windowed} points had a window");

            // The same points as flights, of weights over the windows' range,
            // through material and through voids.
            let mut flights = Vec::new();
            for (i, p) in particles.chunks(7).enumerate() {
                flights.extend_from_slice(p);
                let u = |k: f64| (i as f64 * k).fract();
                flights.extend_from_slice(&[
                    10f64.powf(2.0 - 18.0 * u(0.380_277_57)),
                    0.1 + 5.0 * u(0.290_163_21),
                    f64::from(u8::from(i % 3 != 0)),
                ]);
            }
            let gpu = run_stops(&ctx, &vr.params, &flights);
            let (mut stops, mut between) = (0, 0);
            for (p, out) in flights.chunks(10).zip(gpu.chunks(2)) {
                let stop = next_window_stop(
                    &vr.params,
                    [p[0], p[1], p[2]],
                    [p[3], p[4], p[5]],
                    p[6],
                    p[7],
                    p[8],
                    p[9] > 0.0,
                );
                let Some((distance, bin)) = stop else {
                    assert_eq!(out[1], u32::MAX as f64, "{p:?}: gpu {out:?}, cpu none");
                    continue;
                };
                assert_eq!(out[1], bin as f64, "{p:?}: gpu {out:?}, cpu {distance}");
                assert!(
                    (out[0] - distance).abs() < 1e-7,
                    "{p:?}: {out:?} {distance}"
                );
                stops += 1;
                let on_face = (0..3).any(|a| {
                    let x = p[a] + p[a + 3] * distance;
                    (x - x.round()).abs() < 1e-9
                });
                between += u32::from(!on_face);
            }
            assert!(stops > 200, "only {stops} flights stopped");
            assert_eq!(between > 20, interpolated, "{between} stops between faces");
        }
    }
}
