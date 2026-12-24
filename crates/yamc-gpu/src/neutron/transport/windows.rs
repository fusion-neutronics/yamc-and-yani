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
    let voxel = rect_mesh_bin_at_kernel(vr, 12u32, px, py, pz);
    let groups = vr[8] as u32;
    if voxel != 4_294_967_295u32 && energy >= vr[27] && energy <= vr[(27u32 + groups) as usize] {
        // The group: the edges at or below the energy, less one, within the
        // groups.
        let mut below = 0u32;
        let mut g = 0u32;
        while g <= groups {
            if vr[(27u32 + g) as usize] <= energy {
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
#[allow(clippy::too_many_arguments)]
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
    let lo_off = 28u32 + groups;
    let mut lower = vr[(lo_off + bin) as usize];
    let mut upper = vr[(lo_off + bins + bin) as usize];
    let logs = vr[10] as u32;
    if logs != 0u32 && lower > 0.0 {
        let base = bin - bin % voxels;
        let s0 = vr[24] as u32;
        let s1 = vr[25] as u32;
        let ax = blend_axis(px, vr[12], vr[21], s0);
        let ay = blend_axis(py, vr[13], vr[22], s1);
        let az = blend_axis(pz, vr[14], vr[23], vr[26] as u32);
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
            lower *= factor;
            if factor > 1.0 {
                upper *= factor;
            }
        }
    }
    KernelWindow { lower, upper }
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
        window_bin, window_bounds, NeutronWeightWindows, VarianceReductionInputs, WindowLobe,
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

    /// Interpolated windows falling over many decades, with a lobe in some
    /// bins, none in others and one bin without a window: the kernel finds the
    /// same bin and, to the last few bits, the same bounds as the CPU twin.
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
            let vr = VarianceReductionInputs::off().with_weight_windows(&NeutronWeightWindows {
                mesh,
                edges: vec![0.0, 1.0e6, 2.0e7],
                lower: lower.clone(),
                upper: upper.clone(),
                interpolated,
                lobes,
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
        }
    }
}
