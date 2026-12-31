//! Which voxels of a mesh a flight crosses or a point is in, and the flight's
//! score in each. Both transport kernels score mesh tallies through here.

use cubecl::prelude::*;

use crate::common::polyfills::{atan2_f64, cos_f64, sin_f64};

/// Where a flight meets the planes between the voxels of one axis of a
/// rectangular mesh: plane `k`, counted from the lower side of the mesh, at
/// `origin + k * spacing` along it. It is between the outermost two from `near`
/// to `far`.
#[derive(CubeType, Clone, Copy)]
struct AxisPlanes {
    origin: f64,
    spacing: f64,
    near: f64,
    far: f64,
}

/// The planes of an axis with `n` voxels, for a flight from `start` that goes
/// `dir` along the axis per unit of its length. A flight parallel to them meets
/// them at 1e300, which stands in for infinity.
// `eq_op`: the zero made from a runtime value.
#[allow(clippy::eq_op)]
#[cube]
fn axis_planes(lower: f64, upper: f64, width: f64, n: f64, start: f64, dir: f64) -> AxisPlanes {
    let from_lower = start - lower;
    // From a runtime value: cubecl keeps an `f64` that starts from a literal at
    // compile time, and cannot then assign to it.
    let zero = from_lower - from_lower;
    let mut origin = zero + 1e300;
    let mut spacing = zero + 0.0;
    let mut near = zero - 1e300;
    let mut far = zero + 1e300;
    if dir >= 1e-14 || dir <= -1e-14 {
        origin = -from_lower / dir;
        spacing = width / dir;
        near = origin;
        far = origin + n * spacing;
        if dir < 0.0 {
            near = far;
            far = origin;
        }
    } else if from_lower < 0.0 || start >= upper {
        far = near;
    }
    AxisPlanes {
        origin,
        spacing,
        near,
        far,
    }
}

/// The voxel of an axis a flight is in after `traveled`. Round-off can put a
/// point on the mesh's boundary just outside, hence the limits.
#[cube]
fn axis_voxel(lower: f64, inv_width: f64, n: u32, start: f64, dir: f64, traveled: f64) -> u32 {
    let position = (start + traveled * dir - lower) * inv_width;
    let mut index = 0u32;
    if position > 0.0 {
        index = position as u32;
    }
    if index >= n {
        index = n - 1;
    }
    index
}

/// Score a flight of length `d` from `r0` along `dir` in every voxel of a
/// rectangular mesh it crosses: `d * length_fraction * score * weight`, in fixed
/// point at `scale`, added to `src_acc[src_base + base + voxel]`. The mesh is
/// packed at `mesh_params[mo..]` as
/// `[ll(3), ur(3), inv_width(3), width(3), shape(3)]`.
///
/// The twin of `crate::common::tallies::rect_mesh_crossings`, in the same order
/// of operations.
// `eq_op`: as in `axis_planes`.
#[allow(clippy::too_many_arguments, clippy::eq_op)]
#[cube]
pub(crate) fn mesh_rect_score_src_acc(
    mesh_params: &[f64],
    mo: u32,
    r0x: f64,
    r0y: f64,
    r0z: f64,
    dirx: f64,
    diry: f64,
    dirz: f64,
    d: f64,
    score: f64,
    weight: f64,
    base: u32,
    src_base: u32,
    scale: f64,
    src_acc: &mut [Atomic<u64>],
) {
    let shortest_slice = 1e-8_f64;
    let m = mo as usize;
    let (ll0, ll1, ll2) = (mesh_params[m], mesh_params[m + 1], mesh_params[m + 2]);
    let (n0, n1, n2) = (
        mesh_params[m + 12],
        mesh_params[m + 13],
        mesh_params[m + 14],
    );
    let x = axis_planes(ll0, mesh_params[m + 3], mesh_params[m + 9], n0, r0x, dirx);
    let y = axis_planes(ll1, mesh_params[m + 4], mesh_params[m + 10], n1, r0y, diry);
    let z = axis_planes(ll2, mesh_params[m + 5], mesh_params[m + 11], n2, r0z, dirz);

    // The length from the end points, as on the CPU, which has no `d`.
    let ex = (r0x + dirx * d) - r0x;
    let ey = (r0y + diry * d) - r0y;
    let ez = (r0z + dirz * d) - r0z;
    let length = (ex * ex + ey * ey + ez * ez).sqrt();

    // The part of the flight in the mesh.
    let mut traveled = length - length;
    let mut end = length + 0.0;
    if x.near > traveled {
        traveled = x.near;
    }
    if y.near > traveled {
        traveled = y.near;
    }
    if z.near > traveled {
        traveled = z.near;
    }
    if x.far < end {
        end = x.far;
    }
    if y.far < end {
        end = y.far;
    }
    if z.far < end {
        end = z.far;
    }

    if end - traveled > shortest_slice {
        let (s0, s1, s2) = (n0 as u32, n1 as u32, n2 as u32);
        let ix = axis_voxel(ll0, mesh_params[m + 6], s0, r0x, dirx, traveled);
        let iy = axis_voxel(ll1, mesh_params[m + 7], s1, r0y, diry, traveled);
        let iz = axis_voxel(ll2, mesh_params[m + 8], s2, r0z, dirz, traveled);
        let mut voxel = ((iz * s1 + iy) * s0 + ix) as i32;

        // For each axis, the next plane, and what crossing it adds to the
        // plane's number and to the voxel's.
        let mut plane_x = ix as f64 + 1.0;
        let mut plane_y = iy as f64 + 1.0;
        let mut plane_z = iz as f64 + 1.0;
        let mut step_x = plane_x - ix as f64;
        let mut step_y = plane_y - iy as f64;
        let mut step_z = plane_z - iz as f64;
        let mut stride_x = 1i32;
        let mut stride_y = s0 as i32;
        let mut stride_z = (s0 * s1) as i32;
        if x.spacing < 0.0 {
            plane_x = ix as f64;
            step_x = -step_x;
            stride_x = -stride_x;
        }
        if y.spacing < 0.0 {
            plane_y = iy as f64;
            step_y = -step_y;
            stride_y = -stride_y;
        }
        if z.spacing < 0.0 {
            plane_z = iz as f64;
            step_z = -step_z;
            stride_z = -stride_z;
        }
        let mut next_x = x.origin + plane_x * x.spacing;
        let mut next_y = y.origin + plane_y * y.spacing;
        let mut next_z = z.origin + plane_z * z.spacing;

        // Every pass crosses a plane, so this many is more than enough. A
        // kernel that did not stop would hang the GPU.
        let most = s0 + s1 + s2 + 8u32;
        let mut passes = 0u32;
        while traveled < end && passes < most {
            let voxel_here = voxel;
            let mut reached = end;
            if next_x <= next_y && next_x <= next_z {
                if next_x < end {
                    reached = next_x;
                }
                voxel += stride_x;
                plane_x += step_x;
                next_x = x.origin + plane_x * x.spacing;
            } else if next_y <= next_z {
                if next_y < end {
                    reached = next_y;
                }
                voxel += stride_y;
                plane_y += step_y;
                next_y = y.origin + plane_y * y.spacing;
            } else {
                if next_z < end {
                    reached = next_z;
                }
                voxel += stride_z;
                plane_z += step_z;
                next_z = z.origin + plane_z * z.spacing;
            }
            let slice = reached - traveled;
            if slice > shortest_slice {
                let scaled = d * (slice / length) * score * weight * scale;
                let mut bits = -((-scaled + 0.5) as i64);
                if scaled >= 0.0 {
                    bits = (scaled + 0.5) as i64;
                }
                let slot = src_base + base + voxel_here as u32;
                src_acc[slot as usize].fetch_add(u64::reinterpret(bits));
            }
            traveled = reached;
            passes += 1u32;
        }
    }
}

/// `#[cube]` twin of `crate::common::tallies::rect_mesh_bin_at` /
/// `RegularRectangularMesh::get_bin`: the row-major voxel index for a point in
/// a rectangular mesh (packed descriptor at `mesh_params[mo..]`), or
/// `u32::MAX` if the point is outside the mesh. Used by the collision estimator.
/// Floors are `as u32` casts of non-negative reals.
#[allow(clippy::manual_clamp)]
#[cube]
pub(crate) fn rect_mesh_bin_at_kernel(
    mesh_params: &[f64],
    mo: u32,
    px: f64,
    py: f64,
    pz: f64,
) -> u32 {
    let mob = mo as usize;
    let ll0 = mesh_params[mob];
    let ll1 = mesh_params[mob + 1];
    let ll2 = mesh_params[mob + 2];
    let ur0 = mesh_params[mob + 3];
    let ur1 = mesh_params[mob + 4];
    let ur2 = mesh_params[mob + 5];
    let iw0 = mesh_params[mob + 6];
    let iw1 = mesh_params[mob + 7];
    let iw2 = mesh_params[mob + 8];
    let sh0 = mesh_params[mob + 12] as u32;
    let sh1 = mesh_params[mob + 13] as u32;
    let sh2 = mesh_params[mob + 14] as u32;
    let mut out = 4_294_967_295u32;
    let mut inside = true;
    if px < ll0 || px >= ur0 {
        inside = false;
    }
    if py < ll1 || py >= ur1 {
        inside = false;
    }
    if pz < ll2 || pz >= ur2 {
        inside = false;
    }
    if inside {
        let mut vx = ((px - ll0) * iw0) as u32;
        let mut vy = ((py - ll1) * iw1) as u32;
        let mut vz = ((pz - ll2) * iw2) as u32;
        if vx >= sh0 {
            vx = sh0 - 1;
        }
        if vy >= sh1 {
            vy = sh1 - 1;
        }
        if vz >= sh2 {
            vz = sh2 - 1;
        }
        out = (vz * sh1 + vy) * sh0 + vx;
    }
    out
}

// =====================================================================
// Cylindrical mesh scoring
//
// `#[cube]` mirrors of the plain-Rust twins in `crate::common::tallies`
// (`cyl_mesh_crossings` / `cyl_mesh_bin_at`), themselves faithful ports of
// `yamc_tallies::mesh::CylindricalMesh`. The `cyl_mesh_dda_twin` gate test
// validates that DDA in plain Rust; these kernels reproduce it under the cubecl
// constraints (1e300 sentinel for INFINITY, explicit if/else for min/abs,
// signed-round for the fixed-point cast, `atan2_f64`/`sin_f64`/`cos_f64`
// polyfills for the transcendentals). Descriptor layout: header
// `[origin[3], nr, nphi, nz, full_phi]` (`MESH_CYL_HEADER` = 7 words) then grids
// `r_grid[nr+1]`, `r_grid_sq[nr+1]`, `phi_grid[nphi+1]`, `z_grid[nz+1]`.
// =====================================================================

/// Bracket `v` into a cell of the strictly-increasing grid stored at
/// `mesh_params[off..off + n + 1]`: the index `i` with `grid[i] <= v < grid[i+1]`,
/// or `n` (a non-cell sentinel) when `v` is outside `[grid[0], grid[n])`. Twin of
/// `cyl_bracket` / `yamc_tallies::mesh::bracket`.
#[cube]
fn cyl_bracket_kernel(mesh_params: &[f64], off: u32, n: u32, v: f64) -> u32 {
    let base = off as usize;
    let lo = mesh_params[base];
    let hi = mesh_params[base + n as usize];
    let mut idx = n; // outside sentinel
    if v >= lo && v < hi {
        // partition_point(|g| g <= v): count leading edges <= v, cell = count-1.
        let mut count = 0u32;
        let mut i = 0u32;
        while i <= n {
            if mesh_params[base + i as usize] <= v {
                count += 1u32;
            }
            i += 1u32;
        }
        idx = count - 1u32;
    }
    idx
}

/// First root `> l` of `a·t² + 2b·t + (c - R²) = 0`, or the `1e300` sentinel
/// when there is none. Twin of `CylMeshView::shell_crossing`.
// `l - l` forces a RUNTIME-typed 0.0 for the sentinel; a literal would make
// cubecl expand it as comptime.
#[allow(clippy::eq_op)]
#[cube]
fn cyl_shell_crossing(a: f64, b: f64, c: f64, r_sq: f64, r: f64, l: f64) -> f64 {
    let rt_zero = l - l;
    let big = rt_zero + 1e300_f64;
    let fp = 1e-14_f64;
    let coincident = 1e-10_f64;
    let mut out = big;
    if r > 0.0 && a >= fp {
        let pn = b / a;
        let disc = pn * pn - (c - r_sq) / a;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            let t1 = -pn - sq;
            let t2 = -pn + sq;
            let thresh = l + coincident;
            if t1 > thresh {
                out = t1;
            } else if t2 > thresh {
                out = t2;
            }
        }
    }
    out
}

/// Distance `> l` at which the track crosses the half-plane at angle `phi`, or
/// the `1e300` sentinel (parallel, behind, or on the antipodal half-plane). Twin
/// of `CylMeshView::phi_crossing`.
#[allow(clippy::eq_op)] // `l - l` forces a runtime-typed 0.0, as in `cyl_shell_crossing`.
#[cube]
fn cyl_phi_crossing(px: f64, py: f64, dx: f64, dy: f64, phi: f64, l: f64) -> f64 {
    let rt_zero = l - l;
    let big = rt_zero + 1e300_f64;
    let fp = 1e-14_f64;
    let coincident = 1e-10_f64;
    let s = sin_f64(phi);
    let co = cos_f64(phi);
    let denom = dx * s - dy * co;
    let mut adenom = denom;
    if denom < 0.0 {
        adenom = -denom;
    }
    let mut out = big;
    if adenom >= fp {
        let t = -(px * s - py * co) / denom;
        if t > l + coincident {
            let x = px + t * dx;
            let y = py + t * dy;
            if co * x + s * y > 0.0 {
                out = t;
            }
        }
    }
    out
}

/// `1` if the local-frame point `(x, y, zc)` lies inside the mesh, else `0`.
/// Twin of `CylMeshView::indices_local(...).is_some()`.
// `phi = phi + two_pi` stays explicit because cubecl needs the non-`+=` form.
#[allow(clippy::assign_op_pattern)]
#[cube]
fn cyl_inside(
    mesh_params: &[f64],
    r_off: u32,
    phi_off: u32,
    z_off: u32,
    nr: u32,
    nphi: u32,
    nz: u32,
    full_phi: u32,
    x: f64,
    y: f64,
    zc: f64,
) -> u32 {
    let fp = 1e-14_f64;
    let two_pi = std::f64::consts::TAU;
    let rho = (x * x + y * y).sqrt();
    let ir = cyl_bracket_kernel(mesh_params, r_off, nr, rho);
    let iz = cyl_bracket_kernel(mesh_params, z_off, nz, zc);
    let mut ok = 1u32;
    if ir >= nr {
        ok = 0u32;
    }
    if iz >= nz {
        ok = 0u32;
    }
    if rho >= fp {
        let mut phi = atan2_f64(y, x);
        if phi < 0.0 {
            phi = phi + two_pi;
        }
        let last_phi = mesh_params[(phi_off + nphi) as usize];
        if full_phi == 1u32 && phi >= last_phi {
            phi = last_phi - fp;
        }
        let iphi = cyl_bracket_kernel(mesh_params, phi_off, nphi, phi);
        if iphi >= nphi {
            ok = 0u32;
        }
    }
    ok
}

/// Smallest distance in `(l, total]` at which the track first lies inside the
/// mesh, or the `1e300` sentinel when it never does. Handles initial entry and
/// re-entry through the central hole / a φ wedge. Twin of
/// `CylMeshView::first_entry`. The `consider` closure is inlined per candidate
/// (cubecl has no closures / `&mut f64` params); every candidate keeps the
/// smallest valid `t`, so the fixed candidate order matches the twin's result.
#[cube]
// `l - l` forces a runtime-typed 0.0, as in `cyl_shell_crossing`.
#[allow(clippy::too_many_arguments, clippy::eq_op)]
fn cyl_first_entry(
    mesh_params: &[f64],
    r_off: u32,
    rsq_off: u32,
    phi_off: u32,
    z_off: u32,
    nr: u32,
    nphi: u32,
    nz: u32,
    full_phi: u32,
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    a: f64,
    b: f64,
    c: f64,
    l: f64,
    total: f64,
) -> f64 {
    let rt_zero = l - l;
    let big = rt_zero + 1e300_f64;
    let fp = 1e-14_f64;
    let tiny = 1e-8_f64;
    let coincident = 1e-10_f64;
    let mut best = big;

    // Both bounding radial shells (inner index 0, outer index nr).
    let mut si = 0u32;
    while si < 2u32 {
        let shell = if si == 0u32 { 0u32 } else { nr };
        let r = mesh_params[(r_off + shell) as usize];
        let r_sq = mesh_params[(rsq_off + shell) as usize];
        if r > 0.0 && a >= fp {
            let pn = b / a;
            let disc = pn * pn - (c - r_sq) / a;
            if disc >= 0.0 {
                let sq = disc.sqrt();
                let t1 = -pn - sq;
                if t1 > l + coincident && t1 < best && t1 <= total {
                    let ex = px + (t1 + tiny) * dx;
                    let ey = py + (t1 + tiny) * dy;
                    let ez = pz + (t1 + tiny) * dz;
                    if cyl_inside(
                        mesh_params,
                        r_off,
                        phi_off,
                        z_off,
                        nr,
                        nphi,
                        nz,
                        full_phi,
                        ex,
                        ey,
                        ez,
                    ) == 1u32
                    {
                        best = t1;
                    }
                }
                let t2 = -pn + sq;
                if t2 > l + coincident && t2 < best && t2 <= total {
                    let ex = px + (t2 + tiny) * dx;
                    let ey = py + (t2 + tiny) * dy;
                    let ez = pz + (t2 + tiny) * dz;
                    if cyl_inside(
                        mesh_params,
                        r_off,
                        phi_off,
                        z_off,
                        nr,
                        nphi,
                        nz,
                        full_phi,
                        ex,
                        ey,
                        ez,
                    ) == 1u32
                    {
                        best = t2;
                    }
                }
            }
        }
        si += 1u32;
    }

    // φ end walls (only meaningful for a partial sector).
    if full_phi == 0u32 {
        let mut pi = 0u32;
        while pi < 2u32 {
            let phi_edge = if pi == 0u32 {
                mesh_params[phi_off as usize]
            } else {
                mesh_params[(phi_off + nphi) as usize]
            };
            let t = cyl_phi_crossing(px, py, dx, dy, phi_edge, l);
            if t > l + coincident && t < best && t <= total {
                let ex = px + (t + tiny) * dx;
                let ey = py + (t + tiny) * dy;
                let ez = pz + (t + tiny) * dz;
                if cyl_inside(
                    mesh_params,
                    r_off,
                    phi_off,
                    z_off,
                    nr,
                    nphi,
                    nz,
                    full_phi,
                    ex,
                    ey,
                    ez,
                ) == 1u32
                {
                    best = t;
                }
            }
            pi += 1u32;
        }
    }

    // z end planes.
    let mut adz = dz;
    if dz < 0.0 {
        adz = -dz;
    }
    if adz >= fp {
        let mut zi = 0u32;
        while zi < 2u32 {
            let zp = if zi == 0u32 {
                mesh_params[z_off as usize]
            } else {
                mesh_params[(z_off + nz) as usize]
            };
            let t = (zp - pz) / dz;
            if t > l + coincident && t < best && t <= total {
                let ex = px + (t + tiny) * dx;
                let ey = py + (t + tiny) * dy;
                let ez = pz + (t + tiny) * dz;
                if cyl_inside(
                    mesh_params,
                    r_off,
                    phi_off,
                    z_off,
                    nr,
                    nphi,
                    nz,
                    full_phi,
                    ex,
                    ey,
                    ez,
                ) == 1u32
                {
                    best = t;
                }
            }
            zi += 1u32;
        }
    }
    best
}

/// Analytic `(r, φ, z)` voxel walk of the step `r0 -> r0 + dir·d`, atomic-adding
/// `d · length_fraction · score · weight · scale` (signed fixed-point) into
/// `src_acc[src_base + base + voxel]` per voxel crossed. `#[cube]` twin of
/// `crate::common::tallies::cyl_mesh_crossings`; same signature shape as
/// `mesh_rect_score_src_acc`. Degenerate (sub-`2·tiny`) steps are dropped
/// (statistically negligible), matching the rect kernel.
#[cube]
// `total_length - total_length` forces a runtime-typed 0.0, as in `cyl_shell_crossing`;
// `phi = phi + two_pi` stays explicit because cubecl needs the non-`+=` form.
#[allow(clippy::too_many_arguments, clippy::eq_op, clippy::assign_op_pattern)]
pub(crate) fn cyl_mesh_score_src_acc(
    mesh_params: &[f64],
    mo: u32,
    r0x: f64,
    r0y: f64,
    r0z: f64,
    dirx: f64,
    diry: f64,
    dirz: f64,
    d: f64,
    score: f64,
    weight: f64,
    base: u32,
    src_base: u32,
    scale: f64,
    src_acc: &mut [Atomic<u64>],
) {
    let tiny = 1e-8_f64;
    let fp = 1e-14_f64;
    let coincident = 1e-10_f64;
    let two_pi = std::f64::consts::TAU;

    let mob = mo as usize;
    let ox = mesh_params[mob];
    let oy = mesh_params[mob + 1];
    let oz = mesh_params[mob + 2];
    let nr = mesh_params[mob + 3] as u32;
    let nphi = mesh_params[mob + 4] as u32;
    let nz = mesh_params[mob + 5] as u32;
    let full_phi = if mesh_params[mob + 6] > 0.5 {
        1u32
    } else {
        0u32
    };
    let r_off = mo + 7u32;
    let rsq_off = r_off + nr + 1u32;
    let phi_off = rsq_off + nr + 1u32;
    let z_off = phi_off + nphi + 1u32;

    let r1x = r0x + dirx * d;
    let r1y = r0y + diry * d;
    let r1z = r0z + dirz * d;
    let ex = r1x - r0x;
    let ey = r1y - r0y;
    let ez = r1z - r0z;
    let total_length = (ex * ex + ey * ey + ez * ez).sqrt();
    let rt_zero = total_length - total_length;
    let big = rt_zero + 1e300_f64;

    // Local frame start `p` and radial quadratic coefficients ρ²=a·t²+2b·t+c.
    let px0 = r0x - ox;
    let py0 = r0y - oy;
    let pz0 = r0z - oz;
    let a = dirx * dirx + diry * diry;
    let b = px0 * dirx + py0 * diry;
    let c = px0 * px0 + py0 * py0;

    let mut run = true;
    if total_length < 2.0 * tiny {
        run = false; // drop degenerate steps
    }
    let mut l = rt_zero;
    let cap = 4u32 * (nr + nphi + nz) + 32u32;
    let mut iter = 0u32;
    while run && iter < cap {
        iter += 1u32;
        if l >= total_length {
            run = false;
        } else {
            // Probe just past the cursor so we are inside the new cell.
            let mut lp = l + tiny;
            if lp > total_length {
                lp = total_length;
            }
            let prx = px0 + lp * dirx;
            let pry = py0 + lp * diry;
            let prz = pz0 + lp * dirz;
            // indices_local(prx, pry, prz), inlined.
            let rho = (prx * prx + pry * pry).sqrt();
            let ir = cyl_bracket_kernel(mesh_params, r_off, nr, rho);
            let iz = cyl_bracket_kernel(mesh_params, z_off, nz, prz);
            let mut iphi = 0u32;
            let mut inside = true;
            if ir >= nr {
                inside = false;
            }
            if iz >= nz {
                inside = false;
            }
            if rho >= fp {
                let mut phi = atan2_f64(pry, prx);
                if phi < 0.0 {
                    phi = phi + two_pi;
                }
                let last_phi = mesh_params[(phi_off + nphi) as usize];
                if full_phi == 1u32 && phi >= last_phi {
                    phi = last_phi - fp;
                }
                iphi = cyl_bracket_kernel(mesh_params, phi_off, nphi, phi);
                if iphi >= nphi {
                    inside = false;
                }
            }

            if inside {
                // Distance to leave this cell = nearest wall crossing > l.
                let ri = mesh_params[(r_off + ir) as usize];
                let ro = mesh_params[(r_off + ir + 1u32) as usize];
                let rsi = mesh_params[(rsq_off + ir) as usize];
                let rso = mesh_params[(rsq_off + ir + 1u32) as usize];
                let dr_in = cyl_shell_crossing(a, b, c, rsi, ri, l);
                let dr_out = cyl_shell_crossing(a, b, c, rso, ro, l);
                let mut dr = dr_in;
                if dr_out < dr {
                    dr = dr_out;
                }
                let plo = mesh_params[(phi_off + iphi) as usize];
                let phiup = mesh_params[(phi_off + iphi + 1u32) as usize];
                let dphi_lo = cyl_phi_crossing(px0, py0, dirx, diry, plo, l);
                let dphi_hi = cyl_phi_crossing(px0, py0, dirx, diry, phiup, l);
                let mut dphi = dphi_lo;
                if dphi_hi < dphi {
                    dphi = dphi_hi;
                }
                let mut dz = big;
                let mut adz = dirz;
                if dirz < 0.0 {
                    adz = -dirz;
                }
                if adz >= fp {
                    let mut plane = mesh_params[(z_off + iz) as usize];
                    if dirz > 0.0 {
                        plane = mesh_params[(z_off + iz + 1u32) as usize];
                    }
                    let tz = (plane - pz0) / dirz;
                    if tz > l + coincident {
                        dz = tz;
                    }
                }
                // Radial perigee t* = -b/a: forced event (radial turnaround /
                // through-axis φ flip).
                let mut d_peri = big;
                if a >= fp {
                    let t_star = -b / a;
                    if t_star > l + coincident {
                        d_peri = t_star;
                    }
                }
                let mut dmin = dr;
                if dphi < dmin {
                    dmin = dphi;
                }
                if dz < dmin {
                    dmin = dz;
                }
                if d_peri < dmin {
                    dmin = d_peri;
                }
                if total_length < dmin {
                    dmin = total_length;
                }
                let seg = dmin - l;
                if seg > tiny {
                    let voxel = (iz * nphi + iphi) * nr + ir;
                    let lf = seg / total_length;
                    let contrib = d * lf * score * weight;
                    let sc = contrib * scale;
                    let mut sb = -((-sc + 0.5) as i64);
                    if sc >= 0.0 {
                        sb = (sc + 0.5) as i64;
                    }
                    let idx = src_base + base + voxel;
                    src_acc[idx as usize].fetch_add(u64::reinterpret(sb));
                }
                if dmin >= total_length {
                    run = false;
                } else {
                    l = dmin;
                }
            } else {
                // Outside: jump to the next boundary that lands us inside.
                let te = cyl_first_entry(
                    mesh_params,
                    r_off,
                    rsq_off,
                    phi_off,
                    z_off,
                    nr,
                    nphi,
                    nz,
                    full_phi,
                    px0,
                    py0,
                    pz0,
                    dirx,
                    diry,
                    dirz,
                    a,
                    b,
                    c,
                    l,
                    total_length,
                );
                if te < total_length {
                    l = te;
                } else {
                    run = false;
                }
            }
        }
    }
}

/// `#[cube]` twin of `crate::common::tallies::cyl_mesh_bin_at` /
/// `CylindricalMesh::get_bin`: the flat `(iz*nphi+iphi)*nr+ir` voxel index for a
/// point, or `u32::MAX` if outside the mesh. Used by the collision estimator.
// `phi = phi + two_pi` stays explicit because cubecl needs the non-`+=` form.
#[allow(clippy::assign_op_pattern)]
#[cube]
pub(crate) fn cyl_mesh_bin_at_kernel(
    mesh_params: &[f64],
    mo: u32,
    px: f64,
    py: f64,
    pz: f64,
) -> u32 {
    let fp = 1e-14_f64;
    let two_pi = std::f64::consts::TAU;
    let mob = mo as usize;
    let ox = mesh_params[mob];
    let oy = mesh_params[mob + 1];
    let oz = mesh_params[mob + 2];
    let nr = mesh_params[mob + 3] as u32;
    let nphi = mesh_params[mob + 4] as u32;
    let nz = mesh_params[mob + 5] as u32;
    let full_phi = if mesh_params[mob + 6] > 0.5 {
        1u32
    } else {
        0u32
    };
    let r_off = mo + 7u32;
    let phi_off = r_off + 2u32 * (nr + 1u32);
    let z_off = phi_off + nphi + 1u32;

    let x = px - ox;
    let y = py - oy;
    let zc = pz - oz;
    let rho = (x * x + y * y).sqrt();
    let ir = cyl_bracket_kernel(mesh_params, r_off, nr, rho);
    let iz = cyl_bracket_kernel(mesh_params, z_off, nz, zc);
    let mut out = 4_294_967_295u32;
    let mut inside = true;
    if ir >= nr {
        inside = false;
    }
    if iz >= nz {
        inside = false;
    }
    let mut iphi = 0u32;
    if rho >= fp {
        let mut phi = atan2_f64(y, x);
        if phi < 0.0 {
            phi = phi + two_pi;
        }
        let last_phi = mesh_params[(phi_off + nphi) as usize];
        if full_phi == 1u32 && phi >= last_phi {
            phi = last_phi - fp;
        }
        iphi = cyl_bracket_kernel(mesh_params, phi_off, nphi, phi);
        if iphi >= nphi {
            inside = false;
        }
    }
    if inside {
        out = (iz * nphi + iphi) * nr + ir;
    }
    out
}
