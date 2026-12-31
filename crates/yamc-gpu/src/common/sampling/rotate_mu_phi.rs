//! Turning a direction by a scattering cosine and an azimuth on the GPU (CPU:
//! `yamc_physics::neutron::interaction::rotate_direction_fast`).

#[cfg(test)]
use crate::common::launch::Buffer;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// Rotated unit direction.
#[derive(CubeType)]
pub struct RotatedDir {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

/// The unit direction `(dx, dy, dz)` turned by the angle whose cosine is `mu`, at
/// the azimuth of cosine `cos_phi` and sine `sin_phi` (CPU: `axes_about`, which
/// says where the two axes `a` and `b` come from).
#[cube]
pub fn rotate_mu_phi(dx: f64, dy: f64, dz: f64, mu: f64, cos_phi: f64, sin_phi: f64) -> RotatedDir {
    let mut sign = 1.0_f64;
    if dz < 0.0 {
        sign = -1.0_f64;
    }
    let c = -1.0_f64 / (sign + dz);
    let xy = dx * dy * c;
    let a_x = 1.0 + sign * dx * dx * c;
    let a_y = sign * xy;
    let a_z = -sign * dx;
    let b_y = sign + dy * dy * c;

    let sin_theta_sq = 1.0 - mu * mu;
    let mut sin_theta = 0.0_f64;
    if sin_theta_sq > 0.0 {
        sin_theta = sin_theta_sq.sqrt();
    }
    let p = sin_theta * cos_phi;
    let q = sin_theta * sin_phi;
    RotatedDir {
        x: mu * dx + p * a_x + q * xy,
        y: mu * dy + p * a_y + q * b_y,
        z: mu * dz + p * a_z - q * dy,
    }
}

/// Per-thread test launcher: rotate `dirs[3i..3i+3]` by `(mus[i], phis_cos[i],
/// phis_sin[i])`; write the rotated direction to `out[3i..3i+3]`.
#[cfg(test)]
#[cube(launch)]
fn rotate_mu_phi_kernel(
    dirs: &[f64],
    mus: &[f64],
    phis_cos: &[f64],
    phis_sin: &[f64],
    out: &mut [f64],
) {
    if ABSOLUTE_POS >= mus.len() {
        terminate!();
    }
    let i = ABSOLUTE_POS;
    let r = rotate_mu_phi(
        dirs[3 * i],
        dirs[3 * i + 1],
        dirs[3 * i + 2],
        mus[i],
        phis_cos[i],
        phis_sin[i],
    );
    out[3 * i] = r.x;
    out[3 * i + 1] = r.y;
    out[3 * i + 2] = r.z;
}

/// Run the rotation for each `(dirs[3i..], mus[i], phis[i])` triple. `phis`
/// are angles in radians (cos/sin computed host-side). Returns the rotated
/// directions flat.
#[cfg(test)]
pub fn run_rotate_mu_phi(ctx: &GpuContext, dirs: &[f64], mus: &[f64], phis: &[f64]) -> Vec<f64> {
    assert_eq!(dirs.len(), 3 * mus.len());
    assert_eq!(mus.len(), phis.len());
    let client = ctx.client();
    let n = mus.len();
    let cos_p: Vec<f64> = phis.iter().map(|p| p.cos()).collect();
    let sin_p: Vec<f64> = phis.iter().map(|p| p.sin()).collect();
    let dirs_h = Buffer::of(&client, dirs);
    let mus_h = Buffer::of(&client, mus);
    let cos_h = Buffer::of(&client, &cos_p);
    let sin_h = Buffer::of(&client, &sin_p);
    let out_h = Buffer::uninit::<f64>(&client, dirs.len());

    const WORKGROUP_SIZE: u32 = 64;
    let groups = (n as u32).div_ceil(WORKGROUP_SIZE);

    rotate_mu_phi_kernel::launch(
        &client,
        CubeCount::Static(groups, 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
        dirs_h.arg(),
        mus_h.arg(),
        cos_h.arg(),
        sin_h.arg(),
        out_h.arg(),
    );

    out_h.read(&client)
}

#[cfg(test)]
mod tests;
