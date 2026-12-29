//! What a photon does at a collision: the four interactions, and the secondary
//! photons they make, which wait on the history's stack.

use cubecl::prelude::*;

use super::cross_sections::{GridPoint, StepXs};
use super::tables::*;
use super::{
    DOP_MAX_RELAX, DOP_MAX_SHELLS, IFF_MAX_POINTS, MASS_ELECTRON_EV, PHOTON_CASCADE_STACK_CAP,
    PHOTON_PARAM_AR_SHELL_STRIDE, PHOTON_PARAM_AR_TRANS_STRIDE, PHOTON_PARAM_CUTOFF, PLANCK_C_EVA,
};
use crate::common::launch::Paused;
use crate::common::pcg32::{draw, pcg_next};
use crate::common::polyfills::{cos_f64, exp_f64, ln_f64, sin_f64};
use crate::common::walk::{turn, Walk};
use crate::photon::sampling::atomic_relaxation::sample_relax_transition;
use crate::photon::sampling::compton_doppler::compton_doppler_sample;
use crate::photon::sampling::compton_scatter::compton_kahn_propose;
use crate::photon::sampling::incoherent_sf::incoherent_s_at;
use crate::photon::sampling::pe_subshell::sample_pe_subshell;
use crate::photon::sampling::photon_element_select::select_photon_element;
use crate::photon::sampling::photon_select::select_photon_reaction;
use crate::photon::sampling::rayleigh_scatter::rayleigh_propose;
use crate::photon::sampling::rotate_mu_phi::{rotate_mu_phi, RotatedDir};
use crate::photon::sampling::sauter_direction::sample_sauter_direction;
use crate::photon::ttb_energy::ttb_photon_energy;

/// No shell, of a relaxation table.
const NO_SHELL: u32 = u32::MAX;

/// Vacancies an atom may have waiting to be filled, more than the CPU's
/// `atomic_relaxation` can hold.
const MAX_VACANCIES: u32 = 8;

/// Generations of secondaries whose charged particles still radiate. Without a
/// limit the cascade is unbounded.
const MAX_DEPTH: u32 = 3;

/// The photon coming into a collision, and the stream it draws from.
#[derive(CubeType)]
struct Incoming {
    pub energy: f64,
    pub px: f64,
    pub py: f64,
    pub pz: f64,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    pub weight: f64,
    /// Its generation: 0 of a source photon.
    pub depth: u32,
    pub mat_idx: u32,
    /// The element struck.
    pub element: u32,
    /// The energy below which photons are not followed.
    pub cutoff: f64,
    pub rng: RuntimeCell<u64>,
}

/// The photon after a scatter.
#[derive(CubeType)]
struct Scattered {
    pub energy: f64,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    /// 0 when no scatter was found for it, which ends it.
    pub alive: u32,
}

/// The secondary photons a history has still to fly, the last one made first.
/// One that finds the stack full is left where it was made as deposited energy.
#[derive(CubeType)]
pub(super) struct Secondaries {
    pub len: RuntimeCell<u32>,
    pub energy: Array<f64>,
    pub px: Array<f64>,
    pub py: Array<f64>,
    pub pz: Array<f64>,
    pub dx: Array<f64>,
    pub dy: Array<f64>,
    pub dz: Array<f64>,
    pub weight: Array<f64>,
    depth: Array<u32>,
    /// Vacancies of the atom relaxing now. Here because a conditional
    /// `Array::new` does not compile for every driver.
    vacancies: Array<u32>,
}

#[cube]
pub(super) fn no_secondaries() -> Secondaries {
    // PHOTON_CASCADE_STACK_CAP.
    Secondaries {
        len: RuntimeCell::<u32>::new(0u32),
        energy: Array::<f64>::new(16usize),
        px: Array::<f64>::new(16usize),
        py: Array::<f64>::new(16usize),
        pz: Array::<f64>::new(16usize),
        dx: Array::<f64>::new(16usize),
        dy: Array::<f64>::new(16usize),
        dz: Array::<f64>::new(16usize),
        weight: Array::<f64>::new(16usize),
        depth: Array::<u32>::new(16usize),
        vacancies: Array::<u32>::new(MAX_VACANCIES as usize),
    }
}

/// Take up the last of the secondaries, of which there is one, and give its
/// generation. It draws from the stream of the photon that made it, within the
/// same step budget.
#[cube]
pub(super) fn next_secondary(stack: &Secondaries, walk: &Walk) -> u32 {
    let n = stack.len.read() - 1u32;
    stack.len.store(n);
    let e = n as usize;
    walk.energy.store(stack.energy[e]);
    walk.px.store(stack.px[e]);
    walk.py.store(stack.py[e]);
    walk.pz.store(stack.pz[e]);
    turn(walk, stack.dx[e], stack.dy[e], stack.dz[e]);
    walk.weight.store(stack.weight[e]);
    walk.on_surface.store(u32::MAX);
    walk.alive.store(1u32);
    stack.depth[e]
}

/// Collide in the material `mat_idx`, whose cross sections at the grid point
/// `at` are `xs`, and give the energy left there times the weight: what the
/// photon came in with, less what goes on with it and with the secondaries made
/// here. One that found the stack full is left there too.
///
/// The element struck is picked by its share of the total and then the
/// interaction, as on the CPU (`Material::sample_element`,
/// `handle_photon_collision`).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn collide(
    walk: &Walk,
    stack: &mut Secondaries,
    depth: u32,
    mat_idx: u32,
    at: &GridPoint,
    xs: &StepXs,
    materials: &PhotonMaterials,
    rayleigh: &Rayleigh,
    iff: &IncoherentFormFactors,
    dop: &DopplerProfiles,
    ar: &AtomicRelaxation,
    ttb: &ThickTarget,
    pair: &PairProduction,
    run_params: &[f64],
) -> f64 {
    let first = materials.elem_meta[(mat_idx * 2u32) as usize];
    let n_elements = materials.elem_meta[(mat_idx * 2u32 + 1u32) as usize];
    let mut element = first;
    // A material of one element draws nothing for it.
    if n_elements > 1u32 {
        let chosen = select_photon_element(
            walk.rng.read(),
            first,
            n_elements,
            at.n_grid,
            at.idx_lo,
            at.idx_hi,
            at.frac,
            &materials.elem_total,
        );
        walk.rng.store(chosen.state);
        element = first + chosen.local;
    }
    let interaction = select_photon_reaction(
        draw(&walk.rng) * xs.total,
        xs.coherent,
        xs.incoherent,
        xs.photoelectric,
    );

    let photon = Incoming {
        energy: walk.energy.read(),
        px: walk.px.read(),
        py: walk.py.read(),
        pz: walk.pz.read(),
        dx: walk.dx.read(),
        dy: walk.dy.read(),
        dz: walk.dz.read(),
        weight: walk.weight.read(),
        depth,
        mat_idx,
        element,
        cutoff: run_params[PHOTON_PARAM_CUTOFF],
        rng: RuntimeCell::<u64>::new(walk.rng.read()),
    };
    let n_before = stack.len.read();
    if interaction == 2u32 {
        photoelectric(&photon, ar, ttb, run_params, at, stack);
        walk.alive.store(0u32);
    } else if interaction == 3u32 {
        pair_production(&photon, pair, ttb, stack);
        walk.alive.store(0u32);
    } else if interaction == 1u32 {
        let out = compton(&photon, iff, dop, ar, ttb, run_params, stack);
        walk.energy.store(out.energy);
        turn(walk, out.dx, out.dy, out.dz);
        walk.alive.store(out.alive);
    } else {
        let out = rayleigh_scattering(&photon, rayleigh);
        turn(walk, out.dx, out.dy, out.dz);
    }
    walk.rng.store(photon.rng.read());

    let mut banked = 0.0_f64;
    let mut k = n_before;
    while k < stack.len.read() {
        banked += stack.energy[k as usize];
        k += 1u32;
    }
    let mut onward = 0.0_f64;
    if walk.alive.read() == 1u32 {
        onward = walk.energy.read();
    }
    (photon.energy - onward - banked) * photon.weight
}

/// Keep the stack for the dispatch that resumes the history: its columns one
/// after the other from `f64s` at `floats`, its depths from `u32s` at `depths`
/// and its length at `len`.
#[cube]
pub(super) fn pause_secondaries(
    stack: &Secondaries,
    paused: &mut Paused,
    len: usize,
    depths: usize,
    floats: usize,
) {
    let n = stack.len.read();
    paused.u32s[len] = n;
    let mut i = 0u32;
    while i < n {
        let e = i as usize;
        paused.f64s[floats + e] = stack.energy[e];
        paused.f64s[floats + 16 + e] = stack.dx[e];
        paused.f64s[floats + 32 + e] = stack.dy[e];
        paused.f64s[floats + 48 + e] = stack.dz[e];
        paused.f64s[floats + 64 + e] = stack.px[e];
        paused.f64s[floats + 80 + e] = stack.py[e];
        paused.f64s[floats + 96 + e] = stack.pz[e];
        paused.f64s[floats + 112 + e] = stack.weight[e];
        paused.u32s[depths + e] = stack.depth[e];
        i += 1u32;
    }
}

/// Undo [`pause_secondaries()`].
#[cube]
pub(super) fn resume_secondaries(
    stack: &mut Secondaries,
    paused: &Paused,
    len: usize,
    depths: usize,
    floats: usize,
) {
    let n = paused.u32s[len];
    stack.len.store(n);
    let mut i = 0u32;
    while i < n {
        let e = i as usize;
        stack.energy[e] = paused.f64s[floats + e];
        stack.dx[e] = paused.f64s[floats + 16 + e];
        stack.dy[e] = paused.f64s[floats + 32 + e];
        stack.dz[e] = paused.f64s[floats + 48 + e];
        stack.px[e] = paused.f64s[floats + 64 + e];
        stack.py[e] = paused.f64s[floats + 80 + e];
        stack.pz[e] = paused.f64s[floats + 96 + e];
        stack.weight[e] = paused.f64s[floats + 112 + e];
        stack.depth[e] = paused.u32s[depths + e];
        i += 1u32;
    }
}

/// Stack a secondary of `energy` made at the collision, if there is room.
#[cube]
fn emit(stack: &mut Secondaries, photon: &Incoming, energy: f64, direction: &RotatedDir) {
    let n = stack.len.read();
    if n < PHOTON_CASCADE_STACK_CAP {
        let e = n as usize;
        stack.energy[e] = energy;
        stack.dx[e] = direction.x;
        stack.dy[e] = direction.y;
        stack.dz[e] = direction.z;
        stack.px[e] = photon.px;
        stack.py[e] = photon.py;
        stack.pz[e] = photon.pz;
        stack.depth[e] = photon.depth + 1u32;
        stack.weight[e] = photon.weight;
        stack.len.store(n + 1u32);
    }
}

/// An isotropic direction.
#[cube]
fn isotropic(photon: &Incoming) -> RotatedDir {
    let mu = 2.0 * draw(&photon.rng) - 1.0;
    let phi = draw(&photon.rng) * std::f64::consts::TAU;
    let sin_theta = (1.0 - mu * mu).max(0.0).sqrt();
    RotatedDir {
        x: sin_theta * cos_f64(phi),
        y: sin_theta * sin_f64(phi),
        z: mu,
    }
}

/// The direction `mu` and the azimuth `phi` away from the photon's.
#[cube]
fn deflected(photon: &Incoming, mu: f64, phi: f64) -> RotatedDir {
    rotate_mu_phi(
        photon.dx,
        photon.dy,
        photon.dz,
        mu,
        cos_f64(phi),
        sin_f64(phi),
    )
}

/// Whether an electron or positron of `kinetic` energy makes bremsstrahlung
/// here that is followed.
#[cube]
fn radiates(photon: &Incoming, ttb: &ThickTarget, kinetic: f64) -> bool {
    kinetic > photon.cutoff
        && ttb.has_data[photon.mat_idx as usize] == 1u32
        && ttb.e_grid_log.len() >= 2
        && photon.depth < MAX_DEPTH
}

/// Stack the thick-target bremsstrahlung of an electron or positron that
/// [`radiates()`], by its own `yields`, `pdf` and `cdf` of `ttb`. The photons
/// take its direction. Mirrors the CPU's `thick_target_bremsstrahlung`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn bremsstrahlung(
    photon: &Incoming,
    ttb: &ThickTarget,
    yields: &[f64],
    pdf: &[f64],
    cdf: &[f64],
    electron_ke: f64,
    direction: &RotatedDir,
    stack: &mut Secondaries,
) {
    let n_e = ttb.e_grid_log.len() as u32;
    let log_ke = ln_f64(electron_ke);
    // Binary search for largest j with
    // ttb.e_grid_log[j] <= log_ke (matches the
    // CPU's `lower_bound_index`).
    let mut j_lo = 0u32;
    let mut j_hi = n_e;
    let mut j_iter = 0u32;
    while j_iter < 16u32 && j_lo + 1u32 < j_hi {
        let j_mid = (j_lo + j_hi) / 2u32;
        if ttb.e_grid_log[j_mid as usize] <= log_ke {
            j_lo = j_mid;
        } else {
            j_hi = j_mid;
        }
        j_iter += 1u32;
    }
    let mut j_idx = j_lo;
    if j_idx >= n_e - 1u32 {
        j_idx = n_e - 2u32;
    }

    let e_l_log = ttb.e_grid_log[j_idx as usize];
    let e_r_log = ttb.e_grid_log[(j_idx + 1u32) as usize];
    let denom_e = e_r_log - e_l_log;
    let mut f_int = 0.0_f64;
    if denom_e > 1e-30 {
        f_int = (log_ke - e_l_log) / denom_e;
    }
    let yield_off = photon.mat_idx * n_e;
    let y_l = yields[(yield_off + j_idx) as usize];
    let y_r = yields[(yield_off + j_idx + 1u32) as usize];
    // y in log space; exponentiate after interp.
    let y = exp_f64(y_l + (y_r - y_l) * f_int);

    // Sample N = floor(y) + Bernoulli(frac).
    let xi_n = draw(&photon.rng);
    let n_int = y as u32;
    let frac_y = y - (n_int as f64);
    let mut n_photons = n_int;
    if xi_n < frac_y {
        n_photons += 1u32;
    }

    // Choose CDF row (j or j+1) -- matches the
    // CPU sampler's branch where it picks j+1
    // with probability f_int (and always j+1
    // when j == 0).
    let xi_ie = draw(&photon.rng);

    let slab_off = photon.mat_idx * n_e * n_e;
    let upper = xi_ie <= f_int || j_idx == 0u32;
    let i_e = if upper { j_idx + 1u32 } else { j_idx };
    let row = slab_off + i_e * n_e;
    let c_max = if upper {
        let p_l = pdf[(row + (i_e - 1u32)) as usize];
        let p_r = pdf[(row + i_e) as usize];
        let c_l = cdf[(row + (i_e - 1u32)) as usize];
        let a_int = ln_f64(p_r / p_l) / denom_e + 1.0;
        let exp_term = exp_f64(a_int * (log_ke - e_l_log)) - 1.0;
        c_l + exp_f64(e_l_log) * p_l / a_int * exp_term
    } else {
        cdf[(row + i_e) as usize]
    };

    // Sample n_photons photon energies via
    // inverse CDF, push to per-thread stack.
    let mut e_lost = electron_ke * 0.0_f64;
    let mut k_photon = 0u32;
    // Not read in the loop's condition, where cubecl compiles it to an invalid
    // shader.
    let mut room = stack.len.read() < PHOTON_CASCADE_STACK_CAP;
    while k_photon < n_photons && room && i_e >= 2u32 {
        let c = draw(&photon.rng) * c_max;

        // Binary search row [0..i_e] for the
        // largest i_w with cdf[i_w] <= c.
        let mut iw_lo = 0u32;
        let mut iw_hi = i_e;
        let mut iw_iter = 0u32;
        while iw_iter < 16u32 && iw_lo + 1u32 < iw_hi {
            let iw_mid = (iw_lo + iw_hi) / 2u32;
            if cdf[(row + iw_mid) as usize] <= c {
                iw_lo = iw_mid;
            } else {
                iw_hi = iw_mid;
            }
            iw_iter += 1u32;
        }
        // No clamp on i_w. CPU's
        // `lower_bound_index(cdf[..i_e], c)` returns
        // i_w in [0, i_e-1]. When `i_w == i_e - 1`
        // (the partial last-bin case where the
        // photon energy lands between grid[i_e-1]
        // and log_ke), the inverse-CDF formula
        // pairs the real PDF at i_e-1 with the
        // sentinel `pdf[i_e][i_e] = exp(-500)` --
        // matches the c_max calculation above
        // (very-negative `a` gives a steep
        // exponential decay sample). Forcing
        // i_w down to i_e-2 broke that branch
        // and produced wildly inflated TTB
        // contributions for the partial bin.
        let i_w = iw_lo;

        let w_l_log = ttb.e_grid_log[i_w as usize];
        let w_r_log = ttb.e_grid_log[(i_w + 1u32) as usize];
        let p_l_w = pdf[(row + i_w) as usize];
        let p_r_w = pdf[(row + i_w + 1u32) as usize];
        let c_l_w = cdf[(row + i_w) as usize];
        let mut w = ttb_photon_energy(c, w_l_log, w_r_log, p_l_w, p_r_w, c_l_w);

        if w > photon.cutoff {
            if e_lost + w > electron_ke {
                w = electron_ke - e_lost;
            }
            if w > photon.cutoff {
                emit(stack, photon, w, direction);
                e_lost += w;
            }
        }
        room = stack.len.read() < PHOTON_CASCADE_STACK_CAP;
        k_photon += 1u32;
    }
}

/// Fill the vacancy in `shell` of the element struck and those this opens,
/// stacking the fluorescence. Mirrors the CPU's `atomic_relaxation`, and follows
/// only what transport can see: a vacancy bound below the cutoff is dropped with
/// all it would lead to, and a transition below it opens its vacancies but emits
/// nothing. The Auger electrons radiate.
#[cube]
fn relax(
    photon: &Incoming,
    ar: &AtomicRelaxation,
    ttb: &ThickTarget,
    run_params: &[f64],
    shell: u32,
    stack: &mut Secondaries,
) {
    let n_shells = ar.n_shells[photon.element as usize];
    let shell_stride = run_params[PHOTON_PARAM_AR_SHELL_STRIDE] as u32;
    let trans_stride = run_params[PHOTON_PARAM_AR_TRANS_STRIDE] as u32;
    stack.vacancies[0] = shell;
    let mut n_vacancies = 1u32;
    // Bounded for the shader compiler; no atom has so many transitions.
    let mut hops = 0u32;
    while n_vacancies > 0u32 && hops < 64u32 {
        hops += 1u32;
        n_vacancies -= 1u32;
        let vacancy = stack.vacancies[n_vacancies as usize];
        if vacancy < n_shells {
            let row = photon.element * shell_stride + vacancy;
            let n_transitions = ar.n_trans[row as usize];
            let binding = ar.binding_energy[row as usize];
            let mut emits = false;
            let mut auger = false;
            let mut emitted = 0.0_f64;
            if binding >= photon.cutoff {
                if n_transitions > 0u32 {
                    let transition = sample_relax_transition(
                        photon.rng.read(),
                        row * trans_stride,
                        n_transitions,
                        &ar.trans_cum_prob,
                        &ar.trans_primary,
                        &ar.trans_secondary,
                        &ar.trans_energy,
                    );
                    photon.rng.store(transition.state);
                    // The electron that filled it leaves a vacancy, and so does
                    // an Auger electron.
                    if transition.primary < n_shells && n_vacancies < MAX_VACANCIES {
                        stack.vacancies[n_vacancies as usize] = transition.primary;
                        n_vacancies += 1u32;
                    }
                    if transition.secondary != NO_SHELL {
                        auger = true;
                        if transition.secondary < n_shells && n_vacancies < MAX_VACANCIES {
                            stack.vacancies[n_vacancies as usize] = transition.secondary;
                            n_vacancies += 1u32;
                        }
                    }
                    emits = transition.energy >= photon.cutoff;
                    emitted = transition.energy;
                } else {
                    // Without transition data, a photon of the binding energy.
                    emits = true;
                    emitted = binding;
                }
            }
            if emits {
                let direction = isotropic(photon);
                if auger {
                    if radiates(photon, ttb, emitted) {
                        bremsstrahlung(
                            photon,
                            ttb,
                            &ttb.electron_yield,
                            &ttb.electron_pdf,
                            &ttb.electron_cdf,
                            emitted,
                            &direction,
                            stack,
                        );
                    }
                } else if emitted > photon.cutoff {
                    emit(stack, photon, emitted, &direction);
                }
            }
        }
    }
}

/// Photoelectric absorption (CPU: `photon_photoelectric`): one shell loses an
/// electron, which radiates, and the atom relaxes. `idx_lo`, `idx_hi` and `frac`
/// are the photon's place on the energy grid of `n_grid` points.
#[cube]
#[allow(clippy::too_many_arguments)]
fn photoelectric(
    photon: &Incoming,
    ar: &AtomicRelaxation,
    ttb: &ThickTarget,
    run_params: &[f64],
    at: &GridPoint,
    stack: &mut Secondaries,
) {
    let n_shells = ar.n_shells[photon.element as usize];
    let shell_stride = run_params[PHOTON_PARAM_AR_SHELL_STRIDE] as u32;
    // Without shells nothing is bound, as on the CPU: the electron takes all of
    // the photon's energy.
    let mut binding = 0.0_f64;
    if ar.has_data[photon.element as usize] == 1u32 && n_shells > 0u32 {
        let sampled = sample_pe_subshell(
            photon.rng.read(),
            n_shells,
            photon.element * at.n_grid,
            at.idx_lo,
            at.idx_hi,
            at.frac,
            shell_stride,
            &ar.pe_subshell_xs_log,
        );
        photon.rng.store(sampled.state);
        binding = ar.binding_energy[(photon.element * shell_stride + sampled.shell) as usize];
        relax(photon, ar, ttb, run_params, sampled.shell, stack);
    }

    let kinetic = (photon.energy - binding).max(0.0);
    if radiates(photon, ttb, kinetic) {
        let electron =
            sample_sauter_direction(photon.rng.read(), kinetic, photon.dx, photon.dy, photon.dz);
        photon.rng.store(electron.state);
        let direction = RotatedDir {
            x: electron.dx,
            y: electron.dy,
            z: electron.dz,
        };
        bremsstrahlung(
            photon,
            ttb,
            &ttb.electron_yield,
            &ttb.electron_pdf,
            &ttb.electron_cdf,
            kinetic,
            &direction,
            stack,
        );
    }
}

/// The screening functions of pair production at `b`, less what does not depend
/// on it.
#[derive(CubeType)]
struct Screening {
    phi1: f64,
    phi2: f64,
}

#[cube]
fn screening(b: f64, offset: f64) -> Screening {
    // atan(1 / b), 1 / b being at most 0.67: its Taylor series, whose error at 1
    // would be 1e-6.
    let x = 1.0 / b;
    let x2 = x * x;
    let h11 = 1.0_f64 / 23.0_f64;
    let h10 = -1.0_f64 / 21.0_f64 + x2 * h11;
    let h9 = 1.0_f64 / 19.0_f64 + x2 * h10;
    let h8 = -1.0_f64 / 17.0_f64 + x2 * h9;
    let h7 = 1.0_f64 / 15.0_f64 + x2 * h8;
    let h6 = -1.0_f64 / 13.0_f64 + x2 * h7;
    let h5 = 1.0_f64 / 11.0_f64 + x2 * h6;
    let h4 = -1.0_f64 / 9.0_f64 + x2 * h5;
    let h3 = 1.0_f64 / 7.0_f64 + x2 * h4;
    let h2 = -1.0_f64 / 5.0_f64 + x2 * h3;
    let h1 = 1.0_f64 / 3.0_f64 + x2 * h2;
    let atan = x * (1.0_f64 - x2 * h1);
    let b2 = b * b;
    let t1 = 2.0_f64 * ln_f64(1.0_f64 + b2);
    let t2 = b * atan;
    let t3 = b2 * (4.0_f64 - 4.0_f64 * t2 - 3.0_f64 * ln_f64(1.0_f64 + 1.0_f64 / b2));
    Screening {
        phi1: 7.0_f64 / 3.0_f64 - t1 - 6.0_f64 * t2 - t3 + offset,
        phi2: 11.0_f64 / 6.0_f64 - t1 - 3.0_f64 * t2 + 0.5_f64 * t3 + offset,
    }
}

/// The electron's share of the energy of a pair made by a photon of `alpha`
/// electron masses, by PENELOPE-2011's rejection (CPU:
/// `PhotonInteraction::pair_production`). After 32 rejections it is one half.
#[cube]
fn pair_electron_share(photon: &Incoming, pair: &PairProduction, alpha_pp: f64) -> f64 {
    let r_z = pair.r_z[photon.element as usize];
    let c_coul = pair.c[photon.element as usize];
    let a_born = pair.a[photon.element as usize];
    // The low-energy correction.
    let q_lo = (2.0_f64 / alpha_pp).sqrt();
    let q2 = q_lo * q_lo;
    let q3 = q2 * q_lo;
    let q4 = q2 * q2;
    let a2 = a_born * a_born;
    let f_corr = q_lo * (-0.1774_f64 - 12.10_f64 * a_born + 11.18_f64 * a2)
        + q2 * (8.523_f64 + 73.26_f64 * a_born - 44.41_f64 * a2)
        + q3 * (-13.52_f64 - 121.1_f64 * a_born + 96.41_f64 * a2)
        + q4 * (8.946_f64 + 62.05_f64 * a_born - 63.41_f64 * a2);

    let offset = 4.0_f64 * ln_f64(r_z) - 4.0_f64 * c_coul + f_corr;
    let most = screening(2.0_f64 * r_z / alpha_pp, offset);

    let inv_alpha = 1.0_f64 / alpha_pp;
    let half_width = 0.5_f64 - inv_alpha;
    let u1 = 2.0_f64 / 3.0_f64 * half_width * half_width * most.phi1;
    let u2 = most.phi2;
    let mix = u1 / (u1 + u2);

    let mut share = 0.5_f64;
    let mut accepted = false;
    let mut tries = 0u32;
    while tries < 32u32 && !accepted {
        tries += 1u32;
        let xi = draw(&photon.rng);
        let first = draw(&photon.rng) < mix;
        let mut trial = inv_alpha + half_width * 2.0 * xi;
        if first {
            // One half, plus or minus half_width cbrt(|2 xi - 1|).
            let above = xi >= 0.5;
            let arg = if above {
                2.0 * xi - 1.0
            } else {
                1.0 - 2.0 * xi
            };
            let mut away = 0.0_f64;
            if arg > 0.0 {
                away = half_width * exp_f64(ln_f64(arg) / 3.0);
            }
            trial = if above { 0.5 + away } else { 0.5 - away };
        }
        let product = trial * (1.0 - trial);
        if product > 0.0 {
            let here = screening(r_z / (2.0 * alpha_pp * product), offset);
            let odds = if first {
                here.phi1 / most.phi1
            } else {
                here.phi2 / most.phi2
            };
            if draw(&photon.rng) <= odds {
                share = trial;
                accepted = true;
            }
        }
    }
    share
}

/// The cosine an electron or positron of a pair leaves at, of its `kinetic`
/// energy.
#[cube]
fn pair_lepton_mu(photon: &Incoming, kinetic: f64) -> f64 {
    let beta = (kinetic * (kinetic + 2.0 * MASS_ELECTRON_EV)).sqrt() / (kinetic + MASS_ELECTRON_EV);
    let d = pcg_next(photon.rng.read());
    photon.rng.store(d.state);
    let xi = 2.0 * (d.rand as f64 * (1.0 / 4_294_967_295.0)) - 1.0;
    (xi + beta) / (xi * beta + 1.0)
}

/// Pair production: the electron and positron radiate, and the positron, at
/// rest by then, annihilates into two photons back to back.
#[cube]
fn pair_production(
    photon: &Incoming,
    pair: &PairProduction,
    ttb: &ThickTarget,
    stack: &mut Secondaries,
) {
    let alpha = photon.energy / MASS_ELECTRON_EV;
    if pair.has_data[photon.element as usize] == 1u32 && alpha > 2.0 {
        let share = pair_electron_share(photon, pair, alpha);
        let electron = (alpha * share - 1.0).max(0.0) * MASS_ELECTRON_EV;
        let positron = (alpha * (1.0 - share) - 1.0).max(0.0) * MASS_ELECTRON_EV;
        let electron_mu = pair_lepton_mu(photon, electron);
        let positron_mu = pair_lepton_mu(photon, positron);

        let phi = draw(&photon.rng) * std::f64::consts::TAU;
        if radiates(photon, ttb, electron) {
            let direction = deflected(photon, electron_mu, phi);
            bremsstrahlung(
                photon,
                ttb,
                &ttb.electron_yield,
                &ttb.electron_pdf,
                &ttb.electron_cdf,
                electron,
                &direction,
                stack,
            );
        }
        let phi = draw(&photon.rng) * std::f64::consts::TAU;
        if radiates(photon, ttb, positron) {
            let direction = deflected(photon, positron_mu, phi);
            bremsstrahlung(
                photon,
                ttb,
                &ttb.positron_yield,
                &ttb.positron_pdf,
                &ttb.positron_cdf,
                positron,
                &direction,
                stack,
            );
        }
    }
    let direction = isotropic(photon);
    emit(stack, photon, MASS_ELECTRON_EV, &direction);
    let opposite = RotatedDir {
        x: -direction.x,
        y: -direction.y,
        z: -direction.z,
    };
    emit(stack, photon, MASS_ELECTRON_EV, &opposite);
}

/// Compton scattering (CPU: `photon_incoherent`): Klein-Nishina by Kahn's
/// method, the bound electrons' form factor and Doppler broadening. The recoil
/// electron radiates and the shell it left relaxes.
#[cube]
#[allow(clippy::too_many_arguments, clippy::manual_clamp)]
fn compton(
    photon: &Incoming,
    iff: &IncoherentFormFactors,
    dop: &DopplerProfiles,
    ar: &AtomicRelaxation,
    ttb: &ThickTarget,
    run_params: &[f64],
    stack: &mut Secondaries,
) -> Scattered {
    let alpha = photon.energy / MASS_ELECTRON_EV;
    // The form factor there and at the most momentum a scatter can transfer.
    let n_points = iff.n_points[photon.element as usize];
    let points = photon.element * IFF_MAX_POINTS;
    let has_iff = iff.has_data[photon.element as usize] == 1u32 && n_points >= 2u32;
    let mut s_max = 0.0_f64;
    if has_iff {
        let x_max = MASS_ELECTRON_EV / PLANCK_C_EVA * alpha;
        s_max = incoherent_s_at(x_max, points, n_points, &iff.x, &iff.s);
    }

    let mut alpha_out = alpha;
    let mut mu = 1.0_f64;
    let mut accepted = false;
    let mut tries = 0u32;
    while tries < 32u32 && !accepted {
        tries += 1u32;
        let proposal = compton_kahn_propose(photon.rng.read(), alpha);
        photon.rng.store(proposal.state);
        if proposal.accepted == 1u32 {
            alpha_out = proposal.alpha_out;
            mu = proposal.mu;
            accepted = true;
            if has_iff && s_max > 0.0 {
                let x =
                    MASS_ELECTRON_EV / PLANCK_C_EVA * alpha * (0.5 * (1.0 - mu).max(0.0)).sqrt();
                let s = incoherent_s_at(x, points, n_points, &iff.x, &iff.s);
                accepted = draw(&photon.rng) < s / s_max;
            }
        }
    }

    let mut energy = photon.energy;
    let mut dx = photon.dx;
    let mut dy = photon.dy;
    let mut dz = photon.dz;
    let mut alive = 0u32;
    if accepted {
        alive = 1u32;
        mu = mu.max(-1.0).min(1.0);
        // The electron goes the other way in the plane of the scatter.
        let phi = draw(&photon.rng) * std::f64::consts::TAU;
        let scattered = deflected(photon, mu, phi + std::f64::consts::PI);
        dx = scattered.x;
        dy = scattered.y;
        dz = scattered.z;
        let momentum = (alpha * alpha + alpha_out * alpha_out - 2.0 * alpha * alpha_out * mu)
            .max(0.0)
            .sqrt();
        let mut electron_mu = 1.0_f64;
        if momentum > 1e-30 {
            electron_mu = ((alpha - alpha_out * mu) / momentum).max(-1.0).min(1.0);
        }

        let e_out_kn = alpha_out * MASS_ELECTRON_EV;
        let ds = compton_doppler_sample(
            photon.rng.read(),
            photon.energy,
            mu,
            e_out_kn,
            photon.element,
            &dop.n_shells,
            &dop.has_data,
            &dop.pz_grid,
            &dop.electron_pdf,
            &dop.binding_energy,
            &dop.profile_pdf,
            &dop.profile_cdf,
            &dop.tail_slope,
            &dop.negative_mass,
        );
        photon.rng.store(ds.state);
        energy = ds.e_out;

        if ds.shell < DOP_MAX_SHELLS && ar.has_data[photon.element as usize] == 1u32 {
            // The (n, l) shell ionized is one or two (n, l, j) subshells.
            let shell = photon.element * DOP_MAX_SHELLS + ds.shell;
            let n_subshells = dop.subshell_cnt[shell as usize];
            if n_subshells > 0u32 {
                let mut slot = 0u32;
                if n_subshells >= 2u32 && draw(&photon.rng) >= dop.subshell_w0[shell as usize] {
                    slot = 1u32;
                }
                let subshell = dop.subshell_idx[(shell * DOP_MAX_RELAX + slot) as usize];
                relax(photon, ar, ttb, run_params, subshell, stack);
            }
        }

        let recoil = photon.energy - energy;
        if radiates(photon, ttb, recoil) {
            let direction = deflected(photon, electron_mu, phi);
            bremsstrahlung(
                photon,
                ttb,
                &ttb.electron_yield,
                &ttb.electron_pdf,
                &ttb.electron_cdf,
                recoil,
                &direction,
                stack,
            );
        }
    }
    Scattered {
        energy,
        dx,
        dy,
        dz,
        alive,
    }
}

/// Rayleigh scattering (CPU: `rayleigh_scatter`). A photon for which 32 tries
/// find no angle goes straight on.
#[cube]
fn rayleigh_scattering(photon: &Incoming, rayleigh: &Rayleigh) -> Scattered {
    let n_points = rayleigh.n_points[photon.element as usize];
    let stride = 64u32;
    let mut accepted = false;
    let mut mu = 1.0_f64;
    let mut tries = 0u32;
    while tries < 32u32 && !accepted && n_points >= 2u32 {
        tries += 1u32;
        let proposal = rayleigh_propose(
            photon.rng.read(),
            photon.energy,
            photon.element * stride,
            n_points,
            stride,
            &rayleigh.x2,
            &rayleigh.cdf,
        );
        photon.rng.store(proposal.state);
        if proposal.accepted == 1u32 {
            mu = proposal.mu;
            accepted = true;
        }
    }
    let mut dx = photon.dx;
    let mut dy = photon.dy;
    let mut dz = photon.dz;
    if accepted {
        let phi = draw(&photon.rng) * std::f64::consts::TAU;
        let scattered = deflected(photon, mu, phi);
        dx = scattered.x;
        dy = scattered.y;
        dz = scattered.z;
    }
    Scattered {
        energy: photon.energy,
        dx,
        dy,
        dz,
        alive: 1u32,
    }
}
