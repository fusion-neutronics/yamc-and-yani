//! What a neutron collision adds to the device bank: fission neutrons, the
//! photons of its reactions and the decay photons of what it activates.

use cubecl::prelude::*;

use super::cross_sections::{GridPoint, StepXs};
use super::tables::*;
use super::MAX_PHOTONS_PER_COLLISION;
use crate::common::particle_bank::PTYPE_PHOTON;
use crate::common::polyfills::{cos_f64, sin_f64};
use crate::photon::production_kinematics::sample_photon_kinematics;
use crate::photon::production_select::{
    band_channel_factor, photon_product_total, sample_photon_count, sample_photon_product,
};
use crate::photon::sampling::rotate_mu_phi::RotatedDir;

/// The unit direction `mu` and an azimuth away from `(dx, dy, dz)`.
#[cube]
pub(super) fn deflect(
    dx: f64,
    dy: f64,
    dz: f64,
    mu: f64,
    cos_phi: f64,
    sin_phi: f64,
) -> RotatedDir {
    let sin_theta_sq = 1.0 - mu * mu;
    let mut sin_theta = 0.0;
    if sin_theta_sq > 0.0 {
        sin_theta = sin_theta_sq.sqrt();
    }
    // About the z axis, unless the direction is off it.
    let mut x = sin_theta * cos_phi;
    let mut y = sin_theta * sin_phi;
    let mut z = mu;
    if dz < 0.0 {
        y = -y;
        z = -mu;
    }
    let off_axis_sq = 1.0 - dz * dz;
    if off_axis_sq > 1e-14 {
        let off_axis = off_axis_sq.sqrt();
        x = mu * dx + sin_theta * (dx * dz * cos_phi - dy * sin_phi) / off_axis;
        y = mu * dy + sin_theta * (dy * dz * cos_phi + dx * sin_phi) / off_axis;
        z = mu * dz - sin_theta * off_axis * cos_phi;
    }
    RotatedDir { x, y, z }
}

/// Append a particle to the bank, or count it as overflow when the bank is
/// full, which fails the run. `source_idx` is the source neutron it descends
/// from.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn bank_particle(
    bank: &mut Bank,
    kind: u32,
    energy: f64,
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    weight: f64,
    cell: u32,
    seed: u32,
    generation: u32,
    source_idx: u32,
) {
    let capacity = (bank.f64s.len() / 8) as u64;
    let slot = bank.count[0].fetch_add(1u64);
    if slot < capacity {
        let f = (slot * 8u64) as usize;
        bank.f64s[f] = energy;
        bank.f64s[f + 1] = px;
        bank.f64s[f + 2] = py;
        bank.f64s[f + 3] = pz;
        bank.f64s[f + 4] = dx;
        bank.f64s[f + 5] = dy;
        bank.f64s[f + 6] = dz;
        bank.f64s[f + 7] = weight;
        let u = (slot * 4u64) as usize;
        bank.u32s[u] = kind;
        bank.u32s[u + 1] = cell;
        bank.u32s[u + 2] = seed;
        bank.u32s[u + 3] = generation;
        bank.source_idx[slot as usize] = source_idx;
    } else {
        bank.overflow[0].fetch_add(1u64);
    }
}

/// Bank the photons a collision emits at once. It is scored before the
/// neutron's own reaction is sampled, on its state coming in, and draws from a
/// stream forked off the neutron's `state`, which it leaves alone: a coupled
/// run's neutrons are those of a neutron-only one.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn bank_prompt_photons(
    coupled: &PhotonProduction,
    photon_angle: &AngleTables,
    photon_eout: &PhotonSpectra,
    urr: &ProbabilityTables,
    nuclides: &Nuclides,
    at: &GridPoint,
    xs: &StepXs,
    urr_base: f64,
    energy: f64,
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    weight: f64,
    cell: u32,
    state: u64,
    source_idx: u32,
    bank: &mut Bank,
) {
    // Fork a child PCG state. Mixing in a constant before the
    // PCG step decorrelates the photon stream from the neutron
    // stream that continues with `state` untouched.
    let fork = crate::common::pcg32::pcg_next(state ^ 0x9E37_79B9_7F4A_7C15u64);
    let mut photon_state = fork.state;

    // Per-material photon-table bases / counts.
    let pp_base = coupled.total_base[at.mat_idx as usize];
    let prod_base = coupled.product_base[at.mat_idx as usize];
    let n_product = coupled.n_products[at.mat_idx as usize];

    // Photon COUNT: y_t = coupled.total(E) / xs.total, split into
    // floor + Bernoulli (one child draw). `coupled.total` is
    // linearly interpolated in the collision bracket
    // `[at.idx_lo, at.idx_hi]` (factor `at.frac`) so the numerator
    // tracks the exact collision energy, matching the CPU
    // `lookup_photon_prod(i_grid, f)` against the interpolated
    // `xs.total` -- the same pattern the decay block (8c) uses.
    let pp_lo = coupled.total[(pp_base + at.idx_lo) as usize];
    let pp_hi = coupled.total[(pp_base + at.idx_hi) as usize];
    let pp_g = pp_lo + (pp_hi - pp_lo) * at.frac;

    // Inside a probability-table band (`xs.urr_fired`) each
    // product's weight takes its nuclide's band factor for its
    // channel (capture products the capture factor, and so
    // on), as the CPU `sample_secondary_photons` does through
    // `CollisionChannels::factor`, and the count's production
    // is the factored total over the band-sampled `xs.total`.
    // Off a band the count draws from the smooth `pp_g` first
    // and the product total is only walked when a photon is
    // emitted, exactly as before. One walk call site either
    // way, so the walk is inlined once.
    let mut band = 0u32;
    if xs.urr_fired {
        band = 1u32;
    }
    let mut n_photons = 0u32;
    if band == 0u32 {
        n_photons = sample_photon_count(pp_g, xs.total, photon_state);
    }
    let mut sel_total = pp_g;
    let mut sel_last = prod_base;
    if band == 1u32 || n_photons > 0u32 {
        let pt = photon_product_total(
            &coupled.rxn_xs,
            &coupled.rxn_idx,
            &coupled.yield_grid,
            &coupled.channel_key,
            prod_base,
            n_product,
            at.n_grid,
            at.idx_lo,
            at.idx_hi,
            at.frac,
            &urr.meta,
            &urr.ae_offset,
            &urr.cdf_offset,
            &urr.energy_grid,
            &urr.cdf,
            &urr.xs,
            &urr.atom_density,
            &nuclides.partial_xs,
            band,
            at.nuc_off,
            at.fine_nuc_base,
            at.fine_n,
            at.idx_lo_f,
            at.idx_hi_f,
            at.frac_f,
            energy,
            urr_base,
        );
        sel_total = pt.total;
        sel_last = pt.last_pos;
        if band == 1u32 {
            n_photons = sample_photon_count(pt.total, xs.total, photon_state);
        }
    }
    // `sample_photon_count` consumes one draw; advance the
    // child state by re-running the same draw so the per-photon
    // loop below starts from the post-count state.
    let d_cnt = crate::common::pcg32::draw_uniform(photon_state);
    photon_state = d_cnt.state;

    // Per-photon loop, bounded by the comptime cap. `emitted`
    // counts how many we have banked so the loop stops once the
    // sampled count is reached (cubecl-friendly: full-range
    // loop guarded by a predicate, no early break).
    let mut emitted = 0u32;
    let mut pk = 0u32;
    while pk < MAX_PHOTONS_PER_COLLISION {
        if emitted < n_photons {
            // Select the (reaction, product) pair (one child
            // draw); the returned index is GLOBAL. The per-
            // product weights are interpolated in the collision
            // bracket `[at.idx_lo, at.idx_hi]` (factor `at.frac`) so the
            // selection matches the CPU `sample_photon_product`,
            // which uses `photon_rxn_xs_interp` /
            // `product_yield.evaluate` at the exact energy.
            let product_idx = sample_photon_product(
                &coupled.rxn_xs,
                &coupled.rxn_idx,
                &coupled.yield_grid,
                &coupled.channel_key,
                prod_base,
                n_product,
                at.n_grid,
                at.idx_lo,
                at.idx_hi,
                at.frac,
                &urr.meta,
                &urr.ae_offset,
                &urr.cdf_offset,
                &urr.energy_grid,
                &urr.cdf,
                &urr.xs,
                &urr.atom_density,
                &nuclides.partial_xs,
                band,
                at.nuc_off,
                at.fine_nuc_base,
                at.fine_n,
                at.idx_lo_f,
                at.idx_hi_f,
                at.frac_f,
                energy,
                urr_base,
                sel_total,
                sel_last,
                photon_state,
            );
            let d_sel = crate::common::pcg32::draw_uniform(photon_state);
            photon_state = d_sel.state;

            // Sample (E_out, mu) for the selected product using
            // the PRE-scatter neutron energy.
            let kin = sample_photon_kinematics(
                product_idx,
                energy,
                &coupled.eout_kind,
                &coupled.line_energy,
                &coupled.primary_flag,
                &coupled.awr,
                &coupled.dist_slot,
                &photon_angle.n_energies,
                &photon_angle.ae_offset,
                &photon_angle.mu_offset,
                &photon_angle.energy_grid,
                &photon_angle.n_mu,
                &photon_angle.mu,
                &photon_angle.cdf,
                &photon_angle.pdf,
                &photon_angle.interp,
                &photon_eout.ae_offset,
                &photon_eout.x_offset,
                &photon_eout.energy_grid,
                &photon_eout.n_x,
                &photon_eout.x,
                &photon_eout.cdf,
                &photon_eout.p,
                &photon_eout.interp,
                &photon_eout.n_discrete,
                &photon_eout.n_eout,
                &photon_eout.hist,
                photon_state,
            );
            photon_state = kin.state;

            // Azimuth: the same Marsaglia uniform-azimuth
            // sampler the neutron scatter uses (statistically
            // matches the CPU's uniform phi; the
            // comparison is statistical, not bit-exact).
            let mphi = crate::common::sampling::marsaglia_phi::marsaglia_cos_sin_phi(photon_state);
            photon_state = mphi.state;

            let dir = deflect(dx, dy, dz, kin.mu, mphi.cos_phi, mphi.sin_phi);

            // Its own transport seed, drawn whether or not it is banked, so
            // the draws do not depend on the outcome.
            let d_seed = crate::common::pcg32::pcg_next(photon_state);
            photon_state = d_seed.state;
            // A product with no outgoing distribution to sample gives none,
            // which the CPU drops too.
            if kin.e_out > 0.0 {
                bank_particle(
                    bank,
                    PTYPE_PHOTON,
                    kin.e_out,
                    px,
                    py,
                    pz,
                    dir.x,
                    dir.y,
                    dir.z,
                    weight,
                    cell,
                    d_seed.rand,
                    0u32,
                    source_idx,
                );
            }

            emitted += 1u32;
        }
        pk += 1u32;
    }
}

/// Bank the decay photon of what a collision activates (N1S): one, whose weight
/// is the yield, as the CPU's `sample_decay_photons` makes it. Its energy is of
/// one of the emitters the material's reactions lead to, its direction
/// isotropic. Its stream is forked off `state` as in [`bank_prompt_photons()`],
/// only one of which a run does.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn bank_decay_photon(
    decay: &DecayProduction,
    urr: &ProbabilityTables,
    nuclides: &Nuclides,
    at: &GridPoint,
    xs: &StepXs,
    urr_base: f64,
    energy: f64,
    px: f64,
    py: f64,
    pz: f64,
    weight: f64,
    cell: u32,
    state: u64,
    source_idx: u32,
    bank: &mut Bank,
) {
    let dfork = crate::common::pcg32::pcg_next(state ^ 0xFF51_AFD7_ED55_8CCDu64);
    let mut dstate = dfork.state;

    // Per-material decay metadata: pp_base, ch_base, ch_count.
    let dmeta_off = at.mat_idx * 3u32; // DECAY_META_COLS = 3
    let d_pp_base = decay.meta[dmeta_off as usize];
    let d_ch_base = decay.meta[(dmeta_off + 1u32) as usize];
    let d_ch_count = decay.meta[(dmeta_off + 2u32) as usize];

    // Aggregate decay photon-production xs at the collision
    // energy (linear-E interpolation on the master grid, the
    // same `at.idx_lo` / `at.frac` the macroscopic lookup used --
    // mirrors the CPU `lookup_photon_prod(i_grid, interp)`).
    let dpp_lo = decay.photon_prod[(d_pp_base + at.idx_lo) as usize];
    let dpp_hi = decay.photon_prod[(d_pp_base + at.idx_hi) as usize];
    let smooth_decay_pp = dpp_lo + (dpp_hi - dpp_lo) * at.frac;

    // Inside a probability-table band each channel takes its
    // nuclide's band factor for the channel of the reaction
    // that makes its emitter's parent, as the CPU
    // `sample_decay_photons` does, so the production is the
    // sum of the factored channels. Off a band the factor is
    // never computed and the production is the smooth one.
    let mut decay_pp = smooth_decay_pp;
    if xs.urr_fired {
        let mut factored = smooth_decay_pp * 0.0f64;
        let mut cj = 0u32;
        while cj < d_ch_count {
            let gch = d_ch_base + cj;
            let row = gch * at.n_grid;
            let cx_lo = decay.ch_xs[(row + at.idx_lo) as usize];
            let cx_hi = decay.ch_xs[(row + at.idx_hi) as usize];
            let cx = cx_lo + (cx_hi - cx_lo) * at.frac;
            if cx > 0.0 {
                factored += cx
                    * band_channel_factor(
                        &urr.meta,
                        &urr.ae_offset,
                        &urr.cdf_offset,
                        &urr.energy_grid,
                        &urr.cdf,
                        &urr.xs,
                        &urr.atom_density,
                        &nuclides.partial_xs,
                        at.nuc_off,
                        at.fine_nuc_base,
                        at.fine_n,
                        at.idx_lo_f,
                        at.idx_hi_f,
                        at.frac_f,
                        energy,
                        urr_base,
                        decay.ch_channel_key[gch as usize],
                    );
            }
            cj += 1u32;
        }
        decay_pp = factored;
    }

    if decay_pp > 0.0 && d_ch_count > 0u32 {
        let y_t = decay_pp / xs.total;
        let photon_wgt = weight * y_t;

        // Channel selection: cutoff = xi * decay_pp; walk the
        // material's channels accumulating their interpolated
        // weighted xs until the cumulative exceeds the cutoff.
        // Matches CPU `sample_decay_photons`'s channel walk.
        let dsel = crate::common::pcg32::draw_uniform(dstate);
        dstate = dsel.state;
        let cutoff = dsel.xi * decay_pp;

        let mut acc = 0.0_f64;
        // Default to the last channel (CPU's `selected_idx`
        // initialisation) so a floating-point shortfall still
        // picks a real channel.
        let mut sel = d_ch_count - 1u32;
        let mut found = false;
        let mut ci = 0u32;
        while ci < d_ch_count {
            if !found {
                let gch = d_ch_base + ci;
                let row = gch * at.n_grid;
                let cx_lo = decay.ch_xs[(row + at.idx_lo) as usize];
                let cx_hi = decay.ch_xs[(row + at.idx_hi) as usize];
                let mut cx = cx_lo + (cx_hi - cx_lo) * at.frac;
                if xs.urr_fired && cx > 0.0 {
                    cx *= band_channel_factor(
                        &urr.meta,
                        &urr.ae_offset,
                        &urr.cdf_offset,
                        &urr.energy_grid,
                        &urr.cdf,
                        &urr.xs,
                        &urr.atom_density,
                        &nuclides.partial_xs,
                        at.nuc_off,
                        at.fine_nuc_base,
                        at.fine_n,
                        at.idx_lo_f,
                        at.idx_hi_f,
                        at.frac_f,
                        energy,
                        urr_base,
                        decay.ch_channel_key[gch as usize],
                    );
                }
                if cx > 0.0 {
                    acc += cx;
                    sel = ci;
                    if acc > cutoff {
                        found = true;
                    }
                }
            }
            ci += 1u32;
        }

        let gsel = d_ch_base + sel;

        // Photon energy from the channel's spectrum, one
        // draw either way. The packed count's top bits say
        // lines (0), a histogram (1) or a linear-linear (2)
        // continuum; DECAY_SPECTRUM_SHIFT = 30.
        let e_base = decay.ch_e_meta[(gsel * 2u32) as usize];
        let e_word = decay.ch_e_meta[(gsel * 2u32 + 1u32) as usize];
        let e_kind = e_word >> 30u32;
        let e_count = e_word & 0x3FFF_FFFFu32;
        let denergy_draw = crate::common::pcg32::draw_uniform(dstate);
        dstate = denergy_draw.state;
        let xi2 = denergy_draw.xi;
        #[allow(unused_assignments)]
        let mut e_out = 0.0_f64;
        if e_kind == 0u32 {
            // Lines: the first with cdf >= xi2, defaulting to
            // the last (covers the xi2 == 1.0 edge).
            let mut e_idx = e_count - 1u32;
            let mut e_found = false;
            let mut li = 0u32;
            while li < e_count {
                if !e_found {
                    let cdf = decay.ch_intensity_cdf[(e_base + li) as usize];
                    if xi2 <= cdf {
                        e_idx = li;
                        e_found = true;
                    }
                }
                li += 1u32;
            }
            e_out = decay.ch_energies[(e_base + e_idx) as usize];
        } else {
            // A continuum: the first interval whose running
            // integral at its top passes xi2 (an interval
            // holding nothing never does), then the exact
            // inverse of the running integral inside it, as
            // CPU `sample_continuum_energy` does. The
            // densities follow the points, already divided by
            // the whole integral, so xi2 needs no rescaling.
            let mut iv = e_count - 2u32;
            let mut iv_found = false;
            let mut pi = 1u32;
            while pi < e_count {
                if !iv_found {
                    let top = decay.ch_intensity_cdf[(e_base + pi) as usize];
                    if xi2 < top {
                        iv = pi - 1u32;
                        iv_found = true;
                    }
                }
                pi += 1u32;
            }
            let e0 = decay.ch_energies[(e_base + iv) as usize];
            let e1 = decay.ch_energies[(e_base + iv + 1u32) as usize];
            let y0 = decay.ch_intensity_cdf[(e_base + e_count + iv) as usize];
            let y1 = decay.ch_intensity_cdf[(e_base + e_count + iv + 1u32) as usize];
            let part = xi2 - decay.ch_intensity_cdf[(e_base + iv) as usize];
            let mut offset = 0.0_f64;
            if part > 0.0 {
                if e_kind == 2u32 {
                    // Solve y0 t + slope t^2 / 2 = part; the
                    // root form has no cancellation.
                    let slope = (y1 - y0) / (e1 - e0);
                    let disc = (y0 * y0 + 2.0 * slope * part).max(0.0);
                    offset = 2.0 * part / (y0 + disc.sqrt());
                } else {
                    offset = part / y0;
                }
            }
            e_out = e0 + offset;
            if e_out > e1 {
                e_out = e1;
            }
            if e_out < e0 {
                e_out = e0;
            }
        }

        if e_out > 0.0 {
            // Isotropic direction: mu = 2u - 1, phi = 2pi u
            // (matches CPU `sample_isotropic_direction`).
            let dmu_draw = crate::common::pcg32::draw_uniform(dstate);
            dstate = dmu_draw.state;
            let mu_d = 2.0 * dmu_draw.xi - 1.0;
            let dphi_draw = crate::common::pcg32::draw_uniform(dstate);
            dstate = dphi_draw.state;
            let phi_d = std::f64::consts::TAU * dphi_draw.xi;
            let sin_th_sq_d = 1.0 - mu_d * mu_d;
            let mut sin_th_d = 0.0;
            if sin_th_sq_d > 0.0 {
                sin_th_d = sin_th_sq_d.sqrt();
            }
            let ddx = sin_th_d * cos_f64(phi_d);
            let ddy = sin_th_d * sin_f64(phi_d);
            let ddz = mu_d;

            // Its generation is its parent nuclide, for the tallies' parent
            // filters. The stream ends here, so its last word is the seed.
            let seed = crate::common::pcg32::pcg_out(dstate);
            let parent_id = decay.ch_parent_id[gsel as usize];
            bank_particle(
                bank,
                PTYPE_PHOTON,
                e_out,
                px,
                py,
                pz,
                ddx,
                ddy,
                ddz,
                photon_wgt,
                cell,
                seed,
                parent_id,
                source_idx,
            );
        }
    }
}
