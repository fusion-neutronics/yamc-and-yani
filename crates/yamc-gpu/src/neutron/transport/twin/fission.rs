//! The neutrons a fission makes.

use super::super::{
    TransportInputs, CHI_SLAB_CHANNEL_XS_BASE, CHI_SLAB_DELAYED_ROW, CHI_SLAB_META_COLS,
    CHI_SLAB_N_CHANNELS, CHI_SLAB_PROMPT_ROW,
};
use super::cross_sections::{CrossSections, Struck};
use super::scattering::deflect;
use super::{History, Walk};
use crate::common::pcg32::draw_uniform_cpu;
use crate::neutron::xs::{EOUT_KIND_CONTINUOUS_TABULAR, EOUT_KIND_EVAPORATION, EOUT_KIND_MAXWELL};
use yamc_physics::gpu::flat::evaporation::sample_evaporation;
use yamc_physics::gpu::flat::fission_eout_continuous::sample_fission_eout_continuous;
use yamc_physics::gpu::flat::maxwell::sample_maxwell;

/// The most progeny one collision queues, which bounds the kernel's loop.
const PROGENY_CAP: u32 = 8;

/// One fission: which spectra its neutrons come from.
pub(super) struct Fission {
    prompt_row: usize,
    delayed_row: usize,
    /// The chance that a neutron is delayed.
    beta: f64,
    e_incident: f64,
    /// Its Watt spectrum is used where a row has no table.
    material: usize,
}

/// `mean` rounded up or down so that its average is kept.
pub(super) fn stochastic_round(mean: f64, xi: f64) -> u32 {
    let floor = mean as u32;
    floor + (xi < mean - floor as f64) as u32
}

/// The channel (first-chance fission, second-chance, ...) by which `struck`
/// fissioned, by their cross sections. A single channel takes no draw.
pub(super) fn fission_channel(
    inputs: &TransportInputs,
    xs: &CrossSections,
    struck: &Struck,
    walk: &mut Walk,
) -> Fission {
    let nuclides = &inputs.nuclide_select;
    let meta = &nuclides.chi_slab_meta[struck.slab * CHI_SLAB_META_COLS..][..CHI_SLAB_META_COLS];
    let n_channels = meta[CHI_SLAB_N_CHANNELS] as usize;
    let xs_base = meta[CHI_SLAB_CHANNEL_XS_BASE] as usize;
    let mut channel = 0;
    if n_channels > 1 {
        let xi = walk.draw();
        let open: Vec<(usize, f64)> = (0..n_channels)
            .map(|c| {
                let row = xs_base + c * xs.fine_n;
                (c, xs.fine.read(&nuclides.fission_channel_xs, row))
            })
            .filter(|&(_, sigma)| sigma > 0.0)
            .collect();
        let total: f64 = open.iter().map(|&(_, sigma)| sigma).sum();
        if total > 0.0 {
            let mut cumulative = 0.0;
            channel = open
                .iter()
                .find(|&&(_, sigma)| {
                    cumulative += sigma;
                    cumulative >= xi * total
                })
                .map_or(n_channels - 1, |&(c, _)| c);
        }
    }
    Fission {
        prompt_row: meta[CHI_SLAB_PROMPT_ROW] as usize + channel,
        delayed_row: meta[CHI_SLAB_DELAYED_ROW] as usize,
        beta: struck.beta,
        e_incident: walk.energy,
        material: xs.material,
    }
}

impl Fission {
    /// The energy of one of its neutrons, prompt or delayed.
    pub(super) fn energy(&self, inputs: &TransportInputs, state: &mut u64) -> f64 {
        let mut row = self.prompt_row;
        if self.beta > 0.0 && draw(state) < self.beta {
            row = self.delayed_row;
        }
        tabulated_energy(inputs, row, self.e_incident, state)
            .unwrap_or_else(|| watt_energy(inputs, self.material, state))
    }
}

impl History<'_> {
    /// Queue `n` of a fission's neutrons, with the particle's weight and
    /// isotropic directions.
    pub(super) fn queue_fission(&mut self, fission: &Fission, n: u32) {
        for _ in 0..n.min(PROGENY_CAP) {
            let energy = fission.energy(self.run.inputs, &mut self.walk.state);
            let mu = 1.0 - 2.0 * self.walk.draw();
            let xi_azimuth = self.walk.draw();
            let direction = deflect(self.walk.direction, mu, xi_azimuth);
            let progeny = self.walk.secondary(direction, energy, u32::MAX);
            self.queue.push((progeny, false));
        }
    }
}

fn draw(state: &mut u64) -> f64 {
    let (xi, next) = draw_uniform_cpu(*state);
    *state = next;
    xi
}

/// An energy from spectrum `row`, or `None` when it has no table or the
/// sampling of its law gave up.
fn tabulated_energy(
    inputs: &TransportInputs,
    row: usize,
    e_in: f64,
    state: &mut u64,
) -> Option<f64> {
    let spectra = &inputs.fission_eout;
    let n = spectra.n_energies[row] as usize;
    if n == 0 {
        return None;
    }
    let first = spectra.ae_offset[row] as usize;
    let rows = first..first + n;
    let grid = &spectra.energy_grid[rows.clone()];
    let x_offset = &spectra.x_offset[rows.clone()];
    // Maxwell and evaporation rows hold one point each, the temperature, and
    // the spectrum's one restriction energy is in the first.
    let theta = || -> Vec<f64> { x_offset.iter().map(|&x| spectra.x[x as usize]).collect() };
    let u = || spectra.cdf[x_offset[0] as usize];
    match spectra.kind[row] {
        EOUT_KIND_CONTINUOUS_TABULAR => sample_fission_eout_continuous(
            e_in,
            grid,
            &spectra.n_x[rows.clone()],
            &spectra.x,
            &spectra.cdf,
            &spectra.p,
            x_offset,
            &spectra.interp[rows],
            state,
        ),
        EOUT_KIND_MAXWELL => sample_maxwell(e_in, grid, &theta(), u(), state),
        EOUT_KIND_EVAPORATION => sample_evaporation(e_in, grid, &theta(), u(), state),
        _ => None,
    }
}

/// An energy from the Watt spectrum of `material`.
fn watt_energy(inputs: &TransportInputs, material: usize, state: &mut u64) -> f64 {
    let a = inputs.fission_a_per_material[material];
    let b = inputs.fission_b_per_material[material];
    let [xi_1, xi_2, xi_3, xi_4] = [(); 4].map(|()| draw(state));
    let c = (std::f64::consts::FRAC_PI_2 * xi_3).cos();
    let w = -a * (xi_1.ln() + xi_2.ln() * c * c);
    let a2b = a * a * b;
    let energy = w + 0.25 * a2b + (2.0 * xi_4 - 1.0) * (a2b * w).sqrt();
    if energy <= 0.0 {
        1.0e-6
    } else {
        energy
    }
}
