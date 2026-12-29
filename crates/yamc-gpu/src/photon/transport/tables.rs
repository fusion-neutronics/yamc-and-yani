//! What the photon kernel reads besides what both kernels do: its arguments,
//! each a group of buffers, with the host tables they are uploaded from.

use cubecl::prelude::*;

use crate::common::launch::kernel_tables;
use crate::common::tallies::TalliesPack;
use crate::photon::transport_inputs::{PhotonSource, PhotonTransportInputs};
use crate::photon::xs::atomic_relaxation_xs::GpuAtomicRelaxation;
use crate::photon::xs::bremsstrahlung_xs::GpuBremsstrahlung;
use crate::photon::xs::compton_doppler_xs::GpuComptonDoppler;
use crate::photon::xs::incoherent_form_factor_xs::GpuIncoherentFormFactor;
use crate::photon::xs::pair_production_xs::GpuPairProduction;

kernel_tables! {
    /// The histories' starting state ([`PhotonSource`] has the layout).
    pub struct PhotonSourceTables(source: &PhotonSource) {
        seeds: [u32] = source.seeds,
        energies: [f64] = source.energies,
        weights: [f64] = source.weights,
        parents: [u32] = source.parent_nuclides,
        positions: [f64] = source.positions,
        directions: [f64] = source.directions,
    }
}

kernel_tables! {
    /// Per-material cross sections, and the total of each material's elements.
    pub struct PhotonMaterials(inputs: &PhotonTransportInputs) {
        log_energy_grid: [f64] = inputs.log_energy_grid,
        total: [f64] = inputs.xs_total,
        coherent: [f64] = inputs.xs_coherent,
        incoherent: [f64] = inputs.xs_incoherent,
        photoelectric: [f64] = inputs.xs_photoelectric,
        pair: [f64] = inputs.xs_pair,
        heating: [f64] = inputs.xs_heating,
        elem_total: [f64] = inputs.element_select.elem_macro_total,
        elem_meta: [u32] = inputs.element_select.mat_elem_meta,
    }
}

kernel_tables! {
    /// Integrated coherent form factors, per element.
    pub struct Rayleigh(inputs: &PhotonTransportInputs) {
        x2: [f64] = inputs.rayleigh_x2,
        cdf: [f64] = inputs.rayleigh_cdf,
        n_points: [u32] = inputs.rayleigh_n_points,
    }
}

kernel_tables! {
    /// Incoherent form factors `S(x)`, per element ([`GpuIncoherentFormFactor`]).
    pub struct IncoherentFormFactors(iff: &GpuIncoherentFormFactor) {
        x: [f64] = iff.x,
        s: [f64] = iff.s,
        n_points: [u32] = iff.n_points,
        has_data: [u32] = iff.has_data,
    }
}

kernel_tables! {
    /// Compton profiles, per element and shell ([`GpuComptonDoppler`]).
    pub struct DopplerProfiles(doppler: &GpuComptonDoppler) {
        pz_grid: [f64] = doppler.pz_grid,
        electron_pdf: [f64] = doppler.electron_pdf,
        binding_energy: [f64] = doppler.binding_energy,
        profile_pdf: [f64] = doppler.profile_pdf,
        profile_cdf: [f64] = doppler.profile_cdf,
        tail_slope: [f64] = doppler.profile_tail_slope,
        negative_mass: [f64] = doppler.profile_negative_mass,
        n_shells: [u32] = doppler.n_shells,
        has_data: [u32] = doppler.has_data,
        subshell_idx: [u32] = doppler.subshell_idx,
        subshell_w0: [f64] = doppler.subshell_w0,
        subshell_cnt: [u32] = doppler.subshell_cnt,
    }
}

kernel_tables! {
    /// Subshell photoelectric cross sections and the transitions that fill a
    /// vacancy, per element ([`GpuAtomicRelaxation`]).
    pub struct AtomicRelaxation(relaxation: &GpuAtomicRelaxation) {
        has_data: [u32] = relaxation.has_data,
        n_shells: [u32] = relaxation.n_shells,
        binding_energy: [f64] = relaxation.binding_energy,
        pe_subshell_xs_log: [f64] = relaxation.pe_subshell_xs_log,
        n_trans: [u32] = relaxation.n_trans,
        trans_primary: [u32] = relaxation.trans_primary,
        trans_secondary: [u32] = relaxation.trans_secondary,
        trans_energy: [f64] = relaxation.trans_energy,
        trans_cum_prob: [f64] = relaxation.trans_cum_prob,
    }
}

kernel_tables! {
    /// Pair-production constants, per element ([`GpuPairProduction`]).
    pub struct PairProduction(pair: &GpuPairProduction) {
        has_data: [u32] = pair.has_data,
        r_z: [f64] = pair.r_z,
        a: [f64] = pair.a,
        c: [f64] = pair.c,
    }
}

kernel_tables! {
    /// Thick-target bremsstrahlung, per material ([`GpuBremsstrahlung`]).
    pub struct ThickTarget(ttb: &GpuBremsstrahlung) {
        e_grid_log: [f64] = ttb.e_grid_log,
        electron_pdf: [f64] = ttb.electron_pdf,
        electron_cdf: [f64] = ttb.electron_cdf,
        electron_yield: [f64] = ttb.electron_yield,
        has_data: [u32] = ttb.has_data,
        positron_pdf: [f64] = ttb.positron_pdf,
        positron_cdf: [f64] = ttb.positron_cdf,
        positron_yield: [f64] = ttb.positron_yield,
    }
}

kernel_tables! {
    /// The parent-nuclide bins of each tally. `n[t] == 1` means no such filter;
    /// otherwise `ids[offsets[t]..offsets[t + 1]]` are its parents in bin order.
    pub struct ParentBins(tallies: &TalliesPack) {
        n: [u32] = tallies.n_parent_per_tally,
        offsets: [u32] = tallies.parent_offsets,
        ids: [u32] = tallies.parent_ids,
    }
}
