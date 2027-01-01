//! What the photon transport kernel is given: the photons and the tables they
//! are transported through. Plain host data, built on every platform.

use crate::neutron::transport_inputs::GeometryInputs;
use crate::photon::element_select_inputs::PhotonElementSelectInputs;
use crate::photon::xs::atomic_relaxation_xs::GpuAtomicRelaxation;
use crate::photon::xs::bremsstrahlung_xs::GpuBremsstrahlung;
use crate::photon::xs::compton_doppler_xs::GpuComptonDoppler;
use crate::photon::xs::incoherent_form_factor_xs::GpuIncoherentFormFactor;
use crate::photon::xs::pair_production_xs::GpuPairProduction;

/// The photon kernel's structure-of-arrays source: sampled, or unpacked from a
/// bank.
/// Field lengths are all the photon record count `m`, except `positions`
/// and `directions` which are stride-3 (`3 * m`).
#[derive(Debug, Clone, Default)]
pub struct PhotonSource {
    /// Per-photon PCG seed (one u32 each), from the bank's `seed` field.
    pub seeds: Vec<u32>,
    /// Per-photon energy in eV (one f64 each).
    pub energies: Vec<f64>,
    /// Per-photon position, stride 3 (`[px, py, pz]` per photon).
    pub positions: Vec<f64>,
    /// Per-photon direction unit vector, stride 3 (`[dx, dy, dz]`).
    pub directions: Vec<f64>,
    /// Per-photon statistical weight (one f64 each), from the bank's
    /// `weight` field -- the emitting neutron's weight.
    pub weights: Vec<f64>,
    /// Per-photon N1S parent-nuclide id (one u32 each), from the bank's `gen`
    /// slot. `0` (no N1S parent) for prompt secondary photons. Fed to the
    /// photon kernel so `parent_nuclides` tally binning can attribute the
    /// photon (and every secondary it spawns) to its parent radionuclide.
    pub parent_nuclides: Vec<u32>,
    /// Per-photon originating source-particle index, one
    /// u32 each, present only when the drain is given the bank's per-slot
    /// `bank_source_idx`. COMPACTED in lockstep with the `PTYPE_PHOTON` filter,
    /// so `source_indices[k]` is the source index of the `k`th drained photon
    /// (the same `k` the photon kernel reads as `source_idx[ABSOLUTE_POS]`). A
    /// raw per-slot slice would desync from this compacted SoA the moment the
    /// shared bank also holds a non-photon record (VR splitting / (n,2n)
    /// multiplication), silently misattributing per-source variance.
    pub source_indices: Vec<u32>,
}

/// The geometry and data the photon kernel transports a [`PhotonSource`]
/// through: `TransportInputs` for photons. A void cell's material is an extra
/// row of zeros in every per-material table.
#[derive(Debug, Clone)]
pub struct PhotonTransportInputs {
    /// `Model::photon_cutoff_energy` in eV. Photons at or below it are
    /// killed at the top of a step and never emitted as secondaries.
    pub photon_cutoff_energy: f64,
    pub geometry: GeometryInputs,
    pub log_energy_grid: Vec<f64>,
    /// Macroscopic cross sections, `[n_materials × n_grid]`.
    pub xs_total: Vec<f64>,
    pub xs_coherent: Vec<f64>,
    pub xs_incoherent: Vec<f64>,
    pub xs_photoelectric: Vec<f64>,
    pub xs_pair: Vec<f64>,
    /// Per-material macroscopic photon heating / KERMA XS (flat
    /// `[n_materials × n_grid]`). Same density-weighted aggregation and
    /// linear-interp form as the component XS above; the kernel reads
    /// it for `Score::Heating` / `Score::HeatingLocal` (MT 301 / 901)
    /// photon tallies, mirroring the CPU track-length estimate.
    pub xs_heating: Vec<f64>,
    /// Per element, `[n_slab × MAX_RAYLEIGH_FF]`: the integrated coherent form
    /// factor `rayleigh_cdf` against the squared momentum transfer.
    pub rayleigh_x2: Vec<f64>,
    pub rayleigh_cdf: Vec<f64>,
    pub rayleigh_n_points: Vec<u32>,
    /// Per-collision element-selection inputs: the per-(element,
    /// energy) macroscopic-total weight table and the per-material element-slab
    /// `[offset, count]` meta. The kernel samples the interacting element by
    /// macro-XS contribution (mirroring CPU `Material::sample_element`), then
    /// indexes that element's form-factor / relaxation / pair slab in
    /// `rayleigh_*`, `doppler`, `iff`, `atomic_relaxation`, and `pair` -- all
    /// now keyed by element slab rather than material.
    pub element_select: PhotonElementSelectInputs,
    /// Thick-target bremsstrahlung: the secondary photons of electrons freed in
    /// Compton, photoelectric and pair events. `has_data = 0` where the
    /// electrons deposit their energy locally instead.
    pub ttb: GpuBremsstrahlung,
    /// Compton Doppler-broadening tables (per-element shell binding
    /// energies, occupancies, and `J(p_z)` profiles). Used by the
    /// kernel's Compton path to replace free-electron Klein-Nishina
    /// E_out with the bound-electron Doppler-shifted value -- matches
    /// CPU's `compton_doppler` sampler. Empty pack (has_data = 0)
    /// when `electron_treatment` is `Local` or no element has
    /// Compton profile data loaded.
    pub doppler: GpuComptonDoppler,
    /// Incoherent (bound-electron Compton) form-factor table. Used
    /// by the kernel's rejection loop to filter free-electron
    /// Klein-Nishina samples against `S(x)/S(x_max)` -- matches CPU's
    /// `compton_scatter` form-factor rejection step. Empty pack
    /// (has_data = 0) when no element data is available; the kernel
    /// then falls back to pure free-electron Klein-Nishina.
    pub iff: GpuIncoherentFormFactor,
    /// Atomic-relaxation pack (per-subshell PE cross sections +
    /// fluorescence / Auger transition tables). Used by the kernel's
    /// photoelectric branch to sample which subshell absorbs the
    /// photon and to emit fluorescent X-rays / Auger electrons --
    /// matches CPU's `sample_photoelectric_subshell` +
    /// `atomic_relaxation` chain. Empty pack (has_data = 0) when
    /// `electron_treatment` is `Local` or no element data is
    /// available; the kernel then falls back to the K-shell guess.
    pub atomic_relaxation: GpuAtomicRelaxation,
    /// Per-material pair-production constants (dominant-element
    /// reduced screening radius `r_z`, Born parameter `a`, Coulomb
    /// correction `c`). The kernel's pair branch uses these to
    /// sample the electron / positron energies and angles, then
    /// runs TTB on each and emits two 511 keV annihilation photons.
    /// Empty pack (has_data = 0) when the dominant Z is out of range
    /// -- the kernel falls back to simple absorption.
    pub pair: GpuPairProduction,
}
