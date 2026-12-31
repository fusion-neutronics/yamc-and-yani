//! GPU-side atomic relaxation tables.
//!
//! Plumbing for the photon kernel's photoelectric path: packs
//! per-element subshell PE cross sections (interpolated onto the
//! common log-energy grid) and atomic-transition tables
//! (fluorescence + Auger / Coster-Kronig) into flat-buffer arrays
//! the kernel can index without dynamic allocation.
//!
//! Mirrors the CPU's `PhotonInteraction::sample_photoelectric_subshell`
//! and `atomic_relaxation` paths in `yamc-element/src/photon.rs`.
//!
//! Scope: ONE slab per element, concatenated material-major --
//! the kernel's per-collision element selection indexes whichever element
//! the photon struck, mirroring CPU `Material::sample_element`. (Same
//! per-element slab convention as the Rayleigh / Doppler / IFF / pair
//! extractors.)

use std::sync::Arc;

use yamc_element::photon::PhotonInteraction;
use yamc_element::relaxation::Emitted;

use super::photon_xs::{is_below_edge, EDGE_BELOW_LN};

/// In place of a subshell: one the element has no data for.
pub const UNKNOWN_SHELL: u32 = u32::MAX - 1;

/// In place of the subshell of an emitted electron: a photon leaves instead.
pub const PHOTON_LEAVES: u32 = u32::MAX;

/// Per-ELEMENT atomic-relaxation pack ready for upload to the GPU photon
/// kernel. Slab dimension = total elements across materials,
/// element-major within a material and concatenated material-major.
///
/// Layout: per element-slab `e`, scalar fields sit at slot `e`. Per-shell
/// fields at `e * shell_stride + s`. Per-(shell, transition) fields
/// at `(e * shell_stride + s) * trans_stride + t`. Per-(grid, shell)
/// PE XS at `(e * n_grid + i_grid) * shell_stride + s`. The strides are
/// the most subshells and the most transitions of any packed element, so
/// every subshell and every transition is kept (tungsten has 22 subshells
/// and up to 187 transitions in one). `n_shells[e]` is the count of valid
/// shells; padding past that holds zeros.
/// `has_data[e] = 0` flags element slabs with no atomic-relaxation tables
/// -- the kernel falls back to K-shell-guess photoelectric with no
/// cascade for those.
#[derive(Clone, Debug)]
pub struct GpuAtomicRelaxation {
    /// Subshell slots per element slab: the most subshells of any packed
    /// element, at least 1.
    pub shell_stride: usize,
    /// Transition slots per subshell: the most transitions of any packed
    /// subshell, at least 1.
    pub trans_stride: usize,
    /// Per-material flag: `1` if atomic-relaxation data is populated.
    pub has_data: Vec<u32>,
    /// Per-material count of atomic-relaxation subshells.
    pub n_shells: Vec<u32>,
    /// Per-material per-shell binding energy in eV, flat
    /// `[n_materials × shell_stride]`. Used for the photoelectron
    /// KE calculation after subshell sampling.
    pub binding_energy: Vec<f64>,
    /// Per-material per-(grid, shell) PE cross section in log-form,
    /// interpolated onto the common log-energy grid:
    /// `[n_materials × n_grid × shell_stride]`. Index by
    /// `(m * n_grid + i_grid) * shell_stride + s`. Stores `-900.0`
    /// when below the shell's threshold (matches the CPU
    /// `ElectronSubshell::threshold` semantics).
    pub pe_subshell_xs_log: Vec<f64>,
    /// Per-material per-shell transition count, flat
    /// `[n_materials × shell_stride]`.
    pub n_trans: Vec<u32>,
    /// Per-(material, shell, transition) subshell the electron that fills the
    /// vacancy comes from, or [`UNKNOWN_SHELL`].
    /// `[n_materials × shell_stride × trans_stride]`, as are the next four.
    pub trans_from: Vec<u32>,
    /// The subshell of the electron the transition emits, [`UNKNOWN_SHELL`], or
    /// [`PHOTON_LEAVES`] when it emits a photon.
    pub trans_emits: Vec<u32>,
    /// Transition energy in eV.
    pub trans_energy: Vec<f64>,
    /// The table a transition is picked with (`yamc_rng::alias::AliasTable`): the
    /// part of its column each keeps, and the transition that has the rest.
    pub trans_keep: Vec<f64>,
    pub trans_other: Vec<u32>,
}

impl GpuAtomicRelaxation {
    /// A degenerate empty pack -- same shape as the populated case so
    /// the kernel launcher can pass uniform arguments -- but
    /// `has_data[slab] = 0` everywhere so the kernel falls back to the
    /// no-cascade photoelectric path. `n_slab` is the element-slab count.
    pub fn empty_for_slabs(n_slab: usize, n_grid: usize) -> Self {
        Self::with_strides(n_slab, n_grid, 1, 1)
    }

    /// An all-padding pack of `n_slab` element slabs with `shell_stride`
    /// subshell slots each and `trans_stride` transition slots per subshell.
    fn with_strides(
        n_slab: usize,
        n_grid: usize,
        shell_stride: usize,
        trans_stride: usize,
    ) -> Self {
        let n_slab = n_slab.max(1);
        let n_grid = n_grid.max(1);
        let shell_stride = shell_stride.max(1);
        let trans_stride = trans_stride.max(1);
        let n_sh = n_slab * shell_stride;
        Self {
            shell_stride,
            trans_stride,
            has_data: vec![0u32; n_slab],
            n_shells: vec![0u32; n_slab],
            binding_energy: vec![0.0_f64; n_sh],
            pe_subshell_xs_log: vec![-900.0_f64; n_slab * n_grid * shell_stride],
            n_trans: vec![0u32; n_sh],
            trans_from: vec![UNKNOWN_SHELL; n_sh * trans_stride],
            trans_emits: vec![PHOTON_LEAVES; n_sh * trans_stride],
            trans_energy: vec![0.0_f64; n_sh * trans_stride],
            trans_keep: vec![1.0_f64; n_sh * trans_stride],
            trans_other: vec![0u32; n_sh * trans_stride],
        }
    }
}

/// Pack per-ELEMENT atomic-relaxation tables.
///
/// `materials` is the per-material `(name, element, density)` triples
/// list (same shape as the other photon extractors). `log_energy_grid`
/// is the common ln-energy grid the kernel uses for total / partial
/// photon XS lookups -- per-subshell PE XS is interpolated onto it so
/// the kernel can reuse the same `(idx_lo, idx_hi, frac)` it already
/// computes for the macroscopic XS slate.
///
/// Emits one slab per element (concatenated material-major); the kernel's
/// per-collision element selection indexes whichever element the photon
/// struck, mirroring CPU `Material::sample_element` -> that element's
/// subshells / relaxation cascade.
pub fn extract_atomic_relaxation_for_gpu(
    materials: &[Vec<(String, Arc<PhotonInteraction>, f64)>],
    log_energy_grid: &[f64],
) -> GpuAtomicRelaxation {
    let n_grid = log_energy_grid.len();
    let n_slab: usize = materials.iter().map(|m| m.len()).sum();
    if n_slab == 0 || n_grid == 0 {
        return GpuAtomicRelaxation::empty_for_slabs(n_slab, n_grid);
    }

    let elements = materials.iter().flatten().map(|(_, el, _)| el);
    let shell_stride = elements
        .clone()
        .map(|el| el.shells.len())
        .max()
        .unwrap_or(0);
    let trans_stride = elements
        .flat_map(|el| el.shells.iter().map(|shell| shell.transitions.list().len()))
        .max()
        .unwrap_or(0);
    let mut pack = GpuAtomicRelaxation::with_strides(n_slab, n_grid, shell_stride, trans_stride);
    let (shell_stride, trans_stride) = (pack.shell_stride, pack.trans_stride);

    // One slab per element: the per-collision element selection
    // indexes whichever element the photon struck (mirrors CPU
    // `Material::sample_element` -> that element's subshells / cascade).
    let mut slab = 0usize;
    for mat_elements in materials {
        for (_, el, _) in mat_elements {
            let m = slab;
            slab += 1;
            if el.shells.is_empty() {
                continue;
            }

            let n_shells = el.shells.len();
            let shell_off = m * shell_stride;

            // Per-shell scalar + transition tables.
            for s in 0..n_shells {
                let shell = &el.shells[s];
                pack.binding_energy[shell_off + s] = shell.binding_energy;

                let transitions = shell.transitions.list();
                let table = shell.transitions.table();
                pack.n_trans[shell_off + s] = transitions.len() as u32;
                let t_off = (shell_off + s) * trans_stride;
                for (t, transition) in transitions.iter().enumerate() {
                    pack.trans_from[t_off + t] = transition.from.unwrap_or(UNKNOWN_SHELL);
                    pack.trans_emits[t_off + t] = match transition.emits {
                        Emitted::Photon => PHOTON_LEAVES,
                        Emitted::Electron(from) => from.unwrap_or(UNKNOWN_SHELL),
                    };
                    pack.trans_energy[t_off + t] = transition.energy;
                    pack.trans_keep[t_off + t] = table.keep()[t];
                    pack.trans_other[t_off + t] = table.other()[t];
                }
            }

            // Per-(grid, shell) PE XS. `el.cross_sections[i_grid][i_shell]`
            // is the CPU's table -- values are `ln(σ)` at the element's
            // own energy grid, or 0.0 below the shell's threshold. Each
            // master point is located on the element's own grid, from just
            // below the edge for the lower point of an edge pair (see
            // `photon_energy_grid`).
            let el_grid = &el.energy;
            let el_xs_2d = &el.cross_sections;
            if el_grid.is_empty() || el_xs_2d.is_empty() {
                continue;
            }
            for (i_grid, &grid_log_e) in log_energy_grid.iter().enumerate().take(n_grid) {
                let log_e = if is_below_edge(log_energy_grid, i_grid) {
                    grid_log_e - EDGE_BELOW_LN
                } else {
                    grid_log_e
                };
                // Locate `log_e` on the element's own grid.
                let mut lo: usize = 0;
                let mut hi: usize = el_grid.len();
                while lo + 1 < hi {
                    let mid = (lo + hi) / 2;
                    if el_grid[mid] <= log_e {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let i_el = lo.min(el_grid.len() - 1);
                let i_el_next = (i_el + 1).min(el_grid.len() - 1);
                let denom = if i_el_next > i_el {
                    el_grid[i_el_next] - el_grid[i_el]
                } else {
                    0.0
                };
                let f = if denom > 1e-30 {
                    ((log_e - el_grid[i_el]) / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                let row_lo = &el_xs_2d[i_el];
                let row_hi = if i_el_next < el_xs_2d.len() {
                    &el_xs_2d[i_el_next]
                } else {
                    row_lo
                };
                let row_off = (m * n_grid + i_grid) * shell_stride;
                for s in 0..n_shells {
                    // CPU convention: `cross_sections[i_grid][i_shell] = 0.0`
                    // below the shell's threshold. Preserve that sentinel
                    // so the kernel can detect "below threshold" with a
                    // direct == 0.0 check (mirrors the CPU sampler). As in
                    // `calculate_xs_ln`, a shell absent at the lower end of
                    // the element's interval is absent across it: its
                    // threshold is a point of the element's grid, so the
                    // whole interval lies below the edge.
                    let xs_lo = row_lo.get(s).copied().unwrap_or(0.0);
                    let xs_hi = row_hi.get(s).copied().unwrap_or(0.0);
                    let value = if xs_lo == 0.0 {
                        0.0
                    } else {
                        xs_lo + (xs_hi - xs_lo) * f
                    };
                    pack.pe_subshell_xs_log[row_off + s] = value;
                }
            }

            pack.n_shells[m] = n_shells as u32;
            pack.has_data[m] = if el.has_atomic_relaxation { 1u32 } else { 0u32 };
        }
    }

    pack
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_pack_skips_sampling() {
        let pack = GpuAtomicRelaxation::empty_for_slabs(2, 4);
        assert_eq!(pack.has_data, vec![0u32, 0u32]);
        assert_eq!(pack.n_shells, vec![0u32, 0u32]);
        assert_eq!((pack.shell_stride, pack.trans_stride), (1, 1));
        assert_eq!(pack.binding_energy.len(), 2);
        assert_eq!(pack.pe_subshell_xs_log.len(), 2 * 4);
        assert_eq!(pack.trans_from.len(), 2);
    }

    #[test]
    fn extract_empty_inputs_returns_empty_pack() {
        let pack = extract_atomic_relaxation_for_gpu(&[], &[1.0, 2.0]);
        assert_eq!(pack.has_data, vec![0u32]);
        let pack = extract_atomic_relaxation_for_gpu(&[vec![]], &[]);
        assert_eq!(pack.has_data, vec![0u32]);
    }
}
