//! What the kernel launcher and its CPU twin both check before they start.

use super::{
    TransportInputs, CHI_SLAB_DELAYED_ROW, CHI_SLAB_META_COLS, CHI_SLAB_N_CHANNELS,
    CHI_SLAB_PROMPT_ROW, COARSE_META_COLS, COL_FINE_N, COL_PERMT_N_STORED, FINE_META_COLS,
    NUC_PARTIAL_COLS, NUC_YIELD_COLS, PERMT_META_COLS,
};
use crate::common::tallies::TalliesPack;
use crate::neutron::xs::{MT_INELASTIC_COUNT, URR_META_COLS, URR_XS_COLS};

/// Check that every buffer in `inputs` and `tallies` has the length the others
/// imply. The kernel launcher and the CPU twin index them without looking, so
/// both call this first.
pub(super) fn validate_transport_inputs(inputs: &TransportInputs, tallies: &TalliesPack) {
    let nuc = &inputs.nuclide_select;
    let n_cells = inputs.geometry.n_cells();
    let n_materials = inputs.target_mass_per_material.len();
    // Distributions are keyed per (material, nuclide) slab, and within it per
    // inelastic MT slot.
    let n_slab = nuc.nuc_awr.len();
    let n_slot = n_slab * MT_INELASTIC_COUNT;
    /// `lens!(a, b => n)`: `inputs.a` and `inputs.b` both hold `n` elements.
    macro_rules! lens {
        ($($($field:ident).+),+ => $n:expr) => {{
            let n = $n;
            $(assert_eq!(
                inputs.$($field).+.len(), n, concat!("length of ", stringify!($($field).+))
            );)+
        }};
    }
    lens!(weights => inputs.seeds.len());
    lens!(geometry.cell_to_material => n_cells);
    lens!(geometry.surface_boundaries => inputs.geometry.surface_types.len());

    lens!(coarse_meta => n_materials * COARSE_META_COLS as usize);
    lens!(fine_meta => n_materials * FINE_META_COLS as usize);
    lens!(fission_a_per_material, fission_b_per_material, temperature_k_per_material => n_materials);
    // The material totals ride the per-material fine grids, one after another.
    lens!(
        xs_elastic_per_material, xs_absorption_per_material, xs_inelastic_per_material,
        xs_fission_per_material, nu_bar_per_material, beta_delayed_per_material
        => inputs.fine_log_energy_grid.len()
    );
    let fine_n = |m: usize| inputs.fine_meta[m * FINE_META_COLS as usize + COL_FINE_N as usize];
    let expected_fine: u32 = (0..n_materials).map(fine_n).sum();
    lens!(fine_log_energy_grid => expected_fine as usize);

    assert_eq!(nuc.mat_nuclide_meta.len(), n_materials * 2);
    let nuc_count = |m: usize| nuc.mat_nuclide_meta[m * 2 + 1] as usize;
    assert_eq!((0..n_materials).map(nuc_count).sum::<usize>(), n_slab);
    let expected_nuc: usize = (0..n_materials)
        .map(|m| nuc_count(m) * fine_n(m) as usize)
        .sum();
    assert_eq!(nuc.nuc_macro_total.len(), expected_nuc);
    assert_eq!(nuc.nuc_partial_xs.len(), expected_nuc * NUC_PARTIAL_COLS);
    assert_eq!(nuc.nuc_fission_yield.len(), expected_nuc * NUC_YIELD_COLS);

    // Chi rows are laid out per (slab, fission channel) plus one delayed row
    // per slab; every row the table points at must exist.
    let n_chi_rows = inputs.fission_eout.kind.len();
    lens!(fission_eout.n_energies, fission_eout.ae_offset => n_chi_rows);
    assert_eq!(nuc.chi_slab_meta.len(), n_slab * CHI_SLAB_META_COLS);
    for row in nuc.chi_slab_meta.as_chunks::<CHI_SLAB_META_COLS>().0 {
        let prompt = row[CHI_SLAB_PROMPT_ROW] as usize;
        let n_ch = row[CHI_SLAB_N_CHANNELS] as usize;
        assert!(n_ch >= 1, "every slab has at least one fission channel row");
        assert!(
            prompt + n_ch <= n_chi_rows,
            "chi_slab_meta prompt rows out of range"
        );
        assert!(
            (row[CHI_SLAB_DELAYED_ROW] as usize) < n_chi_rows,
            "chi_slab_meta delayed row out of range"
        );
    }
    assert!(!nuc.fission_channel_xs.is_empty());
    lens!(
        fission_eout.energy_grid, fission_eout.x_offset,
        fission_eout.interp => inputs.fission_eout.n_x.len()
    );
    lens!(
        fission_eout.cdf, fission_eout.p
        => inputs.fission_eout.x.len()
    );

    // Each (slab, MT) slot stores only its nonzero range, and the cross
    // section and the yield share it.
    lens!(permt_meta => n_slot * PERMT_META_COLS as usize);
    let permt_rows = inputs.permt_meta.chunks(PERMT_META_COLS as usize);
    let n_stored: u32 = permt_rows.map(|r| r[COL_PERMT_N_STORED as usize]).sum();
    lens!(xs_inelastic_per_mt_sparse, yield_per_mt_sparse => n_stored as usize);

    // Per slot.
    lens!(
        q_inelastic_per_mt, scatter_in_cm_per_mt, angle.n_energies, angle.ae_offset, eout.kind,
        eout.n_energies, eout.ae_offset, eout.histogram_interp, corr.n_energies,
        corr.n_components, corr.ae_offset, km.n_energies, km.ae_offset, evap.n_energies,
        evap.n_components, evap.ae_offset, evap.theta_offset, nbps.n_bodies, nbps.total_mass,
        maxwell.n_energies, maxwell.ae_offset, maxwell.u, watt.n_energies, watt.ae_offset, watt.u
        => n_slot
    );
    // Per incident energy, then per tabulated point.
    lens!(angle.energy_grid, angle.mu_offset, angle.interp => inputs.angle.n_mu.len());
    lens!(angle.cdf, angle.pdf => inputs.angle.mu.len());
    lens!(
        eout.energy_grid, eout.x_offset, eout.interp, eout.n_discrete => inputs.eout.n_x.len()
    );
    lens!(eout.cdf, eout.p => inputs.eout.x.len());
    lens!(
        corr.energy_grid, corr.x_offset, corr.interp, corr.n_discrete => inputs.corr.n_x.len()
    );
    lens!(
        corr.x, corr.cdf, corr.p, corr.mu_offset, corr.mu_interp => inputs.corr.n_mu.len()
    );
    lens!(corr.mu_cdf, corr.mu_pdf => inputs.corr.mu.len());
    lens!(km.energy_grid, km.interp, km.n_discrete, km.x_offset => inputs.km.n_x.len());
    lens!(km.p, km.c, km.r, km.a => inputs.km.x.len());
    lens!(evap.u => inputs.evap.energy_grid.len());
    lens!(maxwell.theta => inputs.maxwell.energy_grid.len());
    lens!(watt.a, watt.b => inputs.watt.energy_grid.len());

    lens!(
        elastic_angle.n_energies, elastic_angle.ae_offset, urr.ae_offset, urr.cdf_offset,
        urr.atom_density => n_slab
    );
    lens!(
        elastic_angle.energy_grid, elastic_angle.mu_offset, elastic_angle.interp
        => inputs.elastic_angle.n_mu.len()
    );
    lens!(elastic_angle.cdf, elastic_angle.pdf => inputs.elastic_angle.mu.len());
    lens!(urr.meta => n_slab * URR_META_COLS);
    lens!(urr.xs => inputs.urr.cdf.len() * URR_XS_COLS);

    let n_tallies = tallies.n_tallies() as usize;
    assert!(n_tallies > 0, "tallies pack must have at least one tally");
    assert_eq!(tallies.cell_to_bin.len(), n_tallies * n_cells);
    assert_eq!(tallies.n_cells_per_tally.len(), n_tallies);
    assert_eq!(tallies.edges_offsets.len(), n_tallies);
    assert_eq!(tallies.n_bins_per_tally.len(), n_tallies);
    assert_eq!(tallies.out_offsets.len(), n_tallies + 1);
    for (t, &n_bins) in tallies.n_bins_per_tally.iter().enumerate() {
        assert!(n_bins >= 1, "tally {t} must have at least one energy bin");
        let off = tallies.edges_offsets[t] as usize;
        let edges = &tallies.log_edges[off..=off + n_bins as usize];
        assert!(
            edges.windows(2).all(|w| w[1] > w[0]),
            "tally {t} log_edges must be strictly increasing"
        );
    }
}
