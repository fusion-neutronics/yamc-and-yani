use super::super::tallies::tests::{material_tally, nuclide_tally, surface_tally};
use super::super::tallies::validate_tallies;
use super::*;
use yamc_particle::particle::ParticleType;

/// Each entry lands in its own nuclide bin of its score's block, and the
/// install sums a score's entries into the CPU bin layout.
#[test]
fn per_nuclide_entries_assemble_into_the_cpu_bin_layout() {
    let t = nuclide_tally(&["total", "(n,gamma)"], &["Li6", "Li7"]);
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(v.len(), 4);
    let mut run = TallyAccumulator::new(&v);
    let scored = [vec![1.0], vec![2.0], vec![3.0], vec![4.0]];
    let squares = [vec![1.0], vec![4.0], vec![9.0], vec![16.0]];
    run.add_histories(&scored, &squares, &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(run.finalize(1, &MpiContext::init()), 1);
    // Bins (score, nuclide): (total, Li6), (total, Li7), (102, Li6), (102, Li7).
    assert_eq!(t.get_mean(), vec![1.0, 2.0, 3.0, 4.0]);
    for b in 0..4 {
        assert_eq!(t.get_bin_index_7d(b / 2, 0, 0, b % 2, 0, 0, 0), Some(b));
    }
}

#[test]
fn material_filter_writeback_lands_on_the_cpu_bin_layout() {
    // The kernel's flat block is `spatial -> parent -> energy -> mesh`;
    // the writeback must land each value on the same bin the CPU's
    // `get_bin_index_7d(score, cell, material, nuclide, parent, energy,
    // mesh)` would. With 2 materials x 3 energy bins that means material
    // is the OUTER dimension of the tally's 6 bins -- get the stride
    // backwards and the spectra swap between materials.
    let t = material_tally(vec![10, 20], Some(vec![1e-3, 1.0, 1e3, 1e6]));
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(t.num_bins(), 6);
    // Kernel order: material-major, energy-minor.
    let kernel_out = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut acc = vec![0.0; t.num_bins()];
    accumulate_kernel_tally(&validated[0], &kernel_out, &mut acc);
    for material_bin in 0..2 {
        for energy_bin in 0..3 {
            let expect = kernel_out[material_bin * 3 + energy_bin];
            let idx = t
                .get_bin_index_7d(0, 0, material_bin, 0, 0, energy_bin, 0)
                .unwrap();
            assert_eq!(
                acc[idx], expect,
                "material {material_bin} energy {energy_bin}"
            );
        }
    }
}

#[test]
fn surface_current_writeback_lands_on_the_cpu_surface_layout() {
    // Kernel block: surface-major, energy-minor. The CPU layout is
    // `score -> surface -> cosine -> energy`, which with one score and no
    // cosine filter is the same order -- but must go through
    // `get_surface_bin_index`, not the 7D cell index (which has no surface
    // dimension and would panic past the first surface).
    let t = surface_tally(
        vec![5, 6],
        yamc_tallies::CurrentScore::ABOVE,
        Some(vec![1e-3, 1.0, 1e3, 1e6]),
    );
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(t.num_bins(), 6);
    let kernel_out = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut acc = vec![0.0; t.num_bins()];
    accumulate_kernel_tally(&validated[0], &kernel_out, &mut acc);
    for surface_bin in 0..2 {
        for energy_bin in 0..3 {
            let idx = t
                .get_surface_bin_index(0, surface_bin, 0, energy_bin)
                .unwrap();
            assert_eq!(acc[idx], kernel_out[surface_bin * 3 + energy_bin]);
        }
    }
}

/// A tally of both species is one sample per source neutron: its neutron pass
/// and its photon pass added before squaring.
#[test]
fn two_passes_make_one_sample_of_each_source() {
    let t = material_tally(vec![10, 20], None);
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let pass = |totals: [f64; 4]| SourceTotals {
        sources: 2,
        out_offsets: vec![0, 2],
        bins: 2,
        totals: totals.to_vec(),
    };
    let (neutrons, photons) = (pass([1.0, 2.0, 0.0, 4.0]), pass([3.0, 0.0, 1.0, 0.0]));
    let mut run = TallyAccumulator::new(&v);
    run.add_sources(&[(&neutrons, 0), (&photons, 0)]);
    // Source 0 scored (4, 2) in the two bins and source 1 (1, 4).
    assert_eq!(run.sum, [[5.0, 6.0]]);
    assert_eq!(run.sum_sq, [[17.0, 20.0]]);
    assert_eq!((run.aggregates[0].n, run.aggregates[0].mean), (2, 5.5));
}
