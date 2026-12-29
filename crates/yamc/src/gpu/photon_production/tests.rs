use super::*;

/// Lines pack as their CDF; a continuum packs as its points beside the
/// running integral, then its densities, both over the whole integral.
#[test]
fn a_decay_photon_continuum_is_packed_as_a_continuum() {
    use yamc_gpu::neutron::transport::{
        MaterialDecayTable, DECAY_SPECTRUM_LINEAR_LINEAR, DECAY_SPECTRUM_LINES,
    };
    use yamc_physics::photon::decay_photon_production::DecayPhotonSpectrum;
    let mut table = MaterialDecayTable::default();
    let lines = DecayPhotonSpectrum::Lines {
        energies: vec![1.0e5, 2.0e5],
        intensities: vec![1.0, 3.0],
    };
    assert!(pack_decay_photon_spectrum(&lines, &mut table));
    // Densities 1, 1, 2 at 1, 2, 3 keV, linear-linear: 1000 then 1500.
    let continuum = DecayPhotonSpectrum::Continuum {
        energies: vec![1.0e3, 2.0e3, 3.0e3],
        densities: vec![1.0, 1.0, 2.0],
        interpolation: yani::Interpolation::LinearLinear,
        cumulative: vec![1.0e3, 2.5e3],
    };
    assert!(pack_decay_photon_spectrum(&continuum, &mut table));
    let empty = DecayPhotonSpectrum::Continuum {
        energies: vec![1.0e3, 2.0e3],
        densities: vec![0.0, 0.0],
        interpolation: yani::Interpolation::Histogram,
        cumulative: vec![0.0],
    };
    assert!(!pack_decay_photon_spectrum(&empty, &mut table));

    assert_eq!(table.ch_e_base, vec![0, 2]);
    assert_eq!(table.ch_e_count, vec![2, 3]);
    assert_eq!(
        table.ch_e_kind,
        vec![DECAY_SPECTRUM_LINES, DECAY_SPECTRUM_LINEAR_LINEAR]
    );
    assert_eq!(
        table.ch_energies,
        vec![1.0e5, 2.0e5, 1.0e3, 2.0e3, 3.0e3, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        table.ch_intensity_cdf,
        vec![0.25, 1.0, 0.0, 0.4, 1.0, 4.0e-4, 4.0e-4, 8.0e-4]
    );
}
