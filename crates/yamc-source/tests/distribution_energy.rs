mod tests {
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use yamc_source::distribution::energy::*;

    #[test]
    fn test_discrete_construction() {
        let dist = Discrete::new(vec![1.0, 2.0, 3.0], vec![0.2, 0.3, 0.5]).unwrap();
        assert_eq!(dist.energies().len(), 3);
        assert_eq!(dist.energies(), &[1.0, 2.0, 3.0]);
        assert_eq!(dist.probabilities(), &[0.2, 0.3, 0.5]);
    }

    #[test]
    fn test_discrete_validation_empty() {
        // Empty energies
        let result = Discrete::new(vec![], vec![]);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "Energies vector cannot be empty");
    }

    #[test]
    fn test_discrete_validation_mismatched() {
        // Mismatched lengths
        let result = Discrete::new(vec![1.0], vec![0.5, 0.5]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("must have same length"));
    }

    #[test]
    fn test_discrete_validation_negative() {
        // Negative probabilities
        let result = Discrete::new(vec![1.0], vec![-0.5]);
        assert!(result.is_err());
        assert_eq!(
            result.unwrap_err(),
            "Discrete probabilities[0] is -0.5: probabilities cannot be negative"
        );
    }

    #[test]
    fn test_discrete_validation_all_zero() {
        // All zero probabilities
        let result = Discrete::new(vec![1.0, 2.0], vec![0.0, 0.0]);
        assert!(result.is_err());
        assert_eq!(
            result.unwrap_err(),
            "At least one probability must be non-zero"
        );
    }

    #[test]
    fn test_discrete_sampling_single_energy() {
        let mut rng = StdRng::seed_from_u64(1);
        let dist = Discrete::new(vec![14.06e6], vec![1.0]).unwrap();

        for _ in 0..100 {
            assert_eq!(dist.sample(&mut rng), 14.06e6);
        }
    }

    #[test]
    fn test_discrete_sampling_distribution() {
        let mut rng = StdRng::seed_from_u64(1);
        let dist = Discrete::new(vec![1.0, 2.0, 3.0], vec![0.5, 0.3, 0.2]).unwrap();

        // Sample many times and check distribution
        let mut counts = std::collections::HashMap::new();
        let n_samples = 100000;

        for _ in 0..n_samples {
            let energy = dist.sample(&mut rng);
            *counts.entry(energy.to_bits()).or_insert(0) += 1;
        }

        // Check approximate probabilities (within 1%)
        let tol = 0.01;
        let ratio1 = counts[&1.0f64.to_bits()] as f64 / n_samples as f64;
        let ratio2 = counts[&2.0f64.to_bits()] as f64 / n_samples as f64;
        let ratio3 = counts[&3.0f64.to_bits()] as f64 / n_samples as f64;

        assert!((ratio1 - 0.5).abs() < tol, "Expected ~0.5, got {}", ratio1);
        assert!((ratio2 - 0.3).abs() < tol, "Expected ~0.3, got {}", ratio2);
        assert!((ratio3 - 0.2).abs() < tol, "Expected ~0.2, got {}", ratio3);
    }

    #[test]
    fn test_normalization() {
        let mut rng = StdRng::seed_from_u64(1);
        // Probabilities don't sum to 1 - should auto-normalize
        let dist = Discrete::new(vec![1.0, 2.0], vec![2.0, 8.0]).unwrap();

        let mut counts = std::collections::HashMap::new();
        let n_samples = 10000;

        for _ in 0..n_samples {
            let energy = dist.sample(&mut rng);
            *counts.entry(energy.to_bits()).or_insert(0) += 1;
        }

        // Should still be 20% / 80% split
        let ratio1 = counts[&1.0f64.to_bits()] as f64 / n_samples as f64;
        let ratio2 = counts[&2.0f64.to_bits()] as f64 / n_samples as f64;
        assert!((ratio1 - 0.2).abs() < 0.02, "Expected ~0.2, got {}", ratio1);
        assert!((ratio2 - 0.8).abs() < 0.02, "Expected ~0.8, got {}", ratio2);
    }

    #[test]
    fn test_two_energy_distribution() {
        let mut rng = StdRng::seed_from_u64(42);
        // Test D-D and D-T fusion neutrons
        let dist = Discrete::new(vec![2.5e6, 14.06e6], vec![0.1, 0.9]).unwrap();

        let mut count_25 = 0;
        let mut count_1406 = 0;
        let n_samples = 10000;

        for _ in 0..n_samples {
            let energy = dist.sample(&mut rng);
            if (energy - 2.5e6).abs() < 1e3 {
                count_25 += 1;
            } else if (energy - 14.06e6).abs() < 1e3 {
                count_1406 += 1;
            }
        }

        let ratio_25 = count_25 as f64 / n_samples as f64;
        let ratio_1406 = count_1406 as f64 / n_samples as f64;

        assert!(
            (ratio_25 - 0.1).abs() < 0.02,
            "Expected ~0.1, got {}",
            ratio_25
        );
        assert!(
            (ratio_1406 - 0.9).abs() < 0.02,
            "Expected ~0.9, got {}",
            ratio_1406
        );
    }

    #[test]
    fn test_uniform_construction() {
        let dist = Uniform::new(1e6, 20e6).unwrap();
        assert_eq!(dist.a(), 1e6);
        assert_eq!(dist.b(), 20e6);
    }

    #[test]
    fn test_uniform_validation_invalid_bounds() {
        // a >= b should fail
        let result = Uniform::new(10.0, 5.0);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .contains("Lower bound must be less than upper bound"));

        // a == b should also fail
        let result = Uniform::new(5.0, 5.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_uniform_sampling_range() {
        let mut rng = StdRng::seed_from_u64(1);
        let dist = Uniform::new(1e6, 20e6).unwrap();

        // Sample many times and verify all samples are within bounds
        for _ in 0..1000 {
            let energy = dist.sample(&mut rng);
            assert!(energy >= 1e6, "Sample {} below lower bound", energy);
            assert!(energy <= 20e6, "Sample {} above upper bound", energy);
        }
    }

    #[test]
    fn test_uniform_sampling_distribution() {
        let mut rng = StdRng::seed_from_u64(42);
        let dist = Uniform::new(0.0, 10.0).unwrap();

        // Sample many times and check mean and distribution
        let n_samples = 100000;
        let mut sum = 0.0;
        let mut samples = Vec::new();

        for _ in 0..n_samples {
            let energy = dist.sample(&mut rng);
            sum += energy;
            samples.push(energy);
        }

        // Check mean (should be ~5.0 for uniform [0, 10])
        let mean = sum / n_samples as f64;
        assert!(
            (mean - 5.0).abs() < 0.05,
            "Expected mean ~5.0, got {}",
            mean
        );

        // Check that samples are well distributed across range
        let mut bins = [0; 10];
        for sample in samples {
            let bin = (sample as usize).min(9);
            bins[bin] += 1;
        }

        // Each bin should have roughly 10% of samples
        for (i, &count) in bins.iter().enumerate() {
            let ratio = count as f64 / n_samples as f64;
            assert!(
                (ratio - 0.1).abs() < 0.01,
                "Bin {} has ratio {}, expected ~0.1",
                i,
                ratio
            );
        }
    }

    #[test]
    fn test_uniform_example() {
        let mut rng = StdRng::seed_from_u64(123);
        // Example: Uniform(1 MeV, 20 MeV)
        let dist = Uniform::new(1e6, 20e6).unwrap();

        // Verify all samples are in range
        for _ in 0..1000 {
            let energy = dist.sample(&mut rng);
            assert!((1e6..=20e6).contains(&energy));
        }
    }

    // --- Normal distribution tests ---

    #[test]
    fn test_normal_construction() {
        let dist = Normal::new(14.06e6, 0.1e6).unwrap();
        assert_eq!(dist.mean_val(), 14.06e6);
        assert_eq!(dist.standard_deviation(), 0.1e6);
    }

    #[test]
    fn test_normal_validation_zero_standard_deviation() {
        let result = Normal::new(14.06e6, 0.0);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("positive"));
    }

    #[test]
    fn test_normal_validation_negative_standard_deviation() {
        let result = Normal::new(14.06e6, -1.0);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("positive"));
    }

    #[test]
    fn test_normal_sampling_mean() {
        let mut rng = StdRng::seed_from_u64(42);
        let mean = 14.06e6;
        let standard_deviation = 0.1e6;
        let dist = Normal::new(mean, standard_deviation).unwrap();

        let n_samples = 100_000;
        let mut sum = 0.0;
        for _ in 0..n_samples {
            sum += dist.sample(&mut rng);
        }
        let sample_mean = sum / n_samples as f64;

        // Mean should be close to 14.06 MeV (within 0.1%)
        let rel_err = (sample_mean - mean).abs() / mean;
        assert!(
            rel_err < 0.001,
            "Sample mean {} differs from expected {} by {:.4}%",
            sample_mean,
            mean,
            rel_err * 100.0
        );
    }

    #[test]
    fn test_normal_sampling_standard_deviation() {
        let mut rng = StdRng::seed_from_u64(42);
        let mean = 14.06e6;
        let standard_deviation = 0.1e6;
        let dist = Normal::new(mean, standard_deviation).unwrap();

        let n_samples = 100_000;
        let mut samples = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            samples.push(dist.sample(&mut rng));
        }
        let sample_mean: f64 = samples.iter().sum::<f64>() / n_samples as f64;
        let variance: f64 = samples
            .iter()
            .map(|s| (s - sample_mean).powi(2))
            .sum::<f64>()
            / (n_samples - 1) as f64;
        let sample_std = variance.sqrt();

        // Std dev should be close to 0.1 MeV (within 2%)
        let rel_err = (sample_std - standard_deviation).abs() / standard_deviation;
        assert!(
            rel_err < 0.02,
            "Sample standard_deviation {} differs from expected {} by {:.4}%",
            sample_std,
            standard_deviation,
            rel_err * 100.0
        );
    }

    #[test]
    fn test_normal_deterministic_with_seed() {
        let dist = Normal::new(14.06e6, 0.1e6).unwrap();

        let mut rng1 = StdRng::seed_from_u64(123);
        let mut rng2 = StdRng::seed_from_u64(123);

        for _ in 0..100 {
            assert_eq!(dist.sample(&mut rng1), dist.sample(&mut rng2));
        }
    }

    // --- fusion_neutron_spectrum() -------------------------------------------

    /// The reactions, with the neutron energy for reactants at rest (eV) and the
    /// mass of the other product (amu). The energy is from relativistic two-body
    /// kinematics with the nuclear masses of AME2020.
    const FUSION: [(FusionReactants, f64, f64); 2] = [
        (FusionReactants::DD, 2.44872e6, 3.014_932),
        (FusionReactants::DT, 14.0284e6, 4.001_506),
    ];

    /// The peak (mean, standard deviation) at an ion temperature in eV.
    fn peak(ion_temp: f64, reactants: FusionReactants) -> (f64, f64) {
        let peak = fusion_neutron_spectrum(ion_temp, reactants).unwrap();
        (peak.mean_val(), peak.standard_deviation())
    }

    /// In a cold plasma the neutron has its energy for reactants at rest, spread by
    /// the motion of the centre of mass alone. That is a Gaussian with a variance of
    /// `2 m_n E T / (m_n + m)` (H. Brysk, Plasma Phys. 15 (1973) 611), which leaves
    /// out relativity, worth 0.16 % for DT.
    #[test]
    fn a_cold_plasma_has_the_peak_of_classical_kinematics() {
        const NEUTRON: f64 = 1.008_665;
        for (reactants, at_rest, other) in FUSION {
            let (mean, width) = peak(1.0, reactants);
            assert!(
                (mean - at_rest).abs() < 200.0,
                "{reactants:?}: {mean} eV, not {at_rest}"
            );
            let classical = (2.0 * NEUTRON * at_rest / (NEUTRON + other)).sqrt();
            assert!(
                (width / classical - 1.0).abs() < 2e-3,
                "{reactants:?}: {width} eV wide, not {classical}"
            );
        }
    }

    /// The shifts at 10 keV, from table III of Ballabio et al.
    #[test]
    fn the_peak_is_shifted_as_published() {
        for ((reactants, at_rest, _), shift) in FUSION.into_iter().zip([32.95e3, 34.84e3]) {
            let (mean, _) = peak(10.0e3, reactants);
            assert!(
                (mean - at_rest - shift).abs() < 1.0e3,
                "{reactants:?}: shifted by {} eV, not {shift}",
                mean - at_rest
            );
        }
    }

    /// Heating the plasma moves the peak up and widens it, all the way to 100 keV.
    /// The fits of the two tables meet at 40 keV, where they differ by less than
    /// 0.3 keV in the mean and 0.02 % in the width.
    #[test]
    fn a_hotter_plasma_has_a_higher_and_wider_peak() {
        for (reactants, _, _) in FUSION {
            let peaks: Vec<_> = (1..=200)
                .map(|i| peak(500.0 * i as f64, reactants))
                .collect();
            for (i, pair) in peaks.windows(2).enumerate() {
                assert!(
                    pair[1].0 > pair[0].0 && pair[1].1 > pair[0].1,
                    "{reactants:?} above {} eV: {pair:?}",
                    500 * (i + 1)
                );
            }

            let (below, above) = (peak(40.0e3, reactants), peak(40.0e3 + 1e-3, reactants));
            assert!(
                (above.0 - below.0).abs() < 300.0,
                "{reactants:?}: {below:?} {above:?}"
            );
            assert!(
                (above.1 / below.1 - 1.0).abs() < 2e-4,
                "{reactants:?}: {below:?} {above:?}"
            );
        }
    }

    #[test]
    fn an_ion_temperature_outside_the_fits_is_refused() {
        for ion_temp in [-10.0e3, 0.0, 100.1e3, f64::NAN] {
            let refused = fusion_neutron_spectrum(ion_temp, FusionReactants::DT);
            assert!(refused.is_err(), "{ion_temp} eV");
        }
        assert!(fusion_neutron_spectrum(100.0e3, FusionReactants::DT).is_ok());
    }

    // --- Histogram -----------------------------------------------------------

    #[test]
    fn test_histogram_construction() {
        let dist = Histogram::new(vec![0.0, 1e6, 20e6], vec![0.3, 0.7]).unwrap();
        assert_eq!(dist.boundaries(), &[0.0, 1e6, 20e6]);
        assert_eq!(dist.probabilities(), &[0.3, 0.7]);
    }

    #[test]
    fn test_histogram_validation_boundary_count() {
        // boundaries must be exactly one longer than probabilities
        assert!(Histogram::new(vec![0.0, 1e6], vec![0.3, 0.7]).is_err());
        assert!(Histogram::new(vec![0.0, 1e6, 20e6], vec![1.0]).is_err());
    }

    #[test]
    fn test_histogram_validation_non_ascending() {
        assert!(Histogram::new(vec![0.0, 20e6, 1e6], vec![0.5, 0.5]).is_err());
        // equal edges (zero-width bin) are rejected too
        assert!(Histogram::new(vec![0.0, 1e6, 1e6], vec![0.5, 0.5]).is_err());
    }

    #[test]
    fn test_histogram_validation_negative_and_all_zero() {
        assert!(Histogram::new(vec![0.0, 1e6, 2e6], vec![-0.5, 1.0]).is_err());
        assert!(Histogram::new(vec![0.0, 1e6, 2e6], vec![0.0, 0.0]).is_err());
        assert!(Histogram::new(vec![], vec![]).is_err());
    }

    #[test]
    fn test_histogram_sampling_in_range() {
        let mut rng = StdRng::seed_from_u64(42);
        let dist = Histogram::new(vec![0.0, 1e6, 20e6], vec![0.3, 0.7]).unwrap();
        for _ in 0..10000 {
            let e = dist.sample(&mut rng);
            assert!((0.0..=20e6).contains(&e), "sample {e} out of range");
        }
    }

    #[test]
    fn test_histogram_sampling_mass_per_bin() {
        // Per-bin probability MASS: ~30% of samples land in the first bin even
        // though it is far narrower than the second.
        let mut rng = StdRng::seed_from_u64(7);
        let dist = Histogram::new(vec![0.0, 1e6, 20e6], vec![0.3, 0.7]).unwrap();
        let n = 200_000;
        let low = (0..n).filter(|_| dist.sample(&mut rng) < 1e6).count();
        let frac_low = low as f64 / n as f64;
        assert!(
            (frac_low - 0.3).abs() < 0.01,
            "fraction in low bin {frac_low} not ~0.3"
        );
    }

    #[test]
    fn test_histogram_auto_normalizes() {
        // Unnormalized weights [3, 7] behave identically to [0.3, 0.7].
        let mut rng = StdRng::seed_from_u64(123);
        let dist = Histogram::new(vec![0.0, 1e6, 20e6], vec![3.0, 7.0]).unwrap();
        let n = 200_000;
        let low = (0..n).filter(|_| dist.sample(&mut rng) < 1e6).count();
        let frac_low = low as f64 / n as f64;
        assert!(
            (frac_low - 0.3).abs() < 0.01,
            "auto-normalize failed: low fraction {frac_low}"
        );
    }

    #[test]
    fn a_non_finite_histogram_edge_is_refused() {
        // `w[1] <= w[0]` is false for a NaN, so the ascending check says
        // nothing about one and a NaN edge would reach the multigroup collapse,
        // where it produces a NaN group average and an inventory of NaNs with
        // no error anywhere along the way.
        assert!(Histogram::new(vec![0.0, f64::NAN, 2e7], vec![0.5, 0.5]).is_err());
        assert!(Histogram::new(vec![0.0, 1e6, f64::INFINITY], vec![0.5, 0.5]).is_err());
        assert!(Histogram::new(vec![f64::NEG_INFINITY, 1e6, 2e7], vec![0.5, 0.5]).is_err());
        // Same hole on the other array: `p < 0.0` is false for a NaN too.
        assert!(Histogram::new(vec![0.0, 1e6, 2e7], vec![0.5, f64::NAN]).is_err());
        assert!(Histogram::new(vec![0.0, 1e6, 2e7], vec![0.5, f64::INFINITY]).is_err());
    }
}
