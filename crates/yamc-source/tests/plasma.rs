//! The sources made from a plasma. The plasma shapes, the emission and its
//! sampling have their own tests in `fusion_neutron_utils`.

use std::f64::consts::{PI, TAU};

use rand::rngs::StdRng;
use rand::SeedableRng;
use yamc_source::plasma::{
    fusion_neutron_fractions, fusion_neutron_mean_energy, fusion_neutron_rate,
    fusion_neutron_spectrum, neutron_source_density, Plasma, PlasmaShape, Profile, Reaction,
    StellaratorShape, TokamakShape,
};
use yamc_source::source::{Source, SourceEnergyDistribution, SourceSpatialDistribution};

fn tokamak() -> PlasmaShape {
    TokamakShape::new(906.0, 292.258, 1.557, 0.27, 44.789, 30.0)
        .unwrap()
        .into()
}

/// A rotating ellipse.
fn stellarator() -> PlasmaShape {
    StellaratorShape::new(
        5,
        vec![[0, 0, 0], [1, 1, 0], [1, 1, 1], [1, -1, -1]],
        vec![600.0, 150.0, 50.0, 50.0],
        vec![[1, -1, 0], [1, -1, 1], [1, 1, -1]],
        vec![150.0, -50.0, 50.0],
    )
    .unwrap()
    .into()
}

fn plasma(shape: PlasmaShape) -> Plasma {
    Plasma {
        shape,
        ion_density: Profile::pedestal(1.09e20, 1.0, 2.0, 0.8, 1.09e20, 3.0e19).unwrap(),
        ion_temperature: Profile::pedestal(45.9e3, 8.06, 6.0, 0.8, 6.09e3, 0.1e3).unwrap(),
        deuterium_fraction: 0.5,
        tritium_fraction: 0.5,
        start_angle: 0.0,
        rotation_angle: TAU,
    }
}

#[test]
fn each_shell_is_a_source_for_each_reaction() {
    for (shape, shells) in [(tokamak(), 200), (stellarator(), 50)] {
        let sources = plasma(shape.clone()).sources().unwrap();
        assert_eq!(sources.len(), 3 * shells);
        let total: f64 = sources.iter().map(|s| s.strength).sum();
        assert!((total - 1.0).abs() < 1e-12, "{total}");
        // D-T, then D-D, then T-T, from the axis outwards
        let share = |i: usize| -> f64 {
            let of_reaction = &sources[i * shells..(i + 1) * shells];
            for (k, source) in of_reaction.iter().enumerate() {
                let SourceSpatialDistribution::FluxShell(shell) = &source.space else {
                    panic!("not a flux shell")
                };
                assert_eq!(shell.shape(), &shape);
                assert!((shell.rho()[0] - k as f64 / shells as f64).abs() < 1e-12);
            }
            of_reaction.iter().map(|s| s.strength).sum()
        };
        let [dt, dd, tt] = [0, 1, 2].map(share);
        assert!(dt > 0.98 && (0.003..0.01).contains(&dd) && (0.005..0.01).contains(&tt));
    }
}

#[test]
fn neutrons_have_the_spectrum_of_their_reaction() {
    let mean = |source: &Source| match &source.energy {
        SourceEnergyDistribution::NeutronPeak(p) => p.mean(),
        SourceEnergyDistribution::Tabular(t) => {
            // T-T neutrons share their energy, so they are spread up to 9.4 MeV and more
            assert!(t.energies()[t.energies().len() - 1] > 9.4e6);
            0.0
        }
        other => panic!("{other:?}"),
    };
    let sources = plasma(tokamak()).sources().unwrap();
    for (i, source) in sources.iter().enumerate() {
        let (low, high) = [(14.03e6, 14.11e6), (2.44e6, 2.57e6), (0.0, 0.0)][i / 200];
        assert!((low..=high).contains(&mean(source)), "{}", mean(source));
    }
    // The peak is higher in the hot core than at the edge
    assert!(mean(&sources[0]) > mean(&sources[199]));

    let fuelled = |deuterium_fraction: f64| {
        let plasma = Plasma {
            deuterium_fraction,
            tritium_fraction: 1.0 - deuterium_fraction,
            ..plasma(tokamak())
        };
        plasma.sources().unwrap()
    };
    assert!(fuelled(1.0)
        .iter()
        .all(|s| mean(s) < 3.0e6 && mean(s) > 2.0e6));
    assert!(fuelled(0.0).iter().all(|s| mean(s) == 0.0));
}

#[test]
fn particles_are_born_in_the_plasma() {
    let sector = Plasma {
        start_angle: 0.5,
        rotation_angle: -PI / 4.0,
        ..plasma(tokamak())
    };
    let mut rng = StdRng::seed_from_u64(1);
    for source in sector.sources().unwrap() {
        for _ in 0..20 {
            let [x, y, z] = source.space.sample(&mut rng);
            let angle = y.atan2(x);
            assert!((0.5 - PI / 4.0..=0.5).contains(&angle), "{angle}");
            // The plasma is raised by 30 cm
            assert!((z - 30.0).abs() < 1.557 * 292.258, "{z}");
            assert!((x.hypot(y) - 906.0).abs() < 292.258 + 44.789);
            assert!(source.energy.sample(&mut rng) > 0.0);
        }
    }
}

#[test]
fn a_source_read_from_a_model_file_samples_the_same() {
    for shape in [tokamak(), stellarator()] {
        let sources = plasma(shape).sources().unwrap();
        for source in [&sources[0], &sources[sources.len() - 20]] {
            let json = serde_json::to_string(source).unwrap();
            let read: Source = serde_json::from_str(&json).unwrap();
            let (mut a, mut b) = (StdRng::seed_from_u64(5), StdRng::seed_from_u64(5));
            for _ in 0..100 {
                assert_eq!(source.space.sample(&mut a), read.space.sample(&mut b));
                let (e, f) = (source.energy.sample(&mut a), read.energy.sample(&mut b));
                assert!((e - f).abs() < 1e-9 * e, "{e} {f}");
            }
        }
    }
}

#[test]
fn a_tabulated_energy_has_a_group_between_each_two_energies() {
    let energy = fusion_neutron_spectrum(20.0e3, Reaction::TT).unwrap();
    let (boundaries, values) = energy.groups();
    assert_eq!(boundaries.len(), values.len() + 1);
    assert!((values.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(energy.max_energy(), boundaries[boundaries.len() - 1]);
    assert!(energy.check().is_ok());
}

#[test]
fn a_neutron_peak_has_groups_with_its_mean_and_width() {
    let energy = fusion_neutron_spectrum(20.0e3, Reaction::DT).unwrap();
    let SourceEnergyDistribution::NeutronPeak(peak) = &energy else {
        panic!("{energy:?}")
    };
    let (boundaries, values) = energy.groups();
    assert_eq!(boundaries.len(), values.len() + 1);
    let moment = |f: &dyn Fn(f64) -> f64| -> f64 {
        let groups = boundaries.windows(2).zip(&values);
        let sum: f64 = groups.map(|(w, v)| v * f(0.5 * (w[0] + w[1]))).sum();
        sum / values.iter().sum::<f64>()
    };
    let (mean, sd) = (peak.mean(), peak.std_dev());
    assert!((moment(&|e| e) - mean).abs() < 1e-6 * sd);
    assert!((moment(&|e| ((e - mean) / sd).powi(2)) - 1.0).abs() < 1e-5);
    // A Gaussian has none of this skewness
    let skewness = moment(&|e| ((e - mean) / sd).powi(3));
    assert!((skewness / (1.5 * sd / mean) - 1.0).abs() < 0.01);
    assert_eq!(energy.max_energy(), mean);
    assert!(energy.check().is_ok());
}

#[test]
fn neutron_source_density_counts_neutrons() {
    // Table VIII of Bosch and Hale gives 4.330e-16 cm^3/s for D-T at 20 keV
    let dt = neutron_source_density(1.0e40, 20.0e3, Reaction::DT).unwrap();
    assert!((dt / (1.0e40 * 4.330e-22) - 1.0).abs() < 1e-3, "{dt}");
    assert_eq!(neutron_source_density(1.0e40, 0.0, Reaction::DT), Ok(0.0));
    assert!(neutron_source_density(1.0e40, -1.0, Reaction::DT).is_err());
}

#[test]
fn plasmas_outside_the_fits_are_refused() {
    let hot = Plasma {
        ion_temperature: Profile::parabolic(150.0e3, 1.0).unwrap(),
        ..plasma(tokamak())
    };
    assert!(hot.sources().unwrap_err().contains("100 keV"));
    for ion_temperature in [0.0, 100.1e3, f64::NAN] {
        assert!(fusion_neutron_spectrum(ion_temperature, Reaction::DT).is_err());
    }
    let cold = Plasma {
        ion_temperature: Profile::parabolic(0.0, 1.0).unwrap(),
        ..plasma(tokamak())
    };
    assert!(cold.sources().unwrap_err().contains("emits no neutrons"));
}

/// The rate, mean energy and shares of a fuel agree with the plasma source made of
/// that fuel at one temperature.
#[test]
fn rates_of_a_fuel_match_a_uniform_plasma() {
    let fuel = [0.4, 0.6];
    let ion_temperature = 20.0e3;
    let fractions = fusion_neutron_fractions(ion_temperature, fuel).unwrap();
    assert!((fractions.iter().map(|(_, f)| f).sum::<f64>() - 1.0).abs() < 1e-14);

    // Neutrons over all reactions, and the share of each
    let pairs = |reaction| match reaction {
        Reaction::DT => fuel[0] * fuel[1],
        Reaction::TT => fuel[1] * fuel[1] / 2.0,
        _ => fuel[0] * fuel[0] / 2.0,
    };
    let density = |reaction| {
        neutron_source_density(1e40 * pairs(reaction), ion_temperature, reaction).unwrap()
    };
    let total: f64 = fractions.iter().map(|(r, _)| density(*r)).sum();
    for (reaction, fraction) in fractions {
        assert!((density(reaction) / total - fraction).abs() < 1e-12);
    }

    let mean = fusion_neutron_mean_energy(ion_temperature, fuel).unwrap();
    assert!(mean > 13.9e6 && mean < 14.07e6, "{mean}");
    let rate = fusion_neutron_rate(1.0e6, ion_temperature, fuel).unwrap();
    assert!((rate * 17.59e6 * 1.602176634e-19 / 1.0e6 - 1.0).abs() < 0.02);
}
