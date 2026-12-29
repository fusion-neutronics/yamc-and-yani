use super::*;
use crate::gpu::dispatch::gpu_window_refusal;

/// Neutron windows over two voxels, with every setting the kernel
/// cannot play turned on, as generation makes them.
fn generated_windows() -> crate::variance_reduction::WeightWindowBounds {
    crate::variance_reduction::WeightWindowBounds {
        mesh: yamc_tallies::RegularRectangularMesh::new([0.0; 3], [2.0, 1.0, 1.0], [2, 1, 1]),
        particle: ParticleType::Neutron,
        energy_bins: Some(vec![0.0, 1.0e6, 2.0e7]),
        lower_bounds: vec![0.1, -1.0, 1.0, 0.01],
        upper_bounds: vec![0.5, -1.0, 5.0, 0.05],
        survival_factor: 3.0,
        max_split: 10,
        weight_floor: 1e-38,
        checks: None,
        crossing_factor: crate::variance_reduction::DEFAULT_CROSSING_FACTOR,
        interpolated: true,
        scatter_aim: true,
        direction_lobes: Some(vec![
            Some(crate::variance_reduction::DirectionLobe {
                mean: [0.0, 0.0, 1.0],
                concentration: 4.0,
                scale: 2.0,
                share: 0.5,
            }),
            None,
            None,
            None,
        ]),
    }
}

#[test]
fn gpu_windows_name_each_setting_the_kernel_cannot_play() {
    use crate::options::TrackingMode;
    let mut w = generated_windows();
    let refusal = |w: &crate::variance_reduction::WeightWindowBounds| {
        gpu_window_refusal(w, TrackingMode::Surface).unwrap_or_default()
    };
    // Generated windows are played as they are: checked on entering a
    // voxel too, blended and with lobes. Aimed scatters are not refused,
    // as the GPU scatters unaimed.
    assert!(w.checks_for(TrackingMode::Surface).entry);
    assert!(w.interpolated && w.direction_lobes.is_some() && w.scatter_aim);
    assert_eq!(gpu_window_refusal(&w, TrackingMode::Surface), None);
    // Checks on leaving a voxel, or none at collisions, are not played.
    for (collision, exit) in [(true, true), (false, false)] {
        let mut x = w.clone();
        x.checks = Some(crate::variance_reduction::WindowChecks {
            collision,
            entry: true,
            exit,
        });
        assert!(refusal(&x).contains("windows.checks"), "{}", refusal(&x));
    }
    // Under delta tracking the default checks are at collisions already.
    let mut d = w.clone();
    d.checks = None;
    assert_eq!(gpu_window_refusal(&d, TrackingMode::Woodcock), None);
    w.particle = ParticleType::Photon;
    assert_eq!(gpu_window_refusal(&w, TrackingMode::Surface), None);
}

#[test]
fn gpu_windows_pack_as_the_kernel_reads_them() {
    use yamc_gpu::neutron::variance_reduction as vrk;
    let geometry = crate::geometry::Geometry::new(Vec::new(), Vec::new()).unwrap();
    let mut model = Model::new(geometry, Vec::new(), Vec::new());
    for (interpolated, lobes) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut w = generated_windows();
        w.checks = Some(crate::variance_reduction::WindowChecks::COLLISIONS);
        w.interpolated = interpolated;
        if !lobes {
            w.direction_lobes = None;
        }
        model.variance_reduction = vec![
            crate::variance_reduction::VarianceReduction::WeightWindowBounds(Box::new(w.clone())),
        ];
        let p = vr_inputs(&model).params;
        assert!(p[vrk::VR_SURVIVAL_ON] == 0.0 && p[vrk::VR_WW_ON] == 1.0);
        // Each (position, direction, energy) gets the window the CPU
        // gives it.
        for (pos, energy) in [
            ([0.5, 0.5, 0.5], 1.0e3),
            ([1.5, 0.5, 0.5], 1.0e3),
            ([0.5, 0.5, 0.5], 5.0e6),
            ([0.8, 0.5, 0.5], 5.0e6),
            ([1.1, 0.5, 0.5], 5.0e6),
            ([1.5, 0.5, 0.5], 5.0e6),
            ([2.5, 0.5, 0.5], 5.0e6),
            ([0.5, 0.5, 0.5], 3.0e7),
        ] {
            for dir in [[0.0, 0.0, 1.0], [0.0, 0.6, 0.8], [0.0, 0.0, -1.0]] {
                let gpu = vrk::window_bin(&p, pos, energy)
                    .and_then(|bin| vrk::window_bounds(&p, bin, pos, dir));
                let cpu = w
                    .locate(pos, energy)
                    .and_then(|bin| w.bounds_toward(bin, pos, dir));
                match (gpu, cpu) {
                    (None, None) => {}
                    (Some(g), Some(c)) => assert!(
                        (g.0 / c.0 - 1.0).abs() < 1e-14 && (g.1 / c.1 - 1.0).abs() < 1e-14,
                        "{pos:?} {dir:?} {energy}: {g:?} {c:?}"
                    ),
                    _ => panic!("{pos:?} {dir:?} {energy}: {gpu:?} {cpu:?}"),
                }
                let Some((lower, upper)) = gpu else { continue };
                for weight in [1.0e-40, 0.005, 0.05, 0.3, 3.0, 40.0] {
                    let want = if weight < w.weight_floor {
                        vrk::WindowAction::Roulette(w.weight_floor)
                    } else if weight > upper {
                        let n = ((weight / upper).ceil() as u32).min(w.max_split);
                        vrk::WindowAction::Split(n)
                    } else if weight <= lower {
                        vrk::WindowAction::Roulette(
                            (weight * w.max_split as f64).min(w.survival_factor * lower),
                        )
                    } else {
                        vrk::WindowAction::Leave
                    };
                    assert_eq!(
                        vrk::window_action(
                            &p,
                            vrk::WindowCheck::Collision,
                            pos,
                            dir,
                            energy,
                            weight,
                            0
                        ),
                        want,
                        "{pos:?} {dir:?} {energy} {weight}"
                    );
                }
            }
        }
    }
    // Survival biasing beside them keeps its slots.
    model
        .variance_reduction
        .push(crate::variance_reduction::VarianceReduction::SurvivalBiasing(Default::default()));
    let p = vr_inputs(&model).params;
    assert!(p[vrk::VR_SURVIVAL_ON] == 1.0 && p[vrk::VR_WW_ON] == 1.0);
}

/// Along random flights the packed windows stop where the CPU's own
/// `next_crossing_check` does, against the same bin, in material and in
/// voids, blended or not.
#[test]
fn gpu_window_stops_are_the_cpus() {
    use yamc_gpu::neutron::variance_reduction as vrk;
    let mut w = generated_windows();
    w.mesh =
        yamc_tallies::RegularRectangularMesh::new([-1.0, 0.0, 2.0], [3.0, 3.0, 4.0], [4, 3, 2]);
    w.lower_bounds = (0..48)
        .map(|b| 10f64.powf(-0.7 * (b % 24) as f64 - (b / 24) as f64))
        .collect();
    w.lower_bounds[7] = -1.0;
    w.upper_bounds = w
        .lower_bounds
        .iter()
        .map(|l| if *l < 0.0 { *l } else { 5.0 * l })
        .collect();
    let lobe = generated_windows().direction_lobes.unwrap()[0];
    w.direction_lobes = Some((0..48).map(|b| lobe.filter(|_| b % 3 == 1)).collect());
    let geometry = crate::geometry::Geometry::new(Vec::new(), Vec::new()).unwrap();
    let mut model = Model::new(geometry, Vec::new(), Vec::new());
    for interpolated in [false, true] {
        w.interpolated = interpolated;
        model.variance_reduction = vec![
            crate::variance_reduction::VarianceReduction::WeightWindowBounds(Box::new(w.clone())),
        ];
        let p = vr_inputs(&model).params;
        let mut stops = 0;
        for i in 0..5000u32 {
            let u = |k: f64| (f64::from(i) * k).fract();
            let mu = 2.0 * u(0.754_877_666) - 1.0;
            let (r, phi) = (
                (1.0 - mu * mu).sqrt(),
                std::f64::consts::TAU * u(0.569_840_29),
            );
            let pos = [
                4.4 * u(0.819_172_513) - 1.2,
                3.4 * u(0.671_043_606) - 0.2,
                2.4 * u(0.549_700_477) + 1.8,
            ];
            let dir = [r * phi.cos(), r * phi.sin(), mu];
            let energy = 2.1e7 * u(0.450_350_2);
            let weight = 10f64.powf(2.0 - 18.0 * u(0.380_277_57));
            let length = 0.1 + 5.0 * u(0.290_163_21);
            let split = i % 3 != 0;
            let gpu = vrk::next_window_stop(&p, pos, dir, energy, weight, length, split);
            let cpu = w.next_crossing_check(pos, dir, energy, weight, length, split);
            match (gpu, cpu) {
                (None, None) => {}
                (Some((distance, bin)), Some(c)) => {
                    stops += 1;
                    assert_eq!(Some(bin), c.entered, "{pos:?} {dir:?}");
                    assert!((distance - c.distance).abs() < 1e-7, "{distance} {c:?}");
                }
                _ => panic!("{pos:?} {dir:?} {energy} {weight}: {gpu:?} {cpu:?}"),
            }
        }
        assert!(stops > 500, "only {stops} flights stopped");
    }
}
