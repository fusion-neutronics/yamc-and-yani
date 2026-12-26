//! Acceptance test: a model whose source list mixes a neutron
//! source and a photon source.
//!
//! Each history is one source particle, drawn by source strength. The GPU runs
//! the neutron share through the COUPLED kernel (which also emits secondary
//! photons -- the CPU auto-enables this for any photon-source model), and the
//! photon pass transports both those neutron-induced secondaries and the primary
//! photon source, folding everything per source particle.
//!
//! The GPU result must match the CPU mixed-source run statistically (PCG-32 vs
//! 64-bit RNG => parity within MC error, not bit-exact). We check three tally
//! routings: a neutron-filtered flux (neutron pass only), a photon-filtered flux
//! (primary source + neutron-induced secondaries), and an unfiltered flux (the
//! all-particle SUM = the "dual" path). The photon-filtered flux exceeds the
//! pure-photon-source flux precisely because of those secondaries. Self-skips
//! without the Fe data or an f64 GPU adapter.

#![cfg(all(feature = "gpu", not(target_os = "macos")))]

use crate::common::setup::{coupled_iron, point_neutrons, point_photons, sphere_geometry};
use std::sync::Arc;

use yamc::model::{Model, TransportSettings, Verbose};
use yamc_particle::particle::ParticleType;
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::particle_type::ParticleTypeFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::score::{FluxScore, Score};
use yamc_tallies::tally::Tally;

const SEED: u64 = 990_058;
const N_PER_BATCH: usize = 20_000;
const N_BATCHES: usize = 8;

fn data_present() -> bool {
    std::path::Path::new("tests/Fe56.arrow").exists()
        && std::path::Path::new("tests/Fe.arrow").exists()
}

fn flux_tally(cell_id: u32, particle: Option<ParticleType>) -> Arc<Tally> {
    let mut t = Tally::new();
    t.filters.push(Filter::Cell(CellFilter::from_id(cell_id)));
    if let Some(p) = particle {
        t.filters
            .push(Filter::ParticleType(ParticleTypeFilter::new(p)));
    }
    t.scores = vec![Score::Flux(FluxScore)];
    t.reset_accumulation();
    Arc::new(t)
}

/// Fe sphere with BOTH a 14 MeV neutron source and a 2 MeV photon source, equal
/// strength (so ~half the histories are neutrons, half photons). Returns the
/// model plus (neutron-flux, photon-flux, total-flux) tallies.
fn mixed_fe_sphere() -> (Model, Arc<Tally>, Arc<Tally>, Arc<Tally>, TransportSettings) {
    let material = coupled_iron();

    let cell_id = 1u32;
    let geometry = sphere_geometry(5.0, material);

    let neutron_src = point_neutrons(14.0e6);
    let photon_src = point_photons(2.0e6);

    let neutron_t = flux_tally(cell_id, Some(ParticleType::Neutron));
    let photon_t = flux_tally(cell_id, Some(ParticleType::Photon));
    let total_t = flux_tally(cell_id, None);

    let mut model = Model::new(
        geometry,
        vec![neutron_src, photon_src],
        vec![
            Arc::clone(&neutron_t),
            Arc::clone(&photon_t),
            Arc::clone(&total_t),
        ],
    );
    model.verbose = Verbose::silent();
    model.gpu_max_steps_per_particle = 5_000;
    model.photon_cutoff_energy = 1000.0;
    let settings = TransportSettings {
        total_particles: Some(N_PER_BATCH * N_BATCHES),
        seed: SEED,
        threads: Some(1),
        ..Default::default()
    };
    (model, neutron_t, photon_t, total_t, settings)
}

fn sum(t: &Arc<Tally>) -> f64 {
    t.get_mean().iter().sum()
}

#[test]
fn gpu_mixed_neutron_photon_source_matches_cpu() {
    if !data_present() {
        eprintln!("skipping gpu_mixed_neutron_photon_source_matches_cpu -- Fe data not found");
        return;
    }
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skipping -- no GPU with f64 compute available");
        return;
    }

    // CPU reference (the mixed source "just works": sample_source picks a source
    // by strength, then transports that particle with its own physics).
    let (mut cpu_m, cpu_n, cpu_p, cpu_tot, settings) = mixed_fe_sphere();
    cpu_m.simulate_transport(&settings).unwrap();
    let (cn, cp, ct) = (sum(&cpu_n), sum(&cpu_p), sum(&cpu_tot));

    // GPU mixed run (must not reject).
    let (mut gpu_m, gpu_n, gpu_p, gpu_tot, settings) = mixed_fe_sphere();
    yamc::gpu::run_on_gpu(&mut gpu_m, &settings)
        .expect("mixed neutron+photon GPU dispatch must succeed");
    let (gn, gp, gt) = (sum(&gpu_n), sum(&gpu_p), sum(&gpu_tot));

    eprintln!(
        "mixed Fe sphere per-source-particle flux:\n  neutron  CPU={cn:.5e} GPU={gn:.5e} ratio={:.3}\n  photon   CPU={cp:.5e} GPU={gp:.5e} ratio={:.3}\n  total    CPU={ct:.5e} GPU={gt:.5e} ratio={:.3}",
        gn / cn,
        gp / cp,
        gt / ct,
    );

    assert!(
        cn > 0.0 && cp > 0.0 && gn > 0.0 && gp > 0.0,
        "both source types must produce flux on both backends (cn={cn} cp={cp} gn={gn} gp={gp})"
    );

    // Neutron-filtered tally: neutron pass only. Statistical parity.
    let rn = gn / cn;
    assert!(
        (0.90..=1.10).contains(&rn),
        "neutron-flux GPU/CPU ratio {rn:.3} outside [0.90, 1.10]"
    );
    // Photon-filtered tally: photon pass only.
    let rp = gp / cp;
    assert!(
        (0.88..=1.12).contains(&rp),
        "photon-flux GPU/CPU ratio {rp:.3} outside [0.88, 1.12]"
    );
    // Unfiltered (all-particle) tally: the neutron + photon SUM (dual path).
    let rt = gt / ct;
    assert!(
        (0.90..=1.10).contains(&rt),
        "total-flux GPU/CPU ratio {rt:.3} outside [0.90, 1.10]"
    );

    // The unfiltered total must equal the neutron + photon parts (per source
    // particle) on each backend, to MC error -- confirms the dual routing sums
    // the two passes rather than dropping or double-counting.
    let cpu_consistency = (cn + cp) / ct;
    let gpu_consistency = (gn + gp) / gt;
    assert!(
        (0.97..=1.03).contains(&cpu_consistency),
        "CPU total != neutron+photon (ratio {cpu_consistency:.3})"
    );
    assert!(
        (0.97..=1.03).contains(&gpu_consistency),
        "GPU total != neutron+photon (ratio {gpu_consistency:.3}) -- dual routing wrong"
    );
}
