//! GPU photon kernel reproducibility test.
//!
//! Same model + same seed must produce bit-identical tally output on
//! GPU. Asserts:
//!   - n=1k single-batch tally is bit-identical across two runs.
//!   - n=50k single-batch tally is bit-identical across two runs.
//!   - Two identical-input kernel launches produce bit-identical
//!     per-particle outputs and tally outputs.
//!
//! The two larger tests guard against thread-private state racing across
//! threads. cubecl-spirv 0.10 on Vulkan/RADV does that: above ~544 bytes of
//! total thread-private state it silently demotes some `Function`-storage
//! variables to a location that races, however the cascade stack is held (one
//! array, two halves, separate structs or individual scalars). Only
//! `PHOTON_CASCADE_STACK_CAP = 8` stays below the threshold, and that is too
//! small for high-Z + high-E pair cascades, so the kernel uses CAP=16 and
//! relies on the SPIR-V backend of cubecl 0.11.0-pre.3 and later
//! (zero-initialised arrays, SROA pass), which does not have the race.

#![cfg(all(feature = "gpu", not(target_os = "macos")))]

use crate::common::setup::{coupled_iron, point_photons, run_settings, vacuum_sphere};
use std::sync::Arc;

use yamc::geo::{HalfspaceType, Region};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TransportSettings};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::score::{FluxScore, PhotonComponent, PhotonXSScore, Score};
use yamc_tallies::tally::Tally;

fn make_tally(cell: &Cell, score: Score) -> Arc<Tally> {
    let mut t = Tally::new();
    t.filters
        .push(Filter::Cell(CellFilter::from_id(cell.cell_id.unwrap())));
    t.scores = vec![score];
    t.reset_accumulation();
    Arc::new(t)
}

fn build_model(n: usize, seed: u64) -> (Model, Vec<Arc<Tally>>, TransportSettings) {
    let sphere = vacuum_sphere(1, 1.0);
    let region = Region::new_from_halfspace(HalfspaceType::Below(Arc::new(sphere)));
    let material = coupled_iron();
    let cell = Cell::new(Some(1), region, Some("fe".into()), Some(0));
    let geometry = Geometry::new(vec![cell.clone()], vec![Arc::new(material)]).unwrap();
    let source = point_photons(5.0e6);
    let tallies: Vec<Arc<Tally>> = vec![
        make_tally(&cell, Score::Flux(FluxScore)),
        make_tally(
            &cell,
            Score::PhotonXS(PhotonXSScore {
                component: PhotonComponent::Coherent,
            }),
        ),
        make_tally(
            &cell,
            Score::PhotonXS(PhotonXSScore {
                component: PhotonComponent::Incoherent,
            }),
        ),
        make_tally(
            &cell,
            Score::PhotonXS(PhotonXSScore {
                component: PhotonComponent::Photoelectric,
            }),
        ),
        make_tally(
            &cell,
            Score::PhotonXS(PhotonXSScore {
                component: PhotonComponent::PairProduction,
            }),
        ),
    ];
    let tally_refs: Vec<Arc<Tally>> = tallies.iter().map(Arc::clone).collect();
    let mut model = Model::new(geometry, vec![source], tally_refs);
    model.gpu_max_steps_per_particle = 5_000;
    model.transport_secondary_photons = true;
    model.electron_treatment = yamc::model::ElectronTreatment::Ttb;
    let _ = model.ensure_photon_data_for_gpu();
    let settings = run_settings(n, seed);
    (model, tallies, settings)
}

fn run_gpu(n: usize) -> Vec<Vec<f64>> {
    let (mut model, tallies, settings) = build_model(n, 1);
    yamc::gpu::run_on_gpu(&mut model, &settings).expect("GPU dispatch");
    tallies.iter().map(|t| t.get_mean().to_vec()).collect()
}

#[test]
fn gpu_photon_kernel_is_reproducible_small() {
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skipping - no GPU with f64 compute available");
        return;
    }
    let a = run_gpu(1_000);
    let b = run_gpu(1_000);
    assert_eq!(a, b, "n=1000 GPU photon tally differs between runs");
}

#[test]
fn gpu_photon_kernel_is_reproducible_large() {
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skipping - no GPU with f64 compute available");
        return;
    }
    let a = run_gpu(50_000);
    let b = run_gpu(50_000);
    eprintln!("run A: {a:?}");
    eprintln!("run B: {b:?}");
    assert_eq!(
        a, b,
        "n=50000 GPU photon tally differs between runs (race in kernel)"
    );
}

#[test]
fn gpu_photon_kernel_repeated_launch_with_identical_inputs() {
    // Builds the GPU inputs ONCE, then calls the kernel twice with
    // the SAME inputs. If outputs differ → kernel is internally racy.
    // If outputs match → the variance comes from dispatch translation
    // or input regeneration, not the kernel.
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skipping - no GPU with f64 compute available");
        return;
    }
    use yamc::gpu::translate_photon::{sample_photon_source, translate_photon_for_gpu};
    use yamc_gpu::common::tallies::{TalliesPack, TallyVarianceMode};
    use yamc_gpu::neutron::variance_reduction::VarianceReductionInputs;

    let (model, _tallies, settings) = build_model(50_000, 1);
    let inputs = translate_photon_for_gpu(&model).expect("translate");
    let source = sample_photon_source(&model, 50_000, 0, 50_000, settings.seed);
    let ctx = yamc_gpu::GpuContext::new().expect("ctx");
    let pack = TalliesPack::dummy_single_bin(model.geometry.num_cells() as u32);

    let launch = || {
        yamc_gpu::photon::transport::run_multi_cell_photon_transport(
            &ctx,
            &source,
            &inputs,
            &pack,
            5_000,
            &VarianceReductionInputs::off(),
            false,
            TallyVarianceMode::PerStep,
        )
    };
    let (r1, r2) = (launch(), launch());

    assert_eq!(
        r1.alive, r2.alive,
        "per-particle alive flags differ across identical-input launches",
    );
    assert_eq!(
        r1.n_steps, r2.n_steps,
        "per-particle n_steps differ across identical-input launches",
    );
    let mut first_diff = None;
    for (i, (a, b)) in r1.final_energies.iter().zip(&r2.final_energies).enumerate() {
        if a != b {
            first_diff = Some((i, *a, *b));
            break;
        }
    }
    assert!(
        first_diff.is_none(),
        "final_energy differs at particle {first_diff:?}",
    );
    assert_eq!(
        r1.tally_outputs, r2.tally_outputs,
        "tally outputs differ across identical-input launches",
    );
}
