//! Every integration test of this crate that can share a process, as one
//! binary: linking one binary per file dominated the test build on Windows and
//! macOS. Each file is a module here, loaded by `#[path]` so its own `mod`
//! declarations resolve as they did when it was a crate root.
//!
//! A file that changes process-wide state (the global nuclear-data config, the
//! storage backend, the cache root, ...) is a `[[test]]` of its own in
//! Cargo.toml instead: `cargo test` runs a binary's tests as threads of one
//! process. That includes every `wasm_*` file: `WasmSimulation::new()`
//! installs its own storage backend. `every_test_file_is_built` below fails for a file that is neither.

// Files written as crate roots wrap their tests in `mod <file name>`.
#![allow(clippy::module_inception)]

// Helpers shared by the modules below, compiled once. Which of their items are
// used depends on the features and the OS, since many users are `cfg`-gated.
mod common;

#[path = "absorption_leakage_filters.rs"]
mod absorption_leakage_filters;
#[path = "arrow_fixture_parity.rs"]
mod arrow_fixture_parity;
#[path = "bank.rs"]
mod bank;
#[path = "bodies.rs"]
mod bodies;
#[path = "capture_absorption_scores.rs"]
mod capture_absorption_scores;
#[path = "cell.rs"]
mod cell;
#[path = "cell_finding_many_cells.rs"]
mod cell_finding_many_cells;
#[path = "config.rs"]
mod config;
#[path = "correlated_flat_reference_parity.rs"]
mod correlated_flat_reference_parity;
#[path = "cyl_mesh_dda_twin.rs"]
mod cyl_mesh_dda_twin;
#[path = "default_temperature.rs"]
mod default_temperature;
#[path = "delayed_neutron_data.rs"]
mod delayed_neutron_data;
#[path = "dose.rs"]
mod dose;
#[path = "elastic_angle_replicas.rs"]
mod elastic_angle_replicas;
#[path = "elastic_unification_baseline.rs"]
mod elastic_unification_baseline;
#[path = "energy_function_twin.rs"]
mod energy_function_twin;
#[path = "fast_rng.rs"]
mod fast_rng;
#[path = "fission_chi_per_channel.rs"]
mod fission_chi_per_channel;
#[path = "fission_chi_unification.rs"]
mod fission_chi_unification;
#[path = "fission_mt_shared_stream.rs"]
mod fission_mt_shared_stream;
#[path = "fixture_cache_is_readable.rs"]
mod fixture_cache_is_readable;
#[path = "flux_surface_transport.rs"]
mod flux_surface_transport;
#[path = "geometry.rs"]
mod geometry;
#[path = "gpu_alloy_epithermal_repro.rs"]
mod gpu_alloy_epithermal_repro;
#[path = "gpu_batch_free_variance.rs"]
mod gpu_batch_free_variance;
#[path = "gpu_concentric_spheres.rs"]
mod gpu_concentric_spheres;
#[path = "gpu_convergence_targets.rs"]
mod gpu_convergence_targets;
#[path = "gpu_coupled_mesh_tally.rs"]
mod gpu_coupled_mesh_tally;
#[path = "gpu_coupled_photon.rs"]
mod gpu_coupled_photon;
#[path = "gpu_coupled_variance.rs"]
mod gpu_coupled_variance;
#[path = "gpu_cpu_evap_applicability.rs"]
mod gpu_cpu_evap_applicability;
#[path = "gpu_cyl_mesh_tally.rs"]
mod gpu_cyl_mesh_tally;
#[path = "gpu_dispatch_slices.rs"]
mod gpu_dispatch_slices;
#[path = "gpu_elastic_angular.rs"]
mod gpu_elastic_angular;
#[path = "gpu_energy_function_tally.rs"]
mod gpu_energy_function_tally;
#[path = "gpu_evaporation.rs"]
mod gpu_evaporation;
#[path = "gpu_fissile_mesh_tally.rs"]
mod gpu_fissile_mesh_tally;
#[path = "gpu_fissile_variance.rs"]
mod gpu_fissile_variance;
#[path = "gpu_fission_bank.rs"]
mod gpu_fission_bank;
#[path = "gpu_fission_chi_channels.rs"]
mod gpu_fission_chi_channels;
#[path = "gpu_free_gas_thermal.rs"]
mod gpu_free_gas_thermal;
#[path = "gpu_h2_large_run.rs"]
mod gpu_h2_large_run;
#[path = "gpu_heating_tally.rs"]
mod gpu_heating_tally;
#[path = "gpu_implicit_complement.rs"]
mod gpu_implicit_complement;
#[path = "gpu_inelastic_q_weight.rs"]
mod gpu_inelastic_q_weight;
#[path = "gpu_kalbach_mann.rs"]
mod gpu_kalbach_mann;
#[path = "gpu_large_tally_variance_perf.rs"]
mod gpu_large_tally_variance_perf;
#[path = "gpu_lost_particles.rs"]
mod gpu_lost_particles;
#[path = "gpu_material_filter_tally.rs"]
mod gpu_material_filter_tally;
#[path = "gpu_mesh_dda_twin.rs"]
mod gpu_mesh_dda_twin;
#[path = "gpu_mesh_tally.rs"]
mod gpu_mesh_tally;
#[path = "gpu_mixed_fissile_yield.rs"]
mod gpu_mixed_fissile_yield;
#[path = "gpu_mixed_fissile_yield_fixture.rs"]
mod gpu_mixed_fissile_yield_fixture;
#[path = "gpu_mixed_mesh_tally.rs"]
mod gpu_mixed_mesh_tally;
#[path = "gpu_mixed_source.rs"]
mod gpu_mixed_source;
#[path = "gpu_mt_slots_coverage.rs"]
mod gpu_mt_slots_coverage;
#[path = "gpu_multi_score_tally.rs"]
mod gpu_multi_score_tally;
#[path = "gpu_multinuclide_moderation.rs"]
mod gpu_multinuclide_moderation;
#[path = "gpu_nbody_phase_space.rs"]
mod gpu_nbody_phase_space;
#[path = "gpu_nxn_spill.rs"]
mod gpu_nxn_spill;
#[path = "gpu_per_mt_reaction_rate_overflow.rs"]
mod gpu_per_mt_reaction_rate_overflow;
#[path = "gpu_photon_broomstick.rs"]
mod gpu_photon_broomstick;
#[path = "gpu_photon_co60.rs"]
mod gpu_photon_co60;
#[path = "gpu_photon_components.rs"]
mod gpu_photon_components;
#[path = "gpu_photon_compton_fluorescence.rs"]
mod gpu_photon_compton_fluorescence;
#[path = "gpu_photon_cutoff.rs"]
mod gpu_photon_cutoff;
#[path = "gpu_photon_determinism.rs"]
mod gpu_photon_determinism;
#[path = "gpu_photon_fluorescence_w.rs"]
mod gpu_photon_fluorescence_w;
#[path = "gpu_photon_from_bank.rs"]
mod gpu_photon_from_bank;
#[path = "gpu_photon_heating.rs"]
mod gpu_photon_heating;
#[path = "gpu_photon_heating_collision_bias.rs"]
mod gpu_photon_heating_collision_bias;
#[path = "gpu_photon_heating_energy_function.rs"]
mod gpu_photon_heating_energy_function;
#[path = "gpu_photon_mesh_tally.rs"]
mod gpu_photon_mesh_tally;
#[path = "gpu_photon_multiline_fidelity.rs"]
mod gpu_photon_multiline_fidelity;
#[path = "gpu_photon_nested_cells.rs"]
mod gpu_photon_nested_cells;
#[path = "gpu_photon_once_scattered_band.rs"]
mod gpu_photon_once_scattered_band;
#[path = "gpu_photon_spectrum_diag.rs"]
mod gpu_photon_spectrum_diag;
#[path = "gpu_photon_total.rs"]
mod gpu_photon_total;
#[path = "gpu_photon_ttb_extraction.rs"]
mod gpu_photon_ttb_extraction;
#[path = "gpu_photon_two_high_z.rs"]
mod gpu_photon_two_high_z;
#[path = "gpu_photon_weight_windows.rs"]
mod gpu_photon_weight_windows;
#[path = "gpu_photon_z_sweep.rs"]
mod gpu_photon_z_sweep;
#[path = "gpu_ring_cell.rs"]
mod gpu_ring_cell;
#[path = "gpu_small_score_variance.rs"]
mod gpu_small_score_variance;
#[path = "gpu_source_on_surface.rs"]
mod gpu_source_on_surface;
#[path = "gpu_step_cap_moderator.rs"]
mod gpu_step_cap_moderator;
#[path = "gpu_surface_current_tally.rs"]
mod gpu_surface_current_tally;
#[path = "gpu_survival_fissile_scheme.rs"]
mod gpu_survival_fissile_scheme;
#[path = "gpu_tally_score_parity.rs"]
mod gpu_tally_score_parity;
#[path = "gpu_temperature_widening.rs"]
mod gpu_temperature_widening;
#[path = "gpu_th232_correlated_chi.rs"]
mod gpu_th232_correlated_chi;
#[path = "gpu_thermal_scattering.rs"]
mod gpu_thermal_scattering;
#[path = "gpu_twin_kernel_fissile_parity.rs"]
mod gpu_twin_kernel_fissile_parity;
#[path = "gpu_urr.rs"]
mod gpu_urr;
#[path = "gpu_urr_band_hold.rs"]
mod gpu_urr_band_hold;
#[path = "gpu_urr_capture_photons.rs"]
mod gpu_urr_capture_photons;
#[path = "gpu_urr_capture_score.rs"]
mod gpu_urr_capture_score;
#[path = "gpu_vacuum_surface_outside_its_cell.rs"]
mod gpu_vacuum_surface_outside_its_cell;
#[path = "gpu_void_cells.rs"]
mod gpu_void_cells;
#[path = "gpu_weight_windows.rs"]
mod gpu_weight_windows;
#[path = "gpu_windows_banked.rs"]
mod gpu_windows_banked;
#[path = "heating_local_transport.rs"]
mod heating_local_transport;
#[path = "hybrid_mesh_fill.rs"]
mod hybrid_mesh_fill;
#[path = "implicit_surface_transport.rs"]
mod implicit_surface_transport;
#[path = "interaction.rs"]
mod interaction;
#[path = "isomer_shielding.rs"]
mod isomer_shielding;
#[path = "leakage_tally.rs"]
mod leakage_tally;
#[path = "lost_particle_track.rs"]
mod lost_particle_track;
#[path = "matched_stream_diff.rs"]
mod matched_stream_diff;
#[path = "matched_stream_localize.rs"]
mod matched_stream_localize;
#[path = "material.rs"]
mod material;
#[path = "material_photon_data.rs"]
mod material_photon_data;
#[path = "max_runtime_weight_windows.rs"]
mod max_runtime_weight_windows;
#[path = "mesh_graveyard.rs"]
mod mesh_graveyard;
#[path = "mesh_internal_faces.rs"]
mod mesh_internal_faces;
#[path = "mesh_shared_material.rs"]
mod mesh_shared_material;
#[path = "mesh_shared_material_transmutation.rs"]
mod mesh_shared_material_transmutation;
#[path = "mf32_transport.rs"]
mod mf32_transport;
#[path = "model.rs"]
mod model;
#[path = "model_serde_roundtrip.rs"]
mod model_serde_roundtrip;
#[path = "nc_derived_covariance.rs"]
mod nc_derived_covariance;
#[path = "nested_tori_lost.rs"]
mod nested_tori_lost;
#[path = "no_boundary_ahead_lost.rs"]
mod no_boundary_ahead_lost;
#[path = "o16_negative_kerma_heating.rs"]
mod o16_negative_kerma_heating;
#[path = "option_matrix.rs"]
mod option_matrix;
#[path = "photon_heating_estimators_agree.rs"]
mod photon_heating_estimators_agree;
#[path = "reaction_product.rs"]
mod reaction_product;
#[path = "replica_weights.rs"]
mod replica_weights;
#[path = "replica_weights_everywhere.rs"]
mod replica_weights_everywhere;
#[path = "reproducibility.rs"]
mod reproducibility;
#[path = "resonance_parameter_replicas.rs"]
mod resonance_parameter_replicas;
#[path = "score_origins.rs"]
mod score_origins;
#[path = "secondary_uncorrelated.rs"]
mod secondary_uncorrelated;
#[path = "seed_reseeds_collisions.rs"]
mod seed_reseeds_collisions;
#[path = "set_material_state.rs"]
mod set_material_state;
#[path = "surface.rs"]
mod surface;
#[path = "surface_current_tally.rs"]
mod surface_current_tally;
#[path = "surface_source.rs"]
mod surface_source;
#[path = "tallies_cylindrical_mesh.rs"]
mod tallies_cylindrical_mesh;
#[path = "tallies_filter.rs"]
mod tallies_filter;
#[path = "tallies_filter_cell.rs"]
mod tallies_filter_cell;
#[path = "tallies_filter_energy.rs"]
mod tallies_filter_energy;
#[path = "tallies_filter_material.rs"]
mod tallies_filter_material;
#[path = "tallies_filter_mesh.rs"]
mod tallies_filter_mesh;
#[path = "tallies_mesh.rs"]
mod tallies_mesh;
#[path = "tallies_tally.rs"]
mod tallies_tally;
#[path = "test_collision_estimator.rs"]
mod test_collision_estimator;
#[path = "test_combine_results.rs"]
mod test_combine_results;
#[path = "test_concentric_shells.rs"]
mod test_concentric_shells;
#[path = "test_flux_tally.rs"]
mod test_flux_tally;
#[path = "test_inelastic.rs"]
mod test_inelastic;
#[path = "test_mesh_tally.rs"]
mod test_mesh_tally;
#[path = "test_pb208_products.rs"]
mod test_pb208_products;
#[path = "test_photon_heating_overlay.rs"]
mod test_photon_heating_overlay;
#[path = "test_products_loading.rs"]
mod test_products_loading;
#[path = "test_seed_reproducibility.rs"]
mod test_seed_reproducibility;
#[path = "test_survival_biasing.rs"]
mod test_survival_biasing;
#[path = "test_tally_multi_cell_material.rs"]
mod test_tally_multi_cell_material;
#[path = "test_unstructured_estimator_validation.rs"]
mod test_unstructured_estimator_validation;
#[path = "test_urr_sampling.rs"]
mod test_urr_sampling;
#[path = "test_welford.rs"]
mod test_welford;
#[path = "test_welford_variance.rs"]
mod test_welford_variance;
#[path = "test_woodcock_disjoint_bodies.rs"]
mod test_woodcock_disjoint_bodies;
#[path = "test_woodcock_mesh_tally.rs"]
mod test_woodcock_mesh_tally;
#[path = "test_woodcock_validation.rs"]
mod test_woodcock_validation;
#[path = "tet_fields.rs"]
mod tet_fields;
#[path = "tokamak_flux_surface.rs"]
mod tokamak_flux_surface;
#[path = "transmutation.rs"]
mod transmutation;
#[path = "transmutation_coupled_celi.rs"]
mod transmutation_coupled_celi;
#[path = "transmutation_coupled_isomer.rs"]
mod transmutation_coupled_isomer;
#[path = "transmutation_coupled_processing.rs"]
mod transmutation_coupled_processing;
#[path = "transmutation_coupled_step_seeds.rs"]
mod transmutation_coupled_step_seeds;
#[path = "transmutation_coupled_uncertainty.rs"]
mod transmutation_coupled_uncertainty;
#[path = "transmutation_displacement_damage.rs"]
mod transmutation_displacement_damage;
#[path = "transmutation_replica_weights.rs"]
mod transmutation_replica_weights;
#[path = "transmutation_replica_weights_everywhere.rs"]
mod transmutation_replica_weights_everywhere;
#[path = "transmutation_urr_rates.rs"]
mod transmutation_urr_rates;
#[path = "twin_temperature_parity.rs"]
mod twin_temperature_parity;
#[path = "twin_urr_parity.rs"]
mod twin_urr_parity;
#[path = "urr_capture_photons.rs"]
mod urr_capture_photons;
#[path = "urr_fissile_capture.rs"]
mod urr_fissile_capture;
#[path = "urr_nuclide_bins_sum_to_total.rs"]
mod urr_nuclide_bins_sum_to_total;
#[path = "weight_window_generation_reproducible.rs"]
mod weight_window_generation_reproducible;
#[path = "woodcock_mesh_geometry.rs"]
mod woodcock_mesh_geometry;
#[path = "xs_perturbation.rs"]
mod xs_perturbation;

/// `autotests = false`, so a file added to `tests/` builds only if it is
/// declared above or named in a `[[test]]`. This makes forgetting both fail.
#[test]
fn every_test_file_is_built() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let manifest = std::fs::read_to_string(dir.join("../Cargo.toml")).unwrap();
    let this = include_str!("integration.rs");
    let mut missing = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        if !name.ends_with(".rs") || name == "integration.rs" {
            continue;
        }
        let declared = this.contains(&format!("#[path = \"{name}\"]"));
        let own = manifest.contains(&format!("path = \"tests/{name}\""));
        if !declared && !own {
            missing.push(name);
        }
    }
    assert!(
        missing.is_empty(),
        "not built by any test target: {missing:?}"
    );
}
