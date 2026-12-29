//! What a tally packs into for the kernels, which needs no GPU.

use yamc_gpu::common::tallies::{SCORE_FLUX, SCORE_TOTAL};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::energy::EnergyFilter;
use yamc_tallies::filter::particle_type::ParticleTypeFilter;

use super::*;

fn flux_tally_cell_energy(cell_ids: Vec<u32>, e_bins: Vec<f64>) -> Arc<Tally> {
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Cell(CellFilter { cell_ids }),
        Filter::Energy(EnergyFilter::new(e_bins)),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    Arc::new(t)
}

fn tally_with_score(cell_ids: Vec<u32>, score: Score) -> Arc<Tally> {
    let mut t = Tally::new();
    t.filters = vec![Filter::Cell(CellFilter { cell_ids })];
    t.scores = vec![score];
    Arc::new(t)
}

#[test]
fn validate_accepts_flux_with_cell_and_energy() {
    let t = flux_tally_cell_energy(vec![1], vec![1e-3, 1.0, 1e3]);
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].score_kind, SCORE_FLUX);
}

#[test]
fn validate_accepts_cell_only_tally() {
    // Cell-only -- no EnergyFilter -- is valid; the kernel collapses
    // to a single bin spanning [-∞, +∞].
    let t = tally_with_score(vec![7], Score::Flux(yamc_tallies::score::FluxScore));
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(v.len(), 1);
}

#[test]
fn validate_accepts_total_score() {
    let t = tally_with_score(vec![1], "total".parse().unwrap());
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(v[0].score_kind, SCORE_TOTAL);
}

#[test]
fn validate_accepts_absorption_score() {
    // Absorption routes through SCORE_PER_MT(27) (tabulated MT 27),
    // NOT the derived SCORE_ABSORPTION fast path, which diverges from the
    // CPU through catastrophic cancellation.
    let t = tally_with_score(vec![1], "absorption".parse().unwrap());
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(v[0].score_kind, SCORE_PER_MT);
    assert_eq!(v[0].score_mt, Some(Mt::ABSORPTION.as_i32()));
}

#[test]
fn validate_rejects_unsupported_score() {
    // Photon coherent-scatter is neutron-out-of-scope for the kernel.
    let t = tally_with_score(vec![1], "coherent-scatter".parse().unwrap());
    let err = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap_err();
    match err {
        GpuDispatchError::UnsupportedTallyScore { tally_index, .. } => {
            assert_eq!(tally_index, 0);
        }
        other => panic!("expected UnsupportedTallyScore, got {other:?}"),
    }
}

/// A one-cell tally scoring `scores` into the nuclide bins `nuclides`.
pub(in crate::gpu) fn nuclide_tally(scores: &[&str], nuclides: &[&str]) -> Arc<Tally> {
    let mut t = Tally::new();
    t.filters = vec![Filter::Cell(CellFilter { cell_ids: vec![1] })];
    t.scores = scores.iter().map(|s| s.parse().unwrap()).collect();
    t.nuclides = nuclides
        .iter()
        .map(|n| match *n {
            "total" => yamc_tallies::NuclideBin::Total,
            name => yamc_tallies::NuclideBin::Specific(name.to_string()),
        })
        .collect();
    Arc::new(t)
}

/// Each (score, nuclide bin) becomes its own entry, score-major. A
/// specific nuclide reads its own cross section through the per-MT path
/// (MT 1 for `total`), and the total bin keeps the material fast path.
#[test]
fn a_per_nuclide_tally_becomes_one_entry_per_score_and_nuclide() {
    let t = nuclide_tally(&["total", "(n,gamma)"], &["Li6", "total", "Fe56"]);
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    type Entry<'a> = (usize, usize, Option<&'a str>, u32, Option<i32>);
    let got: Vec<Entry> = v
        .iter()
        .map(|e| {
            (
                e.score_index,
                e.nuclide_index,
                e.nuclide,
                e.score_kind,
                e.score_mt,
            )
        })
        .collect();
    assert_eq!(
        got,
        vec![
            (0, 0, Some("Li6"), SCORE_PER_MT, Some(1)),
            (0, 1, None, SCORE_TOTAL, None),
            (0, 2, Some("Fe56"), SCORE_PER_MT, Some(1)),
            (1, 0, Some("Li6"), SCORE_PER_MT, Some(102)),
            (1, 1, None, SCORE_PER_MT, Some(102)),
            (1, 2, Some("Fe56"), SCORE_PER_MT, Some(102)),
        ]
    );
    assert!(v.iter().all(|e| !e.scores_nothing));
    // One table slot per (MT, nuclide), the material's own included.
    assert_eq!(
        collect_score_mts(&v),
        vec![
            (1, Some("Fe56")),
            (1, Some("Li6")),
            (102, None),
            (102, Some("Fe56")),
            (102, Some("Li6")),
        ]
    );
}

/// The kernel's URR swap replaces a smooth value with the material's
/// band-sampled macro, which is not a nuclide's own cross section, so a
/// specific nuclide's entry carries a nonzero URR key that sends it to its
/// own band's delta instead.
#[test]
fn a_nuclide_entry_never_takes_the_material_urr_swap() {
    let t = nuclide_tally(&["(n,gamma)"], &["W186", "total"]);
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let slots = collect_score_mts(&v);
    let pack = build_tallies_pack(&v, &one_cell_geometry(), 1, &slots, &[], false).unwrap();
    assert_eq!(pack.score_mt, vec![102, 102]);
    assert_eq!(pack.score_urr_key, vec![u32::MAX, 0]);
    // Each entry reads its own slot of the score table.
    assert_eq!(slots, vec![(102, None), (102, Some("W186"))]);
    assert_eq!(pack.score_data, vec![1, 0]);
}

/// Photon data is per element, so the CPU scores nothing into a specific
/// nuclide's bin on the photon pass. The entry is still packed, so a dual
/// tally's neutron and photon entries line up, but with no cell in it.
#[test]
fn a_nuclide_entry_scores_nothing_on_the_photon_pass() {
    let t = nuclide_tally(&["heating"], &["Fe56", "total"]);
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Photon).unwrap();
    assert_eq!(v.len(), 2);
    assert!(v[0].scores_nothing && !v[1].scores_nothing);
    assert!(collect_score_mts(&v).iter().all(|&(_, n)| n.is_none()));
    let pack = build_tallies_pack(&v, &one_cell_geometry(), 1, &[], &[], false).unwrap();
    assert_eq!(pack.cell_to_bin, vec![NOT_IN_TALLY, 0]);
}

#[test]
fn validate_accepts_collision_estimator() {
    // Both estimators are supported: a collision-estimator tally
    // validates and the pack carries `is_collision == 1` so the
    // kernel scores it at collision sites (weight × score_xs / Σ_t).
    let mut t = Tally::new();
    t.filters = vec![Filter::Cell(CellFilter { cell_ids: vec![1] })];
    t.scores = vec!["flux".parse().unwrap()];
    t.estimator = yamc_tallies::Estimator::Collision;
    let t = Arc::new(t);
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(validated.len(), 1);

    // A single-cell geometry so the pack builder can map the filter.
    let sphere = Arc::new(crate::geo::Surface {
        surface_id: Some(1),
        kind: crate::geo::SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius: 1.0,
        },
        boundary: crate::geo::BoundaryType::Vacuum,
        name: None,
    });
    let region = crate::geo::Region::new_from_halfspace(crate::geo::HalfspaceType::Below(sphere));
    let cell = crate::geometry::cell::Cell::new(Some(1), region, None, None);
    let geometry = crate::geometry::Geometry::new(vec![cell], Vec::new()).unwrap();
    let pack = build_tallies_pack(&validated, &geometry, 1, &[], &[], false).unwrap();
    assert_eq!(pack.is_collision, vec![1]);
    // Under weight windows a tally word holds one source particle, in finer
    // steps.
    let fine = build_tallies_pack(&validated, &geometry, 1, &[], &[], true).unwrap();
    assert!(fine.fixed_point_scales[0] > 1e3 * pack.fixed_point_scales[0]);
}

#[test]
fn validate_track_length_pack_is_not_collision() {
    // The default estimator yields `is_collision == 0`.
    let t = tally_with_score(vec![1], "flux".parse().unwrap());
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let sphere = Arc::new(crate::geo::Surface {
        surface_id: Some(1),
        kind: crate::geo::SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius: 1.0,
        },
        boundary: crate::geo::BoundaryType::Vacuum,
        name: None,
    });
    let region = crate::geo::Region::new_from_halfspace(crate::geo::HalfspaceType::Below(sphere));
    let cell = crate::geometry::cell::Cell::new(Some(1), region, None, None);
    let geometry = crate::geometry::Geometry::new(vec![cell], Vec::new()).unwrap();
    let pack = build_tallies_pack(&validated, &geometry, 1, &[], &[], false).unwrap();
    assert_eq!(pack.is_collision, vec![0]);
}

#[test]
fn validate_accepts_heating_and_production_scores() {
    // KERMA-shape and production scores route through SCORE_PER_MT
    // with the right MT (301 / 901 / 444 / 203..207).
    let h = tally_with_score(vec![1], "heating".parse().unwrap());
    let hl = tally_with_score(vec![1], "heating-local".parse().unwrap());
    let dmg = tally_with_score(vec![1], "damage-energy".parse().unwrap());
    let prod_h1 = tally_with_score(vec![1], "H1-production".parse().unwrap());
    let prod_he4 = tally_with_score(vec![1], "He4-production".parse().unwrap());
    let arr = vec![h, hl, dmg, prod_h1, prod_he4];
    let v = validate_tallies(&arr, ParticleType::Neutron).unwrap();
    assert_eq!(v.len(), 5);
    for entry in &v {
        assert_eq!(entry.score_kind, SCORE_PER_MT);
    }
    // Verify each MT mapping.
    assert_eq!(v[0].score_mt, Some(301)); // heating
    assert_eq!(v[1].score_mt, Some(901)); // heating-local
    assert_eq!(v[2].score_mt, Some(444)); // damage-energy
    assert_eq!(v[3].score_mt, Some(203)); // H1-production
    assert_eq!(v[4].score_mt, Some(207)); // He4-production
}

#[test]
fn validate_accepts_per_mt_reaction_rate() {
    // ReactionRate(elastic) routes to SCORE_PER_MT and validates clean.
    let t = tally_with_score(vec![1], "elastic".parse().unwrap());
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].score_kind, SCORE_PER_MT);
    // elastic = MT 2
    assert_eq!(v[0].score_mt, Some(2));
}

#[test]
fn validate_collects_distinct_score_mts_in_sorted_order() {
    // Multiple per-MT tallies → score_mts contains each MT once,
    // sorted ascending. Slot index for tally `t` is the position
    // of its MT in the sorted vector.
    let a = tally_with_score(vec![1], "fission".parse().unwrap()); // MT 18
    let b = tally_with_score(vec![1], "elastic".parse().unwrap()); // MT 2
    let c = tally_with_score(vec![1], "elastic".parse().unwrap()); // MT 2 again -- dedup
    let d = tally_with_score(vec![1], "inelastic".parse().unwrap()); // MT 4
    let arr = vec![a, b, c, d];
    let v = validate_tallies(&arr, ParticleType::Neutron).unwrap();
    let score_mts = collect_score_mts(&v);
    assert_eq!(score_mts, vec![(2, None), (4, None), (18, None)]);
}

#[test]
fn validate_rejects_missing_cell_filter() {
    let mut t = Tally::new();
    t.filters = vec![Filter::Energy(EnergyFilter::new(vec![1e-3, 1.0, 1e3]))];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let arc = Arc::new(t);
    let err = validate_tallies(std::slice::from_ref(&arc), ParticleType::Neutron).unwrap_err();
    assert!(matches!(
        err,
        GpuDispatchError::UnsupportedTallyFilters { .. }
    ));
}

// ---- MaterialFilter on the GPU -------------------------------------
//
// A cell's material is fixed for the run, so the material bin is folded
// into the kernel's single spatial dimension alongside the cell bin as
// `cell_bin * n_material_bins + material_bin`. These tests pin that
// lowering and the writeback that divides it back out.

/// Material with the given id and no nuclear data (the pack builder only
/// reads `material_id`).
fn bare_material(id: u32) -> Arc<yamc_materials::Material> {
    let mut m =
        yamc_materials::Material::new(std::collections::HashMap::new(), "atom", "sum", None)
            .unwrap();
    m.set_material_id(id);
    Arc::new(m)
}

/// `cell_specs` is `(cell_id, material_idx)`; every cell is a distinct
/// unit sphere so the geometry validates.
fn geometry_with_materials(
    cell_specs: &[(u32, Option<u32>)],
    materials: Vec<Arc<yamc_materials::Material>>,
) -> crate::geometry::Geometry {
    let cells = cell_specs
        .iter()
        .enumerate()
        .map(|(i, &(cell_id, material_idx))| {
            let sphere = Arc::new(crate::geo::Surface {
                surface_id: Some(i + 1),
                kind: crate::geo::SurfaceKind::Sphere {
                    x0: 10.0 * i as f64,
                    y0: 0.0,
                    z0: 0.0,
                    radius: 1.0,
                },
                boundary: crate::geo::BoundaryType::Vacuum,
                name: None,
            });
            let region =
                crate::geo::Region::new_from_halfspace(crate::geo::HalfspaceType::Below(sphere));
            crate::geometry::cell::Cell::new(Some(cell_id), region, None, material_idx)
        })
        .collect();
    crate::geometry::Geometry::new(cells, materials).unwrap()
}

pub(in crate::gpu) fn material_tally(
    material_ids: Vec<u32>,
    e_bins: Option<Vec<f64>>,
) -> Arc<Tally> {
    let mut t = Tally::new();
    t.filters = vec![Filter::Material(yamc_tallies::MaterialFilter {
        material_ids,
    })];
    if let Some(bins) = e_bins {
        t.filters.push(Filter::Energy(EnergyFilter::new(bins)));
    }
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    Arc::new(t)
}

#[test]
fn validate_accepts_material_filter_as_the_only_spatial_binner() {
    let t = material_tally(vec![1, 2], None);
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].score_kind, SCORE_FLUX);
}

#[test]
fn validate_accepts_material_filter_on_the_photon_pass() {
    // Materials are species-agnostic, so a photon tally binned by material
    // is as valid as a neutron one.
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Material(yamc_tallies::MaterialFilter {
            material_ids: vec![1],
        }),
        Filter::ParticleType(ParticleTypeFilter::new(ParticleType::Photon)),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let t = Arc::new(t);
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Photon).unwrap();
    assert_eq!(v.len(), 1);
}

#[test]
fn material_filter_maps_each_cell_to_its_material_bin() {
    // Three cells over two materials: cells 1 and 3 share material 10,
    // cell 2 holds material 20. A `materials=[10, 20]` tally has two bins
    // and every cell maps into one of them.
    let t = material_tally(vec![10, 20], None);
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let geometry = geometry_with_materials(
        &[(1, Some(0)), (2, Some(1)), (3, Some(0))],
        vec![bare_material(10), bare_material(20)],
    );
    let pack = build_tallies_pack(&validated, &geometry, 3, &[], &[], false).unwrap();
    assert_eq!(pack.n_cells_per_tally, vec![2]);
    assert_eq!(pack.cell_to_bin, vec![0, 1, 0]);
    assert_eq!(pack.out_offsets, vec![0, 2]);
}

#[test]
fn material_filter_excludes_unlisted_and_void_cells() {
    // Only material 20 is filtered on: the material-10 cell and the void
    // cell are both outside the tally, matching the CPU, where a missing
    // material bin skips the score.
    let t = material_tally(vec![20], None);
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let geometry = geometry_with_materials(
        &[(1, Some(0)), (2, Some(1)), (3, None)],
        vec![bare_material(10), bare_material(20)],
    );
    let pack = build_tallies_pack(&validated, &geometry, 3, &[], &[], false).unwrap();
    assert_eq!(pack.n_cells_per_tally, vec![1]);
    assert_eq!(pack.cell_to_bin, vec![NOT_IN_TALLY, 0, NOT_IN_TALLY]);
}

#[test]
fn material_id_absent_from_the_geometry_is_an_empty_bin_not_an_error() {
    // The CPU leaves such a bin at zero rather than raising, so the GPU
    // must too -- otherwise the same model would be legal on one backend
    // and rejected on the other.
    let t = material_tally(vec![10, 99], None);
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let geometry = geometry_with_materials(&[(1, Some(0))], vec![bare_material(10)]);
    let pack = build_tallies_pack(&validated, &geometry, 1, &[], &[], false).unwrap();
    assert_eq!(
        pack.n_cells_per_tally,
        vec![2],
        "bin 1 (material 99) is kept"
    );
    assert_eq!(pack.cell_to_bin, vec![0]);
}

#[test]
fn cell_and_material_filters_fold_into_product_bins() {
    // Stacking both filters gives `n_cell_bins * n_material_bins` spatial
    // bins with the material innermost -- the CPU's 7D stride order.
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Cell(CellFilter {
            cell_ids: vec![1, 2, 3],
        }),
        Filter::Material(yamc_tallies::MaterialFilter {
            material_ids: vec![10, 20],
        }),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let t = Arc::new(t);
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let geometry = geometry_with_materials(
        &[(1, Some(0)), (2, Some(1)), (3, Some(0))],
        vec![bare_material(10), bare_material(20)],
    );
    let pack = build_tallies_pack(&validated, &geometry, 3, &[], &[], false).unwrap();
    assert_eq!(pack.n_cells_per_tally, vec![6]);
    // cell_bin * 2 + material_bin: (0,0) -> 0, (1,1) -> 3, (2,0) -> 4.
    assert_eq!(pack.cell_to_bin, vec![0, 3, 4]);
}

// ---- EnergyFunctionFilter on the GPU -------------------------------
//
// The filter is a multiplicative weight plus an out-of-range gate, not a
// bin dimension, so it changes the packed table and nothing about the
// output layout. These tests pin both halves of that.

fn efunc_tally(energy: Vec<f64>, y: Vec<f64>) -> Arc<Tally> {
    efunc_tally_with(energy, y, yamc_tallies::Interpolation::Cubic)
}

fn efunc_tally_with(
    energy: Vec<f64>,
    y: Vec<f64>,
    interpolation: yamc_tallies::Interpolation,
) -> Arc<Tally> {
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Cell(CellFilter { cell_ids: vec![1] }),
        Filter::EnergyFunction(yamc_tallies::EnergyFunctionFilter::new(
            energy,
            y,
            interpolation,
        )),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    Arc::new(t)
}

fn one_cell_geometry() -> crate::geometry::Geometry {
    let sphere = Arc::new(crate::geo::Surface {
        surface_id: Some(1),
        kind: crate::geo::SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius: 1.0,
        },
        boundary: crate::geo::BoundaryType::Vacuum,
        name: None,
    });
    let region = crate::geo::Region::new_from_halfspace(crate::geo::HalfspaceType::Below(sphere));
    let cell = crate::geometry::cell::Cell::new(Some(1), region, None, None);
    crate::geometry::Geometry::new(vec![cell], Vec::new()).unwrap()
}

#[test]
fn validate_accepts_energy_function_filter() {
    let t = efunc_tally(vec![1.0, 10.0, 100.0, 1000.0], vec![1.0, 2.0, 3.0, 4.0]);
    let v = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].score_kind, SCORE_FLUX);
}

#[test]
fn energy_function_filter_alone_is_still_rejected() {
    // It weights, it does not bin. Without a CellFilter / MaterialFilter /
    // MeshFilter the tally has no spatial binner and must reject exactly as
    // a bare EnergyFilter does -- accepting it would silently score the
    // whole geometry into one bin.
    let mut t = Tally::new();
    t.filters = vec![Filter::EnergyFunction(
        yamc_tallies::EnergyFunctionFilter::new(
            vec![1.0, 10.0, 100.0, 1000.0],
            vec![1.0, 2.0, 3.0, 4.0],
            yamc_tallies::Interpolation::Cubic,
        ),
    )];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let t = Arc::new(t);
    let err = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap_err();
    assert!(matches!(
        err,
        GpuDispatchError::UnsupportedTallyFilters { .. }
    ));
}

#[test]
fn a_curve_per_particle_is_cpu_only() {
    // The kernels read one table per tally and a pass transports one
    // species, so `dose_coefficients=("neutron_photon", ...)` is refused by
    // name on both passes rather than scored against one curve.
    let curve = |value: f64| {
        yamc_tallies::EnergyFunctionFilter::new(
            vec![1.0, 1000.0],
            vec![value, value],
            yamc_tallies::Interpolation::Linear,
        )
    };
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Cell(CellFilter { cell_ids: vec![1] }),
        Filter::EnergyFunction(yamc_tallies::EnergyFunctionFilter::for_particles(vec![
            (ParticleType::Neutron, curve(2.0)),
            (ParticleType::Photon, curve(7.0)),
        ])),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let t = Arc::new(t);
    for pass in [ParticleType::Neutron, ParticleType::Photon] {
        let err = validate_tallies(std::slice::from_ref(&t), pass).unwrap_err();
        assert!(matches!(
            err,
            GpuDispatchError::ParticleEnergyFunctionUnsupported { tally_index: 0 }
        ));
    }
}

#[test]
fn energy_function_table_packs_mode_energies_then_words() {
    let energy = vec![1.0, 10.0, 100.0, 1000.0];
    let y = vec![1.0, 2.0, 3.0, 4.0];
    let t = efunc_tally(energy.clone(), y.clone());
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let pack = build_tallies_pack(&validated, &one_cell_geometry(), 1, &[], &[], false).unwrap();

    // `[n_points, mode, energy[n], words[4*(n-1)]]`.
    assert_eq!(pack.efunc_offsets, vec![0, efunc_table_len(4) as u32]);
    assert_eq!(pack.efunc_params[0], 4.0, "leading point-count word");
    assert_eq!(
        pack.efunc_params[1],
        yamc_gpu::common::tallies::EFUNC_MODE_POLYNOMIAL,
        "cubic packs as a polynomial table"
    );
    assert_eq!(&pack.efunc_params[2..6], &energy[..]);
    let filter = t.get_energy_function_filter().unwrap();
    let flat: Vec<f64> = filter.interval_coeffs().iter().flatten().copied().collect();
    assert_eq!(&pack.efunc_params[6..], &flat[..]);

    // No bin dimension: one cell bin, one energy bin, nothing else.
    assert_eq!(pack.out_offsets, vec![0, 1]);
    assert_eq!(t.num_bins(), 1);
}

/// The table constants are defined twice, in `yamc-tallies` (which builds
/// the words) and `yamc-gpu` (which reads them), since neither crate
/// depends on the other. They must agree.
#[test]
fn energy_function_table_constants_agree_across_crates() {
    use yamc_gpu::common::tallies as gpu;
    use yamc_tallies::filter::energy_function as cpu;
    assert_eq!(cpu::EFUNC_MODE_POLYNOMIAL, gpu::EFUNC_MODE_POLYNOMIAL);
    assert_eq!(cpu::EFUNC_MODE_INTERVAL_KIND, gpu::EFUNC_MODE_INTERVAL_KIND);
    assert_eq!(cpu::EFUNC_KIND_LOG_LOG, gpu::EFUNC_KIND_LOG_LOG);
    assert_eq!(cpu::EFUNC_KIND_LINEAR, gpu::EFUNC_KIND_LINEAR);
}

#[test]
fn a_log_log_table_packs_as_interval_kinds_and_evaluates_like_the_cpu() {
    // A zero value (linear fallback) and an absorption edge one ulp wide
    // (a step) beside ordinary log-log intervals, so every kind is packed.
    let edge: f64 = 8.979e3;
    let below = f64::from_bits(edge.to_bits() - 1);
    let energy = vec![1.0, 10.0, 1e3, below, edge, 1e5];
    let y = vec![0.0, 2.0, 100.0, 10.0, 80.0, 1.0];
    let t = efunc_tally_with(energy, y, yamc_tallies::Interpolation::LogLog);
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let pack = build_tallies_pack(&validated, &one_cell_geometry(), 1, &[], &[], false).unwrap();
    let filter = t.get_energy_function_filter().unwrap();
    assert_eq!(
        pack.efunc_params[1],
        yamc_gpu::common::tallies::EFUNC_MODE_INTERVAL_KIND
    );
    for &e in &[0.5, 1.0, 5.0, 10.0, 300.0, below, edge, 3e4, 1e5, 2e5] {
        let want = filter.get_weight(e);
        let got = yamc_gpu::common::tallies::energy_function_weight(&pack.efunc_params, 0, e);
        assert_eq!(got, want, "energy {e}");
    }
}

#[test]
fn tally_without_energy_function_packs_an_empty_range() {
    // The empty range IS the "no filter" flag the kernel tests, so a plain
    // tally must leave the offsets equal rather than pushing a placeholder.
    let t = tally_with_score(vec![1], "flux".parse().unwrap());
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let pack = build_tallies_pack(&validated, &one_cell_geometry(), 1, &[], &[], false).unwrap();
    assert_eq!(pack.efunc_offsets, vec![0, 0]);
    assert!(pack.efunc_params.is_empty());
}

#[test]
fn packed_energy_function_evaluates_exactly_like_the_cpu_filter() {
    // The gate test the twin harness generalises: the packed descriptor
    // must reproduce `EnergyFunctionFilter::get_weight` bit for bit,
    // including the None-outside-range contract.
    let energy = vec![1.0, 10.0, 100.0, 1000.0];
    let y = vec![0.5, 2.0, 7.0, 3.0];
    let t = efunc_tally(energy.clone(), y.clone());
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let pack = build_tallies_pack(&validated, &one_cell_geometry(), 1, &[], &[], false).unwrap();
    let filter = t.get_energy_function_filter().unwrap();

    for &e in &[0.5, 1.0, 5.5, 10.0, 55.0, 100.0, 550.0, 1000.0, 1000.1] {
        let want = filter.get_weight(e);
        let got = yamc_gpu::common::tallies::energy_function_weight(&pack.efunc_params, 0, e);
        assert_eq!(got, want, "energy {e}");
    }
}

#[test]
fn validate_accepts_neutron_particle_filter() {
    // The `particle="neutron"` kwarg in the Python Tally constructor
    // adds a `ParticleType(Neutron)` filter. The kernel is neutron-
    // only so it's fine to accept and ignore.
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Cell(CellFilter { cell_ids: vec![1] }),
        Filter::ParticleType(ParticleTypeFilter::new(ParticleType::Neutron)),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let arc = Arc::new(t);
    let v = validate_tallies(std::slice::from_ref(&arc), ParticleType::Neutron).unwrap();
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].score_kind, SCORE_FLUX);
}

#[test]
fn validate_accepts_cell_energy_neutron_particle_filter() {
    // The verification suite's spectrum tally has all three:
    // [CellFilter, EnergyFilter, ParticleTypeFilter(Neutron)].
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Cell(CellFilter { cell_ids: vec![1] }),
        Filter::Energy(EnergyFilter::new(vec![1e-3, 1.0, 1e3])),
        Filter::ParticleType(ParticleTypeFilter::new(ParticleType::Neutron)),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let arc = Arc::new(t);
    let v = validate_tallies(std::slice::from_ref(&arc), ParticleType::Neutron).unwrap();
    assert_eq!(v.len(), 1);
}

#[test]
fn validate_rejects_photon_particle_filter() {
    // Neutron-context: a `particle="photon"` filter must reject so
    // the user gets a clear error rather than a silent zero tally.
    // (The photon-context counterpart `validate_accepts_photon_*`
    // exercises the opposite.)
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Cell(CellFilter { cell_ids: vec![1] }),
        Filter::ParticleType(ParticleTypeFilter::new(ParticleType::Photon)),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let arc = Arc::new(t);
    let err = validate_tallies(std::slice::from_ref(&arc), ParticleType::Neutron).unwrap_err();
    assert!(matches!(
        err,
        GpuDispatchError::UnsupportedTallyFilters { .. }
    ));
}

#[test]
fn validate_photon_accepts_photon_particle_filter() {
    // Photon-context: `particle="photon"` filter is accepted on the
    // photon dispatch path (mirror of the neutron acceptance test).
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Cell(CellFilter { cell_ids: vec![1] }),
        Filter::ParticleType(ParticleTypeFilter::new(ParticleType::Photon)),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let arc = Arc::new(t);
    let v = validate_tallies(std::slice::from_ref(&arc), ParticleType::Photon).unwrap();
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].score_kind, SCORE_FLUX);
}

#[test]
fn validate_photon_rejects_neutron_particle_filter() {
    // Photon-context: a `particle="neutron"` filter must reject so
    // mistargeted tallies don't silently zero.
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Cell(CellFilter { cell_ids: vec![1] }),
        Filter::ParticleType(ParticleTypeFilter::new(ParticleType::Neutron)),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let arc = Arc::new(t);
    let err = validate_tallies(std::slice::from_ref(&arc), ParticleType::Photon).unwrap_err();
    assert!(matches!(
        err,
        GpuDispatchError::UnsupportedTallyFilters { .. }
    ));
}

#[test]
fn validate_photon_accepts_photon_xs_scores() {
    // Photon-context: the 4 photon-component XS scores route
    // through SCORE_PER_MT with MTs 502/504/516/522. These are
    // what the broomstick verification notebook uses.
    let mk = |name: &str| {
        let mut t = Tally::new();
        t.filters = vec![
            Filter::Cell(CellFilter { cell_ids: vec![1] }),
            Filter::ParticleType(ParticleTypeFilter::new(ParticleType::Photon)),
        ];
        t.scores = vec![name.parse().unwrap()];
        Arc::new(t)
    };
    let arr = vec![
        mk("coherent-scatter"),
        mk("incoherent-scatter"),
        mk("photoelectric"),
        mk("pair-production"),
    ];
    let v = validate_tallies(&arr, ParticleType::Photon).unwrap();
    assert_eq!(v.len(), 4);
    for entry in &v {
        assert_eq!(entry.score_kind, SCORE_PER_MT);
    }
    assert_eq!(v[0].score_mt, Some(502));
    assert_eq!(v[1].score_mt, Some(504));
    assert_eq!(v[2].score_mt, Some(522));
    assert_eq!(v[3].score_mt, Some(516));
}

#[test]
fn validate_neutron_rejects_photon_xs_scores() {
    // Neutron-context: photon-component scores must reject; the
    // neutron kernel has no photon-XS lookup. Same reject path as
    // the existing `validate_rejects_unsupported_score`.
    let t = tally_with_score(vec![1], "coherent-scatter".parse().unwrap());
    let err = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap_err();
    assert!(matches!(
        err,
        GpuDispatchError::UnsupportedTallyScore { tally_index: 0, .. }
    ));
}

#[test]
fn validate_accepts_multiple_tallies() {
    let a = flux_tally_cell_energy(vec![1], vec![1e-3, 1.0, 1e3]);
    let b = tally_with_score(vec![1], "total".parse().unwrap());
    let c = tally_with_score(vec![1], "absorption".parse().unwrap());
    let arr = vec![a, b, c];
    let v = validate_tallies(&arr, ParticleType::Neutron).unwrap();
    assert_eq!(v.len(), 3);
    assert_eq!(v[0].score_kind, SCORE_FLUX);
    assert_eq!(v[1].score_kind, SCORE_TOTAL);
    // absorption routes through SCORE_PER_MT(27) (tabulated MT 27).
    assert_eq!(v[2].score_kind, SCORE_PER_MT);
}

#[test]
fn validate_rejects_too_few_energy_bins() {
    // EnergyFilter::new panics on < 2 bins so we can't reach this
    // branch through the public constructor. Hand-build the filter
    // via struct literal so the post-construction validity check
    // still has a path to exercise.
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Cell(CellFilter { cell_ids: vec![1] }),
        Filter::Energy(EnergyFilter { bins: vec![1.0] }),
    ];
    t.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let arc = Arc::new(t);
    let err = validate_tallies(std::slice::from_ref(&arc), ParticleType::Neutron).unwrap_err();
    assert!(matches!(
        err,
        GpuDispatchError::EnergyBinsTooFew { tally_index: 0 }
    ));
}

// ---- surface currents on the GPU -----------------
//
// A surface current is scored at each crossing, into the bin its
// SurfaceFilter gives the crossed surface. These pin the validation, the
// surface map over the kernel's surface order, and the writeback onto the
// CPU's `score -> surface -> cosine -> energy` layout.

pub(in crate::gpu) fn surface_tally(
    ids: Vec<usize>,
    score: yamc_tallies::CurrentScore,
    energy: Option<Vec<f64>>,
) -> Arc<Tally> {
    let mut t = Tally::new();
    t.filters = vec![Filter::Surface(yamc_tallies::SurfaceFilter::from_ids(ids))];
    if let Some(bins) = energy {
        t.filters.push(Filter::Energy(EnergyFilter::new(bins)));
    }
    t.scores = vec![Score::Current(score)];
    t.estimator = yamc_tallies::Estimator::Surface;
    Arc::new(t)
}

#[test]
fn a_surface_current_validates_on_either_pass() {
    let t = surface_tally(
        vec![1],
        yamc_tallies::CurrentScore::ABOVE,
        Some(vec![1e-3, 1.0, 1e3]),
    );
    for particle in [ParticleType::Neutron, ParticleType::Photon] {
        let v = validate_tallies(std::slice::from_ref(&t), particle).unwrap();
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].score_kind, SCORE_CURRENT);
    }
}

#[test]
fn the_pack_maps_each_kernel_surface_to_its_tally_bin() {
    // Two cells, bounded by surfaces 1 and 2 (kernel order 0, 1); the
    // tally names them in the other order, so kernel surface 0 is bin 1.
    let geometry = geometry_with_materials(&[(1, None), (2, None)], Vec::new());
    let flux = flux_tally_cell_energy(vec![1, 2], vec![1e-3, 1.0, 1e3]);
    let current = surface_tally(
        vec![2, 1],
        yamc_tallies::CurrentScore::NET,
        Some(vec![1e-3, 1.0, 1e3]),
    );
    let tallies = [flux, current];
    let validated = validate_tallies(&tallies, ParticleType::Neutron).unwrap();
    let pack = build_tallies_pack(&validated, &geometry, 2, &[], &[], false).unwrap();
    use yamc_gpu::common::tallies::{CURRENT_NET, ESTIMATOR_SURFACE};
    assert_eq!(pack.is_collision, vec![0, ESTIMATOR_SURFACE]);
    assert!(pack.has_surface_tallies());
    // [n_tallies x n_surfaces]: the flux entry names no surface.
    assert_eq!(pack.surface_to_bin, vec![NOT_IN_TALLY, NOT_IN_TALLY, 1, 0]);
    // The current is in no cell, and carries its direction.
    assert_eq!(&pack.cell_to_bin[2..], &[NOT_IN_TALLY, NOT_IN_TALLY]);
    assert_eq!(pack.score_data[1], CURRENT_NET);
    // Its block is 2 surfaces x 2 energy bins.
    assert_eq!(pack.n_cells_per_tally[1], 2);
    assert_eq!(pack.out_offsets[2] - pack.out_offsets[1], 4);
}

#[test]
fn a_pack_without_surface_currents_has_no_surface_map() {
    let geometry = geometry_with_materials(&[(1, None)], Vec::new());
    let t = flux_tally_cell_energy(vec![1], vec![1e-3, 1.0, 1e3]);
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let pack = build_tallies_pack(&validated, &geometry, 1, &[], &[], false).unwrap();
    assert!(pack.surface_to_bin.is_empty() && !pack.has_surface_tallies());
}

#[test]
fn a_surface_that_bounds_no_cell_is_refused() {
    let geometry = geometry_with_materials(&[(1, None)], Vec::new());
    let t = surface_tally(vec![1, 99], yamc_tallies::CurrentScore::ABOVE, None);
    let validated = validate_tallies(std::slice::from_ref(&t), ParticleType::Neutron).unwrap();
    let err = build_tallies_pack(&validated, &geometry, 1, &[], &[], false).unwrap_err();
    assert!(matches!(
        err,
        GpuDispatchError::SurfaceNotInGeometry { surface_id: 99, .. }
    ));
    assert!(err
        .to_string()
        .contains("surface id 99, but no cell in the geometry is bounded by it"));
}

#[test]
fn a_cosine_filter_on_a_surface_current_is_refused_naming_the_pass() {
    let mut t = Tally::new();
    t.filters = vec![
        Filter::Surface(yamc_tallies::SurfaceFilter::from_ids(vec![1])),
        Filter::Cosine(yamc_tallies::CosineFilter::new(vec![-1.0, 0.0, 1.0]).unwrap()),
    ];
    t.scores = vec![Score::Current(yamc_tallies::CurrentScore::ABOVE)];
    t.estimator = yamc_tallies::Estimator::Surface;
    let arc = Arc::new(t);
    let err = validate_tallies(std::slice::from_ref(&arc), ParticleType::Photon).unwrap_err();
    assert!(matches!(
        err,
        GpuDispatchError::UnsupportedTallyFilters { .. }
    ));
    let text = err.to_string();
    assert!(
        text.contains("particle= (Photon") && text.contains("CosineFilter"),
        "{text}"
    );
}

#[test]
fn a_current_needs_a_surface_filter_and_a_surface_filter_needs_currents() {
    let current_in_a_cell =
        tally_with_score(vec![1], Score::Current(yamc_tallies::CurrentScore::NET));
    assert!(matches!(
        validate_tallies(
            std::slice::from_ref(&current_in_a_cell),
            ParticleType::Neutron
        )
        .unwrap_err(),
        GpuDispatchError::UnsupportedTallyScore { .. }
    ));
    let mut flux_on_a_surface = Tally::new();
    flux_on_a_surface.filters = vec![Filter::Surface(yamc_tallies::SurfaceFilter::from_ids(
        vec![1],
    ))];
    flux_on_a_surface.scores = vec![Score::Flux(yamc_tallies::score::FluxScore)];
    let arc = Arc::new(flux_on_a_surface);
    assert!(matches!(
        validate_tallies(std::slice::from_ref(&arc), ParticleType::Neutron).unwrap_err(),
        GpuDispatchError::UnsupportedTallyScore { .. }
    ));
    let mut surface_and_cell = Tally::new();
    surface_and_cell.filters = vec![
        Filter::Surface(yamc_tallies::SurfaceFilter::from_ids(vec![1])),
        Filter::Cell(CellFilter { cell_ids: vec![1] }),
    ];
    surface_and_cell.scores = vec![Score::Current(yamc_tallies::CurrentScore::NET)];
    let arc = Arc::new(surface_and_cell);
    assert!(matches!(
        validate_tallies(std::slice::from_ref(&arc), ParticleType::Neutron).unwrap_err(),
        GpuDispatchError::UnsupportedTallyFilters { .. }
    ));
}

#[cfg(not(target_os = "macos"))]
#[test]
fn an_unfiltered_surface_current_is_scored_on_both_passes() {
    let t = surface_tally(vec![1], yamc_tallies::CurrentScore::NET, None);
    let (neutron, photon, dual) = classify_coupled_tallies(std::slice::from_ref(&t)).unwrap();
    assert!(neutron.is_empty() && photon.is_empty() && dual.len() == 1);
}
