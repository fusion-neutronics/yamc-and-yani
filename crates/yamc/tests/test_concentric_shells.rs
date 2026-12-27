//! Concentric shells lose no particles, at scale.
//!
//! With the source inside a scattering MATERIAL cell bounded by transmission
//! surfaces to further material shells, a near-tangent boundary crossing that
//! mishandles the cell handoff loses ~0.1% of particles -- enough to abort at
//! the default max_lost_particles once particle counts exceed ~1000, and too
//! few to show at 100 particles. This runs such a topology at 100k particles in
//! all three tracking modes; completion (no lost-particle abort) is the
//! assertion. Weight-window isosurfaces depend on it.

use crate::common::setup::{nuclide_material, point_neutrons, read_data};
use std::sync::Arc;
use yamc::geo::{BoundaryType, Surface};
use yamc::geo::{HalfspaceType, Region, RegionExpr};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TrackingMode, TransportSettings};
use yamc_materials::Material;
use yamc_source::source::ParticleSource;

fn li6_material(id: u32) -> Arc<Material> {
    let mut mat = nuclide_material("Li6", 0.46);
    mat.set_material_id(id);
    mat.set_temperature("294");
    read_data(&mut mat, &[("Li6", "tests/Li6.arrow")], &[]);
    Arc::new(mat)
}

fn sphere(id: usize, radius: f64, vacuum: bool) -> Arc<Surface> {
    Arc::new(Surface::sphere(
        0.0,
        0.0,
        0.0,
        radius,
        Some(id),
        Some(if vacuum {
            BoundaryType::Vacuum
        } else {
            BoundaryType::Transmission
        }),
    ))
}

/// N concentric Li6 shells out to r=50, all material (the lost-particle
/// trigger needs the source inside a scattering material cell).
fn nested_shells_geometry(n_shells: usize) -> Geometry {
    let spheres: Vec<Arc<Surface>> = (1..=n_shells)
        .map(|i| {
            let r = 50.0 * i as f64 / n_shells as f64;
            sphere(i, r, i == n_shells)
        })
        .collect();

    let mut cells = vec![Cell::new(
        Some(1),
        Region {
            expr: RegionExpr::Complement(Box::new(RegionExpr::Halfspace(HalfspaceType::Above(
                spheres[0].clone(),
            )))),
        },
        Some("shell_0".to_string()),
        Some(0),
    )];
    for i in 1..n_shells {
        cells.push(Cell::new(
            Some((i + 1) as u32),
            Region {
                expr: RegionExpr::Intersection(
                    Box::new(RegionExpr::Halfspace(HalfspaceType::Above(
                        spheres[i - 1].clone(),
                    ))),
                    Box::new(RegionExpr::Complement(Box::new(RegionExpr::Halfspace(
                        HalfspaceType::Above(spheres[i].clone()),
                    )))),
                ),
            },
            Some(format!("shell_{i}")),
            Some(i as u32),
        ));
    }
    let materials = (1..=n_shells).map(|i| li6_material(i as u32)).collect();
    Geometry::new(cells, materials).unwrap()
}

fn make_source() -> ParticleSource {
    point_neutrons(14.06e6)
}

#[test]
fn nested_material_shells_lose_no_particles_at_scale() {
    // 100k particles trips a ~0.1% loss rate several times over the default
    // max_lost_particles=10; simulate_transport returning Ok IS the assertion.
    let settings = TransportSettings {
        total_particles: Some(100_000),
        seed: 42,
        ..Default::default()
    };
    for n_shells in [3, 5] {
        for mode in [
            TrackingMode::Surface,
            TrackingMode::Woodcock,
            TrackingMode::Hybrid,
        ] {
            let mut model = Model::new(
                nested_shells_geometry(n_shells),
                vec![make_source()],
                vec![],
            );
            model.verbose = yamc::model::Verbose::silent();
            model.tracking_mode = mode;
            model.simulate_transport(&settings).unwrap_or_else(|e| {
                panic!("{n_shells} shells / {mode:?}: lost-particle regression: {e}")
            });
        }
    }
}
