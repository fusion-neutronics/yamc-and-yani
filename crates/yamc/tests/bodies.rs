//! Bodies: CSG universes placed in a host cell, with a placement per
//! configuration. Geometry-level checks (no transport, no nuclear data).

use std::collections::HashMap;
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface};
use yamc::geometry::body::{BodyGeometry, BodySpec, Placement};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc_materials::Material;

/// Material with no nuclear data: fine for geometry-only tests.
fn material(name: &str, id: u32) -> Arc<Material> {
    let mut m = Material::new(
        HashMap::from([("H1".into(), 1.0)]),
        "atom",
        "g/cm3",
        Some(1.0),
    )
    .unwrap();
    m.set_name(name);
    m.set_material_id(id);
    Arc::new(m)
}

fn below(s: &Arc<Surface>) -> Region {
    Region::new_from_halfspace(HalfspaceType::Below(s.clone()))
}

fn above(s: &Arc<Surface>) -> Region {
    Region::new_from_halfspace(HalfspaceType::Above(s.clone()))
}

/// A box `[-half, half]^3` with vacuum faces.
fn hall_region(half: f64) -> Region {
    let faces: Vec<Arc<Surface>> = (0..3)
        .flat_map(|axis| {
            [-half, half].map(|v| {
                let mut n = [0.0; 3];
                n[axis] = 1.0;
                Arc::new(Surface::new_plane(
                    n[0],
                    n[1],
                    n[2],
                    v,
                    None,
                    Some(BoundaryType::Vacuum),
                ))
            })
        })
        .collect();
    let mut region = above(&faces[0]).intersection(&below(&faces[1]));
    for axis in 1..3 {
        region = region
            .intersection(&above(&faces[2 * axis]))
            .intersection(&below(&faces[2 * axis + 1]));
    }
    region
}

/// A plug in its local frame: an inner sphere (r = 5, material slot 1) in a
/// shell (5 < r < 10, slot 2), plus a lug `x in [10, 12]`, `|y|, |z| < 1`
/// (slot 2) that makes it lopsided, so rotations show.
fn plug_cells() -> Vec<Cell> {
    let inner = Arc::new(Surface::new_sphere(0.0, 0.0, 0.0, 5.0, None, None));
    let outer = Arc::new(Surface::new_sphere(0.0, 0.0, 0.0, 10.0, None, None));
    let lug_x0 = Arc::new(Surface::x_plane(9.0, None, None));
    let lug_x1 = Arc::new(Surface::x_plane(12.0, None, None));
    let lug_y0 = Arc::new(Surface::y_plane(-1.0, None, None));
    let lug_y1 = Arc::new(Surface::y_plane(1.0, None, None));
    let lug_z0 = Arc::new(Surface::z_plane(-1.0, None, None));
    let lug_z1 = Arc::new(Surface::z_plane(1.0, None, None));
    let lug = above(&lug_x0)
        .intersection(&below(&lug_x1))
        .intersection(&above(&lug_y0))
        .intersection(&below(&lug_y1))
        .intersection(&above(&lug_z0))
        .intersection(&below(&lug_z1))
        .intersection(&above(&outer));
    vec![
        Cell::new(None, below(&inner), Some("inner".into()), Some(1)),
        Cell::new(
            None,
            above(&inner).intersection(&below(&outer)),
            Some("shell".into()),
            Some(2),
        ),
        Cell::new(None, lug, Some("lug".into()), Some(2)),
    ]
}

fn plug(name: &str, translation: [f64; 3], rotation_degrees: [f64; 3]) -> BodySpec {
    BodySpec {
        name: Some(name.into()),
        host_cell_index: 0,
        geometry: BodyGeometry::Cells(plug_cells()),
        translation,
        rotation_degrees,
        allow_clipping: false,
    }
}

fn materials() -> Vec<Arc<Material>> {
    vec![
        material("air", 1),
        material("steel", 2),
        material("concrete", 3),
    ]
}

fn hall_with(bodies: Vec<BodySpec>) -> Result<Geometry, String> {
    let hall = Cell::new(Some(1), hall_region(100.0), Some("hall".into()), Some(0));
    Geometry::new_with_bodies(vec![hall], materials(), bodies)
}

fn name_at(g: &Geometry, p: [f64; 3], config: usize) -> String {
    let i = g
        .find_cell_index_in((p[0], p[1], p[2]), config)
        .expect("point inside the geometry");
    g.cells[i].name.clone().unwrap()
}

/// Walk a ray from `start` along `dir` cell by cell in `config`, as
/// transport does, and return each cell entered with the length travelled
/// in it.
fn walk(g: &Geometry, start: [f64; 3], dir: [f64; 3], config: usize) -> Vec<(String, f64)> {
    use yamc::geometry::backend::OnSurface;
    const NUDGE: f64 = 1e-8;
    let mut pos = start;
    let mut cell = g.find_cell_index_in((pos[0], pos[1], pos[2]), config);
    let mut on_surface = None;
    let mut out: Vec<(String, f64)> = Vec::new();
    while let Some(i) = cell {
        let hit = g
            .closest_boundary_within(i, pos, dir, on_surface, f64::INFINITY, config)
            .expect("a boundary ahead");
        let name = g.cells[i].name.clone().unwrap();
        match out.last_mut() {
            Some((last, len)) if *last == name => *len += hit.distance + NUDGE,
            _ => out.push((name, hit.distance + NUDGE)),
        }
        if hit.boundary == BoundaryType::Vacuum {
            break;
        }
        let d = hit.distance + NUDGE;
        pos = [
            pos[0] + d * dir[0],
            pos[1] + d * dir[1],
            pos[2] + d * dir[2],
        ];
        on_surface = hit.surface_id.map(|surface_id| OnSurface {
            surface_id,
            offset: NUDGE,
        });
        cell = hit
            .next_cell_index
            .or_else(|| g.find_cell_index_in((pos[0], pos[1], pos[2]), config));
        assert!(out.len() < 100, "walk does not end: {out:?}");
    }
    out
}

fn assert_walk(got: &[(String, f64)], want: &[(&str, f64)]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for ((name, len), (want_name, want_len)) in got.iter().zip(want) {
        assert_eq!(name, want_name, "{got:?}");
        assert!((len - want_len).abs() < 1e-6, "{got:?} vs {want:?}");
    }
}

#[test]
fn a_point_in_the_body_is_in_its_cell_and_elsewhere_in_the_host() {
    let g = hall_with(vec![plug("plug", [0.0; 3], [0.0; 3])]).unwrap();
    assert_eq!(g.n_configurations(), 1);
    assert_eq!(name_at(&g, [0.0, 0.0, 0.0], 0), "inner");
    assert_eq!(name_at(&g, [7.0, 0.0, 0.0], 0), "shell");
    assert_eq!(name_at(&g, [11.0, 0.0, 0.0], 0), "lug");
    assert_eq!(name_at(&g, [11.0, 3.0, 0.0], 0), "hall");
    assert_eq!(name_at(&g, [50.0, 0.0, 0.0], 0), "hall");
    // Member cells carry their own materials and auto-assigned ids.
    let inner = g.find_cell_index((0.0, 0.0, 0.0)).unwrap();
    assert_eq!(g.cells[inner].material_idx, Some(1));
    assert!(g.cells[inner].cell_id.is_some());
    assert_eq!(g.body_index("plug"), Some(0));
    assert_eq!(g.body_host_of(inner), Some(0));
}

#[test]
fn configurations_move_remove_and_rotate_the_body() {
    let mut g = hall_with(vec![plug("plug", [0.0; 3], [0.0; 3])]).unwrap();
    let rotated = Placement::from_translation_rotation([0.0, 40.0, 0.0], [0.0, 0.0, 90.0]).unwrap();
    g.set_configurations(vec![
        vec![Some(Placement::IDENTITY)],
        vec![Some(Placement::translation([50.0, 0.0, 0.0]).unwrap())],
        vec![None],
        vec![Some(rotated)],
    ])
    .unwrap();
    assert_eq!(g.n_configurations(), 4);
    assert_eq!(name_at(&g, [0.0, 0.0, 0.0], 0), "inner");
    assert_eq!(name_at(&g, [0.0, 0.0, 0.0], 1), "hall");
    assert_eq!(name_at(&g, [50.0, 0.0, 0.0], 1), "inner");
    assert_eq!(name_at(&g, [61.0, 0.0, 0.0], 1), "lug");
    assert_eq!(name_at(&g, [0.0, 0.0, 0.0], 2), "hall");
    // Rotated 90 degrees about z: the lug points along +y.
    assert_eq!(name_at(&g, [0.0, 51.0, 0.0], 3), "lug");
    assert_eq!(name_at(&g, [11.0, 40.0, 0.0], 3), "hall");
}

#[test]
fn a_member_cell_moves_with_its_body_between_configurations() {
    use yamc::geometry::body::Motion;
    let mut g = hall_with(vec![plug("plug", [0.0; 3], [0.0; 3])]).unwrap();
    let rotated = Placement::from_translation_rotation([0.0, 40.0, 0.0], [0.0, 0.0, 90.0]).unwrap();
    g.set_configurations(vec![
        vec![Some(Placement::IDENTITY)],
        vec![Some(Placement::translation([50.0, 0.0, 0.0]).unwrap())],
        vec![None],
        vec![Some(rotated)],
        vec![Some(Placement::IDENTITY)],
    ])
    .unwrap();
    let lug = (0..g.cells.len())
        .find(|&i| g.cells[i].name.as_deref() == Some("lug"))
        .unwrap();
    // The host is a cell of the geometry itself: it never moves.
    assert_eq!(g.motion(0, 0, 1), Motion::Fixed);
    // Placed alike, the body has not moved.
    assert_eq!(g.motion(lug, 0, 4), Motion::Fixed);
    assert_eq!(g.motion(lug, 0, 2), Motion::Absent);
    assert_eq!(g.motion(lug, 2, 0), Motion::Absent);
    // A point of the lug goes where the lug goes, and lands in it.
    let p = [11.0, 0.0, 0.0];
    for to in [1, 3] {
        let Motion::Rigid(m) = g.motion(lug, 0, to) else {
            panic!("the plug moves between configurations 0 and {to}");
        };
        assert_eq!(name_at(&g, m.apply(p), to), "lug");
    }
    let Motion::Rigid(m) = g.motion(lug, 1, 3) else {
        panic!("the plug moves between configurations 1 and 3");
    };
    let q = m.apply([61.0, 0.0, 0.0]);
    assert!((q[0] - 0.0).abs() < 1e-9 && (q[1] - 51.0).abs() < 1e-9 && q[2].abs() < 1e-9);
    // Directions turn with the rotation alone.
    let d = m.rotate([1.0, 0.0, 0.0]);
    assert!(d[0].abs() < 1e-12 && (d[1] - 1.0).abs() < 1e-12 && d[2].abs() < 1e-12);

    // A member's box is its own, placed: the lug's local box, x in [9, 12]
    // and |y|, |z| < 1, lies along +y from y = 40 once rotated.
    let b = g.cell_bounds_in(lug, 3).unwrap();
    assert!(b.lower_left[1] >= 40.0 + 9.0 - 1e-9 && b.upper_right[1] <= 40.0 + 12.0 + 1e-9);
    assert!(b.lower_left[0] >= -1.0 - 1e-9 && b.upper_right[0] <= 1.0 + 1e-9);
    assert!(g.cell_bounds_in(lug, 2).is_none());
}

#[test]
fn rays_cross_the_body_where_each_configuration_places_it() {
    let mut g = hall_with(vec![plug("plug", [0.0; 3], [0.0; 3])]).unwrap();
    g.set_configurations(vec![
        vec![Some(Placement::IDENTITY)],
        vec![Some(Placement::translation([50.0, 0.0, 0.0]).unwrap())],
        vec![None],
        vec![Some(
            Placement::from_translation_rotation([0.0, 0.0, 0.0], [0.0, 0.0, 180.0]).unwrap(),
        )],
    ])
    .unwrap();
    let x = [1.0, 0.0, 0.0];
    let start = [-90.0, 0.0, 0.0];
    assert_walk(
        &walk(&g, start, x, 0),
        &[
            ("hall", 80.0),
            ("shell", 5.0),
            ("inner", 10.0),
            ("shell", 5.0),
            ("lug", 2.0),
            ("hall", 88.0),
        ],
    );
    assert_walk(
        &walk(&g, start, x, 1),
        &[
            ("hall", 130.0),
            ("shell", 5.0),
            ("inner", 10.0),
            ("shell", 5.0),
            ("lug", 2.0),
            ("hall", 38.0),
        ],
    );
    assert_walk(&walk(&g, start, x, 2), &[("hall", 190.0)]);
    // Turned round, the lug comes first.
    assert_walk(
        &walk(&g, start, x, 3),
        &[
            ("hall", 78.0),
            ("lug", 2.0),
            ("shell", 5.0),
            ("inner", 10.0),
            ("shell", 5.0),
            ("hall", 90.0),
        ],
    );
}

#[test]
fn two_bodies_share_a_host() {
    let g = hall_with(vec![
        plug("a", [-40.0, 0.0, 0.0], [0.0; 3]),
        plug("b", [40.0, 0.0, 0.0], [0.0; 3]),
    ])
    .unwrap();
    assert_eq!(g.bodies.len(), 2);
    let path = walk(&g, [-90.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0);
    let names: Vec<&str> = path.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "hall", "shell", "inner", "shell", "lug", "hall", "shell", "inner", "shell", "lug",
            "hall"
        ]
    );
    let total: f64 = path.iter().map(|(_, l)| l).sum();
    assert!((total - 190.0).abs() < 1e-6);
}

#[test]
fn a_protruding_body_is_refused_unless_clipping_is_allowed() {
    let err = hall_with(vec![plug("plug", [95.0, 0.0, 0.0], [0.0; 3])]).unwrap_err();
    assert!(
        err.contains("protrudes") && err.contains("allow_clipping"),
        "{err}"
    );
    let mut spec = plug("plug", [95.0, 0.0, 0.0], [0.0; 3]);
    spec.allow_clipping = true;
    let g = hall_with(vec![spec]).unwrap();
    // The host's vacuum face clips the body.
    let path = walk(&g, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0);
    let total: f64 = path.iter().map(|(_, l)| l).sum();
    assert!((total - 100.0).abs() < 1e-6, "{path:?}");
}

#[test]
fn a_clipped_body_drops_the_volumes_clipping_cuts() {
    // The inner sphere's volume, as the Python Cell gives it when built.
    let full = 4.0 / 3.0 * std::f64::consts::PI * 125.0;
    let spec = |at: f64, allow_clipping: bool| {
        let mut cells = plug_cells();
        cells[0].volume = Some(full);
        BodySpec {
            geometry: BodyGeometry::Cells(cells),
            allow_clipping,
            ..plug("plug", [at, 0.0, 0.0], [0.0; 3])
        }
    };
    let inner_and_steel = |g: &Geometry| {
        let inner = g.cells.iter().find(|c| c.name.as_deref() == Some("inner"));
        (inner.unwrap().volume, g.materials[1].volume)
    };
    let inside = hall_with(vec![spec(0.0, false)]).unwrap();
    assert_eq!(inner_and_steel(&inside), (Some(full), Some(full)));
    // Half the inner sphere is past the hall's face at x = 100.
    let clipped = hall_with(vec![spec(100.0, true)]).unwrap();
    assert_eq!(inner_and_steel(&clipped), (None, None));
}

#[test]
fn a_configuration_that_breaks_a_rule_is_refused_and_changes_nothing() {
    let mut g = hall_with(vec![
        plug("a", [-40.0, 0.0, 0.0], [0.0; 3]),
        plug("b", [40.0, 0.0, 0.0], [0.0; 3]),
    ])
    .unwrap();
    let t = |x: f64| Some(Placement::translation([x, 0.0, 0.0]).unwrap());
    let err = g
        .set_configurations(vec![vec![t(-40.0), t(40.0)], vec![t(0.0), t(5.0)]])
        .unwrap_err();
    assert!(
        err.contains("overlap") && err.contains("configuration 1"),
        "{err}"
    );
    let err = g
        .set_configurations(vec![vec![t(-40.0), t(40.0)], vec![t(-40.0), t(99.0)]])
        .unwrap_err();
    assert!(err.contains("protrudes"), "{err}");
    let err = g.set_configurations(vec![vec![t(0.0)]]).unwrap_err();
    assert!(err.contains("places 1 bodies"), "{err}");
    assert_eq!(g.n_configurations(), 1);
    assert_eq!(name_at(&g, [-40.0, 0.0, 0.0], 0), "inner");
    // Absent bodies cannot overlap.
    g.set_configurations(vec![vec![t(-40.0), t(40.0)], vec![t(0.0), None]])
        .unwrap();
    assert_eq!(g.n_configurations(), 2);
}

#[test]
fn bodies_overlapping_at_construction_are_refused() {
    let err = hall_with(vec![
        plug("a", [0.0, 0.0, 0.0], [0.0; 3]),
        plug("b", [5.0, 0.0, 0.0], [0.0; 3]),
    ])
    .unwrap_err();
    assert!(err.contains("overlap"), "{err}");
}

#[test]
fn body_cells_must_be_bounded_own_their_surfaces_and_transmit() {
    // Unbounded member.
    let plane = Arc::new(Surface::x_plane(0.0, None, None));
    let spec = BodySpec {
        geometry: BodyGeometry::Cells(vec![Cell::new(None, below(&plane), None, Some(1))]),
        ..plug("plug", [0.0; 3], [0.0; 3])
    };
    assert!(hall_with(vec![spec]).unwrap_err().contains("unbounded"));

    // Vacuum surface in a body.
    let ball = Arc::new(Surface::new_sphere(
        0.0,
        0.0,
        0.0,
        5.0,
        None,
        Some(BoundaryType::Vacuum),
    ));
    let spec = BodySpec {
        geometry: BodyGeometry::Cells(vec![Cell::new(None, below(&ball), None, Some(1))]),
        ..plug("plug", [0.0; 3], [0.0; 3])
    };
    assert!(hall_with(vec![spec]).unwrap_err().contains("must transmit"));

    // A surface shared between two bodies.
    let ball = Arc::new(Surface::new_sphere(0.0, 0.0, 0.0, 5.0, None, None));
    let body = |name: &str, x: f64| BodySpec {
        geometry: BodyGeometry::Cells(vec![Cell::new(None, below(&ball), None, Some(1))]),
        ..plug(name, [x, 0.0, 0.0], [0.0; 3])
    };
    let err = hall_with(vec![body("a", -40.0), body("b", 40.0)]).unwrap_err();
    assert!(err.contains("shares a surface"), "{err}");

    // Names are unique.
    let err = hall_with(vec![
        plug("a", [-40.0, 0.0, 0.0], [0.0; 3]),
        plug("a", [40.0, 0.0, 0.0], [0.0; 3]),
    ])
    .unwrap_err();
    assert!(err.contains("unique"), "{err}");
}

#[test]
fn surface_ids_are_unique_across_bodies_and_the_geometry() {
    let hall_face = Arc::new(Surface::new_sphere(
        0.0,
        0.0,
        0.0,
        100.0,
        Some(7),
        Some(BoundaryType::Vacuum),
    ));
    let ball = Arc::new(Surface::new_sphere(0.0, 0.0, 0.0, 5.0, Some(7), None));
    let hall = Cell::new(Some(1), below(&hall_face), Some("hall".into()), Some(0));
    let spec = BodySpec {
        geometry: BodyGeometry::Cells(vec![Cell::new(None, below(&ball), None, Some(1))]),
        ..plug("plug", [0.0; 3], [0.0; 3])
    };
    let err = Geometry::new_with_bodies(vec![hall], materials(), vec![spec]).unwrap_err();
    assert!(err.contains("Duplicate surface_id 7"), "{err}");
}

#[test]
fn a_geometry_with_bodies_fingerprints_but_does_not_deserialize() {
    let g = hall_with(vec![plug("plug", [0.0, 0.0, 3.0], [0.0; 3])]).unwrap();
    let v = serde_json::to_value(&g).unwrap();
    let bodies = v["bodies"].as_array().expect("bodies fingerprint present");
    assert_eq!(bodies[0]["kind"], "csg");
    assert_eq!(bodies[0]["name"], "plug");
    assert_eq!(bodies[0]["placements"][0][2][3], 3.0);
    let err = serde_json::from_value::<Geometry>(v).unwrap_err();
    assert!(err.to_string().contains("cannot be deserialized"), "{err}");
    // Its cells cannot seed another geometry either.
    let err = Geometry::new(g.cells.clone(), g.materials.clone()).unwrap_err();
    assert!(err.contains("cannot seed"), "{err}");
}
