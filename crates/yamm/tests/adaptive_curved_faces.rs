//! Curved faces meshed in adaptive mode, to a size field sampled from the surface.
//!
//! On a cylinder or a torus the two parameters run at different speeds, so
//! refinement in the parameter plane met its targets slowly or not at all: a
//! quarter cylinder of radius 10 took over three minutes and gave slivers, and
//! a quarter torus ran to the 50,000-iteration cap. Each must mesh promptly,
//! cover the face, and give triangles that are well shaped on the surface. A
//! cone that widens fiftyfold, whose plane no one scaling fits, must still
//! mesh promptly and cover the face.

use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::mpsc;
use std::time::Duration;

use yamm::mesher::{mesh_face, EdgeInput, FaceInput, MeshMode};
use yamm::size_field::SizeField;
use yamm::surfaces::{size_field_from_surface, Frame, Surface3};

/// The world frame.
fn world() -> Frame {
    Frame {
        origin: [0.0; 3],
        x_dir: [1.0, 0.0, 0.0],
        y_dir: [0.0, 1.0, 0.0],
        z_dir: [0.0, 0.0, 1.0],
    }
}

/// The face `[u0, u1] x [v0, v1]` of `surface`, its sides cut into `n_u` and
/// `n_v` segments, to be meshed to a size field of 24 elements a turn.
fn face(
    surface: &Surface3,
    [u0, u1]: [f64; 2],
    [v0, v1]: [f64; 2],
    n_u: usize,
    n_v: usize,
) -> FaceInput {
    let side = |a: [f64; 2], b: [f64; 2], n: usize, id: u64| EdgeInput {
        edge_id: id,
        uv_points: (0..=n)
            .map(|i| {
                let t = i as f64 / n as f64;
                [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
            })
            .collect(),
        reversed: false,
    };
    let (nu, nv) = (16, 16);
    let f = size_field_from_surface(surface, u0, u1, v0, v1, nu, nv, 24.0, 1e-3, None, None);
    let size_field = SizeField {
        nu,
        nv,
        u_min: u0,
        u_max: u1,
        v_min: v0,
        v_max: v1,
        target_h: f.target_h,
        metric_e: f.metric_e,
        metric_f: f.metric_f,
        metric_g: f.metric_g,
        target_h1: Some(f.target_h1),
        target_h2: Some(f.target_h2),
        curvature_angle: Some(f.curvature_angle),
    };
    FaceInput {
        face_id: 0,
        boundary_edges: vec![
            side([u0, v0], [u1, v0], n_u, 0),
            side([u1, v0], [u1, v1], n_v, 1),
            side([u1, v1], [u0, v1], n_u, 2),
            side([u0, v1], [u0, v0], n_v, 3),
        ],
        holes: vec![],
        is_planar: false,
        mode: MeshMode::Adaptive {
            size_field: Box::new(size_field),
        },
    }
}

/// What a mesh of a face came to, measured on the surface.
struct Meshed {
    triangles: usize,
    area: f64,
    /// Triangles with an angle under 15 degrees.
    thin: usize,
}

/// Mesh `face` in a thread, failing if it takes more than 20 s.
fn mesh_within_20_s(surface: Surface3, face: FaceInput) -> Meshed {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let out = mesh_face(&face).expect("the face meshes");
        let mut uv = out.boundary_uv_vertices.clone();
        uv.extend(&out.interior_uv_vertices);
        let points: Vec<[f64; 3]> = uv.iter().map(|p| surface.value(p[0], p[1])).collect();
        let sub = |p: [f64; 3], q: [f64; 3]| [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
        let dot = |p: [f64; 3], q: [f64; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
        let mut m = Meshed {
            triangles: out.triangles.len(),
            area: 0.0,
            thin: 0,
        };
        for t in &out.triangles {
            let [a, b, c] = t.map(|i| points[i]);
            let (ab, ac) = (sub(b, a), sub(c, a));
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            m.area += 0.5 * dot(cross, cross).sqrt();
            let angle = |o: [f64; 3], p: [f64; 3], q: [f64; 3]| {
                let (u, v) = (sub(p, o), sub(q, o));
                (dot(u, v) / (dot(u, u) * dot(v, v)).sqrt())
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees()
            };
            if angle(a, b, c).min(angle(b, c, a)).min(angle(c, a, b)) < 15.0 {
                m.thin += 1;
            }
        }
        tx.send(m).unwrap();
    });
    rx.recv_timeout(Duration::from_secs(20))
        .unwrap_or_else(|_| panic!("still meshing after 20 s"))
}

/// The checks every face must pass: its area within 1% of `area`, at most four
/// times the triangles of equilateral ones at `target`, and one in a hundred thin.
fn check(name: &str, m: &Meshed, area: f64, target: f64) {
    assert!(
        (m.area / area - 1.0).abs() < 0.01,
        "{name}: area {} for {area}",
        m.area
    );
    let ideal = area / (3f64.sqrt() / 4.0 * target * target);
    assert!(
        (m.triangles as f64) < 4.0 * ideal,
        "{name}: {} triangles for an ideal {ideal:.0}",
        m.triangles
    );
    assert!(
        100 * m.thin <= m.triangles,
        "{name}: {} thin of {} triangles",
        m.thin,
        m.triangles
    );
}

#[test]
fn a_quarter_cylinder_meshes_to_its_size_field() {
    // Radius 10, 50 long: 24 elements a turn is a target of 2π·10/24.
    let cylinder = Surface3::Cylinder {
        frame: world(),
        radius: 10.0,
    };
    let f = face(&cylinder, [0.0, FRAC_PI_2], [0.0, 50.0], 6, 20);
    let m = mesh_within_20_s(cylinder, f);
    check(
        "cylinder",
        &m,
        10.0 * FRAC_PI_2 * 50.0,
        2.0 * PI * 10.0 / 24.0,
    );
}

#[test]
fn an_eighth_of_a_torus_meshes_to_its_size_field() {
    // Major radius 100, minor 10, over a quarter turn of the axis and the outer
    // half of the tube: area r·(R·π + 2r)·π/2, target 2π·10/24 set by the tube.
    let torus = Surface3::Torus {
        frame: world(),
        major_radius: 100.0,
        minor_radius: 10.0,
    };
    let f = face(&torus, [0.0, FRAC_PI_2], [-FRAC_PI_2, FRAC_PI_2], 64, 12);
    let m = mesh_within_20_s(torus, f);
    check(
        "torus",
        &m,
        10.0 * (100.0 * PI + 20.0) * FRAC_PI_2,
        2.0 * PI * 10.0 / 24.0,
    );
}

#[test]
fn a_cone_widening_fiftyfold_meshes_promptly() {
    // Radius 1 at v = 0 to 1 + 60·sin 60° at v = 60: the angle's speed varies
    // fiftyfold along the face. Area π/2·(60 + 1800·sin 60°).
    let cone = Surface3::Cone {
        frame: world(),
        ref_radius: 1.0,
        semi_angle: PI / 3.0,
    };
    let f = face(&cone, [0.0, FRAC_PI_2], [0.0, 60.0], 40, 30);
    let m = mesh_within_20_s(cone, f);
    let area = FRAC_PI_2 * (60.0 + 1800.0 * (PI / 3.0).sin());
    assert!(
        (m.area / area - 1.0).abs() < 0.01,
        "area {} for {area}",
        m.area
    );
}
