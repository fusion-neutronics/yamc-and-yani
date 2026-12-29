//! Cylinders and tubes with coarse sides must not be filled with slivers.
//!
//! Their sides are long, thin triangles. The tets on those had dihedral angles
//! down to 0.00 degrees, a quarter to a half of them under 10, and a fine
//! cylinder had seven times the tets its target edge length asks for.

use crate::common::{cylinder, tube};
use yamm::utils::{surface_enclosed_volume, tet_mesh_volume};
use yamm::volume::{mesh_volume, VolumeInput};

/// The least dihedral angle of a tet, in degrees.
fn least_dihedral(p: [[f64; 3]; 4]) -> f64 {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut least = 180.0f64;
    for (i, j, k, l) in [
        (0, 1, 2, 3),
        (0, 2, 1, 3),
        (0, 3, 1, 2),
        (1, 2, 0, 3),
        (1, 3, 0, 2),
        (2, 3, 0, 1),
    ] {
        let e = sub(p[j], p[i]);
        // the other two corners, seen along the edge
        let [u, v] = [k, l].map(|c| {
            let d = sub(p[c], p[i]);
            let along = dot(d, e) / dot(e, e);
            sub(d, e.map(|x| x * along))
        });
        let cos = dot(u, v) / (dot(u, u) * dot(v, v)).sqrt();
        least = least.min(cos.clamp(-1.0, 1.0).acos().to_degrees());
    }
    least
}

#[test]
fn coarse_cylinders_and_tubes_have_no_slivers() {
    // The most tets over the count of regular tets with edges at the target
    // that fill it, which is higher in a wall no thicker than the target.
    for (case, (vertices, triangles), target, most) in [
        ("cylinder", cylinder(2.0, 6.0, 24), 1.0, 2.5),
        ("fine cylinder", cylinder(2.0, 6.0, 96), 0.3, 2.5),
        ("long cylinder", cylinder(1.0, 40.0, 48), 0.5, 5.0),
        ("tube", tube(1.5, 2.0, 6.0, 24), 0.8, 8.0),
        ("fine tube", tube(2.0, 3.0, 10.0, 64), 0.5, 4.0),
    ] {
        let input = VolumeInput {
            boundary_vertices: vertices,
            boundary_triangles: triangles,
            target_edge_length: target,
        };
        let out = mesh_volume(&input).expect(case);
        let all = out.all_vertices(&input.boundary_vertices);
        let enclosed = surface_enclosed_volume(&input.boundary_vertices, &input.boundary_triangles);
        let filled = tet_mesh_volume(&all, &out.tetrahedra);
        assert!(
            (filled - enclosed).abs() < 1e-9 * enclosed,
            "{case}: {filled} of {enclosed}"
        );

        let least = (out.tetrahedra.iter())
            .map(|t| least_dihedral(t.map(|v| all[v])))
            .fold(180.0, f64::min);
        let ideal = enclosed / (target.powi(3) / 72f64.sqrt());
        let ratio = out.tetrahedra.len() as f64 / ideal;
        println!("{case}: {least:.2} degrees, {ratio:.2} of ideal");
        assert!(least > 9.0, "{case}: a dihedral angle of {least} degrees");
        assert!(ratio < most, "{case}: {ratio} times the ideal tets");

        let mut used = vec![false; all.len()];
        out.tetrahedra
            .iter()
            .flatten()
            .for_each(|&v| used[v] = true);
        assert!(used.iter().all(|&u| u), "{case}: a vertex is in no tet");
    }
}
