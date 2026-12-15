//! A thin plate must not be refined far past its target edge length.
//!
//! A box has 12 boundary triangles whatever its size. Meshed straight onto the
//! BCC lattice, every split of an edge from the lattice to a distant corner
//! added another vertex far from the coarse boundary, and a 2 cm plate, 100 cm
//! square, at a 2 cm target grew from 39 thousand tets to 8 million.

use crate::common;

use common::cube;
use std::collections::HashMap;
use yamm::utils::{surface_enclosed_volume, tet_mesh_volume};
use yamm::volume::{mesh_volume, refine_solid_boundaries, VolumeInput};

/// A 2 x 100 x 100 plate at `target`: its tet count over the count of
/// regular tets with edges at the target that fill it.
fn plate_tets_per_ideal(target: f64) -> f64 {
    let (unit, tris) = cube(1.0);
    let verts: Vec<[f64; 3]> = unit
        .iter()
        .map(|v| [2.0 * v[0], 100.0 * v[1], 100.0 * v[2]])
        .collect();
    let input = VolumeInput {
        boundary_vertices: verts.clone(),
        boundary_triangles: tris.clone(),
        target_edge_length: target,
    };
    let out = mesh_volume(&input).expect("mesh_volume");
    let enclosed = surface_enclosed_volume(&verts, &tris);
    let filled = tet_mesh_volume(&out.all_vertices(&input.boundary_vertices), &out.tetrahedra);
    assert!(
        (filled - enclosed).abs() / enclosed < 1e-9,
        "fill {filled} of {enclosed}"
    );
    // The tets present a refinement of the refined boundary: every tet face
    // on the boundary lies in one of its triangles. A grid of right triangles
    // has cocircular quads, and a Delaunay mesh is free to cut them along the
    // other diagonal, which leaves a face across two triangles.
    let all = out.all_vertices(&input.boundary_vertices);
    let (rv, refined, _) = refine_solid_boundaries(
        &verts,
        &tris,
        &vec![0; tris.len()],
        &[((0..tris.len()).collect(), target)],
    );
    let mut uses: HashMap<[usize; 3], usize> = HashMap::new();
    for t in &out.tetrahedra {
        for f in [
            [t[0], t[1], t[2]],
            [t[0], t[1], t[3]],
            [t[0], t[2], t[3]],
            [t[1], t[2], t[3]],
        ] {
            let mut f = f;
            f.sort_unstable();
            *uses.entry(f).or_default() += 1;
        }
    }
    let inside = |p: [f64; 3], t: &[usize; 3]| {
        let [a, b, c] = t.map(|i| rv[i]);
        let sub = |x: [f64; 3], y: [f64; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
        let cross = |x: [f64; 3], y: [f64; 3]| {
            [
                x[1] * y[2] - x[2] * y[1],
                x[2] * y[0] - x[0] * y[2],
                x[0] * y[1] - x[1] * y[0],
            ]
        };
        let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        let n = cross(sub(b, a), sub(c, a));
        let scale = dot(n, n).sqrt();
        dot(n, sub(p, a)).abs() < 1e-9 * scale
            && [(a, b), (b, c), (c, a)]
                .iter()
                .all(|&(x, y)| dot(cross(sub(y, x), sub(p, x)), n) >= -1e-9 * scale * scale)
    };
    // Zero-volume tets dropped at the end leave faces used once inside the
    // plate too; only those in its surface are compared.
    let on_surface = |f: &[usize; 3]| {
        (0..3).any(|k| {
            [verts[0][k], verts[6][k]]
                .iter()
                .any(|&w| f.iter().all(|&v| all[v][k] == w))
        })
    };
    let stray = uses
        .iter()
        .filter(|(f, n)| **n == 1 && on_surface(f))
        .filter(|(f, _)| !refined.iter().any(|t| f.iter().all(|&v| inside(all[v], t))))
        .count();
    assert_eq!(
        stray, 0,
        "target {target}: {stray} boundary tet faces lie across boundary triangles"
    );
    // A regular tet with edges at the target holds target^3 / (6 sqrt 2).
    let ideal = enclosed / (target.powi(3) / (6.0 * 2.0_f64.sqrt()));
    out.tetrahedra.len() as f64 / ideal
}

#[test]
fn thin_plate_tet_count_follows_its_volume() {
    // 4 is thicker than the plate: no lattice, the boundary alone
    for target in [2.0, 4.0] {
        let ratio = plate_tets_per_ideal(target);
        assert!(
            ratio < 5.0,
            "target {target}: {ratio:.1} times the tets its volume needs"
        );
    }
}
