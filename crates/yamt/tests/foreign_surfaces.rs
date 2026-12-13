//! The crossing check's search list: per volume, the other volumes with a
//! surface that does not bound it but lies inside it. Found once at load, it
//! is empty on a mesh without overlaps, and holds what the check must find on
//! one with them, whether the foreign surface crosses the volume's boundary or
//! lies wholly inside it.

use yamt::mesh::topology::{build_tet_aabbs, build_triangle_aabbs};
use yamt::{build_topology, ArrowMeshData, MeshGeometry};

/// Closed axis-aligned box with outward winding.
fn push_box(
    vertices: &mut Vec<[f64; 3]>,
    triangles: &mut Vec<[u32; 3]>,
    lo: [f64; 3],
    hi: [f64; 3],
) {
    let o = vertices.len() as u32;
    for i in 0..8 {
        let c = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ][i];
        vertices.push(std::array::from_fn(
            |k| if c[k] == 0 { lo[k] } else { hi[k] },
        ));
    }
    for [a, b, c, d] in [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 4, 7, 3],
        [1, 2, 6, 5],
    ] {
        triangles.extend([[o + a, o + b, o + c], [o + a, o + c, o + d]]);
    }
}

/// Boxes `(lo, hi)`, box `i` being surface `i`, with the given
/// `[fwd, rev]` volumes per surface (`null` for the implicit complement).
fn boxes(spec: &[([f64; 3], [f64; 3])], surface_volumes: &str) -> MeshGeometry {
    let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
    for &(lo, hi) in spec {
        push_box(&mut vertices, &mut triangles, lo, hi);
    }
    let triangle_surface_ids: Vec<u32> = (0..triangles.len()).map(|t| 1 + t as u32 / 12).collect();
    let groups: Vec<String> = (1..=spec.len())
        .map(|i| format!(r#""{i}": {{"name": "mat:m", "dim": 3}}"#))
        .collect();
    let data = ArrowMeshData {
        triangle_aabbs: build_triangle_aabbs(&triangles, &vertices),
        tet_aabbs: build_tet_aabbs(&[], &vertices),
        tet_adjacency: vec![],
        tetrahedra: vec![],
        tet_volume_ids: vec![],
        tet_physical_groups: vec![],
        triangle_physical_groups: vec![-1; triangles.len()],
        triangles,
        triangle_surface_ids,
        vertices,
        physical_groups_json: format!("{{{}}}", groups.join(", ")),
        surface_volumes_json: surface_volumes.to_string(),
        volume_measures: vec![],
        imprinted: None,
        contact_tolerance: None,
        overlaps: vec![],
        separated: vec![],
        tet_fields: Default::default(),
    };
    MeshGeometry::from_topology(build_topology(data).unwrap())
}

const OUTER: ([f64; 3], [f64; 3]) = ([0.0; 3], [4.0; 3]);
const INNER: ([f64; 3], [f64; 3]) = ([1.0; 3], [2.0; 3]);

#[test]
fn nested_volumes_sharing_their_surface_have_nothing_to_search() {
    // Volume 0 is the box [0,4]^3 less [1,2]^3, which is volume 1; the inner
    // box's surface bounds both. No surface lies inside a volume it does not
    // bound, so the check searches nothing, and a chord through the inner box
    // is not blocked.
    let geom = boxes(&[OUTER, INNER], "[[0, null], [1, 0]]");
    assert!(geom.foreign_volumes(0).is_empty());
    assert!(geom.foreign_volumes(1).is_empty());
    assert_eq!(
        geom.segment_blocked(0, [0.5, 1.5, 1.5], [1.0, 0.0, 0.0], 0.5),
        None
    );
}

#[test]
fn a_volume_wholly_inside_another_that_does_not_exclude_it_is_found() {
    // The same boxes, but the outer volume is the whole of [0,4]^3: the inner
    // box's surface lies inside it without crossing its boundary.
    let geom = boxes(&[OUTER, INNER], "[[0, null], [1, null]]");
    assert_eq!(geom.foreign_volumes(0), &[1]);
    assert!(geom.foreign_volumes(1).is_empty());
    let (t, surface) = geom
        .segment_blocked(0, [0.5, 1.5, 1.5], [1.0, 0.0, 0.0], 3.5)
        .expect("the inner box's surface is in the way");
    assert!((t - 0.5).abs() < 1e-9 && surface == 1, "{t} {surface}");
}

#[test]
fn volumes_whose_surfaces_cross_each_have_the_other_to_search() {
    let geom = boxes(
        &[([0.0; 3], [2.0; 3]), ([1.0, 0.5, 0.5], [3.0, 1.5, 1.5])],
        "[[0, null], [1, null]]",
    );
    assert_eq!(geom.foreign_volumes(0), &[1]);
    assert_eq!(geom.foreign_volumes(1), &[0]);
}

#[test]
fn volumes_meeting_along_an_edge_or_at_a_vertex_have_nothing_to_search() {
    // A unit cube, one meeting it along the edge x = y = 1, and one meeting
    // both at the vertex (1, 1, 1): each surface touches the others' only
    // where an edge or a vertex of one lies on the other.
    let geom = boxes(
        &[
            ([0.0; 3], [1.0; 3]),
            ([1.0, 1.0, 0.0], [2.0, 2.0, 1.0]),
            ([1.0, 0.0, 1.0], [2.0, 1.0, 2.0]),
        ],
        "[[0, null], [1, null], [2, null]]",
    );
    for v in 0..3 {
        assert!(
            geom.foreign_volumes(v).is_empty(),
            "volume {v}: {:?}",
            geom.foreign_volumes(v)
        );
    }
}
