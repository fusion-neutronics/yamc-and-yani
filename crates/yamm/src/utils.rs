//! Pure-geometry utility functions that don't depend on OCC.
//!
//! These are helpers ported from the Python `cad` package for
//! performance and to keep geometry logic in Rust.

use smallvec::SmallVec;
use std::collections::HashMap;

/// Undirected edge `(min, max)` → the triangles on it, each with the directed
/// half-edge `(u, v)` it traverses. Two triangles agreeing on direction across a
/// shared edge means one of them is wound the wrong way.
type EdgeIncidence = std::collections::HashMap<(usize, usize), Vec<(usize, (usize, usize))>>;

/// Signed volume enclosed by a triangulated surface, via the divergence
/// theorem: V = (1/6) Σ a·(b×c) over all triangles.
///
/// The per-face surface meshes that feed the volume mesher are each oriented by
/// their own surface normal, so the concatenated boundary triangles are NOT
/// guaranteed to wind consistently (some point outward, some inward). A naive
/// `Σ a·(b×c)` would then partially cancel and underestimate (or zero out) the
/// volume. To be winding-robust we first propagate a CONSISTENT orientation
/// across the closed manifold (BFS over shared edges: neighbours that traverse
/// a shared edge in the same direction are flipped), then sum. The result is
/// `|V|`, independent of whether the consistent orientation came out inward or
/// outward. This is exact (no tolerance) and is the reference the carved-volume
/// gate is compared against.
pub fn surface_enclosed_volume(vertices: &[[f64; 3]], triangles: &[[usize; 3]]) -> f64 {
    use std::collections::HashMap;

    let (verts, tris) = (vertices, triangles);

    let n = tris.len();
    if n == 0 {
        return 0.0;
    }

    // Map each undirected edge → the (at most two, for a manifold) triangles
    // incident to it, recording the directed half-edge (u, v) per triangle so
    // we can tell whether two neighbours agree or disagree on orientation.
    // Key: sorted (min, max). Value: list of (tri_idx, directed (u, v)).
    let mut edge_map: EdgeIncidence = HashMap::new();
    for (ti, t) in tris.iter().enumerate() {
        for &(u, v) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let key = (u.min(v), u.max(v));
            edge_map.entry(key).or_default().push((ti, (u, v)));
        }
    }

    // BFS orientation propagation. `flip[ti]` = should triangle ti be reversed
    // to match the seed component's consistent orientation. `seen` marks
    // visited triangles. Disconnected components each seed independently.
    let mut flip = vec![false; n];
    let mut seen = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();

    for seed in 0..n {
        if seen[seed] {
            continue;
        }
        seen[seed] = true;
        stack.push(seed);
        while let Some(ti) = stack.pop() {
            let t = tris[ti];
            // Directed half-edges of ti AS CURRENTLY ORIENTED (accounting for
            // its own flip state).
            let dir_edges = if flip[ti] {
                [(t[1], t[0]), (t[2], t[1]), (t[0], t[2])]
            } else {
                [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
            };
            for &(u, v) in &dir_edges {
                let key = (u.min(v), u.max(v));
                if let Some(incident) = edge_map.get(&key) {
                    for &(nbr, (nu, nv)) in incident {
                        if nbr == ti || seen[nbr] {
                            continue;
                        }
                        // Neighbour's directed half-edge on this shared edge,
                        // accounting for its current (unflipped) orientation.
                        // For a CONSISTENT orientation across a shared edge the
                        // two triangles must traverse it in OPPOSITE directions.
                        // If they traverse it the SAME way, the neighbour must be
                        // flipped.
                        let nbr_same_dir = (nu, nv) == (u, v);
                        flip[nbr] = nbr_same_dir;
                        seen[nbr] = true;
                        stack.push(nbr);
                    }
                }
            }
        }
    }

    // ── NESTED COMPONENTS (hollow solids) ──
    // A hollow solid's surface has several connected components (outer shell +
    // sealed cavities, e.g. the coil casing around its winding pack). Each
    // component's |signed volume| measures the region IT encloses, but the
    // BFS orients components independently, so a naive |Σ| can come out as
    // V_outer + V_cavity instead of the material volume V_outer − V_cavity
    // (observed: casing 2.667e9 vs true 7.41e8). Compute per-component
    // volumes, then sign each by its NESTING DEPTH: a component contained in
    // an odd number of other components is a cavity boundary → subtract.
    // Containment is decided by strict AABB inclusion - exact for the
    // per-solid meshing domain (cavities lie strictly inside the outer shell;
    // disjoint solids are meshed separately).
    //
    // First: component id per triangle (re-run the same BFS grouping).
    let mut comp = vec![usize::MAX; n];
    let mut ncomp = 0usize;
    {
        let mut stack: Vec<usize> = Vec::new();
        for seed in 0..n {
            if comp[seed] != usize::MAX {
                continue;
            }
            comp[seed] = ncomp;
            stack.push(seed);
            while let Some(ti) = stack.pop() {
                let t = tris[ti];
                for &(u, v) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    let key = (u.min(v), u.max(v));
                    if let Some(incident) = edge_map.get(&key) {
                        for &(nbr, _) in incident {
                            if comp[nbr] == usize::MAX {
                                comp[nbr] = ncomp;
                                stack.push(nbr);
                            }
                        }
                    }
                }
            }
            ncomp += 1;
        }
    }

    // Per-component signed volume (consistent within the component thanks to
    // the flip propagation) and AABB.
    let mut vol_c = vec![0.0f64; ncomp];
    let mut bb_min = vec![[f64::INFINITY; 3]; ncomp];
    let mut bb_max = vec![[f64::NEG_INFINITY; 3]; ncomp];
    for (ti, t) in tris.iter().enumerate() {
        let (i0, i1, i2) = if flip[ti] {
            (t[0], t[2], t[1])
        } else {
            (t[0], t[1], t[2])
        };
        let a = verts[i0];
        let b = verts[i1];
        let c = verts[i2];
        let cross = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        vol_c[comp[ti]] += a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
        for &vi in &[i0, i1, i2] {
            for k in 0..3 {
                bb_min[comp[ti]][k] = bb_min[comp[ti]][k].min(verts[vi][k]);
                bb_max[comp[ti]][k] = bb_max[comp[ti]][k].max(verts[vi][k]);
            }
        }
    }

    let mut total = 0.0f64;
    for c in 0..ncomp {
        // Nesting depth: number of OTHER components whose AABB strictly
        // contains this component's AABB.
        let depth = (0..ncomp)
            .filter(|&d| {
                d != c && (0..3).all(|k| bb_min[d][k] < bb_min[c][k] && bb_max[d][k] > bb_max[c][k])
            })
            .count();
        let sign = if depth % 2 == 1 { -1.0 } else { 1.0 };
        total += sign * (vol_c[c] / 6.0).abs();
    }
    total.abs()
}

/// Total volume of a tetrahedral mesh: the sum of the absolute volume of every
/// tetrahedron. Used to verify that an interior tetrahedralisation fills the
/// same region its boundary surface encloses.
pub fn tet_mesh_volume(vertices: &[[f64; 3]], tetrahedra: &[[usize; 4]]) -> f64 {
    tetrahedra
        .iter()
        .map(|t| {
            let a = vertices[t[0]];
            let b = vertices[t[1]];
            let c = vertices[t[2]];
            let d = vertices[t[3]];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
            // ab · (ac × ad) / 6
            let cross = [
                ac[1] * ad[2] - ac[2] * ad[1],
                ac[2] * ad[0] - ac[0] * ad[2],
                ac[0] * ad[1] - ac[1] * ad[0],
            ];
            (ab[0] * cross[0] + ab[1] * cross[1] + ab[2] * cross[2]).abs() / 6.0
        })
        .sum()
}

/// Split `t` at the midpoints of its marked edges, keeping its orientation,
/// and append the pieces to `out`. Returns how many were appended.
///
/// `mid` gives the midpoint vertex of a marked edge, keyed `(min, max)`. With
/// two edges marked, the quadrilateral left beside the corner triangle is cut
/// along its shorter diagonal, ties going to the lexicographically smaller
/// one. The choice depends only on coordinates, so two solids that share a
/// face, and list its triangles in different orders and orientations, cut it
/// the same way and their surfaces still match.
pub(crate) fn bisect_triangle(
    t: &[usize; 3],
    mid: impl Fn((usize, usize)) -> Option<usize>,
    verts: &[[f64; 3]],
    out: &mut Vec<[usize; 3]>,
) -> usize {
    let m: [Option<usize>; 3] = std::array::from_fn(|i| {
        let (a, b) = (t[i], t[(i + 1) % 3]);
        mid((a.min(b), a.max(b)))
    });
    let before = out.len();
    match m.iter().filter(|x| x.is_some()).count() {
        0 => out.push(*t),
        1 => {
            let i = m.iter().position(Option::is_some).expect("one marked edge");
            let (a, b, c, mi) = (t[i], t[(i + 1) % 3], t[(i + 2) % 3], m[i].expect("marked"));
            out.extend([[a, mi, c], [mi, b, c]]);
        }
        2 => {
            // u-v is the unmarked edge, so v-w and w-u carry the split points.
            let k = m
                .iter()
                .position(Option::is_none)
                .expect("one unmarked edge");
            let (u, v, w) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            let (mvw, mwu) = (
                m[(k + 1) % 3].expect("marked"),
                m[(k + 2) % 3].expect("marked"),
            );
            out.push([mvw, w, mwu]);
            if shorter_diagonal(verts, (v, mwu), (u, mvw)) {
                out.extend([[u, v, mwu], [v, mvw, mwu]]);
            } else {
                out.extend([[u, v, mvw], [u, mvw, mwu]]);
            }
        }
        _ => {
            let [m0, m1, m2] = m.map(|x| x.expect("marked"));
            let [a, b, c] = *t;
            out.extend([[a, m0, m2], [m0, b, m1], [m2, m1, c], [m0, m1, m2]]);
        }
    }
    out.len() - before
}

/// Whether diagonal `p` is shorter than `q`, ties broken by their sorted
/// endpoint coordinates so the answer does not depend on vertex numbering.
fn shorter_diagonal(verts: &[[f64; 3]], p: (usize, usize), q: (usize, usize)) -> bool {
    use std::cmp::Ordering;
    fn lex(x: &[f64; 3], y: &[f64; 3]) -> Ordering {
        x[0].total_cmp(&y[0])
            .then(x[1].total_cmp(&y[1]))
            .then(x[2].total_cmp(&y[2]))
    }
    let key = |(a, b): (usize, usize)| {
        let (pa, pb) = (verts[a], verts[b]);
        let d2: f64 = (0..3).map(|i| (pa[i] - pb[i]).powi(2)).sum();
        if lex(&pa, &pb).is_le() {
            (d2, pa, pb)
        } else {
            (d2, pb, pa)
        }
    };
    let ((dp, plo, phi), (dq, qlo, qhi)) = (key(p), key(q));
    dp.total_cmp(&dq)
        .then(lex(&plo, &qlo))
        .then(lex(&phi, &qhi))
        .is_lt()
}

/// Where [`refine_surface_to_edge_lengths`] splits the edge `a`-`b`: near its
/// middle, 45-55% of the way from its lexicographically smaller end, the
/// fraction set by a hash of the two ends' coordinates.
///
/// Exact midpoints of a grid of right triangles are a grid again, and every
/// quad of it is cocircular, so a Delaunay tetrahedralisation is free to cut
/// it along either diagonal and joins the two with zero-volume tets, which
/// leave a seam when they are dropped. Off-centre points leave no ties. The
/// point stays on the edge, so on its facet, and depends only on the edge, so
/// two solids sharing it split it at the same place.
pub(crate) fn split_point(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let lex = |x: &[f64; 3], y: &[f64; 3]| {
        x[0].total_cmp(&y[0])
            .then(x[1].total_cmp(&y[1]))
            .then(x[2].total_cmp(&y[2]))
    };
    let (lo, hi) = if lex(&a, &b).is_le() { (a, b) } else { (b, a) };
    // splitmix64 over the six coordinates' bits
    let mut h: u64 = 0;
    for x in lo.iter().chain(&hi) {
        h = h
            .wrapping_add(x.to_bits())
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
    }
    let t = 0.45 + 0.1 * (h >> 11) as f64 / (1u64 << 53) as f64;
    std::array::from_fn(|i| lo[i] + t * (hi[i] - lo[i]))
}

/// Flip edges between coplanar triangles of one group, at least one of them
/// made by refinement (not one of `input`), until each such pair is Delaunay
/// in its plane. Refinement cuts a quad along a diagonal that a Delaunay
/// tetrahedralisation of the points need not share, and every face it lacks
/// has to be recovered; a surface that is Delaunay in its planes is already
/// there. Original triangles are not flipped, so a surface that needed no
/// refinement comes back unchanged, and no flip makes an edge longer than the
/// pair's limit, so refining the result again changes nothing.
pub(crate) fn delaunay_flip_coplanar(
    verts: &[[f64; 3]],
    tris: &mut [[usize; 3]],
    parent: &mut [usize],
    groups: &[usize],
    input: &[[usize; 3]],
    limits: &[f64],
) {
    let sub = |x: [f64; 3], y: [f64; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
    let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    let cross = |x: [f64; 3], y: [f64; 3]| {
        [
            x[1] * y[2] - x[2] * y[1],
            x[2] * y[0] - x[0] * y[2],
            x[0] * y[1] - x[1] * y[0],
        ]
    };
    let angle = |at: [f64; 3], p: [f64; 3], q: [f64; 3]| {
        let (u, v) = (sub(p, at), sub(q, at));
        dot(cross(u, v), cross(u, v)).sqrt().atan2(dot(u, v))
    };
    let mut fresh: Vec<bool> = tris
        .iter()
        .zip(parent.iter())
        .map(|(t, &p)| *t != input[p])
        .collect();
    for _ in 0..100 {
        let mut by_edge: HashMap<(usize, usize), SmallVec<[usize; 2]>> = HashMap::new();
        for (i, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                by_edge.entry((a.min(b), a.max(b))).or_default().push(i);
            }
        }
        let mut edges: Vec<_> = by_edge
            .into_iter()
            .filter(|(_, ts)| ts.len() == 2)
            .collect();
        edges.sort_unstable_by_key(|(e, _)| *e);
        let mut touched = vec![false; tris.len()];
        let mut flips = 0;
        for ((lo, hi), ts) in edges {
            let (i, j) = (ts[0], ts[1]);
            if touched[i]
                || touched[j]
                || !(fresh[i] || fresh[j])
                || groups[parent[i]] != groups[parent[j]]
            {
                continue;
            }
            // t_i = (a, b, c) with a -> b along the edge, t_j = (b, a, d)
            let k = (0..3)
                .find(|&k| {
                    [tris[i][k], tris[i][(k + 1) % 3]] == [lo, hi]
                        || [tris[i][k], tris[i][(k + 1) % 3]] == [hi, lo]
                })
                .expect("shared edge");
            let (a, b, c) = (tris[i][k], tris[i][(k + 1) % 3], tris[i][(k + 2) % 3]);
            let Some(d) = tris[j].iter().copied().find(|&v| v != a && v != b) else {
                continue;
            };
            if !(0..3).any(|m| tris[j][m] == b && tris[j][(m + 1) % 3] == a) {
                continue;
            }
            let [pa, pb, pc, pd] = [a, b, c, d].map(|v| verts[v]);
            let n = cross(sub(pb, pa), sub(pc, pa));
            let nn = dot(n, n).sqrt();
            let size = dot(sub(pd, pa), sub(pd, pa))
                .sqrt()
                .max(dot(sub(pb, pa), sub(pb, pa)).sqrt());
            let coplanar = dot(n, sub(pd, pa)).abs() <= 1e-12 * nn * size;
            let convex = dot(cross(sub(pd, pa), sub(pc, pa)), n) > 0.0
                && dot(cross(sub(pb, pd), sub(pc, pd)), n) > 0.0;
            let limit = limits[parent[i]].min(limits[parent[j]]);
            let short = dot(sub(pd, pc), sub(pd, pc)) <= limit * limit;
            if coplanar
                && convex
                && short
                && angle(pc, pa, pb) + angle(pd, pb, pa) > std::f64::consts::PI * (1.0 + 1e-12)
            {
                tris[i] = [a, d, c];
                tris[j] = [d, b, c];
                parent[j] = parent[i];
                fresh[i] = true;
                fresh[j] = true;
                touched[i] = true;
                touched[j] = true;
                flips += 1;
            }
        }
        if flips == 0 {
            return;
        }
    }
}

/// Refine a triangle mesh with a limit per triangle.
///
/// Edges are split near their middle (45-55% along) while longer than the
/// smallest limit of the triangles sharing them, so an edge two triangles
/// share splits the same way for both. Each piece keeps its parent's limit. An
/// infinite limit leaves a triangle alone unless a neighbour splits a shared
/// edge. The input vertices keep their indices and new ones follow them.
///
/// The edges between flat facets go first, then each facet is made Delaunay in
/// its plane, and only then are edges inside it split, the longest first and
/// Delaunay again after each round. Splitting them all at once keeps the small
/// angles of a long, thin triangle, and makes several times the triangles: the
/// strips of a cylinder's side need no points between their long edges.
///
/// Returns `(vertices, triangles, parent)`, `parent` giving the input
/// triangle each output triangle came from.
pub fn refine_surface_to_edge_lengths(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    max_edge_lengths: &[f64],
    groups: &[usize],
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<usize>) {
    assert_eq!(
        triangles.len(),
        max_edge_lengths.len(),
        "one limit per triangle"
    );
    assert_eq!(triangles.len(), groups.len(), "one group per triangle");
    let mut verts = vertices.to_vec();
    let mut tris = triangles.to_vec();
    let mut parent: Vec<usize> = (0..tris.len()).collect();
    let facet = flat_facets(vertices, triangles, groups);
    let no_limit = vec![f64::INFINITY; triangles.len()];
    let too_long = |verts: &[[f64; 3]], e: &SurfaceEdge| e.length_sq(verts) > e.limit.powi(2);

    loop {
        let long: Vec<(usize, usize)> = surface_edges(&tris, &parent, max_edge_lengths)
            .iter()
            .filter(|e| !e.inside(&parent, &facet) && too_long(&verts, e))
            .map(|e| e.ends)
            .collect();
        if long.is_empty() {
            break;
        }
        split_edges(&mut verts, &mut tris, &mut parent, &long);
    }
    if tris.len() > triangles.len() {
        delaunay_flip_coplanar(&verts, &mut tris, &mut parent, &facet, triangles, &no_limit);
    }

    // What is left lies inside facets, so each is refined on its own.
    let mut refine: Vec<usize> = surface_edges(&tris, &parent, max_edge_lengths)
        .iter()
        .filter(|e| too_long(&verts, e))
        .map(|e| facet[parent[e.on[0]]])
        .collect();
    refine.sort_unstable();
    refine.dedup();
    let mut pieces: Vec<(Vec<[usize; 3]>, Vec<usize>)> = vec![Default::default(); refine.len()];
    let mut rest: (Vec<[usize; 3]>, Vec<usize>) = Default::default();
    for (&t, &p) in tris.iter().zip(&parent) {
        let to = match refine.binary_search(&facet[p]) {
            Ok(i) => &mut pieces[i],
            Err(_) => &mut rest,
        };
        to.0.push(t);
        to.1.push(p);
    }
    for (mut tris, mut parent) in pieces {
        loop {
            let edges = surface_edges(&tris, &parent, max_edge_lengths);
            // The longest edge of each triangle; an edge that is so for both
            // of its triangles is split, which some edge always is.
            let mut longest = vec![(0.0, (0, 0)); tris.len()];
            for e in &edges {
                let of = (e.length_sq(&verts), e.ends);
                for &t in &e.on {
                    if of > longest[t] {
                        longest[t] = of;
                    }
                }
            }
            let long: Vec<(usize, usize)> = edges
                .iter()
                .filter(|e| too_long(&verts, e) && e.on.iter().all(|&t| longest[t].1 == e.ends))
                .map(|e| e.ends)
                .collect();
            if long.is_empty() {
                break;
            }
            split_edges(&mut verts, &mut tris, &mut parent, &long);
            delaunay_flip_coplanar(&verts, &mut tris, &mut parent, &facet, triangles, &no_limit);
        }
        rest.0.append(&mut tris);
        rest.1.append(&mut parent);
    }
    (verts, rest.0, rest.1)
}

/// An edge of a surface, the triangles on it, and the smallest of their limits.
struct SurfaceEdge {
    ends: (usize, usize),
    on: SmallVec<[usize; 2]>,
    limit: f64,
}

impl SurfaceEdge {
    fn length_sq(&self, verts: &[[f64; 3]]) -> f64 {
        let (a, b) = (verts[self.ends.0], verts[self.ends.1]);
        (0..3).map(|i| (a[i] - b[i]).powi(2)).sum()
    }

    /// Whether the edge lies inside a flat facet, given each input triangle's.
    fn inside(&self, parent: &[usize], facet: &[usize]) -> bool {
        matches!(self.on[..], [i, j] if facet[parent[i]] == facet[parent[j]])
    }
}

/// The edges of `tris`, in the order of their ends.
fn surface_edges(tris: &[[usize; 3]], parent: &[usize], limits: &[f64]) -> Vec<SurfaceEdge> {
    let mut sides: Vec<((usize, usize), usize)> = tris
        .iter()
        .enumerate()
        .flat_map(|(i, t)| {
            (0..3).map(move |k| {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                ((a.min(b), a.max(b)), i)
            })
        })
        .collect();
    sides.sort_unstable();
    sides
        .chunk_by(|a, b| a.0 == b.0)
        .map(|c| SurfaceEdge {
            ends: c[0].0,
            on: c.iter().map(|s| s.1).collect(),
            limit: c
                .iter()
                .map(|s| limits[parent[s.1]])
                .fold(f64::INFINITY, f64::min),
        })
        .collect()
}

/// Split each of `edges` at its [`split_point`], and the triangles on them.
fn split_edges(
    verts: &mut Vec<[f64; 3]>,
    tris: &mut Vec<[usize; 3]>,
    parent: &mut Vec<usize>,
    edges: &[(usize, usize)],
) {
    let mut middle: HashMap<(usize, usize), usize> = HashMap::with_capacity(edges.len());
    for &(a, b) in edges {
        middle.insert((a, b), verts.len());
        verts.push(split_point(verts[a], verts[b]));
    }
    let mut pieces = Vec::with_capacity(tris.len() + 2 * edges.len());
    let mut pieces_parent = Vec::with_capacity(pieces.capacity());
    for (t, &p) in tris.iter().zip(parent.iter()) {
        let n = bisect_triangle(t, |e| middle.get(&e).copied(), verts, &mut pieces);
        pieces_parent.extend(std::iter::repeat_n(p, n));
    }
    (*tris, *parent) = (pieces, pieces_parent);
}

/// The flat facet of each triangle, named by its first triangle: those joined
/// through edges only two triangles share, in one plane and of one group.
fn flat_facets(verts: &[[f64; 3]], tris: &[[usize; 3]], groups: &[usize]) -> Vec<usize> {
    let parent: Vec<usize> = (0..tris.len()).collect();
    let mut facet = parent.clone();
    fn root(facet: &mut [usize], mut t: usize) -> usize {
        while facet[t] != t {
            facet[t] = facet[facet[t]];
            t = facet[t];
        }
        t
    }
    for e in surface_edges(tris, &parent, &vec![f64::INFINITY; tris.len()]) {
        if let [i, j] = e.on[..]
            && groups[i] == groups[j]
            && coplanar(verts, tris[i], tris[j])
        {
            let (a, b) = (root(&mut facet, i), root(&mut facet, j));
            facet[a.max(b)] = a.min(b);
        }
    }
    (0..tris.len()).map(|t| root(&mut facet, t)).collect()
}

/// Whether two triangles sharing an edge lie in one plane, to round-off.
pub(crate) fn coplanar(verts: &[[f64; 3]], s: [usize; 3], t: [usize; 3]) -> bool {
    let Some(&d) = t.iter().find(|v| !s.contains(v)) else {
        return true;
    };
    let [a, b, c] = s.map(|v| verts[v]);
    let [u, v, w] = [b, c, verts[d]].map(|p| [0, 1, 2].map(|k| p[k] - a[k]));
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    dot(n, w).abs() <= 1e-10 * (dot(n, n) * dot(w, w)).sqrt()
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// A long, thin strip, as on the side of a cylinder: splitting its long
    /// edges leaves no thin triangle, and no point off them.
    #[test]
    fn a_strip_is_refined_along_its_length() {
        let v = [
            [0.0; 3],
            [10.0, 0.0, 0.0],
            [10.0, 0.5, 0.0],
            [0.0, 0.5, 0.0],
        ];
        let (verts, tris, parent) =
            refine_surface_to_edge_lengths(&v, &[[0, 1, 2], [0, 2, 3]], &[1.0; 2], &[0; 2]);
        assert_eq!(verts[..4], v);
        assert!(verts.iter().all(|p| p[1] == 0.0 || p[1] == 0.5));
        assert!(parent.iter().all(|&p| p < 2));
        assert!((30..=36).contains(&tris.len()), "{}", tris.len());
        let (mut area, mut least) = (0.0, 180.0f64);
        for t in &tris {
            let [a, b, c] = t.map(|i| verts[i]);
            let twice = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(twice > 0.0, "{t:?} is turned over");
            area += twice / 2.0;
            for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
                let angle = |s: [f64; 3]| (s[1] - p[1]).atan2(s[0] - p[0]).to_degrees();
                least = least.min((angle(r) - angle(q)).rem_euclid(360.0));
            }
        }
        assert!((area - 5.0).abs() < 1e-12, "{area}");
        assert!(least > 25.0, "{least}");
    }

    /// Build a unit cube mesh (12 triangles, outward normals) for testing.
    fn unit_cube() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let v = vec![
            [0.0, 0.0, 0.0], // 0
            [1.0, 0.0, 0.0], // 1
            [1.0, 1.0, 0.0], // 2
            [0.0, 1.0, 0.0], // 3
            [0.0, 0.0, 1.0], // 4
            [1.0, 0.0, 1.0], // 5
            [1.0, 1.0, 1.0], // 6
            [0.0, 1.0, 1.0], // 7
        ];
        // Outward-facing triangles (CCW when viewed from outside)
        let t = vec![
            // bottom (z=0) - normal -z
            [0, 2, 1],
            [0, 3, 2],
            // top (z=1) - normal +z
            [4, 5, 6],
            [4, 6, 7],
            // front (y=0) - normal -y
            [0, 1, 5],
            [0, 5, 4],
            // back (y=1) - normal +y
            [2, 3, 7],
            [2, 7, 6],
            // left (x=0) - normal -x
            [0, 4, 7],
            [0, 7, 3],
            // right (x=1) - normal +x
            [1, 2, 6],
            [1, 6, 5],
        ];
        (v, t)
    }

    #[test]
    fn surface_enclosed_volume_unit_cube() {
        let (v, t) = unit_cube();
        let vol = surface_enclosed_volume(&v, &t);
        assert!(
            (vol - 1.0).abs() < 1e-12,
            "unit cube enclosed volume should be 1.0, got {vol}"
        );
    }

    #[test]
    fn surface_enclosed_volume_orientation_independent() {
        let (v, t) = unit_cube();
        // Reverse every triangle's winding; the magnitude must be unchanged.
        let flipped: Vec<[usize; 3]> = t.iter().map(|tri| [tri[0], tri[2], tri[1]]).collect();
        let vol = surface_enclosed_volume(&v, &flipped);
        assert!(
            (vol - 1.0).abs() < 1e-12,
            "reversed winding should give the same magnitude, got {vol}"
        );
    }

    #[test]
    fn surface_enclosed_volume_mixed_winding() {
        // Per-face surface meshes are each oriented by their own surface
        // normal, so a concatenated boundary is not consistently wound. Under
        // a naive `|sum a.(b x c)|` the contributions partially cancel:
        // TruncatedCone reads 145.4 against a true 406.17. Flip half the
        // cube's triangles and the volume must not move.
        let (v, t) = unit_cube();
        let mixed: Vec<[usize; 3]> = t
            .iter()
            .enumerate()
            .map(|(i, tri)| {
                if i % 2 == 0 {
                    *tri
                } else {
                    [tri[0], tri[2], tri[1]]
                }
            })
            .collect();
        let vol = surface_enclosed_volume(&v, &mixed);
        assert!(
            (vol - 1.0).abs() < 1e-12,
            "inconsistently wound cube must still enclose 1.0, got {vol}"
        );
    }

    #[test]
    fn surface_enclosed_volume_hollow_subtracts_cavity() {
        // A hollow solid's surface has several components: an outer shell plus
        // sealed cavities. The material volume is outer MINUS cavity, not their
        // sum -- the naive version added them, so a coil casing came out at
        // 2.667e9 against a true 7.41e8.
        let (outer_v, outer_t) = unit_cube();
        // Inner cube of side 0.5 centred inside the unit cube.
        let inner_v: Vec<[f64; 3]> = outer_v
            .iter()
            .map(|p| [0.25 + p[0] * 0.5, 0.25 + p[1] * 0.5, 0.25 + p[2] * 0.5])
            .collect();
        let off = outer_v.len();
        let mut v = outer_v.clone();
        v.extend_from_slice(&inner_v);
        let mut tris = outer_t.clone();
        tris.extend(outer_t.iter().map(|f| [f[0] + off, f[1] + off, f[2] + off]));

        let vol = surface_enclosed_volume(&v, &tris);
        let expected = 1.0 - 0.5f64.powi(3);
        assert!(
            (vol - expected).abs() < 1e-12,
            "hollow cube should be {expected} (outer minus cavity), got {vol}"
        );
    }

    #[test]
    fn tet_mesh_volume_single_tet() {
        // Corner tetrahedron of the unit cube has volume 1/6.
        let v = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let t = vec![[0usize, 1, 2, 3]];
        let vol = tet_mesh_volume(&v, &t);
        assert!(
            (vol - 1.0 / 6.0).abs() < 1e-12,
            "unit corner tet volume should be 1/6, got {vol}"
        );
    }
}
