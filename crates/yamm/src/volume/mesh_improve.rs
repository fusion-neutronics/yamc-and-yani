//! Local mesh operations for tet mesh quality improvement.
//!
//! Iteratively applies two local operations to bring all tet edges
//! close to `target_edge_length`:
//!
//! 1. **Edge split**: split edges > split_threshold (default 1.4h)
//! 2. **Edge swap**: 2-to-3 flips to improve quality
//!
//! Before and after, flat tets (no volume) are flipped out of the mesh with
//! their neighbours, so dropping them does not leave holes. Last, the slivers
//! are taken out ([`slivers`]).
//!
//! Each operation is LOCAL and preserves mesh validity (no overlaps, no gaps).
use super::dethash::{HashMap, HashSet};
use super::optimize;
use super::predicates3d::{self, dist_sq_3d, orient_3d};
use super::slivers;
use smallvec::SmallVec;

// ── Adjacency data structure ─────────────────────────────────────────────

/// Tet mesh with adjacency for local operations.
pub struct TetMesh {
    pub vertices: Vec<[f64; 3]>,
    pub tets: Vec<[usize; 4]>,
    pub n_boundary: usize,
    /// Vertices that must be treated as ON THE SURFACE, beyond the leading
    /// `n_boundary` block. The cut-cell clip introduces vertices that lie
    /// exactly on boundary triangles but land in the interior index range, and
    /// without this a swap would happily dismantle a clipped boundary face and
    /// undo the conformity the clip just established - measured: the clip leaves
    /// the fill exact to 6.7e-15 before this pass and 9.8e-3 after it.
    pinned: Vec<bool>,
    /// vertex → list of tet indices containing that vertex
    pub(super) vert_tets: Vec<Vec<usize>>,
    /// sorted face → tet indices sharing that face (max 2)
    pub(super) face_tets: HashMap<[usize; 3], SmallVec<[usize; 2]>>,
    /// Bitmap of dead (tombstone) tets - avoids retain+reindex.
    pub(super) is_dead: Vec<bool>,
}

#[inline]
pub(super) fn sorted_face(mut a: usize, mut b: usize, mut c: usize) -> [usize; 3] {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        std::mem::swap(&mut b, &mut c);
    }
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    [a, b, c]
}

pub(super) fn tet_faces(t: &[usize; 4]) -> [[usize; 3]; 4] {
    [
        sorted_face(t[1], t[2], t[3]),
        sorted_face(t[0], t[2], t[3]),
        sorted_face(t[0], t[1], t[3]),
        sorted_face(t[0], t[1], t[2]),
    ]
}

fn sorted_edge(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn tet_vertices_are_unique(t: &[usize; 4]) -> bool {
    t[0] != t[1] && t[0] != t[2] && t[0] != t[3] && t[1] != t[2] && t[1] != t[3] && t[2] != t[3]
}

impl TetMesh {
    /// Build from raw vertices and tets, with an explicit on-surface set.
    /// `None` pins only the leading `n_boundary` vertices.
    pub fn new_pinned(
        vertices: Vec<[f64; 3]>,
        tets: Vec<[usize; 4]>,
        n_boundary: usize,
        pinned: Option<&[bool]>,
    ) -> Self {
        let n = tets.len();
        let mut pin = vec![false; vertices.len()];
        for (i, p) in pin.iter_mut().enumerate() {
            *p = i < n_boundary || pinned.map(|s| s.get(i) == Some(&true)).unwrap_or(false);
        }
        let mut mesh = TetMesh {
            vertices,
            tets,
            n_boundary,
            pinned: pin,
            vert_tets: Vec::new(),
            face_tets: HashMap::default(),
            is_dead: vec![false; n],
        };
        mesh.rebuild_adjacency();
        mesh
    }

    fn rebuild_adjacency(&mut self) {
        self.vert_tets = vec![Vec::new(); self.vertices.len()];
        self.face_tets.clear();
        self.face_tets.reserve(self.tets.len() * 2);

        for (ti, t) in self.tets.iter().enumerate() {
            if self.is_dead.get(ti).copied().unwrap_or(false) {
                continue;
            }
            debug_assert!(tet_vertices_are_unique(t));
            for &v in t {
                if v < self.vert_tets.len() {
                    self.vert_tets[v].push(ti);
                }
            }
            for f in &tet_faces(t) {
                self.face_tets.entry(*f).or_default().push(ti);
            }
        }
    }

    /// Extend vert_tets if new vertices were added.
    fn ensure_vert_tets(&mut self) {
        while self.vert_tets.len() < self.vertices.len() {
            self.vert_tets.push(Vec::new());
        }
    }

    /// Check if a vertex is on the boundary (first n_boundary vertices).
    fn is_boundary_vertex(&self, v: usize) -> bool {
        match self.pinned.get(v) {
            Some(&p) => p,
            None => v < self.n_boundary,
        }
    }

    /// Get all tets sharing an edge.
    fn tets_around_edge(&self, a: usize, b: usize) -> Vec<usize> {
        let mut result = Vec::new();
        if a < self.vert_tets.len() {
            for &ti in &self.vert_tets[a] {
                if !self.is_dead.get(ti).copied().unwrap_or(true) && self.tets[ti].contains(&b) {
                    result.push(ti);
                }
            }
        }
        result
    }

    /// Check if replacing a tet would create a negative-volume tet.
    fn has_positive_volume(&self, t: &[usize; 4]) -> bool {
        let vol = orient_3d(
            self.vertices[t[0]],
            self.vertices[t[1]],
            self.vertices[t[2]],
            self.vertices[t[3]],
        );
        vol > 1e-14
    }

    /// Mark a tet as dead (tombstone).
    fn kill_tet(&mut self, ti: usize) {
        self.is_dead[ti] = true;
    }

    /// Append a new live tet, registering it in the vertex→tet adjacency.
    ///
    /// The registration is LOAD-BEARING: without it, every tet
    /// created during a pass is invisible to `tets_around_edge`, so later
    /// splits in the same pass operate on INCOMPLETE rings - the missed
    /// children keep the original edge alive, the next pass re-collects it
    /// and splits it again, pushing an exact-duplicate midpoint vertex. That
    /// minted thousands of combinatorially-distinct coincident vertices
    /// (58% of the Cuboid@1.25 output!) plus partial-ring T-junction
    /// structure throughout the improved mesh.
    fn push_tet(&mut self, t: [usize; 4]) -> usize {
        debug_assert!(tet_vertices_are_unique(&t));
        let ti = self.tets.len();
        self.tets.push(t);
        self.is_dead.push(false);
        self.ensure_vert_tets();
        for &v in &t {
            if v < self.vert_tets.len() {
                self.vert_tets[v].push(ti);
            }
        }
        ti
    }

    /// Mark a tet dead and take it out of `face_tets`, so adjacency stays
    /// exact through a sequence of flips.
    pub(super) fn kill_tet_and_faces(&mut self, ti: usize) {
        self.is_dead[ti] = true;
        for f in tet_faces(&self.tets[ti]) {
            if let Some(v) = self.face_tets.get_mut(&f) {
                v.retain(|x| *x != ti);
                if v.is_empty() {
                    self.face_tets.remove(&f);
                }
            }
        }
    }

    /// Append a vertex inside the mesh.
    pub(super) fn push_vertex(&mut self, at: [f64; 3]) {
        self.vertices.push(at);
        self.pinned.push(false);
        self.ensure_vert_tets();
    }

    /// [`Self::push_tet`], registering the tet in `face_tets` too.
    pub(super) fn push_tet_and_faces(&mut self, t: [usize; 4]) -> usize {
        let ti = self.push_tet(t);
        for f in tet_faces(&t) {
            self.face_tets.entry(f).or_default().push(ti);
        }
        ti
    }

    pub(super) fn orient(&self, t: [usize; 4]) -> f64 {
        orient_3d(
            self.vertices[t[0]],
            self.vertices[t[1]],
            self.vertices[t[2]],
            self.vertices[t[3]],
        )
    }

    /// Compact dead tets and rebuild adjacency.
    pub(super) fn compact_and_rebuild(&mut self) {
        if self.is_dead.iter().any(|&d| d) {
            let mut write = 0;
            for read in 0..self.tets.len() {
                if !self.is_dead[read] {
                    self.tets[write] = self.tets[read];
                    write += 1;
                }
            }
            self.tets.truncate(write);
            self.is_dead.clear();
            self.is_dead.resize(write, false);
        }
        self.rebuild_adjacency();
    }
}

// ── Edge Split ──────────────────────────────────────────────────────────

/// Split all edges longer than `max_len`. Returns number of splits performed.
fn split_long_edges(mesh: &mut TetMesh, max_len: f64) -> usize {
    let max_len_sq = max_len * max_len;
    let mut splits = 0;

    // Collect edges to split - use Vec<bool> dedup instead of HashSet for speed.
    // Edge key: (min, max) mapped to a flat index isn't feasible for sparse vertex IDs,
    // so we use HashSet but with pre-allocated capacity.
    let mut edges_to_split: Vec<(usize, usize, f64)> = Vec::new();
    let est_edges = mesh.tets.len() * 2; // rough estimate of unique edges
    let mut seen_edges: HashSet<(usize, usize)> =
        HashSet::with_capacity_and_hasher(est_edges, Default::default());

    for (ti, t) in mesh.tets.iter().enumerate() {
        if mesh.is_dead.get(ti).copied().unwrap_or(false) {
            continue;
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                let e = sorted_edge(t[i], t[j]);
                if seen_edges.insert(e) {
                    let d = dist_sq_3d(mesh.vertices[e.0], mesh.vertices[e.1]);
                    if d > max_len_sq {
                        edges_to_split.push((e.0, e.1, d));
                    }
                }
            }
        }
    }

    // Sort longest first (using cached distance). DETERMINISM: the edges are
    // gathered via a HashSet (randomised insertion order), so equal-length edges
    // would otherwise be split in a per-run-random order - which changes the
    // refined tet count run-to-run. Break ties by the (sorted) vertex pair so
    // identical input → identical refinement.
    edges_to_split.sort_unstable_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap()
            .then_with(|| (a.0, a.1).cmp(&(b.0, b.1)))
    });

    for (va, vb, _) in edges_to_split {
        let pa = mesh.vertices[va];
        let pb = mesh.vertices[vb];
        // Always split at the LINEAR midpoint. Splitting the ring of tets
        // around edge (va,vb) at the linear midpoint is exactly
        // volume-preserving. Projecting the midpoint onto the boundary (the
        // former behaviour) was unsound: two boundary vertices are frequently
        // joined by an *interior chord* (not a surface edge), so projecting
        // its midpoint "onto the boundary" pulled interior points outward onto
        // the surface, bulging the surrounding tets OUTSIDE the triangulation
        // - inflating the volume (e.g. EllipticCylinder +52%) and pushing the
        // tet boundary off the DAGMC surface it must coincide with. The input
        // boundary triangulation is authoritative (it is the DAGMC surface),
        // so improvement must never move points off it.
        let mid = [
            (pa[0] + pb[0]) * 0.5,
            (pa[1] + pb[1]) * 0.5,
            (pa[2] + pb[2]) * 0.5,
        ];

        // Find all tets sharing this edge
        let ring = mesh.tets_around_edge(va, vb);
        if ring.is_empty() {
            continue;
        }

        // Add the midpoint vertex
        let mid_idx = mesh.vertices.len();
        // A midpoint between two on-surface vertices lies on that (planar)
        // boundary face, so it is on the surface too and must be pinned; if the
        // edge happened to be an interior chord instead, pinning it merely
        // forgoes a few swaps, which is the safe direction.
        let mid_pinned = mesh.is_boundary_vertex(va) && mesh.is_boundary_vertex(vb);
        mesh.vertices.push(mid);
        mesh.pinned.push(mid_pinned);
        mesh.ensure_vert_tets();

        // Each tet [va, vb, c, d] in the ring splits into two:
        // [va, mid, c, d] and [mid, vb, c, d]
        let mut new_tets: Vec<[usize; 4]> = Vec::with_capacity(ring.len() * 2);
        let mut old_tet_indices: Vec<usize> = Vec::with_capacity(ring.len());

        let mut valid = true;
        for &ti in &ring {
            let t = mesh.tets[ti];
            // Find the two vertices that are not va or vb
            let mut c = usize::MAX;
            let mut d = usize::MAX;
            for &v in &t {
                if v != va && v != vb {
                    if c == usize::MAX {
                        c = v;
                    } else {
                        d = v;
                    }
                }
            }
            if c == usize::MAX || d == usize::MAX {
                valid = false;
                break;
            }

            let mut t1 = [va, mid_idx, c, d];
            let mut t2 = [mid_idx, vb, c, d];

            // Fix orientation of split tets
            let v1 = orient_3d(
                mesh.vertices[t1[0]],
                mesh.vertices[t1[1]],
                mesh.vertices[t1[2]],
                mesh.vertices[t1[3]],
            );
            if v1 < 0.0 {
                t1.swap(2, 3);
            } else if v1.abs() < 1e-15 {
                valid = false;
                break;
            }

            let v2 = orient_3d(
                mesh.vertices[t2[0]],
                mesh.vertices[t2[1]],
                mesh.vertices[t2[2]],
                mesh.vertices[t2[3]],
            );
            if v2 < 0.0 {
                t2.swap(2, 3);
            } else if v2.abs() < 1e-15 {
                valid = false;
                break;
            }

            new_tets.push(t1);
            new_tets.push(t2);
            old_tet_indices.push(ti);
        }

        if !valid || new_tets.is_empty() {
            mesh.vertices.pop(); // revert midpoint
            continue;
        }

        // Mark old tets as dead, append new ones
        for &ti in &old_tet_indices {
            mesh.kill_tet(ti);
        }
        for nt in new_tets {
            mesh.push_tet(nt);
        }

        splits += 1;
    }

    if splits > 0 {
        mesh.compact_and_rebuild();
    }

    splits
}

// ── Edge Swap (2-to-3 flips) ───────────────────────────────────────────

/// Try to improve quality by swapping edges.
/// A 2-to-3 flip replaces 2 tets sharing a face with 3 tets sharing an edge.
/// Returns number of swaps performed.
fn swap_edges(mesh: &mut TetMesh, _target_h: f64) -> usize {
    let mut swaps = 0;

    // Iterate face_tets directly, collecting swaps to apply. DETERMINISM:
    // HashMap key iteration order is randomised per run, and the order faces are
    // swapped in changes the resulting mesh; sort by the (sorted) face vertices
    // so identical input → identical swap sequence.
    let mut faces: Vec<[usize; 3]> = mesh.face_tets.keys().copied().collect();
    faces.sort_unstable();

    for face in faces {
        let adj = match mesh.face_tets.get(&face) {
            Some(v) if v.len() == 2 => (v[0], v[1]),
            _ => continue,
        };
        let (ti, tj) = adj;
        if mesh.is_dead.get(ti).copied().unwrap_or(true)
            || mesh.is_dead.get(tj).copied().unwrap_or(true)
        {
            continue;
        }
        // STALENESS GUARD: earlier swaps REUSE tet slots in
        // place, so a `face_tets` entry can point at a slot that no longer
        // contains this face - the apex lookup below would then operate on an
        // unrelated tet and the "flip" would commit overlapping garbage.
        if !face.iter().all(|v| mesh.tets[ti].contains(v))
            || !face.iter().all(|v| mesh.tets[tj].contains(v))
        {
            continue;
        }

        // Get the two apices (vertices not on the shared face)
        let apex_i = mesh.tets[ti].iter().find(|&&v| !face.contains(&v)).copied();
        let apex_j = mesh.tets[tj].iter().find(|&&v| !face.contains(&v)).copied();
        let (Some(ai), Some(aj)) = (apex_i, apex_j) else {
            continue;
        };

        // Don't swap boundary faces
        if mesh.is_boundary_vertex(face[0])
            && mesh.is_boundary_vertex(face[1])
            && mesh.is_boundary_vertex(face[2])
        {
            continue;
        }

        // Quality of current config
        let q_before = {
            let qi = optimize::tet_quality(
                mesh.vertices[mesh.tets[ti][0]],
                mesh.vertices[mesh.tets[ti][1]],
                mesh.vertices[mesh.tets[ti][2]],
                mesh.vertices[mesh.tets[ti][3]],
            );
            let qj = optimize::tet_quality(
                mesh.vertices[mesh.tets[tj][0]],
                mesh.vertices[mesh.tets[tj][1]],
                mesh.vertices[mesh.tets[tj][2]],
                mesh.vertices[mesh.tets[tj][3]],
            );
            qi.min(qj)
        };

        // 2-to-3 flip: create 3 tets sharing edge (ai, aj)
        let (a, b, c) = (face[0], face[1], face[2]);
        let new_tets = [[a, b, ai, aj], [b, c, ai, aj], [c, a, ai, aj]];

        // Check all 3 new tets have positive volume and better quality
        let mut valid = true;
        let mut q_after = f64::MAX;
        for nt in &new_tets {
            if !mesh.has_positive_volume(nt) {
                valid = false;
                break;
            }
            let q = optimize::tet_quality(
                mesh.vertices[nt[0]],
                mesh.vertices[nt[1]],
                mesh.vertices[nt[2]],
                mesh.vertices[nt[3]],
            );
            q_after = q_after.min(q);
        }

        if !valid {
            continue;
        }

        // Only swap if quality improves by at least 5%
        if q_after <= q_before * 1.05 {
            continue;
        }

        // Apply the swap: reuse ti and tj slots, push third
        mesh.tets[ti] = new_tets[0];
        mesh.tets[tj] = new_tets[1];
        mesh.push_tet(new_tets[2]);
        swaps += 1;
    }

    if swaps > 0 {
        mesh.compact_and_rebuild();
    }
    swaps
}

// ── Flat tet removal ────────────────────────────────────────────────────

/// Volume at or below which a tet is flat: the threshold the improved mesh
/// drops degenerate tets at, and [`super::DEGENERATE_TET_VOLUME`].
const FLAT_VOLUME: f64 = 1e-12;

/// Remove the flat tets of `mesh` by flips with their neighbours, rather than
/// deleting them. Returns how many were removed; any left are dropped by the
/// caller.
///
/// A flat tet has four (nearly) coplanar corners. The carve leaves them where
/// four boundary points are coplanar, as on the side of a cone, whose quads
/// between two generators are planar: the tet sits between the surface's
/// triangulation of the quad and the interior tets' triangulation of it, the
/// other diagonal. Deleting it leaves those two triangulations facing each
/// other across a void, so the surface triangles stop being tet faces and
/// faces inside the volume bound the mesh, and the solid is not conformal
/// with its surface. Measured: the cone of the model zoo had 6 such tets of
/// 982 after the carve, and a nested spherical shell 374.
///
/// Three moves, each applied only when every new tet has volume above
/// [`FLAT_VOLUME`] and the tets it replaces hold the same volume, so it can
/// neither invert a tet nor move a face:
///
/// - **edge removal on an edge of the flat tet** with 3 to 7 tets around it
///   (with three, the 3-2 flip): on a quad's other diagonal, with the
///   surface on one side and an interior tet's apex on the other, the new
///   tets present the surface triangles;
/// - **2-3 across a face**: a corner lying inside the opposite face joins
///   the neighbour's apex;
/// - **re-meshing a cluster**: the flat tets touching this one, with up to
///   three layers of their neighbours, re-meshed as a star from one of the
///   region's corners or, failing that, from a new point inside it (for
///   stacks of flat tets no single flip undoes, as recovery leaves on a
///   planar region).
///
/// None removes a face of `protected` (the surface triangles), unless a flat
/// tet lies on it (a triangle recovery split with a point inside it, its
/// pieces now the surface), or a face bounding the mesh. Each move removes
/// at least one flat tet and makes none, so the loop ends.
fn remove_flat_tets(mesh: &mut TetMesh, protected: &HashSet<[usize; 3]>) -> usize {
    let flat6 = 6.0 * FLAT_VOLUME;
    let mut removed = 0;
    // A flip can open the way for another (two flat tets around one edge),
    // so sweep until a sweep removes none.
    loop {
        let flats: Vec<usize> = (0..mesh.tets.len())
            .filter(|&ti| !mesh.is_dead[ti] && mesh.orient(mesh.tets[ti]).abs() <= flat6)
            .collect();
        let before = removed;
        for ti in flats {
            if !mesh.is_dead[ti]
                && (remove_flat_tet(mesh, ti, protected, flat6)
                    || remesh_flat_cluster(mesh, ti, protected, flat6))
            {
                removed += 1;
            }
        }
        if removed == before {
            break;
        }
    }
    if removed > 0 {
        mesh.compact_and_rebuild();
    }
    removed
}

/// Remove the edge `pq` and the tets around it: the ring of their other
/// corners, a closed polygon, is cut into a fan of triangles from one corner,
/// and each triangle joined to `p` and to `q`. Tried from each corner in turn
/// (for three tets around the edge, the one triangle: the 3-2 flip), and
/// applied for the first fan whose tets all have volume above `flat6 / 6` and
/// hold the volume the old ones did. Rings over 7 tets are left alone.
fn remove_edge(
    mesh: &mut TetMesh,
    p: usize,
    q: usize,
    interior: &dyn Fn(&TetMesh, [usize; 3]) -> bool,
    flat6: f64,
) -> bool {
    let ring = mesh.tets_around_edge(p, q);
    if !(3..=7).contains(&ring.len()) {
        return false;
    }
    // The ring's corners in cyclic order: each tet joins two of them.
    let pairs: Vec<[usize; 2]> = ring
        .iter()
        .map(|&k| {
            let mut o = mesh.tets[k].into_iter().filter(|&v| v != p && v != q);
            [
                o.next().unwrap_or(usize::MAX),
                o.next().unwrap_or(usize::MAX),
            ]
        })
        .collect();
    let mut cycle = vec![pairs[0][0], pairs[0][1]];
    let mut used = vec![false; pairs.len()];
    used[0] = true;
    while cycle.len() < pairs.len() {
        let last = *cycle.last().unwrap();
        let Some(k) = (0..pairs.len()).find(|&k| !used[k] && pairs[k].contains(&last)) else {
            return false;
        };
        used[k] = true;
        cycle.push(if pairs[k][0] == last {
            pairs[k][1]
        } else {
            pairs[k][0]
        });
    }
    // closed: the last tet joins the last corner back to the first
    let Some(k) = (0..pairs.len()).find(|&k| !used[k]) else {
        return false;
    };
    if !(pairs[k].contains(&cycle[0]) && pairs[k].contains(cycle.last().unwrap())) {
        return false;
    }
    let mut corners = cycle.clone();
    corners.sort_unstable();
    corners.dedup();
    if corners.len() != cycle.len() || cycle.iter().any(|&v| !interior(mesh, [p, q, v])) {
        return false;
    }
    let old: f64 = ring.iter().map(|&k| mesh.orient(mesh.tets[k]).abs()).sum();
    let n = cycle.len();
    for start in 0..n {
        let c = |k: usize| cycle[(start + k) % n];
        let mut new = Vec::with_capacity(2 * (n - 2));
        let mut volume = 0.0;
        let mut sign = 0.0;
        let mut ok = true;
        for k in 1..n - 1 {
            for apex in [p, q] {
                let mut t = [apex, c(0), c(k), c(k + 1)];
                let o = mesh.orient(t);
                // every tet on p's side one way, on q's the other
                let s = if apex == p { o } else { -o };
                if o.abs() <= flat6 || s * sign < 0.0 {
                    ok = false;
                    break;
                }
                sign = s.signum();
                volume += o.abs();
                if o < 0.0 {
                    t.swap(2, 3);
                }
                new.push(t);
            }
            if !ok {
                break;
            }
        }
        if !ok || (volume - old).abs() > 1e-9 * old.max(flat6) {
            continue;
        }
        for &k in &ring {
            mesh.kill_tet_and_faces(k);
        }
        for t in new {
            mesh.push_tet_and_faces(t);
        }
        return true;
    }
    false
}

/// Re-mesh the flat tet `ti`, the flat tets it touches and their
/// neighbours as a star from one of their corners, for the flat tets no flip
/// removes: the stacks of flat tets the coplanar-region recovery builds, and
/// flat tets on a plane its neighbours also lie in. The region `U` is grown
/// by a layer of neighbours at a time, up to three. It is re-meshed only if
/// a corner of `U` sees every face of its boundary not through that corner
/// from inside, by more than `flat6 / 6` of volume each, and the new tets
/// hold the volume the old ones did: then joining that corner to each such
/// face fills `U` exactly and keeps its boundary faces, the surface's among
/// them. Returns whether it did.
fn remesh_flat_cluster(
    mesh: &mut TetMesh,
    ti: usize,
    protected: &HashSet<[usize; 3]>,
    flat6: f64,
) -> bool {
    let is_flat = |mesh: &TetMesh, k: usize| mesh.orient(mesh.tets[k]).abs() <= flat6;
    let neighbours = |mesh: &TetMesh, k: usize| -> Vec<usize> {
        tet_faces(&mesh.tets[k])
            .iter()
            .filter_map(|f| mesh.face_tets.get(f))
            .flat_map(|v| v.iter().copied())
            .filter(|&j| j != k && !mesh.is_dead[j])
            .collect()
    };
    // the flat tets connected to `ti` through faces
    let mut region: Vec<usize> = vec![ti];
    let mut seen: HashSet<usize> = HashSet::default();
    seen.insert(ti);
    let mut i = 0;
    while i < region.len() {
        for j in neighbours(mesh, region[i]) {
            if is_flat(mesh, j) && seen.insert(j) {
                region.push(j);
            }
        }
        i += 1;
        if region.len() > 64 {
            return false;
        }
    }
    for _layer in 0..3 {
        let grown: Vec<usize> = region
            .iter()
            .flat_map(|&k| neighbours(mesh, k))
            .filter(|j| !seen.contains(j))
            .collect();
        for j in grown {
            if seen.insert(j) {
                region.push(j);
            }
        }
        if region.len() > 256 {
            return false;
        }
        region.sort_unstable();
        if let Some((new, point)) = star_remesh(mesh, &region, protected, flat6) {
            for &k in &region {
                mesh.kill_tet_and_faces(k);
            }
            let centre = point.map(|x| {
                mesh.push_vertex(x);
                mesh.vertices.len() - 1
            });
            for mut t in new {
                if t[3] == usize::MAX {
                    t[3] = centre.expect("a star from a new point has the point");
                }
                mesh.push_tet_and_faces(t);
            }
            return true;
        }
    }
    false
}

/// The tets that fill the union of `region` as a star from one of its
/// corners, if one sees its whole boundary from inside (see
/// [`remesh_flat_cluster`]).
fn star_remesh(
    mesh: &TetMesh,
    region: &[usize],
    protected: &HashSet<[usize; 3]>,
    flat6: f64,
) -> Option<(Vec<[usize; 4]>, Option<[f64; 3]>)> {
    let inside: HashSet<usize> = region.iter().copied().collect();
    // Boundary faces of the region, each oriented so that orient(face, x) is
    // positive for x inside, where a non-flat tet says so: the region's tet
    // on it, or the tet across it outside. Faces between two region tets go,
    // so none may be a surface triangle.
    let mut boundary: Vec<([usize; 3], Option<bool>)> = Vec::new();
    for &k in region {
        let t = mesh.tets[k];
        let o = mesh.orient(t);
        for (fi, f) in tet_faces(&t).into_iter().enumerate() {
            let across = mesh
                .face_tets
                .get(&f)
                .and_then(|v| v.iter().find(|&&j| j != k));
            if across.is_some_and(|j| inside.contains(j)) {
                if surface_face(mesh, protected, f, flat6) {
                    return None;
                }
                continue;
            }
            // inward orientation of the face opposite t[fi] in a positive tet
            let inward = match fi {
                0 => [t[1], t[3], t[2]],
                1 => [t[0], t[2], t[3]],
                2 => [t[0], t[3], t[1]],
                _ => [t[0], t[1], t[2]],
            };
            let sign = if o.abs() > flat6 {
                Some(o > 0.0)
            } else if let Some(&j) = across {
                let apex = *mesh.tets[j].iter().find(|v| !f.contains(v))?;
                let oj = mesh.orient([inward[0], inward[1], inward[2], apex]);
                // the outside tet's apex lies on the negative side
                (oj.abs() > flat6).then_some(oj < 0.0)
            } else {
                None
            };
            boundary.push((inward, sign));
        }
    }
    // Faces whose side no tet decides take it from their neighbours: across
    // a shared edge, two consistently oriented faces run it opposite ways.
    let mut faces: Vec<Option<[usize; 3]>> = boundary
        .iter()
        .map(|&(f, s)| s.map(|up| if up { f } else { [f[0], f[2], f[1]] }))
        .collect();
    loop {
        let mut directed: HashMap<(usize, usize), bool> = HashMap::default();
        for f in faces.iter().flatten() {
            for e in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                directed.insert(e, true);
            }
        }
        let mut changed = false;
        for (k, (f, _)) in boundary.iter().enumerate() {
            if faces[k].is_some() {
                continue;
            }
            let edges = [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])];
            if edges.iter().any(|&(a, b)| directed.contains_key(&(b, a))) {
                faces[k] = Some(*f);
                changed = true;
            } else if edges.iter().any(|&(a, b)| directed.contains_key(&(a, b))) {
                faces[k] = Some([f[0], f[2], f[1]]);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let faces: Vec<[usize; 3]> = faces.into_iter().collect::<Option<_>>()?;
    let old: f64 = region
        .iter()
        .map(|&k| mesh.orient(mesh.tets[k]).abs())
        .sum();
    let mut corners: Vec<usize> = faces.iter().flatten().copied().collect();
    corners.sort_unstable();
    corners.dedup();
    'corner: for v in corners {
        let mut new = Vec::new();
        let mut volume = 0.0;
        for f in &faces {
            if f.contains(&v) {
                continue;
            }
            let t = [f[0], f[1], f[2], v];
            let o = mesh.orient(t);
            if o <= flat6 {
                continue 'corner;
            }
            volume += o;
            new.push(t);
        }
        if (volume - old).abs() <= 1e-9 * old.max(flat6) {
            return Some((new, None));
        }
    }
    // No corner sees it all: try a new point inside the region, its centroid
    // or one of its tets', as the centre. The surface keeps its triangles;
    // the point is one more interior vertex.
    let centroid = |t: [usize; 4]| {
        let p = t.map(|i| mesh.vertices[i]);
        [0, 1, 2].map(|k| (p[0][k] + p[1][k] + p[2][k] + p[3][k]) / 4.0)
    };
    let mut candidates = Vec::with_capacity(region.len() + 1);
    let mut weighted = [0.0; 3];
    for &k in region {
        let c = centroid(mesh.tets[k]);
        let w = mesh.orient(mesh.tets[k]).abs() / old.max(f64::MIN_POSITIVE);
        for d in 0..3 {
            weighted[d] += w * c[d];
        }
        candidates.push(c);
    }
    candidates.insert(0, weighted);
    'point: for x in candidates {
        let mut new = Vec::with_capacity(faces.len());
        let mut volume = 0.0;
        for f in &faces {
            let o = orient_3d(
                mesh.vertices[f[0]],
                mesh.vertices[f[1]],
                mesh.vertices[f[2]],
                x,
            );
            if o <= flat6 {
                continue 'point;
            }
            volume += o;
            // usize::MAX stands for the new point until it has an index
            new.push([f[0], f[1], f[2], usize::MAX]);
        }
        if (volume - old).abs() <= 1e-9 * old.max(flat6) {
            return Some((new, Some(x)));
        }
    }
    None
}

/// Whether the sorted face `f` is a surface triangle a flip must keep: one
/// of `protected`, unless a flat tet lies on it. That is a point the carve's
/// recovery put on the triangle, splitting it, so the surface there is the
/// pieces and the whole triangle may go.
fn surface_face(
    mesh: &TetMesh,
    protected: &HashSet<[usize; 3]>,
    f: [usize; 3],
    flat6: f64,
) -> bool {
    protected.contains(&f)
        && !mesh
            .face_tets
            .get(&f)
            .is_some_and(|v| v.iter().any(|&k| mesh.orient(mesh.tets[k]).abs() <= flat6))
}

/// One flip of [`remove_flat_tets`] taking the flat tet `ti` out, if any
/// applies.
fn remove_flat_tet(
    mesh: &mut TetMesh,
    ti: usize,
    protected: &HashSet<[usize; 3]>,
    flat6: f64,
) -> bool {
    let t = mesh.tets[ti];
    // A face a flip may remove: inside the mesh, and not a surface triangle.
    let interior = |mesh: &TetMesh, f: [usize; 3]| {
        let f = sorted_face(f[0], f[1], f[2]);
        mesh.face_tets.get(&f).is_some_and(|v| v.len() == 2)
            && !surface_face(mesh, protected, f, flat6)
    };
    let conserved = |old: f64, new: f64| (new - old).abs() <= 1e-9 * old.max(flat6);

    // Edge removal (3-2 for three tets around the edge).
    for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
        if remove_edge(mesh, t[i], t[j], &interior, flat6) {
            return true;
        }
    }

    // 2-3 across a face.
    for (fi, f) in tet_faces(&t).into_iter().enumerate() {
        if !interior(mesh, f) {
            continue;
        }
        let v = t[fi];
        let Some(&nb) = mesh.face_tets[&f].iter().find(|&&k| k != ti) else {
            continue;
        };
        let Some(&e) = mesh.tets[nb].iter().find(|x| !f.contains(x)) else {
            continue;
        };
        let [a, b, c] = f;
        let o = mesh.orient([a, b, c, e]);
        let mut new = [[a, b, v, e], [b, c, v, e], [c, a, v, e]];
        let on = new.map(|n| mesh.orient(n));
        if o.abs() <= flat6 || on.iter().any(|&x| x * o <= 0.0 || x.abs() <= flat6) {
            continue;
        }
        let old = mesh.orient(t).abs() + o.abs();
        if !conserved(old, on.iter().map(|x| x.abs()).sum()) {
            continue;
        }
        for (n, x) in new.iter_mut().zip(on) {
            if x < 0.0 {
                n.swap(2, 3);
            }
        }
        mesh.kill_tet_and_faces(ti);
        mesh.kill_tet_and_faces(nb);
        for n in new {
            mesh.push_tet_and_faces(n);
        }
        return true;
    }
    false
}

// ── Main improvement loop ───────────────────────────────────────────────

/// Edges longer than this multiple of the target edge length are split.
pub(crate) const SPLIT_FACTOR: f64 = 1.4;

/// Improve a tet mesh to bring all edges close to target_edge_length.
///
/// Iterates: split → swap until convergence.
// One more argument than clippy's default taste allows. The alternative is an
// options struct for three call sites, which would obscure rather than clarify;
// `predicates3d` takes the same allow for the same reason.
#[allow(clippy::too_many_arguments)]
pub fn improve_mesh(
    vertices: &mut Vec<[f64; 3]>,
    tets: &mut Vec<[usize; 4]>,
    n_boundary: usize,
    boundary_vertices: &[[f64; 3]],
    boundary_triangles: &[[usize; 3]],
    target_edge_length: f64,
    max_passes: usize,
    pinned: Option<&[bool]>,
) {
    let split_threshold = target_edge_length * SPLIT_FACTOR;
    // Boundary stays fixed: edge splits use the linear midpoint, so the input
    // surface triangulation (the authoritative DAGMC surface) is never moved.
    let _ = boundary_vertices;
    let surface: HashSet<[usize; 3]> = boundary_triangles
        .iter()
        .map(|t| sorted_face(t[0], t[1], t[2]))
        .collect();

    let mut mesh = TetMesh::new_pinned(
        std::mem::take(vertices),
        std::mem::take(tets),
        n_boundary,
        pinned,
    );

    // Flat tets block the splits of every edge they hold; take them out first.
    let flats_in = remove_flat_tets(&mut mesh, &surface);

    for pass in 0..max_passes {
        let splits = split_long_edges(&mut mesh, split_threshold);
        let swaps = swap_edges(&mut mesh, target_edge_length);
        crate::progress!(
            "    [improve] pass {}/{}: {} splits, {} swaps, {} tets",
            pass + 1,
            max_passes,
            splits,
            swaps,
            mesh.tets.len()
        );

        if splits == 0 && swaps == 0 {
            break;
        }
        // Early exit when work is negligible relative to mesh size (<0.01% of tets modified).
        // Late passes on large meshes do tiny work but still rebuild adjacency.
        if (splits + swaps) * 10_000 < mesh.tets.len() {
            crate::progress!("    [improve] converged (< 0.01% tets modified)");
            break;
        }
    }

    let flats_out = remove_flat_tets(&mut mesh, &surface);
    if flats_in + flats_out > 0 {
        crate::progress!("    [improve] removed {flats_in} + {flats_out} flat tets by flips");
    }

    slivers::remove_slivers(&mut mesh, &surface, split_threshold);

    for t in 0..mesh.tets.len() {
        if mesh.orient(mesh.tets[t]) < 0.0 {
            mesh.tets[t].swap(2, 3);
        }
    }

    // Drop the degenerate tets that are left.
    // Threshold 1e-12 ABSOLUTE - the quality bar the zoo asserts (and far
    // below any real tet: the smallest legitimate elements are
    // ~(0.1·target)³). A dropped tet leaves a hole: its faces bound the mesh
    // inside the volume, or the surface triangles it presented go bare, so
    // the tets are no longer conformal with their surface. `mesh_volume`
    // refuses a mesh with such faces rather than returning it.
    mesh.tets.retain(|t| {
        predicates3d::tet_volume(
            mesh.vertices[t[0]],
            mesh.vertices[t[1]],
            mesh.vertices[t[2]],
            mesh.vertices[t[3]],
        )
        .abs()
            > 1e-12
    });

    // Collapses leave vertices no tet has. The boundary's stay all the same.
    let mut used = vec![false; mesh.vertices.len()];
    used[..n_boundary].fill(true);
    mesh.tets.iter().flatten().for_each(|&v| used[v] = true);
    let mut index = vec![0; used.len()];
    for v in 0..used.len() {
        if used[v] {
            index[v] = vertices.len();
            vertices.push(mesh.vertices[v]);
        }
    }
    *tets = mesh.tets.iter().map(|t| t.map(|v| index[v])).collect();
}

// ── Tests ───────────────────────────────────────────────────────────────

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(mesh: &TetMesh) -> f64 {
        mesh.tets.iter().map(|&t| mesh.orient(t) / 6.0).sum()
    }

    /// The faces bounding the mesh (in one tet only), sorted.
    fn bounding_faces(mesh: &TetMesh) -> Vec<[usize; 3]> {
        let mut out: Vec<[usize; 3]> = mesh
            .face_tets
            .iter()
            .filter(|(_, v)| v.len() == 1)
            .map(|(f, _)| *f)
            .collect();
        out.sort_unstable();
        out
    }

    /// The carve's pillow on a planar quad: a flat tet between the surface's
    /// triangles (diagonal ab) and the interior tets' (diagonal cd). Deleting
    /// it would leave the surface triangles bare; the 3-2 flip on cd puts
    /// them on the interior tets instead.
    #[test]
    fn a_flat_tet_on_the_surface_is_flipped_out() {
        let (a, b, c, d, e) = (0, 1, 2, 3, 4);
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, -1.0],
        ];
        let mut tets = vec![[a, b, c, d], [a, c, d, e], [b, c, d, e]];
        for t in &mut tets {
            if orient_3d(
                vertices[t[0]],
                vertices[t[1]],
                vertices[t[2]],
                vertices[t[3]],
            ) < 0.0
            {
                t.swap(2, 3);
            }
        }
        let mut mesh = TetMesh::new_pinned(vertices, tets, 5, None);
        let surface: HashSet<[usize; 3]> = [[a, b, c], [a, b, d]]
            .into_iter()
            .map(|f| sorted_face(f[0], f[1], f[2]))
            .collect();
        let before = volume(&mesh);

        assert_eq!(remove_flat_tets(&mut mesh, &surface), 1);
        assert_eq!(mesh.tets.len(), 2);
        assert!(mesh
            .tets
            .iter()
            .all(|&t| mesh.orient(t) > 6.0 * FLAT_VOLUME));
        assert!((volume(&mesh) - before).abs() < 1e-15);
        let bounding = bounding_faces(&mesh);
        for f in &surface {
            assert!(
                bounding.contains(f),
                "surface triangle {f:?} is not a tet face"
            );
        }
        // the pyramid's four sides and the two surface triangles, nothing else
        assert_eq!(bounding.len(), 6, "{bounding:?}");
    }

    /// A point recovery put inside a surface triangle, with the flat tet it
    /// makes with that triangle: the 2-3 flip joins the point to the apex
    /// beyond, though the whole triangle is one of the surface's (the
    /// surface there is now its three pieces).
    #[test]
    fn a_flat_tet_on_a_split_surface_triangle_is_flipped_out() {
        let (a, b, c, v, e) = (0, 1, 2, 3, 4);
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.3, 0.3, 1.0],
        ];
        let mut tets = vec![[a, b, c, v], [a, b, c, e]];
        if orient_3d(vertices[a], vertices[b], vertices[c], vertices[e]) < 0.0 {
            tets[1].swap(2, 3);
        }
        let mut mesh = TetMesh::new_pinned(vertices, tets, 5, None);
        let surface: HashSet<[usize; 3]> = [sorted_face(a, b, c)].into_iter().collect();
        let before = volume(&mesh);

        assert_eq!(remove_flat_tets(&mut mesh, &surface), 1);
        assert_eq!(mesh.tets.len(), 3);
        assert!(mesh
            .tets
            .iter()
            .all(|&t| mesh.orient(t) > 6.0 * FLAT_VOLUME));
        assert!((volume(&mesh) - before).abs() < 1e-15);
        let bounding = bounding_faces(&mesh);
        for f in [[a, b, v], [b, c, v], [a, c, v]] {
            assert!(
                bounding.contains(&sorted_face(f[0], f[1], f[2])),
                "{f:?} is not a tet face"
            );
        }
    }

    /// A flat tet with no neighbours has no volume to share: no move can
    /// remove it, so it is left for the caller to drop.
    #[test]
    fn a_lone_flat_tet_is_left_for_the_caller() {
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let mut mesh = TetMesh::new_pinned(vertices, vec![[0, 1, 2, 3]], 4, None);
        let surface: HashSet<[usize; 3]> = HashSet::default();

        assert_eq!(remove_flat_tets(&mut mesh, &surface), 0);
        assert_eq!(mesh.tets, vec![[0, 1, 2, 3]]);
        assert_eq!(mesh.vertices.len(), 4);
    }

    #[test]
    fn three_element_face_sort_matches_slice_sort() {
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    let mut expected = [a, b, c];
                    expected.sort();
                    assert_eq!(sorted_face(a, b, c), expected);
                }
            }
        }
    }

    #[test]
    fn vertex_tet_adjacency_has_unique_indices() {
        let vertices = vec![[0.0; 3]; 6];
        let tets = vec![[0, 1, 2, 3], [0, 1, 3, 4], [0, 2, 4, 5]];
        let mut mesh = TetMesh::new_pinned(vertices, tets, 0, None);

        for adjacent in &mesh.vert_tets {
            assert!(adjacent.windows(2).all(|pair| pair[0] < pair[1]));
        }

        let new_tet = mesh.push_tet([0, 1, 4, 5]);
        for adjacent in &mesh.vert_tets {
            assert!(adjacent.iter().filter(|&&ti| ti == new_tet).count() <= 1);
        }
        for &v in &mesh.tets[new_tet] {
            assert_eq!(
                mesh.vert_tets[v]
                    .iter()
                    .filter(|&&ti| ti == new_tet)
                    .count(),
                1
            );
        }
        assert_eq!(mesh.tets_around_edge(0, 1), vec![0, 1, new_tet]);
    }

    #[test]
    fn test_split_reduces_max_edge() {
        // Use Delaunay to get a proper mesh with correct orientation
        use super::super::delaunay3d::Delaunay3D;

        let mut pts = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [2.0, 2.0, 2.0],
            [0.0, 2.0, 2.0],
            [1.0, 1.0, 1.0],
        ];
        let dt = Delaunay3D::new(&pts);
        let mut tets = dt.extract_tets();
        let n_boundary = 8;

        // Fix orientation
        for t in &mut tets {
            let vol = predicates3d::tet_volume(pts[t[0]], pts[t[1]], pts[t[2]], pts[t[3]]);
            if vol < 0.0 {
                t.swap(2, 3);
            }
        }

        let mut max_before = 0.0_f64;
        for t in &tets {
            for i in 0..4 {
                for j in (i + 1)..4 {
                    let d = dist_sq_3d(pts[t[i]], pts[t[j]]).sqrt();
                    max_before = max_before.max(d);
                }
            }
        }

        let tets_before = tets.len();
        let bv = pts[..n_boundary].to_vec();
        let bt: Vec<[usize; 3]> = vec![]; // no boundary tris for this test
        improve_mesh(&mut pts, &mut tets, n_boundary, &bv, &bt, 0.8, 10, None);

        let mut max_after = 0.0_f64;
        for t in &tets {
            for i in 0..4 {
                for j in (i + 1)..4 {
                    let d = dist_sq_3d(pts[t[i]], pts[t[j]]).sqrt();
                    max_after = max_after.max(d);
                }
            }
        }

        assert!(
            tets.len() >= tets_before,
            "Should have at least as many tets"
        );
        // Max edge should be bounded by split threshold (1.4 * 0.8 = 1.12)
        assert!(
            max_after < 1.2,
            "Max edge {max_after:.2} should be < 1.2 after improvement"
        );

        for t in &tets {
            let vol = predicates3d::tet_volume(pts[t[0]], pts[t[1]], pts[t[2]], pts[t[3]]);
            assert!(vol > 0.0, "Tet has non-positive volume: {vol}");
        }
    }
}
