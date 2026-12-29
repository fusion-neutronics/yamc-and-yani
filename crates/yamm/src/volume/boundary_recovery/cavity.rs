//! Recovery of a missing face by re-triangulating the cavity of tets it passes
//! through.

use super::*;

/// The missing face, and the surface faces its recovery must keep.
struct Target<'a> {
    face: [usize; 3],
    /// Its corners.
    corners: [[f64; 3]; 3],
    /// Stands for the direction into the face from its edges and vertices.
    centroid: [f64; 3],
    walls: &'a HashSet<[usize; 3]>,
}

impl<'a> Target<'a> {
    fn new(tets: &Delaunay3D, face: [usize; 3], walls: &'a HashSet<[usize; 3]>) -> Self {
        let corners = face.map(|v| tets.vertices[v]);
        let [a, b, c] = corners;
        Self {
            face,
            corners,
            centroid: std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.0),
            walls,
        }
    }

    /// Is `face` another surface face? The target itself never is, so callers
    /// may pass their full list of surface faces.
    fn is_wall(&self, face: [usize; 3]) -> bool {
        let face = sorted(face);
        face != sorted(self.face) && self.walls.contains(&face)
    }

    /// Does an edge of the tet, clear of the target's vertices, cross it?
    fn is_crossed_by(&self, tets: &Delaunay3D, verts: [usize; 4]) -> bool {
        let [a, b, c] = self.corners;
        let free = verts.iter().filter(|v| !self.face.contains(v));
        let free: Vec<([f64; 3], f64)> = free
            .map(|&v| tets.vertices[v])
            .map(|p| (p, orient_3d(a, b, c, p)))
            .collect();
        // Cheap reject: it must reach clearly to both sides of the plane.
        free.iter().any(|p| p.1 > 1e-14)
            && free.iter().any(|p| p.1 < -1e-14)
            && free.iter().enumerate().any(|(i, &(p, op))| {
                free[i + 1..]
                    .iter()
                    .any(|&(q, oq)| op * oq < 0.0 && edge_crosses_triangle(a, b, c, p, q))
            })
    }

    /// Does the target pass through a tet that touches it only at an edge or a
    /// vertex: is the way to the centroid strictly inside the wedge at that
    /// edge, or the cone at that vertex?
    ///
    /// Of the two tets on a surface face that shares an edge with the target,
    /// only the one on the target's side qualifies, so that face stays on the
    /// cavity boundary.
    fn enters(&self, tets: &Delaunay3D, verts: [usize; 4]) -> bool {
        let points = |keep: bool| -> Vec<[f64; 3]> {
            let picked = verts.iter().filter(|v| self.face.contains(v) == keep);
            picked.map(|&v| tets.vertices[v]).collect()
        };
        // On the inner side of the face (p, q, r) of a tet, whose fourth
        // vertex is `apex`.
        let inside =
            |p, q, r, apex| orient_3d(p, q, r, self.centroid) * orient_3d(p, q, r, apex) > 0.0;
        let (shared, others) = (points(true), points(false));
        match (&shared[..], &others[..]) {
            (&[u, w], &[x, y]) => inside(u, w, x, y) && inside(u, w, y, x),
            (&[t], &[p, q, r]) => inside(t, p, q, r) && inside(t, q, r, p) && inside(t, r, p, q),
            _ => false,
        }
    }
}

fn sorted(mut face: [usize; 3]) -> [usize; 3] {
    face.sort_unstable();
    face
}

/// Recover the missing face \[a, b, c\] by re-triangulating the cavity of tets
/// it passes through, enlarged until its boundary can be kept.
///
/// `walls` are the surface faces (sorted; the target may be among them). The
/// cavity never holds the tets on both sides of one, so they bound it and are
/// PRESERVED. Without this, recovering one face destroys its neighbours, and
/// the carve then leaks elsewhere. An empty set leaves the cavity
/// unconstrained.
pub(super) fn recover_face_by_cavity(
    tets: &mut Delaunay3D,
    a: usize,
    b: usize,
    c: usize,
    walls: &HashSet<[usize; 3]>,
) -> bool {
    let target = Target::new(tets, [a, b, c], walls);
    let mut cavity = find_cavity(tets, &target);
    evict_beyond_walls(tets, &target, &mut cavity);
    if cavity.is_empty() {
        return false;
    }
    // Against runaway enlargement on complex models.
    let max_size = (tets.tets.len() / 4).max(20);
    for _ in 0..50 {
        if cavity.len() > max_size {
            return false;
        }
        // Everything below is driven off the sorted order, so that the set's
        // own order reaches neither the lists `delaunize_cavity` works on, the
        // last bits of the volumes, nor the indices the new tets get.
        let mut members: Vec<usize> = cavity.iter().copied().collect();
        members.sort_unstable();
        let shell = cavity_shell(tets, &members, &cavity);
        let faces: Vec<[usize; 3]> = shell.iter().map(|s| s.1).collect();
        let old: Vec<[usize; 4]> = members.iter().map(|&t| tets.tets[t].verts).collect();
        let verts = cavity_vertices(&old, target.face);
        match delaunize_cavity(&tets.vertices, target.face, &verts, &faces, &old) {
            Ok(new) => {
                return replace_cavity(tets, &members, &shell, &new)
                    && face_exists_in_tets(tets, a, b, c);
            }
            Err(missing) => match tet_to_absorb(tets, &target, &cavity, &shell, sorted(missing)) {
                Some(ti) => cavity.insert(ti),
                None => return false,
            },
        };
    }
    false
}

/// The tets the target passes through: those with an edge that crosses it, and
/// those it enters from an edge or vertex they share. The latter are all there
/// is when nothing obstructs the face.
///
/// The centroid is one direction, and the face spans more, so this can miss
/// some; enlarging the cavity completes it.
fn find_cavity(tets: &Delaunay3D, target: &Target) -> HashSet<usize> {
    let [a, b, c] = target.face;
    let mut cavity: HashSet<usize> = HashSet::default();
    let usable = |i: usize| {
        let v = tets.tets[i].verts;
        tets.is_live(i) && !v.contains(&INFINITE) && !target.face.iter().all(|t| v.contains(t))
    };
    for i in collect_tri_local_candidates(tets, a, b, c) {
        if usable(i) && target.is_crossed_by(tets, tets.tets[i].verts) {
            cavity.insert(i);
        }
    }
    let mut touching: Vec<usize> = target.face.iter().flat_map(|&v| star(tets, v)).collect();
    touching.sort_unstable();
    touching.dedup();
    for i in touching {
        if !cavity.contains(&i) && usable(i) && target.enters(tets, tets.tets[i].verts) {
            cavity.insert(i);
        }
    }
    cavity
}

/// The live finite tets at vertex `v`, in index order.
fn star(tets: &Delaunay3D, v: usize) -> Vec<usize> {
    let mut star = tets_incident_to_vertex(tets, v);
    star.sort_unstable();
    star
}

/// Where the cavity holds the tets on both sides of a wall, drop the one
/// beyond the wall as seen from the target. The re-triangulation keeps only
/// what bounds the cavity, so it would destroy a wall inside it.
fn evict_beyond_walls(tets: &Delaunay3D, target: &Target, cavity: &mut HashSet<usize>) {
    for i in cavity.iter().copied().collect::<Vec<_>>() {
        if !cavity.contains(&i) {
            continue;
        }
        let v = tets.tets[i].verts;
        for fi in 0..4 {
            let face = delaunay3d::opposite_face(v, fi);
            let nb = tets.tets[i].adj[fi];
            if !target.is_wall(face) || !cavity.contains(&nb) {
                continue;
            }
            let [p, q, r] = face.map(|x| tets.vertices[x]);
            let to_target = orient_3d(p, q, r, target.centroid);
            let to_apex = orient_3d(p, q, r, tets.vertices[v[fi]]);
            let near = to_target * to_apex > 0.0;
            cavity.remove(if near { &nb } else { &i });
        }
    }
}

/// The boundary faces of the cavity, each with the tet outside it
/// (`usize::MAX` for none).
fn cavity_shell(
    tets: &Delaunay3D,
    members: &[usize],
    cavity: &HashSet<usize>,
) -> Vec<(usize, [usize; 3])> {
    let faces = members.iter().flat_map(|&ti| {
        let Tet { verts, adj } = &tets.tets[ti];
        (0..4).map(|fi| (adj[fi], delaunay3d::opposite_face(*verts, fi)))
    });
    faces.filter(|(nb, _)| !cavity.contains(nb)).collect()
}

/// The vertices of the cavity, less those of the target, in order of first use.
fn cavity_vertices(members: &[[usize; 4]], target: [usize; 3]) -> Vec<usize> {
    let mut seen: HashSet<usize> = target.into_iter().collect();
    let verts = members.iter().flatten().copied();
    verts.filter(|&v| seen.insert(v)).collect()
}

/// Swap the cavity for its new tets, and link those to each other and to the
/// tets around them. False, and no change, unless they fill it exactly: a loss
/// of volume is a gap, and a gain is an overlap with the mesh outside. Flat
/// tets have no volume, so the outer faces must match too.
fn replace_cavity(
    tets: &mut Delaunay3D,
    members: &[usize],
    shell: &[(usize, [usize; 3])],
    new: &[[usize; 4]],
) -> bool {
    let old_volume = flipvol_of(tets, members);
    let new_volume = flipvol_of_candidates(tets, new);
    let tolerance = (old_volume * 1e-9).max(1e-14);
    let fills = old_volume <= 1e-15 || (new_volume - old_volume).abs() <= tolerance;
    if !fills || !bounded_by(new, shell) {
        return false;
    }
    for &ti in members {
        tets.free_tet(ti);
    }
    let new: Vec<usize> = new
        .iter()
        .map(|&verts| {
            tets.alloc_tet(Tet {
                verts,
                adj: [usize::MAX; 4],
            })
        })
        .collect();
    for (i, &ni) in new.iter().enumerate() {
        for &nj in &new[i + 1..] {
            if let Some((fi, fj)) = delaunay3d::shared_face_indices(&tets.tets[ni], &tets.tets[nj])
            {
                tets.tets[ni].adj[fi] = nj;
                tets.tets[nj].adj[fj] = ni;
            }
        }
    }
    let slot = |tets: &Delaunay3D, ti: usize, face: &[usize; 3]| {
        let verts = tets.tets[ti].verts;
        (0..4).find(|&fi| delaunay3d::faces_match(&delaunay3d::opposite_face(verts, fi), face))
    };
    for (nb, face) in shell {
        let live = tets.is_live(*nb);
        for &ni in new.iter().filter(|_| live) {
            if let (Some(fi), Some(fj)) = (slot(tets, ni, face), slot(tets, *nb, face)) {
                tets.tets[ni].adj[fi] = *nb;
                tets.tets[*nb].adj[fj] = ni;
            }
        }
    }
    true
}

/// Are the faces that only one of `tets` has exactly those of `shell`?
fn bounded_by(tets: &[[usize; 4]], shell: &[(usize, [usize; 3])]) -> bool {
    let mut owners: HashMap<[usize; 3], usize> = HashMap::default();
    for t in tets {
        for fi in 0..4 {
            let face = sorted(delaunay3d::opposite_face(*t, fi));
            *owners.entry(face).or_default() += 1;
        }
    }
    owners.values().all(|&n| n <= 2)
        && owners.values().filter(|&&n| n == 1).count() == shell.len()
        && shell.iter().all(|s| owners.get(&sorted(s.1)) == Some(&1))
}

/// The tet to enlarge the cavity by when its re-triangulation lacks the face
/// `missing`: the one beyond that face, else one that borders the cavity, at
/// best with a vertex of `missing`, as that changes the triangulation around
/// it. One at a time, because absorbing in bulk makes the cavity a non-convex
/// blob that the re-triangulation cannot fill.
///
/// Never across a wall, nor one that would put a wall inside the cavity.
fn tet_to_absorb(
    tets: &Delaunay3D,
    target: &Target,
    cavity: &HashSet<usize>,
    shell: &[(usize, [usize; 3])],
    missing: [usize; 3],
) -> Option<usize> {
    // The faces of tet `i` on the cavity, as whether each is a wall.
    let contacts = |i: usize| {
        let Tet { verts, adj } = &tets.tets[i];
        let on_cavity = (0..4).filter(|&fi| cavity.contains(&adj[fi]));
        on_cavity.map(|fi| target.is_wall(delaunay3d::opposite_face(*verts, fi)))
    };
    if !target.is_wall(missing) {
        let beyond = shell.iter().find(|&&(nb, face)| {
            sorted(face) == missing
                && tets.is_live(nb)
                && !is_hull_tet(&tets.tets[nb])
                && !contacts(nb).any(|wall| wall)
        });
        if let Some(&(nb, _)) = beyond {
            return Some(nb);
        }
    }
    let mut fallback = None;
    for i in target.face.iter().flat_map(|&v| star(tets, v)) {
        if cavity.contains(&i) || contacts(i).next().is_none() || contacts(i).any(|wall| wall) {
            continue;
        }
        if missing.iter().any(|m| tets.tets[i].verts.contains(m)) {
            return Some(i);
        }
        fallback = fallback.or(Some(i));
    }
    fallback
}

/// Check if edge [p0, p1] crosses triangle [a, b, c].
/// Returns true if the intersection point lies strictly inside the triangle.
fn edge_crosses_triangle(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    p0: [f64; 3],
    p1: [f64; 3],
) -> bool {
    // Moller-Trumbore ray-triangle intersection
    let dir = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let edge1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let edge2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];

    let h = [
        dir[1] * edge2[2] - dir[2] * edge2[1],
        dir[2] * edge2[0] - dir[0] * edge2[2],
        dir[0] * edge2[1] - dir[1] * edge2[0],
    ];
    let det = edge1[0] * h[0] + edge1[1] * h[1] + edge1[2] * h[2];
    if det.abs() < 1e-14 {
        return false;
    } // parallel

    let f = 1.0 / det;
    let s = [p0[0] - a[0], p0[1] - a[1], p0[2] - a[2]];
    let u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
    if !(-1e-10..=1.0 + 1e-10).contains(&u) {
        return false;
    }

    let q = [
        s[1] * edge1[2] - s[2] * edge1[1],
        s[2] * edge1[0] - s[0] * edge1[2],
        s[0] * edge1[1] - s[1] * edge1[0],
    ];
    let v = f * (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]);
    if v < -1e-10 || u + v > 1.0 + 1e-10 {
        return false;
    }

    let t_param = f * (edge2[0] * q[0] + edge2[1] * q[1] + edge2[2] * q[2]);
    // Intersection must be strictly between endpoints (not at endpoints)
    t_param > 1e-6 && t_param < 1.0 - 1e-6
}

/// Re-triangulate a face-recovery cavity with a local CONSTRAINED Delaunay.
///
/// Builds ONE local DT from the target face vertices \[a,b,c\] + every cavity
/// vertex, then FORCES the required faces (all cavity boundary faces + the
/// target) with the standard flip arsenal - a required face (often an adjacent
/// surface-facet "wall") is generally NOT Delaunay among the local vertex
/// subset, so an unconstrained DT would never contain it and the caller's
/// enlargement loop would spin forever on the same missing wall. The local DT
/// is tiny (tens of points), so even the full-scan recovery fallbacks are
/// trivially cheap here.
///
/// Flood-fills from a tet owning the target face, stopping at the cavity
/// BOUNDARY faces only - the target itself is INTERNAL, the flood crosses it
/// to fill both sides (no above/below split: side-classifying rim faces that
/// straddle the target plane leaks the flood; whole-cavity treatment avoids
/// that entirely). The local DT fills the convex hull of its points, which can
/// exceed a non-convex cavity; `replace_cavity` refuses a flood that leaked.
///
/// Returns `Ok(tets)` with global-indexed tets, or `Err(missing_face)` if a
/// required face could not be forced into the local DT.
fn delaunize_cavity(
    all_vertices: &[[f64; 3]],
    face_abc: [usize; 3],
    cavity_verts: &[usize],
    boundary_faces: &[[usize; 3]],
    old_cavity: &[[usize; 4]],
) -> std::result::Result<Vec<[usize; 4]>, [usize; 3]> {
    let [a, b, c] = face_abc;

    if cavity_verts.is_empty() {
        return Err(face_abc);
    }

    // Build vertex mapping: local index ↔ global index
    let mut local_to_global: Vec<usize> = vec![a, b, c];
    let mut global_to_local: HashMap<usize, usize> = HashMap::default();
    global_to_local.insert(a, 0);
    global_to_local.insert(b, 1);
    global_to_local.insert(c, 2);
    for &gi in cavity_verts {
        if let std::collections::hash_map::Entry::Vacant(e) = global_to_local.entry(gi) {
            let li = local_to_global.len();
            e.insert(li);
            local_to_global.push(gi);
        }
    }
    // Also include all boundary face vertices (handles on-plane vertices)
    for bf in boundary_faces {
        for &vi in bf {
            if let std::collections::hash_map::Entry::Vacant(e) = global_to_local.entry(vi) {
                let li = local_to_global.len();
                e.insert(li);
                local_to_global.push(vi);
            }
        }
    }

    let local_points: Vec<[f64; 3]> = local_to_global.iter().map(|&gi| all_vertices[gi]).collect();
    if local_points.len() < 4 {
        return Err(face_abc);
    }

    // Build the local Delaunay triangulation…
    let mut dt = Delaunay3D::new(&local_points);

    // …and FORCE the required faces into it (see doc comment): edges first,
    // then the face, a few rounds to absorb recover-X-breaks-Y interactions.
    let req_local: Vec<[usize; 3]> = {
        let mut v: Vec<[usize; 3]> = boundary_faces
            .iter()
            .map(|f| {
                [
                    global_to_local[&f[0]],
                    global_to_local[&f[1]],
                    global_to_local[&f[2]],
                ]
            })
            .collect();
        v.push([0, 1, 2]); // face_abc is locals 0,1,2 by construction
        v
    };
    for _round in 0..4 {
        let mut all_present = true;
        for rf in &req_local {
            if face_exists_in_tets(&dt, rf[0], rf[1], rf[2]) {
                continue;
            }
            all_present = false;
            for &(u, v) in &[(rf[0], rf[1]), (rf[1], rf[2]), (rf[2], rf[0])] {
                if !edge_exists_in_tets(&dt, u, v) {
                    recover_edge_by_flips(&mut dt, u, v);
                }
            }
            let _ = recover_face_by_diagonal_swap(&mut dt, rf[0], rf[1], rf[2], true)
                || recover_face_by_edge_flips(&mut dt, rf[0], rf[1], rf[2]);
        }
        if all_present {
            break;
        }
    }

    let local_tets = dt.extract_tets();
    if local_tets.is_empty() {
        return Err(face_abc);
    }

    // Map tets back to global indices
    let global_tets: Vec<[usize; 4]> = local_tets
        .iter()
        .map(|t| {
            [
                local_to_global[t[0]],
                local_to_global[t[1]],
                local_to_global[t[2]],
                local_to_global[t[3]],
            ]
        })
        .collect();

    // Every required face must now exist in the local DT.
    let boundary_sorted: HashSet<[usize; 3]> = boundary_faces
        .iter()
        .map(|f| {
            let mut s = *f;
            s.sort();
            s
        })
        .collect();
    let mut required: Vec<[usize; 3]> = boundary_faces.to_vec();
    required.push(face_abc);
    for rf in &required {
        let mut sorted = *rf;
        sorted.sort();
        let found = global_tets.iter().any(|t| {
            (0..4).any(|fi| {
                let mut f = delaunay3d::opposite_face(*t, fi);
                f.sort();
                f == sorted
            })
        });
        if !found {
            return Err(*rf);
        }
    }

    // Build local adjacency among DT tets
    let n = global_tets.len();
    let mut adj: Vec<[usize; 4]> = vec![[usize::MAX; 4]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            for fi in 0..4 {
                let mut fa = delaunay3d::opposite_face(global_tets[i], fi);
                fa.sort();
                for fj in 0..4 {
                    let mut fb = delaunay3d::opposite_face(global_tets[j], fj);
                    fb.sort();
                    if fa == fb {
                        adj[i][fi] = j;
                        adj[j][fj] = i;
                    }
                }
            }
        }
    }

    let inside_old = |g: [f64; 3]| -> bool {
        old_cavity.iter().any(|t| {
            let (p0, p1, p2, p3) = (
                all_vertices[t[0]],
                all_vertices[t[1]],
                all_vertices[t[2]],
                all_vertices[t[3]],
            );
            let o = orient_3d(p0, p1, p2, p3);
            if o == 0.0 {
                return false;
            }
            let s = o.signum();
            orient_3d(g, p1, p2, p3) * s >= 0.0
                && orient_3d(p0, g, p2, p3) * s >= 0.0
                && orient_3d(p0, p1, g, p3) * s >= 0.0
                && orient_3d(p0, p1, p2, g) * s >= 0.0
        })
    };
    let centroid = |t: &[usize; 4]| -> [f64; 3] {
        [
            (all_vertices[t[0]][0]
                + all_vertices[t[1]][0]
                + all_vertices[t[2]][0]
                + all_vertices[t[3]][0])
                / 4.0,
            (all_vertices[t[0]][1]
                + all_vertices[t[1]][1]
                + all_vertices[t[2]][1]
                + all_vertices[t[3]][1])
                / 4.0,
            (all_vertices[t[0]][2]
                + all_vertices[t[1]][2]
                + all_vertices[t[2]][2]
                + all_vertices[t[3]][2])
                / 4.0,
        ]
    };

    // Seed: a tet owning the target face whose centroid lies inside the cavity.
    let mut target_sorted = face_abc;
    target_sorted.sort();
    let mut seed = usize::MAX;
    for (ti, t) in global_tets.iter().enumerate() {
        let owns = (0..4).any(|fi| {
            let mut f = delaunay3d::opposite_face(*t, fi);
            f.sort();
            f == target_sorted
        });
        if owns && inside_old(centroid(t)) {
            seed = ti;
            break;
        }
    }
    if seed == usize::MAX {
        return Err(face_abc);
    }

    // Flood from the seed, stopping at cavity BOUNDARY faces only; the target
    // face is internal - the flood crosses it to cover both sides.
    let mut keep: HashSet<usize> = HashSet::default();
    let mut stack = vec![seed];
    while let Some(ti) = stack.pop() {
        if !keep.insert(ti) {
            continue;
        }
        for (fi, &ni) in adj[ti].iter().enumerate().take(4) {
            let mut f = delaunay3d::opposite_face(global_tets[ti], fi);
            f.sort();
            if boundary_sorted.contains(&f) {
                continue;
            }
            if ni != usize::MAX {
                stack.push(ni);
            }
        }
    }

    // Not clipped to the old cavity by centroid: rounding would drop flat tets
    // on its boundary.
    let mut result: Vec<[usize; 4]> = keep.iter().map(|&ti| global_tets[ti]).collect();
    for t in &mut result {
        let o = orient_3d(
            all_vertices[t[0]],
            all_vertices[t[1]],
            all_vertices[t[2]],
            all_vertices[t[3]],
        );
        if o < 0.0 {
            t.swap(0, 1);
        }
    }

    Ok(result)
}

/// Collect the LOCAL candidate tets whose closure could interact with the open
/// triangle [a, b, c]: BFS from the vertex stars of {a, b, c} (O(degree) via
/// the incidence index), admitting only tets whose AABB overlaps the padded
/// triangle AABB. Any tet an edge of which crosses the triangle interior - and
/// any tet of the triangle "pipe" - has an overlapping AABB and is
/// face-connected to the stars through such tets, so the BFS visits a superset
/// of them in O(local). Falls back to the full tet range when the index is
/// inactive or the local region exceeds the sanity cap (correctness preserved;
/// a per-call full scan makes legacy `recover_faces` grind for ~40 min on a
/// 306k-face boundary).
fn collect_tri_local_candidates(tets: &Delaunay3D, a: usize, b: usize, c: usize) -> Vec<usize> {
    let pa = tets.vertices[a];
    let pb = tets.vertices[b];
    let pc = tets.vertices[c];
    let mut lo = [0.0f64; 3];
    let mut hi = [0.0f64; 3];
    for k in 0..3 {
        lo[k] = pa[k].min(pb[k]).min(pc[k]);
        hi[k] = pa[k].max(pb[k]).max(pc[k]);
        let pad = (hi[k] - lo[k]).max(1e-12) * 1e-6;
        lo[k] -= pad;
        hi[k] += pad;
    }
    let tet_overlaps = |i: usize| -> bool {
        let v = tets.tets[i].verts;
        let mut tlo = [f64::INFINITY; 3];
        let mut thi = [f64::NEG_INFINITY; 3];
        for &x in &v {
            if x == INFINITE {
                return true; // hull tets span outward - treat as overlapping
            }
            for k in 0..3 {
                tlo[k] = tlo[k].min(tets.vertices[x][k]);
                thi[k] = thi[k].max(tets.vertices[x][k]);
            }
        }
        (0..3).all(|k| thi[k] >= lo[k] && tlo[k] <= hi[k])
    };
    const LOCAL_CAP: usize = 50_000;
    let mut candidates: Vec<usize> = Vec::new();
    if tets.index_active() {
        let mut stack: Vec<usize> = Vec::new();
        let mut seen: HashSet<usize> = HashSet::default();
        for &t in &[a, b, c] {
            for &ti in tets.incident_tets(t) {
                let ti = ti as usize;
                if tets.is_live(ti) && seen.insert(ti) {
                    stack.push(ti);
                }
            }
        }
        while let Some(ti) = stack.pop() {
            candidates.push(ti);
            if candidates.len() > LOCAL_CAP {
                break;
            }
            for fi in 0..4 {
                let nb = tets.tets[ti].adj[fi];
                if nb != usize::MAX && tets.is_live(nb) && !seen.contains(&nb) && tet_overlaps(nb) {
                    seen.insert(nb);
                    stack.push(nb);
                }
            }
        }
    }
    if !tets.index_active() || candidates.len() > LOCAL_CAP {
        candidates = (0..tets.tets.len()).collect();
    }
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A triangle in the plane z = 0, and vertices above and below it.
    const POINTS: [[f64; 3]; 7] = [
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [4.0, 4.0, 1.0],
        [4.0, 4.0, -1.0],
    ];

    fn mesh(points: &[[f64; 3]]) -> Delaunay3D {
        let mut tets = Delaunay3D::new(points);
        tets.build_vert_tets();
        tets
    }

    /// The five points whose Delaunay mesh is three tets around the edge from
    /// top to bottom, so that the triangle is missing.
    fn pierced() -> Delaunay3D {
        let s = 0.75f64.sqrt();
        let tets = mesh(&[
            [1.0, 0.0, 0.0],
            [-0.5, s, 0.0],
            [-0.5, -s, 0.0],
            [0.0, 0.0, 0.4],
            [0.0, 0.0, -0.4],
        ]);
        assert!(!face_exists_in_tets(&tets, 0, 1, 2));
        tets
    }

    fn live(tets: &Delaunay3D) -> Vec<usize> {
        let finite = |&i: &usize| tets.is_live(i) && !is_hull_tet(&tets.tets[i]);
        (0..tets.tets.len()).filter(finite).collect()
    }

    #[test]
    fn the_target_is_not_its_own_wall() {
        let tets = mesh(&POINTS);
        let walls: HashSet<_> = [[0, 1, 2], [0, 1, 3]].into_iter().collect();
        let target = Target::new(&tets, [2, 0, 1], &walls);
        assert!(!target.is_wall([0, 1, 2]));
        assert!(target.is_wall([3, 1, 0]));
        assert!(!target.is_wall([0, 1, 4]));
    }

    #[test]
    fn only_an_edge_through_the_face_crosses_it() {
        let tets = mesh(&POINTS);
        let none = HashSet::default();
        let target = Target::new(&tets, [0, 1, 2], &none);
        assert!(target.is_crossed_by(&tets, [0, 1, 3, 4]));
        assert!(!target.is_crossed_by(&tets, [0, 1, 5, 6])); // passes beside it
        assert!(!target.is_crossed_by(&tets, [0, 1, 3, 5])); // both above
    }

    #[test]
    fn a_face_enters_only_the_tets_it_points_into() {
        let mut points = POINTS.to_vec();
        points.extend([[1.0, -1.0, 0.5], [1.0, -1.0, -0.5], [-1.0, -1.0, 0.0]]);
        let tets = mesh(&points);
        let none = HashSet::default();
        let target = Target::new(&tets, [0, 1, 2], &none);
        // At an edge: towards the centroid, and away from it.
        assert!(target.enters(&tets, [0, 1, 3, 4]));
        assert!(!target.enters(&tets, [0, 1, 7, 8]));
        // At a vertex.
        assert!(target.enters(&tets, [0, 5, 6, 3]) == target.enters(&tets, [3, 6, 5, 0]));
        assert!(!target.enters(&tets, [0, 7, 8, 9]));
        // It touches none of these, or already holds the face.
        assert!(!target.enters(&tets, [3, 4, 5, 6]));
        assert!(!target.enters(&tets, [0, 1, 2, 3]));
    }

    #[test]
    fn a_pierced_face_is_recovered() {
        let mut tets = pierced();
        let before = flipvol_of(&tets, &live(&tets));
        assert!(recover_face_by_cavity(
            &mut tets,
            0,
            1,
            2,
            &HashSet::default()
        ));
        assert!(face_exists_in_tets(&tets, 0, 1, 2));
        let after = live(&tets);
        assert_eq!(after.len(), 2);
        assert!((flipvol_of(&tets, &after) - before).abs() < 1e-14);
        // Every link goes both ways, hull included.
        for i in (0..tets.tets.len()).filter(|&i| tets.is_live(i)) {
            for nb in tets.tets[i].adj {
                assert!(tets.is_live(nb) && tets.tets[nb].adj.contains(&i));
            }
        }
    }

    /// The three tets meet in pairs at faces on the piercing edge. If one is a
    /// surface face, the cavity may not hold both its tets.
    #[test]
    fn a_wall_is_never_inside_the_cavity() {
        let tets = pierced();
        let walls: HashSet<_> = [[0, 3, 4]].into_iter().collect();
        let target = Target::new(&tets, [0, 1, 2], &walls);
        let mut cavity = find_cavity(&tets, &target);
        assert_eq!(cavity.len(), 3);
        evict_beyond_walls(&tets, &target, &mut cavity);
        let holding = |v: usize| {
            let verts = |i: &&usize| tets.tets[**i].verts.contains(&v);
            cavity.iter().filter(verts).count()
        };
        assert!(holding(0) < 2);
    }

    /// Absorbing goes through the missing face first, never through a wall.
    #[test]
    fn the_cavity_grows_across_the_missing_face_but_not_a_wall() {
        let tets = pierced();
        let all = live(&tets);
        let cavity: HashSet<usize> = [all[0]].into_iter().collect();
        let shell = cavity_shell(&tets, &all[..1], &cavity);
        assert_eq!(shell.len(), 4);
        for &(nb, face) in shell.iter().filter(|s| all.contains(&s.0)) {
            let none = HashSet::default();
            let target = Target::new(&tets, [0, 1, 2], &none);
            let grown = tet_to_absorb(&tets, &target, &cavity, &shell, sorted(face));
            assert_eq!(grown, Some(nb));
            let walls: HashSet<_> = [sorted(face)].into_iter().collect();
            let target = Target::new(&tets, [0, 1, 2], &walls);
            let grown = tet_to_absorb(&tets, &target, &cavity, &shell, sorted(face));
            assert!(grown.is_some_and(|t| t != nb));
        }
    }

    #[test]
    fn tets_that_do_not_fill_the_cavity_are_refused() {
        let mut tets = pierced();
        let members = live(&tets);
        let cavity: HashSet<usize> = members.iter().copied().collect();
        let shell = cavity_shell(&tets, &members, &cavity);
        assert!(!replace_cavity(
            &mut tets,
            &members,
            &shell,
            &[[0, 1, 2, 3]]
        ));
        assert_eq!(live(&tets), members);
    }

    /// The two halves of a square pyramid, cut along the other diagonal: the
    /// volume is right, but the faces of the base are not those outside.
    #[test]
    fn a_fill_with_other_outer_faces_is_refused() {
        let shell: Vec<(usize, [usize; 3])> = [
            [0, 1, 2],
            [0, 2, 3],
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [0, 3, 4],
        ]
        .map(|f| (0, f))
        .into();
        assert!(bounded_by(&[[0, 1, 2, 4], [0, 2, 3, 4]], &shell));
        let other = [[0, 1, 3, 4], [1, 2, 3, 4]];
        assert!(!bounded_by(&other, &shell));
        // A flat tet on the base makes up the difference.
        assert!(bounded_by(&[other[0], other[1], [0, 1, 2, 3]], &shell));
    }

    /// Prisms with a wavy outline, tilted so that no plane is exact: their
    /// missing faces need cavities that hold flat tets.
    #[test]
    fn recovering_faces_leaves_no_broken_link() {
        let mut swaps = 0;
        for (waves, tilt) in [(3.0, 0.3), (5.0, 0.6), (2.0, 1.1), (6.0, 0.3)] {
            let (points, faces) = wavy_prism(waves, tilt);
            let mut tets = mesh(&points);
            let walls: HashSet<_> = faces.iter().map(|&f| sorted(f)).collect();
            for &[a, b, c] in &faces {
                if !face_exists_in_tets(&tets, a, b, c) {
                    swaps += usize::from(recover_face_by_cavity(&mut tets, a, b, c, &walls));
                }
            }
            for i in (0..tets.tets.len()).filter(|&i| tets.is_live(i)) {
                for nb in tets.tets[i].adj {
                    assert!(tets.is_live(nb) && tets.tets[nb].adj.contains(&i));
                }
            }
        }
        assert!(swaps > 0);
    }

    fn wavy_prism(waves: f64, tilt: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        const N: usize = 10;
        let (sin, cos) = tilt.sin_cos();
        let mut points = Vec::new();
        for z in [0.0, 1.0] {
            for i in 0..=N {
                let angle = i as f64 / N as f64 * std::f64::consts::TAU;
                let r = if i == N {
                    0.0
                } else {
                    2.0 + (waves * angle + 0.1).cos()
                };
                let x = r * angle.cos();
                points.push([x * cos - z * sin, r * angle.sin(), x * sin + z * cos]);
            }
        }
        let mut faces = Vec::new();
        for i in 0..N {
            let (j, top) = ((i + 1) % N, N + 1);
            faces.extend([[N, j, i], [top + N, top + i, top + j]]);
            faces.extend([[i, j, top + j], [i, top + j, top + i]]);
        }
        (points, faces)
    }
}
