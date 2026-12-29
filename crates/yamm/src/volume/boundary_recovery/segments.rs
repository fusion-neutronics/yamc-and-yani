//! Recovery of every boundary segment: by flips where they suffice, else by
//! splitting the segment with a Steiner point on it.

use std::collections::VecDeque;

use super::super::coplanar::{recover_segment_coplanar_region, CoplanarOutcome};
use super::super::dethash::HashSet;
use super::*;

/// Splits a segment may be the product of before the pass gives up. A healthy
/// segment closes within a few; a sliver cascade blows past this.
const MAX_DEPTH: u32 = 16;

/// Most tet visits the pass may cost, counted as (splits + probes) x #tets.
///
/// The two dominant costs are O(#tets) PER OPERATION: `insert_steiner_local`
/// locates its point by a walk, and the crossing rescans sweep every tet.
/// Capping splits alone is blind to mesh size: on a fine boundary
/// BlanketModule (48140 boundary triangles, 90550 tets) grinds for over 15
/// minutes and then FAILS, after which the legacy mesh is kept anyway.
///
/// Every carve that SUCCEEDS is cheap, and this is about 3x the most expensive
/// one measured, so it should not cost a case that would have converged:
///
///   LShaped                 4.5e5   exact
///   Ellipsoid               1.6e8   exact
///   EllipticCylinder        2.5e8   exact
///   SphereWithMultipleHoles 3.5e8   exact  <- worst success
///
/// 1e8 bails on EllipticCylinder's healthy carve (fill error 1.7e-13 ->
/// 9.5e-5), which is what this headroom is for.
const MAX_WORK: u64 = 1_000_000_000;

/// When to stop trying. Every bound is a count, scaled to the boundary, and
/// not a time, so one input conforms or bails alike on any machine. Bailing
/// costs no correctness: the caller falls back, and its gate validates the
/// carved volume either way.
struct Budget {
    /// A backstop, not the test for convergence, so it is generous: a tight
    /// cap forces curved models onto the fallback although they DO converge
    /// (the EllipticCylinder proxy drains ~180 splits to full conformity). It
    /// scales with the segments MISSING at the start: NestedCylinder has 5112
    /// segments of which 1367 are missing, more than any fraction of the
    /// total would cover. One split for each is enough: past that the caller's
    /// fallback, a surface split until it conforms, is far cheaper (0.1 s
    /// where a tube took 17 s to run out of four for each).
    max_splits: usize,
    /// The test for convergence. An unproductive split is one placed where the
    /// segment crosses no usable face. A boundary that local refinement can
    /// conform accrues none, whatever its size, and one that it cannot (fine
    /// curved or tangential surfaces) accrues them steadily. A streak would
    /// not do as the test: the cascade has the odd productive split in it.
    max_unproductive: usize,
    /// A converging queue shrinks. One that has outgrown the segments it began
    /// with breeds more than it closes: the small-input-angle divergence of
    /// tangential surfaces, where refinement provably cannot terminate.
    max_queue: usize,
    n_tets: u64,
}

/// A segment to recover, and how many splits produced it.
type Queued = (usize, usize, u32);

/// The state of the pass over one mesh. A step that settles a segment, by
/// recovering it or by queueing what is left of it, returns `true`.
struct SegmentRecovery<'a> {
    tets: &'a mut Delaunay3D,
    /// The boundary triangles, refined with every segment that is split.
    faces: &'a mut Vec<[usize; 3]>,
    queue: VecDeque<Queued>,
    /// Boundary segments and faces no flip may destroy, so that recovering one
    /// segment cannot undo its neighbour, and the faces on each segment. They
    /// follow `faces`, and are rebuilt, at O(#faces), only when it changes.
    protected_segments: HashSet<(usize, usize)>,
    protected_faces: HashSet<[usize; 3]>,
    incident: HashMap<(usize, usize), Vec<[usize; 3]>>,
    /// Vertices of flat regions that could not be re-triangulated, so later
    /// segments of the same region skip the search for it.
    failed_regions: HashSet<usize>,
    budget: Budget,
    splits: usize,
    /// Attempts that may each have swept every tet.
    probes: u64,
    unproductive: usize,
}

/// Recover ALL boundary segments (flips, then Steiner refinement), maintaining
/// the evolving refined boundary-triangle set `cur_faces` so that when a segment
/// is split its two incident facets are split with it (the new vertex sits on
/// their shared edge). Returns `true` iff every (refined) segment is present in
/// the tetrahedralization afterwards.
///
/// `cur_faces` starts as the input boundary triangles and is refined in place.
/// Every Steiner point lies on the original surface (on a boundary segment), so
/// the geometry - and hence the enclosed volume - is preserved exactly.
///
/// GUARANTEED TO TERMINATE: a split replaces a segment by strictly shorter
/// ones, and `Budget` caps the splits, their depth and their cost.
pub fn recover_segments_with_steiner(
    tets: &mut Delaunay3D,
    cur_faces: &mut Vec<[usize; 3]>,
) -> bool {
    SegmentRecovery::new(tets, cur_faces).run()
}

fn ordered(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

impl<'a> SegmentRecovery<'a> {
    fn new(tets: &'a mut Delaunay3D, faces: &'a mut Vec<[usize; 3]>) -> Self {
        let (protected_segments, protected_faces, incident) = protected_sets_from_faces(faces);
        // Sorted, as the order segments are recovered in changes the mesh.
        let mut segments: Vec<_> = protected_segments.iter().copied().collect();
        segments.sort_unstable();
        let missing = segments
            .iter()
            .filter(|&&(a, b)| !edge_exists_in_tets(tets, a, b))
            .count();
        let budget = Budget {
            max_splits: (segments.len() / 8).max(missing).clamp(256, 8192),
            max_unproductive: (segments.len() / 256).clamp(32, 96),
            max_queue: segments.len().max(512),
            n_tets: tets.tets.len().max(1) as u64,
        };
        Self {
            tets,
            faces,
            queue: segments.into_iter().map(|(a, b)| (a, b, 0)).collect(),
            protected_segments,
            protected_faces,
            incident,
            failed_regions: HashSet::default(),
            budget,
            splits: 0,
            probes: 0,
            unproductive: 0,
        }
    }

    fn run(&mut self) -> bool {
        while let Some((a, b, depth)) = self.queue.pop_front() {
            if self.not_converging() {
                return false;
            }
            if edge_exists_in_tets(self.tets, a, b) {
                continue;
            }
            if depth >= MAX_DEPTH {
                return false;
            }
            if self.flip(a, b)
                || self.clear_coplanar_ring(a, b)
                || self.split_at_vertex_on_it(a, b, depth)
                || self.retriangulate_flat_region(a, b, depth)
            {
                continue;
            }
            if self.splits >= self.budget.max_splits || !self.split_at_crossing(a, b, depth) {
                return false;
            }
        }
        // The refined segments are the protected ones.
        self.protected_segments
            .iter()
            .all(|&(a, b)| edge_exists_in_tets(self.tets, a, b))
    }

    fn not_converging(&self) -> bool {
        self.unproductive > self.budget.max_unproductive
            || (self.splits as u64 + self.probes) * self.budget.n_tets > MAX_WORK
            || self.queue.len() > self.budget.max_queue
    }

    fn flip(&mut self, a: usize, b: usize) -> bool {
        recover_edge_by_flips_protected(
            self.tets,
            a,
            b,
            &self.protected_segments,
            &self.protected_faces,
        )
    }

    /// The segment and the edge blocking it are the two diagonals of a quad on
    /// a flat face (LShaped reflex faces), in a ring too large for the plain
    /// flips to reduce. Curved thin walls have no such quad.
    fn clear_coplanar_ring(&mut self, a: usize, b: usize) -> bool {
        // Charged its iteration cap, as each iteration can sweep every tet. A
        // planar boundary spends nearly all of its time here, so charging one
        // probe would leave the work unbounded.
        self.probes += COPL_MAX_ITERS as u64;
        recover_segment_coplanar_ring(
            self.tets,
            a,
            b,
            &self.protected_segments,
            &self.protected_faces,
        )
    }

    /// A vertex lies ON the open segment (a T-junction in the refined surface,
    /// or a vertex the chord passes through): split there, with no Steiner
    /// point. This must come BEFORE the crossing point, which would find no
    /// crossing to use and halve the segment without end.
    fn split_at_vertex_on_it(&mut self, a: usize, b: usize, depth: u32) -> bool {
        let Obstruction::HitsVertex { v } = self.obstruction(a, b) else {
            return false;
        };
        let opposite = self.split_faces(a, b, v);
        self.connect(v, a, b, &opposite, depth + 1);
        true
    }

    /// A segment inside a FLAT surface region that survived the flips is
    /// blocked by zero-volume tets bridging two triangulations of the region,
    /// which no local 3-D operation can fix (every predicate is exactly zero).
    /// Re-triangulate the region in 2-D instead (see `coplanar`). It fires only
    /// when ALL surface faces at the segment are exactly coplanar, and comes
    /// before the crossing point, whose in-plane crossings only cascade.
    fn retriangulate_flat_region(&mut self, a: usize, b: usize, depth: u32) -> bool {
        match recover_segment_coplanar_region(
            self.tets,
            a,
            b,
            &self.incident,
            &self.protected_segments,
            &mut self.failed_regions,
        ) {
            CoplanarOutcome::Recovered => true,
            CoplanarOutcome::SplitSegment { seg: (u, v), at } => {
                // A region vertex lies exactly ON surface segment (u, v), often
                // (a, b) itself: split it there, then try (a, b) again.
                let opposite = self.split_faces(u, v, at);
                self.connect(at, u, v, &opposite, depth + 1);
                if ordered(u, v) != ordered(a, b) {
                    self.requeue(a, b, depth);
                }
                true
            }
            CoplanarOutcome::Failed => false,
        }
    }

    /// Split the segment with a Steiner point where it FIRST crosses a tet
    /// face. The point is on the original surface (the segment is straight)
    /// and on a mesh face, so the split is conformal and REMOVES the crossing:
    /// the segment is recoverable after finitely many. A midpoint removes none
    /// and degenerates into endless halving.
    ///
    /// Returns `false` if no point can be inserted.
    fn split_at_crossing(&mut self, a: usize, b: usize, depth: u32) -> bool {
        let obstruction = self.obstruction(a, b);
        let crossing = match obstruction {
            Obstruction::CrossesFace { face, .. } => {
                segment_face_crossing_point(self.tets, a, b, face)
            }
            Obstruction::CrossesEdge { u, v } => edge_segment_crossing_point(self.tets, a, b, u, v)
                .or_else(|| edge_segment_crossing_point(self.tets, b, a, u, v)),
            _ => None,
        };
        // Both of these split a mesh edge at an endpoint of the segment that
        // lies on it. They cost no split, and the segment is tried again.
        if crossing.is_none()
            && let Obstruction::CrossesEdge { u, v } = obstruction
            && self.split_edge_at_endpoint(a, b, u, v)
        {
            self.requeue(a, b, depth);
            return true;
        }
        // From here on every step can sweep all the tets.
        self.probes += 1;
        let crossing = self.usable_crossing(a, b, crossing);
        if crossing.is_none()
            && let Some((u, v, e)) =
                edge_through_endpoint(self.tets, a, b, &self.protected_segments)
            && self.tets.split_edge_at_vertex(u, v, e)
        {
            self.requeue(a, b, depth);
            return true;
        }
        let inserted = match crossing {
            Some(p) => self.tets.insert_steiner_local(p),
            None => {
                self.unproductive += 1;
                self.insert_without_crossing(a, b)
            }
        };
        let Some(m) = inserted else {
            return false;
        };
        if m == a || m == b {
            // The point resolved to an endpoint: nothing was split.
            self.unproductive += 1;
            self.requeue(a, b, depth + 1);
            return true;
        }
        self.splits += 1;
        let opposite = self.split_faces(a, b, m);
        self.restore_delaunay(m);
        self.connect(m, a, b, &opposite, depth + 1);
        true
    }

    /// What blocks the segment, marching from `a`, or from `b` if that march
    /// leaves the hull (a reflex chord, or a start beside the hull): half of
    /// the flat-cap class can be marched from one side only.
    fn obstruction(&self, a: usize, b: usize) -> Obstruction {
        match first_obstruction(self.tets, a, b) {
            Obstruction::Boundary => first_obstruction(self.tets, b, a),
            other => other,
        }
    }

    /// Split edge (u, v) at whichever of `a` and `b` lies ON it: a surface
    /// Steiner vertex on an in-plane cap edge, at measured distances of 0 to
    /// 4.4e-16. The march reports the edge as crossed exactly at an endpoint of
    /// the segment, so there is no crossing point to use. The split is
    /// topological ({a,b,x,y} ring -> {a,w,x,y}+{w,b,x,y}) and preserves volume
    /// exactly.
    fn split_edge_at_endpoint(&mut self, a: usize, b: usize, u: usize, v: usize) -> bool {
        if self.protected_segments.contains(&ordered(u, v)) {
            return false;
        }
        let pu = self.tets.vertices[u];
        let pv = self.tets.vertices[v];
        let d = [pv[0] - pu[0], pv[1] - pu[1], pv[2] - pu[2]];
        let len2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if len2 <= 0.0 {
            return false;
        }
        [a, b].into_iter().any(|e| {
            let pe = self.tets.vertices[e];
            let r = [pe[0] - pu[0], pe[1] - pu[1], pe[2] - pu[2]];
            let t = (r[0] * d[0] + r[1] * d[1] + r[2] * d[2]) / len2;
            if !(t > 1e-6 && t < 1.0 - 1e-6) {
                return false;
            }
            let on = [pu[0] + t * d[0], pu[1] + t * d[1], pu[2] + t * d[2]];
            let dist2 = (pe[0] - on[0]).powi(2) + (pe[1] - on[1]).powi(2) + (pe[2] - on[2]).powi(2);
            // On the line within round-off, relative to the edge's own scale.
            dist2 <= len2 * 1e-24 && self.tets.split_edge_at_vertex(u, v, e)
        })
    }

    /// The crossing to split at, `first` being the one the march found.
    fn usable_crossing(&self, a: usize, b: usize, first: Option<[f64; 3]>) -> Option<[f64; 3]> {
        let tets = &*self.tets;
        let nearest = first
            .or_else(|| first_segment_crossing_point(tets, a, b))
            // A reflex chord leaves the hull at an endpoint, so neither the
            // march nor the scan that skips the endpoints' tets sees it.
            .or_else(|| first_segment_crossing_point_incl_endpoints(tets, a, b));
        let (pa, pb) = (tets.vertices[a], tets.vertices[b]);
        let dist2 = |p: [f64; 3], q: [f64; 3]| {
            (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)
        };
        let len2 = dist2(pa, pb);
        let clear_of_ends = |band: f64| {
            nearest.filter(|&p| {
                let band2 = len2 * band * band;
                dist2(p, pa) > band2 && dist2(p, pb) > band2
            })
        };
        // A split near an endpoint makes a tiny segment and poor tets, so
        // prefer a crossing clear of both, this one or one further along.
        clear_of_ends(GRAZE_T_BAND)
            .or_else(|| first_segment_crossing_point_past_graze(tets, a, b))
            // Every crossing grazes an endpoint: the chord runs almost
            // entirely inside one or two large tets, an endpoint nearly
            // coplanar with the blocking face. Splitting at the grazing
            // crossing CONVERGES here, where refusing it would cascade. Only
            // one so close that it would duplicate the vertex is refused.
            .or_else(|| clear_of_ends(1e-6))
    }

    /// Insert a point on a segment with no usable crossing, the most specific
    /// place first: where a mesh edge crosses it in-plane at round-off
    /// distance, then the vertex reference point, then a fixed fraction.
    fn insert_without_crossing(&mut self, a: usize, b: usize) -> Option<usize> {
        if let Some(p) = nearest_inplane_edge_crossing(self.tets, a, b, &self.protected_segments)
            && let Some(m) = self.tets.insert_steiner_local(p)
        {
            return Some(m);
        }
        if let Some(p) = reference_point_on_segment(self.tets, a, b)
            && let Some(m) = self.tets.insert_steiner_local(p)
        {
            return Some(m);
        }
        self.unproductive += 1;
        let (pa, pb) = (self.tets.vertices[a], self.tets.vertices[b]);
        FALLBACK_SPLITS
            .iter()
            .find_map(|&t| self.tets.insert_steiner_local(lerp(pa, pb, t)))
    }

    /// Split the boundary faces on (u, v) at vertex `at`, returning the
    /// vertices opposite it.
    fn split_faces(&mut self, u: usize, v: usize, at: usize) -> Vec<usize> {
        let opposite = split_incident_faces_on_edge(self.faces, u, v, at);
        (self.protected_segments, self.protected_faces, self.incident) =
            protected_sets_from_faces(self.faces);
        opposite
    }

    /// Lawson flips around the new vertex `m`. Without them the segments and
    /// facets through `m` are mostly NOT in the mesh, recovery cannot close
    /// them, and the splitting never converges.
    fn restore_delaunay(&mut self, m: usize) {
        // No active constraint: the restoration NEEDS flips whose new elements
        // cross the segment `m` lies on. The protected sets are what keep it
        // from destroying a recovered element.
        let protect = ProtectedBoundary {
            active: Constraint::None,
            segments: &self.protected_segments,
            faces: &self.protected_faces,
        };
        lawson_restore(self.tets, m, &protect);
    }

    /// Recover the segments that splitting (u, v) at `m` made, by flips, and
    /// queue those that resist: the two halves, and the edges to the
    /// `opposite` vertices of the faces split with it.
    fn connect(&mut self, m: usize, u: usize, v: usize, opposite: &[usize], depth: u32) {
        for w in [u, v].into_iter().chain(opposite.iter().copied()) {
            if !edge_exists_in_tets(self.tets, m, w) && !self.flip(m, w) {
                self.requeue(m, w, depth);
            }
        }
    }

    fn requeue(&mut self, a: usize, b: usize, depth: u32) {
        let (a, b) = ordered(a, b);
        self.queue.push_back((a, b, depth));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cube, whose boundary segments are all in the mesh or a flip away.
    fn cube() -> (Delaunay3D, Vec<[usize; 3]>) {
        let (vertices, faces) = super::super::super::common::cube(2.0);
        let mut tets = Delaunay3D::new(&vertices);
        tets.build_vert_tets();
        (tets, faces)
    }

    #[test]
    fn splitting_a_segment_keeps_the_protected_sets_with_the_faces() {
        let (mut tets, mut faces) = cube();
        let n_faces = faces.len();
        let (a, b) = (faces[0][0], faces[0][1]);
        let (pa, pb) = (tets.vertices[a], tets.vertices[b]);
        let mut pass = SegmentRecovery::new(&mut tets, &mut faces);
        let m = pass.tets.insert_steiner_local(lerp(pa, pb, 0.5)).unwrap();
        let opposite = pass.split_faces(a, b, m);
        assert_eq!(opposite.len(), 2);
        assert_eq!(pass.faces.len(), n_faces + 2);
        assert!(!pass.protected_segments.contains(&ordered(a, b)));
        for w in [a, b].into_iter().chain(opposite) {
            assert!(pass.protected_segments.contains(&ordered(m, w)));
            assert_eq!(pass.incident[&ordered(m, w)].len(), 2);
        }
        assert!(pass.run());
    }

    #[test]
    fn each_bound_stops_a_pass_that_does_not_converge() {
        let (mut tets, mut faces) = cube();
        let mut pass = SegmentRecovery::new(&mut tets, &mut faces);
        assert!(!pass.not_converging());
        pass.unproductive = pass.budget.max_unproductive + 1;
        assert!(pass.not_converging());
        pass.unproductive = 0;
        pass.probes = MAX_WORK / pass.budget.n_tets + 1;
        assert!(pass.not_converging());
        pass.probes = 0;
        pass.queue = vec![(0, 1, 0); pass.budget.max_queue + 1].into();
        assert!(pass.not_converging());
    }
}
