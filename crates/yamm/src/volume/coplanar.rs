//! Coplanar-region 2-D constrained re-triangulation.
//!
//! THE PROBLEM. A flat boundary face (LShaped's reflex caps, cylinder end
//! caps) puts many mesh vertices EXACTLY in one plane. The base Delaunay's
//! exact-zero orientation/insphere ties there produce "pillow" tets:
//! zero-volume tets bridging two different triangulations of the same planar
//! region (the sheet seen from above vs from below). A boundary segment whose
//! diagonal lost those ties is then missing from BOTH sheets, and every 3-D
//! repair tool dead-ends on the exact-zero predicates: edge splits make
//! degenerate children, flips reject zero-volume configurations, cavity
//! re-triangulation rebuilds the same ties in its local DT, and SoS merely
//! renames the flat tets without removing them.
//!
//! THE FIX (this module). Stop fighting the flats in 3-D. The in-plane
//! structure is purely 2-D, and in 2-D constrained edge recovery by flips
//! ALWAYS succeeds (no flat triangles can exist; `cdt2d`):
//!
//! 1. Extract the two SHEETS of the maximal coplanar region around the
//!    missing segment: `S_top` = in-plane faces whose up-side tet is non-flat
//!    (finite-above or hull), `S_bot` symmetric. The flat tets between them -
//!    the sandwich - are deleted wholesale; their internal structure is
//!    irrelevant. Side tets are NEVER touched (rebuilding healthy
//!    neighbours is what breaks the Pipe/TWC recovery).
//! 2. In exact 2-D (drop-axis projection preserves the f64 coordinates;
//!    orientation via Shewchuk's `orient2d`), copy `S_bot` and recover every
//!    surface segment of the region by logged flips → sheet `T_c` containing
//!    every constraint. Then recover every edge of `S_top` → the log ends
//!    EXACTLY at `S_top`.
//! 3. Replay the flip log as a stack of zero-volume tets: one 2-D flip IS one
//!    flat tet (old diagonal pair = bottom faces, new pair = top faces) - the
//!    classic triangulation-flip ↔ stacked-tet correspondence. The stack
//!    glues to the untouched below-tets via `S_bot` and to the untouched
//!    above-tets (or hull tets) via `S_top`; every constraint exists as an
//!    edge of the `T_c` layer, and every surface facet of the plane exists as
//!    a face between consecutive layers.
//!
//! The operation is EXACTLY volume-preserving (every removed and added tet
//! has zero volume), fully transactional (all 2-D work and a combinatorial
//! wiring simulation happen before any 3-D mutation), and deterministic
//! (sorted iteration everywhere). Anchoring the constraint recovery at
//! `S_bot` (the interior side for a hull-supporting cap) keeps the
//! carved-inside part of the stack minimal.

use super::dethash::{HashMap, HashSet};
use std::collections::VecDeque;

use super::cdt2d::{orient2d, recover_edge_logged, FlipLog, Mesh};
use super::delaunay3d::{opposite_face, Delaunay3D, Tet, INFINITE};
use super::predicates3d::orient_3d;

/// A face as its sorted vertices.
type Face = [usize; 3];
/// A face of the 3-D mesh as (tet, index of the face in it).
type Slot = (usize, usize);
/// One triangulation of the region: its faces, each with the tet that owns it.
type Sheet = HashMap<Face, Slot>;
/// An edge of the 2-D mesh, in local vertex indices.
type Edge2 = (u32, u32);

/// Sorted-triple key for a face.
#[inline]
fn fkey(a: usize, b: usize, c: usize) -> Face {
    let mut s = [a, b, c];
    s.sort_unstable();
    s
}

/// The edges of a sorted triple, each sorted.
fn edges(f: Face) -> [(usize, usize); 3] {
    [(f[0], f[1]), (f[1], f[2]), (f[0], f[2])]
}

/// Sorted distinct vertices of `faces`.
fn vertices_of<'a>(faces: impl Iterator<Item = &'a Face>) -> Vec<usize> {
    let mut v: Vec<usize> = faces.flatten().copied().collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Which kind of tet sits on one side of an in-plane face.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SideKind {
    /// Finite tet with its apex strictly on the positive side of the plane.
    Up,
    /// Finite tet with its apex strictly on the negative side.
    Down,
    /// Zero-volume tet entirely in the plane (sandwich member).
    Flat,
    /// Hull tet (INFINITE apex) - the plane is hull-supporting there.
    Hull,
}

/// The plane of the region, through three points of a surface face.
struct Plane([[f64; 3]; 3]);

impl Plane {
    /// The plane of the surface faces that hold a segment, if they share one
    /// exactly: the segment then lies inside a flat surface region. Crease
    /// segments (cap rim, curved walls) have none, which is what keeps
    /// Pipe/TWC off this path.
    fn of_faces(tets: &Delaunay3D, faces: &[Face]) -> Option<Self> {
        let plane = Self(faces.first()?.map(|v| tets.vertices[v]));
        let flat = faces.iter().flatten().all(|&v| plane.holds(tets, v));
        flat.then_some(plane)
    }

    fn orient(&self, p: [f64; 3]) -> f64 {
        orient_3d(self.0[0], self.0[1], self.0[2], p)
    }

    /// Is vertex `v` exactly on the plane?
    fn holds(&self, tets: &Delaunay3D, v: usize) -> bool {
        v != INFINITE && self.orient(tets.vertices[v]) == 0.0
    }

    /// The side of the plane the tet of an in-plane face is on.
    fn side(&self, tets: &Delaunay3D, (ti, fi): Slot) -> SideKind {
        let apex = tets.tets[ti].verts[fi];
        if apex == INFINITE {
            return SideKind::Hull;
        }
        let o = self.orient(tets.vertices[apex]);
        if o > 0.0 {
            SideKind::Up
        } else if o < 0.0 {
            SideKind::Down
        } else {
            SideKind::Flat
        }
    }

    /// Exact 2-D coordinates of vertices on the plane: the dominant axis of
    /// its normal dropped, which preserves the f64 values and is injective on
    /// the plane. `None` for a degenerate plane.
    fn project(&self, tets: &Delaunay3D, verts: &[usize]) -> Option<Vec<[f64; 2]>> {
        let [p0, p1, p2] = self.0;
        let u = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let v = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let drop = (0..3).max_by(|&i, &j| n[i].abs().partial_cmp(&n[j].abs()).unwrap())?;
        let to_2d = |&v: &usize| {
            let p = tets.vertices[v];
            [p[(drop + 1) % 3], p[(drop + 2) % 3]]
        };
        (n[drop] != 0.0).then(|| verts.iter().map(to_2d).collect())
    }
}

/// Hard cap on the size of a coplanar region (faces); a region larger than
/// this is not the flat-cap class and the analysis bails.
///
/// The cap has to be well below the boundary of a fine model (a target-sized
/// BlanketModule boundary is 48140 faces). A cap above that, such as 50_000,
/// never bites: the region BFS walks the whole connected coplanar complex, and
/// a planar-dominated solid is one enormous complex. Combined with the fact
/// that this path is entered once per segment, that becomes the dominant cost
/// of the conforming carve on such models.
///
/// CALIBRATED against the largest region of every zoo solid whose carve
/// succeeds. The cap only needs to admit the flat-cap class this module exists
/// for; anything bigger is by definition not that class.
const REGION_CAP: usize = 4096;

/// Outcome of a coplanar-region recovery attempt. Anything but `Recovered`
/// is a strict no-op on the 3-D mesh.
pub(super) enum CoplanarOutcome {
    /// The region was rebuilt and (a, b) now exists as a mesh edge.
    Recovered,
    /// A region vertex `at` lies EXACTLY on the open surface segment `seg`
    /// (2-D collinear and strictly between its endpoints), so `seg` can never
    /// be an edge of any triangulation. The caller must split `seg` at `at`
    /// (the in-plane analogue of the HitsVertex / vertex-on-edge resolutions)
    /// and re-attempt. Typical source: a BCC interior point that landed
    /// exactly on the flat cap plane AND on the segment's line - invisible to
    /// `first_obstruction` because the in-plane march exits the hull.
    SplitSegment { seg: (usize, usize), at: usize },
    /// Analysis or 2-D recovery failed; fall through to the Steiner path.
    Failed,
}

/// The maximal connected in-plane part of the mesh around a segment.
#[derive(Default)]
struct Region {
    /// Every face in the plane, with all the tets that own it.
    faces: HashMap<Face, Vec<Slot>>,
    /// The sandwich: the tets with all four vertices in the plane.
    flat: HashSet<usize>,
    /// Growth stopped at `REGION_CAP`.
    too_large: bool,
}

impl Region {
    /// Breadth-first over in-plane edges from the stars of `a` and `b`. Every
    /// tet around an edge is visited, because lateral sheet connectivity goes
    /// through the edge rings, which a face-adjacency search would miss.
    fn grow(tets: &Delaunay3D, plane: &Plane, a: usize, b: usize) -> Self {
        let mut region = Self::default();
        let mut seen: HashSet<(usize, usize)> = HashSet::default();
        let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
        let live = |v: usize| {
            let star = tets.incident_tets(v).iter().map(|&t| t as usize);
            star.filter(|&t| tets.is_live(t))
        };
        for ti in live(a).chain(live(b)) {
            region.add_tet(tets, plane, ti, &mut seen, &mut queue);
        }
        while let Some((u, w)) = queue.pop_front() {
            if region.faces.len() > REGION_CAP {
                region.too_large = true;
                break;
            }
            for ti in live(u).filter(|&t| tets.tets[t].verts.contains(&w)) {
                region.add_tet(tets, plane, ti, &mut seen, &mut queue);
            }
        }
        region
    }

    /// Record the in-plane faces of tet `ti`, and queue their new edges.
    fn add_tet(
        &mut self,
        tets: &Delaunay3D,
        plane: &Plane,
        ti: usize,
        seen: &mut HashSet<(usize, usize)>,
        queue: &mut VecDeque<(usize, usize)>,
    ) {
        let v = tets.tets[ti].verts;
        let on = v.map(|x| plane.holds(tets, x));
        if on == [true; 4] {
            self.flat.insert(ti);
        }
        for fi in 0..4 {
            if (0..4).any(|k| k != fi && !on[k]) {
                continue;
            }
            let [x, y, z] = opposite_face(v, fi);
            let key = fkey(x, y, z);
            let owners = self.faces.entry(key).or_default();
            if !owners.contains(&(ti, fi)) {
                owners.push((ti, fi));
            }
            queue.extend(edges(key).into_iter().filter(|&e| seen.insert(e)));
        }
    }
}

/// Try to recover missing segment (a, b) by re-triangulating the maximal
/// coplanar region it lies in (module docs above). `inc_faces` holds the
/// surface faces of each segment and `psegs` every surface segment.
///
/// On STRUCTURAL failures (the region is not the clean two-sheets-plus-sandwich
/// shape) the region's vertices are added to `failed_verts` so later segments
/// of the same broken region skip the analysis cost; constraint-level failures
/// do NOT memo (other segments of the same region may still succeed).
pub(super) fn recover_segment_coplanar_region(
    tets: &mut Delaunay3D,
    a: usize,
    b: usize,
    inc_faces: &HashMap<(usize, usize), Vec<Face>>,
    psegs: &HashSet<(usize, usize)>,
    failed_verts: &mut HashSet<usize>,
) -> CoplanarOutcome {
    if failed_verts.contains(&a) || failed_verts.contains(&b) || !tets.index_active() {
        return CoplanarOutcome::Failed;
    }
    let faces = inc_faces.get(&(a.min(b), a.max(b)));
    let Some(plane) = faces.and_then(|f| Plane::of_faces(tets, f)) else {
        return CoplanarOutcome::Failed;
    };
    let region = Region::grow(tets, &plane, a, b);
    let verts = vertices_of(region.faces.keys());
    let outcome = if region.too_large {
        None
    } else {
        rebuild_region(tets, &plane, &region, &verts, (a, b), psegs)
    };
    outcome.unwrap_or_else(|| {
        failed_verts.extend(verts);
        CoplanarOutcome::Failed
    })
}

/// Rebuild the region so that it holds segment (a, b) and every other surface
/// segment it can. `None` when the region is not of the shape this handles.
fn rebuild_region(
    tets: &mut Delaunay3D,
    plane: &Plane,
    region: &Region,
    verts: &[usize],
    (a, b): (usize, usize),
    psegs: &HashSet<(usize, usize)>,
) -> Option<CoplanarOutcome> {
    let local = |v: usize| verts.binary_search(&v).ok().map(|i| i as u32);
    let target = (local(a)?, local(b)?);
    let (top, bottom) = split_sheets(tets, plane, &region.faces)?;
    if top.len() != bottom.len()
        || outline(&top)? != outline(&bottom)?
        || vertices_of(top.keys()) != verts
        || vertices_of(bottom.keys()) != verts
    {
        return None; // the sheets do not triangulate the same region
    }

    let points = plane.project(tets, verts)?;
    let to_2d = |sheet: &Sheet| -> Option<Vec<[usize; 3]>> {
        let mut faces: Vec<&Face> = sheet.keys().collect();
        faces.sort_unstable();
        let index = |v: usize| local(v).map(|i| i as usize);
        let tri = |f: &&Face| Some([index(f[0])?, index(f[1])?, index(f[2])?]);
        faces.iter().map(tri).collect()
    };
    let top_tris = to_2d(&top)?;
    let mut mesh = Mesh::from_triangulation(&points, &to_2d(&bottom)?)?;
    let top_set = Mesh::from_triangulation(&points, &top_tris)?.triangles_sorted();

    let segments = psegs
        .iter()
        .filter(|&&s| s != (a.min(b), a.max(b)))
        .filter_map(|&(u, w)| Some((local(u)?, local(w)?)));
    let (mut required, mut optional) = lost_segments(tets, &region.flat, verts, segments);
    required.insert(0, target);
    // A vertex exactly ON a segment must be resolved by the CALLER: the
    // symbolic perturbation in the recovery below would thread the edge through
    // the coincident vertex.
    for &(u, w) in &required {
        if let Some(z) = vertex_on(&points, (u, w)) {
            return Some(CoplanarOutcome::SplitSegment {
                seg: (verts[u as usize], verts[w as usize]),
                at: verts[z],
            });
        }
    }
    optional.retain(|&e| vertex_on(&points, e).is_none());

    let mut log: Vec<FlipLog> = Vec::new();
    if !recover_edges(&mut mesh, &required, &optional, &mut log) {
        return Some(CoplanarOutcome::Failed);
    }
    // No edge of the top sheet can cross another, so recovering them all turns
    // the mesh into exactly that sheet.
    let mut top_edges: Vec<Edge2> = top_tris
        .iter()
        .flat_map(|&t| edges(t).map(|(x, y)| (x as u32, y as u32)))
        .collect();
    top_edges.sort_unstable();
    top_edges.dedup();
    recover_edges(&mut mesh, &top_edges, &[], &mut log);
    if mesh.triangles_sorted() != top_set {
        return None;
    }

    let flips: Vec<Flip> = log
        .iter()
        .map(|f| [f.old_diag, f.new_diag].map(|d| d.map(|v| verts[v as usize])))
        .collect();
    if !flips_connect(&bottom, &top, &flips) {
        return None;
    }
    stack_flips(tets, &region.flat, bottom, &top, &flips);
    Some(
        if super::boundary_recovery::edge_exists_in_tets(tets, a, b) {
            CoplanarOutcome::Recovered
        } else {
            CoplanarOutcome::Failed
        },
    )
}

/// The two sheets (top, bottom) of the region: its faces with a non-flat tet
/// above them, and those with one below.
///
/// A face can have more than two owners: zero-volume stack tets (from an
/// earlier rebuild, or native pillow stacks) repeat the same vertex triple at
/// several heights. Everything flat between the sheets is sandwich, so only the
/// non-flat owners count: one per side at most.
///
/// Hull tets are the empty side of a hull-supporting plane, so they must all be
/// on one side, with no finite tet there. `None` when any of this fails.
fn split_sheets(
    tets: &Delaunay3D,
    plane: &Plane,
    faces: &HashMap<Face, Vec<Slot>>,
) -> Option<(Sheet, Sheet)> {
    use SideKind::*;
    let has = |owners: &[Slot], kind| owners.iter().any(|&s| plane.side(tets, s) == kind);
    let anywhere = |kind| faces.values().any(|owners| has(owners, kind));
    let hull_is_up = anywhere(Hull)
        && match (anywhere(Up), anywhere(Down)) {
            (up, down) if up != down => {
                let finite = if up { Up } else { Down };
                if !faces.values().any(|o| has(o, Hull) && has(o, finite)) {
                    return None; // hull side undetermined
                }
                down
            }
            _ => return None,
        };
    let (mut top, mut bottom) = (Sheet::default(), Sheet::default());
    for (&face, owners) in faces {
        for &slot in owners {
            let up = match plane.side(tets, slot) {
                Up => true,
                Down => false,
                Hull => hull_is_up,
                Flat => continue,
            };
            let sheet = if up { &mut top } else { &mut bottom };
            if sheet.insert(face, slot).is_some() {
                return None; // two non-flat tets on one side
            }
        }
    }
    Some((top, bottom))
}

/// Sorted rim of a sheet: the edges with one face. `None` if an edge has more
/// than two.
fn outline(sheet: &Sheet) -> Option<Vec<(usize, usize)>> {
    let mut count: HashMap<(usize, usize), usize> = HashMap::default();
    for e in sheet.keys().flat_map(|&f| edges(f)) {
        *count.entry(e).or_insert(0) += 1;
    }
    if count.values().any(|&c| c > 2) {
        return None;
    }
    let mut rim: Vec<_> = count
        .into_iter()
        .filter(|e| e.1 == 1)
        .map(|e| e.0)
        .collect();
    rim.sort_unstable();
    Some(rim)
}

/// The surface segments of the region that no tet outside the sandwich has, as
/// (required, optional), sorted.
///
/// Required ones exist in the sandwich only: deleting it must not lose them.
/// Optional ones are missing altogether, so failing to recover one must not
/// block the rebuild that fixes the rest: it stays missing either way, and gets
/// its own attempt, typically on a cleaner mesh.
fn lost_segments(
    tets: &Delaunay3D,
    flat: &HashSet<usize>,
    verts: &[usize],
    segments: impl Iterator<Item = Edge2>,
) -> (Vec<Edge2>, Vec<Edge2>) {
    let (mut required, mut optional) = (Vec::new(), Vec::new());
    for (u, w) in segments {
        let (gu, gw) = (verts[u as usize], verts[w as usize]);
        let star = tets.incident_tets(gu).iter().map(|&t| t as usize);
        let mut owners = star
            .filter(|&t| tets.is_live(t) && tets.tets[t].verts.contains(&gw))
            .peekable();
        if owners.peek().is_none() {
            optional.push((u, w));
        } else if owners.all(|t| flat.contains(&t)) {
            required.push((u, w));
        }
    }
    required.sort_unstable();
    optional.sort_unstable();
    (required, optional)
}

/// A vertex exactly on the open segment: collinear, and strictly between its
/// ends along the dominant axis. Such a segment can never be an edge of ANY
/// triangulation.
fn vertex_on(points: &[[f64; 2]], (u, w): Edge2) -> Option<usize> {
    let (pu, pw) = (points[u as usize], points[w as usize]);
    let axis = usize::from((pw[0] - pu[0]).abs() < (pw[1] - pu[1]).abs());
    let (lo, hi) = (pu[axis].min(pw[axis]), pu[axis].max(pw[axis]));
    points
        .iter()
        .position(|&z| lo < z[axis] && z[axis] < hi && orient2d(pu, pw, z) == 0.0)
}

/// Flip `mesh` until it has every `required` edge and what it can of the
/// `optional` ones, appending the flips to `log`. True if it has the required.
///
/// Repeated to a fixed point: an edge that stalls against the current
/// triangulation often becomes recoverable once later edges land.
fn recover_edges(
    mesh: &mut Mesh,
    required: &[Edge2],
    optional: &[Edge2],
    log: &mut Vec<FlipLog>,
) -> bool {
    for _round in 0..8 {
        let (mut progress, mut complete) = (false, true);
        for (i, &(u, w)) in required.iter().chain(optional).enumerate() {
            if mesh.has_edge(u, w) {
                continue;
            }
            if recover_edge_logged(mesh, u, w, log) {
                progress = true;
            } else if i < required.len() {
                complete = false;
            }
        }
        if complete || !progress {
            break;
        }
    }
    required.iter().all(|&(u, w)| mesh.has_edge(u, w))
}

/// One 2-D flip: the old diagonal and the new one, in mesh vertices.
type Flip = [[usize; 2]; 2];

/// Does replaying `flips` on the faces of `bottom` end exactly at `top`, each
/// flip finding its two faces exposed? Then `stack_flips` cannot fail halfway.
fn flips_connect(bottom: &Sheet, top: &Sheet, flips: &[Flip]) -> bool {
    let mut exposed: HashSet<Face> = bottom.keys().copied().collect();
    flips.iter().all(|&[[s1, s2], [x, y]]| {
        exposed.remove(&fkey(s1, s2, x))
            && exposed.remove(&fkey(s1, s2, y))
            && exposed.insert(fkey(x, y, s1))
            && exposed.insert(fkey(x, y, s2))
    }) && exposed.len() == top.len()
        && top.keys().all(|f| exposed.contains(f))
}

/// Replace the sandwich by a stack of zero-volume tets, one per flip, glued to
/// the tets below `bottom` and above `top`.
fn stack_flips(
    tets: &mut Delaunay3D,
    sandwich: &HashSet<usize>,
    bottom: Sheet,
    top: &Sheet,
    flips: &[Flip],
) {
    // Freed in order, which fixes the indices the new tets get.
    let mut sandwich: Vec<usize> = sandwich.iter().copied().collect();
    sandwich.sort_unstable();
    for ti in sandwich {
        tets.free_tet(ti);
    }
    // The faces awaiting the tet above them, with the tet below.
    let mut exposed = bottom;
    for &[[s1, s2], [x, y]] in flips {
        // Faces by slot - 0:(s2,x,y) top, 1:(s1,y,x) top, 2:(s1,s2,y) bottom,
        // 3:(s1,x,s2) bottom.
        let ni = tets.alloc_tet(Tet {
            verts: [s1, s2, x, y],
            adj: [usize::MAX; 4],
        });
        for (slot, key) in [(2, fkey(s1, s2, y)), (3, fkey(s1, s2, x))] {
            let below = exposed.remove(&key).expect("checked by flips_connect");
            glue(tets, (ni, slot), below);
        }
        exposed.insert(fkey(s2, x, y), (ni, 0));
        exposed.insert(fkey(s1, x, y), (ni, 1));
    }
    for (face, &above) in top {
        let below = exposed.remove(face).expect("checked by flips_connect");
        glue(tets, above, below);
    }
    debug_assert!(exposed.is_empty());
}

/// Make two faces neighbours.
fn glue(tets: &mut Delaunay3D, (t, f): Slot, (u, g): Slot) {
    tets.tets[t].adj[f] = u;
    tets.tets[u].adj[g] = t;
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    /// Two pyramids, one on each side of the unit square, or only the lower.
    fn on_a_square(both: bool) -> Delaunay3D {
        let mut points: Vec<[f64; 3]> = SQUARE.iter().map(|p| [p[0], p[1], 0.0]).collect();
        points.push([0.5, 0.5, -1.0]);
        if both {
            points.push([0.5, 0.5, 1.0]);
        }
        let mut tets = Delaunay3D::new(&points);
        tets.build_vert_tets();
        tets
    }

    #[test]
    fn only_faces_in_one_plane_have_a_plane() {
        let tets = on_a_square(false);
        assert!(Plane::of_faces(&tets, &[[0, 1, 2], [0, 2, 3]]).is_some());
        assert!(Plane::of_faces(&tets, &[[0, 1, 2], [0, 1, 4]]).is_none());
        assert!(Plane::of_faces(&tets, &[]).is_none());
    }

    #[test]
    fn a_plane_drops_the_axis_it_is_most_square_to() {
        let mut tets = on_a_square(false);
        let plane = Plane::of_faces(&tets, &[[0, 1, 2]]).unwrap();
        assert_eq!(plane.project(&tets, &[0, 1, 2, 3]).unwrap(), SQUARE);
        // The same square standing in the y-z plane.
        for v in &mut tets.vertices {
            v.rotate_right(1);
        }
        let plane = Plane::of_faces(&tets, &[[0, 1, 2]]).unwrap();
        assert_eq!(plane.project(&tets, &[0, 1, 2, 3]).unwrap(), SQUARE);
        // Three points on a line have no plane.
        let line = Plane([0.0, 1.0, 2.0].map(|x| [x, x, x]));
        assert!(line.project(&tets, &[0]).is_none());
    }

    /// Inside a mesh both sheets are owned by finite tets; on its hull one is
    /// owned by hull tets, whichever way the plane faces.
    #[test]
    fn each_sheet_covers_the_square() {
        for (both, face) in [(true, [0, 1, 2]), (false, [0, 1, 2]), (false, [0, 2, 1])] {
            let tets = on_a_square(both);
            let plane = Plane::of_faces(&tets, &[face]).unwrap();
            let region = Region::grow(&tets, &plane, 0, 1);
            assert!(!region.too_large);
            let (top, bottom) = split_sheets(&tets, &plane, &region.faces).unwrap();
            for (sheet, kind) in [(&top, SideKind::Up), (&bottom, SideKind::Down)] {
                assert_eq!(sheet.len(), 2);
                assert_eq!(vertices_of(sheet.keys()), [0, 1, 2, 3]);
                assert_eq!(outline(sheet).unwrap(), [(0, 1), (0, 3), (1, 2), (2, 3)]);
                for &slot in sheet.values() {
                    let side = plane.side(&tets, slot);
                    assert!(side == kind || side == SideKind::Hull && !both);
                }
            }
        }
    }

    #[test]
    fn an_edge_with_three_faces_has_no_outline() {
        let sheet: Sheet = [[0, 1, 2], [0, 1, 3], [0, 1, 4]]
            .map(|f| (f, (0, 0)))
            .into_iter()
            .collect();
        assert!(outline(&sheet).is_none());
    }

    #[test]
    fn only_a_vertex_strictly_inside_a_segment_is_on_it() {
        let points = [[0.0, 0.0], [2.0, 4.0], [1.0, 2.0], [3.0, 6.0], [1.0, 2.1]];
        assert_eq!(vertex_on(&points, (0, 1)), Some(2));
        assert_eq!(vertex_on(&points, (1, 0)), Some(2));
        assert_eq!(vertex_on(&points, (0, 2)), None);
        assert_eq!(vertex_on(&points, (0, 4)), None);
    }

    #[test]
    fn optional_edges_do_not_fail_the_recovery() {
        let mut mesh = Mesh::from_triangulation(&SQUARE, &[[0, 1, 2], [0, 2, 3]]).unwrap();
        let mut log = Vec::new();
        // The diagonals cross: the required one wins, in either order.
        assert!(recover_edges(&mut mesh, &[(0, 2)], &[], &mut log));
        assert!(log.is_empty());
        assert!(recover_edges(&mut mesh, &[(1, 3)], &[], &mut log));
        assert_eq!(log.len(), 1);
        assert!(mesh.has_edge(1, 3) && !mesh.has_edge(0, 2));
    }

    #[test]
    fn flips_must_lead_from_one_sheet_to_the_other() {
        let sheet =
            |faces: [Face; 2]| -> Sheet { faces.map(|f| (f, (0, 0))).into_iter().collect() };
        let (one, other) = (sheet([[0, 1, 2], [0, 2, 3]]), sheet([[0, 1, 3], [1, 2, 3]]));
        assert!(flips_connect(&one, &other, &[[[0, 2], [1, 3]]]));
        assert!(flips_connect(&one, &one, &[]));
        assert!(!flips_connect(&one, &other, &[]));
        assert!(!flips_connect(&one, &other, &[[[1, 3], [0, 2]]]));
    }

    /// A vertex in the middle of the segment: no triangulation can hold it, so
    /// the caller is told where to split it.
    #[test]
    fn a_segment_through_a_vertex_is_reported_to_split() {
        let mut points: Vec<[f64; 3]> = SQUARE.iter().map(|p| [p[0], p[1], 0.0]).collect();
        points.extend([[0.5, 0.5, 0.0], [0.5, 0.5, -1.0]]);
        let mut tets = Delaunay3D::new(&points);
        tets.build_vert_tets();
        let faces: HashMap<_, _> = [((0, 2), vec![[0, 1, 2], [0, 2, 3]])].into_iter().collect();
        let mut failed = HashSet::default();
        let none = HashSet::default();
        let outcome = recover_segment_coplanar_region(&mut tets, 2, 0, &faces, &none, &mut failed);
        assert!(matches!(
            outcome,
            CoplanarOutcome::SplitSegment { seg: (2, 0), at: 4 }
        ));
        assert!(failed.is_empty());
    }

    /// A pyramid on a unit square: the square's four corners lie on a circle, so
    /// the triangulation may hold either diagonal. The recovery must produce
    /// the other, keeping the volume.
    #[test]
    fn the_missing_diagonal_of_a_flat_square_is_recovered() {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, -1.0],
        ];
        let mut tets = Delaunay3D::new(&points);
        if !tets.index_active() {
            tets.build_vert_tets();
        }
        let has = |tets: &Delaunay3D, a: usize, b: usize| {
            tets.extract_tets()
                .iter()
                .any(|t| t.contains(&a) && t.contains(&b))
        };
        let volume = |tets: &Delaunay3D| -> f64 {
            let v = |i: usize| tets.vertices[i];
            tets.extract_tets()
                .iter()
                .map(|t| orient_3d(v(t[0]), v(t[1]), v(t[2]), v(t[3])).abs() / 6.0)
                .sum()
        };
        assert!((volume(&tets) - 1.0 / 3.0).abs() < 1e-12);
        let (a, b, faces) = if has(&tets, 0, 2) {
            (1, 3, vec![[0, 1, 3], [1, 2, 3]])
        } else {
            (0, 2, vec![[0, 1, 2], [0, 2, 3]])
        };
        assert!(!has(&tets, a, b));

        let mut inc_faces: HashMap<(usize, usize), Vec<[usize; 3]>> = HashMap::default();
        let mut segs = HashSet::default();
        for f in &faces {
            for (u, w) in [(f[0], f[1]), (f[1], f[2]), (f[0], f[2])] {
                inc_faces.entry((u, w)).or_default().push(*f);
                segs.insert((u, w));
            }
        }
        let mut failed = HashSet::default();
        let outcome =
            recover_segment_coplanar_region(&mut tets, a, b, &inc_faces, &segs, &mut failed);
        assert!(matches!(outcome, CoplanarOutcome::Recovered));
        assert!(has(&tets, a, b));
        assert!((volume(&tets) - 1.0 / 3.0).abs() < 1e-12);
    }
}
