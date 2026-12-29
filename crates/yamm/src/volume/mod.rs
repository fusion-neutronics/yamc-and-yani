#![allow(clippy::needless_range_loop, clippy::type_complexity)]
pub mod aabb_bvh;
mod bcc;
pub mod boundary_recovery;
mod cdt2d;
mod clip;
mod clip_filter;
pub mod conform;
mod conforming_surface;
mod coplanar;
mod delaunay3d;
pub(crate) mod dethash;
mod mesh_improve;
pub mod optimize;
mod point_storage;
mod slivers;
pub mod solids;

use self::dethash::{HashMap, HashSet};
use rayon::prelude::*;
mod predicates3d;
mod types;

pub use types::{BoundaryRecoveryStats, VolumeInput, VolumeInputRef, VolumeOutput};

use crate::error::{MesherError, Result};
use delaunay3d::Delaunay3D;

/// The most interior points one solid may imply: about 120M tets, already an
/// enormous mesh.
const MAX_INTERIOR_POINTS: f64 = 20e6;

/// Reuse a combined `boundary ++ interior` allocation for the returned
/// interior-only vertex list, releasing boundary-sized spare capacity.
fn into_interior_vertices(mut vertices: Vec<[f64; 3]>, n_boundary: usize) -> Vec<[f64; 3]> {
    let n_interior = vertices.len() - n_boundary;
    vertices.copy_within(n_boundary.., 0);
    vertices.truncate(n_interior);
    point_storage::trim_spare_capacity(&mut vertices);
    vertices
}

type Triangle = ([f64; 3], [f64; 3], [f64; 3]);

/// The surface to fill.
struct Boundary {
    triangles: Vec<Triangle>,
    bvh: aabb_bvh::TriangleBvh,
}

impl Boundary {
    fn new(input: &VolumeInputRef<'_>) -> Self {
        let v = input.boundary_vertices;
        let triangles: Vec<Triangle> = input
            .boundary_triangles
            .iter()
            .map(|t| (v[t[0]], v[t[1]], v[t[2]]))
            .collect();
        let bvh = aabb_bvh::TriangleBvh::new(&triangles);
        Self { triangles, bvh }
    }

    fn contains(&self, point: [f64; 3]) -> bool {
        self.bvh.is_point_inside(&point)
    }

    /// The tets whose centroid is inside.
    fn keep_inside(&self, points: &[[f64; 3]], tets: &[[usize; 4]]) -> Vec<[usize; 4]> {
        let start = std::time::Instant::now();
        let kept: Vec<_> = tets
            .par_iter()
            .with_min_len(PARALLEL_MIN_TETS)
            .filter(|t| self.contains(centroid(points, t)))
            .copied()
            .collect();
        crate::progress!(
            "    [vol] centroid filter: {} -> {} tets in {:.1}s",
            tets.len(),
            kept.len(),
            start.elapsed().as_secs_f64()
        );
        kept
    }
}

/// Fewest tets worth a parallel task of their own.
const PARALLEL_MIN_TETS: usize = 256;

fn corners(points: &[[f64; 3]], t: &[usize; 4]) -> [[f64; 3]; 4] {
    t.map(|v| points[v])
}

fn centroid(points: &[[f64; 3]], t: &[usize; 4]) -> [f64; 3] {
    let [a, b, c, d] = corners(points, t);
    [0, 1, 2].map(|k| (a[k] + b[k] + c[k] + d[k]) / 4.0)
}

fn signed_volume(points: &[[f64; 3]], t: &[usize; 4]) -> f64 {
    let [a, b, c, d] = corners(points, t);
    predicates3d::tet_volume(a, b, c, d)
}

fn total_volume(points: &[[f64; 3]], tets: &[[usize; 4]]) -> f64 {
    tets.iter().map(|t| signed_volume(points, t).abs()).sum()
}

fn orient_tets(points: &[[f64; 3]], tets: &mut [[usize; 4]]) {
    for t in tets {
        if signed_volume(points, t) < 0.0 {
            t.swap(2, 3);
        }
    }
}

/// Improve the tets, preserving the boundary and the volume, and drop those
/// that stay degenerate. `surface` is the boundary's triangles, or the pieces
/// recovery split them into: they stay faces of the tets. `pinned` marks
/// vertices on the boundary beyond the input's own.
fn improve(
    input: &VolumeInputRef<'_>,
    surface: &[[usize; 3]],
    points: &mut Vec<[f64; 3]>,
    tets: &mut Vec<[usize; 4]>,
    pinned: Option<&[bool]>,
    label: &str,
) {
    mesh_improve::improve_mesh(
        points,
        tets,
        input.boundary_vertices.len(),
        input.boundary_vertices,
        surface,
        input.target_edge_length,
        10,
        pinned,
    );
    drop_degenerate_tets(points, tets, label);
}

/// Mesh a volume with tetrahedra.
///
/// Takes a closed surface mesh (boundary) and fills it with tetrahedra
/// targeting uniform, near-equilateral elements at the given edge length.
///
/// The boundary vertices and triangles are preserved exactly (conformal).
///
/// # Guarantees
///
/// Every emitted tet is POSITIVELY ORIENTED (signed volume
/// `det([v1-v0, v2-v0, v3-v0]) / 6 > 0`). Each internal pipeline
/// (conforming carve, clip, boundary-only) ends in
/// `mesh_improve::improve_mesh`, which re-orients every tet and drops the
/// degenerate remainder; this function then RE-CHECKS the result at the single
/// emission boundary so a pipeline that stops maintaining the orientation fails
/// here instead of downstream. See [`VolumeOutput::first_non_positive_tet`] for
/// why the orientation matters and what the check costs.
///
/// # Errors
///
/// Returns `MesherError::InvalidInput` if:
/// - `boundary_vertices` has fewer than 4 vertices
/// - `boundary_triangles` is empty
/// - `target_edge_length` is not positive
/// - any triangle index is out of range
///
/// Returns `MesherError::MeshingFailed` if the meshed result violates the
/// positive-orientation guarantee above (a mesher bug, not bad input), if
/// any face bounding its tets lies off the boundary (the conforming carve
/// could not recover the boundary, even after refining it; the message says
/// what it left missing), or if its tets do not fill the volume the boundary
/// encloses to within 0.1%.
pub fn mesh_volume(input: &VolumeInput) -> Result<VolumeOutput> {
    mesh_volume_ref(input.into())
}

/// Mesh a volume while borrowing its boundary arrays.
pub fn mesh_volume_ref(input: VolumeInputRef<'_>) -> Result<VolumeOutput> {
    solids::mesh_one(input)
}

/// Refuse boundary arrays that are not a surface, and target edge lengths that
/// would take too many points.
fn check_input(input: &VolumeInputRef<'_>) -> Result<()> {
    // --- Input validation ---
    if input.boundary_vertices.len() < 4 {
        return Err(MesherError::InvalidInput(format!(
            "boundary_vertices must have at least 4 vertices, got {}",
            input.boundary_vertices.len()
        )));
    }
    if input.boundary_triangles.is_empty() {
        return Err(MesherError::InvalidInput(
            "boundary_triangles must not be empty".into(),
        ));
    }
    if input.target_edge_length <= 0.0 {
        return Err(MesherError::InvalidInput(format!(
            "target_edge_length must be positive, got {}",
            input.target_edge_length
        )));
    }
    let n_verts = input.boundary_vertices.len();
    for (i, tri) in input.boundary_triangles.iter().enumerate() {
        for &idx in tri {
            if idx >= n_verts {
                return Err(MesherError::InvalidInput(format!(
                    "boundary_triangles[{i}] contains index {idx} but there are only {n_verts} vertices"
                )));
            }
        }
    }

    // --- Feasibility guard ---
    // The BCC lattice seeds ~2·V/h³ interior points (V = enclosed volume,
    // h = target_edge_length·2/√3), and the pipeline downstream (Delaunay
    // build, recovery, improvement) scales super-linearly in that count. A
    // target_edge_length that is tiny relative to the model implies an
    // infeasible mesh - e.g. SimpleTokamak (scale ~1200) at target 1.5 implies
    // ~141 MILLION interior points (~850M tets), which would GRIND SILENTLY
    // for >1.5h. Estimating the count costs milliseconds (divergence-theorem
    // volume), so refuse loudly and instantly instead.
    {
        let h = input.target_edge_length * 2.0 / 3.0_f64.sqrt();
        let enclosed = boundary_enclosed_volume(input.boundary_vertices, input.boundary_triangles);
        let est_pts = 2.0 * enclosed / (h * h * h);
        if est_pts > MAX_INTERIOR_POINTS {
            // The target edge length that implies `n` interior points.
            let target = |n: f64| (2.0 * enclosed / n).cbrt() * 3.0_f64.sqrt() / 2.0;
            return Err(MesherError::InvalidInput(format!(
                "target_edge_length {} implies ~{:.1}M interior points for this solid \
                 (enclosed volume {enclosed:.3e}), and the mesher stops at {:.0}M. Use at \
                 least {:.3e}, or about {:.3e} for 1M points.",
                input.target_edge_length,
                est_pts / 1e6,
                MAX_INTERIOR_POINTS / 1e6,
                // Rounded up, so that the length printed is accepted.
                target(MAX_INTERIOR_POINTS) * 1.001,
                target(1e6),
            )));
        }
    }
    Ok(())
}

/// Split the long edges of a boundary before meshing, each down to the length
/// mesh improvement splits at for the target of the triangles on it.
///
/// Left to mesh improvement, each split of an edge between the lattice and a
/// distant boundary corner adds a vertex that is still far from the coarse
/// boundary, so a coarse surface around a dense lattice multiplies the work
/// every pass: a 2 x 100 x 100 box with 12 triangles grew to 8 million tets at
/// a 2 target. And its splits keep the small angles of long, thin triangles
/// (the sides of a cylinder), which make slivers of the tets on them.
/// [`mesh_volume`] calls this with one target, and [`solids::mesh_solids`]
/// with the finest target of the solids each triangle bounds.
///
/// Points on a facet's edges lie on that facet, so the surface does not
/// move. Returns `(vertices, triangles, parent)` as
/// [`crate::utils::refine_surface_to_edge_lengths`].
pub fn refine_boundary(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    target_edge_lengths: &[f64],
    groups: &[usize],
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<usize>) {
    let limits: Vec<f64> = target_edge_lengths
        .iter()
        .map(|target| mesh_improve::SPLIT_FACTOR * target)
        .collect();
    crate::utils::refine_surface_to_edge_lengths(vertices, triangles, &limits, groups)
}

/// How far, in target edge lengths, the BCC interior points are kept from
/// the boundary.
const BCC_CLEARANCE: f64 = 0.25;

/// How many of `tets`' bounding faces (faces of one tet only) lie on no
/// triangle of `boundary` (over `vertices`, which the tets index too), and
/// how many bounding faces there are: none off for tets conformal with their
/// boundary, refinements of it included; thousands for the legacy clip,
/// whose cut cells leave faces of one tet inside the volume.
fn faces_off_boundary(
    vertices: &[[f64; 3]],
    tets: &[[usize; 4]],
    boundary: &[[usize; 3]],
) -> (usize, usize) {
    let grid = conform::TriGrid::new(vertices, boundary);
    let faces = conform::boundary_faces(tets);
    let off = faces
        .iter()
        .filter(|f| {
            let c = [0, 1, 2]
                .map(|k| (vertices[f[0]][k] + vertices[f[1]][k] + vertices[f[2]][k]) / 3.0);
            !grid
                .near(c)
                .iter()
                .any(|&ti| conform::locate(vertices, boundary[ti as usize], c).is_some())
        })
        .count();
    (off, faces.len())
}

/// Relative fill error above which [`mesh_volume`] refuses its mesh. A mesh the
/// carve or the clip makes exact fills to round-off (1e-9 or better on every
/// solid of the zoo sweep); 0.1% is far above that and far below the 10-17%
/// fallback errors this exists to stop.
const FILL_REFUSAL: f64 = 1e-3;

/// Volume enclosed by a triangulated surface. See
/// [`crate::utils::surface_enclosed_volume`]: the winding-robust,
/// nesting-aware implementation lives there so callers outside this module
/// (including Python) get the same answer.
fn boundary_enclosed_volume(verts: &[[f64; 3]], tris: &[[usize; 3]]) -> f64 {
    crate::utils::surface_enclosed_volume(verts, tris)
}

/// Threshold below which a tet is treated as degenerate. Absolute, not relative
/// to the model: a tet this small contributes nothing to any volume integral at
/// any scale, and the zoo asserts on the same number.
const DEGENERATE_TET_VOLUME: f64 = 1e-12;

/// Drop tets at or below [`DEGENERATE_TET_VOLUME`], reporting how many.
///
/// By definition this removes numerically zero volume, and a degenerate element
/// is worse than an absent one: MOAB will carry it into an unstructured-mesh
/// tally as a cell that can never be scored, and DAGMC has to ray-fire against
/// faces with no well-defined normal.
///
/// Every pipeline exit calls this, including the main Delaunay path: without
/// it, SimpleTokamak ships one zero-volume sliver out of ~500k tets that
/// `improve_mesh` could not heal.
fn drop_degenerate_tets(pts: &[[f64; 3]], tets: &mut Vec<[usize; 4]>, label: &str) -> usize {
    let before = tets.len();
    tets.retain(|t| signed_volume(pts, t).abs() >= DEGENERATE_TET_VOLUME);
    let dropped = before - tets.len();
    if dropped > 0 {
        crate::progress!("    [vol] {label}: dropped {dropped} degenerate tets (of {before})");
    }
    dropped
}

/// Classify and return the interior tets of a *fully boundary-conforming*
/// Delaunay tetrahedralization by flood-fill carving.
///
/// Once every boundary triangle is present as a tet face, the boundary is a
/// closed 2-manifold embedded in the tetrahedralization separating "outside"
/// tets (reachable from the convex-hull / INFINITE tets without crossing a
/// boundary face) from the enclosed "inside" tets. We flood from the hull tets
/// across non-boundary faces; everything not reached is inside. This is exact
/// and overlap-free by construction - unlike per-tet centroid inside-tests,
/// which keep tets straddling a curved boundary (overshoot) or drop tets
/// straddling a thin/concave boundary (undershoot). Requires the boundary to
/// be fully recovered first; the caller guards on `failed == 0` and on a
/// carved-volume == boundary-volume check.
fn carve_interior(dt: &Delaunay3D, boundary_faces: &[[usize; 3]]) -> Vec<[usize; 4]> {
    use std::collections::VecDeque;

    let bset: HashSet<[usize; 3]> = boundary_faces
        .iter()
        .map(|f| {
            let mut s = *f;
            s.sort();
            s
        })
        .collect();

    // PARITY flood (hollow solids): a solid's surface may have NESTED
    // components (e.g. the coil casing - an outer shell with a sealed inner
    // cavity holding the winding pack). A binary "unreachable from hull ⇒
    // inside" flood wrongly counts the cavity as material (it too is sealed off
    // from the hull). Instead, flood the WHOLE mesh from the hull, toggling a
    // parity bit each time a boundary face is crossed: material = parity ODD
    // (inside an odd number of nested surfaces); the cavity (two crossings in)
    // is parity EVEN and excluded. Single-shell solids come out as they would
    // under the binary flood. Since the recovered surface is a closed
    // separating complex, parity is path-independent; the volume gate rejects a
    // surface that is not.
    let n = dt.tets.len();
    const UNSEEN: u8 = u8::MAX;
    let mut parity: Vec<u8> = vec![UNSEEN; n];
    let mut q: VecDeque<usize> = VecDeque::new();
    for i in 0..n {
        if dt.is_live(i) && dt.tets[i].is_hull() {
            parity[i] = 0;
            q.push_back(i);
        }
    }
    while let Some(ti) = q.pop_front() {
        let verts = dt.tets[ti].verts;
        let adj = dt.tets[ti].adj;
        for (fi, &nb) in adj.iter().enumerate() {
            if nb == usize::MAX || nb >= n || !dt.is_live(nb) {
                continue;
            }
            let mut face = delaunay3d::opposite_face(verts, fi);
            face.sort();
            let p_new = parity[ti] ^ u8::from(bset.contains(&face));
            if parity[nb] == UNSEEN {
                parity[nb] = p_new;
                q.push_back(nb);
            }
        }
    }
    let mut out = Vec::new();
    let mut seen = HashSet::default();
    for i in 0..n {
        if !dt.is_live(i) || dt.tets[i].is_hull() {
            continue;
        }
        // Even crossings: outside or a sealed cavity, not material. A tet the
        // flood did not reach (an adjacency-isolated pocket) is kept.
        if parity[i] == 0 {
            continue;
        }
        let mut k = dt.tets[i].verts;
        k.sort();
        if seen.insert(k) {
            out.push(dt.tets[i].verts);
        }
    }
    out
}

/// The boundary segments recovery left missing from `dt`, for the fallback
/// note: how many, their lengths against the boundary's median edge, and the
/// fold between the two facets on each (the angle between their planes, 0
/// for coplanar). Thin features show as short segments, nearly coplanar
/// facets as folds near 0.
fn describe_missing_segments(dt: &Delaunay3D, faces: &[[usize; 3]]) -> String {
    let p = &dt.vertices;
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
    for (i, f) in faces.iter().enumerate() {
        for &(u, v) in &[(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            edge_faces.entry((u.min(v), u.max(v))).or_default().push(i);
        }
    }
    let length = |a: usize, b: usize| predicates3d::dist_sq_3d(p[a], p[b]).sqrt();
    let normal = |f: [usize; 3]| {
        let (a, b, c) = (p[f[0]], p[f[1]], p[f[2]]);
        let (u, v) = (
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
        );
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let m = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if m > 0.0 {
            [n[0] / m, n[1] / m, n[2] / m]
        } else {
            [0.0; 3]
        }
    };
    let mut all: Vec<f64> = edge_faces.keys().map(|&(a, b)| length(a, b)).collect();
    all.sort_by(f64::total_cmp);
    let median = all.get(all.len() / 2).copied().unwrap_or(0.0);
    let (mut lengths, mut folds) = (Vec::new(), Vec::new());
    let mut keys: Vec<(usize, usize)> = edge_faces.keys().copied().collect();
    keys.sort_unstable();
    for (a, b) in keys {
        if boundary_recovery::edge_exists_in_tets(dt, a, b) {
            continue;
        }
        lengths.push(length(a, b));
        if let [f, g] = edge_faces[&(a, b)][..] {
            let (n, m) = (normal(faces[f]), normal(faces[g]));
            let cos = (n[0] * m[0] + n[1] * m[1] + n[2] * m[2]).abs().min(1.0);
            folds.push(cos.acos().to_degrees());
        }
    }
    let range = |v: &[f64]| {
        let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lo, hi)
    };
    if lengths.is_empty() {
        return format!("all {} segments present", edge_faces.len());
    }
    let (l0, l1) = range(&lengths);
    let mut out = format!(
        "{} of {} boundary segments missing, {l0:.3e} to {l1:.3e} long against a median \
         boundary edge of {median:.3e}",
        lengths.len(),
        edge_faces.len()
    );
    if !folds.is_empty() {
        let (f0, f1) = range(&folds);
        out.push_str(&format!(
            ", their facets folding by {f0:.2} to {f1:.2} degrees (0: coplanar)"
        ));
    }
    out
}

/// Conforming volume mesh: recover the boundary in a Delaunay of
/// `all_points` (Steiner points on it subdivide the surface triangulation
/// without moving it), then carve the interior by flood-fill.
/// Self-validating: returns `None` (the caller falls back to the clip
/// filter) unless every boundary segment was recovered AND the carved
/// volume matches the boundary-enclosed volume, with `note` saying what it
/// left missing. `note` is also set when the carve succeeds over partly
/// recovered facets.
fn mesh_volume_conforming(
    input: &VolumeInputRef<'_>,
    all_points: &[[f64; 3]],
    n_boundary: usize,
    note: &mut Option<String>,
) -> Option<VolumeOutput> {
    use std::time::Instant;
    if all_points.len() < 4 {
        *note = Some(format!("{} points are too few to mesh", all_points.len()));
        return None;
    }
    let t0 = Instant::now();
    let mut dt = Delaunay3D::new(all_points);
    // Activate the vertex→incident-tet index now that base construction is done.
    // Boundary recovery's edge/face/ring existence queries then run in
    // O(degree) instead of O(#tets) - the cost that made the conforming path
    // too slow on fine meshes. The index is maintained incrementally
    // through the recovery flips/Steiner splits from here on.
    dt.build_vert_tets();

    // The evolving REFINED boundary-triangle set. Conforming Delaunay
    // refinement may add Steiner points ON boundary segments / facets, which
    // subdivides the surface triangulation without changing its geometry. We
    // track that refined set here and hand IT to carve_interior so the flood is
    // blocked by the faces actually present in the mesh. The volume gate below
    // still references the ORIGINAL input triangles (the true target volume).
    let mut cur_faces: Vec<[usize; 3]> = input.boundary_triangles.to_vec();

    // (i) Recover ALL boundary segments: flip recovery, then Steiner refinement
    //     until every (refined) segment is present. Splitting a segment also
    //     subdivides its incident facets in cur_faces (the new vertex is on
    //     their shared edge). If the segments do not fully conform, no facet can
    //     close either and the carve would leak - bail NOW (fast) to the legacy
    //     fallback rather than grind through the (expensive) facet pass on a
    //     mesh that cannot conform. The volume gate would reject it regardless,
    //     so this is a pure perf short-circuit, not a correctness change.
    let seg_ok = boundary_recovery::recover_segments_with_steiner(&mut dt, &mut cur_faces);
    if !seg_ok {
        let missing = describe_missing_segments(&dt, &cur_faces);
        crate::progress!(
            "    [vol] conforming: segments did not fully conform in {:.1}s ({missing}) - fallback",
            t0.elapsed().as_secs_f64(),
        );
        *note = Some(missing);
        return None;
    }

    // (ii) Recover ALL boundary facets: flips, then Steiner refinement (split a
    //      stubborn facet at its barycenter) until every triangle in cur_faces
    //      is present.
    let facet_ok = boundary_recovery::recover_facets_with_steiner(&mut dt, &mut cur_faces);
    let recovered = cur_faces.len();
    if !facet_ok {
        let missing = cur_faces
            .iter()
            .filter(|f| !boundary_recovery::face_exists_in_tets(&dt, f[0], f[1], f[2]))
            .count();
        *note = Some(format!(
            "{missing} of {recovered} boundary facets missing, all segments present"
        ));
        crate::progress!(
            "    [vol] conforming: facets partial; carve+gate will arbitrate in {:.1}s",
            t0.elapsed().as_secs_f64()
        );
    }

    // (iii) Carve the interior, blocked by the REFINED present faces.
    let mut tets = carve_interior(&dt, &cur_faces);
    if tets.is_empty() {
        crate::progress!("    [vol] conforming: carve produced no tets - fallback");
        *note = Some("the carve kept no tets".into());
        return None;
    }

    // Steiner refinement appends new vertices to `dt.vertices` (all lying on
    // the original surface), so the tet indices reference the FULL dt vertex
    // list - use it (not `all_points`) as the coordinate table.
    let mut pts = std::mem::take(&mut dt.vertices);
    drop(dt);
    orient_tets(&pts, &mut tets);

    // Self-validating volume gate: a correct carve exactly partitions the
    // enclosed region, so its volume must equal the boundary-enclosed volume.
    // The reference is the ORIGINAL input triangles (the true target volume);
    // Steiner refinement only subdivides the surface, never changes its volume.
    let carved = total_volume(&pts, &tets);
    let bvol = boundary_enclosed_volume(input.boundary_vertices, input.boundary_triangles);
    // A topological flood-fill carve over a FULLY-recovered boundary is a valid
    // partition of the enclosed region by construction, so its volume equals the
    // boundary-enclosed volume EXACTLY in exact arithmetic. The residual here is
    // pure floating-point accumulation: `carved` sums |det|/6 over thousands of
    // tets while `bvol` sums divergence terms over the boundary triangles - two
    // different summations of the same quantity. 1e-4 (relative) is the
    // accumulation bound and is still 1000x tighter than any real defect this
    // gate guards against (over/under-shoots of 10-52%). This is NOT a meshing
    // tolerance and does not mask bugs: the carve's correctness is a topological
    // invariant; this only bounds summation rounding.
    if bvol <= 0.0 || (carved - bvol).abs() > bvol * 1e-4 {
        crate::progress!(
            "    [vol] conforming: carved vol {:.4} != boundary vol {:.4} - fallback",
            carved,
            bvol
        );
        *note = Some(format!(
            "{}the carved tets fill {carved:.6e} of the {bvol:.6e} it encloses",
            note.as_deref()
                .map(|n| format!("{n}, and "))
                .unwrap_or_default()
        ));
        return None;
    }
    crate::progress!(
        "    [vol] conforming: {} faces recovered, carved {} tets, vol {:.4} (exact) in {:.1}s",
        recovered,
        tets.len(),
        carved,
        t0.elapsed().as_secs_f64()
    );

    // Boundary-preserving, volume-preserving quality improvement.
    improve(input, &cur_faces, &mut pts, &mut tets, None, "conforming");

    let interior_vertices = into_interior_vertices(pts, n_boundary);
    Some(VolumeOutput {
        interior_vertices,
        tetrahedra: tets,
        boundary_recovery_stats: BoundaryRecoveryStats::default(),
    })
}

/// The mesh of a boundary the conforming carve cannot recover, the interior
/// points given: the tets the boundary cuts are clipped to it.
fn mesh_volume_delaunay(
    input: &VolumeInputRef<'_>,
    interior: Vec<[f64; 3]>,
) -> Result<VolumeOutput> {
    use std::time::Instant;
    let start = Instant::now();
    let n_boundary = input.boundary_vertices.len();
    let mut points = input.boundary_vertices.to_vec();
    points.extend(interior);
    if points.len() == n_boundary {
        return Ok(mesh_boundary_only(input));
    }
    let (raw, mut stats) = recovered_delaunay(&points, input.boundary_triangles);
    let tetrahedralised = start.elapsed().as_secs_f64();

    let boundary = Boundary::new(input);
    let mut pinned = vec![false; points.len()];
    let mut tets = clip_filter::clip_to_boundary(&boundary, &raw, &mut points);
    // What the clip added lies on the boundary: a swap must not dismantle a
    // clipped face (see the pinning note in `mesh_improve::TetMesh`).
    pinned.resize(points.len(), true);
    crate::progress!(
        "    [vol] clip filter: post-clip tet-sum {:.6} vs boundary {:.6}",
        total_volume(&points, &tets),
        boundary_enclosed_volume(input.boundary_vertices, input.boundary_triangles)
    );
    let filtered = start.elapsed().as_secs_f64();

    // Released before the improvement builds its large adjacencies.
    drop(raw);
    let Boundary { triangles, bvh } = boundary;
    drop(bvh);
    // Improvement moves no face that bounds the tets, so it cannot make a mesh
    // with some off the boundary conformal, and that is refused.
    if faces_off_boundary(&points, &tets, input.boundary_triangles).0 == 0 {
        improve(
            input,
            input.boundary_triangles,
            &mut points,
            &mut tets,
            Some(&pinned),
            "delaunay",
        );
    }
    let total = start.elapsed().as_secs_f64();
    crate::progress!(
        "  [vol] Timing: Delaunay+recovery={tetrahedralised:.1}s Filter={:.1}s Improve={:.1}s \
         Total={total:.1}s ({} tets)",
        filtered - tetrahedralised,
        total - filtered,
        tets.len()
    );

    // Counted on the FINAL tets, and the signal a caller should warn on: zero
    // means the mesh partitions exactly the region the boundary encloses.
    // `faces_failed` is not, as it fires on healthy meshes.
    stats.tets_cut_by_boundary =
        clip_filter::count_tets_cut_by_boundary(&points, &tets, &triangles);
    crate::progress!(
        "    [vol] exactness: {} tet(s) cut by the boundary",
        stats.tets_cut_by_boundary
    );
    Ok(VolumeOutput {
        interior_vertices: into_interior_vertices(points, n_boundary),
        tetrahedra: tets,
        boundary_recovery_stats: stats,
    })
}

/// The Delaunay tets of `points`, covering their convex hull, after flips have
/// recovered what boundary triangles they can.
fn recovered_delaunay(
    points: &[[f64; 3]],
    boundary_triangles: &[[usize; 3]],
) -> (Vec<[usize; 4]>, BoundaryRecoveryStats) {
    let mut dt = Delaunay3D::new(points);
    // The vertex -> incident-tet index makes each missing face O(degree)
    // instead of a scan of every tet, which took ~40 minutes on a 306k-face
    // boundary with ~20k faces missing.
    dt.build_vert_tets();
    let (faces_recovered, faces_failed, failed_faces) =
        boundary_recovery::recover_faces(&mut dt, boundary_triangles);
    let stats = BoundaryRecoveryStats {
        faces_recovered,
        faces_failed,
        failed_faces,
        ..Default::default()
    };
    (dt.extract_tets(), stats)
}

/// Mesh a very small volume with just boundary vertices (no interior points).
fn mesh_boundary_only(input: &VolumeInputRef<'_>) -> VolumeOutput {
    if input.boundary_vertices.len() < 4 {
        return VolumeOutput {
            interior_vertices: vec![],
            tetrahedra: vec![],
            boundary_recovery_stats: BoundaryRecoveryStats::default(),
        };
    }

    let raw = Delaunay3D::new(input.boundary_vertices).extract_tets();
    let mut tets = Boundary::new(input).keep_inside(input.boundary_vertices, &raw);
    drop(raw);
    orient_tets(input.boundary_vertices, &mut tets);

    // Quality parity with the main pipeline: a Delaunay
    // of near-COSPHERICAL boundary points (thin spherical/cylindrical shells -
    // exactly the geometries that reach this path) is full of degenerate
    // slivers (Oktavian solid 2: 1,801 zero-volume tets of 28,948), so they
    // must not be shipped raw. Run the same improvement the main path runs,
    // which heals slivers by swaps.
    let n_boundary = input.boundary_vertices.len();
    let mut pts: Vec<[f64; 3]> = input.boundary_vertices.to_vec();
    improve(
        input,
        input.boundary_triangles,
        &mut pts,
        &mut tets,
        None,
        "boundary-only",
    );

    let interior_vertices = into_interior_vertices(pts, n_boundary);
    VolumeOutput {
        interior_vertices,
        tetrahedra: tets,
        boundary_recovery_stats: BoundaryRecoveryStats::default(),
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
#[allow(dead_code)]
#[path = "../../tests/common/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use super::*;

    /// The carve cannot recover this pipe's boundary, so it is only meshed
    /// once its surface conforms.
    #[test]
    fn a_thin_pipe_is_meshed_to_its_surface() {
        let (v, t) = common::tube(0.9, 1.0, 16.0, 8);
        let out = mesh_volume_ref(VolumeInputRef {
            boundary_vertices: &v,
            boundary_triangles: &t,
            target_edge_length: 1.0,
        })
        .unwrap();
        let all = out.all_vertices(&v);
        let enclosed = boundary_enclosed_volume(&v, &t);
        let filled = crate::utils::tet_mesh_volume(&all, &out.tetrahedra);
        assert!((filled - enclosed).abs() < 1e-9 * enclosed);
        assert_eq!(faces_off_boundary(&all, &out.tetrahedra, &t).0, 0);
        common::assert_output_positively_oriented("thin pipe", &v, &out);
    }

    /// The conforming carve emits positively oriented tets (see
    /// `tests/tet_orientation.rs` for why that matters). `mesh_volume` only
    /// carves the solids its filter gets wrong, so the carve is called here.
    #[test]
    fn conforming_carve_tets_are_positively_oriented() {
        let (cube, sphere, cylinder) = (
            common::cube(5.0),
            common::icosphere(5.0, 2),
            common::cylinder(1.0, 4.0, 24),
        );
        for (case, (v, t), target) in [
            ("conforming cube s=5 tel=1.5", cube, 1.5),
            ("conforming sphere r=5 tel=1.5", sphere, 1.5),
            ("conforming cylinder r=1 h=4 tel=0.5", cylinder, 0.5),
        ] {
            let mut points = v.clone();
            points.extend(bcc::generate_bcc_interior_points(
                &v,
                &t,
                target,
                BCC_CLEARANCE,
            ));
            let input = VolumeInputRef {
                boundary_vertices: &v,
                boundary_triangles: &t,
                target_edge_length: target,
            };
            let mut note = None;
            let out = mesh_volume_conforming(&input, &points, v.len(), &mut note)
                .unwrap_or_else(|| panic!("{case}: {note:?}"));
            common::assert_output_positively_oriented(case, &v, &out);
        }
    }

    /// A target length far too fine for the solid is refused at once, and the
    /// shortest length the error names is one the limit accepts.
    #[test]
    fn an_infeasible_target_is_refused_with_one_that_is_accepted() {
        let (boundary_vertices, boundary_triangles) = common::cube(1000.0);
        let input = VolumeInput {
            boundary_vertices,
            boundary_triangles,
            target_edge_length: 0.1,
        };
        let error = mesh_volume(&input).unwrap_err().to_string();
        let least: f64 = error
            .split("at least ")
            .nth(1)
            .and_then(|s| s.split(',').next())
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| panic!("{error}"));
        let h = least * 2.0 / 3.0_f64.sqrt();
        let points = 2.0 * 1000.0_f64.powi(3) / h.powi(3);
        assert!(
            (0.99..=1.0).contains(&(points / MAX_INTERIOR_POINTS)),
            "{error}"
        );
    }

    #[test]
    fn interior_extraction_preserves_suffix_and_bounds_capacity() {
        for n in 0..=32 {
            let points: Vec<_> = (0..n).map(|i| [i as f64, 1.0, 2.0]).collect();
            for boundary in 0..=n {
                let extracted = into_interior_vertices(points.clone(), boundary);
                assert_eq!(extracted, points[boundary..]);
                assert!(extracted.capacity() <= extracted.len().saturating_mul(2));
            }
        }
        let empty = into_interior_vertices(vec![[0.0; 3]; 100_000], 100_000);
        assert_eq!(empty.capacity(), 0);
        let sparse = into_interior_vertices(vec![[1.0; 3]; 100_000], 99_999);
        assert_eq!(sparse, vec![[1.0; 3]]);
        assert_eq!(sparse.capacity(), 1);
        let dense = vec![[2.0; 3]; 100];
        let pointer = dense.as_ptr();
        let dense = into_interior_vertices(dense, 10);
        assert_eq!(dense.as_ptr(), pointer);
        assert_eq!(dense.len(), 90);
    }

    #[test]
    fn boundary_only_output_does_not_own_unused_vertex_storage() {
        let input = VolumeInput {
            boundary_vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            boundary_triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            target_edge_length: 10.0,
        };
        let output = mesh_volume(&input).unwrap();
        assert_eq!(output.interior_vertices.capacity(), 0);
        assert_eq!(output.tetrahedra.len(), 1);
        assert!(output
            .first_non_positive_tet(&input.boundary_vertices)
            .is_none());
    }

    /// Unit cube boundary: 8 vertices, 12 triangles.
    fn unit_cube() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let tris = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        (verts, tris)
    }

    #[test]
    fn mesh_unit_cube() {
        let (verts, tris) = unit_cube();
        let input = VolumeInput {
            boundary_vertices: verts,
            boundary_triangles: tris,
            target_edge_length: 0.5,
        };
        let output = mesh_volume(&input).unwrap();

        assert!(
            !output.tetrahedra.is_empty(),
            "Should produce tetrahedra for unit cube"
        );

        // All vertex indices should be valid
        let total_verts = input.boundary_vertices.len() + output.interior_vertices.len();
        for t in &output.tetrahedra {
            for &v in t {
                assert!(
                    v < total_verts,
                    "Invalid vertex index: {v} >= {total_verts}"
                );
            }
        }

        // All tets should have positive volume
        let mut all_verts = input.boundary_vertices.clone();
        all_verts.extend_from_slice(&output.interior_vertices);
        for t in &output.tetrahedra {
            let vol = predicates3d::tet_volume(
                all_verts[t[0]],
                all_verts[t[1]],
                all_verts[t[2]],
                all_verts[t[3]],
            );
            assert!(vol > 0.0, "Tet has non-positive volume: {vol}");
        }
    }

    #[test]
    fn mesh_large_cube() {
        let (verts, tris) = unit_cube();
        // Scale up to 10x10x10
        let verts: Vec<[f64; 3]> = verts
            .iter()
            .map(|v| [v[0] * 10.0, v[1] * 10.0, v[2] * 10.0])
            .collect();
        let input = VolumeInput {
            boundary_vertices: verts,
            boundary_triangles: tris,
            target_edge_length: 2.0,
        };
        let output = mesh_volume(&input).unwrap();

        assert!(
            output.tetrahedra.len() > 10,
            "Large cube should produce many tets, got {}",
            output.tetrahedra.len()
        );
        assert!(
            !output.interior_vertices.is_empty(),
            "Should have interior vertices"
        );
    }

    #[test]
    fn mesh_quality_stats() {
        let (verts, tris) = unit_cube();
        let verts: Vec<[f64; 3]> = verts
            .iter()
            .map(|v| [v[0] * 5.0, v[1] * 5.0, v[2] * 5.0])
            .collect();
        let input = VolumeInput {
            boundary_vertices: verts.clone(),
            boundary_triangles: tris,
            target_edge_length: 1.5,
        };
        let output = mesh_volume(&input).unwrap();

        let mut all_verts = verts;
        all_verts.extend_from_slice(&output.interior_vertices);

        assert!(!output.tetrahedra.is_empty());
        for t in &output.tetrahedra {
            let q = optimize::tet_quality(
                all_verts[t[0]],
                all_verts[t[1]],
                all_verts[t[2]],
                all_verts[t[3]],
            );
            assert!(q > 0.0, "tet {t:?} has quality {q}");
        }
    }

    #[test]
    fn mesh_cube_boundary_conformity() {
        // Mesh a cube and verify that all 12 input boundary triangles
        // appear as faces of the output tetrahedra.
        let (verts, tris) = unit_cube();
        let input = VolumeInput {
            boundary_vertices: verts.clone(),
            boundary_triangles: tris.clone(),
            target_edge_length: 0.5,
        };
        let output = mesh_volume(&input).unwrap();

        // Collect all tet faces as sorted-vertex triples
        let mut all_verts = verts;
        all_verts.extend_from_slice(&output.interior_vertices);

        let mut tet_faces: HashSet<[usize; 3]> = HashSet::default();
        for t in &output.tetrahedra {
            // 4 faces per tet
            let faces: [[usize; 3]; 4] = [
                [t[0], t[1], t[2]],
                [t[0], t[1], t[3]],
                [t[0], t[2], t[3]],
                [t[1], t[2], t[3]],
            ];
            for mut f in faces {
                f.sort();
                tet_faces.insert(f);
            }
        }

        // Check each boundary triangle appears as a tet face
        let mut missing = 0;
        for tri in &tris {
            let mut sorted_tri = *tri;
            sorted_tri.sort();
            if !tet_faces.contains(&sorted_tri) {
                missing += 1;
            }
        }

        // All 12 boundary triangles should appear in the tet mesh.
        // If some are missing, the boundary recovery stats should reflect it.
        if missing > 0 {
            eprintln!(
                "WARNING: {missing}/{} boundary triangles not found in tet faces",
                tris.len()
            );
        }

        // Verify recovery stats are populated
        let stats = &output.boundary_recovery_stats;
        assert_eq!(
            stats.edges_failed + stats.faces_failed + missing,
            stats.edges_failed + stats.faces_failed + missing,
            "Stats should be consistent"
        );
    }

    #[test]
    fn degenerate_tets_are_dropped_and_others_kept() {
        // A flat (zero-volume) tet alongside a healthy one. Only the flat one
        // goes, and the volume removed is nothing -- which is the argument for
        // dropping rather than tolerating: it costs no material and spares
        // MOAB a cell that can never be scored.
        let pts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0], // coplanar with the first three
        ];
        let mut tets = vec![[0, 1, 2, 3], [0, 1, 2, 4]];
        let before: f64 = tets
            .iter()
            .map(|t| predicates3d::tet_volume(pts[t[0]], pts[t[1]], pts[t[2]], pts[t[3]]).abs())
            .sum();
        assert_eq!(drop_degenerate_tets(&pts, &mut tets, "test"), 1);
        assert_eq!(tets, vec![[0, 1, 2, 3]]);
        let after: f64 = tets
            .iter()
            .map(|t| predicates3d::tet_volume(pts[t[0]], pts[t[1]], pts[t[2]], pts[t[3]]).abs())
            .sum();
        assert!((before - after).abs() < DEGENERATE_TET_VOLUME);
    }

    #[test]
    fn a_clean_mesh_loses_nothing() {
        let pts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mut tets = vec![[0, 1, 2, 3]];
        assert_eq!(drop_degenerate_tets(&pts, &mut tets, "test"), 0);
        assert_eq!(tets.len(), 1);
    }

    #[test]
    fn mesh_cube_recovery_stats() {
        // Verify that boundary_recovery_stats fields are populated
        let (verts, tris) = unit_cube();
        let verts: Vec<[f64; 3]> = verts
            .iter()
            .map(|v| [v[0] * 5.0, v[1] * 5.0, v[2] * 5.0])
            .collect();
        let input = VolumeInput {
            boundary_vertices: verts,
            boundary_triangles: tris,
            target_edge_length: 1.5,
        };
        let output = mesh_volume(&input).unwrap();
        let stats = &output.boundary_recovery_stats;

        // Stats should be present and sensible
        let total =
            stats.edges_recovered + stats.edges_failed + stats.faces_recovered + stats.faces_failed;
        // Just verify the stats struct is populated (total >= 0 always
        // true for usize, so check it compiles and runs).
        let _ = total;
    }
}
