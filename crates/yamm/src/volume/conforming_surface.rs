//! Refining a surface until the Delaunay mesh of its own vertices contains it.
//!
//! Boundary recovery (see [`super::boundary_recovery`]) forces missing segments
//! into a Delaunay mesh, splitting each where it crosses a tet. On long, thin
//! triangles close to one another (a pipe's wall, holes that cross) every split
//! blocks others and it diverges. Splitting the surface first converges there,
//! as the pieces soon become shorter than the distance to what blocks them:
//! - only where the mesh is MISSING part of it, so the surface is refined
//!   where it is thin and left alone elsewhere;
//! - creases first, each facet between them being re-triangulated after every
//!   round to be Delaunay in its plane. Splitting the edges inside a facet
//!   along with its creases never ends: each split makes more of them.
//!
//! Points are only added on the surface's edges, so the surface does not move.

use super::boundary_recovery::{edge_exists_in_tets, face_exists_in_tets};
use super::delaunay3d::Delaunay3D;
use super::dethash::HashMap;
use super::{corners, predicates3d};
use crate::utils::{bisect_triangle, delaunay_flip_coplanar, split_point};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Most rounds of splitting. Solids that conform mostly take under 20; holes
/// of nearly the same radius that cross, the hardest measured, take 47.
const MAX_ROUNDS: usize = 64;

/// Triangles the refinement may reach: this many, plus [`MAX_GROWTH`] for each
/// one it began with. Those crossing holes need 15 for each.
const FREE_TRIANGLES: usize = 5_000;
const MAX_GROWTH: usize = 20;

/// From round [`SETTLED`], the refinement is given up on if the triangles have
/// doubled over the last [`WINDOW`] rounds. By then a surface that conforms has
/// split what it must and grows by under 1.7x in as many; one that crosses
/// itself, which no refinement makes conform, goes on doubling.
const SETTLED: usize = 16;
const WINDOW: usize = 8;

type Edge = (usize, usize);

fn edges([a, b, c]: [usize; 3]) -> [Edge; 3] {
    [(a, b), (b, c), (c, a)].map(|(u, v)| (u.min(v), u.max(v)))
}

/// The triangles on each edge, in edge order.
fn triangles_by_edge(tris: &[[usize; 3]]) -> BTreeMap<Edge, Vec<usize>> {
    let mut sharing: BTreeMap<Edge, Vec<usize>> = BTreeMap::new();
    for (i, &t) in tris.iter().enumerate() {
        for e in edges(t) {
            sharing.entry(e).or_default().push(i);
        }
    }
    sharing
}

/// Whether an edge, given the triangles on it, lies inside a flat facet of one
/// surface rather than on a crease or between two surfaces.
fn in_a_facet(verts: &[[f64; 3]], tris: &[[usize; 3]], labels: &[usize], on: &[usize]) -> bool {
    matches!(*on, [i, j] if labels[i] == labels[j] && coplanar(verts, tris[i], tris[j]))
}

/// The triangles bounding one solid, over just the vertices they use, and
/// their labels.
struct Local {
    used: Vec<usize>,
    verts: Vec<[f64; 3]>,
    tris: Vec<[usize; 3]>,
    labels: Vec<usize>,
}

impl Local {
    fn new(verts: &[[f64; 3]], tris: &[[usize; 3]], labels: &[usize], own: &[usize]) -> Self {
        let (used, local) = super::solids::localise(tris, own);
        Self {
            verts: used.iter().map(|&v| verts[v]).collect(),
            tris: local,
            labels: own.iter().map(|&t| labels[t]).collect(),
            used,
        }
    }

    fn edges_to_split(&self) -> Vec<Edge> {
        edges_to_split(&self.verts, &self.tris, &self.labels)
            .into_iter()
            .map(|(a, b)| (self.used[a], self.used[b]))
            .collect()
    }
}

/// `triangles` refined so that, for each of `solids` (the triangles bounding
/// it), the Delaunay mesh of its own vertices has every one of its triangles
/// as a face. Solids that share triangles share their refinement. The input
/// vertices keep their indices, and `labels` gives each triangle's surface.
/// Returns `(vertices, triangles, parent)`, or `None` if that takes too many
/// triangles, as where a surface crosses itself.
pub(super) fn conforming_surface(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    labels: &[usize],
    solids: &[&[usize]],
) -> Option<(Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<usize>)> {
    let no_limit = vec![f64::INFINITY; triangles.len()];
    let mut verts = vertices.to_vec();
    let mut tris = triangles.to_vec();
    let mut parent: Vec<usize> = (0..tris.len()).collect();
    // Which solids each input triangle bounds, and the count of those that
    // bound one, which the limits are for.
    let mut bounds: Vec<Vec<usize>> = vec![Vec::new(); triangles.len()];
    for (s, own) in solids.iter().enumerate() {
        for &t in *own {
            bounds[t].push(s);
        }
    }
    let bounding = |parent: &[usize]| parent.iter().filter(|&&p| !bounds[p].is_empty()).count();
    let started = bounding(&parent);
    let mut locals: Vec<Local> = solids
        .iter()
        .map(|own| Local::new(vertices, triangles, labels, own))
        .collect();
    let mut sharp = vec![false; vertices.len()];
    for l in &locals {
        for (v, s) in sharp_corners(&l.verts, &l.tris, &l.labels)
            .into_iter()
            .enumerate()
        {
            sharp[l.used[v]] |= s;
        }
    }
    let mut to_check: Vec<bool> = vec![true; solids.len()];
    let mut sizes = Vec::new();
    for round in 0..MAX_ROUNDS {
        let mut split: Vec<Edge> = locals
            .par_iter()
            .zip(&to_check)
            .filter(|(_, check)| **check)
            .flat_map_iter(|(l, _)| l.edges_to_split())
            .collect();
        split.sort_unstable();
        split.dedup();
        if split.is_empty() {
            crate::progress!(
                "    [vol] surface conforms after {round} rounds of splitting: {started} -> {} triangles",
                bounding(&parent)
            );
            return Some((verts, tris, parent));
        }
        let mut midpoint: HashMap<Edge, usize> = HashMap::default();
        for (a, b) in split {
            midpoint.insert((a, b), verts.len());
            verts.push(split_at(&verts, &sharp, a, b));
        }
        let mut pieces = Vec::with_capacity(tris.len() + 2 * midpoint.len());
        let mut pieces_parent = Vec::with_capacity(pieces.capacity());
        for (t, &p) in tris.iter().zip(&parent) {
            let n = bisect_triangle(t, |e| midpoint.get(&e).copied(), &verts, &mut pieces);
            pieces_parent.extend(std::iter::repeat_n(p, n));
        }
        (tris, parent) = (pieces, pieces_parent);
        sizes.push(bounding(&parent));
        if sizes[round] > FREE_TRIANGLES + MAX_GROWTH * started
            || round >= SETTLED && sizes[round] > 2 * sizes[round - WINDOW]
        {
            break;
        }
        delaunay_flip_coplanar(&verts, &mut tris, &mut parent, labels, triangles, &no_limit);
        let mut own: Vec<Vec<usize>> = vec![Vec::new(); solids.len()];
        for (t, &p) in parent.iter().enumerate() {
            for &s in &bounds[p] {
                own[s].push(t);
            }
        }
        let now: Vec<usize> = parent.iter().map(|&p| labels[p]).collect();
        for ((l, own), check) in locals.iter_mut().zip(&own).zip(&mut to_check) {
            let new = Local::new(&verts, &tris, &now, own);
            // A solid no split touched conforms if it did.
            *check = new.used != l.used || new.tris != l.tris;
            *l = new;
        }
    }
    crate::progress!(
        "    [vol] surface does not conform by splitting: {started} -> {} triangles",
        bounding(&parent)
    );
    None
}

/// Which vertices have two creases meeting at less than a right angle.
fn sharp_corners(verts: &[[f64; 3]], tris: &[[usize; 3]], labels: &[usize]) -> Vec<bool> {
    let mut creases = vec![Vec::new(); verts.len()];
    for ((a, b), on) in triangles_by_edge(tris) {
        if !in_a_facet(verts, tris, labels, &on) {
            creases[a].push(b);
            creases[b].push(a);
        }
    }
    let direction = |a: usize, b: usize| {
        let length = predicates3d::dist_sq_3d(verts[a], verts[b]).sqrt();
        [0, 1, 2].map(|k| (verts[b][k] - verts[a][k]) / length)
    };
    creases
        .iter()
        .enumerate()
        .map(|(v, ends)| {
            let d: Vec<[f64; 3]> = ends.iter().map(|&e| direction(v, e)).collect();
            d.iter().enumerate().any(|(i, p)| {
                // Over, by more than round-off, the cosine of a right angle.
                d[..i]
                    .iter()
                    .any(|q| p[0] * q[0] + p[1] * q[1] + p[2] * q[2] > 1e-6)
            })
        })
        .collect()
}

/// Where to split edge `a`-`b`: near its middle, unless it starts from one of
/// the surface's [`sharp_corners`]. Then it is at a power of two from there,
/// the one nearest halfway in ratio, so the pieces around that corner end on
/// shared spheres. Split near their middles, edges at a sharp angle encroach
/// on one another in turn, down to pieces so short that the tets between them
/// have no volume. At right angles the shared spheres would only do harm: the
/// squares they make can be cut either way, and splitting them makes more.
fn split_at(verts: &[[f64; 3]], sharp: &[bool], a: usize, b: usize) -> [f64; 3] {
    let at = |v: usize| sharp.get(v) == Some(&true);
    let (from, to) = match (at(a), at(b)) {
        (true, false) => (verts[a], verts[b]),
        (false, true) => (verts[b], verts[a]),
        _ => return split_point(verts[a], verts[b]),
    };
    let length = predicates3d::dist_sq_3d(from, to).sqrt();
    let t = (0.5 * length).log2().round().exp2() / length;
    [0, 1, 2].map(|k| from[k] + (to[k] - from[k]) * t)
}

/// The edges to split next: the creases missing from the Delaunay mesh of
/// `verts`, or else the longest edge of each missing triangle. None if the
/// mesh has every triangle.
///
/// The longest edge, even where one inside the facet is what is missing:
/// splitting that one instead makes slivers beside the longest, whose own
/// inner edges go missing in turn.
fn edges_to_split(verts: &[[f64; 3]], tris: &[[usize; 3]], labels: &[usize]) -> Vec<Edge> {
    let mut dt = Delaunay3D::new(verts);
    dt.build_vert_tets();
    let creases: Vec<Edge> = triangles_by_edge(tris)
        .into_iter()
        .filter(|((a, b), on)| {
            !edge_exists_in_tets(&dt, *a, *b) && !in_a_facet(verts, tris, labels, on)
        })
        .map(|(e, _)| e)
        .collect();
    if !creases.is_empty() {
        return creases;
    }
    let length = |&(a, b): &Edge| predicates3d::dist_sq_3d(verts[a], verts[b]);
    let mut longest: Vec<Edge> = tris
        .iter()
        .filter(|t| !face_exists_in_tets(&dt, t[0], t[1], t[2]))
        .filter_map(|&t| {
            edges(t)
                .into_iter()
                .max_by(|e, f| length(e).total_cmp(&length(f)))
        })
        .collect();
    longest.sort_unstable();
    longest.dedup();
    longest
}

/// Whether two triangles sharing an edge lie in one plane, to round-off.
fn coplanar(verts: &[[f64; 3]], s: [usize; 3], t: [usize; 3]) -> bool {
    let Some(&d) = t.iter().find(|v| !s.contains(v)) else {
        return true;
    };
    let [a, b, c] = s.map(|v| verts[v]);
    let n = predicates3d::cross(a, b, c);
    let area2 = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let reach = predicates3d::dist_sq_3d(a, verts[d]).sqrt();
    predicates3d::orient_3d(a, b, c, verts[d]).abs() <= 1e-10 * area2 * reach
}

/// Those of `interior` that can join the Delaunay mesh of a conforming surface
/// (see [`conforming_surface`]) and leave every triangle a face of it. With
/// them, the tets inside the surface fill it exactly, with nothing to recover.
///
/// A triangle stays a face as long as a sphere through one of its tets in the
/// surface's own mesh holds no point, so where one is lost, the points in the
/// smaller of its two spheres go. The rest of the lattice stays.
pub(super) fn compatible_interior(
    verts: &[[f64; 3]],
    tris: &[[usize; 3]],
    mut interior: Vec<[f64; 3]>,
) -> Vec<[f64; 3]> {
    if interior.is_empty() {
        return interior;
    }
    let sorted = |mut f: [usize; 3]| {
        f.sort_unstable();
        f
    };
    let mut sphere: HashMap<[usize; 3], ([f64; 3], f64)> = tris
        .iter()
        .map(|&t| (sorted(t), ([0.0; 3], f64::INFINITY)))
        .collect();
    for t in Delaunay3D::new(verts).extract_tets() {
        let Some((centre, r2)) = circumsphere(corners(verts, &t)) else {
            continue;
        };
        for skip in 0..4 {
            let face = sorted([1, 2, 3].map(|k| t[(skip + k) % 4]));
            if let Some(s) = sphere.get_mut(&face)
                && r2 < s.1
            {
                *s = (centre, r2);
            }
        }
    }
    let n_lattice = interior.len();
    while !interior.is_empty() {
        let mut points = verts.to_vec();
        points.extend_from_slice(&interior);
        let mut dt = Delaunay3D::new(&points);
        dt.build_vert_tets();
        let lost: Vec<([f64; 3], f64)> = tris
            .iter()
            .filter(|t| !face_exists_in_tets(&dt, t[0], t[1], t[2]))
            .map(|&t| sphere[&sorted(t)])
            .collect();
        if lost.is_empty() {
            break;
        }
        let kept: Vec<[f64; 3]> = interior
            .par_iter()
            .filter(|&&p| {
                !lost
                    .iter()
                    .any(|&(c, r2)| predicates3d::dist_sq_3d(c, p) <= r2 * (1.0 + 1e-9))
            })
            .copied()
            .collect();
        // Points no sphere holds cannot be why a triangle is lost: a tie was
        // cut differently, which flips can recover.
        if kept.len() == interior.len() {
            break;
        }
        interior = kept;
    }
    crate::progress!(
        "    [vol] interior points that leave the surface whole: {} of {n_lattice}",
        interior.len()
    );
    interior
}

/// Centre and squared radius of the sphere through a tet's corners, or `None`
/// for a flat one.
fn circumsphere([a, b, c, d]: [[f64; 3]; 4]) -> Option<([f64; 3], f64)> {
    let origin = [0.0; 3];
    let rel = |p: [f64; 3]| [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let (u, v, w) = (rel(b), rel(c), rel(d));
    let (vw, wu, uv) = (
        predicates3d::cross(origin, v, w),
        predicates3d::cross(origin, w, u),
        predicates3d::cross(origin, u, v),
    );
    let det = 2.0 * (u[0] * vw[0] + u[1] * vw[1] + u[2] * vw[2]);
    let norm2 = |p: [f64; 3]| predicates3d::dist_sq_3d(origin, p);
    let (uu, vv, ww) = (norm2(u), norm2(v), norm2(w));
    let x = [0, 1, 2].map(|k| (uu * vw[k] + vv * wu[k] + ww * uv[k]) / det);
    let r2 = norm2(x);
    r2.is_finite()
        .then(|| ([a[0] + x[0], a[1] + x[1], a[2] + x[2]], r2))
}

#[cfg(test)]
mod tests {
    use super::super::common::{cube, tube};
    use super::*;
    use crate::utils::surface_enclosed_volume;

    /// One solid bounded by the whole surface.
    fn conforming_solid(
        v: &[[f64; 3]],
        t: &[[usize; 3]],
    ) -> Option<(Vec<[f64; 3]>, Vec<[usize; 3]>)> {
        let all: Vec<usize> = (0..t.len()).collect();
        conforming_surface(v, t, &vec![0; t.len()], &[&all]).map(|(v, t, _)| (v, t))
    }

    fn assert_conforms(verts: &[[f64; 3]], tris: &[[usize; 3]]) {
        let mut dt = Delaunay3D::new(verts);
        dt.build_vert_tets();
        assert!(tris
            .iter()
            .all(|t| face_exists_in_tets(&dt, t[0], t[1], t[2])));
    }

    /// A pipe 200 times as long as its wall is thick: the Delaunay mesh of its
    /// vertices has few of its triangles until it is refined.
    #[test]
    fn a_thin_pipe_is_refined_until_it_conforms() {
        let (v, t) = tube(0.9, 1.0, 20.0, 12);
        assert!(!edges_to_split(&v, &t, &vec![0; t.len()]).is_empty());
        let (verts, tris) = conforming_solid(&v, &t).expect("conforms");
        assert_eq!(verts[..v.len()], v[..]);
        assert_conforms(&verts, &tris);
        let (before, after) = (
            surface_enclosed_volume(&v, &t),
            surface_enclosed_volume(&verts, &tris),
        );
        assert!((before - after).abs() < 1e-12 * before, "{before} {after}");
    }

    /// Two cubes that cross never conform, which is found out early.
    #[test]
    fn a_surface_that_crosses_itself_is_given_up_on() {
        let (mut v, mut t) = cube(1.0);
        let n = v.len();
        v.extend(
            cube(1.0)
                .0
                .iter()
                .map(|p| [p[0] + 0.37, p[1] + 0.21, p[2] + 0.13]),
        );
        t.extend(cube(1.0).1.iter().map(|t| t.map(|i| i + n)));
        assert!(conforming_solid(&v, &t).is_none());
    }

    /// The interior points kept leave a conforming surface conforming, where
    /// some of the lattice would not.
    #[test]
    fn interior_points_that_break_the_surface_are_dropped() {
        let (v, t) = tube(1.0, 3.0, 4.0, 12);
        let (v, t) = conforming_solid(&v, &t).expect("conforms");
        let lattice = super::super::bcc::generate_bcc_interior_points(&v, &t, 0.5, 0.1);
        let n = lattice.len();
        let kept = compatible_interior(&v, &t, lattice);
        assert!((n / 2..n).contains(&kept.len()), "{} of {n}", kept.len());
        let points: Vec<[f64; 3]> = v.iter().chain(&kept).copied().collect();
        assert_conforms(&points, &t);
    }

    /// Edges from a corner sharper than a right angle are split at the same
    /// distances from it; those at a cube's right angles near the middle.
    #[test]
    fn sharp_corners_are_split_on_shared_spheres() {
        let (v, t) = cube(2.0);
        assert!(!sharp_corners(&v, &t, &[0; 12]).contains(&true));

        // A tet whose faces meet at (0, 0, 0) at 60 degrees or less.
        let v = [[0.0; 3], [3.0, 0.0, 0.0], [2.0, 1.5, 0.0], [2.0, 0.5, 1.5]];
        let t = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let mut sharp = sharp_corners(&v, &t, &[0; 4]);
        assert!(sharp[0]);
        sharp[1..].fill(false);
        for far in 1..4 {
            let p = split_at(&v, &sharp, far, 0);
            let d = predicates3d::dist_sq_3d(v[0], p).sqrt();
            assert!((d.log2() - d.log2().round()).abs() < 1e-12, "{d}");
        }
    }
}
