//! The fallback fill: tets clipped to the boundary, for the solids whose
//! boundary the conforming carve cannot recover.
//!
//! Keeping or dropping whole tets by their centroid is exact for all but those
//! the boundary passes through (0.6% to 18.9% of them over ten zoo solids), and
//! wrong by up to their volume: BlanketModule's solid 1 would be short of 5.4%
//! of itself. So those are cut by the boundary's own planes (see [`super::clip`]
//! for why that is enough) and the cells inside kept. The smallest tets get
//! smaller for it, which is a risk to robustness where the missing volume is an
//! error in the physics.
//!
//! It must not run BEFORE the carve. It makes the fill exact, so the carve would
//! never be tried, and the clipped mesh is off on element SIZE where the carved
//! one is not: "mean edge 0.564 vs target 1.5" on five zoo solids.

use rayon::prelude::*;

use super::dethash::HashMap;
use super::{centroid, clip, corners, predicates3d, Boundary, Triangle, PARALLEL_MIN_TETS};

/// What becomes of one tet.
enum Outcome {
    Keep,
    Drop,
    /// Tets indexing the vertices here, so that deciding shares nothing.
    Clip(Vec<[f64; 3]>, Vec<[usize; 4]>),
}

/// The tets that fill `boundary`: those of `raw` inside it, and the inside part
/// of those it passes through. The crossing points are appended to `points`,
/// and lie on the boundary.
pub(super) fn clip_to_boundary(
    boundary: &Boundary,
    raw: &[[usize; 4]],
    points: &mut Vec<[f64; 3]>,
) -> Vec<[usize; 4]> {
    let start = std::time::Instant::now();
    let grid = BoundaryTriGrid::new(&boundary.triangles);
    let outcomes: Vec<Outcome> = raw
        .par_iter()
        .with_min_len(PARALLEL_MIN_TETS)
        .map(|t| decide(boundary, &grid, points, t))
        .collect();

    // Points are shared by exact bit pattern. Adjacent tets compute a crossing
    // point from the same edge and plane, so it is bit-identical, and sharing
    // it is what keeps the mesh conformal: cracked, `mesh_improve` would take
    // every clipped face for a boundary face.
    let bits = |p: &[f64; 3]| p.map(f64::to_bits);
    let mut index_of: HashMap<[u64; 3], usize> =
        HashMap::with_capacity_and_hasher(points.len(), Default::default());
    for (i, p) in points.iter().enumerate() {
        index_of.entry(bits(p)).or_insert(i);
    }
    let n_before = points.len();
    let (mut kept, mut clipped) = (0usize, 0usize);
    let mut tets = Vec::with_capacity(raw.len());
    for (t, outcome) in raw.iter().zip(outcomes) {
        match outcome {
            Outcome::Keep => {
                kept += 1;
                tets.push(*t);
            }
            Outcome::Drop => {}
            Outcome::Clip(verts, cells) => {
                clipped += 1;
                let global: Vec<usize> = verts
                    .iter()
                    .map(|p| {
                        *index_of.entry(bits(p)).or_insert_with(|| {
                            points.push(*p);
                            points.len() - 1
                        })
                    })
                    .collect();
                tets.extend(cells.iter().map(|c| c.map(|v| global[v])));
            }
        }
    }
    crate::progress!(
        "    [vol] clip filter: {} raw = {kept} kept + {} dropped + {clipped} clipped -> {} tets \
         ({} verts added) in {:.1}s",
        raw.len(),
        raw.len() - kept - clipped,
        tets.len(),
        points.len() - n_before,
        start.elapsed().as_secs_f64()
    );
    tets
}

fn decide(
    boundary: &Boundary,
    grid: &BoundaryTriGrid,
    points: &[[f64; 3]],
    t: &[usize; 4],
) -> Outcome {
    let tet = corners(points, t);
    let cutting = grid.overlapping(&boundary.triangles, &tet);
    if cutting.is_empty() {
        return if boundary.contains(centroid(points, t)) {
            Outcome::Keep
        } else {
            Outcome::Drop
        };
    }
    let mut cells = vec![clip::ConvexCell::from_tet(&tet)];
    for plane in distinct_planes(cutting.iter().map(|&i| boundary.triangles[i as usize])) {
        cells = cells
            .iter()
            .flat_map(|c| clip::split_conserving(c, &plane, 1e-9).0)
            .collect();
    }
    let (mut verts, mut tets) = (Vec::new(), Vec::new());
    for c in &cells {
        if boundary.contains(c.centroid()) {
            let offset = verts.len();
            verts.extend_from_slice(&c.verts);
            c.tetrahedralise(offset, &mut tets);
        }
    }
    if tets.is_empty() {
        // Nothing of this tet is inside, whatever its own centroid says.
        return Outcome::Drop;
    }
    Outcome::Clip(verts, tets)
}

/// One triangle for each plane that `triangles` lie in, the first, skipping
/// those with no area and so no plane.
fn distinct_planes(triangles: impl Iterator<Item = Triangle>) -> Vec<[[f64; 3]; 3]> {
    let mut planes: Vec<[[f64; 3]; 3]> = Vec::new();
    for (a, b, c) in triangles {
        let on = |p: &[[f64; 3]; 3]| {
            [a, b, c]
                .iter()
                .all(|&v| predicates3d::orient_3d(p[0], p[1], p[2], v) == 0.0)
        };
        if predicates3d::cross(a, b, c) != [0.0; 3] && !planes.iter().any(on) {
            planes.push([a, b, c]);
        }
    }
    planes
}

/// Uniform grid over boundary-triangle AABBs, so asking "which boundary
/// triangles could touch this tet?" costs O(cells spanned) instead of
/// O(#boundary triangles). Shared by the clip filter and the exactness
/// count.
struct BoundaryTriGrid {
    origin: [f64; 3],
    cell: f64,
    cells: HashMap<[i64; 3], Vec<u32>>,
}

impl BoundaryTriGrid {
    fn new(tri_data: &[Triangle]) -> Self {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for (a, b, c) in tri_data {
            for p in [a, b, c] {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let diag =
            ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
        let cell = (diag / 64.0).max(1e-12);
        let mut me = BoundaryTriGrid {
            origin: lo,
            cell,
            cells: HashMap::default(),
        };
        for (ti, (a, b, c)) in tri_data.iter().enumerate() {
            let tlo = [
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[2].min(b[2]).min(c[2]),
            ];
            let thi = [
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
                a[2].max(b[2]).max(c[2]),
            ];
            let (l, h) = (me.cell_of(&tlo), me.cell_of(&thi));
            for x in l[0]..=h[0] {
                for y in l[1]..=h[1] {
                    for z in l[2]..=h[2] {
                        me.cells.entry([x, y, z]).or_default().push(ti as u32);
                    }
                }
            }
        }
        me
    }

    fn cell_of(&self, p: &[f64; 3]) -> [i64; 3] {
        [
            ((p[0] - self.origin[0]) / self.cell).floor() as i64,
            ((p[1] - self.origin[1]) / self.cell).floor() as i64,
            ((p[2] - self.origin[2]) / self.cell).floor() as i64,
        ]
    }

    /// Boundary triangles in the cells this tet's box spans, in order.
    fn near(&self, tp: &[[f64; 3]; 4]) -> Vec<u32> {
        let lo = [
            tp.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
            tp.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
            tp.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min),
        ];
        let hi = [
            tp.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max),
            tp.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max),
            tp.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max),
        ];
        let (l, h) = (self.cell_of(&lo), self.cell_of(&hi));
        let mut cand: Vec<u32> = Vec::new();
        for x in l[0]..=h[0] {
            for y in l[1]..=h[1] {
                for z in l[2]..=h[2] {
                    if let Some(v) = self.cells.get(&[x, y, z]) {
                        cand.extend_from_slice(v);
                    }
                }
            }
        }
        cand.sort_unstable();
        cand.dedup();
        cand
    }

    /// Boundary triangles whose interior overlaps this tet's interior. Contact
    /// does not count - see `predicates3d::tri_tet_interiors_overlap`. The clip
    /// needs the list, for the planes it must cut by.
    fn overlapping(&self, tri_data: &[Triangle], tp: &[[f64; 3]; 4]) -> Vec<u32> {
        let mut cand = self.near(tp);
        cand.retain(|&ti| overlaps(tri_data, ti, tp));
        cand
    }

    /// Does the boundary pass through this tet's INTERIOR?
    fn cuts(&self, tri_data: &[Triangle], tp: &[[f64; 3]; 4]) -> bool {
        self.near(tp).iter().any(|&ti| overlaps(tri_data, ti, tp))
    }
}

fn overlaps(tri_data: &[Triangle], ti: u32, tp: &[[f64; 3]; 4]) -> bool {
    let (a, b, c) = tri_data[ti as usize];
    predicates3d::tri_tet_interiors_overlap(&[a, b, c], tp)
}

/// Tets of `tets` whose interior the boundary passes through - an EXACT
/// predictor of an inexact fill. Such a tet is kept or dropped
/// wholesale by the inside/outside filter, so its volume is counted entirely or
/// not at all; zero of them means the mesh partitions exactly the region the
/// boundary encloses.
pub(super) fn count_tets_cut_by_boundary(
    points: &[[f64; 3]],
    tets: &[[usize; 4]],
    tri_data: &[Triangle],
) -> usize {
    if tri_data.is_empty() || tets.is_empty() {
        return 0;
    }
    let grid = BoundaryTriGrid::new(tri_data);
    tets.par_iter()
        .with_min_len(PARALLEL_MIN_TETS)
        .filter(|t| grid.cuts(tri_data, &corners(points, t)))
        .count()
}

#[cfg(test)]
mod tests {
    use super::super::{boundary_enclosed_volume, common, total_volume, VolumeInputRef};
    use super::*;

    /// One tet around the solid: no whole tet can fill it, the clip
    /// does exactly, and what it adds is on the boundary.
    #[test]
    fn a_tet_around_the_solid_is_clipped_to_it() {
        let (vertices, triangles) = common::cube(2.0);
        let boundary = Boundary::new(&VolumeInputRef {
            boundary_vertices: &vertices,
            boundary_triangles: &triangles,
            target_edge_length: 1.0,
        });
        // Just large enough to hold the cube, whichever corner it starts at.
        let low = [0, 1, 2].map(|k| vertices.iter().map(|v| v[k]).fold(f64::INFINITY, f64::min));
        let mut points = [[0.0; 3], [7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]
            .map(|d| [0, 1, 2].map(|k| low[k] - 0.1 + d[k]))
            .to_vec();
        let tets = clip_to_boundary(&boundary, &[[0, 1, 2, 3]], &mut points);
        let (filled, enclosed) = (
            total_volume(&points, &tets),
            boundary_enclosed_volume(&vertices, &triangles),
        );
        assert!(
            (filled - enclosed).abs() < 1e-9 * enclosed,
            "{filled} of {enclosed}"
        );
        assert_eq!(
            count_tets_cut_by_boundary(&points, &tets, &boundary.triangles),
            0
        );
        for p in &points[4..] {
            assert!(
                boundary.bvh.any_within(p, 1e-9),
                "{p:?} is off the boundary"
            );
        }
    }

    /// A tet the boundary does not pass through is kept whole or dropped.
    #[test]
    fn uncut_tets_are_kept_or_dropped_whole() {
        let (vertices, triangles) = common::cube(2.0);
        let boundary = Boundary::new(&VolumeInputRef {
            boundary_vertices: &vertices,
            boundary_triangles: &triangles,
            target_edge_length: 1.0,
        });
        let middle = [0, 1, 2].map(|k| vertices.iter().map(|v| v[k]).sum::<f64>() / 8.0);
        let tet_at = |x: f64| {
            [[0.0; 3], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]]
                .map(|d| [middle[0] + x + d[0], middle[1] + d[1], middle[2] + d[2]])
        };
        let mut points = [tet_at(0.0), tet_at(50.0)].concat();
        let tets = clip_to_boundary(&boundary, &[[0, 1, 2, 3], [4, 5, 6, 7]], &mut points);
        assert_eq!(tets, [[0, 1, 2, 3]]);
        assert_eq!(points.len(), 8);
    }

    #[test]
    fn planes_are_distinct_and_need_an_area() {
        let o = [0.0; 3];
        let (x, y, z) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        let sliver = (o, x, [2.0, 0.0, 0.0]);
        let floor = (o, x, y);
        let same_floor = (x, [1.0, 1.0, 0.0], y);
        let wall = (o, x, z);
        let planes = distinct_planes([sliver, floor, same_floor, wall].into_iter());
        assert_eq!(planes, [[o, x, y], [o, x, z]]);
    }
}
