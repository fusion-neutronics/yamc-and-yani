//! Exact volumes of CSG regions, where they can be proven.
//!
//! The region's indicator function is expanded into a signed sum of
//! intersections of "positive" literals: the inside of a plane halfspace,
//! sphere, cylinder, torus or cone (`1_{~A} = 1 - 1_A`,
//! `1_{A|B} = 1 - 1_{~A} 1_{~B}`, `1_{A&B} = 1_A 1_B`; a plane's two
//! sides are literals of their own). Each intersection
//! is then solved by finding one bounded body among its literals (a sphere,
//! a torus, a cylinder or cone closed by planes perpendicular to its axis,
//! or the polyhedron of all its planes) that every other literal provably
//! contains, or that one of them provably misses. Anything that cannot be
//! proven gives `None`, and the caller samples instead: a volume is never
//! guessed.

use super::{HalfspaceType, Region, RegionExpr};
use crate::surface::{ConeSheet, Surface, SurfaceKind};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::sync::Arc;

type V3 = [f64; 3];

/// Most intersection terms the expansion may hold before the region is left
/// to sampling (a complement of a union of `k` cells makes `2^k`).
const MAX_TERMS: usize = 256;
/// Relative tolerance of the geometric proofs. A containment or miss proven
/// to this tolerance changes a volume by about this fraction of it.
const REL_TOL: f64 = 1e-9;
/// How close to 1 `|cos|` must be for two directions to count as parallel.
const PARALLEL: f64 = 1e-12;

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn axpy(p: V3, s: f64, a: V3) -> V3 {
    [p[0] + s * a[0], p[1] + s * a[1], p[2] + s * a[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V3) -> Option<V3> {
    let n = norm(a);
    (n > 0.0 && n.is_finite()).then(|| [a[0] / n, a[1] / n, a[2] / n])
}
/// Distance of `x` from the line through `o` along unit `u`.
fn from_line(x: V3, o: V3, u: V3) -> f64 {
    let d = sub(x, o);
    norm(axpy(d, -dot(d, u), u))
}
/// `a <= b` to the proofs' tolerance, scaled by the lengths compared.
fn le(a: f64, b: f64, scale: f64) -> bool {
    a <= b + REL_TOL * scale
}

/// The inside of one surface: the convex sets (and the torus and two-nappe
/// cone) the expansion multiplies.
#[derive(Debug, Clone, Copy)]
enum Solid {
    /// `n . x < d`, `n` a unit vector.
    Plane {
        n: V3,
        d: f64,
    },
    Sphere {
        c: V3,
        r: f64,
    },
    /// Infinite cylinder about the line through `o` along unit `a`.
    Cylinder {
        o: V3,
        a: V3,
        r: f64,
    },
    /// Torus about unit axis `a` through `c`: major radius `big`, semi-axes
    /// `b` along the axis and `cr` across it.
    Torus {
        c: V3,
        a: V3,
        big: f64,
        b: f64,
        cr: f64,
    },
    Cone {
        apex: V3,
        a: V3,
        t2: f64,
        sheet: ConeSheet,
    },
}

impl Solid {
    /// The inside (below) of `surface`, flipped for a plane seen from above;
    /// `None` for a kind without a closed form.
    fn of(surface: &Surface, below: bool) -> Option<Self> {
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        let solid = match surface.kind {
            SurfaceKind::Plane { a, b, c, d } => {
                let s = norm([a, b, c]);
                let sign = if below { 1.0 } else { -1.0 };
                let n = [sign * a / s, sign * b / s, sign * c / s];
                Solid::Plane { n, d: sign * d / s }
            }
            SurfaceKind::Sphere { x0, y0, z0, radius } => Solid::Sphere {
                c: [x0, y0, z0],
                r: radius,
            },
            SurfaceKind::Cylinder {
                axis,
                origin,
                radius,
            } => Solid::Cylinder {
                o: origin,
                a: unit(axis)?,
                r: radius,
            },
            SurfaceKind::XTorus {
                x0,
                y0,
                z0,
                a,
                b,
                c,
            } => Self::torus([x0, y0, z0], [1.0, 0.0, 0.0], a, b, c),
            SurfaceKind::YTorus {
                x0,
                y0,
                z0,
                a,
                b,
                c,
            } => Self::torus([x0, y0, z0], [0.0, 1.0, 0.0], a, b, c),
            SurfaceKind::ZTorus {
                x0,
                y0,
                z0,
                a,
                b,
                c,
            } => Self::torus([x0, y0, z0], [0.0, 0.0, 1.0], a, b, c),
            SurfaceKind::Cone {
                apex,
                axis,
                tan2_theta,
                sheet,
            } => Solid::Cone {
                apex,
                a: unit(axis)?,
                t2: tan2_theta,
                sheet,
            },
            SurfaceKind::Quadric { .. }
            | SurfaceKind::Flux { .. }
            | SurfaceKind::Implicit { .. } => return None,
        };
        let ok = match solid {
            Solid::Plane { n, d } => finite(&n) && d.is_finite(),
            Solid::Sphere { c, r } => finite(&c) && r > 0.0 && r.is_finite(),
            Solid::Cylinder { o, r, .. } => finite(&o) && r > 0.0 && r.is_finite(),
            // A torus whose tube reaches the axis is not a body of
            // revolution of its cross section (Pappus does not apply).
            Solid::Torus { c, big, b, cr, .. } => {
                finite(&c) && finite(&[big, b, cr]) && b > 0.0 && cr > 0.0 && big >= cr
            }
            Solid::Cone { apex, t2, .. } => finite(&apex) && t2 > 0.0 && t2.is_finite(),
        };
        ok.then_some(solid)
    }

    fn torus(c: V3, a: V3, big: f64, b: f64, cr: f64) -> Self {
        Solid::Torus { c, a, big, b, cr }
    }

    /// Whether the inside of a closed surface is the literal (a plane's
    /// either side is a literal of its own).
    fn is_plane(&self) -> bool {
        matches!(self, Solid::Plane { .. })
    }
}

/// A bounded body proven to contain one intersection term, with its exact
/// volume and the geometric queries the proofs need.
#[derive(Debug, Clone)]
enum Body {
    Sphere {
        c: V3,
        r: f64,
    },
    Torus {
        c: V3,
        a: V3,
        big: f64,
        b: f64,
        cr: f64,
    },
    /// The part of a cylinder (`t2 == 0`, radius `r0`) or cone (`apex`,
    /// radius `sqrt(t2) |s|`) between `s = lo` and `s = hi` along `a`.
    Axial {
        o: V3,
        a: V3,
        r0: f64,
        t2: f64,
        lo: f64,
        hi: f64,
    },
    Poly {
        verts: Vec<V3>,
        volume: f64,
    },
}

impl Body {
    fn volume(&self) -> f64 {
        match self {
            Body::Sphere { r, .. } => 4.0 / 3.0 * PI * r.powi(3),
            Body::Torus { big, b, cr, .. } => 2.0 * PI * PI * big * b * cr,
            Body::Axial { r0, t2, lo, hi, .. } => {
                if *t2 == 0.0 {
                    PI * r0 * r0 * (hi - lo)
                } else {
                    PI * t2 * (hi.powi(3) - lo.powi(3)) / 3.0
                }
            }
            Body::Poly { volume, .. } => *volume,
        }
    }

    /// The two end circles of an axial body: (centre, radius).
    fn rims(&self) -> Option<[(V3, f64); 2]> {
        match self {
            Body::Axial {
                o,
                a,
                r0,
                t2,
                lo,
                hi,
            } => {
                let r = |s: f64| if *t2 == 0.0 { *r0 } else { t2.sqrt() * s.abs() };
                Some([(axpy(*o, *lo, *a), r(*lo)), (axpy(*o, *hi, *a), r(*hi))])
            }
            _ => None,
        }
    }

    /// Largest `n . x` over the body, `n` a unit vector.
    fn support(&self, n: V3) -> f64 {
        match self {
            Body::Sphere { c, r } => dot(n, *c) + r,
            Body::Torus { c, a, big, b, cr } => {
                let na = dot(n, *a);
                let np = (1.0 - na * na).max(0.0).sqrt();
                dot(n, *c) + big * np + (b * b * na * na + cr * cr * np * np).sqrt()
            }
            Body::Axial { a, .. } => {
                let np = (1.0 - dot(n, *a).powi(2)).max(0.0).sqrt();
                self.rims()
                    .unwrap()
                    .iter()
                    .map(|(p, r)| dot(n, *p) + r * np)
                    .fold(f64::NEG_INFINITY, f64::max)
            }
            Body::Poly { verts, .. } => verts
                .iter()
                .map(|v| dot(n, *v))
                .fold(f64::NEG_INFINITY, f64::max),
        }
    }

    /// An upper bound on the distance from `q` to the body's points
    /// (exact but for the torus).
    fn far_from_point(&self, q: V3) -> f64 {
        // Farthest point of the circle (centre p, radius r, normal a) from q.
        let circle = |p: V3, r: f64, a: V3| {
            let d = sub(p, q);
            let dp = norm(axpy(d, -dot(d, a), a));
            (dot(d, d) + r * r + 2.0 * r * dp).sqrt()
        };
        match self {
            Body::Sphere { c, r } => norm(sub(*c, q)) + r,
            Body::Torus { c, a, big, b, cr } => circle(*c, *big, *a) + b.max(*cr),
            Body::Axial { a, .. } => self
                .rims()
                .unwrap()
                .iter()
                .map(|(p, r)| circle(*p, *r, *a))
                .fold(0.0, f64::max),
            Body::Poly { verts, .. } => verts.iter().map(|v| norm(sub(*v, q))).fold(0.0, f64::max),
        }
    }

    /// An upper bound on the distance from the line (`o`, unit `u`) to the
    /// body's points.
    fn far_from_line(&self, o: V3, u: V3) -> f64 {
        match self {
            Body::Sphere { c, r } => from_line(*c, o, u) + r,
            Body::Torus { c, a, big, b, cr } => {
                let off = from_line(*c, o, u);
                if dot(*a, u).abs() >= 1.0 - PARALLEL && off == 0.0 {
                    big + cr
                } else {
                    off + big + b.max(*cr)
                }
            }
            Body::Axial { .. } => self
                .rims()
                .unwrap()
                .iter()
                .map(|(p, r)| from_line(*p, o, u) + r)
                .fold(0.0, f64::max),
            Body::Poly { verts, .. } => verts
                .iter()
                .map(|v| from_line(*v, o, u))
                .fold(0.0, f64::max),
        }
    }

    /// A sphere (centre, radius) holding the body.
    fn bounding_sphere(&self) -> (V3, f64) {
        match self {
            Body::Sphere { c, r } => (*c, *r),
            Body::Torus { c, big, b, cr, .. } => (*c, big + b.max(*cr)),
            Body::Axial { o, a, lo, hi, .. } => {
                let m = axpy(*o, 0.5 * (lo + hi), *a);
                (m, self.far_from_point(m))
            }
            Body::Poly { verts, .. } => {
                let k = verts.len() as f64;
                let m = verts.iter().fold([0.0; 3], |s, v| axpy(s, 1.0 / k, *v));
                (m, self.far_from_point(m))
            }
        }
    }

    /// The body's size, for the tolerance of proofs about it.
    fn scale(&self) -> f64 {
        let (c, r) = self.bounding_sphere();
        r + norm(c)
    }

    /// Whether `solid` provably holds the whole body.
    fn inside(&self, solid: &Solid) -> bool {
        let s = self.scale();
        match *solid {
            Solid::Plane { n, d } => le(self.support(n), d, s + d.abs()),
            Solid::Sphere { c, r } => le(self.far_from_point(c), r, s + r),
            Solid::Cylinder { o, a, r } => le(self.far_from_line(o, a), r, s + r),
            Solid::Torus { c, a, big, b, cr } => match *self {
                // Coaxial tori: the inner tube's cross section must lie in
                // the outer's.
                Body::Torus {
                    c: c2,
                    a: a2,
                    big: big2,
                    b: b2,
                    cr: cr2,
                } if dot(a, a2).abs() >= 1.0 - PARALLEL && le(norm(sub(c, c2)), 0.0, s) => {
                    if le((big - big2).abs(), 0.0, s) {
                        le(b2, b, s) && le(cr2, cr, s)
                    } else {
                        le((big - big2).abs() + b2.max(cr2), b.min(cr), s)
                    }
                }
                _ => false,
            },
            Solid::Cone {
                apex, a, t2, sheet, ..
            } => match *self {
                // A cone section inside a cone with the same apex and axis.
                Body::Axial {
                    o,
                    a: a2,
                    t2: t2b,
                    lo,
                    hi,
                    ..
                } if t2b > 0.0
                    && le(norm(sub(o, apex)), 0.0, s)
                    && dot(a, a2).abs() >= 1.0 - PARALLEL =>
                {
                    let (lo, hi) = if dot(a, a2) > 0.0 {
                        (lo, hi)
                    } else {
                        (-hi, -lo)
                    };
                    let side = match sheet {
                        ConeSheet::Both => true,
                        ConeSheet::Positive => lo >= 0.0,
                        ConeSheet::Negative => hi <= 0.0,
                    };
                    side && t2b <= t2
                }
                _ => false,
            },
        }
    }

    /// Whether `solid` provably misses the body (up to a set of no volume).
    fn misses(&self, solid: &Solid) -> bool {
        let s = self.scale();
        let (m, rb) = self.bounding_sphere();
        match *solid {
            Solid::Plane { n, d } => le(d, -self.support([-n[0], -n[1], -n[2]]), s + d.abs()),
            Solid::Sphere { c, r } => le(r + rb, norm(sub(c, m)), s + r),
            Solid::Cylinder { o, a, r } => le(r + rb, from_line(m, o, a), s + r),
            Solid::Torus { c, big, b, cr, .. } => {
                le(big + b.max(cr) + rb, norm(sub(c, m)), s + big)
            }
            Solid::Cone { .. } => false,
        }
    }
}

/// The intersection of the half-spaces `n . x < d`: `None` if unbounded,
/// otherwise its vertices (empty for an empty or flat polyhedron) and volume.
fn polyhedron(planes: &[(V3, f64)]) -> Option<(Vec<V3>, f64)> {
    // Same plane twice would count its face twice.
    let mut ps: Vec<(V3, f64)> = Vec::new();
    for &(n, d) in planes {
        if !ps.iter().any(|&(m, e)| {
            dot(n, m) >= 1.0 - PARALLEL && (d - e).abs() <= REL_TOL * (1.0 + d.abs())
        }) {
            ps.push((n, d));
        }
    }
    // Bounded iff no direction r has n . r <= 0 for every plane. With
    // normals of full rank the recession cone is pointed, so a ray of it,
    // if any, lies along an edge direction n_i x n_j.
    let det = |a: V3, b: V3, c: V3| dot(a, cross(b, c));
    let full_rank = (0..ps.len()).any(|i| {
        (i + 1..ps.len())
            .any(|j| (j + 1..ps.len()).any(|k| det(ps[i].0, ps[j].0, ps[k].0).abs() > 1e-12))
    });
    if !full_rank {
        return None;
    }
    for i in 0..ps.len() {
        for j in i + 1..ps.len() {
            let Some(r) = unit(cross(ps[i].0, ps[j].0)) else {
                continue;
            };
            for r in [r, [-r[0], -r[1], -r[2]]] {
                if ps.iter().all(|&(n, _)| dot(n, r) <= 1e-12) {
                    return None;
                }
            }
        }
    }
    // Vertices: feasible meeting points of three planes.
    let mut verts: Vec<V3> = Vec::new();
    for i in 0..ps.len() {
        for j in i + 1..ps.len() {
            for k in j + 1..ps.len() {
                let (a, b, c) = (ps[i], ps[j], ps[k]);
                let dt = det(a.0, b.0, c.0);
                if dt.abs() <= 1e-12 {
                    continue;
                }
                // Cramer: x = (d_a (b x c) + d_b (c x a) + d_c (a x b)) / det.
                let x = [cross(b.0, c.0), cross(c.0, a.0), cross(a.0, b.0)]
                    .iter()
                    .zip([a.1, b.1, c.1])
                    .fold([0.0; 3], |s, (v, d)| axpy(s, d / dt, *v));
                let scale = 1.0 + norm(x);
                if ps.iter().all(|&(n, d)| le(dot(n, x), d, scale))
                    && !verts.iter().any(|v| norm(sub(*v, x)) <= REL_TOL * scale)
                {
                    verts.push(x);
                }
            }
        }
    }
    if verts.len() < 4 {
        return Some((Vec::new(), 0.0));
    }
    // Sum of pyramids from an inside point to each face.
    let k = verts.len() as f64;
    let mid = verts.iter().fold([0.0; 3], |s, v| axpy(s, 1.0 / k, *v));
    let scale = 1.0 + verts.iter().map(|v| norm(*v)).fold(0.0, f64::max);
    let mut volume = 0.0;
    for &(n, d) in &ps {
        let face: Vec<V3> = verts
            .iter()
            .copied()
            .filter(|v| (dot(n, *v) - d).abs() <= REL_TOL * scale)
            .collect();
        if face.len() < 3 {
            continue;
        }
        let f = face.len() as f64;
        let fc = face.iter().fold([0.0; 3], |s, v| axpy(s, 1.0 / f, *v));
        // Order the face's vertices by angle about its centre.
        let u = unit(sub(face[0], fc))?;
        let w = cross(n, u);
        let mut ang: Vec<(f64, V3)> = face
            .iter()
            .map(|v| {
                let r = sub(*v, fc);
                (dot(r, w).atan2(dot(r, u)), *v)
            })
            .collect();
        ang.sort_by(|x, y| x.0.total_cmp(&y.0));
        let area: f64 = (0..ang.len())
            .map(|i| {
                dot(
                    n,
                    cross(sub(ang[i].1, fc), sub(ang[(i + 1) % ang.len()].1, fc)),
                )
            })
            .sum::<f64>()
            .abs()
            / 2.0;
        volume += area * (d - dot(n, mid)) / 3.0;
    }
    Some((verts, volume))
}

/// The exact volume of the intersection of `lits`, if it can be proven.
fn intersection_volume(lits: &[Solid]) -> Option<f64> {
    let planes: Vec<(V3, f64)> = lits
        .iter()
        .filter_map(|l| match *l {
            Solid::Plane { n, d } => Some((n, d)),
            _ => None,
        })
        .collect();
    // Candidate bodies, each with the literals it accounts for exactly.
    let mut bodies: Vec<(Body, Vec<usize>)> = Vec::new();
    for (i, lit) in lits.iter().enumerate() {
        match *lit {
            Solid::Sphere { c, r } => bodies.push((Body::Sphere { c, r }, vec![i])),
            Solid::Torus { c, a, big, b, cr } => {
                bodies.push((Body::Torus { c, a, big, b, cr }, vec![i]))
            }
            Solid::Cylinder { o, a, r }
            | Solid::Cone {
                apex: o, a, t2: r, ..
            } => {
                let (r0, t2) = if matches!(lit, Solid::Cylinder { .. }) {
                    (r, 0.0)
                } else {
                    (0.0, r)
                };
                // Planes across the axis bound s = (x - o) . a.
                let (mut lo, mut hi) = match *lit {
                    Solid::Cone {
                        sheet: ConeSheet::Positive,
                        ..
                    } => (0.0, f64::INFINITY),
                    Solid::Cone {
                        sheet: ConeSheet::Negative,
                        ..
                    } => (f64::NEG_INFINITY, 0.0),
                    _ => (f64::NEG_INFINITY, f64::INFINITY),
                };
                let mut used = vec![i];
                for (j, l) in lits.iter().enumerate() {
                    if let Solid::Plane { n, d } = *l {
                        let na = dot(n, a);
                        if na.abs() >= 1.0 - PARALLEL {
                            let s = (d - dot(n, o)) / na;
                            if na > 0.0 {
                                hi = hi.min(s);
                            } else {
                                lo = lo.max(s);
                            }
                            used.push(j);
                        }
                    }
                }
                if lo.is_finite() && hi.is_finite() {
                    if hi <= lo {
                        return Some(0.0);
                    }
                    bodies.push((
                        Body::Axial {
                            o,
                            a,
                            r0,
                            t2,
                            lo,
                            hi,
                        },
                        used,
                    ));
                }
            }
            Solid::Plane { .. } => {}
        }
    }
    if !planes.is_empty()
        && let Some((verts, volume)) = polyhedron(&planes)
    {
        if verts.is_empty() {
            return Some(0.0);
        }
        let used = (0..lits.len()).filter(|&i| lits[i].is_plane()).collect();
        bodies.push((Body::Poly { verts, volume }, used));
    }
    // A body every other literal holds is the intersection; one some other
    // literal misses makes it empty.
    for (body, used) in &bodies {
        let others = || {
            (0..lits.len())
                .filter(|i| !used.contains(i))
                .map(|i| &lits[i])
        };
        if others().any(|l| body.misses(l)) {
            return Some(0.0);
        }
        if others().all(|l| body.inside(l)) {
            return Some(body.volume());
        }
    }
    None
}

/// A signed sum of intersections: literal indices (sorted, distinct) to
/// coefficient. The empty set is the whole space.
type Poly = BTreeMap<Vec<usize>, i64>;

fn add(p: &mut Poly, key: Vec<usize>, c: i64) {
    let v = p.get(&key).unwrap_or(&0) + c;
    if v == 0 {
        p.remove(&key);
    } else {
        p.insert(key, v);
    }
}

fn product(p: &Poly, q: &Poly) -> Option<Poly> {
    let mut out = Poly::new();
    for (a, ca) in p {
        for (b, cb) in q {
            let mut k: Vec<usize> = a.iter().chain(b).copied().collect();
            k.sort_unstable();
            k.dedup();
            add(&mut out, k, ca * cb);
            if out.len() > MAX_TERMS {
                return None;
            }
        }
    }
    Some(out)
}

/// The literals of one region, each surface side met once.
#[derive(Default)]
struct Literals {
    index: HashMap<(usize, bool), usize>,
    solids: Vec<Solid>,
}

impl Literals {
    /// The indicator of `expr`, complemented when `negate`.
    fn expand(&mut self, expr: &RegionExpr, negate: bool) -> Option<Poly> {
        match expr {
            RegionExpr::Halfspace(hs) => {
                let (surface, below) = match hs {
                    HalfspaceType::Below(s) => (s, !negate),
                    HalfspaceType::Above(s) => (s, negate),
                };
                let plane = matches!(surface.kind, SurfaceKind::Plane { .. });
                // A plane's two sides are literals of their own; a closed
                // surface's outside is one minus its inside.
                let key = (Arc::as_ptr(surface) as usize, below || !plane);
                let id = match self.index.get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = self.solids.len();
                        self.solids.push(Solid::of(surface, below || !plane)?);
                        self.index.insert(key, id);
                        id
                    }
                };
                let mut p = Poly::from([(vec![id], 1)]);
                if !(plane || below) {
                    p = Poly::from([(vec![], 1), (vec![id], -1)]);
                }
                Some(p)
            }
            RegionExpr::Complement(inner) => self.expand(inner, !negate),
            // The complement of an intersection or union is one minus it, so
            // that inside a bounded region it is the region minus the body
            // (De Morgan would split it into unbounded pieces).
            _ if negate => {
                let mut p = Poly::from([(vec![], 1)]);
                for (k, c) in self.expand(expr, false)? {
                    add(&mut p, k, -c);
                }
                Some(p)
            }
            RegionExpr::Intersection(a, b) => {
                product(&self.expand(a, false)?, &self.expand(b, false)?)
            }
            // A | B = ~(~A & ~B): a union of a body's flipped sides (the
            // outside of a frustum, say) is then one minus the body.
            RegionExpr::Union(a, b) => {
                let mut p = Poly::from([(vec![], 1)]);
                for (k, c) in product(&self.expand(a, true)?, &self.expand(b, true)?)? {
                    add(&mut p, k, -c);
                }
                Some(p)
            }
        }
    }
}

impl Region {
    /// The region's exact volume (cm³) where it can be proven, `None`
    /// otherwise (or for an unbounded region).
    ///
    /// Proven shapes: the inside of a sphere or torus (`a >= c`); a cylinder
    /// or cone closed by planes perpendicular to its axis; any bounded
    /// polyhedron of planes; and unions, intersections and differences of
    /// these where one body provably holds or misses the others, such as
    /// spherical, cylindrical and toroidal shells, pipes, and a block
    /// minus holes inside it.
    pub fn exact_volume(&self) -> Option<f64> {
        let mut lits = Literals::default();
        let poly = lits.expand(&self.expr, false)?;
        let mut total = 0.0;
        for (key, c) in poly {
            if key.is_empty() {
                return None;
            }
            let term: Vec<Solid> = key.iter().map(|&i| lits.solids[i]).collect();
            total += c as f64 * intersection_volume(&term)?;
        }
        (total.is_finite() && total >= 0.0).then_some(total.max(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::HalfspaceType::{Above, Below};

    fn hs(s: &Surface, below: bool) -> Region {
        let s = Arc::new(s.clone());
        Region::new_from_halfspace(if below { Below(s) } else { Above(s) })
    }
    fn and(rs: &[Region]) -> Region {
        rs[1..].iter().fold(rs[0].clone(), |a, b| a.intersection(b))
    }
    fn sphere(x: f64, y: f64, z: f64, r: f64) -> Surface {
        Surface::new_sphere(x, y, z, r, None, None)
    }
    fn slab(axis: usize, lo: f64, hi: f64) -> [Region; 2] {
        let p = |v| match axis {
            0 => Surface::x_plane(v, None, None),
            1 => Surface::y_plane(v, None, None),
            _ => Surface::z_plane(v, None, None),
        };
        [hs(&p(lo), false), hs(&p(hi), true)]
    }
    fn boxed(lo: V3, hi: V3) -> Region {
        and(&(0..3)
            .flat_map(|i| slab(i, lo[i], hi[i]))
            .collect::<Vec<_>>())
    }
    fn close(v: Option<f64>, expect: f64) {
        let v = v.expect("an exact volume");
        assert!(
            (v - expect).abs() <= 1e-9 * expect.max(1.0),
            "{v} != {expect}"
        );
    }
    /// Monte Carlo estimate of `region`'s volume in a box, for shapes whose
    /// closed form is not in the test.
    fn sampled(region: &Region, lo: V3, hi: V3) -> f64 {
        let n = 2_000_000;
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut u = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let hits = (0..n)
            .filter(|_| {
                let p = (0..3)
                    .map(|i| lo[i] + (hi[i] - lo[i]) * u())
                    .collect::<Vec<_>>();
                region.contains((p[0], p[1], p[2]))
            })
            .count();
        hits as f64 / n as f64 * (0..3).map(|i| hi[i] - lo[i]).product::<f64>()
    }

    #[test]
    fn sphere_and_shell() {
        let (s1, s2) = (sphere(1.0, 2.0, 3.0, 2.0), sphere(1.0, 2.0, 3.0, 5.0));
        close(hs(&s1, true).exact_volume(), 4.0 / 3.0 * PI * 8.0);
        close(
            and(&[hs(&s1, false), hs(&s2, true)]).exact_volume(),
            4.0 / 3.0 * PI * (125.0 - 8.0),
        );
        // Off centre but inside: still a shell.
        let s3 = sphere(2.0, 2.0, 3.0, 2.0);
        close(
            and(&[hs(&s3, false), hs(&s2, true)]).exact_volume(),
            4.0 / 3.0 * PI * (125.0 - 8.0),
        );
        // Poking out of the outer sphere: not provable.
        let s4 = sphere(5.0, 2.0, 3.0, 2.0);
        assert!(and(&[hs(&s4, false), hs(&s2, true)])
            .exact_volume()
            .is_none());
        // The outside of a sphere is unbounded.
        assert!(hs(&s1, false).exact_volume().is_none());
    }

    #[test]
    fn boxes_and_polyhedra() {
        close(
            boxed([0.0, -1.0, 2.0], [3.0, 1.0, 6.0]).exact_volume(),
            24.0,
        );
        // Tetrahedron x, y, z > 0, x + y + z < 3.
        let p = Surface::new_plane(1.0, 1.0, 1.0, 3.0, None, None);
        let mut rs: Vec<Region> = (0..3).map(|i| slab(i, 0.0, 99.0)[0].clone()).collect();
        rs.push(hs(&p, true));
        close(and(&rs).exact_volume(), 27.0 / 6.0);
        // Without the slanted plane it is unbounded.
        assert!(and(&rs[..3]).exact_volume().is_none());
        // A rotated cube of side 2 (planes at 45 degrees about z).
        let s = 0.5f64.sqrt();
        let pl = |a: f64, b: f64, d: f64| Surface::new_plane(a, b, 0.0, d, None, None);
        let cube = and(&[
            hs(&pl(s, s, 1.0), true),
            hs(&pl(s, s, -1.0), false),
            hs(&pl(-s, s, 1.0), true),
            hs(&pl(-s, s, -1.0), false),
            slab(2, 0.0, 2.0)[0].clone(),
            slab(2, 0.0, 2.0)[1].clone(),
        ]);
        close(cube.exact_volume(), 8.0);
        // Two disjoint boxes, as a union.
        let two = boxed([0.0; 3], [1.0; 3]).union(&boxed([2.0; 3], [4.0; 3]));
        close(two.exact_volume(), 9.0);
        // Overlapping boxes: the union counts the overlap once.
        let ov = boxed([0.0; 3], [2.0; 3]).union(&boxed([1.0; 3], [3.0; 3]));
        close(ov.exact_volume(), 15.0);
    }

    #[test]
    fn cylinders_pipes_and_cones() {
        let c = |r: f64| Surface::new_cylinder([0.0, 0.0, 1.0], [1.0, 1.0, 0.0], r, None, None);
        let [lo, hi] = slab(2, -2.0, 3.0);
        close(
            and(&[hs(&c(2.0), true), lo.clone(), hi.clone()]).exact_volume(),
            PI * 4.0 * 5.0,
        );
        // Pipe.
        close(
            and(&[
                hs(&c(2.0), true),
                hs(&c(1.5), false),
                lo.clone(),
                hi.clone(),
            ])
            .exact_volume(),
            PI * (4.0 - 2.25) * 5.0,
        );
        // An oblique cut through the cylinder: not provable.
        let cut = Surface::new_plane(1.0, 0.0, 1.0, 1.0, None, None);
        assert!(
            and(&[hs(&c(2.0), true), lo.clone(), hi.clone(), hs(&cut, true)])
                .exact_volume()
                .is_none()
        );
        // A plane that misses the closed cylinder changes nothing.
        let far = Surface::new_plane(1.0, 0.0, 1.0, 20.0, None, None);
        close(
            and(&[hs(&c(2.0), true), lo.clone(), hi.clone(), hs(&far, true)]).exact_volume(),
            PI * 4.0 * 5.0,
        );
        // Conical frustum, against the closed form.
        let f = crate::surface::ConicalFrustum::new(
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            4.0,
            3.0,
            1.0,
            None,
        )
        .unwrap();
        let fr = and(&[hs(&f.side, true), hs(&f.base, false), hs(&f.top, true)]);
        close(fr.exact_volume(), PI * 4.0 * (9.0 + 3.0 + 1.0) / 3.0);
        // The rest of a ball around the frustum: one minus the frustum.
        let ball = hs(&sphere(0.0, 0.0, 0.0, 20.0), true);
        close(
            ball.intersection(&fr.complement()).exact_volume(),
            4.0 / 3.0 * PI * 8000.0 - PI * 4.0 * 13.0 / 3.0,
        );
        // The same, with the outside written as a union of the flipped sides.
        let flipped = hs(&f.side, false)
            .union(&hs(&f.base, true))
            .union(&hs(&f.top, false));
        close(
            ball.intersection(&flipped).exact_volume(),
            4.0 / 3.0 * PI * 8000.0 - PI * 4.0 * 13.0 / 3.0,
        );
        // A two-nappe cone across its apex.
        let cone = Surface::new_cone([0.0; 3], [0.0, 0.0, 1.0], 0.25, ConeSheet::Both, None, None);
        let [a, b] = slab(2, -2.0, 4.0);
        close(
            and(&[hs(&cone, true), a, b]).exact_volume(),
            PI * 0.25 * (64.0 + 8.0) / 3.0,
        );
    }

    #[test]
    fn tori() {
        let t = |b: f64, c: f64| Surface::new_ztorus(1.0, 0.0, -1.0, 10.0, b, c, None, None);
        close(
            hs(&t(2.0, 3.0), true).exact_volume(),
            2.0 * PI * PI * 10.0 * 6.0,
        );
        close(
            and(&[hs(&t(2.0, 3.0), true), hs(&t(1.0, 1.5), false)]).exact_volume(),
            2.0 * PI * PI * 10.0 * (6.0 - 1.5),
        );
        // The tube reaching the axis is not a Pappus torus.
        assert!(hs(
            &Surface::new_ztorus(0.0, 0.0, 0.0, 1.0, 2.0, 2.0, None, None),
            true
        )
        .exact_volume()
        .is_none());
    }

    #[test]
    fn block_minus_holes_matches_sampling() {
        // Two separate spherical holes and a pipe through a block.
        let block = boxed([-5.0; 3], [5.0; 3]);
        let h1 = sphere(-2.5, 0.0, 0.0, 2.0);
        let h2 = sphere(2.5, 0.0, 0.0, 2.0);
        let r = and(&[block, hs(&h1, false), hs(&h2, false)]);
        let exact = r.exact_volume().unwrap();
        close(Some(exact), 1000.0 - 2.0 * 4.0 / 3.0 * PI * 8.0);
        let mc = sampled(&r, [-5.0; 3], [5.0; 3]);
        assert!((mc - exact).abs() < 0.01 * exact, "{mc} vs {exact}");
    }

    #[test]
    fn unsupported_surfaces_are_left_to_sampling() {
        let q = Surface {
            surface_id: None,
            kind: SurfaceKind::Quadric {
                a: 1.0,
                b: 1.0,
                c: 1.0,
                d: 0.0,
                e: 0.0,
                f: 0.0,
                g: 0.0,
                h: 0.0,
                j: 0.0,
                k: -1.0,
            },
            boundary: Default::default(),
            name: None,
        };
        assert!(hs(&q, true).exact_volume().is_none());
        // A sphere cut by a plane through it.
        let [lo, _] = slab(0, 0.5, 9.0);
        assert!(and(&[hs(&sphere(0.0, 0.0, 0.0, 2.0), true), lo])
            .exact_volume()
            .is_none());
    }
}
