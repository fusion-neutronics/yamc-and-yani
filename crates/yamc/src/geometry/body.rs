//! Bodies: geometry placed inside a host cell, with a placement per
//! configuration.
//!
//! A body is a CSG universe (cells in the body's own local frame) or a CAD
//! mesh body, placed in a *host cell* of the geometry. A placed body overlays
//! its host: a point inside one of the body's cells belongs to that cell, and
//! anywhere else inside the host region it belongs to the host, whose own
//! material fills the space around the body. Space stays partitioned without
//! redefining any region.
//!
//! A *configuration* gives every body a rigid placement, or leaves it absent.
//! The heavy structures (the background cells and their BVH, each body's local
//! cells and BVH or mesh, the materials) are shared by every configuration: a
//! configuration is only a list of placements. A particle carries the index of
//! its configuration and the geometry queries take it. A geometry has one
//! configuration (index 0, every body at the placement it was built with)
//! until [`Geometry::set_configurations`](crate::geometry::Geometry::set_configurations)
//! gives it more.
//!
//! A body's cells are flattened into the parent geometry's cell list as
//! *member* cells (one per CSG cell or mesh volume), so cell filters,
//! materials and results address them like any other cell. A member cell
//! carries its host's region, so a linear search finds the host first;
//! queries recognise members by their [`BodyRole`], never by their region, and
//! the point-location BVH leaves them out.
//!
//! Tracking takes the nearer of two boundary systems: from a host cell, the
//! host's own exit and the entry into each body present; from a member, the
//! host's exit and the member's own exit in the body frame. A body that
//! protrudes past its host is clipped by the host's surfaces (the particle
//! leaves to the neighbouring cell, it is never lost), but because silent
//! clipping changes the geometry, construction refuses a protruding body
//! unless `allow_clipping` is set. Bodies sharing a host must not overlap in
//! any configuration.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use yamc_geo::{BoundingBox, Bvh};
use yamc_materials::material::Material;

use crate::geo::BoundaryType;
use crate::geometry::backend::{BoundaryHit, OnSurface};
use crate::geometry::cell::Cell;

/// A rigid placement: a rotation then a translation, stored as the top three
/// rows of a homogeneous 4x4 matrix (cm). It maps a body's local frame to the
/// geometry frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement([[f64; 4]; 3]);

impl Default for Placement {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Placement {
    /// No rotation, no translation.
    pub const IDENTITY: Self = Self([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);

    /// A pure translation by `t` (cm).
    pub fn translation(t: [f64; 3]) -> Result<Self, String> {
        let mut m = Self::IDENTITY.0;
        for (row, v) in m.iter_mut().zip(t) {
            row[3] = v;
        }
        Self::new([m[0], m[1], m[2], [0.0, 0.0, 0.0, 1.0]])
    }

    /// A rotation about the fixed x, then y, then z axes by
    /// `rotation_degrees`, followed by a translation by `translation` (cm).
    pub fn from_translation_rotation(
        translation: [f64; 3],
        rotation_degrees: [f64; 3],
    ) -> Result<Self, String> {
        if !translation
            .iter()
            .chain(&rotation_degrees)
            .all(|v| v.is_finite())
        {
            return Err("a translation and rotation must be finite".into());
        }
        let r = rotation_matrix(rotation_degrees);
        Ok(Self(std::array::from_fn(|i| {
            [r[i][0], r[i][1], r[i][2], translation[i]]
        })))
    }

    /// From a homogeneous 4x4 matrix. Refuses anything that is not a proper
    /// rigid motion (finite, last row `[0, 0, 0, 1]`, orthonormal rotation of
    /// determinant +1): a scale, shear or mirror would change a body's shape,
    /// which moving it does not do.
    pub fn new(m: [[f64; 4]; 4]) -> Result<Self, String> {
        const TOL: f64 = 1e-9;
        if m.iter().flatten().any(|v| !v.is_finite()) {
            return Err("placement matrix entries must be finite".into());
        }
        if m[3] != [0.0, 0.0, 0.0, 1.0] {
            return Err(format!(
                "placement matrix last row must be [0, 0, 0, 1], got {:?}",
                m[3]
            ));
        }
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| m[i][k] * m[j][k]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                if (dot - want).abs() > TOL {
                    return Err(
                        "placement rotation must be orthonormal: a placement may rotate \
                         and translate a body, not scale or shear it"
                            .into(),
                    );
                }
            }
        }
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        if (det - 1.0).abs() > TOL {
            return Err("placement rotation must have determinant +1, not be a mirror".into());
        }
        Ok(Self([m[0], m[1], m[2]]))
    }

    /// The homogeneous 4x4 matrix.
    pub fn matrix(&self) -> [[f64; 4]; 4] {
        [self.0[0], self.0[1], self.0[2], [0.0, 0.0, 0.0, 1.0]]
    }

    /// The translation part (cm).
    pub fn translation_part(&self) -> [f64; 3] {
        [self.0[0][3], self.0[1][3], self.0[2][3]]
    }

    /// The placed position of local point `p`.
    #[inline]
    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| {
            self.0[i][0] * p[0] + self.0[i][1] * p[1] + self.0[i][2] * p[2] + self.0[i][3]
        })
    }

    /// The placed direction of local direction `d`: the rotation alone.
    #[inline]
    pub fn rotate(&self, d: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| self.0[i][0] * d[0] + self.0[i][1] * d[1] + self.0[i][2] * d[2])
    }

    /// The local point that this placement puts at `p`.
    #[inline]
    pub fn to_local(&self, p: [f64; 3]) -> [f64; 3] {
        let m = &self.0;
        let q = [p[0] - m[0][3], p[1] - m[1][3], p[2] - m[2][3]];
        std::array::from_fn(|j| m[0][j] * q[0] + m[1][j] * q[1] + m[2][j] * q[2])
    }

    /// The local direction that this placement turns into `d`.
    #[inline]
    pub fn to_local_dir(&self, d: [f64; 3]) -> [f64; 3] {
        let m = &self.0;
        std::array::from_fn(|j| m[0][j] * d[0] + m[1][j] * d[1] + m[2][j] * d[2])
    }

    /// The inverse motion: rotation transposed, translation `-R^T t`.
    pub fn inverse(&self) -> Self {
        let r = |i: usize, j: usize| self.0[j][i];
        Self(std::array::from_fn(|i| {
            let t = -(0..3).map(|k| r(i, k) * self.0[k][3]).sum::<f64>();
            [r(i, 0), r(i, 1), r(i, 2), t]
        }))
    }

    /// `self` applied after `first`.
    pub fn after(&self, first: &Self) -> Self {
        Self(std::array::from_fn(|i| {
            let mut row = [0.0; 4];
            for (j, v) in row.iter_mut().enumerate() {
                *v = (0..3).map(|k| self.0[i][k] * first.0[k][j]).sum::<f64>();
            }
            row[3] += self.0[i][3];
            row
        }))
    }
}

/// The rotation matrix R = Rz * Ry * Rx for angles in degrees, turning a
/// body about the fixed x, then y, then z axes.
fn rotation_matrix(degrees: [f64; 3]) -> [[f64; 3]; 3] {
    if degrees == [0.0, 0.0, 0.0] {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let [rx, ry, rz] = degrees.map(f64::to_radians);
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

/// How a cell of the geometry moves between two configurations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Motion {
    /// The cell is in the same place in both: a cell of the geometry
    /// itself, or of a body placed alike in both.
    Fixed,
    /// The cell belongs to a body placed differently: a point of it in the
    /// first configuration is at `m.apply(point)` in the second, `m` being
    /// `T_to . T_from^-1`.
    Rigid(Placement),
    /// The cell belongs to a body absent from one of the two.
    Absent,
}

/// Which part a cell plays in a body. Stored on [`Cell`] so the hot-path
/// geometry queries branch without any lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyRole {
    /// A cell hosting bodies `first .. first + count` of the geometry's
    /// bodies. Its own material fills the region around them.
    Host { first: u32, count: u32 },
    /// A cell of body `body`: its CSG cell, or mesh volume, number `local`.
    Member { body: u32, local: u32 },
}

/// What a body is made of, as given to
/// [`Geometry::new_with_bodies`](crate::geometry::Geometry::new_with_bodies).
pub enum BodyGeometry {
    /// A CSG universe: cells in the body's local frame. Their `material_idx`
    /// are slots of the geometry's material store. Every cell must be
    /// bounded, and its surfaces must transmit and belong to this body alone.
    Cells(Vec<Cell>),
    /// A CAD mesh body with its own materials. The host cell's material is
    /// the complement, so the mesh must not set one.
    #[cfg(feature = "mesh")]
    Mesh(crate::geometry::mesh::MeshGeometry),
}

/// One body, as given to
/// [`Geometry::new_with_bodies`](crate::geometry::Geometry::new_with_bodies).
pub struct BodySpec {
    /// Name a configuration refers to the body by. Names must be unique.
    pub name: Option<String>,
    /// Index into the `cells` argument of the host cell.
    pub host_cell_index: usize,
    /// The body's cells or mesh.
    pub geometry: BodyGeometry,
    /// Placement of the body in configuration 0, in cm.
    pub translation: [f64; 3],
    /// Rotation of the body in configuration 0 about the x, then y, then z
    /// axes, in degrees, applied before the translation.
    pub rotation_degrees: [f64; 3],
    /// Permit the body to protrude past its host region. The protruding part
    /// is clipped by the host's surfaces; particles are never lost.
    pub allow_clipping: bool,
}

/// A body's cells in its local frame, with their own point-location BVH.
#[derive(Debug, Clone)]
pub struct CsgUniverse {
    /// The cells, in the body frame. `material_idx` and `cell_id` match the
    /// member cells of the parent geometry.
    pub cells: Vec<Cell>,
    bvh: Bvh,
    /// Every surface of the cells (once each), searched for the nearest
    /// crossing into the body from its host.
    envelope: Cell,
}

impl CsgUniverse {
    fn new(cells: Vec<Cell>, bounds: &BoundingBox) -> Self {
        let items: Vec<(u32, BoundingBox)> = cells
            .iter()
            .enumerate()
            .map(|(i, c)| (i as u32, c.region.bounding_box()))
            .collect();
        let bvh = Bvh::build(&items);
        let mut seen = HashSet::new();
        let surfaces: Vec<_> = cells
            .iter()
            .flat_map(|c| c.cached_surfaces.iter())
            .filter(|(s, _)| seen.insert(Arc::as_ptr(s)))
            .cloned()
            .collect();
        let envelope = Cell::surface_set(cells[0].region.clone(), surfaces, bounds.clone());
        CsgUniverse {
            cells,
            bvh,
            envelope,
        }
    }

    /// The cell containing a local-frame point.
    #[inline]
    fn find(&self, local: [f64; 3]) -> Option<usize> {
        let p = (local[0], local[1], local[2]);
        self.bvh
            .find(local, |i| self.cells[i as usize].contains(p))
            .map(|i| i as usize)
    }
}

/// The shared local structure of a body.
#[derive(Clone)]
pub enum BodyContent {
    /// A CSG universe.
    Csg(Arc<CsgUniverse>),
    /// A CAD mesh body (BVH-accelerated).
    #[cfg(feature = "mesh")]
    Mesh(Arc<yamt::MeshGeometry>),
}

/// A body placed in a host cell, ready for transport queries.
#[derive(Clone)]
pub struct Body {
    /// The name configurations refer to the body by.
    pub name: Option<String>,
    /// The body's cells or mesh, in its local frame.
    pub content: BodyContent,
    /// Index of the host cell in the geometry's cells.
    pub host_cell_index: usize,
    /// Index in the geometry's cells of the body's first member cell; the
    /// others follow contiguously.
    pub first_cell: usize,
    /// Number of member cells (CSG cells or mesh volumes).
    pub num_cells: usize,
    /// Whether the body may protrude past its host (clipped there).
    pub allow_clipping: bool,
    /// The body's bounding box in its local frame, grown for round-off.
    bounds: BoundingBox,
    /// The body's placement in each configuration; `None` where it is absent.
    placements: Vec<Option<Placement>>,
}

// yamt::MeshGeometry has no Debug impl (BVH-backed); summarize instead.
impl std::fmt::Debug for Body {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Body")
            .field("name", &self.name)
            .field("kind", &self.kind())
            .field("host_cell_index", &self.host_cell_index)
            .field("first_cell", &self.first_cell)
            .field("num_cells", &self.num_cells)
            .field("placements", &self.placements)
            .finish_non_exhaustive()
    }
}

/// `bx` grown by far more than the round-off of a rigid transform of points
/// inside it.
fn grown(bx: &BoundingBox) -> BoundingBox {
    let scale = bx
        .lower_left
        .iter()
        .chain(&bx.upper_right)
        .fold(1.0_f64, |m, v| m.max(v.abs()));
    let pad = 1e-9 * scale;
    BoundingBox::new(
        bx.lower_left.map(|v| v - pad),
        bx.upper_right.map(|v| v + pad),
    )
}

#[inline]
fn inside_box(bx: &BoundingBox, p: [f64; 3]) -> bool {
    (0..3).all(|k| p[k] >= bx.lower_left[k] && p[k] <= bx.upper_right[k])
}

/// Distance along the ray at which it enters `bx` (0 from inside), or `None`
/// when it misses.
#[inline]
fn ray_box_entry(bx: &BoundingBox, p: [f64; 3], d: [f64; 3]) -> Option<f64> {
    let (mut t0, mut t1) = (0.0_f64, f64::INFINITY);
    for k in 0..3 {
        let (lo, hi) = (bx.lower_left[k], bx.upper_right[k]);
        if d[k] != 0.0 {
            let inv = 1.0 / d[k];
            let (a, b) = ((lo - p[k]) * inv, (hi - p[k]) * inv);
            let (a, b) = if a < b { (a, b) } else { (b, a) };
            t0 = t0.max(a);
            t1 = t1.min(b);
            if t0 > t1 {
                return None;
            }
        } else if p[k] < lo || p[k] > hi {
            return None;
        }
    }
    Some(t0)
}

impl Body {
    /// "csg" or "mesh".
    pub fn kind(&self) -> &'static str {
        match &self.content {
            BodyContent::Csg(_) => "csg",
            #[cfg(feature = "mesh")]
            BodyContent::Mesh(_) => "mesh",
        }
    }

    /// The body's placement in configuration `config`, `None` where it is
    /// absent.
    #[inline]
    pub fn placement(&self, config: usize) -> Option<&Placement> {
        self.placements.get(config).and_then(|p| p.as_ref())
    }

    /// The body's placement in every configuration.
    pub fn placements(&self) -> &[Option<Placement>] {
        &self.placements
    }

    /// The body's bounding box in its local frame.
    pub fn local_bounds(&self) -> &BoundingBox {
        &self.bounds
    }

    /// The member (local index) containing a local-frame point.
    #[inline]
    fn member_at_local(&self, local: [f64; 3]) -> Option<usize> {
        if !inside_box(&self.bounds, local) {
            return None;
        }
        match &self.content {
            BodyContent::Csg(u) => u.find(local),
            #[cfg(feature = "mesh")]
            BodyContent::Mesh(m) => {
                let v = m.find_volume(local);
                (v != m.topology.implicit_complement).then_some(v as usize)
            }
        }
    }

    /// The geometry cell index of the member containing world point `p` in
    /// configuration `config`, if the body is present there and holds it.
    #[inline]
    pub fn locate(&self, p: [f64; 3], config: usize) -> Option<usize> {
        let placement = self.placement(config)?;
        self.member_at_local(placement.to_local(p))
            .map(|l| self.first_cell + l)
    }

    /// The geometry cell for a mesh volume: the implicit complement maps
    /// back to the host.
    #[cfg(feature = "mesh")]
    #[inline]
    fn cell_for_volume(&self, mesh: &yamt::MeshGeometry, volume: yamt::VolumeId) -> usize {
        if volume == mesh.topology.implicit_complement {
            self.host_cell_index
        } else {
            self.first_cell + volume as usize
        }
    }

    /// The next mesh-surface crossing from a local-frame ray inside `volume`:
    /// `(distance, cell beyond, triangle to relocate through)`.
    ///
    /// An imprinted mesh hands over by the surfaces its volumes share. A mesh
    /// made without imprinting is tracked discontinuously (see
    /// [`yamt::MeshGeometry::next_crossing`]): leaving a solid into the
    /// implicit complement returns the triangle, and [`Body::relocate`] finds
    /// the cell once the crossing is taken. A cell of `None` with no triangle
    /// leaves the caller to re-locate spatially.
    #[cfg(feature = "mesh")]
    fn mesh_crossing(
        &self,
        mesh: &yamt::MeshGeometry,
        volume: yamt::VolumeId,
        p: [f64; 3],
        d: [f64; 3],
    ) -> Option<(f64, Option<usize>, Option<u32>)> {
        if !mesh.is_discontinuous() {
            let (dist, surface) = mesh.ray_fire(volume, p, d, None)?;
            let next = mesh
                .next_volume(surface, volume)
                .map(|v| self.cell_for_volume(mesh, v));
            return Some((dist, next, None));
        }
        let (dist, _surface, beyond) = mesh.next_crossing(volume, p, d)?;
        Some(match beyond {
            yamt::Beyond::Volume(v) => (dist, v.map(|v| self.cell_for_volume(mesh, v)), None),
            yamt::Beyond::Relocate(tri) => (dist, None, Some(tri)),
        })
    }

    /// The nearest crossing into this body from its host along a world-frame
    /// ray in configuration `config`, when the ray reaches the body's box
    /// before `limit`. For a CSG body this is the nearest crossing of any of
    /// its surfaces (the particle is then re-located spatially), for a mesh
    /// body the next mesh crossing from the implicit complement.
    #[inline]
    pub(crate) fn entry(
        &self,
        position: [f64; 3],
        direction: [f64; 3],
        on_surface: Option<OnSurface>,
        cap: f64,
        limit: f64,
        config: usize,
    ) -> Option<BoundaryHit> {
        let placement = self.placement(config)?;
        let (p, d) = (
            placement.to_local(position),
            placement.to_local_dir(direction),
        );
        let to_box = ray_box_entry(&self.bounds, p, d)?;
        if to_box >= limit {
            return None;
        }
        match &self.content {
            BodyContent::Csg(u) => {
                // Search from where the ray enters the body's box: a body
                // surface it crosses before then (an unbounded plane of one
                // of its cells, say) is outside the body, and stopping there
                // would only re-locate the particle in the host. The box is
                // grown past the body, so no crossing into it lies before.
                let (start, from, on) = if to_box > 0.0 {
                    (to_box, std::array::from_fn(|k| p[k] + to_box * d[k]), None)
                } else {
                    (0.0, p, on_surface)
                };
                let (boundary, distance, surface_id) =
                    u.envelope
                        .closest_surface_within(from, d, on, (cap - start).max(0.0))?;
                Some(BoundaryHit {
                    distance: start + distance,
                    boundary,
                    next_cell_index: None,
                    surface_id,
                    relocate_triangle: None,
                })
            }
            #[cfg(feature = "mesh")]
            BodyContent::Mesh(m) => {
                let (distance, next_cell_index, relocate_triangle) =
                    self.mesh_crossing(m, m.topology.implicit_complement, p, d)?;
                Some(BoundaryHit {
                    distance,
                    boundary: BoundaryType::Transmission,
                    next_cell_index,
                    surface_id: None,
                    relocate_triangle,
                })
            }
        }
    }

    /// The exit from member `local` along a world-frame ray in
    /// configuration `config`, in the body frame (the host's own exit is the
    /// caller's).
    #[inline]
    pub(crate) fn member_exit(
        &self,
        local: u32,
        position: [f64; 3],
        direction: [f64; 3],
        on_surface: Option<OnSurface>,
        cap: f64,
        config: usize,
    ) -> Option<BoundaryHit> {
        let placement = self.placement(config)?;
        let (p, d) = (
            placement.to_local(position),
            placement.to_local_dir(direction),
        );
        match &self.content {
            BodyContent::Csg(u) => {
                let (boundary, distance, surface_id) =
                    u.cells[local as usize].closest_surface_within(p, d, on_surface, cap)?;
                Some(BoundaryHit {
                    distance,
                    boundary,
                    next_cell_index: None,
                    surface_id,
                    relocate_triangle: None,
                })
            }
            #[cfg(feature = "mesh")]
            BodyContent::Mesh(m) => {
                let (distance, next_cell_index, relocate_triangle) =
                    self.mesh_crossing(m, local, p, d)?;
                Some(BoundaryHit {
                    distance,
                    boundary: BoundaryType::Transmission,
                    next_cell_index,
                    surface_id: None,
                    relocate_triangle,
                })
            }
        }
    }

    /// The cell a particle is in after leaving mesh volume `volume` through
    /// triangle `tri` at the world point `x`, travelling along `u` (see
    /// [`yamt::MeshGeometry::relocate`]).
    #[cfg(feature = "mesh")]
    pub(crate) fn relocate(
        &self,
        volume: u32,
        tri: u32,
        x: [f64; 3],
        u: [f64; 3],
        config: usize,
    ) -> Option<usize> {
        let BodyContent::Mesh(m) = &self.content else {
            return None;
        };
        let placement = self.placement(config)?;
        let v = m.relocate(
            volume,
            tri,
            placement.to_local(x),
            placement.to_local_dir(u),
        );
        Some(self.cell_for_volume(m, v))
    }

    /// Spatial cross-check for adjacency tracking: does a mesh surface
    /// foreign to `volume` (the implicit complement for `None`) cross the
    /// open world-frame segment? Always false for CSG bodies, whose
    /// crossings re-locate spatially.
    #[cfg_attr(not(feature = "mesh"), allow(unused_variables))]
    #[inline]
    pub(crate) fn segment_blocked(
        &self,
        volume: Option<u32>,
        origin: [f64; 3],
        direction: [f64; 3],
        t_max: f64,
        config: usize,
    ) -> bool {
        match &self.content {
            BodyContent::Csg(_) => false,
            #[cfg(feature = "mesh")]
            BodyContent::Mesh(m) => {
                let Some(placement) = self.placement(config) else {
                    return false;
                };
                let (p, d) = (
                    placement.to_local(origin),
                    placement.to_local_dir(direction),
                );
                if volume.is_none() && ray_box_entry(&self.bounds, p, d).is_none_or(|t| t > t_max) {
                    return false;
                }
                m.segment_blocked(
                    volume.unwrap_or(m.topology.implicit_complement),
                    p,
                    d,
                    t_max,
                )
                .is_some()
            }
        }
    }

    /// The body's bounding box in the geometry frame under `placement`.
    fn world_bounds(&self, placement: &Placement) -> BoundingBox {
        let (lo, hi) = (self.bounds.lower_left, self.bounds.upper_right);
        let mut out = BoundingBox::new([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for corner in 0..8 {
            let c = [
                if corner & 1 == 0 { lo[0] } else { hi[0] },
                if corner & 2 == 0 { lo[1] } else { hi[1] },
                if corner & 4 == 0 { lo[2] } else { hi[2] },
            ];
            let w = placement.apply(c);
            for k in 0..3 {
                out.lower_left[k] = out.lower_left[k].min(w[k]);
                out.upper_right[k] = out.upper_right[k].max(w[k]);
            }
        }
        out
    }

    /// Local-frame points inside the body, at the centres of an `n`-per-axis
    /// grid over its bounds.
    fn interior_samples(&self, n: usize) -> Vec<[f64; 3]> {
        let (lo, hi) = (self.bounds.lower_left, self.bounds.upper_right);
        let mut out = Vec::new();
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let f = |a: usize, axis: usize| {
                        lo[axis] + (a as f64 + 0.5) / n as f64 * (hi[axis] - lo[axis])
                    };
                    let p = [f(i, 0), f(j, 1), f(k, 2)];
                    if self.member_at_local(p).is_some() {
                        out.push(p);
                    }
                }
            }
        }
        out
    }

    /// How a message names this body.
    pub(crate) fn label(&self, cells: &[Cell]) -> String {
        match &self.name {
            Some(name) => format!("body '{name}'"),
            None => format!(
                "the body in cell {}",
                cell_label(cells, self.host_cell_index)
            ),
        }
    }
}

fn cell_label(cells: &[Cell], index: usize) -> String {
    let cell = &cells[index];
    match (&cell.name, cell.cell_id) {
        (Some(name), _) => format!("'{name}'"),
        (None, Some(id)) => id.to_string(),
        (None, None) => format!("index {index}"),
    }
}

/// Grid points per axis sampled inside a body for the containment check of
/// a CSG body and the overlap check between bodies.
const SAMPLES_PER_AXIS: usize = 16;

/// Check that a present body lies inside its host (unless it may be clipped)
/// in one configuration.
fn check_contained(
    body: &Body,
    cells: &[Cell],
    placement: &Placement,
    config: usize,
) -> Result<(), String> {
    if body.allow_clipping {
        return Ok(());
    }
    let host = &cells[body.host_cell_index];
    let outside = |p: [f64; 3]| {
        Err(format!(
            "{} protrudes past its host cell {} in configuration {config} (its point \
             ({:.6}, {:.6}, {:.6}) is outside). The host's surfaces would silently clip \
             the body; place it inside the host, or pass allow_clipping=True if that is \
             intended",
            body.label(cells),
            cell_label(cells, body.host_cell_index),
            p[0],
            p[1],
            p[2]
        ))
    };
    match &body.content {
        // Every vertex, placed, must lie inside the host region. This is a
        // conservative skin sample (a triangle can still bridge a concave
        // notch between vertices). Vertices exactly on the region boundary (a
        // body touching its container) are tolerated by re-testing a point
        // pulled slightly towards the mesh centre.
        #[cfg(feature = "mesh")]
        BodyContent::Mesh(m) => {
            let topo = &m.topology;
            let aabb = &topo.global_aabb;
            let centre = placement.apply([
                0.5 * (aabb[0] + aabb[3]),
                0.5 * (aabb[1] + aabb[4]),
                0.5 * (aabb[2] + aabb[5]),
            ]);
            const PULL: f64 = 1e-6;
            for v in &topo.vertices {
                let p = placement.apply(*v);
                if host.contains((p[0], p[1], p[2])) {
                    continue;
                }
                let to_centre = [centre[0] - p[0], centre[1] - p[1], centre[2] - p[2]];
                let norm =
                    (to_centre[0].powi(2) + to_centre[1].powi(2) + to_centre[2].powi(2)).sqrt();
                let inward = if norm > 0.0 {
                    (
                        p[0] + to_centre[0] / norm * PULL,
                        p[1] + to_centre[1] / norm * PULL,
                        p[2] + to_centre[2] / norm * PULL,
                    )
                } else {
                    (p[0], p[1], p[2])
                };
                if !host.contains(inward) {
                    return outside(p);
                }
            }
            Ok(())
        }
        // Points on a grid inside the body's cells, placed, must lie inside
        // the host region: a sample, so a thin sliver can slip through.
        BodyContent::Csg(_) => {
            for local in body.interior_samples(SAMPLES_PER_AXIS) {
                let p = placement.apply(local);
                if !host.contains((p[0], p[1], p[2])) {
                    return outside(p);
                }
            }
            Ok(())
        }
    }
}

/// Check that two present bodies of one host do not overlap in one
/// configuration: exactly when their placed boxes are apart, else by grid
/// samples of each tested against the other.
fn check_apart(a: &Body, b: &Body, cells: &[Cell], config: usize) -> Result<(), String> {
    let (Some(pa), Some(pb)) = (a.placement(config), b.placement(config)) else {
        return Ok(());
    };
    let (ba, bb) = (a.world_bounds(pa), b.world_bounds(pb));
    if (0..3).any(|k| ba.upper_right[k] < bb.lower_left[k] || bb.upper_right[k] < ba.lower_left[k])
    {
        return Ok(());
    }
    for (x, px, y) in [(a, pa, b), (b, pb, a)] {
        for local in x.interior_samples(SAMPLES_PER_AXIS) {
            let p = px.apply(local);
            if y.locate(p, config).is_some() {
                return Err(format!(
                    "{} and {} overlap in configuration {config} (both hold the point \
                     ({:.6}, {:.6}, {:.6})). Bodies sharing a host must keep apart",
                    a.label(cells),
                    b.label(cells),
                    p[0],
                    p[1],
                    p[2]
                ));
            }
        }
    }
    Ok(())
}

/// Check one configuration of a geometry's bodies: each present body inside
/// its host (unless clipping is allowed), and no two present bodies of one
/// host overlapping.
pub(crate) fn check_configuration(
    bodies: &[Body],
    cells: &[Cell],
    config: usize,
) -> Result<(), String> {
    for body in bodies {
        if let Some(placement) = body.placement(config) {
            check_contained(body, cells, placement, config)?;
        }
    }
    for (i, a) in bodies.iter().enumerate() {
        for b in &bodies[i + 1..] {
            if a.host_cell_index == b.host_cell_index {
                check_apart(a, b, cells, config)?;
            }
        }
    }
    Ok(())
}

/// True when every edge of the volume's bounding surfaces is shared by
/// exactly two triangles (a closed 2-manifold), i.e. the volume is
/// watertight. Vertices are welded by exact coordinate bits first so
/// meshes with duplicated-but-coincident vertices still pass. Internal
/// faces bound nothing, so they are left out.
#[cfg(feature = "mesh")]
fn volume_is_closed(topo: &yamt::MeshTopology, volume: u32) -> bool {
    let mut canonical: HashMap<[u64; 3], u32> = HashMap::new();
    let weld = |canonical: &mut HashMap<[u64; 3], u32>, v: u32| -> u32 {
        let p = topo.vertices[v as usize];
        let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        *canonical.entry(key).or_insert(v)
    };

    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
    for (surf, _sense) in topo.boundary_surfaces(volume) {
        for i in topo.surface_tri_ranges[surf as usize].clone() {
            let tri = topo.triangles[topo.surface_tri_indices[i as usize] as usize];
            let w = [
                weld(&mut canonical, tri[0]),
                weld(&mut canonical, tri[1]),
                weld(&mut canonical, tri[2]),
            ];
            for k in 0..3 {
                let (a, b) = (w[k], w[(k + 1) % 3]);
                let key = if a < b { (a, b) } else { (b, a) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
    }
    !edge_counts.is_empty() && edge_counts.values().all(|&c| c == 2)
}

/// Bodies expanded into member cells, before the geometry's shared
/// validation.
pub(crate) struct Expanded {
    pub bodies: Vec<Body>,
    /// The local cells of every CSG body, for the surface checks.
    pub local_cells: Vec<Cell>,
}

/// Expand body specifications into member cells, appended materials and
/// transport-ready [`Body`]s. Called by `Geometry::new_with_bodies` before
/// the shared validation pass; `cells` and `materials` arrive with only the
/// user's entries and leave with the member cells and mesh materials
/// appended. Bodies are ordered by host, so each host's bodies are
/// contiguous.
#[cfg_attr(not(feature = "mesh"), allow(unused_variables, clippy::ptr_arg))]
pub(crate) fn expand_bodies(
    cells: &mut Vec<Cell>,
    materials: &mut Vec<Arc<Material>>,
    mut specs: Vec<BodySpec>,
) -> Result<Expanded, String> {
    let n_user_cells = cells.len();
    specs.sort_by_key(|s| s.host_cell_index);
    let mut bodies: Vec<Body> = Vec::with_capacity(specs.len());
    let mut local_cells: Vec<Cell> = Vec::new();
    let mut names: HashSet<String> = HashSet::new();

    // Surfaces of the user's own cells: a body's surfaces must not be shared
    // with them (nor with another body), since a surface lives in one frame.
    let world_surfaces: HashSet<*const crate::geo::Surface> = cells
        .iter()
        .flat_map(|c| c.cached_surfaces.iter())
        .map(|(s, _)| Arc::as_ptr(s))
        .collect();
    let mut body_surfaces: HashMap<*const crate::geo::Surface, usize> = HashMap::new();

    for spec in specs {
        let BodySpec {
            name,
            host_cell_index,
            geometry,
            translation,
            rotation_degrees,
            allow_clipping,
        } = spec;
        // Bound the host to the caller's own cells: cells past n_user_cells
        // are members appended by an earlier body in this loop.
        if host_cell_index >= n_user_cells {
            return Err(format!(
                "body host_cell_index {host_cell_index} out of bounds ({n_user_cells} cells)"
            ));
        }
        let host_name = cells[host_cell_index].name.clone();
        let label = match &name {
            Some(n) => format!("body '{n}'"),
            None => format!("the body in cell {}", cell_label(cells, host_cell_index)),
        };
        if let Some(n) = &name
            && !names.insert(n.clone())
        {
            return Err(format!(
                "two bodies are named '{n}': body names must be unique, since a \
                 configuration refers to a body by its name"
            ));
        }
        let placement = Placement::from_translation_rotation(translation, rotation_degrees)
            .map_err(|e| format!("{label}: {e}"))?;
        let body_index = bodies.len() as u32;
        let first_cell = cells.len();

        let (content, num_cells, bounds) = match geometry {
            BodyGeometry::Cells(members) => {
                if members.is_empty() {
                    return Err(format!("{label} has no cells"));
                }
                let mut bounds = BoundingBox::new([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                let mut own: HashSet<*const crate::geo::Surface> = HashSet::new();
                for member in &members {
                    let member_label = member
                        .name
                        .clone()
                        .or(member.cell_id.map(|id| id.to_string()))
                        .unwrap_or_else(|| "?".to_string());
                    if member.body_role.is_some() {
                        return Err(format!(
                            "cell {member_label} of {label} hosts bodies or belongs to \
                             another body: bodies do not nest"
                        ));
                    }
                    let bx = member.region.bounding_box();
                    if !bx.is_finite() {
                        return Err(format!(
                            "cell {member_label} of {label} is unbounded: every cell of \
                             a body must have a finite bounding box"
                        ));
                    }
                    bounds.expand_to_include(&bx);
                    for (surface, _) in &member.cached_surfaces {
                        if surface.boundary != BoundaryType::Transmission {
                            return Err(format!(
                                "surface {} of {label} has a {:?} boundary: a body's \
                                 surfaces must transmit (the host's surfaces bound the \
                                 problem)",
                                surface
                                    .surface_id
                                    .map_or("?".to_string(), |id| id.to_string()),
                                surface.boundary
                            ));
                        }
                        own.insert(Arc::as_ptr(surface));
                    }
                }
                for ptr in own {
                    let shared = if world_surfaces.contains(&ptr) {
                        Some("a cell of the geometry".to_string())
                    } else {
                        body_surfaces
                            .insert(ptr, bodies.len())
                            .map(|other| bodies[other].label(cells))
                    };
                    if let Some(other) = shared {
                        return Err(format!(
                            "{label} shares a surface with {other}: a body moves with \
                             its own frame, so its surfaces must be its own (make a \
                             separate surface for each)"
                        ));
                    }
                }
                for (local, member) in members.iter().enumerate() {
                    let mut proxy = Cell::new(
                        member.cell_id,
                        cells[host_cell_index].region.clone(),
                        member.name.clone(),
                        member.material_idx,
                    );
                    // Clipping cuts the member's region by the host's, so
                    // its own volume would overstate the cell and the
                    // materials summed from it; leave it to calculate_volume.
                    proxy.volume = member.volume.filter(|_| !allow_clipping);
                    proxy.body_role = Some(BodyRole::Member {
                        body: body_index,
                        local: local as u32,
                    });
                    cells.push(proxy);
                }
                let bounds = grown(&bounds);
                let n = members.len();
                local_cells.extend(members.iter().cloned());
                (
                    BodyContent::Csg(Arc::new(CsgUniverse::new(members, &bounds))),
                    n,
                    bounds,
                )
            }
            #[cfg(feature = "mesh")]
            BodyGeometry::Mesh(mesh_geometry) => {
                // Partial moves: MeshGeometry is not Drop, so the pub fields
                // can be taken without cloning them. The mesh is shared.
                let mesh = mesh_geometry.mesh;
                let mesh_cells = mesh_geometry.cells;
                let mesh_materials = mesh_geometry.materials;
                let topo = &mesh.topology;
                let num_volumes = topo.num_volumes;
                if num_volumes == 0 {
                    return Err(format!("the mesh of {label} has no volumes"));
                }
                // The host cell's material IS the complement; an implicit
                // complement material on the mesh would be silently ignored.
                if mesh_cells
                    .last()
                    .is_some_and(|ic| ic.material_idx.is_some())
                {
                    return Err(format!(
                        "the MeshGeometry of {label} has an implicit_complement_material; \
                         around a body the host cell's own material is the complement, \
                         so set material= on the host cell instead"
                    ));
                }
                // Watertightness: a hole in a volume makes point-in-volume and
                // ray crossings ambiguous, which genuinely loses particles.
                let leaky: Vec<u32> = (0..num_volumes)
                    .filter(|&v| !volume_is_closed(topo, v))
                    .collect();
                if !leaky.is_empty() {
                    return Err(format!(
                        "the mesh of {label}: volume(s) {leaky:?} are not watertight \
                         (every edge must be shared by exactly two triangles)"
                    ));
                }

                // Mesh materials join the flat store after the user's entries,
                // one slot per distinct material of the mesh (its volumes share
                // them). A mesh material may share an id with a user material
                // or another body's material only when it is the same material.
                // The Python Geometry has already refused two different
                // Material objects with one id; for a geometry built in Rust,
                // matching names are taken to mean the same material, and a
                // different name under the same id is rejected.
                let material_base = materials.len() as u32;
                for mat in &mesh_materials {
                    let (id, mat_name) = (mat.get_material_id(), mat.get_name());
                    if let Some(id) = id {
                        for existing in materials.iter() {
                            if existing.get_material_id() == Some(id)
                                && existing.get_name() != mat_name
                            {
                                return Err(format!(
                                    "mesh material {:?} (id {id}) of {label} collides with \
                                     a different material of the same id in the geometry. \
                                     Assign explicit distinct ids to the materials of \
                                     each MeshGeometry",
                                    mat_name.unwrap_or("<unnamed>")
                                ));
                            }
                        }
                    }
                    // With clipping allowed the effective body is the mesh
                    // intersected with the host region, so the analytic mesh
                    // volume the materials carry is an overestimate; drop it
                    // rather than corrupting volume-normalized results
                    // (transmutation, activity). Geometry.calculate_volume can
                    // estimate the clipped value, though for a transmutable
                    // material only when one volume holds it.
                    if allow_clipping && mat.volume.is_some() {
                        let mut stripped = (**mat).clone();
                        stripped.volume = None;
                        materials.push(Arc::new(stripped));
                    } else {
                        materials.push(Arc::clone(mat));
                    }
                }

                // One member cell per mesh volume, named after the body (or
                // its host when unnamed).
                let prefix = name.clone().or(host_name);
                for vol in 0..num_volumes {
                    let mesh_cell = &mesh_cells[vol as usize];
                    let base_name = mesh_cell
                        .name
                        .clone()
                        .unwrap_or_else(|| format!("mesh_vol_{vol}"));
                    let cell_name = match &prefix {
                        Some(h) => format!("{h}/{base_name}"),
                        None => base_name,
                    };
                    let mut cell = Cell::new(
                        None,
                        cells[host_cell_index].region.clone(),
                        Some(cell_name),
                        mesh_cell.material_idx.map(|i| i + material_base),
                    );
                    // Analytic mesh volume, unless clipping may have cut it.
                    cell.volume = if allow_clipping {
                        None
                    } else {
                        mesh_cell.volume
                    };
                    cell.body_role = Some(BodyRole::Member {
                        body: body_index,
                        local: vol,
                    });
                    cells.push(cell);
                }
                let aabb = topo.global_aabb;
                let bounds = grown(&BoundingBox::new(
                    [aabb[0], aabb[1], aabb[2]],
                    [aabb[3], aabb[4], aabb[5]],
                ));
                (
                    BodyContent::Mesh(Arc::clone(&mesh)),
                    num_volumes as usize,
                    bounds,
                )
            }
        };
        bodies.push(Body {
            name,
            content,
            host_cell_index,
            first_cell,
            num_cells,
            allow_clipping,
            bounds,
            placements: vec![Some(placement)],
        });
    }

    // Each host's bodies are contiguous (sorted above).
    let mut i = 0;
    while i < bodies.len() {
        let host = bodies[i].host_cell_index;
        let count = bodies[i..]
            .iter()
            .take_while(|b| b.host_cell_index == host)
            .count();
        cells[host].body_role = Some(BodyRole::Host {
            first: i as u32,
            count: count as u32,
        });
        i += count;
    }
    Ok(Expanded {
        bodies,
        local_cells,
    })
}

/// Copy the member cells' ids (assigned by the geometry's validation) onto
/// the local cells of each CSG body.
pub(crate) fn sync_member_ids(bodies: &mut [Body], cells: &[Cell]) {
    for body in bodies {
        #[allow(irrefutable_let_patterns)]
        if let BodyContent::Csg(u) = &mut body.content {
            let u = Arc::make_mut(u);
            for (local, cell) in u.cells.iter_mut().enumerate() {
                cell.cell_id = cells[body.first_cell + local].cell_id;
            }
        }
    }
}

/// Install `layouts[c][b]`, body `b`'s placement in configuration `c`.
pub(crate) fn install_layouts(
    bodies: &mut [Body],
    layouts: &[Vec<Option<Placement>>],
) -> Result<(), String> {
    for (c, layout) in layouts.iter().enumerate() {
        if layout.len() != bodies.len() {
            return Err(format!(
                "configuration {c} places {} bodies, but the geometry has {}",
                layout.len(),
                bodies.len()
            ));
        }
    }
    for (b, body) in bodies.iter_mut().enumerate() {
        body.placements = layouts.iter().map(|layout| layout[b]).collect();
    }
    Ok(())
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f64; 3], b: [f64; 3]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12)
    }

    #[test]
    fn translation_moves_and_inverse_undoes() {
        let t = Placement::translation([1.0, -2.0, 3.0]).unwrap();
        assert!(close(t.apply([0.0, 0.0, 0.0]), [1.0, -2.0, 3.0]));
        assert!(close(
            t.inverse().apply(t.apply([4.0, 5.0, 6.0])),
            [4.0, 5.0, 6.0]
        ));
        assert!(close(t.to_local(t.apply([4.0, 5.0, 6.0])), [4.0, 5.0, 6.0]));
    }

    #[test]
    fn rotation_composes_with_translation() {
        // 90 degrees about z, then +10 in x.
        let r = Placement::new([
            [0.0, -1.0, 0.0, 10.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        .unwrap();
        assert!(close(r.apply([1.0, 0.0, 0.0]), [10.0, 1.0, 0.0]));
        assert!(close(r.inverse().apply([10.0, 1.0, 0.0]), [1.0, 0.0, 0.0]));
        assert!(close(r.to_local([10.0, 1.0, 0.0]), [1.0, 0.0, 0.0]));
        assert!(close(r.to_local_dir([0.0, 1.0, 0.0]), [1.0, 0.0, 0.0]));
        // Moving from placement r to placement t is t . r^-1.
        let t = Placement::translation([0.0, 0.0, 5.0]).unwrap();
        assert!(close(
            t.after(&r.inverse()).apply([10.0, 1.0, 0.0]),
            [1.0, 0.0, 5.0]
        ));
        assert_eq!(
            Placement::IDENTITY.after(&Placement::IDENTITY),
            Placement::IDENTITY
        );
    }

    #[test]
    fn euler_angles_match_the_matrix() {
        // 90 degrees about z maps local +x to world +y.
        let p = Placement::from_translation_rotation([1.0, 2.0, 3.0], [0.0, 0.0, 90.0]).unwrap();
        assert!(close(p.apply([1.0, 0.0, 0.0]), [1.0, 3.0, 3.0]));
        assert!(close(p.rotate([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]));
        assert!(Placement::new(p.matrix()).is_ok());
        assert_eq!(p.translation_part(), [1.0, 2.0, 3.0]);
        assert!(Placement::from_translation_rotation([f64::NAN, 0.0, 0.0], [0.0; 3]).is_err());
    }

    #[test]
    fn non_rigid_matrices_are_refused() {
        let scale = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert!(Placement::new(scale).unwrap_err().contains("orthonormal"));
        let mut mirror = scale;
        mirror[0][0] = -1.0;
        assert!(Placement::new(mirror).unwrap_err().contains("determinant"));
        let mut bad_row = Placement::IDENTITY.0.to_vec();
        bad_row.push([0.0, 0.0, 1.0, 1.0]);
        assert!(Placement::new(bad_row.try_into().unwrap())
            .unwrap_err()
            .contains("last row"));
        assert!(Placement::translation([f64::NAN, 0.0, 0.0]).is_err());
    }

    #[test]
    fn rays_enter_boxes_where_they_should() {
        let bx = BoundingBox::new([0.0; 3], [1.0; 3]);
        assert_eq!(
            ray_box_entry(&bx, [-1.0, 0.5, 0.5], [1.0, 0.0, 0.0]),
            Some(1.0)
        );
        assert_eq!(
            ray_box_entry(&bx, [0.5, 0.5, 0.5], [1.0, 0.0, 0.0]),
            Some(0.0)
        );
        assert_eq!(ray_box_entry(&bx, [-1.0, 2.0, 0.5], [1.0, 0.0, 0.0]), None);
        assert_eq!(ray_box_entry(&bx, [2.0, 0.5, 0.5], [1.0, 0.0, 0.0]), None);
    }

    #[cfg(feature = "mesh")]
    mod mesh {
        use super::super::*;

        const CUBE_ARROW: &str = "../yamt/tests/data/cube.arrow";

        fn cube_topology() -> yamt::MeshTopology {
            yamt::build_topology(yamt::read_arrow_mesh(std::path::Path::new(CUBE_ARROW)).unwrap())
                .unwrap()
        }

        #[test]
        fn cube_volume_is_closed() {
            let topo = cube_topology();
            assert!(volume_is_closed(&topo, 0));
        }

        #[test]
        fn holed_cube_is_not_closed() {
            let mut topo = cube_topology();
            // Drop the last triangle of the first surface: opens a hole.
            let range = topo.surface_tri_ranges[0].clone();
            assert!(range.end > range.start);
            topo.surface_tri_ranges[0] = range.start..(range.end - 1);
            assert!(!volume_is_closed(&topo, 0));
        }
    }
}
