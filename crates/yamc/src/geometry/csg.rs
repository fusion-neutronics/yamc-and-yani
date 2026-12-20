use crate::geometry::cell::{Cell, CellSerde};
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::Arc; // Used for surface deduplication
use yamc_geo::Bvh;
use yamc_materials::material::Material;

/// The most configurations a geometry can hold: a particle carries its
/// configuration index in 16 bits.
pub const MAX_CONFIGURATIONS: usize = u16::MAX as usize + 1;

/// Geometry is a collection of cells plus the materials they reference.
/// Each cell stores a `material_idx` into `materials`; the Vec layout is the
/// GPU-friendly representation needed by device-side transport kernels.
///
/// **Construction**: must go through [`Geometry::new`] -- that's the only
/// path that runs the validation pass (duplicate cell / material /
/// surface IDs, `material_idx` bounds, and the BVH build). The
/// `#[non_exhaustive]` attribute forbids struct-literal construction
/// from outside this crate, so external callers cannot accidentally
/// skip validation. (A latent duplicate-`surface_id` bug in
/// `examples/flux_example.rs` survived for some time precisely because
/// struct-literal construction bypassed the validator; this lock
/// prevents that bug class.)
/// Serialization goes via [`GeometrySerde`] -- only cells + materials.
/// The BVH is rebuilt from cell bounding boxes on `Geometry::new`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(into = "GeometrySerde", try_from = "GeometrySerde")]
#[non_exhaustive]
pub struct Geometry {
    pub cells: Vec<Cell>,
    /// Flat material store. `Cell.material_idx` is a slot index into this Vec.
    /// Callers are responsible for deduplication (one Arc per unique Material).
    pub materials: Vec<Arc<Material>>,
    /// Bodies placed in host cells (see [`crate::geometry::body`]), ordered
    /// by host. Each body's cells (CSG cells or mesh volumes) are flattened
    /// into `cells` as member cells; the entries here carry the body's local
    /// structure, its placement in each configuration and the host/member
    /// index mapping for the body-aware geometry queries.
    pub bodies: Vec<crate::geometry::body::Body>,
    /// Number of configurations: each gives every body a placement, or
    /// leaves it absent. 1 until [`Geometry::set_configurations`] sets more.
    n_configurations: usize,
    /// BVH over cell bounding boxes for O(log N) point-in-cell queries.
    /// Built once at `Geometry::new`; cells with non-finite bounding boxes
    /// (infinite half-spaces, complements without finite bounds, or empty
    /// regions) live in `bvh.unbounded` and are tested last. Member cells of
    /// bodies are excluded: point location finds their host cell spatially
    /// and resolves the bodies afterwards.
    pub bvh: Bvh,
    /// The geometry's vacuum-tagged surfaces (deduplicated), precomputed
    /// at `Geometry::new` for the Woodcock flight exit check.
    /// Rebuilt on deserialization via `GeometrySerde`, never
    /// serialized.
    pub(crate) vacuum_surfaces: Vec<Arc<crate::geo::Surface>>,
    /// Where a particle leaving through each periodic plane re-enters
    /// (see [`crate::geometry::periodic`]), worked out at `Geometry::new`.
    pub(crate) wraps: Vec<crate::geometry::periodic::Wrap>,
}

/// Lossy identity summary of a body for model fingerprinting
/// (combine_results). Mirrors the fingerprint-only serialization of
/// `MeshGeometry`: it distinguishes geometrically different bodies but
/// cannot reconstruct one, so deserializing a geometry with bodies fails
/// loudly. Lives outside the `mesh` feature gate so non-mesh builds
/// still reject such JSON instead of silently dropping the bodies.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BodyFingerprint {
    pub name: Option<String>,
    /// "csg" or "mesh".
    pub kind: String,
    pub host_cell_index: usize,
    pub first_cell: usize,
    pub num_cells: usize,
    pub allow_clipping: bool,
    /// The body's placement in each configuration (a 4x4 matrix), `None`
    /// where it is absent.
    pub placements: Vec<Option<[[f64; 4]; 4]>>,
    /// A CSG body's cells in its local frame.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cells: Vec<CellSerde>,
    /// A mesh body's topology and tracking inputs, without the BVHs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_digest: Option<String>,
    /// The mesh bounding box, and each volume's measure and material name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_aabb: Option<[f64; 6]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub volume_measures: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub volume_materials: Vec<Option<String>>,
}

impl From<&crate::geometry::body::Body> for BodyFingerprint {
    fn from(body: &crate::geometry::body::Body) -> Self {
        use crate::geometry::body::BodyContent;
        let mut fp = BodyFingerprint {
            name: body.name.clone(),
            kind: body.kind().to_string(),
            host_cell_index: body.host_cell_index,
            first_cell: body.first_cell,
            num_cells: body.num_cells,
            allow_clipping: body.allow_clipping,
            placements: body
                .placements()
                .iter()
                .map(|p| p.map(|p| p.matrix()))
                .collect(),
            cells: Vec::new(),
            mesh_digest: None,
            global_aabb: None,
            volume_measures: Vec::new(),
            volume_materials: Vec::new(),
        };
        match &body.content {
            BodyContent::Csg(u) => {
                fp.cells = u.cells.iter().cloned().map(CellSerde::from).collect();
            }
            #[cfg(feature = "mesh")]
            BodyContent::Mesh(m) => {
                let topo = &m.topology;
                fp.mesh_digest = Some(super::mesh::mesh_digest(m));
                fp.global_aabb = Some(topo.global_aabb);
                fp.volume_measures = topo.volume_measures.clone();
                fp.volume_materials = (0..topo.num_volumes)
                    .map(|v| m.material_name(v).map(|n| n.to_string()))
                    .collect();
            }
        }
        fp
    }
}

/// On-disk shape of [`Geometry`]. Materials are stored by value (each
/// `Arc` is serialized once via serde's `rc` feature); the BVH is
/// rebuilt by `Geometry::new` on load. Bodies serialize only a
/// fingerprint summary, so a geometry with bodies cannot be deserialized.
///
/// Cells are held in their on-disk form so that loading can restore the
/// sharing of surfaces between cells (see [`crate::geo::SurfaceInterner`])
/// before each cell builds its caches from its region.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct GeometrySerde {
    pub cells: Vec<CellSerde>,
    pub materials: Vec<Arc<Material>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bodies: Vec<BodyFingerprint>,
}

impl From<Geometry> for GeometrySerde {
    fn from(g: Geometry) -> Self {
        Self {
            cells: g.cells.into_iter().map(CellSerde::from).collect(),
            materials: g.materials,
            bodies: g.bodies.iter().map(BodyFingerprint::from).collect(),
        }
    }
}

impl TryFrom<GeometrySerde> for Geometry {
    type Error = String;
    fn try_from(s: GeometrySerde) -> Result<Self, Self::Error> {
        if !s.bodies.is_empty() {
            return Err("a geometry with bodies (Cell(bodies=...)) cannot be \
                 deserialized from JSON: bodies serialize only a lossy fingerprint \
                 summary, not a reconstructable form"
                .to_string());
        }
        // Each `Arc<Surface>` occurrence comes back from JSON as its own
        // copy. Re-share them before the cells cache their surfaces, so a
        // surface shared between cells stays one surface (and its explicit
        // `surface_id` does not read as a duplicate in `Geometry::new`).
        let mut interner = crate::geo::SurfaceInterner::default();
        let mut cells = Vec::with_capacity(s.cells.len());
        for mut spec in s.cells {
            interner.share(&mut spec.region)?;
            cells.push(Cell::from(spec));
        }
        Geometry::new(cells, s.materials)
    }
}

/// True for a member cell of a body; such cells are excluded from the
/// point-location BVH because point location finds their host cell
/// spatially and resolves the bodies.
fn is_body_member(cell: &Cell) -> bool {
    matches!(
        cell.body_role,
        Some(crate::geometry::body::BodyRole::Member { .. })
    )
}

/// How a message names an implicit surface: by its name or id, else by
/// its formula (shortened if long).
fn describe_implicit(surface: &crate::geo::Surface) -> String {
    match (&surface.name, surface.surface_id, &surface.kind) {
        (Some(name), _, _) => format!("ImplicitSurface '{name}'"),
        (None, Some(id), _) => format!("ImplicitSurface {id}"),
        (None, None, crate::geo::SurfaceKind::Implicit { formula }) => {
            format!("ImplicitSurface('{}')", formula.brief())
        }
        (None, None, kind) => kind.name().to_string(),
    }
}

impl Geometry {
    /// Create a new geometry with validation and auto-assignment of IDs.
    ///
    /// Cells without an ID are assigned the next free one. A material without
    /// one (built in Rust, or loaded from a model file that had none) is given
    /// a fresh id from the process-wide allocator, in slot order, so it cannot
    /// repeat the id of any other material in the process. Explicitly set IDs
    /// are preserved; duplicates are still an error. Every `cell.material_idx`
    /// must be either `None` or a valid index into `materials`.
    pub fn new(cells: Vec<Cell>, materials: Vec<Arc<Material>>) -> Result<Self, String> {
        // Fail fast on cells recycled from a geometry with bodies: their
        // body roles reference bodies this geometry does not have, so the
        // bodies would silently vanish (member cells share the host's
        // region and are shadowed by it) or the queries would index a
        // missing body.
        if cells.iter().any(|c| c.in_body()) {
            return Err(
                "cells taken from a geometry with bodies cannot seed a new geometry: \
                 the bodies are not carried by the cells. Rebuild the host cell with \
                 Geometry::new_with_bodies (Python: Cell(bodies=...))"
                    .to_string(),
            );
        }
        let n_user_materials = materials.len();
        let (cells, materials, bvh, vacuum_surfaces, wraps) =
            Self::validate_and_index(cells, materials, n_user_materials, &[])?;
        Ok(Geometry {
            cells,
            materials,
            bodies: Vec::new(),
            n_configurations: 1,
            bvh,
            vacuum_surfaces,
            wraps,
        })
    }

    /// Create a geometry with bodies placed in some of its cells (see
    /// [`crate::geometry::body`]). Each body's cells (CSG cells or mesh
    /// volumes) are appended to the cell list as member cells (IDs
    /// auto-assigned after the user's cells where they have none) and a mesh
    /// body's materials join the flat material store; the host cell's own
    /// material fills the space around its bodies. Runs the same validation
    /// as [`Geometry::new`] plus the body checks (bounded cells and own
    /// transmitting surfaces for CSG bodies, watertightness for mesh bodies,
    /// containment in the host unless `allow_clipping`, and no overlap
    /// between bodies of one host). The geometry has one configuration,
    /// with each body at the placement its spec gives.
    pub fn new_with_bodies(
        mut cells: Vec<Cell>,
        mut materials: Vec<Arc<Material>>,
        bodies: Vec<crate::geometry::body::BodySpec>,
    ) -> Result<Self, String> {
        if cells.iter().any(|c| c.in_body()) {
            return Err(
                "cells taken from a geometry with bodies cannot seed a new geometry: \
                 the bodies are not carried by the cells"
                    .to_string(),
            );
        }
        let n_user_materials = materials.len();
        let expanded = crate::geometry::body::expand_bodies(&mut cells, &mut materials, bodies)?;
        let (cells, materials, bvh, vacuum_surfaces, wraps) =
            Self::validate_and_index(cells, materials, n_user_materials, &expanded.local_cells)?;
        let mut bodies = expanded.bodies;
        crate::geometry::body::sync_member_ids(&mut bodies, &cells);
        crate::geometry::body::check_configuration(&bodies, &cells, 0)?;
        Ok(Geometry {
            cells,
            materials,
            bodies,
            n_configurations: 1,
            bvh,
            vacuum_surfaces,
            wraps,
        })
    }

    /// Give every body its placement in each configuration: `layouts[c][b]`
    /// is body `b`'s placement in configuration `c`, `None` where the body is
    /// absent. Replaces every configuration, 0 included. Checks each
    /// configuration as construction does (containment unless
    /// `allow_clipping`, no overlap between bodies of one host) and leaves
    /// the geometry unchanged if one fails. A geometry without bodies takes
    /// any number of empty layouts (its configurations then differ only in
    /// what the caller attaches to them, a source say).
    pub fn set_configurations(
        &mut self,
        layouts: Vec<Vec<Option<crate::geometry::body::Placement>>>,
    ) -> Result<(), String> {
        if layouts.is_empty() {
            return Err("a geometry needs at least one configuration".to_string());
        }
        if layouts.len() > MAX_CONFIGURATIONS {
            return Err(format!(
                "{} configurations requested; at most {MAX_CONFIGURATIONS} are supported",
                layouts.len()
            ));
        }
        let mut bodies = self.bodies.clone();
        crate::geometry::body::install_layouts(&mut bodies, &layouts)?;
        for c in 0..layouts.len() {
            crate::geometry::body::check_configuration(&bodies, &self.cells, c)?;
        }
        self.bodies = bodies;
        self.n_configurations = layouts.len();
        Ok(())
    }

    /// Number of configurations (see [`Geometry::set_configurations`]).
    pub fn n_configurations(&self) -> usize {
        self.n_configurations
    }

    /// Index into [`Geometry::bodies`] of the body named `name`.
    pub fn body_index(&self, name: &str) -> Option<usize> {
        self.bodies
            .iter()
            .position(|b| b.name.as_deref() == Some(name))
    }

    /// The host cell of a cell taking part in a body (the cell itself for a
    /// host), `None` for an ordinary cell.
    #[inline]
    pub fn body_host_of(&self, cell_index: usize) -> Option<usize> {
        use crate::geometry::body::BodyRole;
        match self.cells[cell_index].body_role? {
            BodyRole::Host { .. } => Some(cell_index),
            BodyRole::Member { body, .. } => Some(self.bodies[body as usize].host_cell_index),
        }
    }

    /// Shared validation + index construction behind [`Geometry::new`]
    /// and [`Geometry::new_with_bodies`]. Materials at index
    /// `n_user_materials` and beyond were appended by a mesh body: a
    /// material that is also the user's, is in more than one body, or was
    /// given to one mesh as several copies legitimately repeats an ID there
    /// (body expansion has already vetted genuine collisions), so the
    /// duplicate-ID error applies only to the user's own materials.
    /// `local_cells` are the cells of CSG bodies in their own frames: their
    /// surfaces take part in the surface checks.
    #[allow(clippy::type_complexity)]
    fn validate_and_index(
        mut cells: Vec<Cell>,
        mut materials: Vec<Arc<Material>>,
        n_user_materials: usize,
        local_cells: &[Cell],
    ) -> Result<
        (
            Vec<Cell>,
            Vec<Arc<Material>>,
            Bvh,
            Vec<Arc<crate::geo::Surface>>,
            Vec<crate::geometry::periodic::Wrap>,
        ),
        String,
    > {
        // --- Validate material_idx bounds ---------------------------------------
        for cell in &cells {
            if let Some(idx) = cell.material_idx
                && (idx as usize) >= materials.len()
            {
                return Err(format!(
                    "Cell material_idx {idx} out of bounds (materials.len() = {})",
                    materials.len()
                ));
            }
        }

        // --- Auto-assign cell IDs ------------------------------------------------
        let mut used_cell_ids: HashSet<u32> = HashSet::new();
        for cell in &cells {
            if let Some(id) = cell.cell_id
                && !used_cell_ids.insert(id)
            {
                return Err(format!(
                    "Duplicate cell_id {id} found. All cell IDs must be unique."
                ));
            }
        }
        let mut next_cell_id: u32 = used_cell_ids.iter().copied().max().map_or(1, |m| m + 1);
        for cell in &mut cells {
            if cell.cell_id.is_none() {
                while used_cell_ids.contains(&next_cell_id) {
                    next_cell_id += 1;
                }
                cell.cell_id = Some(next_cell_id);
                used_cell_ids.insert(next_cell_id);
                next_cell_id += 1;
            }
        }

        // --- Cells bounding their unbounded implicit surfaces --------------------
        // An implicit surface with no bounding box (a periodic formula or a
        // plane, say) can be crossed anywhere along a ray, and its formula
        // is checked only within WORLD of the origin, so a cell using it
        // must be bounded by its region, within WORLD, for the surface's
        // searches to end there.
        for cell in cells.iter().chain(local_cells) {
            let unbounded = cell.cached_surfaces.iter().find(|(s, _)| {
                matches!(&s.kind, crate::geo::SurfaceKind::Implicit { formula }
                    if formula.bounding_box().is_none())
            });
            let Some((surface, _)) = unbounded else {
                continue;
            };
            let bx = cell.region.bounding_box();
            let world = crate::geo::ImplicitFormula::WORLD;
            let fix = if !bx.is_finite() {
                "the cell's region is not bounded either. Intersect it with a bounded \
                 region (a box of planes, say), so the surface's crossings are looked \
                 for only there"
                    .to_string()
            } else if bx
                .lower_left
                .iter()
                .chain(&bx.upper_right)
                .any(|v| v.abs() > world)
            {
                format!(
                    "the cell's region reaches beyond {world} cm of the origin, where \
                     the formula is checked. Keep the region within [-{world}, {world}] \
                     cm on each axis"
                )
            } else {
                continue;
            };
            return Err(format!(
                "Cell {} uses {}, which has no bounding box (none could be proved from \
                 its formula), and {fix}.",
                cell.cell_id.map_or("?".to_string(), |id| id.to_string()),
                describe_implicit(surface)
            ));
        }

        // --- Material IDs --------------------------------------------------------
        let mut used_material_ids: HashSet<u32> = HashSet::new();
        for (idx, material_arc) in materials.iter().enumerate() {
            if let Some(id) = material_arc.get_material_id()
                && !used_material_ids.insert(id)
                && idx < n_user_materials
            {
                return Err(format!(
                    "Duplicate material_id {id} found. All material IDs must be unique."
                ));
            }
        }
        // The allocator never hands out an id already set on a material, so
        // these cannot collide with the ones checked above.
        for material_arc in &mut materials {
            if material_arc.get_material_id().is_none() {
                Arc::make_mut(material_arc).assign_material_id(None)?;
            }
        }

        // --- Validate surface IDs ------------------------------------------------
        let mut unique_surface_ptrs = HashSet::new();
        let mut unique_surfaces = Vec::new();

        for cell in cells.iter().chain(local_cells) {
            let surfaces = cell.region.surfaces_with_sense();
            for (surface, _sense) in surfaces {
                let ptr = Arc::as_ptr(&surface);
                if unique_surface_ptrs.insert(ptr) {
                    unique_surfaces.push(surface);
                }
            }
        }

        let mut used_surface_ids = HashSet::new();
        for surface in &unique_surfaces {
            if let Some(id) = surface.surface_id
                && !used_surface_ids.insert(id)
            {
                return Err(format!(
                    "Duplicate surface_id {id} found. All surface IDs must be unique."
                ));
            }
        }
        // Transport finds a reflective surface among its cell's surfaces by
        // id, to take its normal where a particle meets it.
        if unique_surfaces
            .iter()
            .any(|s| s.boundary == crate::geo::BoundaryType::Reflective && s.surface_id.is_none())
        {
            return Err("a reflective surface needs a surface_id".to_string());
        }

        // --- Exact volumes -----------------------------------------------------
        // A cell with no volume given takes its exact one where its region
        // has a proven closed form, and a material with no volume takes the
        // total of its cells' once every cell holding it has one, so a
        // transmutable material in such cells needs no volume calculation.
        for cell in cells.iter_mut().filter(|c| c.volume.is_none()) {
            cell.volume = cell.exact_volume();
        }
        for (slot, material) in materials.iter_mut().enumerate() {
            if material.volume.is_some() {
                continue;
            }
            let held: Option<Vec<f64>> = cells
                .iter()
                .filter(|c| c.material_idx == Some(slot as u32))
                .map(|c| c.volume)
                .collect();
            if let Some(held) = held.filter(|v| !v.is_empty()) {
                let mut m = (**material).clone();
                m.volume = Some(held.iter().sum());
                *material = Arc::new(m);
            }
        }

        // --- Build BVH over cell bounding boxes ---------------------------------
        let items: Vec<(u32, yamc_geo::BoundingBox)> = cells
            .iter()
            .enumerate()
            .filter(|(_, c)| !is_body_member(c))
            .map(|(i, c)| (i as u32, c.region.bounding_box()))
            .collect();
        let bvh = Bvh::build(&items);

        // Vacuum surfaces, from the deduplicated set above: the Woodcock
        // flight exit check tests each flight only against
        // these few surfaces.
        let vacuum_surfaces: Vec<Arc<crate::geo::Surface>> = unique_surfaces
            .iter()
            .filter(|s| s.boundary == crate::geo::BoundaryType::Vacuum)
            .cloned()
            .collect();

        let wraps = crate::geometry::periodic::pair_periodic(&cells)?;

        Ok((cells, materials, bvh, vacuum_surfaces, wraps))
    }

    /// True when any cell of this geometry hosts a body. Used by the
    /// backends that cannot see bodies (GPU kernel, Woodcock/hybrid delta
    /// tracking) to reject the model up front.
    pub fn has_bodies(&self) -> bool {
        !self.bodies.is_empty()
    }

    /// How cell `cell_index` moves when the geometry goes from configuration
    /// `from` to configuration `to` (see [`Motion`](crate::geometry::body::Motion)).
    pub fn motion(
        &self,
        cell_index: usize,
        from: usize,
        to: usize,
    ) -> crate::geometry::body::Motion {
        use crate::geometry::body::{BodyRole, Motion};
        let Some(BodyRole::Member { body, .. }) = self.cells[cell_index].body_role else {
            return Motion::Fixed;
        };
        let body = &self.bodies[body as usize];
        match (body.placement(from), body.placement(to)) {
            (Some(a), Some(b)) if a == b => Motion::Fixed,
            (Some(a), Some(b)) => Motion::Rigid(b.after(&a.inverse())),
            _ => Motion::Absent,
        }
    }

    /// A box holding every point of cell `cell_index` in configuration
    /// `config`, `None` when the cell is not there (its body is taken out).
    /// A body's cell gets its own bounds, placed, rather than its host's.
    pub fn cell_bounds_in(
        &self,
        cell_index: usize,
        config: usize,
    ) -> Option<crate::geo::BoundingBox> {
        use crate::geometry::body::{BodyContent, BodyRole};
        let cell = &self.cells[cell_index];
        let region = cell.region.bounding_box();
        let Some(BodyRole::Member { body, local }) = cell.body_role else {
            return Some(region);
        };
        let body = &self.bodies[body as usize];
        let placement = body.placement(config)?;
        let local_box = match &body.content {
            BodyContent::Csg(u) => u.cells[local as usize]
                .region
                .bounding_box()
                .intersection(body.local_bounds()),
            #[cfg(feature = "mesh")]
            BodyContent::Mesh(_) => body.local_bounds().clone(),
        };
        let mut placed = crate::geo::BoundingBox::new([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for corner in 0..8 {
            let c = std::array::from_fn(|k| {
                if corner >> k & 1 == 0 {
                    local_box.lower_left[k]
                } else {
                    local_box.upper_right[k]
                }
            });
            let p = placement.apply(c);
            placed.expand_to_include(&crate::geo::BoundingBox::new(p, p));
        }
        // The proxy cell's region is the host's, which clips the body.
        Some(placed.intersection(&region))
    }

    /// Refine a spatially-located cell through its bodies: when
    /// `cell_index` hosts bodies, a point inside a body present in
    /// configuration `config` maps to the member cell holding it; anywhere
    /// else it stays with the host. No-op for ordinary cells.
    #[inline]
    pub(crate) fn resolve_bodies_at(
        &self,
        cell_index: usize,
        point: (f64, f64, f64),
        config: usize,
    ) -> usize {
        if self.bodies.is_empty() {
            return cell_index;
        }
        if let Some(crate::geometry::body::BodyRole::Host { first, count }) =
            self.cells[cell_index].body_role
        {
            let p = [point.0, point.1, point.2];
            for body in &self.bodies[first as usize..(first + count) as usize] {
                if let Some(member) = body.locate(p, config) {
                    return member;
                }
            }
        }
        cell_index
    }

    /// Find the closest boundary crossing from a position along a
    /// direction, in configuration 0 (see
    /// [`Geometry::closest_boundary_within`]).
    pub fn closest_boundary(
        &self,
        cell_index: usize,
        position: [f64; 3],
        direction: [f64; 3],
        on_surface: Option<crate::geometry::backend::OnSurface>,
    ) -> Option<crate::geometry::backend::BoundaryHit> {
        self.closest_boundary_within(
            cell_index,
            position,
            direction,
            on_surface,
            f64::INFINITY,
            0,
        )
    }

    /// Find the closest boundary crossing from a position along a
    /// direction, in configuration `config`, capped as in
    /// [`Cell::closest_surface_within`]. For an ordinary cell this is the
    /// nearest intersection with the cell's own surfaces. For a host it is
    /// the nearer of that exit and the entry into each body present; for a
    /// member of a body, the nearer of the host's exit and the member's own
    /// exit in the body frame (min-of-two-boundary-systems). Crossing a body
    /// surface switches between the body's cells and the host within the
    /// host region, while the host's surfaces always exit to the neighbour
    /// cell, clipping any protruding body. Body surfaces always transmit.
    /// `on_surface` is the surface the particle has just crossed, if any.
    #[inline]
    pub fn closest_boundary_within(
        &self,
        cell_index: usize,
        position: [f64; 3],
        direction: [f64; 3],
        on_surface: Option<crate::geometry::backend::OnSurface>,
        cap: f64,
        config: usize,
    ) -> Option<crate::geometry::backend::BoundaryHit> {
        use crate::geometry::backend::BoundaryHit;
        let cell = &self.cells[cell_index];
        let csg_hit = cell
            .closest_surface_within(position, direction, on_surface, cap)
            .map(|(boundary, dist, surf_id)| BoundaryHit {
                distance: dist,
                boundary,
                next_cell_index: None,
                surface_id: surf_id,
                relocate_triangle: None,
            });
        match cell.body_role {
            None => csg_hit,
            Some(role) => {
                self.body_boundary(role, csg_hit, position, direction, on_surface, cap, config)
            }
        }
    }

    /// The body half of [`Geometry::closest_boundary_within`].
    #[allow(clippy::too_many_arguments)]
    fn body_boundary(
        &self,
        role: crate::geometry::body::BodyRole,
        csg_hit: Option<crate::geometry::backend::BoundaryHit>,
        position: [f64; 3],
        direction: [f64; 3],
        on_surface: Option<crate::geometry::backend::OnSurface>,
        cap: f64,
        config: usize,
    ) -> Option<crate::geometry::backend::BoundaryHit> {
        use crate::geometry::body::BodyRole;
        // A body crossing must beat the host's exit by more than the
        // transport crossing nudge (SURFACE_TOLERANCE, 1e-8). For a body
        // surface coincident with the host boundary (a body touching its
        // container) the two distances differ only by float noise; letting
        // the body win there would step the particle past BOTH surfaces while
        // a topological next_cell_index still says host or member, stranding
        // it outside the region (and turning a vacuum boundary into a silent
        // kill). Within the margin the host surface wins and clips, which
        // also handles protruding bodies.
        const CROSSING_MARGIN: f64 = 1e-8;
        let csg_dist = csg_hit.as_ref().map_or(f64::INFINITY, |h| h.distance);
        match role {
            BodyRole::Host { first, count } => {
                // Bodies whose box the ray reaches only beyond the host's
                // exit, or beyond `cap` when the host's exit stands in, cannot
                // be crossed first.
                let cull = if csg_hit.is_some() {
                    cap
                } else {
                    f64::INFINITY
                };
                let mut best_dist = csg_dist;
                let mut best = None;
                for body in &self.bodies[first as usize..(first + count) as usize] {
                    if let Some(hit) = body.entry(
                        position,
                        direction,
                        on_surface,
                        cap,
                        best_dist.min(cull),
                        config,
                    ) && hit.distance + CROSSING_MARGIN < best_dist
                    {
                        best_dist = hit.distance;
                        best = Some(hit);
                    }
                }
                best.or(csg_hit)
            }
            BodyRole::Member { body, local } => {
                match self.bodies[body as usize]
                    .member_exit(local, position, direction, on_surface, cap, config)
                {
                    Some(hit) if hit.distance + CROSSING_MARGIN < csg_dist => Some(hit),
                    _ => csg_hit,
                }
            }
        }
    }

    /// Work out the cell beyond a crossing out of a mesh body's solid that
    /// [`Geometry::closest_boundary_within`] deferred: a solid of a mesh made
    /// without imprinting, left through a surface facing the implicit
    /// complement. No-op otherwise.
    #[cfg_attr(not(feature = "mesh"), allow(unused_variables))]
    pub(crate) fn resolve_body_crossing(
        &self,
        cell_index: usize,
        hit: &mut crate::geometry::backend::BoundaryHit,
        position: [f64; 3],
        direction: [f64; 3],
        config: usize,
    ) {
        let Some(tri) = hit.relocate_triangle.take() else {
            return;
        };
        #[cfg(feature = "mesh")]
        if let Some(crate::geometry::body::BodyRole::Member { body, local }) =
            self.cells[cell_index].body_role
        {
            let x = [
                position[0] + hit.distance * direction[0],
                position[1] + hit.distance * direction[1],
                position[2] + hit.distance * direction[2],
            ];
            hit.next_cell_index =
                self.bodies[body as usize].relocate(local, tri, x, direction, config);
        }
    }

    /// Spatial tracking verification for mesh bodies: before accepting a
    /// crossing from a cell taking part in a mesh body, check that no mesh
    /// surface foreign to the current volume lies strictly inside the
    /// accepted segment. Always false for ordinary cells and CSG bodies,
    /// whose tracking re-locates spatially anyway.
    pub(crate) fn crossing_blocked(
        &self,
        cell_index: usize,
        origin: [f64; 3],
        direction: [f64; 3],
        t_max: f64,
        config: usize,
    ) -> bool {
        use crate::geometry::body::BodyRole;
        if self.bodies.is_empty() {
            return false;
        }
        match self.cells[cell_index].body_role {
            Some(BodyRole::Host { first, count }) => self.bodies
                [first as usize..(first + count) as usize]
                .iter()
                .any(|b| b.segment_blocked(None, origin, direction, t_max, config)),
            Some(BodyRole::Member { body, local }) => self.bodies[body as usize].segment_blocked(
                Some(local),
                origin,
                direction,
                t_max,
                config,
            ),
            None => false,
        }
    }

    /// The geometry's vacuum-tagged surfaces (deduplicated), for the
    /// Woodcock flight exit check.
    pub(crate) fn vacuum_surfaces(&self) -> &[Arc<crate::geo::Surface>] {
        &self.vacuum_surfaces
    }

    /// Return the material for a cell, or `None` for void cells.
    #[inline]
    pub fn material_for(&self, cell: &Cell) -> Option<&Arc<Material>> {
        cell.material_idx
            .and_then(|i| self.materials.get(i as usize))
    }

    /// Find the first cell containing the given point in configuration 0,
    /// or None if not found. Uses the BVH for O(log N) descent; falls back
    /// to unbounded cells.
    pub fn find_cell(&self, point: (f64, f64, f64)) -> Option<&Cell> {
        self.find_cell_index(point).map(|i| &self.cells[i])
    }

    /// Find the index of the first cell containing the given point in
    /// configuration 0 (see [`Geometry::find_cell_index_in`]).
    pub fn find_cell_index(&self, point: (f64, f64, f64)) -> Option<usize> {
        self.find_cell_index_in(point, 0)
    }

    /// Find the index of the first cell containing the given point in
    /// configuration `config`, or None if not found. Uses the BVH built at
    /// `Geometry::new` for O(log N) descent; cells with non-finite bounding
    /// boxes are tested afterwards. A host cell resolves to the member of
    /// the body present there that holds the point.
    pub fn find_cell_index_in(&self, point: (f64, f64, f64), config: usize) -> Option<usize> {
        let p = [point.0, point.1, point.2];
        self.bvh
            .find(p, |idx| self.cells[idx as usize].contains(point))
            .map(|i| self.resolve_bodies_at(i as usize, point, config))
    }

    /// Every cell located by point search (not a body's member cells)
    /// whose region holds `point`, into `out`: more than one where cells
    /// overlap.
    pub fn cells_containing(&self, point: (f64, f64, f64), out: &mut Vec<usize>) {
        out.clear();
        self.bvh.find([point.0, point.1, point.2], |idx| {
            if self.cells[idx as usize].contains(point) {
                out.push(idx as usize);
            }
            false
        });
    }

    /// Whether point search finds cell `index` itself (a body's member
    /// cells are found through their host).
    pub fn in_bvh(&self, index: usize) -> bool {
        !is_body_member(&self.cells[index])
    }

    /// Compute the bounding box of the entire geometry (enclosing all cells' regions)
    pub fn bounding_box(&self) -> crate::geo::BoundingBox {
        let mut bbox_opt: Option<crate::geo::BoundingBox> = None;
        for cell in &self.cells {
            let cell_bbox = cell.region.bounding_box();
            match &mut bbox_opt {
                None => bbox_opt = Some(cell_bbox),
                Some(b) => b.expand_to_include(&cell_bbox),
            }
        }
        bbox_opt.unwrap_or_else(|| {
            crate::geo::BoundingBox::new([f64::INFINITY; 3], [f64::NEG_INFINITY; 3])
        })
    }

    /// Generate 2D maps of cell IDs and material IDs for a slice through the geometry.
    ///
    /// # Arguments
    /// * `origin` - Center point of the plot (x, y, z)
    /// * `width` - Width of the plot in each basis direction (width_h, width_v)
    /// * `pixels` - Number of pixels in each direction (pixels_h, pixels_v)
    /// * `basis` - The plane to slice: "xy", "xz", or "yz"
    ///
    /// # Returns
    /// A tuple of (cell_ids, material_ids) where each is a `Vec<Vec<i32>>`.
    /// - The outer Vec corresponds to the vertical axis (y for "xy", z for "xz"/"yz")
    /// - The inner Vec corresponds to the horizontal axis (x for "xy"/"xz", y for "yz")
    /// - A value of -1 indicates no cell was found at that location
    /// - Material ID is -1 for void cells (cells without materials)
    pub fn sample_slice(
        &self,
        origin: (f64, f64, f64),
        width: (f64, f64),
        pixels: (usize, usize),
        basis: &str,
    ) -> (Vec<Vec<i32>>, Vec<Vec<i32>>) {
        let (pixels_h, pixels_v) = pixels;
        let (width_h, width_v) = width;

        // Calculate lower-left corner from origin and width
        let half_width_h = width_h / 2.0;
        let half_width_v = width_v / 2.0;

        // Create coordinate arrays centered on origin
        let h_vals: Vec<f64> = (0..pixels_h)
            .map(|i| {
                if pixels_h > 1 {
                    -half_width_h + width_h * (i as f64) / ((pixels_h - 1) as f64)
                } else {
                    0.0
                }
            })
            .collect();

        let v_vals: Vec<f64> = (0..pixels_v)
            .map(|i| {
                if pixels_v > 1 {
                    -half_width_v + width_v * (i as f64) / ((pixels_v - 1) as f64)
                } else {
                    0.0
                }
            })
            .collect();

        // Basis code: 0=xy, 1=xz, 2=yz; anything else yields all-(-1) grids,
        // matching the previous behavior of `_ => continue`.
        let basis_code: i32 = match basis {
            "xy" => 0,
            "xz" => 1,
            "yz" => 2,
            _ => {
                return (
                    vec![vec![-1i32; pixels_h]; pixels_v],
                    vec![vec![-1i32; pixels_h]; pixels_v],
                );
            }
        };

        // Fill the grid row-by-row in parallel. Each row is independent
        // (pure reads on &self, disjoint output Vecs).
        let (cell_ids, material_ids): (Vec<Vec<i32>>, Vec<Vec<i32>>) = v_vals
            .par_iter()
            .map(|&v| {
                let mut row_cells = vec![-1i32; pixels_h];
                let mut row_materials = vec![-1i32; pixels_h];
                for (j, &h) in h_vals.iter().enumerate() {
                    let point = match basis_code {
                        0 => (origin.0 + h, origin.1 + v, origin.2),
                        1 => (origin.0 + h, origin.1, origin.2 + v),
                        _ => (origin.0, origin.1 + h, origin.2 + v),
                    };
                    if let Some(cell) = self.find_cell(point) {
                        row_cells[j] = cell.cell_id.map(|id| id as i32).unwrap_or(-1);
                        row_materials[j] = cell
                            .material_idx
                            .and_then(|mi| self.materials.get(mi as usize))
                            .and_then(|m| m.get_material_id())
                            .map(|id| id as i32)
                            .unwrap_or(-1);
                    }
                }
                (row_cells, row_materials)
            })
            .unzip();

        (cell_ids, material_ids)
    }
}
