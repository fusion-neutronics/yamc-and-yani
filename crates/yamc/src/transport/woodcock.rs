//! Woodcock (delta-tracking) flight helpers: vacuum-exit distance, geometry
//! exit clipping, and mesh track-length scoring/eligibility along flights.

use super::scoring::event_at;
use super::*;
use yamc_tallies::tally::Track;

/// Whether a tally can be scored with the TRUE track-length estimator
/// along Woodcock flight segments, instead of the
/// collision-density equivalent.
///
/// Requirements, all checked once at run start:
/// - `Estimator::TrackLength` with a regular-mesh filter: the mesh DDA
///   walks a regular grid without any geometry knowledge, which is what
///   makes segment scoring possible under delta tracking at all.
/// - Only material-independent scores (flux): a delta flight crosses
///   cells the tracker never identifies, so cross-section responses
///   (heating, reaction rates, ...) cannot be resolved along the
///   segment. Those tallies keep the collision-density equivalent,
///   which evaluates the response at each delta-collision point where
///   the material IS known.
/// - No cell or material filters, for the same reason: the segment
///   spans unidentified cells.
pub(crate) fn woodcock_mesh_track_length_eligible(tally: &Tally) -> bool {
    let has_spatial_mesh = {
        #[cfg(feature = "mesh")]
        {
            // Regular/cylindrical meshes use the lazy DDA iterator;
            // unstructured meshes use the ray-based `get_bins_crossed`.
            // Both apportion a straight segment without any geometry
            // knowledge, which is what segment scoring under delta
            // tracking requires.
            tally.get_mesh_filter().is_some() || tally.get_unstructured_mesh_filter().is_some()
        }
        #[cfg(not(feature = "mesh"))]
        {
            tally.get_mesh_filter().is_some()
        }
    };
    tally.estimator == yamc_tallies::Estimator::TrackLength
        && has_spatial_mesh
        // Parts bin by the cell, which a segment here does not identify.
        && tally.mesh_parts.is_none()
        && tally
            .scores
            .iter()
            .all(|s| matches!(s, yamc_tallies::Score::Flux(_)))
        && !tally.filters.iter().any(|f| {
            matches!(
                f,
                yamc_tallies::filter::Filter::Cell(_) | yamc_tallies::filter::Filter::Material(_)
            )
        })
}

/// True track-length scoring for eligible mesh tallies over one Woodcock
/// flight segment `[particle.last_position, end_position]` of length
/// `flight_distance`. The mesh DDA (the same iterator surface tracking
/// uses) apportions the track length to every crossed voxel. Identical
/// for neutrons and photons, vacuum or material landing cells: by
/// eligibility the scores are material-independent, so the cell /
/// material / URR arguments are never consulted.
///
/// Segments are always fully inside the geometry: flights are truncated
/// at the first true vacuum exit by [`woodcock_flight_exit`],
/// and the leaking caller passes the clipped segment.
pub(super) fn score_woodcock_mesh_track_length(
    particle: &yamc_particle::particle::Particle,
    end_position: [f64; 3],
    flight_distance: f64,
    tallies: &[&Tally],
    eligible: &[bool],
    welford_worker: &mut yamc_tallies::welford::WelfordWorkerState,
) {
    let mut event = event_at(particle, None, None, None, None, None);
    event.position = end_position;
    let track = Track {
        length: flight_distance,
        start: particle.last_position,
        direction: particle.direction,
    };
    for (tally_idx, (tally, _)) in tallies
        .iter()
        .zip(eligible)
        .enumerate()
        .filter(|&(_, (_, &eligible))| eligible)
    {
        tally.score_track_length(
            &mut |bin, value| welford_worker.add_contribution(tally_idx, bin, value),
            &event,
            &track,
        );
    }
}

/// Distance from `start` along `direction` to the geometry exit, capped
/// at `max_distance`. Walks cell-to-cell with `closest_boundary` (a
/// delta flight can cross several cells before exiting, so a single
/// boundary query from the pre-flight cell is not enough).
///
/// Fallback path only: vacuum exits, CSG and mesh alike, are caught
/// pre-flight by [`woodcock_flight_exit`], so this fires just in
/// numerical corner cases, on leaking flights with eligible mesh tallies
/// present.
pub(super) fn distance_to_geometry_exit(
    geometry: &GeometryKind,
    neighbor_lists: &mut NeighborLists,
    mut cell_index: usize,
    start: [f64; 3],
    direction: [f64; 3],
    max_distance: f64,
) -> f64 {
    // Guard against pathological geometries; a real leak path crosses
    // far fewer cells than this.
    const MAX_STEPS: usize = 10_000;
    let mut traveled = 0.0;
    // The surface the walk has just crossed, moved SURFACE_TOLERANCE past.
    let mut on_surface: Option<OnSurface> = None;
    for _ in 0..MAX_STEPS {
        let pos = [
            start[0] + direction[0] * traveled,
            start[1] + direction[1] * traveled,
            start[2] + direction[2] * traveled,
        ];
        let Some(hit) = geometry.closest_boundary(cell_index, pos, direction, on_surface) else {
            // No boundary ahead along the ray, yet the landing point was
            // outside: a geometry gap. Keep only the distance confidently
            // walked inside (also avoids propagating an infinite
            // `max_distance` from a xi=0 flight into the mesh DDA).
            return traveled;
        };
        traveled += hit.distance + SURFACE_TOLERANCE;
        on_surface = hit.surface_id.map(|surface_id| OnSurface {
            surface_id,
            offset: SURFACE_TOLERANCE,
        });
        if traveled >= max_distance {
            return max_distance;
        }
        let next = [
            start[0] + direction[0] * traveled,
            start[1] + direction[1] * traveled,
            start[2] + direction[2] * traveled,
        ];
        match geometry.locate_cell(neighbor_lists, (next[0], next[1], next[2]), cell_index, 0) {
            Some(idx) => cell_index = idx,
            None => return traveled.min(max_distance),
        }
    }
    traveled.min(max_distance)
}

/// Distance along a Woodcock flight to the first TRUE geometry exit
/// through a vacuum surface, or `None` when the full flight stays
/// inside.
///
/// Delta tracking samples flights with no boundary checks, so without
/// this test a flight can tunnel through a vacuum boundary, cross
/// out-of-geometry space, and land in a disjoint body that surface
/// tracking could never reach. The check is cheap: only the geometry's
/// few precomputed vacuum surfaces are tested, not the cells, and each
/// search stops at the end of the flight or the nearest crossing found so
/// far (which keeps free-form surfaces' marches short). A crossing whose far
/// side is still inside defined geometry is NOT an exit and is skipped
/// -- e.g. another body's infinite vacuum-plane extension slicing
/// through the current body must not kill the flight -- so each
/// candidate is confirmed with one `find_cell` probe just past the
/// crossing. On a mesh the vacuum boundaries are triangles, one BVH
/// query over them per flight, and the first one met is the exit, unless
/// the flight leaves the mesh's bounding box for good first. Draws
/// no RNG and allocates nothing: non-leaking flight histories are
/// bit-identical with the check on, and this CPU function is the source
/// of truth for a future GPU port.
pub(super) fn woodcock_flight_exit(
    geometry: &GeometryKind,
    neighbor_lists: &mut NeighborLists,
    vacuum_surfaces: &[Arc<crate::geo::Surface>],
    pre_flight_cell_idx: usize,
    start: [f64; 3],
    direction: [f64; 3],
    d_flight: f64,
) -> Option<f64> {
    // A mesh's vacuum boundaries are triangles, not analytic surfaces, and
    // nothing lies beyond them: the first one the flight meets is its exit,
    // as is leaving the mesh's bounding box for good.
    #[cfg(feature = "mesh")]
    if let GeometryKind::Mesh(mesh) = geometry {
        return mesh.distance_to_exit(start, direction, d_flight);
    }
    if vacuum_surfaces.is_empty() {
        return None;
    }
    // Parity with `distance_to_geometry_exit`; a real flight crosses
    // far fewer vacuum-surface roots than this.
    const MAX_STEPS: usize = 10_000;
    let mut traveled = 0.0;
    let mut cell_hint = pre_flight_cell_idx;
    // Index of the vacuum surface the walk has just stepped
    // SURFACE_TOLERANCE past, whose crossing is then an exact root.
    let mut crossed: Option<usize> = None;
    for _ in 0..MAX_STEPS {
        let pos = [
            start[0] + direction[0] * traveled,
            start[1] + direction[1] * traveled,
            start[2] + direction[2] * traveled,
        ];
        // Nearest vacuum-surface root strictly ahead of `pos`, within the
        // flight. `distance_to_surface` already discards roots <= 1e-12
        // and parallel planes; the tolerance filter below also handles
        // particles born within epsilon of a boundary.
        let mut nearest: Option<(f64, usize)> = None;
        for (i, surface) in vacuum_surfaces.iter().enumerate() {
            let offset = (crossed == Some(i)).then_some(SURFACE_TOLERANCE);
            let cap = nearest.map_or(d_flight - traveled, |(n, _)| n);
            if let Some(t) = surface.distance_to_surface_capped(pos, direction, offset, cap)
                && t > SURFACE_TOLERANCE
                && nearest.is_none_or(|(n, _)| t < n)
            {
                nearest = Some((t, i));
            }
        }
        let (t, surface_index) = nearest?;
        let hit = traveled + t;
        if hit >= d_flight {
            // First candidate crossing is beyond the sampled flight.
            return None;
        }
        // Probe just past the crossing: outside the defined geometry
        // means a true exit; inside means the crossing was a closed
        // surface's near side or another body's surface extension --
        // advance past it and keep walking.
        let probe_dist = hit + SURFACE_TOLERANCE;
        let probe = [
            start[0] + direction[0] * probe_dist,
            start[1] + direction[1] * probe_dist,
            start[2] + direction[2] * probe_dist,
        ];
        match geometry.locate_cell(neighbor_lists, (probe[0], probe[1], probe[2]), cell_hint, 0) {
            None => return Some(hit),
            Some(idx) => {
                cell_hint = idx;
                traveled = probe_dist;
                crossed = Some(surface_index);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::{BoundaryType, HalfspaceType, Region, RegionExpr, Surface};
    use crate::geometry::cell::Cell;

    fn inside(surface: &Arc<Surface>) -> RegionExpr {
        RegionExpr::Halfspace(HalfspaceType::Below(surface.clone()))
    }

    /// Void shells of radius 1 (transmissive) and 3 (vacuum) about the origin,
    /// and a separate vacuum ball of radius 1 at x = 10.
    fn geometry() -> (GeometryKind, Vec<Arc<Surface>>) {
        let sphere = |x, r, id, boundary| {
            Arc::new(Surface::new_sphere(
                x,
                0.0,
                0.0,
                r,
                Some(id),
                Some(boundary),
            ))
        };
        let inner = sphere(0.0, 1.0, 1, BoundaryType::Transmission);
        let outer = sphere(0.0, 3.0, 2, BoundaryType::Vacuum);
        let far = sphere(10.0, 1.0, 3, BoundaryType::Vacuum);
        let shell = RegionExpr::Intersection(
            Box::new(RegionExpr::Halfspace(HalfspaceType::Above(inner.clone()))),
            Box::new(inside(&outer)),
        );
        let cells = [inside(&inner), shell, inside(&far)]
            .into_iter()
            .enumerate()
            .map(|(i, expr)| Cell::new(Some(i as u32 + 1), Region { expr }, None, None))
            .collect();
        let geometry = crate::geometry::Geometry::new(cells, Vec::new()).unwrap();
        (GeometryKind::Csg(geometry), vec![outer, far])
    }

    #[test]
    fn a_flight_exits_at_the_first_vacuum_surface_with_nothing_beyond() {
        let (geometry, vacuum) = geometry();
        let mut lists = NeighborLists::new(3);
        let mut exit = |start, direction, d| {
            woodcock_flight_exit(&geometry, &mut lists, &vacuum, 0, start, direction, d)
        };
        let x = [1.0, 0.0, 0.0];
        // It would land in the far ball, but leaves the shells on the way.
        assert!((exit([0.0; 3], x, 10.0).unwrap() - 3.0).abs() < 1e-9);
        assert!((exit([-2.0, 0.0, 0.0], x, 10.0).unwrap() - 5.0).abs() < 1e-9);
        // A flight that ends before the boundary stays inside.
        assert_eq!(exit([0.0; 3], x, 2.9), None);
    }

    #[test]
    fn the_walk_to_the_exit_crosses_every_cell_and_stops_at_the_cap() {
        let (geometry, _) = geometry();
        let mut lists = NeighborLists::new(3);
        let mut walk = |cap| {
            let x = [1.0, 0.0, 0.0];
            distance_to_geometry_exit(&geometry, &mut lists, 0, [0.0; 3], x, cap)
        };
        assert!((walk(f64::INFINITY) - 3.0).abs() < 1e-5);
        assert_eq!(walk(2.0), 2.0);
    }
}
