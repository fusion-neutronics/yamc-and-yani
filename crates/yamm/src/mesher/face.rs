use crate::cdt::{self, CDTInput};
use crate::error::{MesherError, Result};

use super::types::{EdgeInput, FaceInput, FaceOutput, MeshMode};
use crate::cdt::BoundarySplits;
use crate::size_field::SizeField;

/// Mesh a single face in UV space.
///
/// Assembles boundary polylines from edges, runs CDT, and returns
/// the interior vertices + triangle connectivity.
///
/// # Errors
///
/// Returns `MesherError::InvalidInput` if:
/// - `boundary_edges` is empty
/// - any edge has fewer than 2 `uv_points`
/// - `target_edge_length` is not positive in `Fine` mode
pub fn mesh_face(input: &FaceInput) -> Result<FaceOutput> {
    mesh_face_with(input, BoundarySplits::Never)
}

/// [`mesh_face`], with refinement handling a boundary segment it comes too
/// close to as `splits` says (see [`BoundarySplits`]).
///
/// With [`BoundarySplits::InPlace`] the points it adds on the boundary lead
/// `interior_uv_vertices`, ahead of the Steiner points. With [`BoundarySplits::Report`] the
/// segments are listed in [`FaceOutput::split_requests`].
///
/// # Errors
///
/// As [`mesh_face`].
pub fn mesh_face_with(input: &FaceInput, splits: BoundarySplits) -> Result<FaceOutput> {
    // --- Input validation ---
    if input.boundary_edges.is_empty() {
        return Err(MesherError::InvalidInput(
            "boundary_edges must not be empty".into(),
        ));
    }
    for (i, edge) in input.boundary_edges.iter().enumerate() {
        if edge.uv_points.len() < 2 {
            return Err(MesherError::InvalidInput(format!(
                "boundary_edges[{i}] must have at least 2 uv_points, got {}",
                edge.uv_points.len()
            )));
        }
    }
    for (hi, hole) in input.holes.iter().enumerate() {
        for (ei, edge) in hole.iter().enumerate() {
            if edge.uv_points.len() < 2 {
                return Err(MesherError::InvalidInput(format!(
                    "holes[{hi}][{ei}] must have at least 2 uv_points, got {}",
                    edge.uv_points.len()
                )));
            }
        }
    }
    if let MeshMode::Fine { target_edge_length } = &input.mode
        && *target_edge_length <= 0.0
    {
        return Err(MesherError::InvalidInput(format!(
            "target_edge_length must be positive, got {target_edge_length}"
        )));
    }
    // Step 1: Collect all boundary vertices from edges
    let (boundary_vertices, outer_constraints, outer_loop_len) =
        collect_wire_vertices(&input.boundary_edges);
    // Which wire, edge and segment of it each constraint is.
    let mut origins: Vec<Option<(usize, usize, usize)>> = segment_origins(&input.boundary_edges)
        .into_iter()
        .map(|o| o.map(|(e, k)| (0, e, k)))
        .collect();

    let mut all_vertices = boundary_vertices;
    let mut all_constraints = outer_constraints;
    #[allow(clippy::single_range_in_vec_init)]
    let mut boundary_loops = vec![0..outer_loop_len];

    // Step 2: Add hole wires
    for hole in &input.holes {
        let constraint_offset = all_constraints.len();
        let vertex_offset = all_vertices.len();
        let (hole_verts, hole_constraints, hole_loop_len) = collect_wire_vertices(hole);
        let wire = boundary_loops.len();
        origins.extend(
            segment_origins(hole)
                .into_iter()
                .map(|o| o.map(|(e, k)| (wire, e, k))),
        );

        // Offset vertex indices in hole constraints
        for c in &hole_constraints {
            all_constraints.push([c[0] + vertex_offset, c[1] + vertex_offset]);
        }
        all_vertices.extend(hole_verts);
        boundary_loops.push(constraint_offset..constraint_offset + hole_loop_len);
    }

    // Points the caller placed go in after every wire's, so the output's first
    // `num_boundary` vertices stay the wires' own.
    let num_boundary = all_vertices.len();
    if let MeshMode::Steiner { points } = &input.mode {
        all_vertices.extend(points.iter().copied());
    }

    // Step 3: Build CDT input
    let (max_edge_length, min_angle, mut size_field) = match &input.mode {
        MeshMode::Coarse | MeshMode::Steiner { .. } => (None, None, None),
        MeshMode::Fine { target_edge_length } => (Some(*target_edge_length), Some(20.0), None),
        MeshMode::Adaptive { size_field } => (None, Some(20.0), Some((**size_field).clone())),
    };

    // Adaptive mode: triangulate in a UV frame stretched so that one unit
    // of u and one unit of v span about the same 3D length (see
    // `isotropic_uv_scale`). The Delaunay criterion and the refinement work
    // in UV, so on a cylinder of radius 10, whose angle runs ten times faster
    // than its length, each point added for an edge too long on the surface
    // left another, and the face took minutes and came out in slivers.
    let boundary_uv_vertices_in = all_vertices.clone();
    let uv_scale = size_field.as_ref().and_then(isotropic_uv_scale);
    if let (Some((ku, kv)), Some(sf)) = (uv_scale, size_field.as_mut()) {
        for p in &mut all_vertices {
            p[0] *= ku;
            p[1] *= kv;
        }
        scale_size_field(sf, ku, kv);
    }

    // Periodic seam exclusion is disabled: the CDT sanitize() step handles
    // seam topology without needing to exclude Steiner points.
    let periodic_seams = false;

    let cdt_input = CDTInput {
        vertices: all_vertices,
        constraints: all_constraints,
        boundary_loops,
        max_edge_length,
        min_angle,
        periodic_seams,
        boundary_splits: splits,
        size_field,
    };

    // Step 4: Triangulate
    let cdt_output = cdt::triangulate(&cdt_input);

    // Step 5: Extract interior vertices (Steiner points from refinement).
    // cdt_output.num_original_vertices tells us how many are input boundary vertices.
    // Any vertices beyond that are Steiner points inserted during refinement.
    //
    // CLAMPED: on degenerate faces (self-touching UV boundaries from dirty
    // CAD - GEOUNED's FWTBM1.step), spade DEDUPLICATES coincident input
    // points, so the output can hold FEWER vertices than
    // `num_original_vertices`; the unchecked slice panicked through PyO3 and
    // killed the whole assembly. Such a face yields no Steiner points.
    // Points refinement added on the boundary (BoundarySplits::InPlace) lead
    // the interior vertices: they are evaluated from their UV like any
    // other, and the boundary stays the input's.
    let n_orig = cdt_output
        .num_original_vertices
        .min(num_boundary)
        .min(cdt_output.vertices.len());
    let mut interior_uv_vertices: Vec<[f64; 2]> = cdt_output.vertices[n_orig..].to_vec();
    let mut boundary_uv_vertices: Vec<[f64; 2]> = cdt_output.vertices[..n_orig].to_vec();
    if let Some((ku, kv)) = uv_scale {
        for p in &mut interior_uv_vertices {
            p[0] /= ku;
            p[1] /= kv;
        }
        // Boundary vertices go back bit for bit: they are the shared edge
        // discretization that adjacent faces weld against.
        if n_orig == boundary_uv_vertices_in.len() {
            boundary_uv_vertices = boundary_uv_vertices_in;
        } else {
            for p in &mut boundary_uv_vertices {
                p[0] /= ku;
                p[1] /= kv;
            }
        }
    }

    Ok(FaceOutput {
        face_id: input.face_id,
        interior_uv_vertices,
        triangles: cdt_output.triangles,
        num_boundary_vertices: n_orig,
        boundary_uv_vertices,
        split_requests: cdt_output
            .split_requests
            .iter()
            .filter_map(|&c| origins.get(c).copied().flatten())
            .collect(),
    })
}

/// Per-axis factors `(ku, kv)` that make the UV frame roughly isometric.
///
/// `sqrt(E)` and `sqrt(G)` are the 3D lengths of one unit of u and of v.
/// Their means over the size-field grid give the stretch; the factors keep
/// the product `ku * kv = 1` so the UV magnitudes (and every absolute
/// epsilon downstream) stay where they were. Returns `None` when the frame
/// is already close to isometric (within a factor of 2 in length ratio), so
/// well-parameterized faces keep exactly their previous triangulation.
fn isotropic_uv_scale(sf: &SizeField) -> Option<(f64, f64)> {
    let mean_sqrt = |g: &[f64]| -> f64 {
        let vals: Vec<f64> = g
            .iter()
            .copied()
            .filter(|x| x.is_finite() && *x > 0.0)
            .map(f64::sqrt)
            .collect();
        if vals.is_empty() {
            0.0
        } else {
            vals.iter().sum::<f64>() / vals.len() as f64
        }
    };
    let su = mean_sqrt(&sf.metric_e);
    let sv = mean_sqrt(&sf.metric_g);
    if !(su > 0.0 && sv > 0.0 && su.is_finite() && sv.is_finite()) {
        return None;
    }
    let ratio = su / sv;
    if (0.5..=2.0).contains(&ratio) {
        return None;
    }
    let ku = ratio.sqrt();
    Some((ku, 1.0 / ku))
}

/// Re-express a size field in the UV frame `(u * ku, v * kv)`.
fn scale_size_field(sf: &mut SizeField, ku: f64, kv: f64) {
    sf.u_min *= ku;
    sf.u_max *= ku;
    sf.v_min *= kv;
    sf.v_max *= kv;
    for e in &mut sf.metric_e {
        *e /= ku * ku;
    }
    for f in &mut sf.metric_f {
        *f /= ku * kv;
    }
    for g in &mut sf.metric_g {
        *g /= kv * kv;
    }
}

/// Collect vertices and constraint edges from a closed wire of edges.
/// Returns (vertices, constraints, num_constraints).
fn collect_wire_vertices(
    edges: &[super::types::EdgeInput],
) -> (Vec<[f64; 2]>, Vec<[usize; 2]>, usize) {
    let mut vertices: Vec<[f64; 2]> = Vec::new();
    let mut constraints: Vec<[usize; 2]> = Vec::new();

    // Junction weld tolerance. DELIBERATELY absolute and tight: a
    // scale-aware weld (1e-9 x UV span) was tried for GEOUNED's
    // FWTBM1.step (pcurve corner jogs ~3e-10 that make the boundary
    // self-intersect), but GEOUNED's RJ24.stp has REAL self-touch gaps
    // down to the same relative scale (2.4e-13 of span) that must stay
    // distinct - welding them pinches loops and broke its triangulation
    // (43 tris lost=0 -> 26 tris lost=6221). No threshold separates the
    // two regimes; corner jogs are instead handled by the
    // can_add_constraint guard in the CDT (skip the crossing
    // constraint), which degrades gracefully. The principled upgrade
    // EXISTS upstream: the extraction layer's topology-aware junction
    // snap (apply_junction_snaps - gated on a shared OCC vertex plus a
    // relative jog-size bound) repairs true jogs before the UVs ever
    // reach this weld, so this stays a pure exact-duplicate filter.
    let weld_eps = 1e-12;

    for edge in edges {
        let points = if edge.reversed {
            edge.uv_points.iter().rev().cloned().collect::<Vec<_>>()
        } else {
            edge.uv_points.clone()
        };

        // Add points, skipping the first if it duplicates the last added vertex
        for (i, &pt) in points.iter().enumerate() {
            if i == 0 && !vertices.is_empty() {
                let last = vertices.last().unwrap();
                let dx = (last[0] - pt[0]).abs();
                let dy = (last[1] - pt[1]).abs();
                if dx < weld_eps && dy < weld_eps {
                    continue; // Skip duplicate at edge junction
                }
            }
            vertices.push(pt);
        }
    }

    // Remove closing vertex if it duplicates the first (wire is closed)
    if vertices.len() >= 2 {
        let first = vertices[0];
        let last = vertices[vertices.len() - 1];
        let dx = (first[0] - last[0]).abs();
        let dy = (first[1] - last[1]).abs();
        if dx < weld_eps && dy < weld_eps {
            vertices.pop();
        }
    }

    // Build constraint edges along the polyline (closed loop)
    let n = vertices.len();
    for i in 0..n {
        constraints.push([i, (i + 1) % n]);
    }

    let num_constraints = constraints.len();
    (vertices, constraints, num_constraints)
}

/// For each constraint [`collect_wire_vertices`] builds from `edges`, in
/// the same order, the edge it lies on and its segment there, counted along
/// the edge's `uv_points` as given: `None` for a constraint across a gap
/// between edges. Mirrors that function's welding of edge ends.
fn segment_origins(edges: &[EdgeInput]) -> Vec<Option<(usize, usize)>> {
    let weld_eps = 1e-12;
    let same =
        |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).abs() < weld_eps && (p[1] - q[1]).abs() < weld_eps;
    // Each kept vertex: its edge, its index along the edge as traversed,
    // and the edge's point count.
    let mut kept: Vec<(usize, usize, usize, [f64; 2])> = Vec::new();
    for (e, edge) in edges.iter().enumerate() {
        let n = edge.uv_points.len();
        for i in 0..n {
            let pt = if edge.reversed {
                edge.uv_points[n - 1 - i]
            } else {
                edge.uv_points[i]
            };
            if i == 0 && kept.last().is_some_and(|last| same(last.3, pt)) {
                continue;
            }
            kept.push((e, i, n, pt));
        }
    }
    let closed = kept.len() >= 2 && same(kept[0].3, kept[kept.len() - 1].3);
    let popped = if closed { kept.pop() } else { None };
    let count = kept.len();
    (0..count)
        .map(|j| {
            // The constraint from kept[j] to the next: the segment ending at
            // the next vertex, on that vertex's edge.
            let (e, i, n) = if j + 1 < count {
                let (e, i, n, _) = kept[j + 1];
                (e, i, n)
            } else {
                // Closing the loop: onto the dropped duplicate of the first
                // vertex, or straight to the first vertex across a gap.
                match popped {
                    Some((e, i, n, _)) => (e, i, n),
                    None => return None,
                }
            };
            if i == 0 {
                return None;
            }
            let traversed = i - 1;
            let given = if edges[e].reversed {
                n - 2 - traversed
            } else {
                traversed
            };
            Some((e, given))
        })
        .collect()
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::super::types::{EdgeInput, MeshMode};
    use super::*;

    #[test]
    fn mesh_square_face_coarse() {
        let input = FaceInput {
            face_id: 1,
            boundary_edges: vec![
                EdgeInput {
                    edge_id: 1,
                    uv_points: vec![[0.0, 0.0], [1.0, 0.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 2,
                    uv_points: vec![[1.0, 0.0], [1.0, 1.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 3,
                    uv_points: vec![[1.0, 1.0], [0.0, 1.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 4,
                    uv_points: vec![[0.0, 1.0], [0.0, 0.0]],
                    reversed: false,
                },
            ],
            holes: vec![],
            is_planar: true,
            mode: MeshMode::Coarse,
        };
        let output = mesh_face(&input).unwrap();
        assert_eq!(output.face_id, 1);
        assert_eq!(output.num_boundary_vertices, 4);
        assert_eq!(output.triangles.len(), 2);
        assert!(output.interior_uv_vertices.is_empty());
    }

    #[test]
    fn mesh_square_face_fine() {
        let input = FaceInput {
            face_id: 2,
            boundary_edges: vec![
                EdgeInput {
                    edge_id: 1,
                    uv_points: vec![[0.0, 0.0], [10.0, 0.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 2,
                    uv_points: vec![[10.0, 0.0], [10.0, 10.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 3,
                    uv_points: vec![[10.0, 10.0], [0.0, 10.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 4,
                    uv_points: vec![[0.0, 10.0], [0.0, 0.0]],
                    reversed: false,
                },
            ],
            holes: vec![],
            is_planar: true,
            mode: MeshMode::Fine {
                target_edge_length: 2.0,
            },
        };
        let output = mesh_face(&input).unwrap();
        assert!(output.triangles.len() > 2);
        assert!(!output.interior_uv_vertices.is_empty());
    }

    #[test]
    fn mesh_square_face_with_steiner_points() {
        let corners = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let input = FaceInput {
            face_id: 3,
            boundary_edges: (0..4)
                .map(|k| EdgeInput {
                    edge_id: k as u64,
                    uv_points: vec![corners[k], corners[(k + 1) % 4]],
                    reversed: false,
                })
                .collect(),
            holes: vec![],
            is_planar: false,
            mode: MeshMode::Steiner {
                points: vec![[5.0, 5.0]],
            },
        };
        let output = mesh_face(&input).unwrap();
        assert_eq!(output.num_boundary_vertices, 4);
        assert_eq!(output.interior_uv_vertices, vec![[5.0, 5.0]]);
        // Every triangle fans from the point to one side of the square.
        assert_eq!(output.triangles.len(), 4);
        assert!(output.triangles.iter().all(|t| t.contains(&4)));
    }

    #[test]
    fn mesh_face_subnormal_coordinates() {
        // GEOUNED FWTBM1.step regression: a plane face whose pcurve emits
        // SUBNORMAL v-coordinates (3.2e-45). spade rejects subnormals, and
        // the old fallback collapsed the boundary loop into a single
        // vertex - the face silently emitted zero triangles and the solid
        // leaked thousands of particles. The clamp maps subnormals to 0.
        let denormal = 3.196712121740989e-45_f64;
        let pts = [
            [-448.9999999998905, denormal],
            [-434.917000000607, denormal],
            [-434.9170000006065, -1470.0],
            [-448.99999999989006, -1470.0],
        ];
        let input = FaceInput {
            face_id: 29,
            boundary_edges: (0..4)
                .map(|i| EdgeInput {
                    edge_id: i as u64,
                    uv_points: vec![pts[i], pts[(i + 1) % 4]],
                    reversed: false,
                })
                .collect(),
            holes: vec![],
            is_planar: true,
            mode: MeshMode::Coarse,
        };
        let output = mesh_face(&input).unwrap();
        assert_eq!(output.triangles.len(), 2);
    }

    #[test]
    fn mesh_face_self_intersecting_boundary_no_panic() {
        // GEOUNED FWTBM1.step / RJ24.stp regression: a self-touching UV
        // boundary produces intersecting constraint edges, and spade's
        // add_constraint PANICS on those - crashing the whole assembly
        // through PyO3. The can_add_constraint guard skips the offending
        // constraint instead; the face may degrade but the run survives.
        let pts = [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]; // bowtie
        let input = FaceInput {
            face_id: 7,
            boundary_edges: (0..4)
                .map(|i| EdgeInput {
                    edge_id: i as u64,
                    uv_points: vec![pts[i], pts[(i + 1) % 4]],
                    reversed: false,
                })
                .collect(),
            holes: vec![],
            is_planar: true,
            mode: MeshMode::Coarse,
        };
        // Must not panic.
        let _ = mesh_face(&input);
    }

    #[test]
    fn mesh_face_junction_jog_no_panic() {
        // GEOUNED FWTBM1.step: consecutive wire edges evaluate their
        // shared corner to UVs differing by ~3e-10 on a face whose UV span
        // is ~1500 - a microscopic "jog" that makes the boundary
        // self-intersect under spade's exact predicates. These jogs are
        // NOT welded away (see collect_wire_vertices for why a scale-aware
        // weld is unsafe); the can_add_constraint guard skips the crossing
        // constraint instead, and the face must still produce a usable
        // triangulation without panicking.
        let noise = 3.3e-10_f64;
        let input = FaceInput {
            face_id: 173,
            boundary_edges: vec![
                EdgeInput {
                    edge_id: 1,
                    uv_points: vec![[34.0, -735.0], [34.0, 735.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 2,
                    uv_points: vec![[34.0 + noise, 735.0], [0.0, 735.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 3,
                    uv_points: vec![[0.0 - noise, 735.0], [0.0, -735.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 4,
                    uv_points: vec![[0.0, -735.0 - noise], [34.0, -735.0]],
                    reversed: false,
                },
            ],
            holes: vec![],
            is_planar: true,
            mode: MeshMode::Coarse,
        };
        let output = mesh_face(&input).unwrap();
        assert!(!output.triangles.is_empty());
    }

    #[test]
    fn mesh_reversed_edge() {
        // Same square but one edge is reversed
        let input = FaceInput {
            face_id: 3,
            boundary_edges: vec![
                EdgeInput {
                    edge_id: 1,
                    uv_points: vec![[0.0, 0.0], [1.0, 0.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 2,
                    uv_points: vec![[1.0, 1.0], [1.0, 0.0]], // stored reversed
                    reversed: true,                          // flip it back
                },
                EdgeInput {
                    edge_id: 3,
                    uv_points: vec![[1.0, 1.0], [0.0, 1.0]],
                    reversed: false,
                },
                EdgeInput {
                    edge_id: 4,
                    uv_points: vec![[0.0, 1.0], [0.0, 0.0]],
                    reversed: false,
                },
            ],
            holes: vec![],
            is_planar: true,
            mode: MeshMode::Coarse,
        };
        let output = mesh_face(&input).unwrap();
        assert_eq!(output.triangles.len(), 2);
    }

    /// A band whose u direction is 30 times longer in 3D than its v
    /// direction, both mapped to the unit square, as a swept closed
    /// B-spline face is. Boundary points along u are 5 apart in 3D, under
    /// the target size of 8.
    fn long_band_face() -> FaceInput {
        let (len_u, len_v, target) = (300.0, 10.0, 8.0);
        let n = 60;
        let bottom: Vec<[f64; 2]> = (0..=n).map(|i| [i as f64 / n as f64, 0.0]).collect();
        let top: Vec<[f64; 2]> = (0..=n).rev().map(|i| [i as f64 / n as f64, 1.0]).collect();
        let grid = 5 * 5;
        let sf = crate::size_field::SizeField {
            nu: 5,
            nv: 5,
            u_min: 0.0,
            u_max: 1.0,
            v_min: 0.0,
            v_max: 1.0,
            target_h: vec![target; grid],
            metric_e: vec![len_u * len_u; grid],
            metric_f: vec![0.0; grid],
            metric_g: vec![len_v * len_v; grid],
        };
        let edge = |edge_id, uv_points| EdgeInput {
            edge_id,
            uv_points,
            reversed: false,
        };
        FaceInput {
            face_id: 7,
            boundary_edges: vec![
                edge(1, bottom),
                edge(2, vec![[1.0, 0.0], [1.0, 1.0]]),
                edge(3, top),
                edge(4, vec![[0.0, 1.0], [0.0, 0.0]]),
            ],
            holes: vec![],
            is_planar: false,
            mode: MeshMode::Adaptive {
                size_field: Box::new(sf),
            },
        }
    }

    #[test]
    fn adaptive_mode_on_a_long_band_keeps_triangles_local() {
        // Triangulating in raw UV joined interior points to boundary
        // vertices a third of the band away along u: chords across the
        // whole loop of a closed swept face.
        let input = long_band_face();
        let out = mesh_face(&input).unwrap();
        let mut uv = out.boundary_uv_vertices.clone();
        uv.extend(out.interior_uv_vertices.iter().copied());
        assert!(!out.triangles.is_empty());
        let mut area = 0.0;
        for t in &out.triangles {
            let (a, b, c) = (uv[t[0]], uv[t[1]], uv[t[2]]);
            let us = [a[0], b[0], c[0]];
            let span = us.iter().cloned().fold(f64::MIN, f64::max)
                - us.iter().cloned().fold(f64::MAX, f64::min);
            // 3D extent along u, in units of the target size (8).
            assert!(
                span * 300.0 < 4.0 * 8.0,
                "triangle {t:?} spans {:.1} along u",
                span * 300.0
            );
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(cross > 0.0, "triangle {t:?} is inverted in UV");
            area += 0.5 * cross;
        }
        assert!((area - 1.0).abs() < 1e-9, "UV area {area}");
    }

    #[test]
    fn adaptive_mode_returns_boundary_vertices_unchanged() {
        // The scaled frame must not perturb the shared edge points that
        // adjacent faces weld against.
        let input = long_band_face();
        let out = mesh_face(&input).unwrap();
        let (expected, _, _) = collect_wire_vertices(&input.boundary_edges);
        assert_eq!(out.boundary_uv_vertices, expected);
    }

    #[test]
    fn isotropic_uv_scale_leaves_near_isometric_faces_alone() {
        let mut sf = match long_band_face().mode {
            MeshMode::Adaptive { size_field } => *size_field,
            _ => unreachable!(),
        };
        let (ku, kv) = isotropic_uv_scale(&sf).unwrap();
        assert!((ku * kv - 1.0).abs() < 1e-12);
        assert!((ku / kv - 30.0).abs() < 1e-9);
        sf.metric_g = sf.metric_e.clone();
        assert!(isotropic_uv_scale(&sf).is_none());
    }
}
