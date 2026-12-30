//! Pure mesh-construction kernels used by the CAD export pipeline.
//!
//! They are the compiled core that `yamc.cad` calls, rather than looping per
//! element in Python. `tet_adjacency_flat` exposes the adjacency builder on
//! the flat arrays the Arrow writer uses.

use std::collections::HashMap;

use crate::mesh::topology::build_tet_adjacency;
use crate::types::VertexId;

/// Tet-to-tet adjacency from flat connectivity, as `[n0,n1,n2,n3, ...]` per tet
/// (face order matches [`crate::mesh::topology::TET_FACE_VERTICES`]); `-1` marks
/// a boundary face.
pub fn tet_adjacency_flat(tetrahedra: &[VertexId]) -> Vec<i32> {
    let tets: Vec<[VertexId; 4]> = tetrahedra.as_chunks::<4>().0.to_vec();
    let adjacency = build_tet_adjacency(&tets);
    let mut out = Vec::with_capacity(adjacency.len() * 4);
    for tet in adjacency {
        for face in tet {
            out.push(face.map_or(-1, |t| t as i32));
        }
    }
    out
}

/// Map each BRep face id to the solids that own it, preserving the order the
/// solids were given in (the CAD pipeline passes solids in ascending solid-id
/// order, so `owners[fid][0]` is the winner for single-owner lookups).
pub fn face_owners(solid_faces: &[(u32, Vec<i64>)]) -> HashMap<i64, Vec<u32>> {
    let mut owners: HashMap<i64, Vec<u32>> = HashMap::new();
    for (solid_id, face_ids) in solid_faces {
        for &fid in face_ids {
            owners.entry(fid).or_default().push(*solid_id);
        }
    }
    owners
}

/// Owning solid id per triangle: the first solid (in `solid_faces` order)
/// whose face list contains the triangle's face id, `-1` when unowned.
pub fn triangle_owner_ids(triangle_face_ids: &[i64], owners: &HashMap<i64, Vec<u32>>) -> Vec<i32> {
    triangle_face_ids
        .iter()
        .map(|fid| {
            owners
                .get(fid)
                .and_then(|s| s.first())
                .map_or(-1, |&s| s as i32)
        })
        .collect()
}

/// Surface-to-volume topology pairs: `pairs[surface_id - 1] = [fwd, rev]`,
/// where `fwd` (slot 0) is the 0-based volume whose outward normal matches the
/// triangle normal (face forward in that solid) and `rev` (slot 1) the volume
/// facing the other way; `None` marks no volume on that side (implicit
/// complement). `face_solid_reversed` is keyed by `(solid_id, face_id)`.
pub fn surface_volume_pairs(
    face_to_surface_id: &[(i64, u32)],
    owners: &HashMap<i64, Vec<u32>>,
    face_solid_reversed: &HashMap<(u32, i64), bool>,
) -> Vec<[Option<u32>; 2]> {
    let num_surfaces = face_to_surface_id
        .iter()
        .map(|&(_, sid)| sid)
        .max()
        .unwrap_or(0);
    let mut pairs = vec![[None, None]; num_surfaces as usize];
    for &(fid, sid) in face_to_surface_id {
        if sid == 0 {
            continue; // surface ids are 1-based by construction
        }
        let Some(solids) = owners.get(&fid) else {
            continue;
        };
        for &solid_id in solids {
            let vol_id = solid_id - 1;
            let reversed = face_solid_reversed
                .get(&(solid_id, fid))
                .copied()
                .unwrap_or(false);
            let slot = if reversed { 1 } else { 0 };
            pairs[(sid - 1) as usize][slot] = Some(vol_id);
        }
    }
    pairs
}

/// Flatten per-solid tet blocks `(solid_id, vertex_offset, tets)` into one
/// connectivity array, offsetting each block's local vertex indices to its
/// position in the global vertex array. Returns the flattened tets and the
/// owning solid id per tet.
pub fn flatten_tet_blocks(blocks: &[(u32, usize, Vec<[u32; 4]>)]) -> (Vec<[u32; 4]>, Vec<u32>) {
    let total: usize = blocks.iter().map(|(_, _, t)| t.len()).sum();
    let mut tets = Vec::with_capacity(total);
    let mut volume_ids = Vec::with_capacity(total);
    for (solid_id, offset, block) in blocks {
        let off = *offset as u32;
        for t in block {
            tets.push([t[0] + off, t[1] + off, t[2] + off, t[3] + off]);
            volume_ids.push(*solid_id);
        }
    }
    (tets, volume_ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_solids() -> Vec<(u32, Vec<i64>)> {
        // Solid 1 owns faces 10, 11; solid 2 owns faces 11 (shared), 12.
        vec![(1, vec![10, 11]), (2, vec![11, 12])]
    }

    #[test]
    fn triangle_owner_first_solid_wins_on_shared_faces() {
        let owners = face_owners(&two_solids());
        let ids = triangle_owner_ids(&[10, 11, 12, 99], &owners);
        assert_eq!(ids, vec![1, 1, 2, -1]);
    }

    #[test]
    fn surface_volume_pairs_fwd_rev_slots() {
        let owners = face_owners(&two_solids());
        // Face 11 is shared: forward in solid 1, reversed in solid 2.
        // Face 10 is reversed in solid 1; face 12 forward in solid 2.
        let reversed: HashMap<(u32, i64), bool> = [
            ((1, 10), true),
            ((1, 11), false),
            ((2, 11), true),
            ((2, 12), false),
        ]
        .into_iter()
        .collect();
        let f2s = vec![(10, 1), (11, 2), (12, 3)];
        let pairs = surface_volume_pairs(&f2s, &owners, &reversed);
        assert_eq!(
            pairs,
            vec![
                [None, Some(0)],    // surface 1: solid 1 reversed
                [Some(0), Some(1)], // surface 2: shared, fwd solid 1, rev solid 2
                [Some(1), None],    // surface 3: solid 2 forward
            ]
        );
    }

    #[test]
    fn surface_volume_pairs_unlisted_face_defaults_forward() {
        let owners = face_owners(&[(1, vec![10])]);
        let pairs = surface_volume_pairs(&[(10, 1)], &owners, &HashMap::new());
        assert_eq!(pairs, vec![[Some(0), None]]);
    }

    #[test]
    fn flatten_tet_blocks_offsets_and_labels() {
        let blocks = vec![
            (1, 0, vec![[0, 1, 2, 3]]),
            (2, 100, vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
        ];
        let (tets, vols) = flatten_tet_blocks(&blocks);
        assert_eq!(
            tets,
            vec![[0, 1, 2, 3], [100, 101, 102, 103], [101, 102, 103, 104]]
        );
        assert_eq!(vols, vec![1, 2, 2]);
    }
}
