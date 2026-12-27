//! Unstructured mesh filter for tally scoring on a tetrahedral mesh overlay.
//!
//! Uses `yamt`'s element walking to decompose particle tracks into
//! per-tetrahedron segments for unstructured mesh tallies.

use std::sync::Arc;

use crate::mesh::MeshCrossing;

/// Filter that scores tallies on an unstructured tetrahedral mesh.
///
/// Each tetrahedron in the mesh is a scoring bin. When a particle
/// travels from point A to point B, the filter uses element walking
/// to determine which tetrahedra the track passes through and how
/// much path length falls in each.
#[derive(Clone)]
pub struct UnstructuredMeshFilter {
    /// The mesh geometry with element BVH for fast lookups.
    mesh: Arc<yamt::MeshGeometry>,
    /// The volumes of the mesh to score on, ascending; their tets share the
    /// one global bin numbering.
    volumes: Vec<yamt::VolumeId>,
    /// Total number of tets in the mesh.
    num_tets: usize,
    /// For a filter on one volume, its bins are that volume's tets alone:
    /// the global tet id of each bin, and the bin of each global tet
    /// (`u32::MAX` off the volume). `None` for a filter over several
    /// volumes, whose bins are the global tet ids.
    bins: Option<VolumeBins>,
}

// Store the ordered element inputs, not the BVHs or the surrounding model.
// A one-volume selection can use either global or compact bin numbering.
impl serde::Serialize for UnstructuredMeshFilter {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let topo = &self.mesh.topology;
        let regions: Vec<_> = (0..topo.num_volumes)
            .map(|v| self.mesh.material_name(v))
            .collect();
        let mut st = serializer.serialize_struct("UnstructuredMeshFilter", 6)?;
        st.serialize_field("vertices", &topo.vertices)?;
        st.serialize_field("tetrahedra", &topo.tetrahedra)?;
        st.serialize_field("tet_volume_ids", &topo.tet_volume_ids)?;
        st.serialize_field("regions", &regions)?;
        st.serialize_field("volumes", &self.volumes)?;
        st.serialize_field("compact", &self.bins.is_some())?;
        st.end()
    }
}

impl<'de> serde::Deserialize<'de> for UnstructuredMeshFilter {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        struct Elements {
            vertices: Vec<[f64; 3]>,
            tetrahedra: Vec<[u32; 4]>,
            tet_volume_ids: Vec<Option<u32>>,
            regions: Vec<Option<String>>,
            volumes: Vec<u32>,
            compact: bool,
        }
        let data = Elements::deserialize(deserializer)?;
        if data.volumes.is_empty()
            || (data.compact && data.volumes.len() != 1)
            || data
                .volumes
                .iter()
                .any(|&v| v as usize >= data.regions.len())
        {
            return Err(D::Error::custom(
                "invalid unstructured mesh volume selection",
            ));
        }
        let topo = yamt::build_element_topology(
            data.vertices,
            data.tetrahedra,
            data.tet_volume_ids,
            data.regions,
        )
        .map_err(D::Error::custom)?;
        let mesh = Arc::new(yamt::MeshGeometry::from_topology(topo));
        Ok(if data.compact {
            Self::new(mesh, data.volumes[0])
        } else {
            Self::over_volumes(mesh, data.volumes)
        })
    }
}

/// The bins of a filter on one volume: the global tet id of each bin, and
/// the bin of each global tet (`u32::MAX` off the volume).
#[derive(Clone, Debug)]
struct VolumeBins {
    tets: Arc<[u32]>,
    bin_of: Arc<[u32]>,
}

impl UnstructuredMeshFilter {
    /// A filter on one volume of the mesh, with a bin per tet of that volume
    /// alone, in the mesh's own order.
    ///
    /// # Arguments
    /// * `mesh` -- the mesh geometry (shared via Arc for thread safety)
    /// * `volume_id` -- which volume of the mesh to walk through
    pub fn new(mesh: Arc<yamt::MeshGeometry>, volume_id: yamt::VolumeId) -> Self {
        let topo = &mesh.topology;
        let range = topo
            .volume_tet_ranges
            .get(volume_id as usize)
            .cloned()
            .unwrap_or(0..0);
        let mut tets = topo.volume_tet_indices[range.start as usize..range.end as usize].to_vec();
        tets.sort_unstable();
        let tets: Arc<[u32]> = tets.into();
        let mut bin_of = vec![u32::MAX; topo.tetrahedra.len()];
        for (bin, &tet) in tets.iter().enumerate() {
            bin_of[tet as usize] = bin as u32;
        }
        let mut filter = Self::over_volumes(mesh, vec![volume_id]);
        filter.bins = Some(VolumeBins {
            tets,
            bin_of: bin_of.into(),
        });
        filter
    }

    /// [`UnstructuredMeshFilter::new`] for a volume a user named.
    ///
    /// # Errors
    /// If the mesh has no such volume, or the volume has no tets: the tally
    /// would have no bins and silently score nothing.
    pub fn on_volume(
        mesh: Arc<yamt::MeshGeometry>,
        volume_id: yamt::VolumeId,
    ) -> Result<Self, String> {
        let volumes = mesh.topology.num_volumes;
        if volume_id >= volumes {
            return Err(format!(
                "volume_id {volume_id} out of range (mesh has {volumes} volumes)"
            ));
        }
        let filter = Self::new(mesh, volume_id);
        if filter.num_bins() == 0 {
            return Err(format!(
                "mesh volume {volume_id} has no tetrahedra, so a per-tet tally would have zero \
                 bins. Tet tallies need a tet-meshed volume (e.g. \
                 `MeshGeometry.from_cadquery(..., tet_volumes=[...])` or \
                 `geometry.add_tets([...])`); a surface-only mesh can be tallied with cells= or \
                 mesh= instead"
            ));
        }
        Ok(filter)
    }

    /// A filter scoring on several volumes of one mesh at once, in one set of
    /// bins (global tet ids): one tet-sized buffer where a filter per volume
    /// would need one each. A track step is walked through each volume.
    ///
    /// # Panics
    /// If `volumes` is empty.
    pub fn over_volumes(mesh: Arc<yamt::MeshGeometry>, mut volumes: Vec<yamt::VolumeId>) -> Self {
        assert!(!volumes.is_empty(), "a tet filter needs a volume");
        volumes.sort_unstable();
        volumes.dedup();
        let num_tets = mesh.topology.tetrahedra.len();
        UnstructuredMeshFilter {
            mesh,
            volumes,
            num_tets,
            bins: None,
        }
    }

    /// The bin of global tet `tet`.
    #[inline]
    fn bin_of(&self, tet: yamt::TetrahedronId) -> usize {
        match &self.bins {
            Some(b) => b.bin_of[tet as usize] as usize,
            None => tet as usize,
        }
    }

    /// The global tet id of `bin`.
    #[inline]
    pub fn tet_of_bin(&self, bin: usize) -> yamt::TetrahedronId {
        match &self.bins {
            Some(b) => b.tets[bin],
            None => bin as yamt::TetrahedronId,
        }
    }

    /// Get all bins (tetrahedra) crossed by a particle track with their length fractions.
    ///
    /// Delegates to `yamt::MeshGeometry::segments()` which uses element
    /// walking through the tetrahedral mesh.
    pub fn get_bins_crossed(
        &self,
        r0: [f64; 3],
        r1: [f64; 3],
        _direction: [f64; 3],
    ) -> Vec<MeshCrossing> {
        let segments: Vec<(yamt::TetrahedronId, f64, f64)> = self
            .volumes
            .iter()
            .flat_map(|&v| self.mesh.segments(v, r0, r1))
            .collect();

        if segments.is_empty() {
            return Vec::new();
        }

        // Compute total track length for normalization
        let dx = r1[0] - r0[0];
        let dy = r1[1] - r0[1];
        let dz = r1[2] - r0[2];
        let total_length = (dx * dx + dy * dy + dz * dz).sqrt();

        if total_length < 1e-15 {
            return Vec::new();
        }

        segments
            .into_iter()
            .map(|(tet_id, start, segment_length)| MeshCrossing {
                bin: self.bin_of(tet_id),
                length_fraction: segment_length / total_length,
                start_fraction: start / total_length,
            })
            .collect()
    }

    /// Bin (tetrahedron) containing the given position, or `None` when
    /// the point lies outside the mesh volume. The bin is the one
    /// `get_bins_crossed` uses for that tet, resolved with yamt's
    /// element-BVH point query.
    pub fn get_bin(&self, position: [f64; 3]) -> Option<usize> {
        self.volumes
            .iter()
            .find_map(|&v| self.mesh.find_element(v, position))
            .map(|tet_id| self.bin_of(tet_id))
    }

    /// Total number of bins: the volume's tets for a filter on one volume,
    /// every tet of the mesh for one over several.
    pub fn num_bins(&self) -> usize {
        self.bins.as_ref().map_or(self.num_tets, |b| b.tets.len())
    }

    /// The tets of the bins, in bin order.
    pub fn tets(&self) -> Vec<[u32; 4]> {
        let all = &self.mesh.topology.tetrahedra;
        match &self.bins {
            Some(b) => b.tets.iter().map(|&t| all[t as usize]).collect(),
            None => all.clone(),
        }
    }

    /// Get the tet volume for a given bin (for normalizing tally results).
    pub fn get_element_volume(&self, bin: usize) -> f64 {
        self.mesh.tet_volume(self.tet_of_bin(bin))
    }

    /// Access the underlying mesh geometry.
    pub fn mesh(&self) -> &yamt::MeshGeometry {
        &self.mesh
    }

    /// The volume IDs being scored, ascending.
    pub fn volumes(&self) -> &[yamt::VolumeId] {
        &self.volumes
    }
}

impl std::fmt::Debug for UnstructuredMeshFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnstructuredMeshFilter")
            .field("volumes", &self.volumes)
            .field("num_tets", &self.num_tets)
            .finish()
    }
}

impl PartialEq for UnstructuredMeshFilter {
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (&self.mesh.topology, &other.mesh.topology);
        self.volumes == other.volumes
            && self.bins.is_some() == other.bins.is_some()
            && (Arc::ptr_eq(&self.mesh, &other.mesh)
                || (a.vertices == b.vertices
                    && a.tetrahedra == b.tetrahedra
                    && a.tet_volume_ids == b.tet_volume_ids))
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn cube_mesh() -> Arc<yamt::MeshGeometry> {
        Arc::new(
            yamt::MeshGeometry::from_arrow(std::path::Path::new("../yamt/tests/data/cube.arrow"))
                .unwrap(),
        )
    }

    #[test]
    fn test_unstructured_mesh_filter_bins() {
        let mesh = cube_mesh();

        // Volume 0 is the water volume
        let filter = UnstructuredMeshFilter::new(mesh.clone(), 0);

        assert!(filter.num_bins() > 0);
        assert_eq!(filter.volumes(), [0]);
    }

    #[test]
    fn test_unstructured_mesh_filter_crossing() {
        let mesh = cube_mesh();

        let filter = UnstructuredMeshFilter::new(mesh, 0);

        // A ray through the cube [0,1]^3
        let r0 = [0.3, 0.3, 0.05];
        let r1 = [0.3, 0.3, 0.95];
        let direction = [0.0, 0.0, 1.0];

        let crossings = filter.get_bins_crossed(r0, r1, direction);

        // Should have at least one crossing
        assert!(
            !crossings.is_empty(),
            "Should find crossings through the cube"
        );

        // Total length fractions should sum to approximately 1.0
        // (or less if the mesh doesn't cover the full track)
        let total_fraction: f64 = crossings.iter().map(|c| c.length_fraction).sum();
        assert!(
            total_fraction > 0.5,
            "Total length fraction should be substantial, got {total_fraction}"
        );
    }

    #[test]
    fn test_unstructured_mesh_filter_outside() {
        let mesh = cube_mesh();

        let filter = UnstructuredMeshFilter::new(mesh, 0);

        // Completely outside the cube
        let crossings = filter.get_bins_crossed([5.0, 5.0, 5.0], [6.0, 6.0, 6.0], [1.0, 0.0, 0.0]);
        assert!(
            crossings.is_empty(),
            "Outside mesh should have no crossings"
        );
    }

    #[test]
    fn reloaded_filters_walk_the_same_elements() {
        let mesh = Arc::new(
            yamt::MeshGeometry::from_arrow(std::path::Path::new(
                "../yamt/tests/data/two_region_tets.arrow",
            ))
            .unwrap(),
        );
        for filter in [
            UnstructuredMeshFilter::new(Arc::clone(&mesh), 1),
            UnstructuredMeshFilter::over_volumes(mesh, vec![1]),
        ] {
            let bytes = serde_json::to_vec(&filter).unwrap();
            let loaded: UnstructuredMeshFilter = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(filter, loaded);
            assert_eq!(filter.tets(), loaded.tets());
            let walk = |f: &UnstructuredMeshFilter| {
                f.get_bins_crossed([0.01, 0.32, 0.47], [0.99, 0.32, 0.47], [1.0, 0.0, 0.0])
                    .into_iter()
                    .map(|c| (c.bin, c.length_fraction))
                    .collect::<Vec<_>>()
            };
            assert!(!walk(&filter).is_empty());
            assert_eq!(walk(&filter), walk(&loaded));
        }
    }

    #[test]
    fn invalid_vertex_is_rejected_before_rebuilding_the_mesh() {
        let filter = UnstructuredMeshFilter::new(cube_mesh(), 0);
        let mut data = serde_json::to_value(filter).unwrap();
        data["tetrahedra"][0][0] = u32::MAX.into();
        let err = serde_json::from_value::<UnstructuredMeshFilter>(data).unwrap_err();
        assert!(err.to_string().contains("vertex"));
    }

    #[test]
    fn test_element_volume() {
        let mesh = cube_mesh();

        let filter = UnstructuredMeshFilter::new(mesh, 0);

        // All tets should have positive volume
        for bin in 0..filter.num_bins() {
            let vol = filter.get_element_volume(bin);
            assert!(
                vol > 0.0,
                "Tet {bin} should have positive volume, got {vol}"
            );
        }
    }
}
