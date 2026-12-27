//! Scoring one event into a tally: the filters turn a [`ScoreEvent`] into
//! bins and a weight ([`Tally::event_bins`]), [`Tally::response`] gives the
//! cross section each score folds in, and the estimators combine the two.
//!
//! Every entry point hands its contributions to `score_fn(bin, value)`, so
//! the caller decides where they are stored.

use super::*;
use yamc_materials::{MacroPhotonXS, Material, UrrMacroXs};
use yamc_nuclide::nuclide_registry::NuclideId;
use yamc_particle::ParticleType;

/// The particle and the place of one scoring event.
#[derive(Clone, Copy)]
pub struct ScoreEvent<'a> {
    pub particle_type: ParticleType,
    pub energy: f64,
    pub weight: f64,
    /// Where the event is: a track's end, or the collision site.
    pub position: [f64; 3],
    pub cell_id: Option<u32>,
    /// The cell's material, `None` in a void.
    pub material: Option<&'a Material>,
    pub material_id: Option<u32>,
    /// The band the flight sampled, in an unresolved range.
    pub urr_xs: Option<&'a UrrMacroXs>,
    /// The material's photon cross sections at `energy`, when transport has
    /// them already; looked up when `None`.
    pub photon_xs: Option<&'a MacroPhotonXS>,
    /// The nuclide a decay photon came from.
    pub parent_nuclide: Option<NuclideId>,
}

/// The straight flight that ends at a [`ScoreEvent`]'s position.
#[derive(Clone, Copy)]
pub struct Track {
    pub length: f64,
    pub start: [f64; 3],
    pub direction: [f64; 3],
}

/// Where an event falls in the flat layout [`Tally::get_bin_index_7d`]
/// documents, all but its score, nuclide and mesh bins.
struct EventBins {
    offset: usize,
    score_stride: usize,
    nuclide_stride: usize,
    mesh_bins: usize,
    /// The energy function's value at the event, 1 without one.
    weight: f64,
}

/// `(bin without its mesh bin, value)` for each score and nuclide bin.
type Contributions = SmallVec<[(usize, f64); 8]>;

impl Tally {
    /// Pass `event` through every filter: its bins, or `None` when a filter
    /// excludes it. A surface tally's event also has the `(surface id,
    /// cosine)` of its `crossing`. Mesh filters only size the layout, since a
    /// track crosses many of their bins.
    fn event_bins(&self, event: &ScoreEvent, crossing: Option<(usize, f64)>) -> Option<EventBins> {
        // `(bin, number of bins)` per dimension, one bin without a filter.
        let [mut surface, mut cosine, mut cell, mut material, mut parent, mut energy] = [(0, 1); 6];
        let mut mesh_bins = 1;
        let mut weight = 1.0;
        for filter in &self.filters {
            match filter {
                Filter::ParticleType(f) if f.matches(event.particle_type) => {}
                Filter::ParticleType(_) => return None,
                Filter::Energy(f) => energy = (f.get_bin(event.energy)?, f.num_bins()),
                Filter::EnergyFunction(f) => {
                    weight = f.weight_for(event.particle_type, event.energy)?
                }
                Filter::Cell(f) => cell = (f.get_bin(event.cell_id?)?, f.num_bins()),
                Filter::Material(f) => material = (f.get_bin(event.material_id)?, f.num_bins()),
                Filter::ParentNuclide(f) => {
                    parent = (f.get_bin(event.parent_nuclide?)?, f.num_bins())
                }
                Filter::Surface(f) => surface = (f.get_bin(crossing?.0)?, f.num_bins()),
                Filter::Cosine(f) => cosine = (f.get_bin(crossing?.1)?, f.num_bins()),
                Filter::Mesh(f) => mesh_bins = f.num_bins(),
                #[cfg(feature = "mesh")]
                Filter::UnstructuredMesh(f) => mesh_bins = f.num_bins(),
            }
        }
        if let Some(parts) = &self.mesh_parts {
            mesh_bins = parts.len().max(1);
        }
        // From the innermost dimension out.
        let (mut offset, mut stride) = (0, mesh_bins);
        let mut place = |(bin, bins): (usize, usize)| {
            offset += bin * stride;
            stride *= bins;
            stride
        };
        place(energy);
        let nuclide_stride = place(parent);
        place((0, self.num_nuclide_bins()));
        place(material);
        place(cell);
        place(cosine);
        let score_stride = place(surface);
        Some(EventBins {
            offset,
            score_stride,
            nuclide_stride,
            mesh_bins,
            weight,
        })
    }

    /// The nuclide bins, one total without `nuclides`.
    fn nuclide_bins(&self) -> &[NuclideBin] {
        if self.nuclides.is_empty() {
            &[NuclideBin::Total]
        } else {
            &self.nuclides
        }
    }

    /// The mesh bin of element `bin`: with mesh parts, that of its part in
    /// the event's cell, `None` where the cell is no part of the element.
    #[inline]
    fn mesh_part(&self, bin: usize, cell_id: Option<u32>) -> Option<usize> {
        match &self.mesh_parts {
            Some(parts) => parts.bin(bin, cell_id),
            None => Some(bin),
        }
    }

    /// The overlay's cross section for one nuclide bin, `micro` giving a
    /// nuclide's microscopic one in barns.
    ///
    /// - **Material response** (`overlay.combine()`): the whole virtual
    ///   material as one macroscopic value `Σ_i N_i·σ_i` over the overlay's
    ///   own nuclides (`self.nuclides` is just `[Total]`).
    /// - **Nuclide overlay**: the nuclide's value at unit density, a total
    ///   bin the sum of the specific ones.
    fn overlay_xs_weighted(
        &self,
        overlay: &OverlayXsData,
        nuclide: &NuclideBin,
        micro: impl Fn(&str) -> f64,
    ) -> f64 {
        let xs = |name: &str| overlay.density(name) * micro(name);
        if overlay.combine() {
            return overlay.nuclide_names().iter().map(|n| xs(n)).sum();
        }
        match nuclide {
            NuclideBin::Specific(name) => xs(name),
            NuclideBin::Total => self
                .nuclides
                .iter()
                .filter_map(|n| match n {
                    NuclideBin::Specific(name) => Some(xs(name)),
                    NuclideBin::Total => None,
                })
                .sum(),
        }
    }

    /// The cross section `score` folds into the flux for one nuclide bin, the
    /// same under every estimator: the overlay's where the tally has one,
    /// else the cell material's (`photon` holding its photon ones). `None`
    /// where the score has none for this particle or nothing to add.
    ///
    /// A `total` reaction rate is the particle's own total interaction rate;
    /// any other neutron MT is a category error for a photon. Photon data is
    /// per element, so a cell material's nuclides get no share of it.
    fn response(
        &self,
        score: &Score,
        nuclide: &NuclideBin,
        event: &ScoreEvent,
        photon: Option<&MacroPhotonXS>,
    ) -> Option<f64> {
        let energy = event.energy;
        let xs = match event.particle_type {
            ParticleType::Neutron => {
                if matches!(score, Score::PhotonXS(_)) {
                    return None;
                }
                let mt = score.mt()?.as_i32();
                match (self.overlay_xs(), nuclide) {
                    (Some(overlay), _) => self.overlay_xs_weighted(overlay, nuclide, |name| {
                        overlay.lookup_neutron(name, mt, energy)
                    }),
                    (None, NuclideBin::Total) => {
                        event.material?.macro_xs_by_mt(mt, energy, event.urr_xs)
                    }
                    (None, NuclideBin::Specific(name)) => event
                        .material?
                        .macro_xs_by_mt_for_nuclide(name, mt, energy, event.urr_xs),
                }
            }
            ParticleType::Photon => {
                // One of the fields the element and macroscopic values share.
                macro_rules! component {
                    ($xs:expr) => {
                        match score {
                            Score::Heating(_) | Score::HeatingLocal(_) => $xs.heating,
                            Score::ReactionRate(r) if r.mt == Mt::TOTAL => $xs.total,
                            Score::PhotonXS(p) => match p.component {
                                PhotonComponent::Coherent => $xs.coherent,
                                PhotonComponent::Incoherent => $xs.incoherent,
                                PhotonComponent::Photoelectric => $xs.photoelectric,
                                PhotonComponent::PairProduction => $xs.pair_production,
                            },
                            _ => 0.0,
                        }
                    };
                }
                match (self.overlay_xs(), nuclide) {
                    (Some(overlay), _) => self.overlay_xs_weighted(overlay, nuclide, |name| {
                        overlay
                            .lookup_photon(name, energy)
                            .map_or(0.0, |xs| component!(xs))
                    }),
                    (None, NuclideBin::Total) => component!(photon?),
                    (None, NuclideBin::Specific(_)) => return None,
                }
            }
        };
        // Neutron KERMA (MT 301/901) is legitimately negative in endothermic
        // charged-particle windows (O16 at 7.4-13 MeV), and folds in there.
        let signed = matches!(score, Score::Heating(_) | Score::HeatingLocal(_));
        (xs > 0.0 || (signed && xs != 0.0)).then_some(xs)
    }

    /// Every score's contribution to an event of flux `flux`, whose material
    /// is at `density_factor` times its nominal density. An overlay is
    /// decoupled from the cell material and takes no factor.
    fn contributions(
        &self,
        event: &ScoreEvent,
        bins: &EventBins,
        flux: f64,
        density_factor: f64,
    ) -> Contributions {
        let reaction_flux = if self.multiply_density {
            flux * density_factor
        } else {
            flux
        };
        let looked_up;
        let photon = match event.photon_xs {
            None if event.particle_type == ParticleType::Photon
                && self.multiply_density
                && !self.scores.iter().all(|s| matches!(s, Score::Flux(_))) =>
            {
                looked_up = event.material.map(|m| m.calculate_photon_xs(event.energy));
                looked_up.as_ref()
            }
            known => known,
        };
        // Scored from the collision's own energy balance instead, by
        // `score_photon_heat`.
        let analog_heat = event.particle_type == ParticleType::Photon
            && self.multiply_density
            && self.estimator == crate::Estimator::Collision;
        let mut contributions = Contributions::new();
        for (i, score) in self.scores.iter().enumerate() {
            let offset = bins.offset + i * bins.score_stride;
            for (j, nuclide) in self.nuclide_bins().iter().enumerate() {
                let value = match score {
                    Score::Flux(_) => Some(flux),
                    Score::Heating(_) | Score::HeatingLocal(_) if analog_heat => None,
                    _ => self
                        .response(score, nuclide, event, photon)
                        .map(|xs| xs * reaction_flux),
                };
                if let Some(value) = value {
                    contributions.push((offset + j * bins.nuclide_stride, value));
                }
            }
        }
        contributions
    }

    /// Score the flight `track` that ends at `event`: `weight · length`, times
    /// each score's response, shared over the mesh bins the flight crosses.
    pub fn score_track_length(
        &self,
        score_fn: &mut dyn FnMut(usize, f64),
        event: &ScoreEvent,
        track: &Track,
    ) {
        let Some(bins) = self.event_bins(event, None) else {
            return;
        };
        let flux = track.length * event.weight * bins.weight;
        let contributions = self.contributions(event, &bins, flux, 1.0);
        // Before the possibly expensive mesh traversal.
        if contributions.is_empty() {
            return;
        }
        let mut score_mesh_bin = |bin: usize, length_fraction: f64| {
            if let Some(bin) = self
                .mesh_part(bin, event.cell_id)
                .filter(|&bin| bin < bins.mesh_bins)
            {
                for &(offset, value) in &contributions {
                    score_fn(offset + bin, value * length_fraction);
                }
            }
        };
        // Streamed, never collected: a track on a fine mesh crosses hundreds
        // of bins, and buffering them cost a quarter of the transport time.
        if let Some(mesh) = self.get_mesh_filter() {
            for crossing in mesh.get_bins_crossed_iter(track.start, event.position, track.direction)
            {
                score_mesh_bin(crossing.bin, crossing.length_fraction);
            }
            return;
        }
        #[cfg(feature = "mesh")]
        if let Some(mesh) = self.get_unstructured_mesh_filter() {
            for crossing in mesh.get_bins_crossed(track.start, event.position, track.direction) {
                score_mesh_bin(crossing.bin, crossing.length_fraction);
            }
            return;
        }
        for &(bin, value) in &contributions {
            score_fn(bin, value);
        }
    }

    /// Score a collision sampled against the macroscopic total `total_xs`:
    /// `weight / Σ_t`, times each score's response. It converges to what the
    /// track-length estimator does. Delta tracking also scores its
    /// track-length tallies this way, with the majorant as `total_xs`.
    ///
    /// `total_xs` is the local value, while the responses are the material's
    /// at its nominal density: `density_factor` is the ratio between the two
    /// (1 unless per-tet densities are set).
    ///
    /// A collision-estimator tally takes its photon heating from
    /// [`Self::score_photon_heat`].
    pub fn score_collision(
        &self,
        score_fn: &mut dyn FnMut(usize, f64),
        event: &ScoreEvent,
        total_xs: f64,
        density_factor: f64,
    ) {
        if total_xs <= 0.0 {
            return;
        }
        let Some((bins, mesh_bin)) = self.point_bins(event) else {
            return;
        };
        let flux = event.weight / total_xs * bins.weight;
        for (bin, value) in self.contributions(event, &bins, flux, density_factor) {
            if value != 0.0 {
                score_fn(bin + mesh_bin, value);
            }
        }
    }

    /// Score the weighted energy `heat` (eV) a photon collision deposits into
    /// the heating scores. `event` has the photon's energy before the
    /// collision.
    ///
    /// It takes the energy function, as every score does, but no `weight /
    /// Σ_t`: it is a deposit already. An overlay tally, which scores a
    /// per-atom KERMA in eV·barn, takes none of it.
    pub fn score_photon_heat(
        &self,
        score_fn: &mut dyn FnMut(usize, f64),
        event: &ScoreEvent,
        heat: f64,
    ) {
        if !self.multiply_density {
            return;
        }
        let Some((bins, mesh_bin)) = self.point_bins(event) else {
            return;
        };
        let value = heat * bins.weight;
        if value == 0.0 {
            return;
        }
        for (i, score) in self.scores.iter().enumerate() {
            if !matches!(score, Score::Heating(_) | Score::HeatingLocal(_)) {
                continue;
            }
            for (j, nuclide) in self.nuclide_bins().iter().enumerate() {
                if *nuclide == NuclideBin::Total {
                    let offset = i * bins.score_stride + j * bins.nuclide_stride;
                    score_fn(bins.offset + offset + mesh_bin, value);
                }
            }
        }
    }

    /// The bins of an event at a point, with the one mesh bin it is in.
    fn point_bins(&self, event: &ScoreEvent) -> Option<(EventBins, usize)> {
        let bins = self.event_bins(event, None)?;
        let element = if let Some(mesh) = self.get_mesh_filter() {
            mesh.get_bin(event.position)?
        } else {
            #[cfg(feature = "mesh")]
            if let Some(mesh) = self.get_unstructured_mesh_filter() {
                mesh.get_bin(event.position)?
            } else {
                0
            }
            #[cfg(not(feature = "mesh"))]
            0
        };
        let mesh_bin = self.mesh_part(element, event.cell_id)?;
        (mesh_bin < bins.mesh_bins).then_some((bins, mesh_bin))
    }

    /// Score one crossing of a surface into a surface-current tally.
    ///
    /// `mu` is the cosine between the particle's direction and the crossed
    /// surface's normal, which points to the surface's positive side
    /// (`Surface.above`). `current-above` counts crossings towards that side
    /// and `current-below` those towards `Surface.below`, each with positive
    /// weight; `current-net` adds the weight with the sign of `mu`, above
    /// minus below. For the outer surface of a convex body in vacuum nothing
    /// comes back, so above and net are both the leakage. A crossing on a surface
    /// the tally does not name, outside its cosine or energy bins, or by a
    /// particle its particle filter excludes, scores nothing.
    pub fn score_surface_crossing(
        &self,
        score_fn: &mut dyn FnMut(usize, f64),
        event: &ScoreEvent,
        surface_id: usize,
        mu: f64,
    ) {
        let Some(bins) = self.event_bins(event, Some((surface_id, mu))) else {
            return;
        };
        for (i, score) in self.scores.iter().enumerate() {
            if let Score::Current(current) = score
                && let Some(value) = current.contribution(event.weight, mu)
            {
                score_fn(bins.offset + i * bins.score_stride, value * bins.weight);
            }
        }
    }

    /// Whether this tally scores leakage. Validation keeps a leakage tally
    /// to leakage scores only, so the first score decides.
    #[inline]
    pub fn is_leakage_tally(&self) -> bool {
        matches!(self.scores.first(), Some(Score::Leakage(_)))
    }

    /// Score a particle leaving the geometry through a vacuum boundary, from
    /// the event's cell.
    pub fn score_leakage(&self, score_fn: &mut dyn FnMut(usize, f64), event: &ScoreEvent) {
        if let Some(bins) = self.event_bins(event, None) {
            for i in 0..self.scores.len() {
                score_fn(
                    bins.offset + i * bins.score_stride,
                    event.weight * bins.weight,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::mesh::MeshFilter;
    use crate::mesh::RegularRectangularMesh;
    use crate::{CellFilter, EnergyFilter, Estimator, MaterialFilter};

    fn neutron() -> ScoreEvent<'static> {
        ScoreEvent {
            particle_type: ParticleType::Neutron,
            energy: 15.0,
            weight: 0.5,
            position: [3.0, 0.5, 0.5],
            cell_id: Some(7),
            material: None,
            material_id: Some(4),
            urr_xs: None,
            photon_xs: None,
            parent_nuclide: None,
        }
    }

    /// Two flux scores binned by cell, material, energy and a 1x4 mesh.
    fn binned(estimator: Estimator) -> Tally {
        let mesh = RegularRectangularMesh::new([0.0; 3], [4.0, 1.0, 1.0], [4, 1, 1]);
        let mut tally = Tally::new();
        tally.estimator = estimator;
        tally.scores = vec![Score::Flux(FluxScore), Score::Flux(FluxScore)];
        tally.filters = vec![
            Filter::Mesh(MeshFilter::new(mesh)),
            Filter::Energy(EnergyFilter::new(vec![0.0, 10.0, 20.0, 30.0])),
            Filter::Material(MaterialFilter {
                material_ids: vec![3, 4],
            }),
            Filter::Cell(CellFilter::from_ids(vec![5, 6, 7])),
        ];
        tally
    }

    fn scored(score: impl FnOnce(&mut dyn FnMut(usize, f64))) -> Vec<(usize, f64)> {
        let mut scored = Vec::new();
        score(&mut |bin, value| scored.push((bin, value)));
        scored.sort_by_key(|s| s.0);
        scored
    }

    #[test]
    fn an_event_lands_in_the_bins_the_layout_gives() {
        let tally = binned(Estimator::Collision);
        let at = |score, mesh| tally.get_bin_index_7d(score, 2, 1, 0, 0, 1, mesh).unwrap();
        assert_eq!(
            scored(|out| tally.score_collision(out, &neutron(), 2.0, 1.0)),
            [(at(0, 3), 0.25), (at(1, 3), 0.25)]
        );
        // From x = 1 to 3: half the length in each of two elements.
        let track = Track {
            length: 2.0,
            start: [1.0, 0.5, 0.5],
            direction: [1.0, 0.0, 0.0],
        };
        let scores = scored(|out| tally.score_track_length(out, &neutron(), &track));
        let bins: Vec<usize> = scores.iter().map(|s| s.0).collect();
        assert_eq!(bins, [at(0, 1), at(0, 2), at(1, 1), at(1, 2)]);
        assert!(scores.iter().all(|s| (s.1 - 0.5).abs() < 1e-12));
    }

    #[test]
    fn an_event_outside_any_filter_scores_nothing() {
        let tally = binned(Estimator::Collision);
        let outside = [
            ScoreEvent {
                energy: 31.0,
                ..neutron()
            },
            ScoreEvent {
                cell_id: Some(1),
                ..neutron()
            },
            ScoreEvent {
                cell_id: None,
                ..neutron()
            },
            ScoreEvent {
                material_id: None,
                ..neutron()
            },
            ScoreEvent {
                position: [9.0; 3],
                ..neutron()
            },
        ];
        for event in outside {
            assert!(scored(|out| tally.score_collision(out, &event, 2.0, 1.0)).is_empty());
        }
    }

    #[test]
    fn photon_responses_read_the_photon_cross_sections() {
        let xs = MacroPhotonXS {
            total: 10.0,
            coherent: 1.0,
            incoherent: 2.0,
            photoelectric: 3.0,
            pair_production: 4.0,
            heating: 5.0,
        };
        let photon = ScoreEvent {
            particle_type: ParticleType::Photon,
            photon_xs: Some(&xs),
            ..neutron()
        };
        let mut tally = Tally::new();
        tally.scores = [
            "coherent-scatter",
            "incoherent-scatter",
            "photoelectric",
            "pair-production",
            "heating",
            "total",
            "(n,gamma)",
        ]
        .map(|s| s.parse().unwrap())
        .to_vec();
        let track = Track {
            length: 2.0,
            start: [1.0, 0.5, 0.5],
            direction: [1.0, 0.0, 0.0],
        };
        let along = |event: &ScoreEvent| scored(|out| tally.score_track_length(out, event, &track));
        let expected = [1.0, 2.0, 3.0, 4.0, 5.0, 10.0];
        assert_eq!(
            along(&photon),
            expected.into_iter().enumerate().collect::<Vec<_>>()
        );
        // A neutron in a void folds nothing in.
        assert!(along(&neutron()).is_empty());
        // The collision estimator takes its heating from the energy balance.
        tally.estimator = Estimator::Collision;
        let collided = scored(|out| tally.score_collision(out, &photon, 0.5, 1.0));
        assert_eq!(
            collided.iter().map(|s| s.0).collect::<Vec<_>>(),
            [0, 1, 2, 3, 5]
        );
        assert_eq!(
            scored(|out| tally.score_photon_heat(out, &photon, 9.0)),
            [(4, 9.0)]
        );
    }
}
