//! The twin's tallies, in the kernel's fixed point.

use super::super::urr_perturb::Partials;
use super::cross_sections::Bracket;
use super::Walk;
use crate::common::geometry::region_eval::surface_crossing_mu_cpu;
use crate::common::tallies::{
    energy_function_weight, rect_mesh_bin_at, rect_mesh_crossings, round_fixed_point_bits,
    TalliesPack, CURRENT_ABOVE, CURRENT_BELOW, CURRENT_NET, ESTIMATOR_COLLISION, ESTIMATOR_SURFACE,
    ESTIMATOR_TRACK_LENGTH, MESH_NONE, NOT_IN_TALLY, SCORE_ABSORPTION, SCORE_PER_MT, SCORE_TOTAL,
};
use crate::neutron::transport_inputs::GeometryInputs;

/// What the unresolved-resonance bands of a step changed, which its scores use
/// too. `fired == false` (the [`Default`]) changes nothing.
#[derive(Clone, Copy, Default)]
pub(in super::super) struct UrrScore<'a> {
    pub fired: bool,
    /// Added to the smooth MT 102, not used in its place. See
    /// `UrrPerturbation::capture_delta`.
    pub capture_delta: f64,
    pub sigma_elastic: f64,
    /// See `UrrPerturbation::slab_deltas`.
    pub slab_deltas: &'a [(u32, Partials)],
}

impl UrrScore<'_> {
    /// What the sampled band moved MT `mt` of the nuclide with stream key
    /// `key`; zero outside its table. Twin of `urr_nuclide_score_delta`.
    fn nuclide_delta(&self, key: u32, mt: u32) -> f64 {
        let Some((_, d)) = self.slab_deltas.iter().find(|(k, _)| *k == key) else {
            return 0.0;
        };
        match mt {
            1 => d.total(),
            2 => d.elastic,
            18 => d.fission,
            27 => d.absorption + d.fission,
            102 => d.absorption,
            _ => 0.0,
        }
    }
}

/// The energy a particle scores at and the cross sections it scores with.
#[derive(Clone, Copy, Default)]
pub(in super::super) struct Scored<'a> {
    pub energy: f64,
    pub log_e: f64,
    pub total: f64,
    /// Without fission.
    pub absorption: f64,
    pub fission: f64,
    pub material: usize,
    /// Where the energy falls on the grid of the per-MT tables.
    pub bracket: Bracket,
    pub urr: UrrScore<'a>,
}

/// The tallies and the cross sections they score.
pub(in super::super) struct ScoreTables<'a> {
    pub tallies: &'a TalliesPack,
    pub n_cells: usize,
    pub n_grid: usize,
    /// Each material's scored cross sections, `n_mts` rows of `n_grid` points.
    pub per_mt: &'a [f64],
    pub n_mts: usize,
}

/// The bin of the increasing `edges` that holds `log_e`, or `None` outside
/// them. Bin `k` covers `(edges[k], edges[k + 1]]`, as the CPU's
/// `EnergyFilter::get_bin` has it, and the first includes its lower edge.
pub(in super::super) fn log_edges_bin(edges: &[f64], log_e: f64) -> Option<usize> {
    let inside = edges[0] <= log_e && log_e <= edges[edges.len() - 1];
    inside.then(|| {
        edges
            .partition_point(|&edge| edge < log_e)
            .saturating_sub(1)
    })
}

impl ScoreTables<'_> {
    /// Score a flight of `distance` from where the particle is.
    pub fn track_length(
        &self,
        cell: usize,
        xs: &Scored<'_>,
        walk: &Walk,
        distance: f64,
        out: &mut [u64],
    ) {
        for t in self.of_estimator(ESTIMATOR_TRACK_LENGTH) {
            let bin = self.bin(
                t,
                self.tallies.cell_to_bin[t * self.n_cells + cell],
                xs.log_e,
            );
            let Some((bin, score)) = bin.and_then(|bin| Some((bin, self.score(t, xs)?))) else {
                continue;
            };
            let weight = walk.weight;
            match self.mesh(t) {
                None => self.add(t, bin, distance * score * weight, out),
                Some(mesh) => rect_mesh_crossings(
                    mesh,
                    walk.position,
                    [0, 1, 2].map(|k| walk.position[k] + walk.direction[k] * distance),
                    walk.direction,
                    |voxel, share| {
                        let contribution = distance * share * score * weight;
                        self.add(t, bin + voxel as usize, contribution, out)
                    },
                ),
            }
        }
    }

    /// Score a collision where the particle is.
    pub fn collision(&self, cell: usize, xs: &Scored<'_>, walk: &Walk, out: &mut [u64]) {
        for t in self.of_estimator(ESTIMATOR_COLLISION) {
            let bin = self.bin(
                t,
                self.tallies.cell_to_bin[t * self.n_cells + cell],
                xs.log_e,
            );
            let hit = bin.and_then(|bin| {
                let voxel = match self.mesh(t) {
                    None => 0,
                    Some(mesh) => rect_mesh_bin_at(mesh, walk.position)?,
                };
                Some((bin + voxel as usize, self.score(t, xs)?))
            });
            if let Some((bin, score)) = hit {
                self.add(t, bin, score * walk.weight / xs.total, out);
            }
        }
    }

    /// Score the current through `surface`, which the particle is on and about
    /// to cross.
    pub fn surface_crossing(
        &self,
        geometry: &GeometryInputs,
        surface: usize,
        log_e: f64,
        walk: &Walk,
        out: &mut [u64],
    ) {
        if !self.tallies.has_surface_tallies() {
            return;
        }
        let ([x, y, z], [u, v, w]) = (walk.position, walk.direction);
        let mu = surface_crossing_mu_cpu(
            &geometry.surface_types,
            &geometry.surface_params,
            surface as u32,
            x,
            y,
            z,
            u,
            v,
            w,
        );
        let above = mu >= 0.0;
        let n_surfaces = geometry.surface_types.len();
        for t in self.of_estimator(ESTIMATOR_SURFACE) {
            let surface_bin = self.tallies.surface_to_bin[t * n_surfaces + surface];
            let current = match self.tallies.score_data[t] {
                CURRENT_ABOVE if above => walk.weight,
                CURRENT_BELOW if !above => walk.weight,
                CURRENT_NET if above => walk.weight,
                CURRENT_NET => -walk.weight,
                _ => continue,
            };
            let bin = self.bin(t, surface_bin, log_e);
            if let Some((bin, value)) = bin.zip(self.weighted(t, walk.energy, current)) {
                self.add(t, bin, value, out);
            }
        }
    }

    fn of_estimator(&self, estimator: u32) -> impl Iterator<Item = usize> + '_ {
        (0..self.tallies.n_tallies() as usize)
            .filter(move |&t| self.tallies.is_collision[t] == estimator)
    }

    /// Tally `t`'s first slot (its first voxel) for a cell's or a surface's bin
    /// and an energy, or `None` when the tally leaves either out.
    fn bin(&self, t: usize, spatial_bin: u32, log_e: f64) -> Option<usize> {
        if spatial_bin == NOT_IN_TALLY {
            return None;
        }
        let tallies = self.tallies;
        let n_bins = tallies.n_bins_per_tally[t] as usize;
        let edges = &tallies.log_edges[tallies.edges_offsets[t] as usize..][..n_bins + 1];
        let energy_bin = log_edges_bin(edges, log_e)?;
        Some((spatial_bin as usize * n_bins + energy_bin) * tallies.n_mesh_per_tally[t] as usize)
    }

    /// The parameters of tally `t`'s mesh, if it has one.
    fn mesh(&self, t: usize) -> Option<&[f64]> {
        let tallies = self.tallies;
        let offsets = &tallies.mesh_params_offsets;
        (tallies.mesh_kind[t] != MESH_NONE)
            .then(|| &tallies.mesh_params[offsets[t] as usize..offsets[t + 1] as usize])
    }

    /// `score` times tally `t`'s energy function, or `None` where `energy` is
    /// off the function's table, which drops the event.
    fn weighted(&self, t: usize, energy: f64, score: f64) -> Option<f64> {
        let offsets = &self.tallies.efunc_offsets;
        let (first, end) = (offsets[t] as usize, offsets[t + 1] as usize);
        if end <= first {
            return Some(score);
        }
        energy_function_weight(&self.tallies.efunc_params, first, energy).map(|w| score * w)
    }

    /// What tally `t` scores for a unit track length of unit weight.
    fn score(&self, t: usize, xs: &Scored<'_>) -> Option<f64> {
        self.weighted(t, xs.energy, self.factor(t, xs))
    }

    fn add(&self, t: usize, bin: usize, value: f64, out: &mut [u64]) {
        let slot = &mut out[self.tallies.out_offsets[t] as usize + bin];
        let bits = round_fixed_point_bits(value, self.tallies.fixed_point_scales[t]);
        *slot = slot.wrapping_add(bits);
    }

    /// The cross section tally `t` scores, 1 for a flux. Where a band changed
    /// it, the changed one, which is what the particle flew with.
    pub fn factor(&self, t: usize, xs: &Scored<'_>) -> f64 {
        let tallies = self.tallies;
        match tallies.score_kinds[t] {
            SCORE_TOTAL => xs.total,
            // MT 27: `absorption` leaves fission out.
            SCORE_ABSORPTION => xs.absorption + xs.fission,
            SCORE_PER_MT => {
                let (mt, key) = (tallies.score_mt[t], tallies.score_urr_key[t]);
                if xs.urr.fired && key == 0 {
                    match mt {
                        27 => return xs.absorption + xs.fission,
                        2 => return xs.urr.sigma_elastic,
                        18 => return xs.fission,
                        _ => {}
                    }
                }
                let row = (xs.material * self.n_mts + tallies.score_data[t] as usize) * self.n_grid;
                let smooth = xs.bracket.read(self.per_mt, row);
                if !xs.urr.fired {
                    smooth
                } else if key != 0 {
                    (smooth + xs.urr.nuclide_delta(key, mt)).max(0.0)
                } else if mt == 102 {
                    // Not the perturbed disappearance, which has every nuclide's
                    // (n,p) and (n,alpha) in it.
                    (smooth + xs.urr.capture_delta).max(0.0)
                } else {
                    smooth
                }
            }
            _ => 1.0,
        }
    }
}
