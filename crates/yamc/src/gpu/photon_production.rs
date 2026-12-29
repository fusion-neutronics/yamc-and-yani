//! The per-material tables the neutron kernel makes photons from: prompt
//! secondary photons, and the decay photons of an N1S run.

use yamc_materials::material::Material;

use super::error::{GpuDispatchError, GpuTranslateError};
use super::translate::nuclides_in_slab_order;
use crate::geometry::Geometry;

/// Build one `GpuPhotonProductionXs` per material (in `geometry.materials`
/// order -- the same order `cell_to_material` indexes) and pack them into the
/// flat coupled inputs the neutron kernel reads at the photon-emission site.
/// Mirrors `build_xs_score_per_mt`'s per-material nuclide+density extraction.
pub(super) fn build_coupled_photon_inputs(
    geometry: &Geometry,
    log_energy_grid: &[f64],
    n_material_slots: usize,
) -> Result<yamc_gpu::neutron::transport::CoupledPhotonInputs, GpuDispatchError> {
    use yamc_gpu::neutron::transport::CoupledPhotonInputs;
    use yamc_gpu::neutron::xs::photon_production::{
        extract_photon_production_xs, GpuPhotonProductionXs,
    };

    let mut tables = Vec::with_capacity(n_material_slots);
    for material in &geometry.materials {
        let atoms_per_bcm = material
            .get_atoms_per_barn_cm()
            .map_err(|e| coupled_xs_error(material, e.to_string()))?;
        let mat_name = material
            .name
            .clone()
            .unwrap_or_else(|| format!("material_{:?}", material.get_material_id()));
        let mut weighted: Vec<(&yamc_nuclide::Nuclide, f64)> = Vec::new();
        // Nuclide-name order, the slab order the translator gives the
        // material's nuclides, so a product's channel key names its nuclide's
        // probability-table slab.
        for (name, density) in nuclides_in_slab_order(&atoms_per_bcm) {
            let Some(nuclide_arc) = material.nuclide_data.get(name) else {
                return Err(GpuDispatchError::Translate(
                    GpuTranslateError::NoLoadedTemperature {
                        nuclide: name.clone(),
                        material: mat_name.clone(),
                    },
                ));
            };
            weighted.push((nuclide_arc.as_ref(), density));
        }
        let table =
            extract_photon_production_xs(&weighted, material.temperature(), log_energy_grid)
                .map_err(|e| coupled_xs_error(material, e.to_string()))?;
        tables.push(table);
    }
    // Append a non-emitting void slot per synthetic void material the
    // neutron translation added (`n_material_slots` is the material-row
    // count the kernel sees; `geometry.materials` covers only the real
    // ones). The neutron kernel never samples it -- emission is gated
    // behind `collide_first`, false in a void cell -- but the per-
    // material offset tables must still be in-bounds for the void index.
    for _ in geometry.materials.len()..n_material_slots {
        tables.push(GpuPhotonProductionXs::void(log_energy_grid.len()));
    }
    Ok(CoupledPhotonInputs::from_materials(&tables))
}

/// Linearly interpolate `src` (defined on the nuclide's `src_grid`, linear E)
/// onto `master_grid` (linear E). Mirrors the kernel's linear-E interpolation
/// and the CPU `interp_value` / `Material::lookup_xs` convention. Below/above
/// the source grid the endpoints are held (the source grids span the relevant
/// neutron energy range; N1S yields are zero in the thermal tail anyway).
fn resample_linear_e(src: &[f64], src_grid: &[f64], master_grid: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; master_grid.len()];
    if src.is_empty() || src_grid.len() != src.len() {
        return out;
    }
    for (o, &e) in out.iter_mut().zip(master_grid.iter()) {
        // partition_point: first index with src_grid[i] > e.
        let hi = src_grid.partition_point(|&x| x <= e);
        if hi == 0 {
            *o = src[0];
        } else if hi >= src_grid.len() {
            *o = src[src.len() - 1];
        } else {
            let e_lo = src_grid[hi - 1];
            let e_hi = src_grid[hi];
            let denom = e_hi - e_lo;
            let frac = if denom > 0.0 { (e - e_lo) / denom } else { 0.0 };
            *o = src[hi - 1] + (src[hi] - src[hi - 1]) * frac;
        }
    }
    out
}

/// Append a N1S channel's spectrum to `table` in the layout the kernel reads
/// (`decay_photon_emission` documents it), pushing its base, count and kind.
/// Returns false, appending nothing, when the spectrum holds no emission to
/// draw from.
fn pack_decay_photon_spectrum(
    spectrum: &yamc_physics::photon::decay_photon_production::DecayPhotonSpectrum,
    table: &mut yamc_gpu::neutron::transport::MaterialDecayTable,
) -> bool {
    use yamc_gpu::neutron::transport::{
        DECAY_SPECTRUM_HISTOGRAM, DECAY_SPECTRUM_LINEAR_LINEAR, DECAY_SPECTRUM_LINES,
    };
    use yamc_physics::photon::decay_photon_production::DecayPhotonSpectrum;
    let e_base = table.ch_energies.len() as u32;
    let (count, kind) = match spectrum {
        DecayPhotonSpectrum::Lines {
            energies,
            intensities,
        } => {
            let total: f64 = intensities.iter().sum();
            if energies.is_empty() || total <= 0.0 {
                return false;
            }
            // Cumulative intensity CDF, normalized to 1.0 at the last line.
            let mut cum = 0.0_f64;
            for (&e, &inten) in energies.iter().zip(intensities.iter()) {
                cum += inten;
                table.ch_energies.push(e);
                table.ch_intensity_cdf.push(cum / total);
            }
            (energies.len(), DECAY_SPECTRUM_LINES)
        }
        DecayPhotonSpectrum::Continuum {
            energies,
            densities,
            interpolation,
            cumulative,
        } => {
            let Some(&total) = cumulative.last() else {
                return false;
            };
            if total <= 0.0 {
                return false;
            }
            let kind = match interpolation {
                yani::Interpolation::Histogram => DECAY_SPECTRUM_HISTOGRAM,
                yani::Interpolation::LinearLinear => DECAY_SPECTRUM_LINEAR_LINEAR,
                other => unreachable!(
                    "DecayPhotonSpectrum::Continuum is built through Continuum::new, which \
                     refuses the {} law",
                    other.name()
                ),
            };
            // The points beside the running integral at each, then the
            // densities; both divided by the whole integral so the kernel's
            // uniform draw is the share directly.
            table.ch_energies.extend_from_slice(energies);
            table.ch_intensity_cdf.push(0.0);
            table
                .ch_intensity_cdf
                .extend(cumulative.iter().map(|c| c / total));
            table
                .ch_energies
                .extend(std::iter::repeat_n(0.0, energies.len()));
            table
                .ch_intensity_cdf
                .extend(densities.iter().map(|y| y / total));
            (energies.len(), kind)
        }
    };
    table.ch_e_base.push(e_base);
    table.ch_e_count.push(count as u32);
    table.ch_e_kind.push(kind);
    true
}

/// Build the per-material N1S decay-photon tables for the GPU neutron kernel,
/// in `geometry.materials` order (the same order `cell_to_material` indexes).
///
/// For each material, every nuclide with precomputed `DecayPhotonNuclideData`
/// contributes its channels: each channel's reaction XS and aggregate
/// photon-production XS are resampled onto the shared `log_energy_grid` and
/// scaled by the nuclide's atom density `N_n` (atoms/barn-cm), giving the
/// macroscopic weighted XS the kernel sums to `y_t`. Each channel carries its
/// parent-nuclide id (`target_id`, the chain emitter) and its discrete decay
/// spectrum as a cumulative-intensity CDF.
///
/// `decay_data` is indexed by `(NuclideId.get() - 1)`; `registry` maps a
/// material nuclide name to its id. The ids match the ones the tally's
/// `ParentNuclideFilter` was resolved against (both come from the registry
/// `prepare_decay_photon_data_for_gpu` built), so the GPU parent tag and the
/// filter bin agree.
pub(super) fn build_decay_photon_inputs(
    geometry: &Geometry,
    decay_data: &[Vec<yamc_physics::photon::decay_photon_production::DecayPhotonNuclideData>],
    registry: &yamc_nuclide::nuclide_registry::NuclideRegistry,
    log_energy_grid: &[f64],
    n_material_slots: usize,
) -> Result<yamc_gpu::neutron::transport::DecayPhotonInputs, GpuDispatchError> {
    use yamc_gpu::neutron::transport::{DecayPhotonInputs, MaterialDecayTable};

    let n_grid = log_energy_grid.len();
    let energy_grid: Vec<f64> = log_energy_grid.iter().map(|&le| le.exp()).collect();

    let mut tables = Vec::with_capacity(n_material_slots);
    for material in &geometry.materials {
        let atoms_per_bcm = material
            .get_atoms_per_barn_cm()
            .map_err(|e| coupled_xs_error(material, e))?;

        let mut table = MaterialDecayTable {
            photon_prod: vec![0.0_f64; n_grid],
            ..Default::default()
        };

        // Nuclide-name order, the translator's slab order: `nuclide_idx` is
        // the nuclide's slab within the material, for the channel key.
        for (nuclide_idx, (name, density)) in nuclides_in_slab_order(&atoms_per_bcm)
            .into_iter()
            .enumerate()
        {
            let Some(id) = registry.lookup(name) else {
                continue;
            };
            let slot = id.get() as usize - 1;
            let Some(temps) = decay_data.get(slot) else {
                continue;
            };
            if temps.is_empty() {
                continue;
            }
            let Some(nuclide_arc) = material.nuclide_data.get(name) else {
                continue;
            };
            let temp_idx = nuclide_arc
                .get_temp_idx(material.temperature())
                .unwrap_or(0)
                .min(temps.len().saturating_sub(1));
            let Some(decay_nuc) = temps.get(temp_idx) else {
                continue;
            };
            let Some(fast_grid) = nuclide_arc.fast_xs.get(temp_idx) else {
                continue;
            };
            let src_grid = &fast_grid.energy;

            for ch in &decay_nuc.channels {
                if ch.yield_constant <= 0.0 {
                    continue;
                }
                // The spectrum goes in first, so a channel with nothing to draw
                // adds no row to photon_prod that no channel could answer.
                if !pack_decay_photon_spectrum(&ch.spectrum, &mut table) {
                    continue;
                }
                // Macroscopic weighted reaction xs on the master grid:
                // N_n * micro_rxn_xs(E) * yield_constant. The kernel sums these
                // rows to the aggregate photon_prod and selects channels by the
                // cumulative of the interpolated values -- matching the CPU
                // `sample_decay_photons` channel walk.
                let micro = resample_linear_e(&ch.xs, src_grid, &energy_grid);
                let mut row = vec![0.0_f64; n_grid];
                for (r, &m) in row.iter_mut().zip(micro.iter()) {
                    let v = m * density * ch.yield_constant;
                    *r = v;
                }
                for (g, &v) in row.iter().enumerate() {
                    table.photon_prod[g] += v;
                }

                table.ch_xs.extend_from_slice(&row);
                table.ch_parent_id.push(ch.target_id.get() as u32);
                table.ch_channel_key.push(
                    nuclide_idx as u32 * 8
                        + yamc_physics::photon::photon_production::channel_class(ch.mt),
                );
            }
        }

        tables.push(table);
    }

    // Append a non-emitting void slot per synthetic void material the neutron
    // translation added (`n_material_slots` is the material-row count the kernel
    // sees; `geometry.materials` covers only the real ones). The neutron kernel
    // never samples it -- decay emission is gated behind a collision, which a
    // `sigma_t = 0` void cell never has -- but the per-material offset tables
    // (`meta`) must still be in-bounds for the void index. Mirrors
    // `build_coupled_photon_inputs`.
    for _ in geometry.materials.len()..n_material_slots {
        tables.push(MaterialDecayTable::void(n_grid));
    }

    Ok(DecayPhotonInputs::from_materials(&tables, n_grid))
}

fn coupled_xs_error(material: &Material, reason: String) -> GpuDispatchError {
    let mat_name = material
        .name
        .clone()
        .unwrap_or_else(|| format!("material_{:?}", material.get_material_id()));
    GpuDispatchError::Translate(GpuTranslateError::CellRegionUnsupported {
        cell_id: None,
        reason: format!("coupled photon-production XS extraction for `{mat_name}`: {reason}"),
    })
}

#[cfg(test)]
mod tests;
