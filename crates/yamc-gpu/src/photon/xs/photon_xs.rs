//! GPU-side photon cross-section extraction.
//!
//! Mirrors `nuclide_xs.rs` for the photon side: aggregate the
//! material's per-element micro photon XS into per-material macro
//! arrays on a unified energy grid, plus a per-material Rayleigh
//! coherent form-factor table (single-dominant-element approximation,
//! the element chosen by largest coherent macroscopic XS contribution --
//! see `dominant_element_for_reaction`).
//!
//! ## What's modelled
//!
//! - Total photon XS, partitioned into:
//!   - Coherent (Rayleigh)
//!   - Incoherent (Compton)
//!   - Photoelectric (sum over subshells)
//!   - Pair production (nuclear + electron)
//! - Macroscopic photon heating / KERMA XS, aggregated the SAME way
//!   the CPU `Material::calculate_photon_xs` does (density-weighted sum
//!   of each element's `ElementMicroXS.heating`). The kernel scores
//!   photon `Score::Heating` / `Score::HeatingLocal` tallies (MT 301 /
//!   901) by interpolating this array linearly, exactly mirroring the
//!   CPU track-length photon-heating estimate.

use std::sync::Arc;

use yamc_element::photon::PhotonInteraction;

/// Per-material photon cross-section data ready for upload to the
/// GPU photon transport kernel.
#[derive(Clone, Debug)]
pub struct GpuPhotonXs {
    /// `ln(energy[i])` for each grid point. Same length as the
    /// `xs_*` arrays below.
    pub log_energy_grid: Vec<f64>,
    /// Macroscopic total photon XS per material at each energy grid
    /// point, flat `[n_materials × n_grid]`.
    pub xs_total: Vec<f64>,
    /// Coherent (Rayleigh) macroscopic XS.
    pub xs_coherent: Vec<f64>,
    /// Incoherent (Compton) macroscopic XS.
    pub xs_incoherent: Vec<f64>,
    /// Photoelectric macroscopic XS (sum of all subshells).
    pub xs_photoelectric: Vec<f64>,
    /// Pair-production macroscopic XS (nuclear + electron pair).
    pub xs_pair: Vec<f64>,
    /// Macroscopic photon heating / KERMA XS (eV·barn × atom density,
    /// i.e. eV/cm per unit flux). Density-weighted sum of each
    /// element's `ElementMicroXS.heating` -- identical aggregation and
    /// interpolation form to the CPU `Material::calculate_photon_xs`
    /// `.heating` field that a `Score::Heating` photon tally scores.
    /// Same flat `[n_materials × n_grid]` layout as the `xs_*` arrays;
    /// the kernel interpolates it linearly just like the other
    /// components.
    pub xs_heating: Vec<f64>,
    /// Per-(element, energy) macroscopic total photon xs on the master grid,
    /// flat `[n_slab × n_grid]`, in the SAME element order as
    /// [`super::form_factors::ElementTables`]. This is the per-collision element-selection weight table
    /// (`atom_density × micro.total`), consumed by
    /// `PhotonElementSelectInputs::from_materials`.
    pub elem_macro_total: Vec<f64>,
    /// Per-material element count, length `n_materials` (excludes void slots
    /// the caller appends as empty triple lists -> count 0). Used to build the
    /// `mat_elem_meta` offset/count table.
    pub elem_counts: Vec<u32>,
}

/// How far below an edge, in ln E, the lower point of an edge pair is
/// evaluated.
///
/// Far enough that `calculate_xs_ln`'s search lands in the interval below the
/// edge (an ulp of ln E is about 2e-15 over the photon range), and close enough
/// that every continuous cross section there is its value at the edge to nine
/// digits.
pub const EDGE_BELOW_LN: f64 = 1e-9;

/// The GPU photon energy grid, in ln E: the first element's grid, with every
/// subshell edge of every element held as two points at the same energy.
///
/// The kernel interpolates linearly between grid points and finds its interval
/// with a lower-bound search, so an energy just below an edge takes the
/// interval that ends on the pair's lower point, and one just above takes the
/// interval that starts on its upper point. No interval spans an edge, which a
/// grid with one point per energy cannot avoid: it smears the jump across the
/// interval on one side of the edge, or for an element other than the first,
/// across whichever interval holds it. The lower point of each pair is
/// evaluated [`EDGE_BELOW_LN`] below the edge ([`is_below_edge`]).
///
/// An edge on an element's first grid point is not a step on that grid and is
/// left single.
pub fn photon_energy_grid(materials: &[Vec<(String, Arc<PhotonInteraction>, f64)>]) -> Vec<f64> {
    let Some((_, first_element, _)) = materials.iter().find_map(|nucs| nucs.first()) else {
        return Vec::new();
    };
    let mut edges: Vec<f64> = materials
        .iter()
        .flatten()
        .flat_map(|(_, el, _)| {
            el.shells
                .iter()
                .filter(|shell| shell.threshold > 0)
                .filter_map(|shell| el.energy.get(shell.threshold).copied())
        })
        .collect();
    edges.sort_by(f64::total_cmp);
    edges.dedup();

    let mut points: Vec<f64> = first_element.energy.clone();
    points.extend_from_slice(&edges);
    points.sort_by(f64::total_cmp);
    points.dedup();

    let mut grid = Vec::with_capacity(points.len() + edges.len());
    for p in points {
        if edges.binary_search_by(|e| e.total_cmp(&p)).is_ok() {
            grid.push(p);
        }
        grid.push(p);
    }
    grid
}

/// Whether point `i` of a [`photon_energy_grid`] is the lower point of an edge
/// pair, so is evaluated just below the edge rather than on it.
pub fn is_below_edge(log_energy_grid: &[f64], i: usize) -> bool {
    i + 1 < log_energy_grid.len() && log_energy_grid[i] == log_energy_grid[i + 1]
}

/// Build photon-side flat-buffer inputs for a list of materials,
/// each carrying `(element_name, element_arc, atom_density)` triples.
///
/// All materials are evaluated on one [`photon_energy_grid`]: the first
/// material's first element's grid, with every element's subshell edges held
/// as pairs.
pub fn extract_photon_material_xs(
    materials: &[Vec<(String, Arc<PhotonInteraction>, f64)>],
) -> GpuPhotonXs {
    if materials.is_empty() {
        return GpuPhotonXs {
            log_energy_grid: Vec::new(),
            xs_total: Vec::new(),
            xs_coherent: Vec::new(),
            xs_incoherent: Vec::new(),
            xs_photoelectric: Vec::new(),
            xs_pair: Vec::new(),
            xs_heating: Vec::new(),
            elem_macro_total: Vec::new(),
            elem_counts: Vec::new(),
        };
    }

    // Master energy grid: the first material's first element's grid
    // (`PhotonInteraction::energy` is already `ln(E)`), with every element's
    // subshell edges as pairs.
    assert!(
        materials.iter().any(|nucs| !nucs.is_empty()),
        "at least one material with at least one element"
    );
    let log_energy_grid = photon_energy_grid(materials);
    let n_grid = log_energy_grid.len();

    let n_mat = materials.len();
    let n_slab: usize = materials.iter().map(|m| m.len()).sum();
    let mut xs_total = vec![0.0_f64; n_mat * n_grid];
    let mut xs_coherent = vec![0.0_f64; n_mat * n_grid];
    let mut xs_incoherent = vec![0.0_f64; n_mat * n_grid];
    let mut xs_photoelectric = vec![0.0_f64; n_mat * n_grid];
    let mut xs_pair = vec![0.0_f64; n_mat * n_grid];
    let mut xs_heating = vec![0.0_f64; n_mat * n_grid];
    // The selection weights are keyed by ELEMENT slab (one slab per element,
    // concatenated material-major), so the kernel can read the element it picks.
    let mut elem_macro_total = vec![0.0_f64; n_slab * n_grid];
    let mut elem_counts = vec![0u32; n_mat];
    let mut slab_base: usize = 0;

    for (m, mat_elements) in materials.iter().enumerate() {
        elem_counts[m] = mat_elements.len() as u32;

        // Aggregate macroscopic XS at each energy grid point. The
        // `PhotonInteraction.calculate_xs` returns micro XS (barns);
        // multiply by atom density to get macro and sum across
        // elements. The first element's ln-energy grid is the
        // master -- re-evaluate each element's micro XS at every
        // master-grid energy with `calculate_xs_ln`, from the grid's own
        // ln(E) so a point on an element's edge finds that edge, and from
        // just below it for the lower point of an edge pair.
        let mat_off = m * n_grid;
        for (i, &grid_log_e) in log_energy_grid.iter().enumerate() {
            let log_e = if is_below_edge(&log_energy_grid, i) {
                grid_log_e - EDGE_BELOW_LN
            } else {
                grid_log_e
            };
            let energy = log_e.exp();
            let mut t = 0.0_f64;
            let mut coh = 0.0_f64;
            let mut inc = 0.0_f64;
            let mut photo = 0.0_f64;
            let mut pair = 0.0_f64;
            let mut heat = 0.0_f64;
            for (e, (_, el, density)) in mat_elements.iter().enumerate() {
                let micro = el.calculate_xs_ln(energy, log_e);
                let elem_total = density * micro.total;
                t += elem_total;
                coh += density * micro.coherent;
                inc += density * micro.incoherent;
                photo += density * micro.photoelectric;
                pair += density * micro.pair_production;
                // Density-weighted heating, mirroring CPU
                // `Material::calculate_photon_xs`: `micro.heating` is
                // the element's KERMA value, computed from the Compton,
                // photoelectric and pair-production components.
                heat += density * micro.heating;
                // Per-element macro total -- the selection weight the kernel
                // samples the interacting element from, mirroring
                // CPU `Material::sample_element`'s `atom_density × micro.total`.
                elem_macro_total[(slab_base + e) * n_grid + i] = elem_total;
            }
            xs_total[mat_off + i] = t;
            xs_coherent[mat_off + i] = coh;
            xs_incoherent[mat_off + i] = inc;
            xs_photoelectric[mat_off + i] = photo;
            xs_pair[mat_off + i] = pair;
            xs_heating[mat_off + i] = heat;
        }

        slab_base += mat_elements.len();
    }

    GpuPhotonXs {
        log_energy_grid,
        xs_total,
        xs_coherent,
        xs_incoherent,
        xs_photoelectric,
        xs_pair,
        xs_heating,
        elem_macro_total,
        elem_counts,
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_empty_materials() {
        let xs = extract_photon_material_xs(&[]);
        assert!(xs.log_energy_grid.is_empty());
        assert!(xs.xs_total.is_empty());
    }
}
