//! Arrow IPC format reader for photon (photoatomic) nuclear data.
//!
//! Reads a `.arrow/` directory containing pre-computed photon interaction data.
//! Directory structure:
//! ```text
//! Fe.arrow/
//! ├── version.json
//! ├── element.arrow       # Z, energy grid, all XS (raw + ln), form factors
//! ├── subshells.arrow     # per-subshell photoionization + transitions
//! ├── compton.arrow       # a Compton profile per subshell
//! └── bremsstrahlung.arrow # DCS tables (already truncated at cutoff)
//! ```

use crate::compton::{ComptonElectrons, ComptonProfile, ComptonShell};
use crate::photon::{ElectronSubshell, PhotonInteraction, ShellCrossSections, SUBSHELLS};
use crate::photon_log::log_transform_xs;
use crate::relaxation::{Emitted, Transition, Transitions};
use yamc_nuclide::arrow_helpers::{
    get_f64, get_f64_list, get_i32, get_i32_list, get_str, read_arrow_file, try_get_f64_list,
};
use yamc_nuclide::reaction_product::Tabulated1D;

use arrow_array::RecordBatch;

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

// =============================================================================
// Main reader
// =============================================================================

/// Read photon interaction data from an Arrow IPC directory, to LOOK at it.
///
/// Same read as [`read_photon_interaction_from_arrow`], with one difference
/// that matters to a caller holding a directory up for inspection rather than
/// loading a library to simulate with: it publishes none of the process-wide
/// grids. Those are first-write-wins, so an ordinary read of a candidate
/// directory installs its TTB grids over the ones every later element load in
/// the process uses, and a same-length grid with different values does it with
/// no error at all.
///
/// The returned data is identical either way. Nothing in the read path reads
/// those grids back; they are consumed later, by transport.
pub fn inspect_photon_interaction_from_arrow(
    dir: &Path,
) -> Result<PhotonInteraction, Box<dyn Error>> {
    let _suppressed = crate::photon::SharedGridsSuppressed::new();
    read_photon_interaction_from_arrow(dir)
}

/// Read photon interaction data from an Arrow IPC directory.
pub fn read_photon_interaction_from_arrow(dir: &Path) -> Result<PhotonInteraction, Box<dyn Error>> {
    // 1. Read element.arrow
    let elem_batch = read_arrow_file(&dir.join("element.arrow"))?;

    let name = get_str(&elem_batch, "name", 0)?;
    let z = get_i32(&elem_batch, "Z", 0)? as u32;

    // Energy grid: use pre-computed ln(energy)
    let energy = get_f64_list(&elem_batch, "ln_energy", 0)?;
    let n_energy = energy.len();

    // Cross sections: read raw values and apply safe_log
    // to ensure consistent clamping of zero/tiny values to -900.
    let coherent_xs_raw = get_f64_list(&elem_batch, "coherent_xs", 0)?;
    let incoherent_xs_raw = get_f64_list(&elem_batch, "incoherent_xs", 0)?;
    let photoelectric_xs_raw = get_f64_list(&elem_batch, "photoelectric_xs", 0)?;
    let coherent_xs = log_transform_xs(&coherent_xs_raw);
    let incoherent_xs = log_transform_xs(&incoherent_xs_raw);
    let photoelectric_total_xs = log_transform_xs(&photoelectric_xs_raw);

    // Pair production
    let pp_nuclear_raw = try_get_f64_list(&elem_batch, "pair_production_nuclear_xs", 0);
    let pp_electron_raw = try_get_f64_list(&elem_batch, "pair_production_electron_xs", 0);

    // Default to zeros if empty
    let pp_nuclear_raw = if pp_nuclear_raw.is_empty() {
        vec![0.0; n_energy]
    } else {
        pp_nuclear_raw
    };
    let pp_electron_raw = if pp_electron_raw.is_empty() {
        vec![0.0; n_energy]
    } else {
        pp_electron_raw
    };

    // Compute pair_production_total = nuclear + electron (in raw space), then log-transform
    let pp_total_raw: Vec<f64> = pp_nuclear_raw
        .iter()
        .zip(pp_electron_raw.iter())
        .map(|(&n, &e)| n + e)
        .collect();

    let pair_production_total_xs = log_transform_xs(&pp_total_raw);
    let pair_production_nuclear_xs = log_transform_xs(&pp_nuclear_raw);
    let pair_production_electron_xs = log_transform_xs(&pp_electron_raw);

    // Form factors
    let coh_ff_x = get_f64_list(&elem_batch, "coherent_int_ff_x", 0)?;
    let coh_ff_y = get_f64_list(&elem_batch, "coherent_int_ff_y", 0)?;
    let coherent_int_form_factor = Tabulated1D::Tabulated1D {
        x: coh_ff_x,
        y: coh_ff_y,
        breakpoints: Vec::new(),
        interpolation: Vec::new(),
    };

    let inc_ff_x = get_f64_list(&elem_batch, "incoherent_ff_x", 0)?;
    let inc_ff_y = get_f64_list(&elem_batch, "incoherent_ff_y", 0)?;
    let incoherent_form_factor = Tabulated1D::Tabulated1D {
        x: inc_ff_x,
        y: inc_ff_y,
        breakpoints: Vec::new(),
        interpolation: Vec::new(),
    };

    // 2. Read subshells.arrow
    let (shells, has_atomic_relaxation) = read_subshells(dir, n_energy)?;
    let shell_cross_sections = ShellCrossSections::new(&shells, n_energy);

    // Expected per-subshell radiative (fluorescence) energy, used to correct the
    // photoelectric photon-KERMA coefficient. Only meaningful when the element
    // carries atomic-relaxation data; otherwise `atomic_relaxation` banks no
    // fluorescence, so the correction (and this vector) must be zero.
    let subshell_radiative_energy = if has_atomic_relaxation {
        crate::photon::compute_subshell_radiative_energy(&shells)
    } else {
        vec![0.0; shells.len()]
    };

    // 3. Read compton.arrow
    let compton = read_compton(dir, &shells)?;
    let electrons: f64 = compton.shells().iter().map(|s| s.electrons).sum();
    let radiated = |s: &ComptonShell| {
        s.vacancy
            .map(|vacancy| s.electrons / electrons * subshell_radiative_energy[vacancy])
    };
    let compton_radiative_energy = compton.shells().iter().filter_map(radiated).sum();

    // The Compton transfer fraction over the scatters transport samples, for
    // the heating coefficient.
    let compton_transfer_fraction =
        crate::photon::bound_compton_transfer_fractions(&energy, &incoherent_form_factor);

    // 4. Read bremsstrahlung.arrow
    let (
        dcs,
        ionization_energy,
        n_electrons,
        mean_excitation_energy,
        ttb_electron_energy,
        ttb_photon_energy,
    ) = read_bremsstrahlung(dir)?;

    // One line per element, with the "nuclear_data" verbosity, as the neutron
    // files are logged.
    if yamc_nuclide::output::verbose().nuclear_data() {
        println!(
            "  Loaded photon data (Arrow): Z={}, {} energy points, {} subshells, {} Compton shells",
            z,
            n_energy,
            shells.len(),
            compton.shells().len()
        );
    }

    Ok(PhotonInteraction {
        name,
        index: 0,
        atomic_number: z,
        energy_index: crate::photon::LnGridIndex::new(&energy),
        coherent_moments: Default::default(),
        energy,
        coherent_xs,
        incoherent_xs,
        photoelectric_total_xs,
        pair_production_total_xs,
        pair_production_nuclear_xs,
        pair_production_electron_xs,
        coherent_int_form_factor,
        incoherent_form_factor,
        compton,
        shells,
        shell_cross_sections,
        subshell_radiative_energy,
        compton_radiative_energy,
        compton_transfer_fraction,
        has_atomic_relaxation,
        dcs,
        ionization_energy,
        n_electrons,
        mean_excitation_energy,
        ttb_electron_energy,
        ttb_photon_energy,
    })
}

// =============================================================================
// Subshell reader
// =============================================================================

fn read_subshells(
    dir: &Path,
    _n_energy: usize,
) -> Result<(Vec<ElectronSubshell>, bool), Box<dyn Error>> {
    let path = dir.join("subshells.arrow");
    if !path.exists() {
        return Ok((Vec::new(), false));
    }

    let batch = read_arrow_file(&path)?;
    let n_rows = batch.num_rows();

    // First pass: build shell_map (file subshell IDs → local indices)
    let mut shell_map: HashMap<i32, u32> = HashMap::new();

    let mut subshell_indices: Vec<i32> = Vec::with_capacity(n_rows);
    for row in 0..n_rows {
        let designator = get_str(&batch, "designator", row)?;
        let subshell_idx = SUBSHELLS
            .iter()
            .position(|&s| s == designator)
            .map(|i| (i + 1) as i32)
            .unwrap_or(0);
        shell_map.insert(subshell_idx, row as u32);
        subshell_indices.push(subshell_idx);
    }

    // Second pass: read shell data and transitions
    let mut shells: Vec<ElectronSubshell> = Vec::with_capacity(n_rows);
    let mut has_atomic_relaxation = false;

    for (row, &subshell_idx) in subshell_indices.iter().enumerate() {
        let binding_energy = get_f64(&batch, "binding_energy", row)?;
        let num_electrons = get_f64(&batch, "num_electrons", row)?;
        let threshold = get_i32(&batch, "threshold_idx", row)? as usize;

        // Use pre-computed ln(xs)
        let cross_section = get_f64_list(&batch, "ln_xs", row)?;

        // Read transitions
        let transitions = read_transitions_from_arrow(&batch, row, &shell_map)?;
        if !transitions.list().is_empty() {
            has_atomic_relaxation = true;
        }

        shells.push(ElectronSubshell {
            index_subshell: subshell_idx,
            binding_energy,
            num_electrons,
            threshold,
            cross_section,
            transitions,
        });
    }

    Ok((shells, has_atomic_relaxation))
}

/// The transitions of a subshell row: `transitions_data` is a flat list of
/// `[SUBJ, SUBK, energy, probability]` and `transitions_shape` is `[n, 4]`. SUBK is
/// 0 for a photon.
fn read_transitions_from_arrow(
    batch: &RecordBatch,
    row: usize,
    shell_map: &HashMap<i32, u32>,
) -> Result<Transitions, Box<dyn Error>> {
    let data = try_get_f64_list(batch, "transitions_data", row);
    if data.is_empty() {
        return Ok(Transitions::default());
    }
    let shape = get_i32_list(batch, "transitions_shape", row)?;
    if shape.len() < 2 || shape[1] != 4 {
        return Ok(Transitions::default());
    }
    let shell = |designator: f64| shell_map.get(&(designator as i32)).copied();
    let list = data
        .chunks(4)
        .take(shape[0] as usize)
        .map(|row| Transition {
            from: shell(row[0]),
            emits: if row[1] == 0.0 {
                Emitted::Photon
            } else {
                Emitted::Electron(shell(row[1]))
            },
            energy: row[2],
            probability: row[3],
        });
    Ok(Transitions::new(list.collect()))
}

// =============================================================================
// Compton profile reader
// =============================================================================

/// The electrons a Compton scatter can hit, from `compton.arrow`: none without one.
///
/// A row is the profile of a subshell on momenta of its own. Data published before 2027
/// have one row for the element instead (see [`profiles_on_one_grid`]).
fn read_compton(
    dir: &Path,
    shells: &[ElectronSubshell],
) -> Result<ComptonElectrons, Box<dyn Error>> {
    let path = dir.join("compton.arrow");
    if !path.exists() {
        return Ok(ComptonElectrons::default());
    }
    let batch = read_arrow_file(&path)?;
    let mut profiles = if batch.column_by_name("designator").is_some() {
        (0..batch.num_rows())
            .map(|row| read_profile(&batch, row, shells))
            .collect::<Result<_, _>>()?
    } else {
        profiles_on_one_grid(&batch, shells)?
    };
    profiles.iter_mut().for_each(continue_profile);
    Ok(ComptonElectrons::new(&profiles).map_err(|e| format!("{}: {e}", path.display()))?)
}

/// The profile of one subshell.
fn read_profile(
    batch: &RecordBatch,
    row: usize,
    shells: &[ElectronSubshell],
) -> Result<ComptonProfile, Box<dyn Error>> {
    let designator = get_str(batch, "designator", row)?;
    let index = SUBSHELLS.iter().position(|&s| s == designator);
    let index = index.ok_or_else(|| format!("compton.arrow has a subshell {designator:?}"))?;
    Ok(ComptonProfile {
        shell: ComptonShell {
            electrons: get_f64(batch, "num_electrons", row)?,
            binding_energy: get_f64(batch, "binding_energy", row)?,
            vacancy: shells
                .iter()
                .position(|s| s.index_subshell == index as i32 + 1),
        },
        pz: get_f64_list(batch, "pz", row)?,
        j: get_f64_list(batch, "J", row)?,
    })
}

/// The profiles of an element whose `compton.arrow` is a single row, with one momentum
/// grid for all subshells. Two that differ only in the spin of their electrons can share
/// a profile there, which says how its electrons are divided.
///
/// TODO: goes once the published photon data are converted again.
fn profiles_on_one_grid(
    batch: &RecordBatch,
    shells: &[ElectronSubshell],
) -> Result<Vec<ComptonProfile>, Box<dyn Error>> {
    let pz = get_f64_list(batch, "pz", 0)?;
    let electrons = get_f64_list(batch, "num_electrons", 0)?;
    let binding_energy = get_f64_list(batch, "binding_energy", 0)?;
    let j = get_f64_list(batch, "J_data", 0)?;
    let parts_end = get_i32_list(batch, "subshell_map_offsets", 0)?;
    let parts = get_i32_list(batch, "subshell_map_indices", 0)?;
    let weights = get_f64_list(batch, "subshell_map_weights", 0)?;
    let mut profiles = Vec::new();
    for (i, j) in j.chunks(pz.len().max(1)).enumerate() {
        let mut push = |electrons, binding_energy, vacancy| {
            profiles.push(ComptonProfile {
                shell: ComptonShell {
                    electrons,
                    binding_energy,
                    vacancy,
                },
                pz: pz.clone(),
                j: j.to_vec(),
            });
        };
        let parts_of_i = parts_end[i] as usize..parts_end[i + 1] as usize;
        if parts_of_i.is_empty() {
            push(electrons[i], binding_energy[i], None);
        }
        for k in parts_of_i {
            let shell = parts[k] as usize;
            let bound_by = shells[shell].binding_energy;
            push(electrons[i] * weights[k], bound_by, Some(shell));
        }
    }
    Ok(profiles)
}

/// Continues a profile whose table ends before it has fallen to a billionth of its
/// height, along the exponential through its last two points. The tables of Biggs,
/// Mendelsohn and Mann all end at 100 atomic units, where the inner subshells of heavy
/// elements still have some of their electrons.
///
/// TODO: goes with those tables. Others can end where there is nothing left.
fn continue_profile(profile: &mut ComptonProfile) {
    let (pz, j) = (&mut profile.pz, &mut profile.j);
    let [.., (pz_1, j_1), (pz_2, j_2)] = pz.iter().zip(&*j).collect::<Vec<_>>()[..] else {
        return;
    };
    let fall = (j_1 / j_2).ln() / (pz_2 - pz_1);
    if !(fall > 0.0 && fall.is_finite()) {
        return;
    }
    // Straight lines between points this close are within 0.13% of the exponential.
    const STEP: f64 = 0.1;
    let (last, at_last, height) = (*pz_2, *j_2, j[0]);
    let steps = ((1e9 * at_last / height).ln() / STEP).ceil().max(0.0) as usize;
    for i in 1..=steps {
        pz.push(last + i as f64 * STEP / fall);
        j.push(at_last * (-(i as f64) * STEP).exp());
    }
}

// =============================================================================
// Bremsstrahlung reader
// =============================================================================

#[allow(clippy::type_complexity)]
fn read_bremsstrahlung(
    dir: &Path,
) -> Result<(Vec<Vec<f64>>, Vec<f64>, Vec<f64>, f64, Vec<f64>, Vec<f64>), Box<dyn Error>> {
    let path = dir.join("bremsstrahlung.arrow");
    if !path.exists() {
        return Ok((
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0.0,
            Vec::new(),
            Vec::new(),
        ));
    }

    let batch = read_arrow_file(&path)?;

    let mean_excitation_energy = get_f64(&batch, "I", 0)?;
    let electron_energy = get_f64_list(&batch, "electron_energy", 0)?;
    let photon_energy = get_f64_list(&batch, "photon_energy", 0)?;
    let ionization_energy = get_f64_list(&batch, "ionization_energy", 0)?;
    let n_electrons = get_f64_list(&batch, "num_electrons", 0)?;

    // Set global grids
    if !photon_energy.is_empty() {
        crate::photon::set_ttb_k_grid(photon_energy.clone());
    }
    if !electron_energy.is_empty() {
        crate::photon::set_ttb_e_grid(electron_energy.clone());
    }

    // Read DCS matrix (already truncated at cutoff by converter)
    let dcs_data = get_f64_list(&batch, "dcs_data", 0)?;
    let dcs_shape = get_i32_list(&batch, "dcs_shape", 0)?;

    let (n_e, n_k) = if dcs_shape.len() >= 2 {
        (dcs_shape[0] as usize, dcs_shape[1] as usize)
    } else {
        (0, 0)
    };

    let mut dcs: Vec<Vec<f64>> = Vec::with_capacity(n_e);
    for i in 0..n_e {
        let start = i * n_k;
        let end = start + n_k;
        dcs.push(dcs_data[start..end].to_vec());
    }

    Ok((
        dcs,
        ionization_energy,
        n_electrons,
        mean_excitation_energy,
        electron_energy,
        photon_energy,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::types::{Float64Type, Int32Type};
    use arrow_array::{ArrayRef, Float64Array, ListArray, StringArray};
    use std::sync::Arc;

    fn floats(rows: &[&[f64]]) -> ArrayRef {
        let rows = rows.iter().map(|r| Some(r.iter().map(|&v| Some(v))));
        Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(rows))
    }

    fn ints(row: &[i32]) -> ArrayRef {
        let rows = [Some(row.iter().map(|&v| Some(v)))];
        Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(rows))
    }

    /// A layout with one momentum grid for the element, where one profile covers two
    /// subshells and another a subshell the relaxation data do not have, gives the
    /// electrons that a row for each subshell gives.
    #[test]
    fn both_layouts_of_the_profiles_have_the_same_electrons() {
        let shells: Vec<ElectronSubshell> = [(1, 50.0, 2.0), (3, 7.0, 2.0), (4, 5.0, 4.0)]
            .map(
                |(index_subshell, binding_energy, num_electrons)| ElectronSubshell {
                    index_subshell,
                    binding_energy,
                    num_electrons,
                    threshold: 0,
                    cross_section: Vec::new(),
                    transitions: Transitions::default(),
                },
            )
            .to_vec();
        let pz = [0.0, 1.0, 3.0];
        let (k, l, m) = ([0.2, 0.15, 0.1], [0.5, 0.25, 0.1], [0.9, 0.3, 0.05]);
        let old = RecordBatch::try_from_iter([
            ("num_electrons", floats(&[&[2.0, 6.0, 1.0]])),
            ("binding_energy", floats(&[&[50.0, 17.0 / 3.0, 4.0]])),
            ("pz", floats(&[&pz])),
            ("J_data", floats(&[&[k, l, m].concat()])),
            ("subshell_map_offsets", ints(&[0, 1, 3, 3])),
            ("subshell_map_indices", ints(&[0, 1, 2])),
            (
                "subshell_map_weights",
                floats(&[&[1.0, 1.0 / 3.0, 2.0 / 3.0]]),
            ),
        ])
        .unwrap();
        let of_each = |values: &[f64]| Arc::new(Float64Array::from(values.to_vec())) as ArrayRef;
        let designators = StringArray::from(vec!["K", "L2", "L3", "M1"]);
        let new = RecordBatch::try_from_iter([
            ("designator", Arc::new(designators) as ArrayRef),
            ("num_electrons", of_each(&[2.0, 2.0, 4.0, 1.0])),
            ("binding_energy", of_each(&[50.0, 7.0, 5.0, 4.0])),
            ("pz", floats(&[&pz, &pz, &pz, &pz])),
            ("J", floats(&[&k, &l, &l, &m])),
        ])
        .unwrap();

        let from_old = profiles_on_one_grid(&old, &shells).unwrap();
        let from_new: Vec<_> = (0..4)
            .map(|row| read_profile(&new, row, &shells).unwrap())
            .collect();
        let vacancies: Vec<_> = from_new.iter().map(|p| p.shell.vacancy).collect();
        assert_eq!(vacancies, [Some(0), Some(1), Some(2), None]);
        assert_eq!(from_old.len(), from_new.len());
        for (old, new) in from_old.iter().zip(&from_new) {
            assert_eq!((old.shell, &old.pz, &old.j), (new.shell, &new.pz, &new.j));
        }
    }

    /// A profile that ends while it is still high goes on along an exponential until
    /// hardly anything is left, and one that ends low enough stays as it is.
    #[test]
    fn a_profile_that_ends_early_is_continued() {
        let shell = ComptonShell {
            electrons: 2.0,
            binding_energy: 50.0,
            vacancy: None,
        };
        let mut early = ComptonProfile {
            shell,
            pz: vec![0.0, 10.0, 20.0],
            j: vec![1.0, 0.1, 0.01],
        };
        continue_profile(&mut early);
        let (&last, &at_last) = (early.pz.last().unwrap(), early.j.last().unwrap());
        assert!((0.9e-9..=1e-9).contains(&at_last), "{at_last}");
        let exponential = 0.01 * (-(last - 20.0) * 10f64.ln() / 10.0).exp();
        assert!((at_last / exponential - 1.0).abs() < 1e-9);

        let mut whole = ComptonProfile {
            j: vec![1.0, 1e-5, 1e-10],
            pz: vec![0.0, 10.0, 20.0],
            shell,
        };
        continue_profile(&mut whole);
        assert_eq!(whole.pz, [0.0, 10.0, 20.0]);
    }
}
