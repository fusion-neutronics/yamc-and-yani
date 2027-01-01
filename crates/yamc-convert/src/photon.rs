//! The four per-element photon sections.
//!
//! `element.arrow` is the cross sections and form factors on one union energy
//! grid. `subshells.arrow` is the per-subshell photoionization and the
//! relaxation cascade. `compton.arrow` and `bremsstrahlung.arrow` carry data no
//! evaluation holds, which the parser attaches from the auxiliary tabulations.
//!
//! Unlike the neutron route there is no NJOY step: a photoatomic evaluation is
//! already pointwise, so this reads MF=23, MF=27 and MF=28 and writes them.
//!
//! # The logarithms are stored, not recomputed
//!
//! Several columns are the natural log of the column beside them. They are
//! written rather than derived on load because the sampler interpolates in log
//! space on every collision, and a log per lookup is the kind of cost that only
//! shows up in a profile. Zero and negative values map to `ln(1e-300)` rather
//! than to negative infinity, which keeps an interpolation across a threshold
//! finite.

use std::error::Error;
use std::path::Path;

use endf::function::Tabulated1D;
use endf::incident_photon::{compton_profile_cdfs, compton_subshell_map, Transition, SUBSHELLS};
use endf::IncidentPhoton;

use crate::sections::*;

/// `ln`, with non-positive values floored rather than sent to negative
/// infinity. An infinity here propagates through the sampler's interpolation
/// and comes out as a NaN energy several steps later, where nothing points
/// back to the cross section that was zero.
fn safe_log(values: &[f64]) -> Vec<f64> {
    values
        .iter()
        .map(|&v| if v > 0.0 { v.ln() } else { 1e-300f64.ln() })
        .collect()
}

/// `f` at `e`, taking the value above `e` where the table steps there.
///
/// ENDF tabulates each photoionization subshell from its edge with two points
/// at the binding energy, zero and then the edge value. The union grid holds
/// the edge once, and `Tabulated1D::eval` returns the first of the two at a
/// table's first abscissa (it takes the upper value only at interior steps).
/// Stored that way, a subshell starts at zero on its edge point, and since the
/// sampler interpolates between grid points, the shell is missing from the
/// whole first grid interval above its edge: tungsten's K shell from 69,529 to
/// 69,667 eV, for instance.
fn eval_above(f: &Tabulated1D, e: f64) -> f64 {
    let n_at_or_below = f.x.partition_point(|&x| x <= e);
    match n_at_or_below.checked_sub(1) {
        Some(i) if f.x[i] == e => f.y[i],
        _ => f.eval(e),
    }
}

/// Every energy at which some cross section has a point, once.
fn union_grid(data: &IncidentPhoton) -> Vec<f64> {
    let mut grid = Vec::new();
    for xs in data.cross_sections.values() {
        grid.extend_from_slice(&xs.x);
    }
    grid.sort_unstable_by(f64::total_cmp);
    grid.dedup();
    grid
}

/// The transitions of a subshell as an `(n, 4)` table, row by row: the subshell the
/// electron comes from, the one a second electron leaves (0 for an X-ray), energy and
/// probability. The subshells are given by their designator, an index of
/// [`SUBSHELLS`]. Both are empty for a subshell without transitions.
fn transitions_table(transitions: &[Transition]) -> (Vec<f64>, Vec<i32>) {
    if transitions.is_empty() {
        return Default::default();
    }
    let row = |t: &Transition| [t.subj as f64, t.subk as f64, t.etr, t.ftr];
    let table = transitions.iter().flat_map(row).collect();
    (table, vec![transitions.len() as i32, 4])
}

/// Write `element.arrow`.
fn write_element(data: &IncidentPhoton, grid: &[f64], dir: &Path) -> Result<(), Box<dyn Error>> {
    let z = data.atomic_number;

    // A column is empty for what the evaluation does not have.
    let cross_section = |mt: i32| {
        let xs = data.cross_sections.get(&mt);
        float_list(&xs.map_or(Vec::new(), |xs| grid.iter().map(|&e| xs.eval(e)).collect()))
    };
    let form_factor = |mt: i32| {
        let table = data.form_factors.get(&mt);
        table.map_or(Default::default(), |table| {
            (table.x.clone(), table.y.clone())
        })
    };
    let (coherent_x, coherent_y) = form_factor(502);
    let (incoherent_x, incoherent_y) = form_factor(504);
    let (imaginary_x, imaginary_y) = form_factor(505);
    let (real_x, real_y) = form_factor(506);

    // Coherent scattering is sampled from the integral of (F / Z)^2 over the square of
    // the momentum transfer.
    let squared = data.form_factors.get(&502).map(|f| Tabulated1D {
        x: f.x.iter().map(|x| x * x).collect(),
        y: f.y.iter().map(|y| y * y / (z * z) as f64).collect(),
        ..f.clone()
    });
    let (integral_x, integral_y) = squared.map_or(Default::default(), |squared| {
        let integral = squared.integral();
        (squared.x, integral)
    });

    write_section(
        &dir.join("element.arrow"),
        "element.arrow",
        vec![
            strings(&[data.name().to_string()]),
            ints(&[z as i32]),
            float_list(&safe_log(grid)),
            cross_section(502),
            cross_section(504),
            cross_section(522),
            cross_section(517),
            cross_section(515),
            float_list(&integral_x),
            float_list(&integral_y),
            float_list(&coherent_x),
            float_list(&coherent_y),
            float_list(&real_x),
            float_list(&real_y),
            float_list(&imaginary_x),
            float_list(&imaginary_y),
            float_list(&incoherent_x),
            float_list(&incoherent_y),
        ],
    )
}

/// One subshell's row, built while writing `subshells.arrow` and needed again
/// by `compton.arrow` for the map from its profiles.
struct Subshell {
    designator: String,
    num_electrons: f64,
}

/// Write `subshells.arrow`, returning the rows in the order written.
///
/// Written in MT order, which is most-bound-first.
fn write_subshells(
    data: &IncidentPhoton,
    grid: &[f64],
    dir: &Path,
) -> Result<Vec<Subshell>, Box<dyn Error>> {
    let mut designator = Vec::new();
    let mut binding_energy = Vec::new();
    let mut num_electrons = Vec::new();
    let mut xs_col = Vec::new();
    let mut ln_xs_col = Vec::new();
    let mut threshold_idx = Vec::new();
    let mut transitions_data = Vec::new();
    let mut transitions_shape = Vec::new();
    let mut rows = Vec::new();

    let unknown = endf::mf::atomic::Subshell::default();
    for (subi, xs) in data.photoelectric() {
        let Some(&threshold) = xs.x.first() else {
            continue;
        };
        // The union grid has the edge itself, and the stored curve starts there at the
        // value above the edge.
        let edge = grid.partition_point(|&e| e < threshold);
        let values: Vec<f64> = grid[edge..].iter().map(|&e| eval_above(xs, e)).collect();

        let subshell = data.subshells.iter().find(|subshell| subshell.subi == subi);
        let subshell = subshell.unwrap_or(&unknown);
        let (table, shape) = transitions_table(&subshell.transitions);

        rows.push(Subshell {
            designator: SUBSHELLS[subi].to_string(),
            num_electrons: subshell.eln,
        });
        designator.push(SUBSHELLS[subi].to_string());
        binding_energy.push(subshell.ebi);
        num_electrons.push(subshell.eln);
        ln_xs_col.push(safe_log(&values));
        xs_col.push(values);
        threshold_idx.push(edge as i32);
        transitions_data.push(table);
        transitions_shape.push(shape);
    }

    if rows.is_empty() {
        return Ok(rows);
    }

    write_section(
        &dir.join("subshells.arrow"),
        "subshells.arrow",
        vec![
            strings(&designator),
            floats(&binding_energy),
            floats(&num_electrons),
            float_lists(&xs_col),
            float_lists(&ln_xs_col),
            ints(&threshold_idx),
            // Null, not an empty list, for a subshell with no cascade. The
            // outermost shells have none, and the published files write those
            // as null; an empty list loads the same and is not the same file.
            float_lists_or_null(&transitions_data),
            int_lists_or_null(&transitions_shape),
        ],
    )?;
    Ok(rows)
}

/// Write `compton.arrow`.
fn write_compton(
    data: &IncidentPhoton,
    subshells: &[Subshell],
    dir: &Path,
) -> Result<(), Box<dyn Error>> {
    let Some(profiles) = &data.compton_profiles else {
        return Ok(());
    };
    let Some(first) = profiles.j.first() else {
        return Ok(());
    };

    let j: Vec<Vec<f64>> = profiles.j.iter().map(|t| t.y.clone()).collect();
    let pz = first.x.clone();
    let cdf = compton_profile_cdfs(&j, &pz);
    let rows: Vec<(&str, f64)> = subshells
        .iter()
        .map(|s| (s.designator.as_str(), s.num_electrons))
        .collect();
    let (offsets, indices, weights) = compton_subshell_map(&profiles.subshells, &rows);

    let shape = |rows: &[Vec<f64>]| {
        vec![
            rows.len() as i32,
            rows.first().map(Vec::len).unwrap_or(0) as i32,
        ]
    };
    let flatten = |rows: &[Vec<f64>]| rows.concat();

    write_section(
        &dir.join("compton.arrow"),
        "compton.arrow",
        vec![
            float_list(&profiles.num_electrons),
            float_list(&profiles.binding_energy),
            float_list(&pz),
            float_list(&flatten(&j)),
            int_list(&shape(&j)),
            float_list(&flatten(&cdf)),
            int_list(&shape(&cdf)),
            int_list(&offsets.iter().map(|&v| v as i32).collect::<Vec<_>>()),
            int_list(&indices.iter().map(|&v| v as i32).collect::<Vec<_>>()),
            float_list(&weights),
        ],
    )
}

/// Write `bremsstrahlung.arrow`.
fn write_bremsstrahlung(data: &IncidentPhoton, dir: &Path) -> Result<(), Box<dyn Error>> {
    let Some(brem) = &data.bremsstrahlung else {
        return Ok(());
    };
    let shape = vec![
        brem.dcs.len() as i32,
        brem.dcs.first().map(Vec::len).unwrap_or(0) as i32,
    ];
    write_section(
        &dir.join("bremsstrahlung.arrow"),
        "bremsstrahlung.arrow",
        vec![
            floats(&[brem.i]),
            float_list(&brem.electron_energy),
            float_list(&brem.photon_energy),
            float_list(&brem.num_electrons),
            float_list(&brem.ionization_energy),
            float_list(&brem.dcs.concat()),
            int_list(&shape),
        ],
    )
}

/// Write every photon section for one element.
///
/// `element.arrow` is always written; the other three are absent when the
/// evaluation and the auxiliary data have nothing for them, which is what the
/// reader takes a missing file to mean.
pub fn write_photon(data: &IncidentPhoton, dir: &Path) -> Result<(), Box<dyn Error>> {
    let grid = union_grid(data);
    if grid.is_empty() {
        return Err(format!(
            "{}: no photon reaction carries an energy grid, so there is nothing \
             to write element.arrow on",
            data.name()
        )
        .into());
    }
    write_element(data, &grid, dir)?;
    let subshells = write_subshells(data, &grid, dir)?;
    write_compton(data, &subshells, dir)?;
    write_bremsstrahlung(data, dir)?;
    Ok(())
}
