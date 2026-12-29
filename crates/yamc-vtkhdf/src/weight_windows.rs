//! Weight windows, and the maps of what they did in a run.

use std::collections::BTreeSet;
use std::path::Path;

use yamc::variance_reduction::WeightWindowBounds;
use yamc::ww_maps::{Side, WeightWindowMap, MAP_FIELDS};
use yamc_tallies::transport_results::RunProvenance;

use crate::file::{data_group, write, Array, Error, Result};
use crate::layout::image_data;
use crate::tally::energy_attrs;

/// The map in `maps` of what `windows` did, refusing one from other windows.
fn map_of<'a>(
    windows: &WeightWindowBounds,
    maps: &'a [WeightWindowMap],
    runs: &[RunProvenance],
) -> Result<&'a WeightWindowMap> {
    let particle = windows.particle.as_str();
    let map = maps
        .iter()
        .rfind(|map| map.particle == windows.particle)
        .ok_or_else(|| {
            format!(
                "these results carry no weight-window map for {particle}s: run with \
                 simulate_transport(..., weight_window_maps=True) using these windows"
            )
        })?;
    let used: BTreeSet<&String> = runs
        .iter()
        .filter_map(|run| run.weight_windows.get(particle))
        .collect();
    if !used.is_empty() && !used.contains(&windows.fingerprint()) {
        return Err(Error::Invalid(format!(
            "these {particle} windows are not the ones the run used (their fingerprints \
             differ, see WeightWindowBounds.fingerprint): write the windows the run used"
        )));
    }
    let shape = (windows.n_groups(), windows.mesh.shape());
    if (map.n_groups, map.shape) != shape {
        return Err(Error::Invalid(format!(
            "the {particle} map has {} energy groups of {:?} voxels but the windows have \
             {} of {:?}: write the windows the run used",
            map.n_groups, map.shape, shape.0, shape.1
        )));
    }
    Ok(map)
}

/// Write the lower and upper bounds, NaN where there is no window, in one set
/// of arrays per energy group; direction lobes too, for windows that have
/// them. `relative_error` is the windows' own, of generated ones. `run`'s maps
/// add what the windows did in it, with its provenance to check they are the
/// windows it used.
pub fn write_weight_windows(
    path: &Path,
    windows: &WeightWindowBounds,
    relative_error: Option<&[f64]>,
    run: Option<(&[WeightWindowMap], &[RunProvenance])>,
    length_unit: &str,
) -> Result<()> {
    // Every array over all groups, `group * num_voxels + voxel`, with its
    // number of components.
    let mut arrays: Vec<(String, usize, Vec<f64>)> = Vec::new();
    let mut add = |name: &str, components, values| {
        arrays.push((name.to_string(), components, values));
    };
    let bounded = |bounds: &[f64]| {
        (bounds.iter().zip(&windows.lower_bounds))
            .map(|(&bound, &lower)| if lower < 0.0 { f64::NAN } else { bound })
            .collect()
    };
    add("lower_bound", 1, bounded(&windows.lower_bounds));
    add("upper_bound", 1, bounded(&windows.upper_bounds));
    if let Some(error) = relative_error {
        add("window_relative_error", 1, error.to_vec());
    }
    if let Some(lobes) = &windows.direction_lobes {
        let direction = lobes.iter().flat_map(|l| l.map_or([0.0; 3], |l| l.mean));
        add("lobe_direction", 3, direction.collect());
        let of = |value: fn(&yamc::variance_reduction::DirectionLobe) -> f64| {
            (lobes.iter())
                .map(|lobe| lobe.as_ref().map_or(f64::NAN, value))
                .collect()
        };
        add("lobe_concentration", 1, of(|lobe| lobe.concentration));
        add("lobe_scale", 1, of(|lobe| lobe.scale));
        add("lobe_share", 1, of(|lobe| lobe.share));
    }
    if let Some((maps, runs)) = run {
        let map = map_of(windows, maps, runs)?;
        for (_, name) in MAP_FIELDS {
            let counts = map.field(name).unwrap_or(&[]);
            add(name, 1, counts.iter().map(|&n| n as f64).collect());
        }
        add("mean_log_above", 1, map.mean_log_distance(Side::Above));
        add("mean_log_below", 1, map.mean_log_distance(Side::Below));
        for origins in &map.score_origins {
            let tally = &origins.tally;
            let second_moment = origins.second_moment_share.clone();
            add(&format!("second_moment_share {tally}"), 1, second_moment);
            add(
                &format!("mean_share {tally}"),
                1,
                origins.mean_share.clone(),
            );
        }
    }

    let mesh = &windows.mesh;
    let [nx, ny, nz] = mesh.shape();
    let voxels = nx * ny * nz;
    let of_group = |group: usize| {
        let (suffix, attrs) = match &windows.energy_bins {
            None => (String::new(), Vec::new()),
            Some(edges) => (format!("_E{group}"), energy_attrs(&edges[group..])),
        };
        arrays.iter().map(move |(name, components, values)| Array {
            name: format!("{name}{suffix}"),
            shape: match components {
                1 => vec![nz, ny, nx],
                n => vec![nz, ny, nx, *n],
            },
            values: values[group * voxels * components..][..voxels * components].to_vec(),
            attrs: attrs.clone(),
        })
    };
    write(path, length_unit, |root, unit| {
        image_data(root, mesh.lower_left(), mesh.width(), mesh.shape(), unit);
        let cell_data = (0..windows.n_groups()).flat_map(of_group);
        data_group(root, "CellData", cell_data)
    })
}
