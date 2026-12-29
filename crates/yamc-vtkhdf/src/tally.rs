//! Mesh tallies: one cell data array per score, statistic and bin asked for.

use std::path::Path;

use hdf5_pure::AttrValue;
use yamc_tallies::filter::Filter;
use yamc_tallies::score::Score;
use yamc_tallies::{MeshKind, RegularRectangularMesh, Tally, TallyResult, UnstructuredMeshFilter};

use crate::file::{data_group, write, Array, Error, Result};
use crate::layout::{image_data, unstructured_grid, VTK_TETRA};

/// A score, by its place in the tally or its name.
#[derive(Debug, Clone)]
pub enum ScoreKey {
    Index(i64),
    Name(String),
}

/// Which arrays to write.
#[derive(Debug, Clone)]
pub struct TallyArrays {
    /// `None` for every score.
    pub scores: Option<Vec<ScoreKey>>,
    /// Any of `"mean"`, `"standard_deviation"` and `"relative_error"`; `None`
    /// for all three.
    pub datasets: Option<Vec<String>>,
    /// Sum over the energy bins, rather than an array for each.
    pub sum_energy: bool,
    /// Sum over the parent nuclides, rather than an array for each.
    pub sum_nuclides: bool,
}

impl Default for TallyArrays {
    fn default() -> Self {
        Self {
            scores: None,
            datasets: None,
            sum_energy: true,
            sum_nuclides: true,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Statistic {
    Mean,
    StandardDeviation,
    RelativeError,
}

const STATISTICS: [(&str, Statistic); 3] = [
    ("mean", Statistic::Mean),
    ("standard_deviation", Statistic::StandardDeviation),
    ("relative_error", Statistic::RelativeError),
];

impl TallyArrays {
    fn statistics(&self) -> Result<Vec<(&'static str, Statistic)>> {
        let Some(names) = &self.datasets else {
            return Ok(STATISTICS.to_vec());
        };
        names
            .iter()
            .map(|name| {
                STATISTICS
                    .into_iter()
                    .find(|(known, _)| known == name)
                    .ok_or_else(|| Error::Invalid(format!("Unknown value type '{name}'")))
            })
            .collect()
    }

    fn score_indices(&self, tally: &Tally) -> Result<Vec<usize>> {
        let count = tally.scores.len();
        let Some(keys) = &self.scores else {
            return Ok((0..count).collect());
        };
        keys.iter()
            .map(|key| match key {
                ScoreKey::Index(i) => usize::try_from(*i)
                    .ok()
                    .filter(|&i| i < count)
                    .ok_or_else(|| format!("Score index {i} out of range (0..{})", count - 1)),
                ScoreKey::Name(name) => tally
                    .scores
                    .iter()
                    .position(|score| score.name() == *name)
                    .ok_or_else(|| format!("Score '{name}' not found in tally")),
            })
            .map(|index| index.map_err(Error::Invalid))
            .collect()
    }
}

/// A score's name in the file: `MT103` for a reaction given by number.
fn score_label(score: &Score) -> String {
    match score {
        Score::ReactionRate(r) if r.display_name.is_none() => format!("MT{}", r.mt.as_i32()),
        _ => score.name(),
    }
}

enum Mesh<'a> {
    Boxes(&'a RegularRectangularMesh),
    Tets(&'a UnstructuredMeshFilter),
}

impl<'a> Mesh<'a> {
    fn of(tally: &'a Tally) -> Result<Self> {
        for filter in &tally.filters {
            match filter {
                Filter::Mesh(mesh) => {
                    return match mesh.kind() {
                        MeshKind::Rectangular(mesh) => Ok(Mesh::Boxes(mesh)),
                        // ParaView's ImageData is a regular Cartesian grid.
                        MeshKind::Cylindrical(_) => Err(Error::Unsupported(
                            "VTK-HDF export is not yet supported for cylindrical meshes; \
                             access tally results and RegularCylindricalMesh.element_volume() \
                             directly instead."
                                .to_string(),
                        )),
                    };
                }
                Filter::UnstructuredMesh(mesh) => return Ok(Mesh::Tets(mesh)),
                _ => {}
            }
        }
        Err(Error::Invalid("Tally must have a mesh set".to_string()))
    }

    /// The shape of an array with a value per mesh bin.
    fn shape(&self) -> Vec<usize> {
        match self {
            Mesh::Boxes(mesh) => mesh.shape().into_iter().rev().collect(),
            Mesh::Tets(mesh) => vec![mesh.num_bins()],
        }
    }
}

/// The values to write, per bin of `tally`.
struct Values<'a> {
    tally: &'a Tally,
    /// The run they are from, or `None` for the tally's last.
    result: Option<&'a TallyResult>,
    mean: Vec<f64>,
    standard_deviation: Vec<f64>,
}

impl Values<'_> {
    /// Mean and, `with_errors`, standard deviation per mesh bin of `score`,
    /// over every parent nuclide or energy bin where `parent` or `energy` is
    /// `None`. Bins scored by the same histories are correlated, so the error
    /// of a sum needs the recorded covariance.
    fn over_mesh(
        &self,
        score: usize,
        parent: Option<usize>,
        energy: Option<usize>,
        with_errors: bool,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let n_energy = self.tally.num_energy_bins();
        let n_parent = self.tally.num_parent_nuclide_bins();
        let n_mesh = self.tally.num_mesh_bins();
        let range = |bin: Option<usize>, count| bin.map_or(0..count, |i| i..i + 1);
        let bins: Vec<_> = range(parent, n_parent)
            .flat_map(|p| range(energy, n_energy).map(move |e| p * n_energy + e))
            .map(|bin| (score * n_parent * n_energy + bin) * n_mesh)
            .map(|start| start..start + n_mesh)
            .collect();
        let mut mean = vec![0.0; n_mesh];
        for bin in &bins {
            for (sum, value) in mean.iter_mut().zip(&self.mean[bin.clone()]) {
                *sum += value;
            }
        }
        let errors = match &bins[..] {
            _ if !with_errors => Vec::new(),
            [bin] => self.standard_deviation[bin.clone()].to_vec(),
            _ => {
                self.tally
                    .mesh_sum_errors(self.result, score, parent, energy)
                    .map_err(|message| {
                        if message == yamc_tallies::tally::MISSING_MESH_COVARIANCE {
                            Error::Unsupported(message)
                        } else {
                            Error::Invalid(message)
                        }
                    })?
                    .0
            }
        };
        Ok((mean, errors))
    }

    /// Write the arrays, each value divided by its bin's volume where
    /// `per_volume` and multiplied by `factor`. `units` names each score's.
    fn write(
        &self,
        path: &Path,
        arrays: &TallyArrays,
        per_volume: bool,
        factor: f64,
        units: Option<&[String]>,
        length_unit: &str,
    ) -> Result<()> {
        let tally = self.tally;
        let mesh = Mesh::of(tally)?;
        let shape = mesh.shape();
        let scores = arrays.score_indices(tally)?;
        let statistics = arrays.statistics()?;
        let expected = tally.scores.len()
            * tally.num_parent_nuclide_bins()
            * tally.num_energy_bins()
            * tally.num_mesh_bins();
        if self.mean.len() != expected {
            return Err(Error::Invalid(format!(
                "Tally has {} result bins but \
                 scores x parent_nuclides x energy_bins x mesh_bins = {expected}. \
                 Tallies with additional bin dimensions (e.g. a per-nuclide \
                 ``nuclides`` list) are not supported by VTK-HDF export.",
                self.mean.len()
            )));
        }

        // The bins to write an array for, each with its part of the name.
        let mut parents = vec![(None, String::new())];
        if let Some(filter) = tally.get_parent_nuclide_filter()
            && !arrays.sum_nuclides
        {
            let nuclides = filter.nuclides.iter().enumerate();
            parents = nuclides.map(|(i, n)| (Some(i), format!("_{n}"))).collect();
        }
        let edges = tally.filters.iter().find_map(|filter| match filter {
            Filter::Energy(energy) if !arrays.sum_energy => Some(&energy.bins),
            _ => None,
        });
        let energies = match edges {
            None => vec![(None, String::new(), Vec::new())],
            Some(edges) => (edges.windows(2).enumerate())
                .map(|(i, edge)| (Some(i), format!("_E{i}"), energy_attrs(edge)))
                .collect(),
        };

        let volumes = tally.mesh_volumes().filter(|_| per_volume);
        let with_errors = statistics.iter().any(|(_, s)| *s != Statistic::Mean);
        let mut cell_data = Vec::new();
        for score in scores {
            let score_name = score_label(&tally.scores[score]);
            for (parent, parent_name) in &parents {
                for (energy, energy_name, attrs) in &energies {
                    let (mut mean, mut errors) =
                        self.over_mesh(score, *parent, *energy, with_errors)?;
                    if let Some(volumes) = &volumes {
                        for values in [&mut mean, &mut errors] {
                            for (value, volume) in values.iter_mut().zip(volumes) {
                                *value /= volume;
                            }
                        }
                    }
                    if factor != 1.0 {
                        mean.iter_mut().for_each(|value| *value *= factor);
                        errors.iter_mut().for_each(|error| *error *= factor.abs());
                    }
                    for &(name, statistic) in &statistics {
                        let relative = statistic == Statistic::RelativeError;
                        let mut attrs = attrs.clone();
                        if let Some(units) = units {
                            let unit = if relative { "1" } else { &units[score] };
                            attrs.push(("units", AttrValue::VarLenString(unit.to_string())));
                        }
                        cell_data.push(Array {
                            name: format!("{score_name}{parent_name}{energy_name}_{name}"),
                            shape: shape.clone(),
                            values: match statistic {
                                Statistic::Mean => mean.clone(),
                                Statistic::StandardDeviation => errors.clone(),
                                Statistic::RelativeError => (errors.iter().zip(&mean))
                                    .map(|(e, m)| if *m == 0.0 { 0.0 } else { e / m.abs() })
                                    .collect(),
                            },
                            attrs,
                        });
                    }
                }
            }
        }

        write(path, length_unit, |root, unit| {
            match mesh {
                Mesh::Boxes(mesh) => {
                    image_data(root, mesh.lower_left(), mesh.width(), mesh.shape(), unit)
                }
                Mesh::Tets(mesh) => {
                    let tets = mesh.tets();
                    let corners = tets.iter().flatten().map(|&i| i.into()).collect();
                    let points = &mesh.mesh().topology.vertices;
                    unstructured_grid(root, points, corners, &[(VTK_TETRA, tets.len())], unit)?;
                }
            }
            data_group(root, "CellData", cell_data)
        })
    }
}

/// The attributes that give the edges of an energy bin.
pub(crate) fn energy_attrs(edges: &[f64]) -> Vec<(&'static str, AttrValue)> {
    vec![
        ("energy_low_eV", AttrValue::F64(edges[0])),
        ("energy_high_eV", AttrValue::F64(edges[1])),
    ]
}

/// Write a mesh tally's last run, per source particle. Values are divided by
/// the volume of their mesh element where `per_volume`, then multiplied by
/// `factor`.
pub fn write_tally(
    path: &Path,
    tally: &Tally,
    arrays: &TallyArrays,
    per_volume: bool,
    factor: f64,
    length_unit: &str,
) -> Result<()> {
    let values = Values {
        tally,
        result: None,
        mean: tally.get_mean(),
        standard_deviation: tally.get_standard_deviation(),
    };
    values.write(path, arrays, per_volume, factor, None, length_unit)
}

/// Write a mesh tally's result as it stands, each array with a `units`
/// attribute.
pub fn write_tally_result(
    path: &Path,
    result: &TallyResult,
    arrays: &TallyArrays,
    length_unit: &str,
) -> Result<()> {
    let values = Values {
        tally: &result.tally,
        result: Some(result),
        mean: result.scaled(&result.mean),
        standard_deviation: result.scaled(&result.standard_deviation),
    };
    let units = result.units();
    values.write(path, arrays, false, 1.0, Some(&units), length_unit)
}
