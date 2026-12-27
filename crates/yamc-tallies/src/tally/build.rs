//! A tally from its keyword arguments: what a call may combine, and the
//! filters, axis and estimator it becomes.

use std::collections::{BTreeMap, HashSet};

use yamc_nuclide::group_structures::get_group_structure;
use yamc_particle::ParticleType;

use super::{NuclideBin, Tally};
use crate::filter::Filter;
use crate::{
    CellFilter, CosineFilter, EnergyFilter, EnergyFunctionFilter, Estimator, Interpolation,
    MaterialFilter, ParentNuclideFilter, ParticleTypeFilter, Score, SurfaceFilter,
};

/// A virtual response scored across the whole geometry, void included,
/// whatever material the particle is in.
pub enum Response {
    /// Microscopic cross sections (barns) at unit density, one bin each.
    Nuclides(Vec<String>),
    /// A material's macroscopic response, in one bin: its atom densities
    /// (atoms / barn-cm).
    Material(BTreeMap<String, f64>),
}

/// Energy bin edges in eV, or the name of a built-in group structure.
pub enum EnergyBins {
    Edges(Vec<f64>),
    Named(String),
}

/// A tabulated weight against energy.
pub struct EnergyFunction {
    pub energy: Vec<f64>,
    pub y: Vec<f64>,
    pub units: Option<String>,
    pub interpolation: Option<String>,
}

/// Which effective dose curves weight a tally.
pub struct DoseCoefficients {
    /// `"neutron"`, `"photon"` or `"neutron_photon"`.
    pub particle: String,
    pub geometry: String,
    /// ICRP-116 when not given.
    pub data_source: Option<String>,
}

/// The arguments of a tally. [`TallyInputs::build`] checks them together.
#[derive(Default)]
pub struct TallyInputs {
    pub scores: Option<Vec<Score>>,
    pub name: Option<String>,
    pub id: Option<u32>,
    pub nuclides: Option<Vec<String>>,
    pub response: Option<Response>,
    pub cells: Option<Vec<u32>>,
    pub materials: Option<MaterialFilter>,
    pub surfaces: Option<Vec<usize>>,
    pub cosine_bins: Option<Vec<f64>>,
    /// A regular or unstructured mesh filter.
    pub mesh: Option<Filter>,
    pub energy_bins: Option<EnergyBins>,
    pub energy_function: Option<EnergyFunction>,
    pub interpolation: Option<String>,
    pub dose_coefficients: Option<DoseCoefficients>,
    pub particle: Option<ParticleType>,
    pub parent_nuclides: Option<Vec<String>>,
    pub estimator: Option<String>,
    pub covariance: bool,
}

impl TallyInputs {
    /// The tally these arguments describe.
    ///
    /// # Errors
    /// If an argument is not valid, or two of them cannot go together.
    pub fn build(self) -> Result<Tally, String> {
        self.check_exclusive()?;
        let mut tally = Tally::new();
        tally.estimator = self.estimator()?;
        tally.name = self.name;
        tally.tally_id = self.id;
        tally.covariance = self.covariance;
        if let Some(scores) = self.scores {
            check_scores(&scores)?;
            tally.scores = scores;
        }
        match self.response {
            Some(response) => set_response(&mut tally, response)?,
            None => tally.nuclides = self.nuclides.map(nuclide_bins).unwrap_or_default(),
        }
        let (weight, particle) = energy_weight(
            self.energy_function,
            self.interpolation,
            self.dose_coefficients,
            self.particle,
        )?;
        // This order is the order the filters are listed and saved in.
        tally.filters = [
            self.cells
                .map(|ids| Filter::Cell(CellFilter::from_ids(ids))),
            self.materials.map(Filter::Material),
            self.surfaces
                .map(|ids| Filter::Surface(SurfaceFilter::from_ids(ids))),
            self.cosine_bins
                .map(CosineFilter::new)
                .transpose()?
                .map(Filter::Cosine),
            self.mesh,
            self.energy_bins
                .map(energy_filter)
                .transpose()?
                .map(Filter::Energy),
            weight.map(Filter::EnergyFunction),
            particle.map(|p| Filter::ParticleType(ParticleTypeFilter::new(p))),
            // An empty list is not `None`: it is a decay-photon tally whose
            // materials have no gamma emitters, and scores zero. `None`
            // scores every photon.
            self.parent_nuclides
                .map(|names| Filter::ParentNuclide(ParentNuclideFilter::new(names))),
        ]
        .into_iter()
        .flatten()
        .collect();
        tally.validate()?;
        Ok(tally)
    }

    /// Refuses two arguments that say the same thing in different ways.
    fn check_exclusive(&self) -> Result<(), String> {
        for (a, a_given, b, b_given) in [
            (
                "response",
                self.response.is_some(),
                "nuclides",
                self.nuclides.is_some(),
            ),
            (
                "cells",
                self.cells.is_some(),
                "materials",
                self.materials.is_some(),
            ),
            (
                "energy_function",
                self.energy_function.is_some(),
                "dose_coefficients",
                self.dose_coefficients.is_some(),
            ),
        ] {
            if a_given && b_given {
                return Err(format!("{a} and {b} are mutually exclusive"));
            }
        }
        Ok(())
    }

    fn estimator(&self) -> Result<Estimator, String> {
        match (&self.estimator, &self.surfaces) {
            (Some(_), Some(_)) => {
                Err("a surface tally scores at surface crossings; it takes no estimator".into())
            }
            (Some(name), None) => name.parse(),
            (None, Some(_)) => Ok(Estimator::Surface),
            (None, None) => Ok(Estimator::default()),
        }
    }
}

fn check_scores(scores: &[Score]) -> Result<(), String> {
    if scores.is_empty() {
        return Err("scores is empty, so the tally would score nothing".into());
    }
    let mut seen = HashSet::new();
    match scores.iter().find(|s| !seen.insert(s.name())) {
        Some(twice) => Err(format!("score '{}' is given twice", twice.name())),
        None => Ok(()),
    }
}

fn nuclide_bins(names: Vec<String>) -> Vec<NuclideBin> {
    names
        .into_iter()
        .map(|name| {
            if name.eq_ignore_ascii_case("total") {
                NuclideBin::Total
            } else {
                NuclideBin::Specific(name)
            }
        })
        .collect()
}

/// Decouples the tally from the cell's own density. A material response is
/// still macroscopic: its weights are the response material's densities.
fn set_response(tally: &mut Tally, response: Response) -> Result<(), String> {
    tally.multiply_density = false;
    match response {
        Response::Nuclides(names) if names.is_empty() => {
            return Err("response list must not be empty".into());
        }
        Response::Nuclides(names) => {
            tally.nuclides = names.into_iter().map(NuclideBin::Specific).collect();
        }
        Response::Material(densities) if densities.is_empty() => {
            return Err("response material has no nuclides".into());
        }
        Response::Material(densities) => {
            tally.nuclides = vec![NuclideBin::Total];
            tally.overlay_material = Some(densities);
        }
    }
    Ok(())
}

fn energy_filter(bins: EnergyBins) -> Result<EnergyFilter, String> {
    EnergyFilter::try_new(match bins {
        EnergyBins::Edges(edges) => edges,
        EnergyBins::Named(name) => get_group_structure(&name)?.to_vec(),
    })
}

/// The energy weight, and the particle the tally is limited to. A dose curve
/// is only a dose for its own particle, so it decides the particle, and
/// naming the other one is refused.
fn energy_weight(
    function: Option<EnergyFunction>,
    interpolation: Option<String>,
    dose: Option<DoseCoefficients>,
    particle: Option<ParticleType>,
) -> Result<(Option<EnergyFunctionFilter>, Option<ParticleType>), String> {
    if let Some(function) = function {
        return Ok((
            Some(energy_function_filter(function, interpolation)?),
            particle,
        ));
    }
    if interpolation.is_some() {
        return Err(
            "interpolation applies to energy_function only; dose_coefficients are always log-log"
                .into(),
        );
    }
    let Some(dose) = dose else {
        return Ok((None, particle));
    };
    let mut curves = EnergyFunctionFilter::dose_curves(
        &dose.particle,
        &dose.geometry,
        dose.data_source.as_deref().unwrap_or("icrp116"),
    )?;
    if curves.len() > 1 {
        // One filter that picks the curve by particle, and no particle
        // filter: one bin collects them all, so the standard deviation of the
        // total is the right one.
        if particle.is_some() {
            return Err(format!(
                "dose_coefficients=('{}', ...) scores each of its particles against its own \
                 curve, so particle= cannot be given as well",
                dose.particle
            ));
        }
        return Ok((Some(EnergyFunctionFilter::for_particles(curves)), None));
    }
    let (dose, curve) = curves.remove(0);
    match particle {
        Some(requested) if requested != dose => Err(format!(
            "dose_coefficients are for {dose} but particle='{requested}': the {dose} dose curve \
             does not apply to a {requested}. Drop particle=, or pass energy_function= to weight \
             {requested} flux by an arbitrary curve"
        )),
        _ => Ok((Some(curve), Some(dose))),
    }
}

/// The interpolation can be named with the curve or beside it.
fn energy_function_filter(
    function: EnergyFunction,
    beside: Option<String>,
) -> Result<EnergyFunctionFilter, String> {
    let name = match (function.interpolation, beside) {
        (Some(a), Some(b)) if a != b => {
            return Err(format!(
                "energy_function names interpolation '{a}' but interpolation='{b}' was passed"
            ));
        }
        (a, b) => a.or(b),
    };
    let interpolation = match name {
        None => Interpolation::default(),
        Some(name) => Interpolation::from_name(&name).ok_or_else(|| {
            format!("interpolation must be 'cubic', 'linear' or 'log-log', got '{name}'")
        })?,
    };
    let mut filter = EnergyFunctionFilter::try_new(function.energy, function.y, interpolation)?;
    filter.units = function.units;
    Ok(filter)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flux() -> TallyInputs {
        TallyInputs {
            scores: Some(vec!["flux".parse().unwrap()]),
            ..Default::default()
        }
    }

    fn dose(particle: &str) -> Option<DoseCoefficients> {
        Some(DoseCoefficients {
            particle: particle.into(),
            geometry: "ap".into(),
            data_source: None,
        })
    }

    fn curve(energy: Vec<f64>, y: Vec<f64>, interpolation: Option<&str>) -> Option<EnergyFunction> {
        Some(EnergyFunction {
            energy,
            y,
            units: None,
            interpolation: interpolation.map(Into::into),
        })
    }

    fn names(list: &[&str]) -> Option<Vec<String>> {
        Some(list.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn a_plain_call_is_a_track_length_tally_with_no_filters() {
        let tally = flux().build().unwrap();
        assert_eq!(tally.estimator, Estimator::TrackLength);
        assert!(tally.filters.is_empty() && tally.nuclides.is_empty() && tally.multiply_density);
    }

    #[test]
    fn filters_keep_one_order() {
        let tally = TallyInputs {
            parent_nuclides: names(&["Mn56"]),
            dose_coefficients: dose("photon"),
            energy_bins: Some(EnergyBins::Named("CCFE-24-PHOTON".into())),
            cells: Some(vec![2, 1]),
            ..flux()
        }
        .build()
        .unwrap();
        let kinds: Vec<_> = tally.filters.iter().map(Filter::type_name).collect();
        assert_eq!(
            kinds,
            [
                "CellFilter",
                "EnergyFilter",
                "EnergyFunctionFilter",
                "ParticleTypeFilter",
                "ParentNuclideFilter"
            ]
        );
    }

    #[test]
    fn a_dose_curve_decides_the_particle() {
        let build = |curves, particle| {
            TallyInputs {
                dose_coefficients: dose(curves),
                particle,
                ..flux()
            }
            .build()
        };
        let limited_to = |tally: Tally| {
            tally.filters.iter().find_map(|f| match f {
                Filter::ParticleType(p) => Some(p.particle_type),
                _ => None,
            })
        };
        assert_eq!(
            limited_to(build("photon", None).unwrap()),
            Some(ParticleType::Photon)
        );
        assert_eq!(limited_to(build("neutron_photon", None).unwrap()), None);
        for (curves, particle) in [
            ("photon", ParticleType::Neutron),
            ("neutron_photon", ParticleType::Neutron),
        ] {
            assert!(build(curves, Some(particle)).is_err());
        }
        assert!(build("electron", None)
            .unwrap_err()
            .contains("neutron_photon"));
    }

    #[test]
    fn a_response_replaces_the_cell_density() {
        let build = |response| {
            TallyInputs {
                scores: Some(vec!["heating".parse().unwrap()]),
                response: Some(response),
                ..Default::default()
            }
            .build()
        };
        let li = || "Li6".to_string();
        let nuclide = build(Response::Nuclides(vec![li()])).unwrap();
        assert_eq!(nuclide.nuclides, [NuclideBin::Specific(li())]);
        let material = build(Response::Material([(li(), 0.05)].into())).unwrap();
        assert_eq!(material.nuclides, [NuclideBin::Total]);
        assert!(!nuclide.multiply_density && !material.multiply_density);
        assert!(build(Response::Nuclides(vec![])).is_err());
        assert!(build(Response::Material([].into())).is_err());
    }

    #[test]
    fn what_cannot_go_together_is_refused() {
        let refused = |inputs: TallyInputs, why: &str| {
            let error = inputs.build().unwrap_err();
            assert!(error.contains(why), "{error}");
        };
        let points = || (vec![1.0, 2.0], vec![1.0, 2.0]);
        refused(
            TallyInputs {
                cells: Some(vec![1]),
                materials: Some(MaterialFilter {
                    material_ids: vec![1],
                }),
                ..flux()
            },
            "cells and materials are mutually exclusive",
        );
        refused(
            TallyInputs {
                energy_function: curve(points().0, points().1, None),
                dose_coefficients: dose("neutron"),
                ..flux()
            },
            "energy_function and dose_coefficients",
        );
        refused(
            TallyInputs {
                nuclides: names(&["Li6"]),
                response: Some(Response::Nuclides(vec!["Li6".into()])),
                ..flux()
            },
            "response and nuclides",
        );
        refused(
            TallyInputs {
                surfaces: Some(vec![1]),
                estimator: Some("collision".into()),
                ..flux()
            },
            "takes no estimator",
        );
        refused(
            TallyInputs {
                dose_coefficients: dose("neutron"),
                interpolation: Some("linear".into()),
                ..flux()
            },
            "energy_function only",
        );
        refused(
            TallyInputs {
                energy_function: curve(points().0, points().1, Some("log-log")),
                interpolation: Some("linear".into()),
                ..flux()
            },
            "names interpolation 'log-log'",
        );
        refused(
            TallyInputs {
                scores: Some(vec!["flux".parse().unwrap(); 2]),
                ..Default::default()
            },
            "given twice",
        );
    }

    #[test]
    fn a_bin_that_could_never_score_is_refused() {
        for inputs in [
            TallyInputs {
                cells: Some(vec![3, 4, 3]),
                ..flux()
            },
            TallyInputs {
                scores: Some(vec!["current-net".parse().unwrap()]),
                surfaces: Some(vec![3, 3]),
                ..Default::default()
            },
            TallyInputs {
                parent_nuclides: names(&["Mn56", "Co60", "Mn56"]),
                ..flux()
            },
        ] {
            let error = inputs.build().unwrap_err();
            assert!(error.contains("twice"), "{error}");
        }
    }

    #[test]
    fn not_a_number_is_refused_in_bins_and_curves() {
        let nan = f64::NAN;
        for edges in [vec![1.0, nan, 3.0], vec![nan, 3.0]] {
            let bins = Some(EnergyBins::Edges(edges));
            assert!(TallyInputs {
                energy_bins: bins,
                ..flux()
            }
            .build()
            .is_err());
        }
        for (energy, y) in [
            (vec![1.0, nan], vec![1.0, 2.0]),
            (vec![1.0, 2.0], vec![1.0, nan]),
        ] {
            assert!(TallyInputs {
                energy_function: curve(energy, y, Some("linear")),
                ..flux()
            }
            .build()
            .is_err());
        }
    }
}
