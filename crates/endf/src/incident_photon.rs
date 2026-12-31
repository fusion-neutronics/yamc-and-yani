//! What an element does to photons.
//!
//! The evaluations have the cross sections and form factors (files 23 and 27) and how
//! the atom relaxes afterwards (file 28), the last often in a file of its own.

use std::collections::BTreeMap;

use crate::data::ATOMIC_SYMBOL;
use crate::error::{Error, Result};
use crate::function::Tabulated1D;
use crate::material::Material;
use crate::mf::atomic::Subshell;
pub use crate::mf::atomic::{Transition, SUBSHELLS};

/// Photon interaction data for one element.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IncidentPhoton {
    pub atomic_number: i64,
    /// Cross sections in barns against energy in eV, by MT: the numbers are in table
    /// 23.1 of ENDF-102. Those of the subshells follow 533, see
    /// [`IncidentPhoton::photoelectric`].
    pub cross_sections: BTreeMap<i32, Tabulated1D>,
    /// What [`crate::mf::atomic::Mf27`] has, by its MT.
    pub form_factors: BTreeMap<i32, Tabulated1D>,
    /// The subshells and how a hole in each is filled. Empty without relaxation data.
    pub subshells: Vec<Subshell>,
    /// Compton profiles. No evaluation has them: see
    /// [`IncidentPhoton::add_photon_data`].
    pub compton_profiles: Option<ComptonProfiles>,
    /// Bremsstrahlung and density-effect data, likewise.
    pub bremsstrahlung: Option<Bremsstrahlung>,
}

/// Bremsstrahlung data attached to an element, on the shared grids.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Bremsstrahlung {
    /// Mean excitation energy, in eV.
    pub i: f64,
    pub num_electrons: Vec<f64>,
    /// Ionization energy of each subshell, in eV.
    pub ionization_energy: Vec<f64>,
    /// Incident electron kinetic energies, in eV.
    pub electron_energy: Vec<f64>,
    /// Reduced photon energies.
    pub photon_energy: Vec<f64>,
    /// Scaled cross sections in barns: one row per electron energy, one
    /// column per reduced photon energy.
    pub dcs: Vec<Vec<f64>>,
}

/// The Compton profiles of an element, by shell.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ComptonProfiles {
    /// The subshells each profile covers. Empty from an ACE table, which does
    /// not name them.
    pub subshells: Vec<Vec<&'static str>>,
    pub num_electrons: Vec<f64>,
    /// Binding energy in eV.
    pub binding_energy: Vec<f64>,
    /// The profile of each shell, against electron momentum.
    pub j: Vec<Tabulated1D>,
}

impl IncidentPhoton {
    pub fn new(atomic_number: i64) -> IncidentPhoton {
        IncidentPhoton {
            atomic_number,
            ..Default::default()
        }
    }

    /// Puts together the evaluation of an element for photons (or electrons) and, if it
    /// is in a file of its own, the one for its relaxation.
    pub fn from_endf(
        photoatomic: &Material,
        relaxation: Option<&Material>,
    ) -> Result<IncidentPhoton> {
        let header = photoatomic.mf1_mt451();
        let Some(header) = header.filter(|header| [3, 113].contains(&header.nsub)) else {
            return Err(Error::Unsupported {
                what: "photon data from an evaluation that is not of the photoatomic \
                       (NSUB=3) or electroatomic (NSUB=113) sublibrary",
            });
        };
        let mut data = IncidentPhoton::new(header.za / 1000);
        for &(mf, mt) in photoatomic.section_data.keys() {
            if let (23, Some(section)) = (mf, photoatomic.mf23(mt)) {
                data.cross_sections.insert(mt, section.sigma.clone());
            } else if let (27, Some(section)) = (mf, photoatomic.mf27(mt)) {
                data.form_factors.insert(mt, section.h.clone());
            }
        }
        let section = relaxation.unwrap_or(photoatomic).mf28(533);
        if relaxation.is_some() && section.is_none() {
            return Err(Error::Unsupported {
                what: "relaxation data from an evaluation without MF=28 MT=533",
            });
        }
        data.subshells = section.map_or(Vec::new(), |section| section.subshells.clone());
        Ok(data)
    }

    /// The element's symbol, e.g. `"Fe"`.
    pub fn name(&self) -> &'static str {
        let symbol = usize::try_from(self.atomic_number).ok();
        symbol
            .and_then(|z| ATOMIC_SYMBOL.get(z).copied())
            .unwrap_or("?")
    }

    /// The photoelectric cross section of each subshell, with its designator.
    pub fn photoelectric(&self) -> impl Iterator<Item = (usize, &Tabulated1D)> {
        let of_subshells = self.cross_sections.range(534..=572);
        of_subshells.map(|(mt, xs)| (*mt as usize - 533, xs))
    }

    /// Attach the auxiliary Compton profile and bremsstrahlung data.
    ///
    /// None of it is in the evaluation: it is looked up by atomic number in
    /// tabulations that ship alongside, which is what the Python package does
    /// at the end of `from_endf`. Kept as a separate call here because the
    /// data lives in files the caller has to find; see
    /// [`crate::PhotonData`].
    ///
    /// Compton profiles already read from an ACE table are left alone, since
    /// those came from the file being read and are specific to it.
    ///
    /// The binding energies are the evaluation's own, so an electron is bound
    /// the same whether Compton scattering or photoabsorption removes it.
    pub fn add_photon_data(&mut self, data: &crate::PhotonData) -> Result<()> {
        if let Some(profile) = data.compton.get(&self.atomic_number)
            && self.compton_profiles.is_none()
        {
            self.compton_profiles = Some(ComptonProfiles {
                subshells: profile.subshells.clone(),
                num_electrons: profile.num_electrons.clone(),
                binding_energy: profile
                    .subshells
                    .iter()
                    .map(|names| self.binding_energy(names))
                    .collect::<Result<_>>()?,
                j: profile
                    .j
                    .iter()
                    .map(|row| Tabulated1D::new(data.pz.clone(), row.clone()))
                    .collect(),
            });
        }
        if let Some(brem) = data.bremsstrahlung.get(&self.atomic_number) {
            self.bremsstrahlung = Some(Bremsstrahlung {
                i: brem.i,
                num_electrons: brem.num_electrons.clone(),
                ionization_energy: brem.ionization_energy.clone(),
                electron_energy: data.electron_energy.clone(),
                photon_energy: data.photon_energy.clone(),
                dcs: brem.dcs.clone(),
            });
        }
        Ok(())
    }

    /// The binding energy in eV of a profile that covers `names`: the mean
    /// over its subshells, weighted by the electrons in each.
    ///
    /// The relaxation data gives it, or the photoelectric edges in a library
    /// that has none. Two evaluations can put an atom's outermost electrons in
    /// different subshells (Biggs has a 5d electron in Ce and two 6s in Ir,
    /// where EADL has neither), so a valence subshell this one leaves empty
    /// takes the energy of its least bound electron.
    fn binding_energy(&self, names: &[&'static str]) -> Result<f64> {
        let mut bound: BTreeMap<&str, (f64, f64)> = self
            .subshells
            .iter()
            .map(|subshell| (SUBSHELLS[subshell.subi], (subshell.ebi, subshell.eln)))
            .collect();
        if bound.is_empty() {
            let edges = self.photoelectric();
            bound = edges
                .filter_map(|(subshell, xs)| Some((SUBSHELLS[subshell], (*xs.x.first()?, 1.0))))
                .collect();
        }
        let found: Vec<(f64, f64)> = names.iter().filter_map(|n| bound.get(n).copied()).collect();
        let electrons: f64 = found.iter().map(|&(_, n)| n).sum();
        if electrons > 0.0 {
            return Ok(found.iter().map(|&(e, n)| e * n).sum::<f64>() / electrons);
        }
        let outermost = bound.keys().map(|name| principal(name)).max();
        let valence = |name: &&str| Some(principal(name) + orbital(name)) > outermost;
        match bound.values().map(|&(e, _)| e).reduce(f64::min) {
            Some(least) if names.iter().all(valence) => Ok(least),
            _ => Err(Error::MalformedEndf {
                what: format!(
                    "{} has no binding energy for subshell {}",
                    self.name(),
                    names.join(",")
                ),
            }),
        }
    }
}

/// Cumulative distributions for a set of Compton profiles.
///
/// Each profile is integrated over the momentum grid by the trapezoidal rule.
/// The result is deliberately left un-normalised, so each row ends near 0.5
/// rather than 1: a profile is tabulated for positive momentum only and the
/// missing half is symmetric, which is what samplers expect.
///
/// `j` is `n_shells` rows of `pz.len()` values.
pub fn compton_profile_cdfs(j: &[Vec<f64>], pz: &[f64]) -> Vec<Vec<f64>> {
    j.iter()
        .map(|row| {
            let mut cdf = vec![0.0; row.len()];
            let mut running = 0.0;
            for i in 1..row.len().min(pz.len()) {
                running += 0.5 * (row[i - 1] + row[i]) * (pz[i] - pz[i - 1]);
                cdf[i] = running;
            }
            cdf
        })
        .collect()
}

/// The principal quantum number of a subshell: 1 for `K`, 4 for `N7`.
fn principal(name: &str) -> u8 {
    name.as_bytes()[0] - b'J'
}

/// The orbital quantum number of a subshell: 0 for `K` and `L1`, 3 for `N7`.
fn orbital(name: &str) -> u8 {
    name[1..].parse().map_or(0, |i: u8| i / 2)
}

/// The rows of the subshell table each Compton profile's vacancy can be in.
///
/// Returned in CSR form: profile `c` covers the rows
/// `indices[offsets[c]..offsets[c + 1]]`, with weights that share its vacancy
/// between them by occupancy and sum to one. The range is empty for a subshell
/// the table leaves without electrons.
pub fn compton_subshell_map(
    profiles: &[Vec<&str>],
    rows: &[(&str, f64)],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut offsets = vec![0usize];
    let mut indices: Vec<usize> = Vec::new();
    let mut weights: Vec<f64> = Vec::new();
    for names in profiles {
        let covered = || {
            rows.iter()
                .enumerate()
                .filter(|(_, (name, n))| *n > 0.0 && names.contains(name))
        };
        let electrons: f64 = covered().map(|(_, (_, n))| n).sum();
        for (i, (_, n)) in covered() {
            indices.push(i);
            weights.push(n / electrons);
        }
        offsets.push(indices.len());
    }
    (offsets, indices, weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHOTOAT_H: &[u8] = include_bytes!("../fixtures/photoat-001_H_000.endf.xz");
    const ATOM_H: &[u8] = include_bytes!("../fixtures/atom-001_H_000.endf.xz");

    fn material(raw: &[u8]) -> Material {
        Material::from_str(&crate::testdata::text(raw)).unwrap()
    }

    #[test]
    fn rejects_other_sublibraries() {
        let evaluation = material(ATOM_H);
        let error = IncidentPhoton::from_endf(&evaluation, None).unwrap_err();
        assert!(error.to_string().contains("photoatomic (NSUB=3)"));
    }

    #[test]
    fn reads_electroatomic_cross_sections() {
        let evaluation = material(include_bytes!("../fixtures/e-001_H_000.endf.xz"));
        assert_eq!(evaluation.mf1_mt451().unwrap().nsub, 113);
        let data = IncidentPhoton::from_endf(&evaluation, None).unwrap();
        assert_eq!(
            data.cross_sections.keys().copied().collect::<Vec<_>>(),
            [501, 522, 525, 526, 527, 528, 534]
        );
        for (&mt, xs) in &data.cross_sections {
            assert_eq!(xs, &evaluation.mf23(mt).unwrap().sigma);
        }
    }

    #[test]
    fn puts_a_photoatomic_evaluation_together() {
        let evaluation = material(PHOTOAT_H);
        let data = IncidentPhoton::from_endf(&evaluation, None).unwrap();
        assert_eq!((data.atomic_number, data.name()), (1, "H"));
        assert_eq!(
            data.cross_sections.keys().copied().collect::<Vec<_>>(),
            [501, 502, 504, 515, 516, 517, 522, 534]
        );
        for (&mt, xs) in &data.cross_sections {
            assert_eq!(xs, &evaluation.mf23(mt).unwrap().sigma);
        }
        assert_eq!(
            data.form_factors.keys().copied().collect::<Vec<_>>(),
            [502, 504, 505, 506]
        );
        for (&mt, table) in &data.form_factors {
            assert_eq!(table, &evaluation.mf27(mt).unwrap().h);
        }
        let photoelectric: Vec<_> = data.photoelectric().collect();
        assert_eq!(photoelectric, [(1, &data.cross_sections[&534])]);
    }

    #[test]
    fn relaxation_data_can_be_in_a_file_of_its_own() {
        let photoatomic = material(PHOTOAT_H);
        let without = IncidentPhoton::from_endf(&photoatomic, None).unwrap();
        assert!(without.subshells.is_empty());

        let with = IncidentPhoton::from_endf(&photoatomic, Some(&material(ATOM_H))).unwrap();
        let k = Subshell {
            subi: 1,
            ebi: 13.6,
            eln: 1.0,
            transitions: vec![],
        };
        assert_eq!(with.subshells, [k]);

        let error = IncidentPhoton::from_endf(&photoatomic, Some(&photoatomic)).unwrap_err();
        assert!(error.to_string().contains("relaxation"), "{error}");
    }

    #[test]
    fn a_compton_cdf_integrates_the_profile() {
        // A flat profile of height 2 over a unit-spaced grid accumulates 2 per
        // step by the trapezoidal rule.
        let pz = [0.0, 1.0, 2.0, 3.0];
        let j = vec![vec![2.0, 2.0, 2.0, 2.0]];
        assert_eq!(
            compton_profile_cdfs(&j, &pz),
            vec![vec![0.0, 2.0, 4.0, 6.0]]
        );

        // A triangle: the first step averages 0 and 1.
        let j = vec![vec![0.0, 1.0, 0.0, 0.0]];
        assert_eq!(
            compton_profile_cdfs(&j, &pz),
            vec![vec![0.0, 0.5, 1.0, 1.0]]
        );
    }

    const NEON: [(&str, f64); 4] = [("K", 2.0), ("L1", 2.0), ("L2", 2.0), ("L3", 4.0)];

    #[test]
    fn compton_profiles_map_onto_the_subshells_they_name() {
        // An unsplit 2p, and the profiles in another order than the rows.
        let profiles = [vec!["L2", "L3"], vec!["K"], vec!["L1"]];
        let (offsets, indices, weights) = compton_subshell_map(&profiles, &NEON);
        assert_eq!(offsets, [0, 2, 3, 4]);
        assert_eq!(indices, [2, 3, 0, 1]);
        assert_eq!(weights, [2.0 / 6.0, 4.0 / 6.0, 1.0, 1.0]);
    }

    #[test]
    fn a_subshell_without_electrons_leaves_the_others_mapped() {
        let profiles = [vec!["K"], vec!["M1"], vec!["L3"]];
        let (offsets, indices, _) = compton_subshell_map(&profiles, &NEON);
        assert_eq!(offsets, [0, 1, 1, 2]);
        assert_eq!(indices, [0, 3]);
    }

    fn bound(z: i64, shells: &[(&'static str, f64, f64)]) -> IncidentPhoton {
        let mut data = IncidentPhoton::new(z);
        let subshell = |&(name, ebi, eln): &(&str, f64, f64)| Subshell {
            subi: SUBSHELLS.iter().position(|known| *known == name).unwrap(),
            ebi,
            eln,
            transitions: vec![],
        };
        data.subshells = shells.iter().map(subshell).collect();
        data
    }

    #[test]
    fn a_profile_is_bound_as_its_subshells_are() {
        let iron = bound(
            26,
            &[("K", 7117.0, 2.0), ("L2", 726.0, 2.0), ("L3", 713.0, 4.0)],
        );
        assert_eq!(iron.binding_energy(&["K"]).unwrap(), 7117.0);
        let mean = (2.0 * 726.0 + 4.0 * 713.0) / 6.0;
        assert_eq!(iron.binding_energy(&["L2", "L3"]).unwrap(), mean);
    }

    #[test]
    fn only_a_valence_subshell_may_be_missing() {
        // EADL's outer subshells of Ce and Ir.
        let cerium = bound(
            58,
            &[("O1", 39.0, 2.0), ("O3", 22.0, 4.0), ("P1", 5.77, 2.0)],
        );
        assert_eq!(cerium.binding_energy(&["O4"]).unwrap(), 5.77);
        let iridium = bound(77, &[("O3", 53.0, 4.0), ("O5", 9.6, 5.4)]);
        assert_eq!(iridium.binding_energy(&["P1"]).unwrap(), 9.6);
        for missing in ["K", "L3", "N1", "O2"] {
            let error = cerium.binding_energy(&[missing]).unwrap_err().to_string();
            assert!(error.contains(missing) && error.contains("Ce"), "{error}");
        }
    }
}
