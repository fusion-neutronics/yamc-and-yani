//! Auxiliary photon data: Compton profiles and bremsstrahlung.
//!
//! None of this is ENDF. The photoatomic sublibrary does not carry Compton
//! profiles, bremsstrahlung cross sections or the density effect correction,
//! so a transport code that needs them takes them from separate tabulations:
//! Biggs, Mendelsohn and Mann (1975); Seltzer and Berger (1986); Sternheimer,
//! Berger and Seltzer (1984). The Python package attaches them to an
//! [`crate::IncidentPhoton`] by atomic number after reading the evaluation,
//! and so does this.
//!
//! Three files in `crates/yamc-convert/data`, one per tabulation, each named for what
//! it holds and where it came from. All plain text, so this crate needs
//! no reader for them. See `crates/yamc-convert/data/README.md` for provenance.
//!
//! * `compton_profiles_biggs1975.txt`
//! * `density_effect_sternheimer1982.txt`
//! * `bremsstrahlung_seltzer_berger1986.txt`
//!
//! They are not embedded in the crate. Together they are about 2.4 MB, which
//! does not belong in every binary that links this, and a consumer reading
//! nuclear data is opening files anyway.

use std::collections::BTreeMap;
use std::path::Path;

use crate::data::EV_PER_MEV;
use crate::error::{Error, Result};
use crate::incident_photon::SUBSHELLS;
use crate::spline::CubicSpline;

/// The highest atomic number the tabulations cover.
pub const MAX_Z: i64 = 100;

/// Compton profiles for one element, per subshell.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ComptonProfile {
    /// The subshells each profile covers: one, or a spin-orbit pair the
    /// source does not split.
    pub subshells: Vec<Vec<&'static str>>,
    /// Electrons in each profile.
    pub num_electrons: Vec<f64>,
    /// J(pz) for each profile, on the shared [`PhotonData::pz`] grid.
    pub j: Vec<Vec<f64>>,
}

/// Bremsstrahlung and density-effect data for one element.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Bremsstrahlung {
    /// Mean excitation energy, in eV.
    pub i: f64,
    /// Electrons in each subshell.
    pub num_electrons: Vec<f64>,
    /// Ionization energy of each subshell, in eV.
    pub ionization_energy: Vec<f64>,
    /// Scaled differential cross sections in barns, resampled onto
    /// [`PhotonData::electron_energy`]: one row per incident electron energy,
    /// one column per reduced photon energy.
    pub dcs: Vec<Vec<f64>>,
}

/// The auxiliary photon data for every element the tabulations cover.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PhotonData {
    /// The projected momentum grid the Compton profiles are given on.
    pub pz: Vec<f64>,
    /// Incident electron kinetic energies the cross sections are resampled
    /// onto, in eV: 200 points logarithmically spaced from 1 keV to 1 GeV.
    pub electron_energy: Vec<f64>,
    /// Reduced photon energies, the columns of each `dcs`.
    pub photon_energy: Vec<f64>,
    /// By atomic number.
    pub compton: BTreeMap<i64, ComptonProfile>,
    /// By atomic number.
    pub bremsstrahlung: BTreeMap<i64, Bremsstrahlung>,
}

impl PhotonData {
    /// Read the three tabulations.
    ///
    /// One argument per source rather than one per format: the Compton
    /// profiles and the density effect come from unrelated measurements and
    /// only shared a file because they shared an HDF5 container upstream.
    pub fn from_files(
        compton_profiles: impl AsRef<Path>,
        density_effect: impl AsRef<Path>,
        bremsstrahlung: impl AsRef<Path>,
    ) -> Result<PhotonData> {
        PhotonData::from_texts(
            &std::fs::read_to_string(compton_profiles)?,
            &std::fs::read_to_string(density_effect)?,
            &std::fs::read_to_string(bremsstrahlung)?,
        )
    }

    /// Read the three tabulations from their text, as the files hold it.
    pub fn from_texts(
        compton_profiles: &str,
        density_effect: &str,
        bremsstrahlung: &str,
    ) -> Result<PhotonData> {
        let mut data = PhotonData::default();
        parse_aux_into(&mut data, compton_profiles)?;
        parse_aux_into(&mut data, density_effect)?;
        data.add_bremsstrahlung(bremsstrahlung)?;
        Ok(data)
    }
}

fn bad(what: &'static str) -> Error {
    Error::Unsupported { what }
}

/// The entry of [`SUBSHELLS`] with this name.
fn subshell(name: &str) -> Option<&'static str> {
    SUBSHELLS.into_iter().skip(1).find(|&s| s == name)
}

/// Take `n` floats off the front of an iterator.
fn take_floats<'a>(
    tokens: &mut impl Iterator<Item = &'a str>,
    n: usize,
    what: &'static str,
) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let token = tokens.next().ok_or_else(|| bad(what))?;
        out.push(token.parse::<f64>().map_err(|_| bad(what))?);
    }
    Ok(out)
}

/// Parse one tabulation into `data`.
///
/// Each file still opens with its own `COMPTON` or `DENSITY` marker, so the
/// same reader takes either and the split into per-source files needed no
/// change to the format.
fn parse_aux_into(data: &mut PhotonData, text: &str) -> Result<()> {
    let mut section = "";

    for line in text.lines() {
        let line = line.trim();
        // Each file opens with a provenance header naming its source.
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "COMPTON" || line == "DENSITY" {
            section = if line == "COMPTON" {
                "compton"
            } else {
                "density"
            };
            continue;
        }

        let mut tokens = line.split_whitespace();
        let tag = tokens
            .next()
            .ok_or_else(|| bad("an empty photon data line"))?;

        if tag == "pz" {
            let n: usize = tokens
                .next()
                .and_then(|t| t.parse().ok())
                .ok_or_else(|| bad("the pz count in the photon data"))?;
            data.pz = take_floats(&mut tokens, n, "the pz grid in the photon data")?;
            continue;
        }
        if tag != "Z" {
            return Err(bad("an unrecognised line in the photon data"));
        }

        let z: i64 = tokens
            .next()
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| bad("an atomic number in the photon data"))?;
        let nss: usize = tokens
            .next()
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| bad("a subshell count in the photon data"))?;

        match section {
            "compton" => {
                let subshells = tokens
                    .by_ref()
                    .take(nss)
                    .map(|names| names.split(',').map(subshell).collect())
                    .collect::<Option<_>>()
                    .ok_or_else(|| bad("a subshell name in the Compton profiles"))?;
                let num_electrons = take_floats(&mut tokens, nss, "Compton num_electrons")?;
                let flat = take_floats(&mut tokens, nss * data.pz.len(), "Compton J")?;
                let j = flat.chunks(data.pz.len()).map(<[f64]>::to_vec).collect();
                data.compton.insert(
                    z,
                    ComptonProfile {
                        subshells,
                        num_electrons,
                        j,
                    },
                );
            }
            "density" => {
                let i = take_floats(&mut tokens, 1, "the mean excitation energy")?[0];
                let num_electrons = take_floats(&mut tokens, nss, "density num_electrons")?;
                let ionization_energy = take_floats(&mut tokens, nss, "ionization_energy")?;
                data.bremsstrahlung.insert(
                    z,
                    Bremsstrahlung {
                        i,
                        num_electrons,
                        ionization_energy,
                        dcs: Vec::new(),
                    },
                );
            }
            _ => return Err(bad("a photon data line before its section header")),
        }
    }
    Ok(())
}

impl PhotonData {
    /// Read the Seltzer-Berger bremsstrahlung table and resample its cross sections onto the common grid.
    ///
    /// The file gives the scaled cross sections on 57 tabulated electron
    /// energies. They are interpolated with a not-a-knot cubic spline in log
    /// energy (linear in the cross section itself) onto 200 logarithmically
    /// spaced points, which is exactly what the Python package does with
    /// `scipy.interpolate.CubicSpline`.
    fn add_bremsstrahlung(&mut self, text: &str) -> Result<()> {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        let number = |i: usize, what: &'static str| -> Result<f64> {
            tokens
                .get(i)
                .ok_or_else(|| bad(what))?
                .parse::<f64>()
                .map_err(|_| bad(what))
        };

        // The counts sit at fixed offsets in the header.
        let n = number(37, "the electron energy count in the bremsstrahlung table")? as usize;
        let k = number(38, "the photon energy count in the bremsstrahlung table")? as usize;
        let mut p = 39;

        // 200 points from 1 keV to 1 GeV, matching `np.logspace(3, 9, 200)`.
        self.electron_energy = (0..200)
            .map(|i| 10f64.powf(3.0 + 6.0 * i as f64 / 199.0))
            .collect();
        let log_energy: Vec<f64> = self.electron_energy.iter().map(|e| e.ln()).collect();

        // Tabulated energies are in MeV; the spline runs in log eV.
        let mut logx = Vec::with_capacity(n);
        for i in 0..n {
            logx.push(
                (number(p + i, "an electron energy in the bremsstrahlung table")? * EV_PER_MEV)
                    .ln(),
            );
        }
        p += n;

        self.photon_energy = (0..k)
            .map(|i| number(p + i, "a photon energy in the bremsstrahlung table"))
            .collect::<Result<_>>()?;
        p += k;

        for z in 1..=MAX_Z {
            // Row-major, `n` electron energies by `k` photon energies, in
            // millibarns.
            let mut y = vec![vec![0.0; k]; n];
            for (row, values) in y.iter_mut().enumerate() {
                for (col, value) in values.iter_mut().enumerate() {
                    *value = number(
                        p + row * k + col,
                        "a cross section in the bremsstrahlung table",
                    )? * 1.0e-3;
                }
            }
            p += n * k;

            // One spline per reduced photon energy, down the electron energy
            // axis. Built column by column, then transposed into rows so the
            // result is indexed the way the Python package indexes it.
            let mut dcs = vec![vec![0.0; k]; log_energy.len()];
            let mut column = vec![0.0; n];
            for j in 0..k {
                for (i, value) in column.iter_mut().enumerate() {
                    *value = y[i][j];
                }
                let spline = CubicSpline::new(&logx, &column)?;
                for (row, &q) in log_energy.iter().enumerate() {
                    dcs[row][j] = spline.eval(q);
                }
            }

            self.bremsstrahlung
                .get_mut(&z)
                .ok_or_else(|| bad("the Seltzer-Berger bremsstrahlung table covers an element the density data does not"))?
                .dcs = dcs;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn datafiles() -> PathBuf {
        // In `packages/yamc/python/yamc/data`, not beside this crate. They are not the
        // parser's data: it takes paths and never looks a file up by name.
        // They are yamc's data, and living inside the Python package is what
        // puts them in the wheel under `yamc/data` rather than in a top-level
        // `crates/` directory in site-packages.
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../yamc-convert/data")
    }

    fn load() -> PhotonData {
        let d = datafiles();
        PhotonData::from_files(
            d.join("compton_profiles_biggs1975.txt"),
            d.join("density_effect_sternheimer1982.txt"),
            d.join("bremsstrahlung_seltzer_berger1986.txt"),
        )
        .unwrap()
    }

    #[test]
    fn reads_every_element() {
        let data = load();
        assert_eq!(data.pz.len(), 31);
        assert_eq!(data.compton.len(), MAX_Z as usize);
        assert_eq!(data.bremsstrahlung.len(), MAX_Z as usize);
        assert_eq!(data.photon_energy.len(), 30);
        assert_eq!(data.electron_energy.len(), 200);

        // The grid is 1 keV to 1 GeV inclusive.
        assert!((data.electron_energy[0] - 1.0e3).abs() < 1e-9);
        assert!((data.electron_energy[199] - 1.0e9).abs() < 1.0);

        // Hydrogen has one subshell, uranium 27.
        let h = &data.compton[&1];
        assert_eq!(h.num_electrons, [1.0]);
        assert_eq!(h.j.len(), 1);
        assert_eq!(h.j[0].len(), 31);
        assert_eq!(data.compton[&92].num_electrons.len(), 27);

        // Every element's dcs is the full resampled grid.
        for z in 1..=MAX_Z {
            let b = &data.bremsstrahlung[&z];
            assert_eq!(b.dcs.len(), 200, "Z={z}");
            assert_eq!(b.dcs[0].len(), 30, "Z={z}");
            assert!(b.i > 0.0, "Z={z} should have a mean excitation energy");
        }
    }

    /// The electrons of each element are all there, in subshells that can hold
    /// them, named once and most-bound-first within a shell.
    #[test]
    fn compton_occupancies_fill_their_subshells() {
        // 2j + 1, by the digit of the name.
        let holds = |name: &str| match &name[1..] {
            "" | "1" | "2" => 2.0,
            "3" | "4" => 4.0,
            "5" | "6" => 6.0,
            _ => 8.0,
        };
        for (z, profile) in &load().compton {
            assert_eq!(
                profile.num_electrons.iter().sum::<f64>(),
                *z as f64,
                "Z={z}"
            );
            for (names, &n) in profile.subshells.iter().zip(&profile.num_electrons) {
                let capacity: f64 = names.iter().map(|name| holds(name)).sum();
                assert!(n > 0.0 && n <= capacity, "Z={z} {names:?}: {n} electrons");
            }
            let order: Vec<_> = profile
                .subshells
                .iter()
                .flatten()
                .map(|name| SUBSHELLS.iter().position(|s| s == name))
                .collect();
            assert!(order.is_sorted_by(|a, b| a < b), "Z={z}");
        }
    }

    /// Each profile is named for the subshell it belongs to. A subshell
    /// contracts as Z grows, so its J(0) falls. The most it rises from one
    /// element to the next is 12%, where the 3d shell takes a 4s electron (Cr,
    /// Cu), and the most it falls is 39%, from He to Li. A 4f profile taken for
    /// a 5s one is out by a factor of eight.
    #[test]
    fn a_subshell_keeps_its_profile_from_element_to_element() {
        let data = load();
        let mut last: BTreeMap<&[&str], f64> = BTreeMap::new();
        for (z, profile) in &data.compton {
            for (names, j) in profile.subshells.iter().zip(&profile.j) {
                if let Some(before) = last.insert(names, j[0]) {
                    let ratio = j[0] / before;
                    assert!((0.6..1.12).contains(&ratio), "Z={z} {names:?}: {ratio}");
                }
            }
        }
        // Lead's 4f and 5s, which hold 14 and 2 electrons.
        let lead = &data.compton[&82];
        let of = |name| lead.subshells.iter().position(|s| s == &[name]).unwrap();
        assert_eq!(lead.num_electrons[of("N7")], 8.0);
        assert_eq!(lead.num_electrons[of("O1")], 2.0);
        assert!(lead.j[of("O1")][0] > 4.0 * lead.j[of("N7")][0]);
    }

    /// Attaching the data to an element fills in its photon tabulations.
    #[test]
    fn attaches_to_an_incident_photon() {
        let data = load();
        let material = crate::Material::from_str(&crate::testdata::text(include_bytes!(
            "../fixtures/photoat-001_H_000.endf.xz"
        )))
        .unwrap();
        let mut photon = crate::IncidentPhoton::from_endf(&material, None).unwrap();

        // An ENDF evaluation carries neither, so both are absent until asked
        // for -- which is the difference from the Python package, where the
        // lookup happens inside `from_endf`.
        assert!(photon.compton_profiles.is_none());
        assert!(photon.bremsstrahlung.is_none());

        photon.add_photon_data(&data).unwrap();

        let profiles = photon.compton_profiles.as_ref().expect("hydrogen profiles");
        assert_eq!(profiles.num_electrons, [1.0]);
        // The K edge of the photoelectric cross section.
        assert_eq!(profiles.binding_energy, [13.6]);
        // J comes across as a Tabulated1D against pz, as it does in Python.
        assert_eq!(profiles.j.len(), 1);
        assert_eq!(profiles.j[0].x, data.pz);
        assert_eq!(profiles.j[0].y, data.compton[&1].j[0]);

        let brem = photon.bremsstrahlung.as_ref().expect("hydrogen brem");
        assert_eq!(brem.i, data.bremsstrahlung[&1].i);
        assert_eq!(brem.electron_energy.len(), 200);
        assert_eq!(brem.dcs.len(), 200);
        assert_eq!(brem.dcs[0].len(), 30);
    }

    /// Spot values taken from the Python package, which reads the HDF5 files
    /// with h5py and resamples with `scipy.interpolate.CubicSpline`. Two
    /// different source formats and two different spline implementations
    /// agreeing is the point of the check.
    #[test]
    fn agrees_with_the_python_reader() {
        let data = load();

        // Compton profiles come straight off the file.
        assert_eq!(data.pz[0], 0.0);
        assert_eq!(data.pz[30], 100.0);
        let u = &data.compton[&92];
        assert_eq!(
            (u.subshells[0].as_slice(), u.j[0][0]),
            (&["K"][..], 0.00743)
        );

        // The resampled cross sections go through the spline.
        let u = &data.bremsstrahlung[&92];
        assert_eq!(u.i, 890.0);
        for (row, col, want) in [
            (0usize, 0usize, 0.00046007999999999997),
            (0, 29, 0.0010523499999999999),
            (100, 15, 0.0038985821050669185),
            (199, 29, 0.00147492),
        ] {
            let got = u.dcs[row][col];
            assert!(
                (got - want).abs() <= 1e-12 * want.abs(),
                "dcs[{row}][{col}]: got {got}, want {want}"
            );
        }
    }
}
