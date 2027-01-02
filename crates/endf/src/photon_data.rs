//! Auxiliary photon data: Compton profiles and bremsstrahlung.
//!
//! None of this is ENDF. The photoatomic sublibrary does not carry Compton
//! profiles, bremsstrahlung cross sections or the density effect correction,
//! so a transport code that needs them takes them from separate tabulations:
//! Biggs, Mendelsohn and Mann (1975); Seltzer and Berger (1986); Sternheimer,
//! Berger and Seltzer (1984). [`crate::IncidentPhoton::add_photon_data`] adds them to an
//! element that was read from an evaluation.
//!
//! Three files in `crates/yamc-convert/data`, one per tabulation. All plain text, so this
//! crate needs no reader for them. See `crates/yamc-convert/data/README.md` for provenance.
//!
//! * `compton_profiles.txt`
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
use crate::function::Tabulated1D;
use crate::mf::atomic::SUBSHELLS;
use crate::spline::CubicSpline;

/// The highest atomic number the tabulations cover.
pub const MAX_Z: i64 = 100;

/// The Compton profile of one subshell.
#[derive(Debug, Clone, PartialEq)]
pub struct ComptonProfile {
    /// The subshell as ENDF names it, `K` or `N7`.
    pub subshell: &'static str,
    pub num_electrons: f64,
    /// J against the momentum along the scattering vector, from zero up, in atomic units.
    pub j: Tabulated1D,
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
    /// Incident electron kinetic energies the cross sections are resampled
    /// onto, in eV: 200 points logarithmically spaced from 1 keV to 1 GeV.
    pub electron_energy: Vec<f64>,
    /// Reduced photon energies, the columns of each `dcs`.
    pub photon_energy: Vec<f64>,
    /// By atomic number, one for each subshell.
    pub compton: BTreeMap<i64, Vec<ComptonProfile>>,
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
/// Each file opens with a `COMPTON` or `DENSITY` marker, so the same reader takes
/// either. A line of the first is a subshell, on the momenta of the last `pz` line
/// before it, so that each can have its own. A line of the second is an element.
fn parse_aux_into(data: &mut PhotonData, text: &str) -> Result<()> {
    let mut section = "";
    let mut pz = Vec::new();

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
            pz = tokens
                .map(|t| t.parse().ok())
                .collect::<Option<Vec<f64>>>()
                .ok_or_else(|| bad("the momenta in the Compton profiles"))?;
            continue;
        }
        if tag != "Z" {
            return Err(bad("an unrecognised line in the photon data"));
        }

        let z: i64 = tokens
            .next()
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| bad("an atomic number in the photon data"))?;

        match section {
            "compton" => {
                let subshell = tokens
                    .next()
                    .and_then(subshell)
                    .ok_or_else(|| bad("a subshell name in the Compton profiles"))?;
                let num_electrons = take_floats(&mut tokens, 1, "Compton num_electrons")?[0];
                let j = take_floats(&mut tokens, pz.len(), "Compton J")?;
                if j.is_empty() || tokens.next().is_some() {
                    return Err(bad("a Compton profile that is not one value a momentum"));
                }
                data.compton.entry(z).or_default().push(ComptonProfile {
                    subshell,
                    num_electrons,
                    j: Tabulated1D::new(pz.clone(), j),
                });
            }
            "density" => {
                let nss: usize = tokens
                    .next()
                    .and_then(|t| t.parse().ok())
                    .ok_or_else(|| bad("a subshell count in the photon data"))?;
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

/// How many electron energies the bremsstrahlung cross sections are given at, and the
/// decades of eV they go from and to.
const ELECTRON_ENERGIES: usize = 200;
const ELECTRON_DECADES: (f64, f64) = (3.0, 9.0);

impl PhotonData {
    /// Read Seltzer's bremsstrahlung cross sections, and give them at electron energies
    /// evenly spaced in the logarithm.
    ///
    /// The file has four lines of title, how many electron and photon energies there are,
    /// and those energies: the electron's in MeV, the photon's as a fraction of it. Then come
    /// the cross sections in millibarns, by element from hydrogen up, by electron energy and
    /// by photon energy. Each is smooth in the logarithm of the electron energy, so a
    /// [`CubicSpline`] in that takes it from the energies of the file to ours.
    fn add_bremsstrahlung(&mut self, text: &str) -> Result<()> {
        let short = || bad("a bremsstrahlung table that is not whole");
        let mut fields = text.lines().skip(4).flat_map(str::split_whitespace);
        let mut count = || fields.next()?.parse::<usize>().ok();
        let (n, k) = count().zip(count()).ok_or_else(short)?;
        let mut numbers = fields.map_while(|field| field.parse::<f64>().ok());
        let mut read = |n: usize, unit: f64| {
            let values: Vec<f64> = numbers.by_ref().take(n).map(|v| v * unit).collect();
            (values.len() == n).then_some(values).ok_or_else(short)
        };

        let tabulated: Vec<f64> = read(n, EV_PER_MEV)?.iter().map(|e| e.ln()).collect();
        self.photon_energy = read(k, 1.0)?;
        let (from, to) = ELECTRON_DECADES;
        let step = |i| (to - from) * i as f64 / (ELECTRON_ENERGIES - 1) as f64;
        self.electron_energy = (0..ELECTRON_ENERGIES)
            .map(|i| 10f64.powf(from + step(i)))
            .collect();

        for z in 1..=MAX_Z {
            let xs = read(n * k, 1.0e-3)?;
            let of_photon = |j| {
                let column: Vec<f64> = xs.iter().skip(j).step_by(k).copied().collect();
                CubicSpline::new(&tabulated, &column)
            };
            let splines: Vec<CubicSpline> = (0..k).map(of_photon).collect::<Result<_>>()?;
            let at = |e: &f64| splines.iter().map(|xs| xs.eval(e.ln())).collect();
            let element = self.bremsstrahlung.get_mut(&z);
            element
                .ok_or_else(|| bad("bremsstrahlung of an element that has no density effect data"))?
                .dcs = self.electron_energy.iter().map(at).collect();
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
            d.join("compton_profiles.txt"),
            d.join("density_effect_sternheimer1982.txt"),
            d.join("bremsstrahlung_seltzer_berger1986.txt"),
        )
        .unwrap()
    }

    #[test]
    fn reads_every_element() {
        let data = load();
        assert_eq!(data.compton.len(), MAX_Z as usize);
        assert_eq!(data.bremsstrahlung.len(), MAX_Z as usize);
        assert_eq!(data.photon_energy.len(), 30);
        assert_eq!(data.electron_energy.len(), 200);

        // The grid is 1 keV to 1 GeV inclusive.
        assert!((data.electron_energy[0] - 1.0e3).abs() < 1e-9);
        assert!((data.electron_energy[199] - 1.0e9).abs() < 1.0);

        // Every element's dcs is the full resampled grid.
        for z in 1..=MAX_Z {
            let b = &data.bremsstrahlung[&z];
            assert_eq!(b.dcs.len(), 200, "Z={z}");
            assert_eq!(b.dcs[0].len(), 30, "Z={z}");
            assert!(b.i > 0.0, "Z={z} should have a mean excitation energy");
        }
    }

    /// The electrons of each element are all there, in subshells that can hold them,
    /// named once and most bound first within a shell. The profile of each falls with
    /// momentum and has half the electrons above zero, but for those that Biggs's tables
    /// do not reach: a sixth in the K shell of fermium.
    #[test]
    fn compton_profiles_hold_every_electron() {
        // 2j + 1, by the digit of the name.
        let holds = |name: &str| match &name[1..] {
            "" | "1" | "2" => 2.0,
            "3" | "4" => 4.0,
            "5" | "6" => 6.0,
            _ => 8.0,
        };
        for (z, profiles) in &load().compton {
            let electrons: f64 = profiles.iter().map(|p| p.num_electrons).sum();
            assert!((electrons - *z as f64).abs() < 1e-3, "Z={z}: {electrons}");
            let order = |p: &ComptonProfile| SUBSHELLS.iter().position(|&s| s == p.subshell);
            assert!(profiles.is_sorted_by(|a, b| order(a) < order(b)), "Z={z}");
            for ComptonProfile {
                subshell,
                num_electrons: n,
                j,
            } in profiles
            {
                assert!(
                    (0.0..=holds(subshell)).contains(n),
                    "Z={z} {subshell}: {n} electrons"
                );
                assert!(j.x[0] == 0.0 && j.x.is_sorted_by(|a, b| a < b));
                assert!(j.y.is_sorted_by(|a, b| a >= b), "Z={z} {subshell}");
                let half = *j.integral().last().unwrap();
                assert!((0.41..0.52).contains(&half), "Z={z} {subshell}: {half}");
            }
        }
    }

    /// Each profile is named for the subshell it belongs to. A subshell contracts as Z
    /// grows, so its J(0) falls. The most it rises from one element to the next is 12%,
    /// where the 3d shell takes a 4s electron (Cr, Cu), and the most it falls is 39%,
    /// from He to Li. A 4f profile taken for a 5s one is out by a factor of eight.
    #[test]
    fn a_subshell_keeps_its_profile_from_element_to_element() {
        let data = load();
        let mut last: BTreeMap<&str, f64> = BTreeMap::new();
        for (z, profiles) in &data.compton {
            for ComptonProfile { subshell, j, .. } in profiles {
                if let Some(before) = last.insert(subshell, j.y[0]) {
                    let ratio = j.y[0] / before;
                    assert!((0.6..1.12).contains(&ratio), "Z={z} {subshell}: {ratio}");
                }
            }
        }
        // Lead's 4f and 5s, which hold 14 and 2 electrons.
        let lead = &data.compton[&82];
        let of = |name| lead.iter().find(|p| p.subshell == name).unwrap();
        assert_eq!(of("N7").num_electrons, 8.0);
        assert_eq!(of("O1").num_electrons, 2.0);
        assert!(of("O1").j.y[0] > 4.0 * of("N7").j.y[0]);
    }

    /// Hydrogen's profile is known in closed form, `8 / (3 pi (1 + pz^2)^3)`. Only three
    /// millionths of it are above a momentum of 10, where Biggs's gets less accurate.
    #[test]
    fn hydrogens_profile_is_the_exact_one() {
        let data = load();
        let [profile] = &data.compton[&1][..] else {
            panic!("hydrogen has one subshell");
        };
        assert_eq!((profile.subshell, profile.num_electrons), ("K", 1.0));
        let (pz, j) = (&profile.j.x, &profile.j.y);
        for (pz, j) in pz.iter().zip(j).take_while(|(pz, _)| **pz <= 10.0) {
            let exact = 8.0 / (3.0 * std::f64::consts::PI * (1.0 + pz * pz).powi(3));
            assert!((j / exact - 1.0).abs() < 0.02, "pz {pz}: {j}, not {exact}");
        }
    }

    /// Each subshell can be on momenta of its own.
    #[test]
    fn a_profile_is_on_the_momenta_before_it() {
        let text = "# a comment\nCOMPTON\npz 0 1\nZ 3 K 2 0.5 0.1\npz 0 1 2\nZ 3 L1 1 2 1 0.5\n";
        let mut data = PhotonData::default();
        parse_aux_into(&mut data, text).unwrap();
        let profile = |subshell, num_electrons, pz: &[f64], j: &[f64]| ComptonProfile {
            subshell,
            num_electrons,
            j: Tabulated1D::new(pz.to_vec(), j.to_vec()),
        };
        assert_eq!(
            data.compton[&3],
            [
                profile("K", 2.0, &[0.0, 1.0], &[0.5, 0.1]),
                profile("L1", 1.0, &[0.0, 1.0, 2.0], &[2.0, 1.0, 0.5]),
            ]
        );
        for wrong in ["Z 3 K 2 0.5", "Z 3 K 2 0.5 0.1 0.1", "Z 3 J1 2 0.5 0.1"] {
            let text = format!("COMPTON\npz 0 1\n{wrong}\n");
            assert!(parse_aux_into(&mut PhotonData::default(), &text).is_err());
        }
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

        // An ENDF evaluation has neither, so both are absent until added.
        assert!(photon.compton_profiles.is_empty());
        assert!(photon.bremsstrahlung.is_none());

        photon.add_photon_data(&data);

        assert_eq!(photon.compton_profiles, data.compton[&1]);
        // The K edge of the photoelectric cross section.
        assert_eq!(photon.binding_energy("K").unwrap(), 13.6);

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
