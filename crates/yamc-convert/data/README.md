# Auxiliary photon data

None of this is ENDF. The photoatomic sublibrary carries no Compton profiles,
no bremsstrahlung cross sections and no density effect correction, so a
transport code that needs them takes them from separate tabulations. Each file
here is one tabulation, named for what it holds.

| file | contents | primary source |
| --- | --- | --- |
| `compton_profiles.txt` | Compton profiles J(pz) per subshell, subshell occupancies | Biggs, Mendelsohn and Mann, *At. Data Nucl. Data Tables* **16** (1975) 201 |
| `density_effect_sternheimer1982.txt` | Mean excitation energy I, subshell occupancies, ionization energies (eV) | NIST ESTAR mean excitation energies; Sternheimer, Seltzer and Berger (1982) |
| `bremsstrahlung_seltzer_berger1986.txt` | Scaled bremsstrahlung differential cross sections, 57 electron energies by 30 reduced photon energies, per element | Seltzer and Berger, *At. Data Nucl. Data Tables* **35** (1986) 345 |

Z = 1 to 100 throughout.

## How they got here

Each file opens with a header naming its own source, so it does not need this
README to explain itself.

### Compton profiles: fetched

The file has a line for each subshell, on the momenta of the last `pz` line before
it, so that each subshell can have its own. Biggs has the same 31 for all of them.
`tools/fetch_photon_data.py` downloads the DABAX file `ComptonProfiles.dat` from
a tagged xraylib release, verifies it against a pinned SHA-256, and names each
profile's subshell as ENDF does:

```sh
python tools/fetch_photon_data.py            # download, verify, write
python tools/fetch_photon_data.py --check    # compare, write nothing
```

The file carries the total profile Biggs prints for each element, and the script
checks that the subshells, weighted by their occupancies, sum to it at every
momentum. That finds one misprint in the DABAX file, a missing exponent in the
2p1/2 profile of europium, which the script corrects.

The binding energies are not in this file. The converter takes them by subshell
from the evaluation's atomic relaxation data (EADL), or from its photoelectric
edges where a library has none, so an electron is bound the same whether Compton
scattering or photoabsorption removes it. Biggs and EADL disagree on the ground
state of cerium and iridium: the 5d electron and the 6s pair that only Biggs has
take the energy of EADL's least bound electron.

Up to Z = 35 Biggs gives one profile for the two subshells of a spin-orbit pair, 2p
say. Both get it here, with their share of the electrons of a full pair, which is
also how EADL divides them.

The profiles come with no uncertainties.

#### Switching to other profiles

Nothing in the code depends on whose profiles these are, so others need no change
to it:

1. `python tools/write_compton_profiles.py <folder> --source "<what to cite>"`
   writes `compton_profiles.txt` from a folder of relativistic profiles, one JSON
   file for each element. It says how many momenta it kept and what that does to
   the distribution of the electrons.
2. `cargo test -p endf -p yamc-convert` checks the file: that every electron is
   there and in the right subshell, and that hydrogen's profile is the exact one.
3. Name the new tables in the table above, in this section and in
   `docs/yamc/docs/method.md`.
4. Convert and publish the photon data, then fetch the test fixtures again and
   regenerate the stored results of the photon tests.

`tools/fetch_photon_data.py` can then go, and with it `continue_profile` in
`crates/yamc-element/src/photon_arrow.rs`, which carries Biggs's profiles on past
the 100 atomic units where his tables end.

### Density effect: vendored, no primary path

Still built from `density_effect.h5` by `tools/convert_photon_data.py`. NIST
ESTAR publishes mean excitation energies through a web form rather than as a
download, and G4EMLOW's `estar/` directory holds stopping powers with the
density-effect parameter delta against energy, which is a different quantity
from what this file carries. If a machine-readable ICRU-37 or Sternheimer
tabulation turns up, this is the one function that would change.

### Bremsstrahlung: Seltzer's own tabulation, vendored

The file is S. M. Seltzer's BREMSPEC-2 tabulation, National Bureau of Standards,
5 September 1984, the machine-readable form of the tables published in Seltzer
and Berger, *At. Data Nucl. Data Tables* **35** (1986) 345. Its header says so.
It was already whitespace-separated text and is carried unchanged. As a work of
the US federal government it carries no US copyright. Cite Seltzer and Berger
(1986) for it.

The Geant4 G4EMLOW data set also ships Seltzer-Berger data, under `brem_SB/`,
and it is not used here, for two reasons. First, its terms say the data are not
for commercial use and must be used within Geant4. Second, it is not a
different calculation: the tables are identical, digit for digit, to the
PENELOPE 2008 set that NIST supplied, which agrees with this file to its
printed precision everywhere except the last three reduced photon energies at
the tip (k/T of 0.99995 and above) and adds two points at k/T = 0.025 and 0.075.

A newer calculation exists: Poškus's partial-wave BremsLib (CC BY 4.0), which
computes directly the 2 to 30 MeV band that Seltzer and Berger interpolate.
Adopting it would be a physics change and has not been done.

## Why plain text

HDF5 would put a C library in the dependencies of a crate that deliberately has
none, and these are read at runtime, so compressing them would put a
decompressor there instead. The conversion from HDF5 was checked value by value
against the originals, bit-identical.

## Reading them

`endf::PhotonData::from_files` takes one path per file and
`IncidentPhoton::add_photon_data` attaches the result by atomic number. They are
not embedded in the crate: together they are about 2.4 MB, which does not belong
in every binary that links it, and a consumer reading nuclear data is opening
files anyway.

The bremsstrahlung cross sections are tabulated on 57 electron energies and
resampled onto 200 with a not-a-knot cubic spline. Another end condition would
bend every element's cross sections near the ends of the grid, so
`crates/endf/src/spline.rs` is tested on a cubic, which only this condition
reproduces exactly, and against SciPy's `CubicSpline`.
