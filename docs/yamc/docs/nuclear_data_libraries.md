# Nuclear data libraries

!!! example "See it in use"
    Used in: [Does my own ENDF evaluation agree with the library?](examples/endf_to_transport.md).

Ten libraries are available by keyword. Point a setting at one and the files a
run needs are downloaded on first use, verified and cached: see
[Cross sections from a library keyword](nuclear_data.md#cross-sections-from-a-library-keyword).

<!-- doctest: skip -->
```python
yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"
```

| keyword | what it is | cite |
|---------|-------------------------------------------------------------------|---------|
| [``endf-b8.1``][cite-endf-b8.1] | ENDF/B-VIII.1. | [Nobre et al. 2026](#cite-endf-b8-1) |
| [``jeff-4.0``][cite-jeff-4.0] | JEFF-4.0. | [JEFF-4.0 data sets](#cite-jeff-4-0) |
| [``jendl-5.0``][cite-jendl-5.0] | JENDL-5. | [Iwamoto et al. 2023](#cite-jendl-5-0) |
| [``tendl-2025``][cite-tendl-2025] | TENDL-2025. The widest isotope coverage, but it has no hydrogen or helium: see [Hydrogen and helium in TENDL-2025](#hydrogen-and-helium-in-tendl-2025). | [Koning and Rochman 2012; Koning et al. 2019](#cite-tendl) |
| [``tendl-2017``][cite-tendl-2017] | TENDL-2017, for comparing a result against the older release. | [Koning and Rochman 2012; Koning et al. 2019](#cite-tendl) |
| [``fendl-3.2d``][cite-fendl-3.2d] | FENDL-3.2d, for fusion. | [Schnabel et al. 2024](#cite-fendl-3-2d) |
| [``ukdd-2012``][cite-ukdd-2012] | UKAEA decay_2012: 3,875 nuclides. Supplies only ``decay``. | [UKAEA (CC BY 4.0)](#cite-ukdd) |
| [``ukdd-2020``][cite-ukdd-2020] | UKAEA decay_2020, its update from newer evaluations (JEFF-3.3, JENDL/DDF-2015, ENDF/B-VIII.0 among them): 4,035 nuclides. Supplies only ``decay``. | [UKAEA (CC BY 4.0); Katakura and Minato 2016](#cite-ukdd) |
| [``ukfy-4.2``][cite-ukfy-4.2] | UKFY-4.2, neutron-induced fission yields evaluated by R.W. Mills (NNL): 223 parents, each at 37 incident energies from 1e-5 eV to 150 MeV. Supplies only ``fission_yields``. | [UKAEA (CC BY 4.0); evaluator R.W. Mills](#cite-ukfy-4-2) |
| [``irdff-ii``][cite-irdff-ii] | IRDFF-II, dosimetry reactions. Supplies only ``branching``. | [IRDFF-II](#cite-irdff-ii) |

A setting also takes a path to data of your own, or to a
[whole library in one folder](nuclear_data.md#a-whole-library-in-one-folder),
which [you can build](nuclear_data.md#building-a-library-yourself) from the
evaluated sources. What each setting does, and what happens when it is left
unset, is in [Nuclear data settings](nuclear_data.md#nuclear-data-settings).

--8<-- "cite-nuclear-data.md"

## Asking yamc what a library holds

``yamc.available_nuclear_data_libraries()`` answers from each library's
current release: a dict keyed by keyword, giving the nuclides with neutron
cross sections, which of them carry each kind of covariance, the thermal
scattering tables, the elements with photo-atomic data, the targets with
photonuclear data, which transmutation subsections it publishes and the
upstream files it was built from. It reads each release's manifest, so no data
is downloaded, and the manifests are cached after the first call.

<!-- doctest: skip -->
```python
libraries = yamc.available_nuclear_data_libraries()
libraries["endf-b8.1"]["photon"][:3]          # ['Ac', 'Ag', 'Al']
libraries["tendl-2025"]["photon"]             # []: no photo-atomic data
len(libraries["tendl-2025"]["photonuclear"])  # photonuclear targets
"Fe56" in libraries["jeff-4.0"]["neutron_covariances"]["cross_section"]
libraries["irdff-ii"]["isomeric_branching"]   # True
```

Every list is complete, so an empty one means the library has none of that.
A library that could not be looked up (no network and nothing cached) has
``None`` throughout and the reason under ``"error"``. The tables below are the
same information, summarised.

## What each library publishes

| library | neutron cross sections | photon cross sections | ``decay`` | ``reactions`` | ``fission_yields`` | ``branching`` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| [``endf-b8.1``][cite-endf-b8.1] | yes | yes | yes | yes | yes | yes |
| [``jeff-4.0``][cite-jeff-4.0] | yes | -- | yes | yes | yes | yes |
| [``jendl-5.0``][cite-jendl-5.0] | yes | yes | yes | yes | yes | yes |
| [``fendl-3.2d``][cite-fendl-3.2d] | yes | yes | -- | yes | -- | yes |
| [``tendl-2025``][cite-tendl-2025] | yes | -- | -- | yes | -- | yes |
| [``tendl-2017``][cite-tendl-2017] | yes | -- | -- | yes | -- | yes |
| [``ukdd-2012``][cite-ukdd-2012] | -- | -- | yes | -- | -- | -- |
| [``ukdd-2020``][cite-ukdd-2020] | -- | -- | yes | -- | -- | -- |
| [``ukfy-4.2``][cite-ukfy-4.2] | -- | -- | -- | -- | yes | -- |
| [``irdff-ii``][cite-irdff-ii] | -- | -- | -- | -- | -- | yes |

- **neutron cross sections**, set by ``neutron_cross_section_data``: data per
  nuclide. Neutron transport samples collisions from them, and transmutation
  folds them with the spectrum to get its reaction rates. ``endf-b8.1``,
  ``jeff-4.0`` and ``jendl-5.0`` also carry thermal scattering tables.
- **photon cross sections**, set by ``photon_cross_section_data``: photoatomic
  data per element. Photon transport samples collisions from them.
- **``decay``**, set by ``transmutation_decay_data``: half-lives, decay modes,
  decay energies and decay photon lines.
- **``reactions``**, set by ``transmutation_reactions``: which reaction on which
  nuclide makes which product, and its Q. It holds no cross sections: see
  [The two that both say reactions](nuclear_data.md#the-two-that-both-say-reactions).
- **``fission_yields``**, set by ``transmutation_fission_yields``: which fission
  products a fission makes, and how many.
- **``branching``**, set by ``transmutation_branch_ratios``: how a reaction's
  product splits between its ground and metastable states.

Each is set on its own, so a run can mix libraries. ``endf-b8.1``, ``jeff-4.0``
and ``jendl-5.0`` each supply a complete transmutation chain. Pointing a setting
at a library that does not publish that part fails immediately, with a message
listing what the library does provide.

[TENDL][cite-tendl] has no decay or fission-yield evaluations. Take those from
another library and ``reactions`` and ``branching`` from TENDL, whose parent
coverage is far wider. [FENDL-3.2d][cite-fendl-3.2d] publishes the same two
subsections; its ``branching`` is the reason to use it, since 54 of its
evaluations carry isomer production (MF=9 or MF=10), 15 of them with MF=40
covariances.

### UKAEA decay data and UKFY fission yields

``ukdd-2012``, ``ukdd-2020`` and ``ukfy-4.2`` are the decay and fission-yield
libraries UKAEA processes for FISPACT-II, from [UKAEA's FISPACT-II nuclear data
repository](https://git.oecd-nea.org/fispact/nuclear_data).

These are the ones FISPACT-II reads, so a calculation set up with them reads the
same data as a FISPACT-II calculation on the same TENDL release, which is what a
comparison with published FISPACT-II results needs: those in the IAEA CoNDERC
archives were run with TENDL-2017 and decay_2012.

<!-- doctest: skip -->
```python
yamc.neutron_cross_section_data = "tendl-2017"
yamc.transmutation_reactions = "tendl-2017"
yamc.transmutation_branch_ratios = "tendl-2017"
yamc.transmutation_decay_data = "ukdd-2012"
yamc.transmutation_fission_yields = "ukfy-4.2"
```

UKFY-4.2 is large for a yields table: its ``fission_yields`` subsection is
about 0.56 GB, against 2.9 MB for ENDF/B-VIII.1's, because every parent is
evaluated at 37 energies.

### Photon data is selected separately

The photon setting never falls back on the neutron one or on another library
(see [Neutron and photon cross sections](nuclear_data.md#neutron-and-photon-cross-sections)),
so a run that takes its neutron data from TENDL or JEFF names one of these three
in ``photon_cross_section_data``:

- [``endf-b8.1``][cite-endf-b8.1] and [``jendl-5.0``][cite-jendl-5.0] publish the photoatomic and atomic-relaxation
  pair a coupled run needs. JENDL-5's is EPICS2017 adopted by JAEA, so it is the
  same data ENDF/B-VIII.1 carries.
- [``fendl-3.2d``][cite-fendl-3.2d] publishes photoatomic cross sections with no atomic relaxation,
  so absorption emits no fluorescence or Auger electrons; the loader warns
  about missing relaxation where it matters.

[``jeff-4.0``][cite-jeff-4.0] and both [TENDL][cite-tendl] releases publish no
photoatomic data. The photonuclear data JEFF and TENDL evaluate is a different
quantity.

A single material can also be given an explicit per-element ``photon_data`` map on
[read_nuclear_data](materials.md#loading-nuclear-data), which takes precedence
over the global selection.

### TENDL photonuclear data

[TENDL-2025][cite-tendl-2025] and [TENDL-2017][cite-tendl-2017] publish the gamma
evaluations from ``TENDL-g.tgz``: per-nuclide photonuclear reactions, not the
per-element photoatomic interactions above. No transport uses them yet.

The folders are ``photonuclear/{Nuclide}.arrow/``. Each contains:

- ``photonuclear.arrow``: the MF=3 cross sections on their original energy grids,
  with Q values and ENDF interpolation, in eV and barns.
- ``photonuclear_sections.arrow``: every original ENDF section, including
  outgoing-particle distributions.
- ``version.json``: provenance identifying ``particle="photonuclear"`` and
  ``scope="evaluated"``.

``photonuclear/index.json`` lists the evaluations.

A local evaluation converts with ``convert_photonuclear``, and
``read_photonuclear_from_arrow`` reads it back, checking the Arrow cross sections
against the preserved MF=3 source; neither needs rustjoy:

<!-- doctest: skip -->
```python
folder = yamc.convert_photonuclear(
    input_path="g-Fe056.tendl", output_dir="out/photonuclear", library="tendl-2025"
)
summary = yamc.read_photonuclear_from_arrow(folder)
print(summary["name"], summary["mts"])
```

## How big each library is

Every count is from the library's release current on 2026-12-26. ``--`` means the
release does not publish the category, rather than publishing an empty one.

| library | neutron | photoatomic elements | photonuclear targets | reaction edges | branching channels | decay nuclides | fission yield parents | covariance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [``endf-b8.1``][cite-endf-b8.1] | 557 | 100 | -- | 12,373 | 924 | 3,820 | 31 | 48% |
| [``jeff-4.0``][cite-jeff-4.0] | 593 | -- | -- | 81,230 | 8,480 | 3,851 | 19 | 99% |
| [``jendl-5.0``][cite-jendl-5.0] | 795 | 100 | -- | 146,146 | 5,397 | 4,070 | 31 | 13% |
| [``fendl-3.2d``][cite-fendl-3.2d] | 192 | 61 | -- | 27,963 | 657 | -- | -- | 35% |
| [``tendl-2025``][cite-tendl-2025] | 2,848 | -- | 2,850 | 442,793 | 42,647 | -- | -- | 100% |
| [``tendl-2017``][cite-tendl-2017] | 2,801 | -- | 2,809 | 442,504 | 42,451 | -- | -- | 100% |
| [``ukdd-2012``][cite-ukdd-2012] | -- | -- | -- | -- | -- | 3,875 | -- | -- |
| [``ukdd-2020``][cite-ukdd-2020] | -- | -- | -- | -- | -- | 4,035 | -- | -- |
| [``ukfy-4.2``][cite-ukfy-4.2] | -- | -- | -- | -- | -- | -- | 223 | -- |
| [``irdff-ii``][cite-irdff-ii] | -- | -- | -- | -- | 18 | -- | -- | -- |

``neutron`` and ``photoatomic elements`` are evaluations, one per nuclide and one per element.
``reaction edges`` is how many ``(parent, reaction, product)`` triples the network
holds, which is what decides whether a product is reachable at all. Most of them
are the products of ``(n,X)`` (MT=5), its residuals and light particles, one
triple each. ``fission yield parents`` is how many fissioning nuclides have
yields. ``covariance`` is the share of neutron evaluations carrying
cross-section covariance.

The libraries with cross sections differ widely in size. TENDL carries five times the
evaluations of ENDF/B-VIII.1 and over thirty times the reaction edges, and has none
of the decay data. That is why a TENDL ``reactions`` network with
ENDF/B-VIII.1 ``decay`` and ``fission_yields`` beside it is the usual arrangement.

### Covariance is presence, not coverage

The percentage counts evaluations that carry cross-section covariance, which is
not the same as covariance landing where a given run needs it. Depth varies as
much as presence: [JENDL-5][cite-jendl-5.0] carries covariance for 13% of its evaluations, and its
Fe56 covers 56 channels against [ENDF/B-VIII.1][cite-endf-b8.1]'s 7.

Six covariance families reach the converted data. All but MF=35 are used by an
uncertainty run:

| covariance | file | how it is used |
| --- | --- | --- |
| cross sections (MF=33) | ``covariance.arrow`` | drawn by the ``cross_sections`` source |
| resonance parameters (MF=32) | ``resonance_parameters.arrow`` | each sample draws the parameters and rebuilds the resonance range; a nuclide without this file has first-order rows in ``covariance.arrow`` instead, folded like MF=33 |
| radionuclide production (MF=40) | ``branching_covariance.arrow`` | drawn by the ``isomer_branching`` source |
| fission multiplicity (MF=31) | ``nubar_covariance.arrow`` | transport replica weights: each replica's fission neutrons carry its ``ν̄'/ν̄``, from total ν̄'s blocks, or the prompt and delayed ones where total ν̄ has none |
| angular distributions (MF=34) | ``angular_covariance.arrow`` | transport replica weights, for elastic scattering in the centre of mass; other reactions and lab-frame blocks are reported, not sampled |
| fission spectrum (MF=35) | ``spectrum_covariance.arrow`` | reported by ``Model.data_uncertainty_coverage()``, not sampled |

For MF=34, replica ``k`` moves each Legendre coefficient ``a_l`` of the elastic
distribution, and a collision whose cosine ``c`` the nominal table drew carries
``p'_k(c)/p(c)``, with ``p'_k(c) = p(c) + Σ_l (2l+1)/2 Δa_l P_l(c)``.

An evaluation often keeps its resolved-resonance uncertainty in MF=32 and leaves
MF=33 at zero over that range. Data with neither has no capture, elastic or
fission uncertainty there, and the report counts that rate as uncovered in
``rate_fraction_covered``. ENDF/B-VIII.1, FENDL-3.2d and TENDL state no
correlation in MF=40 between a product's states, or with the reaction's MF=33,
so the split's uncertainty is only partly stated.

The decay data carries the sigmas its evaluation states, each drawn by its own
source: ``half_life``, ``decay_energy``, ``decay_branching``, ``fission_yield``
and ``decay_photon_lines``. A decay energy's sigma is the quadrature sum of those
on its beta, gamma and alpha components, since the evaluation states no
correlation between them. [What it does not cover](materials.md#what-it-does-not-cover)
lists what an uncertainty run holds at nominal.

### Energy range

Every library reaches past 20 MeV for at least some evaluations, and only
[TENDL-2025][cite-tendl-2025] takes every evaluation to the same ceiling. Counting evaluations by
the ceiling they were converted to:

| library | ceiling |
| --- | --- |
| [``endf-b8.1``][cite-endf-b8.1] | 452 at 20 MeV, 34 at 150, 34 at 200, 28 at 30, rest at 28 to 65 |
| [``jeff-4.0``][cite-jeff-4.0] | 491 at 200 MeV, 65 at 20, 16 at 150, 10 at 30, rest at 60 to 90 |
| [``jendl-5.0``][cite-jendl-5.0] | 579 at 200 MeV, 216 at 20 |
| [``fendl-3.2d``][cite-fendl-3.2d] | 109 at 200 MeV, 72 at 150, 11 at 60 to 65, none at 20 |
| [``tendl-2025``][cite-tendl-2025] | 200 MeV throughout |
| [``tendl-2017``][cite-tendl-2017] | 2,780 at 200 MeV, 14 at 20, 4 at 150, 2 at 30, 1 at 60 |

ENDF/B-VIII.1 is the only one that is mostly a 20 MeV library, and even its Fe56
and W186 reach 150 MeV. For a high-energy source, check the ceiling of the
nuclides that carry the reaction rather than the library's headline figure.

Transport and transmutation treat the ceiling differently. In transport, a
particle above a nuclide's ceiling finds no cross section, which reads as a rate
too low rather than as an error. In transmutation, a group spectrum whose flux
reaches past an evaluation's last energy point is refused before the fold, naming
the nuclide and the energy its evaluation stops at. Groups above the ceiling that
carry no flux are accepted, so a padded spectrum is safe.

### What a library can quietly lack

A library can lack three things that neither the tables above nor its cross
sections reveal. They matter for decay heat and shutdown dose rather than for
transport.

**Measured decay energies.** A nuclide whose decay scheme nobody has evaluated
still gets a decay file, with a third of each beta or electron-capture branch's
Q booked to the light particles and a third to the photons. For an
electron-capture emitter that is meaningless, since the neutrino carries almost
all of Q: [ENDF/B-VIII.1][cite-endf-b8.1] books Sn111 at 1.63 MeV per decay
against the 0.69 MeV [JENDL-5][cite-jendl-5.0] evaluates from its decay scheme.
The counts are 1,144 records for `endf-b8.1`, 1,529 for `jeff-4.0`, 377 for
`jendl-5.0`, 1,286 for `ukdd-2012` and 1,303 for `ukdd-2020`. They are exotic
nuclides, but early decay heat is carried by exactly the short-lived products
that tend to be unevaluated. Every one is named in the decay subsection's
`provenance.json`.

**The isomer a reaction makes.** A reaction that can leave its product in a
metastable state has to say so, one entry per final state. One that lists the
ground state alone puts the isomer outside the network altogether, so no code
can make it. `Os190 (n,n')` to Os190m at 1706 keV and `Ir191 (n,2n)` to Ir190m2
at 377 keV are both carried by `jeff-4.0` and `tendl-2025` and both absent from
`tendl-2017`, which is why an osmium foil's heat five minutes after a 14 MeV
irradiation comes out at a third of the measured value on that library. Nothing
about such a channel looks wrong from outside: it is present, its cross section
is reasonable, and only the state list is short.

**Decay data for a fission product.** A library's fission yields can name a
state its own decay data does not have. [ENDF/B-VIII.1][cite-endf-b8.1] names
180 products its decay data does not record. Se85_m1, Br86_m1, As84_m1 and
Xe143_m1 carry nearly all of their yield. They are reported and kept out of the
inventory, and the fission decay heat at short cooling times is low by their
share: 0.2% to 0.7% of the yield for the common fissile nuclides, 2.8% for
Th229.

### Capture photons counted twice in ENDF/B-VIII.1

For 17 nuclides, [ENDF/B-VIII.1][cite-endf-b8.1]'s evaluations give the photons
of radiative capture twice: once on capture (MF=12 MT=102) and again on
nonelastic (MF=12 MT=3). The nonelastic yield stays at 2.8 to 5.5 photons from
the lowest energy upwards, where nonelastic is capture and nothing else. The
nuclides are Hf174, Hf176, Hf178, Hf179, Hf180, Hf181, Hf182, Yb168, Yb170,
Yb171, Yb172, Yb173, Yb174, Yb176, In113, Se78 and Kr84: all of natural
ytterbium, all of natural hafnium but Hf177, 4% of indium, 24% of selenium and
57% of krypton. This is in the evaluations as published (the Hf178 file, from
JAEA, gives 4.58 photons per nonelastic reaction at 1e-5 eV beside 4.60 per
capture), and the conversion reproduces it faithfully.

So in `endf-b8.1` a capture in one of these nuclides emits about twice its Q
value in photons, and the neutron `heating` number, which processing makes by
subtracting the photon energy, is negative by about one Q value (-5.9 MeV per
capture for Hf178, whose Q is 6.1 MeV). Their sum is right, so total heating in
a large body comes out correct. Everything that depends on the photons on their
own is too high: the photon flux, prompt-gamma dose, photon heating outside the
capturing material, and neutron-only heating. The same nuclides in
[`jendl-5.0`][cite-jendl-5.0], [`fendl-3.2d`][cite-fendl-3.2d] and
[`tendl-2017`][cite-tendl-2017] carry their capture photons once.

The data is published as evaluated and not patched, and yamc does not warn:
the check in the next section looks for capture photons that fall short, not
for an excess. For a photon or heating result in hafnium, ytterbium, or a material rich in
In113, Se78 or Kr84, take those nuclides from another library.

### Capture photons short of the capture energy release

A radiative capture (MT 102) releases its Q value plus the neutron's
centre-of-mass energy, ``E A / (A + 1)``, and all of it leaves as photons,
less a recoil of a few keV. A coupled run emits the photons that capture's
photon products carry, and the ``heating-local`` score deposits them (see
[Heating](method.md#heating)). Where the products carry less than the capture
releases, both are short by the difference.

`yamc-nuclide`'s `capture_photon_scan` example sets the two side by side,
nuclide by nuclide, at 294 K:

```bash
cargo run -p yamc-nuclide --features download-tls --release \
    --example capture_photon_scan -- endf-b8.1 Kr86 Ca42 Fe56
```

The comparison runs from the lowest energy up to the first inelastic
threshold (MT 4, or the first of MT 51 to 91), since above it photons lumped
on nonelastic could be inelastic scattering's. Below it, photon production
lumped on total, nonelastic or disappearance (MT 1, 3 or 101) is counted as
capture's where the products alone fall short, which bounds the shortfall from
below.

Over every nuclide with capture and a positive capture Q value, these fall more
than 10% short somewhere below inelastic (the size at thermal for those short
there, else the largest):

| Library | Compared | More than 10% short |
|---|---|---|
| ``endf-b8.1`` | 540 | no capture photons: Ce140, Ce142, N15, O17, O18, Sr88; short at thermal: Kr86 (-61%), Pb204 (-56%), Ca42 (-51%), Ca44 (-48%), Ca48 (-39%), Ca40 (-34%), Ca43 (-34%), Si32 (-31%), Ca46 (-30%), Re187 (-23%), Re185 (-19%), Si31 (-15%), Ni63 (-12%), Cr52 (-12%), Fe54 (-11%); short over part of the range: Al27 (-99%), Ta180 (-91%), Xe123 (-91%), Mo97 (-50%), N14 (-19%), S35 (-15%), Cl37 (-13%), Cl36 (-12%), Cr54 (-11%) |
| ``fendl-3.2d`` | 190 | no capture photons: Ar36, Ar38, Ar40, Ba130, Ba132, Ba134, Ba135, Ba136, Ba137, Ba138, Cd108, Cd110, Cd112, Cd113, Cd114, Cd116, Ce140, Ce142, Ga69, Ga71, N15, Rh103, Sb121, Sb123; short at thermal: Ge73 (-62%), Pb204 (-56%), Ge72 (-51%), Pb206 (-50%), Bi209 (-48%), Sc45 (-48%), O17 (-48%), Ge70 (-47%), Ge76 (-45%), Ge74 (-45%), Pt190 (-43%), S32 (-37%), Pb207 (-37%), S33 (-35%), Lu176 (-33%), Ca46 (-24%), Pb208 (-20%), Cr52 (-12%), Fe54 (-11%); short over part of the range: Mo96 (-63%), Mo94 (-62%), O16 (-59%), Br81 (-57%), Mo100 (-43%), Re185 (-39%), Mo98 (-39%), Lu175 (-38%), Re187 (-36%), Ni61 (-31%), Mo97 (-26%), Hf180 (-25%), Hf176 (-19%), Pt198 (-18%), Hf178 (-16%), Cl37 (-13%), Pt196 (-12%), Hf179 (-12%), Cr54 (-11%) |
| ``jeff-4.0`` | 589 | no capture photons: C13, He3, O18; short at thermal: U233 (-14%), Pd108 (-12%), Cr52 (-12%), Fe54 (-11%); short over part of the range: O16 (-59%), Fe58 (-52%), Hf180 (-50%), Hf174 (-24%), N14 (-19%), Hf178 (-18%), Si28 (-17%), Cl37 (-13%), Cr54 (-11%) |
| ``jendl-5.0`` | 731 | no capture photons: Ar40, Ra223, Ra224, Ra225, Ra226, Sc45; short at thermal: Si30 (-34%), Ca46 (-24%), Zr89 (-12%); short over part of the range: H2 (-100%), Ce142 (-80%), Se80 (-74%), Kr84 (-71%), Xe135 (-69%), Se82 (-67%), Kr82 (-63%), Mo96 (-63%), Mo94 (-62%), Xe130 (-62%), Se76 (-59%), Br81 (-57%), Xe136 (-53%), Hf181 (-48%), Xe132 (-47%), Kr78 (-47%), Xe128 (-45%), Mo100 (-43%), Ga71 (-41%), Rb85 (-40%), Cd116 (-40%), Mo98 (-39%), Hf182 (-38%), Er170 (-37%), Sb123 (-37%), Se74 (-37%), Cd112 (-36%), Yb174 (-34%), Xe126 (-28%), Sb125 (-28%), Se78 (-27%), Cd114 (-27%), Kr83 (-26%), Y91 (-26%), Cd108 (-26%), Mo97 (-26%), Kr80 (-25%), Hf180 (-25%), Cd110 (-23%), Cd106 (-22%), Ru102 (-22%), Kr86 (-21%), Ga69 (-20%), Ru98 (-20%), Ru96 (-20%), Hf176 (-19%), Yb176 (-19%), Ce141 (-18%), Y89 (-18%), Ru106 (-18%), Ru100 (-16%), Hf178 (-16%), Rb86 (-16%), Yb172 (-16%), Y90 (-15%), Ru104 (-15%), Er167 (-14%), Yb173 (-14%), Yb171 (-13%), Hf179 (-12%), I135 (-11%), Rb87 (-10%), Se77 (-10%), Sb121 (-10%) |
| ``tendl-2017`` | 2799 | no capture photons: C13, Cf247, Cf249, Es253, Es254, Es254_m1, He3, N15, O17, U235_m1; short over part of the range: O16 (-59%), N14 (-19%), B11 (-16%) |
| ``tendl-2025`` | 2847 | no capture photons: Es253, Es254, Es254_m1, O22, Rh105_m1, U235, U235_m1; short at thermal: Pr142_m1 (-13%), Pd108 (-12%); short over part of the range: Li7 (-11%) |

JENDL-5's H1 warns too, and is left out above: there the fault is in yamc's
conversion, not the evaluation. The capture photon table in its current release
carries zero probability from 0.0253 eV up, so ``heating-local`` misses the
2.22 MeV photon of a hydrogen capture, while transport still emits it. Until
``jendl-5.0`` is republished, take H1 from another library for
``heating-local`` in a hydrogenous material.

The shortfalls in the table are in the evaluations as published. ENDF/B-VIII.1's Kr86 gives 2.14 MeV
of photons per capture at thermal, where a capture releases 5.52 MeV, and the
calcium isotopes, Pb204 and the rhenium isotopes are short at every energy below
inelastic. Its Al27 carries the full 7.7 MeV up to 10 keV and then almost
none, climbing back by 100 keV, across the capture resonance at 35 keV; its
Ta180 and Xe123 are short below thermal only.

Some products carry more than the capture releases: the 17 nuclides of the
previous section, which carry it twice, and ENDF/B-VIII.1's U241, 8% over. Only
a shortfall is warned about.

The data is used as published. When a run loads a nuclide for transport whose
products fall more than 10% short below inelastic, it warns once, naming the
nuclide, library, energy and both energies per capture. Smaller gaps are not
warned about: ENDF/B-VIII.1's Fe56, Fe57, Fe58, Mn55 and Cr53 fall 4% to 7%
short somewhere below inelastic, so a steel's capture photons in a coupled run
are a few percent low. Where capture photons matter (prompt-gamma dose,
photon heating, or ``heating-local``) in one of the nuclides above, take it from
a library that carries them.

### Fission photons short of the fission energy release

A fission's photons come from its photon products, which hold the prompt
photons only. A coupled run and the ``heating-local`` score add the delayed
ones by scaling the products by ``(P + D) / P``, the prompt and delayed photon
energies per fission from the evaluation's own fission energy release
(MF=1/MT=458; see [Heating](method.md#heating)). That gives the release's
``P + D`` only where the products carry ``P``. Where they carry less, or
none over part of the energy range, coupled runs and ``heating-local`` are
short by the difference, scaled the same way: up to 15 MeV per fission.

`yamc-nuclide`'s `fission_photon_scan` example compares the two, nuclide by
nuclide, at incident energies up to 20 MeV:

```bash
cargo run -p yamc-nuclide --features download-tls --release \
    --example fission_photon_scan -- endf-b8.1 Th232 Np237 U235
```

Over every fissionable nuclide with a fission energy release, these fall more
than 10% short of it somewhere, counting photon production lumped on
nonelastic (MT 3) as fission's where there is any:

| Library | Compared | More than 10% short |
|---|---|---|
| ``endf-b8.1`` | 79 | none at any energy: Am242, Am242m1, Am244, Am244m1, Pu238; short over part of the range: Am241 (-22%), Np237 (-100%), Pa231 (-100%), Pa233 (-100%), Th232 (-100%), U236 (-16%) |
| ``fendl-3.2d`` | 4 | none at any energy: U234; short over part of the range: Th232 (-100%) |
| ``jeff-4.0`` | 46 | none at any energy: Ac225, Ac226, Ac227, Bk248, Es252, Np238, Np239, Pu237, Pu243, Pu244, Pu246, Th227, Th228, Th229, Th230, Th233, Th234, U239, U240, U241; short over part of the range: Am241 (-22%), Np237 (-100%), Th232 (-100%), U233 (-29%) |
| ``jendl-5.0`` | 31 | short over part of the range: U238 (-11%) |
| ``tendl-2017`` | 235 | all but Pu239, U233 and U235 (232), most with no fission photon data at all; Th232 and U238 (-16%) over part of the range |
| ``tendl-2025`` | 240 | all 240: no evaluation gives fission photon data |

The shortfalls are in the evaluations as published: ENDF/B-VIII.1's
MF=12/MT=18 gives Np237 7.17 photons per fission up to 549.23 keV and none
above, and its nonelastic photon production above that energy is a tenth of
what fission alone would need; Th232's MF=6/MT=18 photon yield is zero up to
a few MeV.

Other evaluations move fission's photons into the nonelastic photon
production above some energy: ENDF/B-VIII.1's Pu240 above 1.09 MeV (its
MF=12/MT=18 yield stops there and MF=13/MT=3 starts, at 16.7 barns), Pu241
above 0.1 MeV and Am243 above 0.3 MeV, and FENDL-3.2d's U235 above
1.09 MeV. Those photons are emitted, but the delayed-photon scaling, which
acts on fission channels, does not reach them, so about half the photon
energy per fission is missing there. Lumping is not warned about, since the
lumped photons cannot be told from the nonelastic ones.

Some products carry more than the release states. JEFF-4.0's releases for
U235, U238 and Pu239 give a prompt photon energy that does not rise with the
incident energy, while their products do (U238 48% above it at 14 MeV), and
ENDF/B-VIII.1's U240 and Pu240 carry 11% and 13% more at low energies. The
release is the cruder of the two there, so these are not warned about.

TENDL-2017 and TENDL-2025 give most actinides no fission photon data at all
(no MF=6, 12, 13 or 15 on MT 18; TENDL-2025's U235, U238 and Pu239 included),
and a generic 6.18 MeV of prompt photons per fission in their releases.

The data is used as published. When a run loads a nuclide whose products fall
more than 10% short, it warns once, naming the nuclide, library, energy and
size. For U235, U238 and Pu239, the products agree with the release within 1%
in ENDF/B-VIII.1, and within 11% in JENDL-5.0 (U238 at 20 MeV). Where photons
from fission matter, take the other nuclides from a library that carries
them.

### Hydrogen and helium in TENDL-2025

[TENDL-2025][cite-tendl-2025] has no hydrogen or helium. Its neutron archive, ``TENDL-n.tgz``,
holds 2850 evaluations and none of them is H1, H2, H3, He3 or He4, so a
material containing either element (water, polyethylene, a hydride, a helium
coolant) cannot be modelled on ``tendl-2025`` alone. This is a gap in the library
as published. Take those nuclides from another library, as for lithium below;
``tendl-2017`` carries all five.

### Light nuclides in TENDL-2025

TENDL-2025's Li6 and Li7 have no triton channel below 30 MeV: no (n,t), no
tritium production (MT 205) and no breakup levels that name a triton, so
lithium taken from it breeds no tritium. The activated-sphere example breeds
no tritium in a year on ``tendl-2025``, against about 11 g on the others. A
run that loads either nuclide from ``tendl-2025`` warns once. For a breeder,
blanket or lithium-bearing shield, take lithium from another library with
``set_neutron_cross_section_data_entry("Li6", "endf-b8.1")``, and the same for
Li7.

Its light nuclides also disagree with themselves. Each of these files gives a
non-elastic cross section (MT 3) larger than the reactions listed under it add
up to. Processing builds the total from the listed reactions, as NJOY does,
because a reaction the file does not list has no products to transport, so the
total a run uses is below the file's own total (MT 1). At 14.06 MeV:

| Nuclide | File's total (b) | Total used (b) | Median of the other five libraries (b) |
|---|---|---|---|
| Li6 | 1.080 | 0.837 | 1.446 |
| Li7 | 1.359 | 1.124 | 1.439 |
| Be9 | 1.912 | 1.796 | 1.524 |
| B11 | 1.587 | 1.522 | 1.415 |
| C12 | 1.733 | 1.512 | 1.316 |
| N14 | 1.557 | 1.524 | 1.570 |
| O16 | 1.441 | 1.391 | 1.590 |
| O17 | 1.965 | 1.788 | 1.681 |
| F19 | 2.094 | 1.870 | 1.746 |

Neither column agrees with the other libraries, so the missing part is not a
correction that would bring TENDL-2025 back in line: C12's file total is 32%
above theirs and the total used is 15% above. B10's file gives 216,000 b for
both MT 1 and MT 3 at 14 MeV, which is a fault in the file; built from its
reactions, the total is 1.65 b, 11% above the median of the other four
libraries that carry B10. Be9 differs below 14 MeV too, with an elastic cross
section 38% above ENDF/B-VIII.1's at 5 MeV, and a 10 cm beryllium sphere
around a 14.06 MeV source leaks 1.47 neutrons per source neutron on
``tendl-2025`` against 1.60 to 1.61 on the other five.

Over the whole archive, 152 of the 2850 evaluations give an MT 3 that differs
from their listed reactions by more than 1% of the total at 14.06 MeV: 22
light nuclides from Li to Ne, 126 neutron-deficient isotopes from Au to Th (by
up to 46%), and four others by under 3%. Every stable nuclide heavier than
neon agrees within 1%. For a model where light nuclides carry the physics (a
breeder, a beryllium multiplier, a ceramic or a coolant), take them from
another library and keep ``tendl-2025`` for the rest.

### Temperatures and size

Every library with neutron cross sections is converted at the same six
temperatures, 250, 293.6, 600, 900, 1200 and 2500 K, so a library swap never
changes which temperature is available.

Size is per nuclide rather than per library, because only the nuclides in the
model are fetched. Without covariance, which only an uncertainty run reads, Fe56
is 55 MB on ``endf-b8.1`` and 18 MB on ``tendl-2025``; U235 is 168 MB and 44 MB.
Of ENDF/B-VIII.1's Fe56, 15 MB is the ``distributions`` section, which transport
needs and an activation run does not.
