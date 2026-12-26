# Nuclear data libraries

!!! example "See it in use"
    Used in: [Does my own ENDF evaluation agree with the library?](examples/endf_to_transport.md).

Six libraries are available by keyword. Point a setting at one and the sections it
needs are downloaded on first use from the library's current published release,
verified against that release's manifest, and cached on disk under
``yamc.cache_dir()``. Releases, the cache layout and offline use are described
in [Nuclear data](nuclear_data.md#cross-sections-from-a-library-keyword).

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
| [``tendl-2025``][cite-tendl-2025] | TENDL-2025. The widest isotope coverage of the six, but it has no hydrogen or helium: see [Hydrogen and helium in TENDL-2025](#hydrogen-and-helium-in-tendl-2025). | [Koning and Rochman 2012; Koning et al. 2019](#cite-tendl) |
| [``tendl-2017``][cite-tendl-2017] | TENDL-2017, for comparing a result against the older release. | [Koning and Rochman 2012; Koning et al. 2019](#cite-tendl) |
| [``fendl-3.2d``][cite-fendl-3.2d] | FENDL-3.2d. Cross sections, plus ``reactions`` and ``branching`` subsections. | [Schnabel et al. 2024](#cite-fendl-3-2d) |

The evaluators who made these libraries ask to be cited wherever their data is
used: see [Cite the nuclear data you use](#cite-the-nuclear-data-you-use).

Four more keywords each supply one transmutation subsection and no cross
sections: [``irdff-ii``][cite-irdff-ii] (isomeric branching),
[``ukdd-2012``][cite-ukdd-2012] and [``ukdd-2020``][cite-ukdd-2020] (decay data)
and [``ukfy-4.2``][cite-ukfy-4.2] (fission yields). See
[UKAEA decay data and UKFY fission yields](#ukaea-decay-data-and-ukfy-fission-yields).

Every setting also takes a path instead of a keyword, including a folder that
holds a whole library laid out as a release, which serves every setting at once
(see [A whole library in one folder](nuclear_data.md#a-whole-library-in-one-folder)),
and ``neutron_cross_section_data`` and ``photon_cross_section_data``
additionally take a directory or a dict, keyed by nuclide and by element
respectively; the four
``transmutation_*`` parts take one value each, since a network is assembled per
subsection rather than per nuclide. Which setting does what, and what each does
when left alone, is in [Nuclear data settings](nuclear_data.md#nuclear-data-settings).
Each library can also be built locally from its evaluated sources with
``yamc.generate_library``, into such a folder (see
[Building a library yourself](nuclear_data.md#building-a-library-yourself)).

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

Hover a column heading for what it holds; the list under the table says the same.

!!! note "Cross sections or reactions?"
    There is one set of neutron cross sections, and it is the first column:
    transport samples collisions from it, and transmutation folds the same cross
    sections with the spectrum to get its reaction rates. The ``reactions``
    subsection is not a second set: it holds no cross sections, only the network
    of which reaction on which nuclide makes which product. The cross sections
    decide **how fast** each reaction runs and the network decides **which**
    reactions and products exist, so an activation run needs both, and the two
    can come from different libraries. More in
    [The two that both say reactions](nuclear_data.md#the-two-that-both-say-reactions).

| library | <abbr title="neutron_cross_section_data: the cross sections neutron transport samples collisions from. Also folded with the spectrum into transmutation reaction rates, so they decide how fast each reaction runs.">neutron cross sections</abbr> | <abbr title="photon_cross_section_data: the photoatomic cross sections photon transport samples collisions from.">photon cross sections</abbr> | <abbr title="transmutation_decay_data: half-lives, decay modes, decay energies and decay photon lines. Decides how the inventory decays and the photon source of a shutdown dose run.">``decay``</abbr> | <abbr title="transmutation_reactions: the network of which reaction on which nuclide makes which activation product, with its Q. Holds no cross sections. Decides which products can be made at all.">``reactions``</abbr> | <abbr title="transmutation_fission_yields: which fission products a fission makes, and how many. Only read when something fissions.">``fission_yields``</abbr> | <abbr title="transmutation_branch_ratios: how a reaction's product splits between ground and metastable states, against incident energy.">``branching``</abbr> |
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
  nuclide. Neutron transport samples collisions from them, and they also give
  transmutation its reaction rates.
- **photon cross sections**, set by ``photon_cross_section_data``: photoatomic
  data per element. Photon transport samples collisions from them.
- **``decay``**, set by ``transmutation_decay_data``: half-lives, decay modes,
  decay energies and decay photon lines.
- **``reactions``**, set by ``transmutation_reactions``: which reaction on which
  nuclide makes which product, and its Q. It decides which activation products
  can be made at all, and holds no cross sections.
- **``fission_yields``**, set by ``transmutation_fission_yields``: which fission
  products a fission makes, and how many.
- **``branching``**, set by ``transmutation_branch_ratios``: how a reaction's
  product splits between its ground and metastable states.

``yamc.neutron_cross_section_data`` selects a library's neutron data and
``yamc.photon_cross_section_data`` its photoatomic data, independently.
``tendl-2025`` and ``tendl-2017`` also publish [photonuclear data](#tendl-photonuclear-data), which photon
transport does not use, so their photon column is empty.
The neutron setting is not transport-only: ``Material.transmute()`` and
``Model.simulate_transmutation()`` fold the same cross sections against the
spectrum to get their reaction rates, so an activation run needs it as much as a
transport run does. The four remaining columns are the transmutation subsections,
each set independently through its own ``yamc.transmutation_*`` setting. A library
with no subsections still works for transport, it just cannot supply a chain.

[TENDL][cite-tendl] has neutron and photonuclear evaluations, but no decay or fission-yield evaluations. Take
those from a library that has them and source ``reactions`` and ``branching`` from
TENDL, whose parent coverage is far wider. [FENDL-3.2d][cite-fendl-3.2d] publishes the same two
subsections, built against [ENDF/B-VIII.1][cite-endf-b8.1] decay data; its ``branching`` is the
reason to use it, since 54 of its evaluations carry isomer production (MF=9 or
MF=10), 15 of them with MF=40 covariances. Pointing a
transmutation part at a library that does not provide it fails immediately with a
message listing the subsections that library does provide.

``endf-b8.1``, ``jeff-4.0`` and ``jendl-5.0`` each supply a complete,
single-library transmutation chain.

### UKAEA decay data and UKFY fission yields

Three keywords supply one transmutation subsection each, and no cross sections:
the decay and fission-yield libraries UKAEA processes for FISPACT-II, from
[UKAEA's FISPACT-II nuclear data repository](https://git.oecd-nea.org/fispact/nuclear_data).

| keyword | what it is | subsection | cite |
| --- | --- | --- | --- |
| [``ukdd-2012``][cite-ukdd-2012] | UKAEA decay_2012: 3,875 nuclides. | ``decay`` | [UKAEA (CC BY 4.0)](#cite-ukdd) |
| [``ukdd-2020``][cite-ukdd-2020] | UKAEA decay_2020, its update from newer evaluations (JEFF-3.3, JENDL/DDF-2015, ENDF/B-VIII.0 among them): 4,035 nuclides. | ``decay`` | [UKAEA (CC BY 4.0); Katakura and Minato 2016](#cite-ukdd) |
| [``ukfy-4.2``][cite-ukfy-4.2] | UKFY-4.2, neutron-induced fission yields evaluated by R.W. Mills (NNL): 223 parents, each at 37 incident energies from 1e-5 eV to 150 MeV. | ``fission_yields`` | [UKAEA (CC BY 4.0); evaluator R.W. Mills](#cite-ukfy-4-2) |

[TENDL][cite-tendl] has no decay or fission-yield evaluations, so a TENDL
network takes them from another library, and these are the ones FISPACT-II
reads. A calculation set up with them reads the same data as a FISPACT-II
calculation on the same TENDL release, which is what a comparison with
published FISPACT-II results needs: those in the IAEA CoNDERC archives were run
with TENDL-2017 and decay_2012.

<!-- doctest: skip -->
```python
yamc.neutron_cross_section_data = "tendl-2017"
yamc.transmutation_reactions = "tendl-2017"
yamc.transmutation_branch_ratios = "tendl-2017"
yamc.transmutation_decay_data = "ukdd-2012"
yamc.transmutation_fission_yields = "ukfy-4.2"
```

Each is the source of its one subsection only. Named as cross sections or as
another subsection, it is refused before anything is downloaded, with a message
naming the setting that does take it. ``data_releases`` records each library
of a mixed network like this one, and each one in it is to be cited: see
[Cite the nuclear data you use](#cite-the-nuclear-data-you-use).

UKFY-4.2 is large for a yields table: its ``fission_yields`` subsection is
about 0.5 GB, against 2.8 MB for ENDF/B-VIII.1's, because every parent is
evaluated at 37 energies. The first run that reads it downloads it, and later
runs read it from the cache.

### Photon data is selected separately

``yamc.photon_cross_section_data`` selects photoatomic photon data, and
``yamc.neutron_cross_section_data`` selects neutron data. Both start unset and
neither falls back on the other, so a coupled or N1S run sets both, a
``PhotonSource`` run needs only the photon setting, and a neutron-only run only
the neutron one. Photon-only and coupled transport load the required elements
automatically; an extra ``material.read_nuclear_data(...)`` call is not needed
when the global setting names the intended library. Material construction itself
downloads nothing: data is loaded when a calculation needs it.

```python
import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"
water = yamc.Material(composition={"H1": 2.0, "O16": 1.0}, density=1.0)
```

Only three libraries provide photoatomic data for photon transport:

- [``endf-b8.1``][cite-endf-b8.1] and [``jendl-5.0``][cite-jendl-5.0] publish the photoatomic and atomic-relaxation
  pair a coupled run needs. JENDL-5's is EPICS2017 adopted by JAEA, so it is the
  same data ENDF/B-VIII.1 carries.
- [``fendl-3.2d``][cite-fendl-3.2d] publishes photoatomic cross sections with no atomic relaxation,
  so absorption emits no fluorescence or Auger electrons; the loader warns
  about missing relaxation where it matters.
- [``jeff-4.0``][cite-jeff-4.0] and both [TENDL][cite-tendl] releases publish no photoatomic data at all. JEFF's
  photon sublibrary is photonuclear, which is a different quantity.

There is no implicit switch to another photon library. A photon run with
``photon_cross_section_data = "tendl-2025"`` or ``"tendl-2017"`` fails for
missing photoatomic data: TENDL's photonuclear files are not photoatomic data.
A run that takes its neutron data from TENDL takes its photon data from one of
the three libraries above, named in ``photon_cross_section_data``. A single
material can also be given an explicit per-element ``photon_data`` map on
[read_nuclear_data](materials.md#loading-nuclear-data), which takes precedence
over the global selection.

### TENDL photonuclear data

[TENDL-2025][cite-tendl-2025] and [TENDL-2017][cite-tendl-2017] publish the gamma evaluations from
``TENDL-g.tgz``: 2,850 targets in TENDL-2025's release ``2026-11-14`` and 2,809
in TENDL-2017's ``2026-11-15``. These are per-nuclide photonuclear reactions,
not the per-element photoatomic interactions above.

The folders are ``photonuclear/{Nuclide}.arrow/``. Each contains:

- ``photonuclear.arrow``: the MF=3 cross sections on their original energy grids,
  with Q values and ENDF interpolation, in eV and barns.
- ``photonuclear_sections.arrow``: every original ENDF section, including
  outgoing-particle distributions.
- ``version.json``: provenance identifying ``particle="photonuclear"`` and
  ``scope="evaluated"``.

``photonuclear/index.json`` lists the evaluations, and the release manifest
lists and hashes the files. This is data processing, not photonuclear collision
sampling: neither ``PhotonSource`` nor coupled photon transport consumes these
tables yet. A new ``photonuclear/`` folder does not supply a photoatomic
``photon/`` folder.

A local evaluation converts with ``convert_photonuclear``, and
``read_photonuclear_from_arrow`` reads it back, checking the Arrow cross sections
against the preserved MF=3 source; neither needs NJOY:

<!-- doctest: skip -->
```python
folder = yamc.convert_photonuclear(
    input_path="g-Fe056.tendl", output_dir="out/photonuclear", library="tendl-2025"
)
summary = yamc.read_photonuclear_from_arrow(folder)
print(summary["name"], summary["mts"])
```

## How big each library is

The neutron, photoatomic and photonuclear counts are from each library's
current release (``2026-11-13``, and ``2026-11-14`` for TENDL-2025 and
``2026-11-15`` for TENDL-2017); the other columns were counted from release
``2026-10-12.1``, except the fission yield parents and the last four rows, which
are from the releases current on 2026-12-26. ``--`` means the release does not
publish the category, rather than publishing an empty one.

| library | neutron | photoatomic elements | photonuclear targets | reaction edges | branching channels | decay nuclides | fission yield parents | covariance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [``endf-b8.1``][cite-endf-b8.1] | 557 | 100 | -- | 12,444 | 917 | 3,820 | 31 | 48% |
| [``jeff-4.0``][cite-jeff-4.0] | 593 | -- | -- | 81,045 | 8,362 | 3,851 | 19 | 99% |
| [``jendl-5.0``][cite-jendl-5.0] | 795 | 100 | -- | 145,117 | 5,397 | 4,070 | 31 | 13% |
| [``fendl-3.2d``][cite-fendl-3.2d] | 192 | 61 | -- | 27,814 | 652 | -- | -- | 35% |
| [``tendl-2025``][cite-tendl-2025] | 2,848 | -- | 2,850 | 415,154 | 40,934 | -- | -- | 100% |
| [``tendl-2017``][cite-tendl-2017] | 2,801 | -- | 2,809 | 417,434 | 41,185 | -- | -- | 100% |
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

Six covariance families reach the converted data, and three of them are sampled.
The cross sections' MF=33 is drawn by the ``cross_sections`` source.
Resonance-parameter covariance (MF=32), where an evaluation often keeps its
resolved-resonance uncertainty while leaving MF=33 at zero over that range, is
used two ways: where a nuclide's folder carries the parameters themselves
(``resonance_parameters.arrow``, in the published libraries), each sample draws
them and rebuilds the resonance range from the draw; otherwise the converter's
first-order MF=32 rows in ``covariance.arrow`` are folded like MF=33. Data with
neither arrives with no capture, elastic or fission uncertainty below the top of
its resolved resonances, and the uncertainty report counts rate from energies
where the stated variance is zero as uncovered, so that gap shows in
``rate_fraction_covered``. The radionuclide-production covariance (MF=40, the
covariance of each product state's production cross section) is in the branching
subsection's ``branching_covariance.arrow`` and drawn by the
``isomer_branching`` source. ENDF/B-VIII.1, FENDL-3.2d and TENDL state no
correlation in MF=40 between a product's states, or with the reaction's MF=33,
so the split's uncertainty is only partly stated. The fission spectrum
covariance (MF=35, ``spectrum_covariance.arrow``) is converted and published
too, and ``Model.data_uncertainty_coverage()`` reports which nuclides carry it,
but nothing samples it yet. The fission multiplicity covariance (MF=31,
``nubar_covariance.arrow``) is drawn by transport replica weights: each
replica's fission neutrons carry its ``ν̄'/ν̄``, from total ν̄'s blocks, or from
the prompt and delayed blocks where total ν̄ has none of its own. The
angular-distribution covariance (MF=34, ``angular_covariance.arrow``) of
elastic scattering in the centre of mass is drawn the same way: replica ``k``
moves each Legendre coefficient ``a_l`` of the elastic CM distribution, and an
elastic collision whose CM cosine ``c`` the nominal table drew carries
``p'_k(c)/p(c)``, with ``p'_k(c) = p(c) + Σ_l (2l+1)/2 Δa_l P_l(c)``. MF=34 of
other reactions, and lab-frame blocks, are reported but not sampled.

Beyond covariance, the decay data carries each nuclide's half-life with the
standard deviation its evaluation states, and its decay energy with a standard
deviation built from the evaluation's sigmas on the beta, gamma and alpha
components. The evaluation states no correlation between them, so they are
treated as independent and the total's sigma is their quadrature sum. The
``half_life`` and ``decay_energy`` uncertainty sources draw from these. The
converter also stores the sigma each evaluation states on a decay mode's
branching ratio (``branching_ratio_uncertainty`` in ``decay_modes.arrow``),
which the ``decay_branching`` source draws from for parents with any number of
modes. Decay data converted before that column existed carries no branching
sigma. The converter also stores each evaluation's fission yields with their
stated sigmas (``yield_uncertainties`` in
``fission_yields/evaluated_yields.arrow``), which the ``fission_yield`` source
draws, and the sigmas stated on decay photon lines, which the
``decay_photon_lines`` source draws. [What it does not cover](materials.md#what-it-does-not-cover) lists what a
nuclear-data uncertainty run holds at nominal.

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

Transport and transmutation treat the ceiling differently. In transport a particle above a nuclide's ceiling finds no
cross section up there, and that reads as a rate too low rather than as an
error. In a transmutation collapse, from yamc 0.11.0, it is refused: a group
spectrum whose flux reaches past an evaluation's last energy point is rejected
before the fold, naming the nuclide and the energy its evaluation stops at,
because there is nothing up there to fold against and any answer would be
invented. Earlier releases carried the last tabulated value forward and folded
against that, which gives a wrong answer whenever the top groups are populated.
Groups above the ceiling that carry no flux are accepted, so a padded spectrum
is safe.

### What a library can quietly lack

A library can lack two things that neither the tables above nor its cross
sections reveal. Both matter for decay heat and shutdown dose rather than for
transport.

The first is placeholder mean decay energies. A nuclide whose decay scheme
nobody has evaluated still gets a decay file, with a third of each beta or
electron-capture branch's Q booked to the light particles and a third to the
photons. For an electron-capture emitter that is meaningless, since the
neutrino carries almost all of Q: [ENDF/B-VIII.1][cite-endf-b8.1] books Sn111 at 1.63 MeV per
decay against the 0.69 MeV [JENDL-5][cite-jendl-5.0] evaluates from its decay scheme. The counts
are 1144 records for `endf-b8.1`, 1529 for `jeff-4.0` and 375 for
`jendl-5.0`. They are exotic nuclides, but early decay heat is carried by
exactly the short-lived products that tend to be unevaluated. Every one is
named in the decay subsection's `provenance.json`, in data converted by
yamc 0.10.0 or newer; libraries published before that carry the numbers
without the record that says which of them are placeholders.

The second is reactions that do not list the isomer they make. A reaction that can leave
its product in a metastable state has to say so, one entry per final state. One
that lists the ground state alone puts the isomer outside the network
altogether, so no code can make it. `Os190 (n,n')` to Os190m at 1706 keV and
`Ir191 (n,2n)` to Ir190m2 at 377 keV are both carried by `jeff-4.0` and
`tendl-2025` and both absent from `tendl-2017`, which is why an osmium foil's
heat five minutes after a 14 MeV irradiation comes out at a third of the
measured value on that library. Nothing about such a channel looks wrong from
outside: it is present, its cross section is reasonable, and only the state
list is short.

A library's fission yields can also name a state its own decay data does not
have. [ENDF/B-VIII.1][cite-endf-b8.1] gives part of some yields to Se85_m1, Br86_m1, As84_m1,
Xe143_m1, As74_m1 and Tb162_m1, none of which its decay data records, so
they are reported and kept out of the inventory, and the fission decay heat at
short cooling times is low by their share: 0.2% to 0.7% of the yield for the
common fissile nuclides, 2.8% for Th229.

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

JEFF-4.0's and JENDL-5.0's H1 warn too, and are left out above: there the
fault is in yamc's conversion, not the evaluation. Their capture photon tables
carry zero probability from 0.0253 eV up, so ``heating-local`` misses the
2.22 MeV photon of a hydrogen capture, while transport still emits it. Until
those libraries are republished, take H1 from ``endf-b8.1`` or ``fendl-3.2d``
for ``heating-local`` in a hydrogenous material.

The rest are in the evaluations as published. ENDF/B-VIII.1's Kr86 gives 2.14 MeV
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
coolant) cannot be modelled on ``tendl-2025``. This is a gap in the library as
published. Use another library for a model that contains them;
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

All six are converted at the same six temperatures, 250, 293.6, 600, 900, 1200 and
2500 K, so a library swap never changes which temperature is available.

Size is per nuclide rather than per library, because only the nuclides in the
model are fetched. Fe56 is 56 MB on ``endf-b8.1`` and 18 MB on ``tendl-2025``;
U235 is 171 MB and 43 MB. Transport pulls the ``distributions`` section on top of
what an activation run needs, which is 15 MB of Fe56's 56 MB on ENDF/B-VIII.1.
