# Nuclear data libraries

Six libraries are available by keyword. Point a setting at one and the sections it
needs are downloaded on first use from the library's current published release,
verified against that release's manifest, and cached on disk (`yani.cache_dir()`
says where); only the sections activation reads are fetched, never a whole
library. Releases, the cache layout and offline use are in
[Where the data comes from](usage.md#where-the-data-comes-from).

<!-- doctest: skip -->
```python
import yani

yani.neutron_cross_section_data = "tendl-2025"
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"
yani.transmutation_fission_yields = "endf-b8.1"
```

| keyword | what it is | cite |
| --- | --- | --- |
| [`endf-b8.1`][cite-endf-b8.1] | ENDF/B-VIII.1. | [Nobre et al. 2026](#cite-endf-b8-1) |
| [`jeff-4.0`][cite-jeff-4.0] | JEFF-4.0. | [JEFF-4.0 data sets](#cite-jeff-4-0) |
| [`jendl-5.0`][cite-jendl-5.0] | JENDL-5. | [Iwamoto et al. 2023](#cite-jendl-5-0) |
| [`tendl-2025`][cite-tendl-2025] | TENDL-2025. The widest isotope coverage of the six. | [Koning and Rochman 2012; Koning et al. 2019](#cite-tendl) |
| [`tendl-2017`][cite-tendl-2017] | TENDL-2017, for comparing a result against the older release. | [Koning and Rochman 2012; Koning et al. 2019](#cite-tendl) |
| [`fendl-3.2d`][cite-fendl-3.2d] | FENDL-3.2d. Cross sections, plus `reactions` and `branching` subsections. | [Schnabel et al. 2024](#cite-fendl-3-2d) |

The evaluators who made these libraries ask to be cited wherever their data is
used: see [Cite the nuclear data you use](#cite-the-nuclear-data-you-use).

Four more keywords each supply one transmutation subsection and no cross
sections: [`irdff-ii`][cite-irdff-ii] (isomeric branching),
[`ukdd-2012`][cite-ukdd-2012] and [`ukdd-2020`][cite-ukdd-2020] (decay data)
and [`ukfy-4.2`][cite-ukfy-4.2] (fission yields). See
[UKAEA decay data and UKFY fission yields](#ukaea-decay-data-and-ukfy-fission-yields).

Every setting also takes a path to a converted directory instead of a keyword,
including a folder that holds a whole library laid out as a release, which
serves every setting at once (see
[A whole library in one folder](usage.md#a-whole-library-in-one-folder)), and
`neutron_cross_section_data` takes a dict keyed by nuclide. Which setting does
what, and what each one does when left alone, is in
[Nuclear data settings](usage.md#nuclear-data-settings). Only
`transmutation_branch_ratios` has a default; the others are refused when a
calculation reads them unset.

--8<-- "cite-nuclear-data.md"

## Asking yani what a library holds

`yani.available_nuclear_data_libraries()` answers from each library's current
release: a dict keyed by keyword, giving the nuclides with neutron cross
sections, which of them carry each kind of covariance, the thermal scattering
tables, the elements with photo-atomic data, the targets with photonuclear
data, which transmutation subsections it publishes and the upstream files it
was built from. It reads each release's manifest, so no data is downloaded,
and the manifests are cached after the first call.

<!-- doctest: skip -->
```python
libraries = yani.available_nuclear_data_libraries()
libraries["tendl-2025"]["decay"]              # False: take decay from another library
"Fe56" in libraries["tendl-2025"]["photonuclear"]
libraries["irdff-ii"]["isomeric_branching"]   # True
sorted(libraries["endf-b8.1"]["neutron_covariances"])
# ['angular_distribution', 'cross_section', 'fission_spectrum', 'nubar', 'resonance_parameters']
```

Every list is complete, so an empty one means the library has none of that.
A library that could not be looked up (no network and nothing cached) has
`None` throughout and the reason under `"error"`. The tables below are the same
information, summarised.

## What each library publishes

A calculation needs neutron cross sections and four transmutation subsections, and each
is set on its own, so a network can take each part from wherever publishes it.
Hover a column heading for what it holds; the list under the table says the same.

!!! note "Cross sections or reactions?"
    There is one set of cross sections, the neutron cross sections in the first column. The
    `reactions` subsection is not a second set: it holds no cross sections, only
    the network of which reaction on which nuclide makes which product. The
    cross sections decide **how fast** each reaction runs and the network decides
    **which** reactions and products exist, so a calculation needs both, and the
    two can come from different libraries. More in
    [The two that both say reactions](usage.md#the-two-that-both-say-reactions).

| library | <abbr title="cross sections sigma(E) for each nuclide, folded with the spectrum into reaction rates. Decides how fast each reaction runs. The only cross sections a calculation uses.">`neutron_cross_section_data`</abbr> | <abbr title="half-lives, decay modes, decay energies and decay photon lines. Decides how the inventory decays and what it emits.">`transmutation_decay_data`</abbr> | <abbr title="the network of which reaction on which nuclide makes which product, with its Q. Holds no cross sections. Decides which products can be made at all.">`transmutation_reactions`</abbr> | <abbr title="which fission products a fission makes, and how many. Only read when something fissions.">`transmutation_fission_yields`</abbr> | <abbr title="how a reaction's product splits between ground and metastable states, against incident energy.">`transmutation_branch_ratios`</abbr> |
| --- | --- | :---: | :---: | :---: | :---: |
| [`endf-b8.1`][cite-endf-b8.1] | yes | yes | yes | yes | yes |
| [`jeff-4.0`][cite-jeff-4.0] | yes | yes | yes | yes | yes |
| [`jendl-5.0`][cite-jendl-5.0] | yes | yes | yes | yes | yes |
| [`fendl-3.2d`][cite-fendl-3.2d] | yes | -- | yes | -- | yes |
| [`tendl-2025`][cite-tendl-2025] | yes | -- | yes | -- | yes |
| [`tendl-2017`][cite-tendl-2017] | yes | -- | yes | -- | yes |
| [`ukdd-2012`][cite-ukdd-2012] | -- | yes | -- | -- | -- |
| [`ukdd-2020`][cite-ukdd-2020] | -- | yes | -- | -- | -- |
| [`ukfy-4.2`][cite-ukfy-4.2] | -- | -- | -- | yes | -- |
| [`irdff-ii`][cite-irdff-ii] | -- | -- | -- | -- | yes |

- **`neutron_cross_section_data`**: cross sections against energy for each
  nuclide, folded with the spectrum into reaction rates. They decide how fast
  each reaction runs.
- **`transmutation_decay_data`**, the `decay` subsection: half-lives, decay modes, decay
  energies and decay photon lines. They decide how the inventory decays and what
  it emits.
- **`transmutation_reactions`**, the `reactions` subsection: which reaction on which
  nuclide makes which product, and its Q. It decides which products can be made
  at all, and holds no cross sections.
- **`transmutation_fission_yields`**, the `fission_yields` subsection: which fission
  products a fission makes, and how many.
- **`transmutation_branch_ratios`**, the `branching` subsection: how a reaction's
  product splits between its ground and metastable states.

Photon data is not listed: no YANI calculation reads it. The photon
attenuation behind `contact_dose()` is a built-in tabulation.

[TENDL][cite-tendl] has neutron evaluations, but no decay or fission-yield
sublibrary, so those two must come from one of the three that do. It is still
what you want for `reactions`, because it covers far more parent nuclides, and
that is what decides whether an activation product appears in your inventory at
all. `endf-b8.1`, `jeff-4.0` and `jendl-5.0` each supply a complete network from
one library.

[FENDL-3.2d][cite-fendl-3.2d] publishes the same two subsections as TENDL, both built against
[ENDF/B-VIII.1][cite-endf-b8.1] decay data, so it too takes its `decay` and `fission_yields` from
elsewhere. Its `branching` subsection is the main reason to use it: 54 of its
evaluations carry isomer production (MF=9 or MF=10), 15 of them with MF=40
covariances.

Pointing a subsection at a library that does not publish it fails immediately,
naming what that library does have, rather than solving to an inventory that is
quietly missing a route.

### UKAEA decay data and UKFY fission yields

Three keywords supply one transmutation subsection each, and no cross sections:
the decay and fission-yield libraries UKAEA processes for FISPACT-II, from
[UKAEA's FISPACT-II nuclear data repository](https://git.oecd-nea.org/fispact/nuclear_data).

| keyword | what it is | subsection | cite |
| --- | --- | --- | --- |
| [`ukdd-2012`][cite-ukdd-2012] | UKAEA decay_2012: 3,875 nuclides. | `decay` | [UKAEA (CC BY 4.0)](#cite-ukdd) |
| [`ukdd-2020`][cite-ukdd-2020] | UKAEA decay_2020, its update from newer evaluations (JEFF-3.3, JENDL/DDF-2015, ENDF/B-VIII.0 among them): 4,035 nuclides. | `decay` | [UKAEA (CC BY 4.0); Katakura and Minato 2016](#cite-ukdd) |
| [`ukfy-4.2`][cite-ukfy-4.2] | UKFY-4.2, neutron-induced fission yields evaluated by R.W. Mills (NNL): 223 parents, each at 37 incident energies from 1e-5 eV to 150 MeV. | `fission_yields` | [UKAEA (CC BY 4.0); evaluator R.W. Mills](#cite-ukfy-4-2) |

[TENDL][cite-tendl] has no decay or fission-yield evaluations, so a TENDL
network takes them from another library, and these are the ones FISPACT-II
reads. A calculation set up with them reads the same data as a FISPACT-II
calculation on the same TENDL release, which is what a comparison with
published FISPACT-II results needs: those in the IAEA CoNDERC archives were run
with TENDL-2017 and decay_2012.

<!-- doctest: skip -->
```python
yani.neutron_cross_section_data = "tendl-2017"
yani.transmutation_reactions = "tendl-2017"
yani.transmutation_branch_ratios = "tendl-2017"
yani.transmutation_decay_data = "ukdd-2012"
yani.transmutation_fission_yields = "ukfy-4.2"
```

Each is the source of its one subsection only. Named as cross sections or as
another subsection, it is refused before anything is downloaded, with a message
naming the setting that does take it. `data_releases` records each library
of a mixed network like this one, and each one in it is to be cited: see
[Cite the nuclear data you use](#cite-the-nuclear-data-you-use).

UKFY-4.2 is large for a yields table: its `fission_yields` subsection is
about 0.5 GB, against 2.8 MB for ENDF/B-VIII.1's, because every parent is
evaluated at 37 energies. The first run that reads it downloads it, and later
runs read it from the cache.

## How big each library is

The neutron counts are from each library's current release (`2026-11-13`,
and `2026-11-14` for TENDL-2025 and `2026-11-15` for TENDL-2017); the other
columns were counted from release `2026-10-12.1`, except the fission yield
parents and the last four rows, which are from the releases current on
2026-12-26. `--` means the release does not publish the category, rather than
publishing an empty one.

| library | neutron | reaction edges | branching channels | decay nuclides | fission yield parents | covariance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`endf-b8.1`][cite-endf-b8.1] | 557 | 12,444 | 917 | 3,820 | 31 | 48% |
| [`jeff-4.0`][cite-jeff-4.0] | 593 | 81,045 | 8,362 | 3,851 | 19 | 99% |
| [`jendl-5.0`][cite-jendl-5.0] | 795 | 145,117 | 5,397 | 4,070 | 31 | 13% |
| [`fendl-3.2d`][cite-fendl-3.2d] | 192 | 27,814 | 652 | -- | -- | 35% |
| [`tendl-2025`][cite-tendl-2025] | 2,848 | 415,154 | 40,934 | -- | -- | 100% |
| [`tendl-2017`][cite-tendl-2017] | 2,801 | 417,434 | 41,185 | -- | -- | 100% |
| [`ukdd-2012`][cite-ukdd-2012] | -- | -- | -- | 3,875 | -- | -- |
| [`ukdd-2020`][cite-ukdd-2020] | -- | -- | -- | 4,035 | -- | -- |
| [`ukfy-4.2`][cite-ukfy-4.2] | -- | -- | -- | -- | 223 | -- |
| [`irdff-ii`][cite-irdff-ii] | -- | -- | 18 | -- | -- | -- |

`neutron` is the number of evaluations, one per nuclide.
`reaction edges` is how many `(parent, reaction, product)` triples the network
holds, which is the number that decides whether a product is reachable at all;
the isomeric overlay adds more at solve time, 12,817 rather than 12,444 on
`endf-b8.1`. Most of each count is the residual production of MT=5, the
`(n,X)` edges described under
[Weighted, from a solve](usage.md#weighted-from-a-solve): 7,269 of
ENDF/B-VIII.1's 12,444 and 347,357 of TENDL-2025's 415,154. `fission yield parents`
is how many fissioning nuclides have yields. `covariance` is the
share of neutron evaluations carrying cross-section covariance.

The spread among the libraries with cross sections is the thing worth noticing: TENDL carries five
times the evaluations of ENDF/B-VIII.1 and thirty-three times the reaction
edges, and ENDF/B-VIII.1 carries the decay data that TENDL has none of. That is
why the usual arrangement is a TENDL `reactions` network with ENDF/B-VIII.1
`decay` and `fission_yields` beside it.

Mixing that way asks the decay subsection to cover everything the reactions
network can reach, and the published pairings do: the TENDL-2025 network puts
3,366 nuclides in play, and both ENDF/B-VIII.1 and JENDL-5 carry decay data for
every one of them. It is worth knowing what the miss would look like, because a
hand-built or scoped chain can produce it. A product with no decay entry gets no
decay term in the burnup matrix, so it accumulates and never decays, reports zero
activity and zero heat, and is indistinguishable from a genuinely stable
product.

### Covariance is presence, not coverage

The percentage counts evaluations that carry cross-section covariance, which is
not the same as covariance landing where your run needs it. Read
`rate_fraction_covered_total` before any sigma: it weights each channel by the
production it drove, so a channel stated with no covariance, or only on partial
levels, reads as uncovered however many of the element's isotopes carry MF=33.
[Nuclear-data uncertainty](usage.md#nuclear-data-uncertainty) has the cases.

Depth varies as much as presence. [JENDL-5][cite-jendl-5.0] carries covariance for only 13% of its
evaluations, and its Fe56 covers 56 channels against [ENDF/B-VIII.1][cite-endf-b8.1]'s 7.

Three covariance families reach the data. The cross sections' MF=33 is folded
against your spectrum. Resonance-parameter covariance (MF=32), where many
evaluations keep their whole resonance-range uncertainty, is used where the
library carries the parameters themselves (`resonance_parameters.arrow`): each
replica draws them and rebuilds the resonance range from the draw. A nuclide
whose parameters cannot be sampled falls back to the first-order MF=32 blocks
the converter writes into `covariance.arrow`. On data with neither, a capture
rate driven by resonance flux can carry a sigma near zero on a library whose
MF=33 is zero there, and the coverage report shows that case: a zero-valued
MF=33 interval counts as uncovered, so such a capture reads a
`rate_fraction_covered` well below 1 (about 0.07 for ENDF/B-VIII.1 W186 on the
FNS spectrum, with MF=33 alone). The isomeric splits' MF=40 covariance, in the
branching subsection's `branching_covariance.arrow`, is drawn by the
`isomer_branching` source. Angular-distribution covariance (MF=34) of elastic
scattering moves yamc's transport replica weights; nothing in yani consumes
it, as an activation fold does not see scattering angles. The decay data's own sigmas on
half-lives, decay energies, decay branching ratios (any number of modes),
decay photon lines and fission yields are carried as well, and propagated.
Everything held at nominal is listed under [What is not
propagated](method.md#what-is-not-propagated).

### Energy range

Every library reaches past 20 MeV for at least some evaluations, and only
[TENDL-2025][cite-tendl-2025] is uniform. Counting evaluations by the ceiling they were converted
to:

| library | ceiling |
| --- | --- |
| [`endf-b8.1`][cite-endf-b8.1] | 452 at 20 MeV, 34 at 150, 34 at 200, 28 at 30, rest at 28 to 65 |
| [`jeff-4.0`][cite-jeff-4.0] | 491 at 200 MeV, 65 at 20, 16 at 150, 10 at 30, rest at 60 to 90 |
| [`jendl-5.0`][cite-jendl-5.0] | 579 at 200 MeV, 216 at 20 |
| [`fendl-3.2d`][cite-fendl-3.2d] | 109 at 200 MeV, 72 at 150, 11 at 60 to 65, none at 20 |
| [`tendl-2025`][cite-tendl-2025] | 200 MeV throughout |
| [`tendl-2017`][cite-tendl-2017] | 2,780 at 200 MeV, 14 at 20, 4 at 150, rest at 30 to 60 |

So ENDF/B-VIII.1 is the only one that is mostly a 20 MeV library, and even its
Fe56 and W186 reach 150 MeV. A spectrum whose flux reaches above a nuclide's
ceiling is **refused before the collapse**, naming the nuclide and the energy
its evaluation stops at, because there is no cross section up there to fold
against and any answer would be an invention. So check the ceiling of the
nuclides that carry your reaction rather than the library's headline.

Groups above the ceiling that carry no flux cost nothing, which is what makes a
padded spectrum safe: the fold stops at the last tabulated point and contributes
zero above it, rather than carrying the last value forward to 1 GeV. Those are
different answers whenever the top groups are populated, and the second one is
wrong: a threshold reaction whose cross section is still rising at 20 MeV would
otherwise be priced at its 20 MeV value across two more decades.

### Some decay records are placeholders

A nuclide whose decay scheme nobody has evaluated still gets a decay file. The
conversions from the Nuclear Wallet Cards and from NUBASE carry a half-life and
the decay modes and, in place of measured average energies, book a third of each
beta or electron-capture branch's Q to the light particles, a third to the
photons and the last third to the neutrino. That is not a rough estimate:
electron capture hands most of Q to the neutrino, so for an EC emitter the
placeholder can be several times the recoverable energy. [ENDF/B-VIII.1][cite-endf-b8.1] books
Sn111 at 1.63 MeV per decay against the 0.69 MeV [JENDL-5][cite-jendl-5.0] evaluates from its
decay scheme.

| library | placeholder decay records |
| --- | ---: |
| [`endf-b8.1`][cite-endf-b8.1] | 1144 |
| [`jeff-4.0`][cite-jeff-4.0] | 1529 |
| [`jendl-5.0`][cite-jendl-5.0] | 377 |

They are exotic nuclides, so most runs never touch one, but decay heat at short
cooling times is carried by exactly the short-lived products that tend to be
unevaluated: on the FNS tin, cadmium, palladium and nickel foils these records
carry 12 to 35% of the heat in the first minutes. The converter labels them
rather than hiding them, and can substitute another library's evaluation for
them; see
[Filling placeholder decay energies](usage.md#filling-placeholder-decay-energies).

### Some reactions do not list the isomer

A reaction that can leave its product in a metastable state has to say so in
the evaluation, one entry per final state. One that lists the ground state
alone is not merely less accurate: the isomer is absent from any network built
from it, so no code can make it, and a measurement that sees its decay heat
cannot be reproduced by any means. Nothing about such a channel looks wrong
from outside. It is present, its cross section is reasonable, and only the
state list is short.

Two channels where that decides an answer, both from the FNS decay-heat
benchmark:

| channel | `jeff-4.0` | `endf-b8.1` | `jendl-5.0` | `tendl-2017` | `tendl-2025` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `Os190 (n,n')` to Os190m, 1706 keV | yes | no file | yes | **no** | yes |
| `Ir191 (n,2n)` to Ir190m2, 377 keV | yes | yes | yes | **no** | yes |

The heat from an osmium foil five minutes after a 14 MeV irradiation is
Os190m, so on `tendl-2017` the calculated heat is a third of the measurement
and no solver setting recovers it. On `tendl-2025` it is within about 20%.
That is a larger effect than any of the differences above, and it is invisible
in the cross sections.

So a library can be asked what states it lists, before a run rather than after:

<!-- doctest: skip -->
```python
channels = yani.radionuclide_production(neutron)
for channel in channels:
    if channel["reaction"] == "(n,2n)":
        print(channel["parent"], [s["excitation_energy_eV"] for s in channel["states"]])
```

The excitation energy is what compares between libraries. The level index beside
it is the evaluation's own numbering and is not comparable: Ir190's 377 keV
isomer is level 3 in ENDF/B-VIII.1 and level 37 in JEFF-4.0 and TENDL-2025.

### ENDF/B-VIII.1's fission yields name isomers its decay data lacks

[ENDF/B-VIII.1][cite-endf-b8.1]'s fission yields give part of some yields to an
isomer: Se85_m1, Br86_m1, As84_m1, Xe143_m1, As74_m1 and Tb162_m1, each taking
half of what the evaluation gives the ground state and the isomer together. Its
own decay data has no record of any of the six ([`ukdd-2012`][cite-ukdd-2012]
has As84_m1 alone). yani does not put another nuclide in their place, so a run
produces them, says so in its data-gap warning, and keeps them out of the
inventory, and their decay heat is missing. They are short-lived, energetic
fission products, so it is decay heat at short cooling times that comes out low.

| parent | share of its fission yield on the six isomers |
| --- | ---: |
| U235, thermal / 500 keV / 14 MeV | 0.40% / 0.46% / 0.58% |
| U233, thermal / 500 keV / 14 MeV | 0.68% / 0.68% / 0.72% |
| U238, 500 keV / 14 MeV | 0.36% / 0.46% |
| Pu239, thermal / 500 keV / 14 MeV | 0.21% / 0.21% / 0.29% |
| Pu241, thermal / 500 keV | 0.19% / 0.18% |
| Th232, 500 keV / 14 MeV | 1.6% / 1.2% |
| Th229, thermal | 2.8% |

Every one of the 52 parent and energy rows gives some yield to them. On the
fission decay-heat validation this moves nine of thirteen curves 0.1 to 0.6
points of mean |ln(C/E)| further from the measurement, the short pulses most.
Pairing the yields with ENDF/B-VIII.1's own decay data does not avoid it,
since that is where the six are missing. Published releases before 2026-11-13
booked these yields onto the ground state, which is why earlier results differ.

### Temperatures and size

All six are converted at the same six temperatures, 250, 293.6, 600, 900, 1200
and 2500 K, so a library swap never changes which temperature is available.

Size is per nuclide rather than per library, because only the nuclides a run
loads are fetched: those in your material and the products its irradiation
populates. Fe56 is 56 MB on `endf-b8.1` and 19 MB on `tendl-2025`; U235 is
179 MB and 387 MB, 346 MB of the latter its cross-section covariance, which
only an uncertainty run reads. The chains are not small: 88 MB for a TENDL
network against 67 MB for JENDL-5's complete one, most of it the `(n,X)`
residual production in `reactions`.

