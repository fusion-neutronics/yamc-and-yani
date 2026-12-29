# Materials

!!! example "See it in use"
    Used in: [What does five years do to a tungsten first wall?](examples/first_wall_transmutation.md), [When can activated parts leave the site?](examples/activation_waste.md), [How far can the nuclear data move an answer?](examples/data_uncertainty.md), [How many dpa does the first wall take?](examples/first_wall_dpa.md), [What TBR does my blanket give?](examples/tbr_sweep.md), [How much faster is variance reduction behind a shield?](examples/variance_reduction.md), [How hot does a liquid breeder get?](examples/thermal_coupling.md), [Which alloy lets the vacuum vessel become low level waste?](examples/vessel_material.md).

### Creating a material

A material is defined by a composition dictionary and a density. The simplest form uses an element symbol as the key, which is expanded to its natural isotopes.

```python
iron = yamc.Material(composition={"Fe": 1.0}, density=7.874)
```

To set the isotopes yourself, use nuclide names as keys with atom fractions as values.

```python
iron = yamc.Material(
    composition={
        "Fe54": 0.0585,
        "Fe56": 0.9175,
        "Fe57": 0.0212,
        "Fe58": 0.0028,
    },
    density=7.874,
)
```

### Composition keys

Composition keys can be nuclide names, element symbols, or chemical formulas. Elements are automatically expanded to their natural isotopic distribution and formulas are parsed into their constituent nuclides.
Density and volume must be finite and positive. Relative fractions must be
finite and non-negative, with a positive sum.
Fractions are by atom unless ``fraction_type="mass"`` is given, see
[Atom and mass fractions](#atom-and-mass-fractions).

```python
# Nuclide names (explicit isotopes)
mat = yamc.Material(
    composition={"Li6": 0.5, "Li7": 0.5},
    density=0.534,
)

# Element symbols (expanded to natural isotopes)
mat = yamc.Material(
    composition={"Fe": 1.0},
    density=7.874,
)

# Chemical formulas (an omitted count is one)
silicon_carbide = yamc.Material({"SiC": 1.0}, density=3.21)
mat = yamc.Material(
    composition={"H2O": 1.0},
    density=1.0,
)

# Mixed keys
mat = yamc.Material(
    composition={"Li4SiO4": 0.6, "Be": 0.4},
    density=2.0,
)

# Metastable nuclides (use the full isomer name, Tc99_m1 not Tc99m)
mat = yamc.Material(
    composition={"Tc99_m1": 1.0},
    density=11.5,
)
```

### Density specification

Density is always a float; its meaning is set by the optional ``density_units`` keyword. With ``density_units="atom/barn-cm"`` the value is the total atom density and the composition values are relative atom fractions (requires ``fraction_type="atom"``).

The keyword matches the ``material.density_units`` property.

```python
# Mass density (default units g/cm3)
mat = yamc.Material(composition={"Fe": 1.0}, density=7.874)
mat = yamc.Material(composition={"Fe": 1.0}, density=7874.0, density_units="kg/m3")

# Total atom density + relative atom fractions
mat = yamc.Material(composition={"Li6": 0.625, "Li7": 0.375}, density=0.08,
                    density_units="atom/barn-cm")

# Absolute atom density of each nuclide in atom/barn-cm (1 atom/barn-cm is 1e24 atoms/cm3),
# stored verbatim (e.g. from a solver)
mat = yamc.Material.from_atom_densities({"Li6": 0.05, "Li7": 0.03})
```

``material.density`` is always a float: the mass density for ``g/cm3``/``kg/m3``, or the total atom density for ``atom/barn-cm`` (and for transmuted materials).

### Atom and mass fractions

The ``fraction_type`` parameter sets what the composition values mean:

- ``"atom"`` (the default): each value is that key's share of the atoms.
- ``"mass"``: each value is that key's share of the mass.

This applies to every kind of key. For a formula the value covers all of its atoms, not its molecules: ``{"H2O": 0.5, "Fe": 0.5}`` means half of the atoms belong to water with ``"atom"``, and half of the mass is water with ``"mass"``.

```python
# Atom fractions (default)
mat = yamc.Material(
    composition={"U235": 0.05, "U238": 0.95},
    density=19.1,
    fraction_type="atom",
)

# Mass fractions
mat = yamc.Material(
    composition={"U235": 0.05, "U238": 0.95},
    density=19.1,
    fraction_type="mass",
)
```

### Enrichment

The ``enriched()`` helper lets you specify isotopic enrichment for elements and formulas.
The target is case-sensitive and must be an isotope of an element present
in the formula. An unmatched target raises ``ValueError``.

```python
# Lithium enriched to 60% Li6
mat = yamc.Material(
    composition={
        "Li": yamc.enriched(1.0, target="Li6", percent=60.0),
    },
    density=0.534,
)

# Mixed: enriched element + natural element
mat = yamc.Material(
    composition={
        "Li": yamc.enriched(0.4, target="Li6", percent=90.0),
        "Fe": 0.6,
    },
    density=5.0,
)

# Inside a formula: lithium orthosilicate, Li4SiO4, at 60% Li6
pebbles = yamc.Material(
    composition={"Li": yamc.enriched(4, target="Li6", percent=60.0), "Si": 1, "O": 4},
    density=2.4,
    name="Li4SiO4 60% Li6",
)

# Mass percent enrichment
mat = yamc.Material(
    composition={
        "Li": yamc.enriched(1.0, target="Li6", percent=90.0, fraction_type="mass"),
    },
    density=0.534,
)
```

### Composition ranges

A specification often gives the limits of a fraction rather than its value. Give
those as a ``Range``:

```python
steel = yamc.Material(
    composition={
        "Fe": 0.88,                         # the balance
        "Cr": 0.09,
        "W": yamc.Range(0.02, 0.03),       # alloying range
        "Co": yamc.Range(0.0, 0.01),       # impurity, at most 1%
    },
    fraction_type="mass",
    density=7.8,
)
```

The material holds the middle of each range, which is also what a transport
uses. The largest component given as a number is the balance: it takes up the
change as a range moves, so the fractions keep their sum, and the density stays
as given. With ``data_uncertainty``, ``Material.transmute()`` and
[``Model.simulate_transmutation()``](simulate_transmutation.md) draw each ranged
fraction uniformly over its range, and ``get_composition_effect`` gives the
result at the two ends:

<!-- doctest: skip -->
```python
results = steel.transmute(schedule, data_uncertainty=yamc.DataUncertainty())
results.get_contact_dose_uncertainty(steel.id, -1)   # composition included
results.get_composition_effect(steel.id, -1, "contact_dose")
# {"Co": (Gy/h without cobalt, Gy/h at 1%), "W": (at 2%, at 3%)}
```

### Material properties

The constructor accepts several optional keyword arguments for naming, identification, temperature selection, and transmutation.

```python
mat = yamc.Material(
    composition={"Fe": 1.0},
    density=7.874,
    name="iron",
    temperature=294,    # Kelvin - selects temperature in nuclear data
    transmutable=True,   # required for Model.simulate_transmutation()
    volume=523.6,       # cm^3 - required for transmutation normalization
)
```

Without a ``temperature`` a material runs at 294 K when its nuclear data
covers it (a library holding a single other temperature runs at that one). A
transport run then loads only that temperature of each nuclide, so leaving it
unset costs no memory; a query such as ``macroscopic_cross_section`` at another
temperature still finds every temperature the library carries.

Properties are readable after construction.

```python
mat = yamc.Material(composition={"Fe": 1.0}, density=7.874, temperature=294, name="iron")

print(mat.name)
print(mat.nuclides)
print(mat.density, mat.density_units)
print(mat.temperature)                    # K, None when it is not set
print(f"{mat.average_molar_mass():.3f}")  # g/mol
```

```text
iron
[('Fe54', 0.05845), ('Fe56', 0.91754), ('Fe57', 0.02119), ('Fe58', 0.00282)]
7.874 g/cm3
294.0
55.845
```

### Thermal scattering

Bound nuclides (H in water, Be and Li in FLiBe, C in graphite) scatter thermal
neutrons by the material's own thermal scattering tables, named with
``s_alpha_beta``:

<!-- doctest: skip -->
```python
water = yamc.Material(composition={"H2O": 1.0}, density=1.0, s_alpha_beta="c_H_in_H2O")
flibe = yamc.Material(
    composition={"Li7": 2, "Be9": 1, "F19": 4},
    density=1.94,
    temperature=900,
    s_alpha_beta=["c_Li_in_FLiBe", "c_Be_in_FLiBe", "c_F_in_FLiBe"],
)
# a dict gives the fraction of a table's nuclides that is bound
zrh = yamc.Material(
    composition={"Zr": 1, "H": 1.6}, density=5.6, temperature=600, s_alpha_beta={"c_H_in_ZrH": 0.6}
)
```

Which nuclides a table applies to is the table's own data
(``material.thermal_bindings`` lists them once the data is read). The tables
come from the same library as the cross sections, ``yamc.neutron_cross_section_data``
included, at the material's temperature. A library without the table, or a
temperature outside the table's range, raises an error naming the table rather
than running without it.

To see which tables a library has, ask for its list. This reads only the
library's manifest, so no cross sections are downloaded:

<!-- doctest: skip -->
```python
libraries = yamc.available_nuclear_data_libraries()
libraries["endf-b8.1"]["thermal_scattering"]  # every table name

# only the tables for water and ice
[t for t in libraries["endf-b8.1"]["thermal_scattering"] if "H2O" in t]
# ['c_H_in_H2O', 'c_H_in_H2O_solid', 'c_O_in_H2O_solid']
```

A name the library does not have is caught when the nuclear data is read, and
the error lists the names it does have.

`jeff-4.0` also carries Zircaloy-4 irradiated to 10, 20, ... 80 GWd/t, one
table per isotope and burnup: `c_Zr90_in_Zy4_40GWdt`, `c_Sn118_in_Zy4_40GWdt`
and so on, beside the unirradiated `c_Zr90_in_Zy4`. The evaluation gives each
burnup at 600 K only, so a material using one has to be at 600 K.

### Transmutable materials

Only materials marked ``transmutable=True`` are evolved by ``Model.simulate_transmutation()``. Inert materials (the default) keep their composition fixed across timesteps, which avoids needlessly tracking nuclides in shielding or structural cells. A ``volume`` (cm³) is also required so reaction rates can be normalised to atom densities.

```python
fuel = yamc.Material(
    composition={"U235": 0.05, "U238": 0.95},
    density=10.4,
    name="fuel",
    transmutable=True,   # evolved during transmutation
    volume=523.6,        # cm^3 - required when transmutable=True
)

shielding = yamc.Material(
    composition={"Fe": 1.0},
    density=7.874,
    name="shielding",
    # transmutable=False is the default; composition stays fixed
)
```

The flag is not needed for ``Material.transmute()`` (standalone transmutation with a pre-computed flux). That method always evolves the material it is called on.

### Mixing materials

Existing materials can be combined with ``Material.mix_materials()``. The ``fraction_type`` parameter controls whether fractions are by atom (``"atom"``), mass (``"mass"``), or volume (``"volume"``).

A model often smears a fine structure into one homogenised material. The breeder
zone of a helium-cooled pebble bed blanket is ceramic pebbles, beryllium, helium
and steel plates, by volume:

```python
eurofer = yamc.Material(
    composition={"Fe": 0.8888, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "Ta": 0.0012, "C": 0.001},
    density=7.78,
    fraction_type="mass",
    name="eurofer",
)
helium = yamc.Material(composition={"He4": 1.0}, density=5.6e-3, name="helium coolant")  # 8 MPa, 400 C
beryllium = yamc.Material(composition={"Be": 1.0}, density=1.85, name="beryllium")

breeder_zone = yamc.Material.mix_materials(
    materials=[pebbles, beryllium, helium, eurofer],  # pebbles from Enrichment above
    fractions=[0.15, 0.45, 0.30, 0.10],
    fraction_type="volume",
    name="breeder zone",
)
print(f"{breeder_zone.density:.3f} {breeder_zone.density_units}")  # 1.972 g/cm3
```

There is no void material to mix in. Leave the void out instead: volume
fractions that sum to less than 1 make the rest of the mixture void, which
lowers the density. A warning says so, in case a component was forgotten.

```python
# tungsten with 40% void
tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
porous_tungsten = yamc.Material.mix_materials(
    materials=[tungsten],
    fractions=[0.6],
    fraction_type="volume",
    name="porous tungsten",
)
print(f"{porous_tungsten.density:.2f} {porous_tungsten.density_units}")  # 11.58 g/cm3
```

Atom and mass fractions have to sum to 1, since void has neither atoms nor mass.

### Material collections

A material can also be taken directly from a curated collection instead of typing in its composition. ``yamc.materials.pnnl`` holds 410 materials from the [PNNL Compendium of Material Composition Data for Radiation Transport Modeling (PNNL-15870, Rev. 2)](https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-15870Rev2.pdf): concretes, steels, tissues, air, soils, shielding, scintillators, fuels and more. The data is bundled in the wheel, so a lookup needs no network and cannot fail.

Materials are keyed by the report's own name, verbatim, so an entry can be quoted straight back to it.

```python
steel = yamc.materials.pnnl["Steel, Stainless 304"]
```

The result is an ordinary ``Material``, built fresh on every lookup, so it can be renamed and modified freely. ``material()`` sets fields in the same call, such as a name a mesh geometry expects and the temperature:

```python
steel = yamc.materials.pnnl.material("Steel, Stainless 304", name="firstwall_material", temperature=600)
```

See the [full list of PNNL materials](pnnl_materials.md) for every name, or search the collection from Python. ``search()`` is a case-insensitive substring match and returns names you can pass straight back in.

```python
yamc.materials.pnnl.search("concrete")   # -> ['Concrete [Los Alamos (MCNP) Mix]', ...]
yamc.materials.pnnl.names()              # -> all 410 names
len(yamc.materials.pnnl)                 # -> 410
"Steel, Stainless 304" in yamc.materials.pnnl
yamc.materials.collections()             # -> ['pnnl', 'fusion']
```

An unrecognised name raises ``KeyError`` and suggests near matches.

```python
yamc.materials.pnnl["Steel, Stainless 999"]
# KeyError: no material named 'Steel, Stainless 999' in the pnnl collection;
#           did you mean: Steel, Boron Stainless, Steel, HT9 Stainless, ...
```

#### Fusion materials

`yamc.materials.fusion` holds the common fusion materials at their specified
compositions by mass. Activation is decided by the impurities (cobalt, niobium,
tantalum, uranium), so where a source gives them a material comes twice: `NAME`
with its specified elements only, and `NAME-with-impurities` with the
impurities at their specified maxima or a heat's analysis. Use the
`-with-impurities` entries for activation, shutdown dose and waste.
`entry(name)["source"]` says which values are targets, which are maxima and
which a heat's analysis, and where each comes from.

The table is generated from the bundled data. Compositions are mass fractions,
as the specifications give them.

```python exec="1"
import yamc

fusion = yamc.materials.fusion

# Where values can be read. A plain name also serves its -with-impurities twin.
links = {
    "Eurofer97": "[specification table](https://doi.org/10.1016/j.fusengdes.2018.06.027)",
    "F82H": "[heat 9741 analyses](https://publikationen.bibliothek.kit.edu/270042354)",
    "316L(N)-IG": "[ITER materials, Co and Nb limits](https://www.fusion.qst.go.jp/ITER/FDR/PDD/PDD_2_13_Materials.pdf)",
    "V-4Cr-4Ti": "[NIFS-HEAT-2 analysis](https://doi.org/10.1016/j.nme.2020.100782)",
    "CuCrZr-IG": "[ITER materials, Cr and Zr ranges](https://doi.org/10.1016/j.jnucmat.2007.03.017)",
    "Tungsten": "[Plansee tungsten](https://www.plansee.com/en/materials/tungsten/alloys.html)",
    "Beryllium S-65C-with-impurities": "[ITER armour, uranium limit](https://www.ipp.mpg.de/1533163/Tutorial_Hirai.pdf)",
    "Pb-17Li": "[Mas de les Valls et al.](https://doi.org/10.1016/j.jnucmat.2008.02.016)",
    "Li4SiO4": "[Roux et al.](https://doi.org/10.1016/S0022-3115(96)00136-5)",
    "Li2TiO3": "[Roux et al.](https://doi.org/10.1016/S0022-3115(96)00136-5)",
}

print("| Name | Density (g/cm³) | Composition (mass fractions) | Source |")
print("| --- | --- | --- | --- |")
for name in fusion:
    e = fusion.entry(name)
    assert e["fraction"] == "mass", name
    comp = ", ".join(f"{k} {v:g}" for k, v in e["composition"].items())
    # The DOI link replaces the address some sources end with.
    source = e["source"].split(", https://")[0]
    link = links.get(name) or links.get(name.removesuffix("-with-impurities"))
    if link:
        source += f". See {link}"
    print(f"| `{name}` | {e['density']:.2f} | {comp} | {source} |")
```

Breeders come with natural lithium and ceramics at full density: for an
enriched or porous breeder, build the material from its composition with
`yamc.enriched` and the density you want, or pass `density=` to `material()`.

```python
first_wall = yamc.materials.fusion.material("Eurofer97", temperature=600)
yamc.materials.fusion.entry("Eurofer97")["source"]
```

#### Overriding fields at lookup

``temperature``, ``volume``, ``transmutable``, ``name`` and ``id`` are all settable on the returned material, or in the ``material()`` call. ``density`` is only settable in the call, because a ``Material``'s per-nuclide atom densities are fixed at construction. Use it to build at a different density, for example a concrete at a different porosity or a steel diluted by a void fraction. ``density_units`` takes any ``Material`` density unit (``"g/cm3"`` by default, ``"kg/m3"``, ``"atom/barn-cm"``), and a density above the collection's reference density raises a warning, since no void fraction or porosity can give one.

```python
shield = yamc.materials.pnnl.material(
    "Concrete, Ordinary (NIST)",
    name="bioshield",
    density=1.8,        # g/cm3, replacing the collection's reference density
    temperature=600,
    volume=1.0e6,
    transmutable=True,
)
```

```python
# 10% void in an 8000 kg/m3 steel
steel = yamc.materials.pnnl.material("Steel, Stainless 316", density=0.9 * 8000, density_units="kg/m3")
```

#### Provenance

Every entry carries the report's own entry number so a composition can be cited.

```python
yamc.materials.pnnl.entry("Steel, Stainless 304")
# {'name': 'Steel, Stainless 304', 'number': 331, 'density': 8.03,
#  'formula': None, 'composition': {'C': 0.003635, 'Mn': 0.01987, ...},
#  'citation': 'PNNL-15870, Rev. 2',
#  'url': 'https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-15870Rev2.pdf'}
```

#### How compositions are stored

Values are the report's own atom fractions, taken verbatim from its Elemental column, so no weight-to-atom conversion is applied on the way in.

Where an element is isotopically natural the element symbol is stored, and yamc expands it with its own natural abundances instead of the report's. Where a material is not natural (enriched lithium and boron, uranium, plutonium, heavy water, He-3) the individual nuclides are stored instead.

```python
yamc.materials.pnnl.entry("Steel, Stainless 304")["composition"]  # {'Fe': 0.667971, 'Cr': 0.199443, ...}
yamc.materials.pnnl.entry("Water, Heavy")["composition"]          # {'H2': 0.666667, 'O': 0.333333}
```

!!! note "One entry is omitted"
    The report has 411 entries; yamc bundles 410. Entry 173 "Iron Boride (Fe2B)" is omitted because it contradicts itself: its stated formula and molecular weight are those of Fe₂B, while its atom fractions, weight fractions and atom densities all describe FeB₂. Entry 174 "Iron Boride (FeB)" is unaffected and is included.

The compositions are reproduced from a US Department of Energy technical report (R.J. McConn Jr et al., Pacific Northwest National Laboratory, 2021). yamc bundles them for lookup convenience and claims no authorship of them.

### Loading nuclear data

Set ``yamc.neutron_cross_section_data`` to select neutron data and
``yamc.photon_cross_section_data`` to select photoatomic photon data. The two are
independent and both start unset. A calculation loads the required nuclides and
elements automatically; material construction needs no explicit data read.

<!-- doctest: skip -->
```python
# Automatic: neutron and photoatomic photon data load as needed
yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

# Explicit: per-material file paths
mat.read_nuclear_data({
    "Fe54": "path/to/Fe54.arrow",
    "Fe56": "path/to/Fe56.arrow",
})

# Optional explicit photon override for local data or mixed libraries
mat.read_nuclear_data(
    {"Fe56": "path/to/Fe56.arrow"},
    photon_data={"Fe": "path/to/Fe.arrow"},
)
```

Arrow (``.arrow``) format is used for both neutron and photoatomic photon data.
Explicit photon maps use element symbols, not nuclide names, and override the
global selection. They are not required when the selected library provides the
desired data. See [Photon data is selected separately](nuclear_data_libraries.md#photon-data-is-selected-separately)
for available libraries and the distinction from TENDL photonuclear evaluations.

### Macroscopic cross sections

The macroscopic cross section for a reaction can be retrieved by name or MT number. Returns ``(energy, cross_section)`` on the material's unified energy grid.

<!-- doctest: skip -->
```python
# By reaction name
energy, xs = mat.macroscopic_cross_section(reaction="(n,total)")
energy, xs = mat.macroscopic_cross_section(reaction="(n,gamma)")

# By MT number
energy, xs = mat.macroscopic_cross_section(reaction=1)   # total
energy, xs = mat.macroscopic_cross_section(reaction=102) # (n,gamma)
```

Plotting macroscopic cross sections (rendered live when the docs are built):

```python exec="1" html="1" source="above"
import matplotlib.pyplot as plt
import yamc

yamc.neutron_cross_section_data = "endf-b8.1"

mat = yamc.Material(composition={"Fe": 1.0}, density=7.874, temperature=294, name="iron")

reactions = [(1, "Total"), (2, "Elastic"), ("(n,gamma)", "(n,gamma)")]
fig, ax = plt.subplots(figsize=(8, 5))
for reaction, label in reactions:
    energy, xs = mat.macroscopic_cross_section(reaction=reaction)
    ax.loglog(energy, xs, label=label)

ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Macroscopic Cross Section [1/cm]")
ax.set_title("Iron macroscopic cross sections")
ax.legend()
ax.grid(True, alpha=0.3)

from io import StringIO as _S
_b = _S(); plt.savefig(_b, format="svg", bbox_inches="tight"); print(_b.getvalue())
```

The cross section folds in the composition and density, so breeders and shields
can be compared as built. Tritium production in three breeders:

```python
breeders = {
    "FLiBe": yamc.Material(composition={"Li2BeF4": 1.0}, density=1.94),
    "lithium orthosilicate": yamc.Material(composition={"Li4SiO4": 1.0}, density=2.4),
    "lithium lead": yamc.Material(composition={"Pb": 0.83, "Li": 0.17}, density=9.4),
}
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for name, material in breeders.items():
    energy, xs = material.macroscopic_cross_section(reaction="H3-production")
    ax.loglog(energy, xs, label=name)
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Tritium production [1/cm]")
ax.legend()
fig.savefig("breeder_cross_sections.png", dpi=100)
```

![Tritium production in FLiBe, lithium orthosilicate and lithium lead](materials/breeder_cross_sections.png)

And neutron disappearance (MT 101, every reaction that absorbs the neutron) in
three shielding materials:

```python
pnnl = yamc.materials.pnnl
shields = {
    "concrete": pnnl["Concrete, Portland"],
    "polyethylene": pnnl["Polyethylene, Non-borated"],
    "tungsten": pnnl["Tungsten"],
}
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for name, material in shields.items():
    energy, xs = material.macroscopic_cross_section(reaction=101)
    ax.loglog(energy, xs, label=name)
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Neutron disappearance [1/cm]")
ax.legend()
fig.savefig("shield_cross_sections.png", dpi=100)
```

![Neutron disappearance in concrete, polyethylene and tungsten](materials/shield_cross_sections.png)

#### Temperature

Hotter nuclei move faster, which Doppler broadens each resonance: it is lower
and wider. The same steel at three temperatures, around the Fe56 resonance at
1.15 keV:

```python
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for temperature in [294, 600, 1200]:
    steel = pnnl.material("Steel, Stainless 316", temperature=temperature)
    energy, xs = steel.macroscopic_cross_section(reaction="(n,total)")
    ax.plot(energy, xs, label=f"{temperature} K")
ax.set_xlim(1.142e3, 1.160e3)
ax.set_ylim(0.0, 5.0)
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Total cross section [1/cm]")
ax.legend()
fig.savefig("temperature.png", dpi=100)
```

![Stainless steel total cross section at 294, 600 and 1200 K](materials/temperature.png)

### Mean free path

The mean free path of a neutron or a photon at a given energy (in eV) is
returned in cm.

<!-- doctest: skip -->
```python
mfp = mat.mean_free_path_neutron(14e6)  # 14 MeV
mfp = mat.mean_free_path_photon(1e6)    # 1 MeV
```

It is one over the total macroscopic cross section, how far the particle goes on
average before its next collision, and it sizes everything from a blanket's
thickness to a mesh's voxels. The neutron one reads
``yamc.neutron_cross_section_data`` and the photon one
``yamc.photon_cross_section_data``, each without needing the other. For
neutrons in the shields and the lithium lead above:

```python
import numpy as np

energies = np.geomspace(1e-2, 14.1e6, 200)
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for name, material in {**shields, "lithium lead": breeders["lithium lead"]}.items():
    mfp = [material.mean_free_path_neutron(energy) for energy in energies]
    ax.loglog(energies, mfp, label=name)
    print(f"{name}: {material.mean_free_path_neutron(14.06e6):.1f} cm at 14.06 MeV")
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Mean free path [cm]")
ax.legend()
fig.savefig("mean_free_path.png", dpi=100)
```

```text
concrete: 8.4 cm at 14.06 MeV
polyethylene: 9.3 cm at 14.06 MeV
tungsten: 2.9 cm at 14.06 MeV
lithium lead: 6.6 cm at 14.06 MeV
```

![Neutron mean free path in concrete, polyethylene, tungsten and lithium lead](materials/mean_free_path.png)

A shield that stops neutrons need not stop photons. The same materials for the
1.25 MeV average of the Co-60 lines:

```python
yamc.photon_cross_section_data = "endf-b8.1"

for name, material in {**shields, "lithium lead": breeders["lithium lead"]}.items():
    print(f"{name}: {material.mean_free_path_photon(1.25e6):.1f} cm at 1.25 MeV")
```

```text
concrete: 7.6 cm at 1.25 MeV
polyethylene: 16.6 cm at 1.25 MeV
tungsten: 0.9 cm at 1.25 MeV
lithium lead: 1.8 cm at 1.25 MeV
```

Uncollided particles fall by a factor of e per mean free path, so ``n`` of them
leave ``exp(-n)`` of a beam: a factor of a million takes 13.8, which is 12.9 cm
of tungsten here. That leaves out the scattered photons, so a real shield needs
more, and a transport run says how much.

It sizes a mesh too: voxels about one mean free path wide are fine enough to
follow the flux through a shield. When a run makes photons from neutrons, use
the neutron mean free path, since the photons are made where the neutrons go.

### Sampling

Monte Carlo transport works by sampling random distances and interactions. These methods expose that process for inspection or educational use.

<!-- doctest: skip -->
```python
# Sample a distance to the next collision (cm)
distance = mat.sample_distance_to_collision_neutron(energy=14e6, seed=42)
distance = mat.sample_distance_to_collision_photon(energy=1e6, seed=42)

# Sample what the particle interacts with
nuclide_name = mat.sample_interacting_nuclide_neutron(energy=14e6, seed=42)
element_symbol = mat.sample_interacting_element_photon(energy=1e6, seed=42)
```

A neutron interacts with a nucleus, so it samples a nuclide. A photon interacts
with an element's electrons and field, which are the same for all its isotopes,
so it samples an element.

### Transmutation

Materials can be transmuted standalone using a pre-computed multigroup flux spectrum, without running transport. This is useful when the flux is known from a prior simulation.

All the transmutation functionality in this section is also available in yamc's sister code [YANI](https://fusion-energy.github.io/yamc-and-yani/yani/), a smaller package for transmutation and activation without transport. Use ``import yani`` in place of ``import yamc``; its [usage guide](https://fusion-energy.github.io/yamc-and-yani/yani/usage/) covers schedules, spectra and results in more depth.

The example below uses a simple hand-specified 3-group spectrum so it can be read in isolation. In a real workflow the spectrum is usually obtained from a transport tally. See [Neutron and photon flux spectra](tallies.md#neutron-and-photon-flux-spectra) for how to score an energy-binned flux on a cell and feed ``results[tally].mean`` (scaled by the source strength) into ``transmute()``.

<!-- doctest: skip -->
```python
# Every irradiation needs neutron cross sections, and a run without them stops
# with an error naming this setting.
yamc.neutron_cross_section_data = "endf-b8.1"

# The transmutation network is assembled from the per-subsection sources.
yamc.transmutation_decay_data = "endf-b8.1"
yamc.transmutation_reactions = "endf-b8.1"
yamc.transmutation_fission_yields = "endf-b8.1"

material = yamc.materials.pnnl.material("Steel, Stainless 304", volume=1.0)  # cm3

# The spectrum rides on each irradiation pulse: a NeutronSource whose energy is
# a Histogram over the energy groups. The Histogram normalizes the shape, so a
# multigroup flux from a tally can be passed straight in; see "Neutron and
# photon flux spectra" for the full workflow. The pulse rate is the total flux
# magnitude [n/cm^2/s]; Cooldown is decay-only.
energy_groups = [1e-5, 0.625, 1e5, 1.41e7]   # 3 groups (eV, ascending); or a name like "CCFE-709"
multigroup_flux = [1e12, 5e12, 1e14]         # thermal, epithermal, fast

spectrum = yamc.NeutronSource(energy=yamc.sources.Histogram(energy_groups, multigroup_flux))
total_flux = sum(multigroup_flux)
schedule = yamc.PulseSchedule(
    [yamc.Pulse(rate=total_flux, duration=(1, "h"), source=spectrum) for _ in range(5)]  # 5h irradiation
    + [yamc.Cooldown(duration=(1, "h"))]                                                  # 1h cooling
)
results = material.transmute(schedule=schedule)

# results is a TransmutationResults. step_materials() gives one Material per
# state, the initial composition first, indexed as results.times.
for t, mat in zip(results.times, results.step_materials(material_id=material.id)):
    print(f"{t:.0f} s: {len(mat.nuclides)} nuclides")

# The end state on its own, without walking the steps.
final = results.get_final_material(material_id=material.id)
if final is not None:
    print(f"Final: {len(final.nuclides)} nuclides")
```

```text
0 s: 24 nuclides
3600 s: 180 nuclides
7200 s: 180 nuclides
10800 s: 180 nuclides
14400 s: 180 nuclides
18000 s: 180 nuclides
21600 s: 141 nuclides
Final: 141 nuclides
```

Parameters:
- ``schedule``: a ``PulseSchedule`` of ``Pulse`` / ``Cooldown`` steps. Each irradiation ``Pulse`` carries a duration (seconds, or a ``(value, unit)`` tuple), a ``rate`` (the total flux magnitude [n/cm²/s]), and a ``source``, which is a ``NeutronSource`` whose energy is a ``Histogram`` giving the multigroup spectrum (its boundaries may be a named group structure such as ``"CCFE-709"``). The source's position/direction are ignored (no transport runs). ``Cooldown`` is decay-only. Different pulses may carry different spectra.
The transmutation network is assembled from the configured per-subsection sources (``yamc.transmutation_decay_data``, ``yamc.transmutation_reactions``, ``yamc.transmutation_fission_yields``, and optionally ``yamc.transmutation_branch_ratios``).

#### Clearance

A transmuted material can be checked against the regulatory clearance,
exemption and disposal limits directly.
``clearance_index()`` divides each radionuclide's activity by its limit in a set
and sums the ratios; the material meets the limits when the sum is below the
set's threshold, normally 1. The sets cover the UK (EPR 2016, IRR 2017, and
the LLW and VLLW waste categories, which limit gross activity and so report
each limit's ratio in ``gross``), Germany (StrlSchV), the US (NRC 10 CFR 61, Fetter), the EU Basic Safety
Standards and IAEA GSR Part 3, and come from the
[radiological-material-clearance-finder](https://github.com/fusion-energy/radiological_material_clearance_finder)
crate, whose documentation describes each one and where its numbers come from.

The half-lives are the configured transmutation chain's, the same ones
``activity()`` and ``decay_heat()`` use. The composition is enough for the Bq/g
and Ci/m3 sets; only the total activity sets need ``material.volume``. Stable
isotopes have to stay in the material, since they are most of its mass and so
most of the Bq/g denominator.

<!-- doctest: skip -->
```python
if final is not None:
    result = final.clearance_index("UK_EPR16_out_of_scope")
    result.index        # float, sum of activity-to-limit ratios
    result.clearable    # bool, index below the set's threshold
    result.by_nuclide   # dict[str, float], each nuclide's ratio, largest first
    result.uncovered    # dict[str, float], activity no limit in the set covers
    print(result)       # a short report of the dominant nuclides

    indices = final.clearance_indices()   # dict[str, ClearanceResult], every set
    routes = [name for name, r in indices.items() if r.clearable]
```

```text
Steel, Stainless 304  UK_EPR16_out_of_scope: index 1.854e+10 of 1  [NOT CLEARABLE]
  nuclide        activity        limit    share
  Mn56          1.708e+10            1   92.1%
  Ni57          6.623e+06         0.01    3.6%
  Co58          5.884e+07          0.1    3.2%
  Mn54          8.083e+06          0.1    0.4%
  Cr49          6.587e+05         0.01    0.4%
  Al29          1.513e+05         0.01    0.1%
  Mg27          1.439e+05         0.01    0.1%
  V49           1.244e+05         0.01    0.1%
  V52           9.209e+04         0.01    0.0%
  Ni65          3.982e+06            1    0.0%
```

``metal=True`` applies the NRC's activated metal rows, ``apply_default_limit``
and ``exclude_daughters`` switch off the catch-all limit and the secular
equilibrium credit that some tables define, and ``uncovered_fraction`` is the
number to check before trusting a comfortable index.

#### Activity, decay heat and decay photons

A transmuted material provides the usual decay quantities directly. Each takes
``units=``: the total by default (Bq, W, photons/s), which needs ``volume``, or
a per-volume (``"Bq/cm3"``, ``"MW/m3"``) or per-mass (``"Bq/kg"``, ``"W/g"``)
unit, with SI prefixes, and the totals also take ``by_nuclide=True``.

<!-- doctest: skip -->
```python
if final is not None:
    print(f"{final.activity(units='Bq/g'):.3e} Bq/g")
    final.activity(units="kBq/kg")
    final.activity(units="TBq")                       # a total, needs volume
    print(f"{final.decay_heat(units='W/cm3'):.3e} W/cm3")
    print(f"{final.decay_heat(units='W/cm3', component='gamma'):.3e} W/cm3 of it gamma")
    print(f"{final.contact_dose(units='Sv/h'):.0f} Sv/h")
    energies, rates = final.decay_photon_spectrum(units="1/(s cm3)")   # photons/s/cm3
    for continuum in final.decay_photon_continua(units="1/(s eV cm3)"):
        print(continuum.nuclide, continuum.emission_rate)   # photons/s/cm3, none in this steel
```

```text
1.727e+10 Bq/g
5.561e-02 W/cm3
3.728e-02 W/cm3 of it gamma
7090 Sv/h
```

``component`` splits decay heat into the recoverable-heat components the
decay data gives (``"beta"``, ``"gamma"`` or ``"alpha"``): the gamma heat is the
part that leaves a thin component, while the beta and alpha heat stay where they
are made. It raises if a nuclide making decay heat carries no split, rather than
understating the component by that nuclide's share.

``decay_photon_spectrum()`` gives the discrete lines. Part of some decay spectra
is given as a density over energy instead: the spontaneous-fission photons of an
actinide, or the whole emission of a nuclide far from stability whose lines were
never measured. ``decay_photon_continua()`` returns those, one
``PhotonContinuum`` per nuclide and continuum, each with its own ``energies``,
``rates`` per eV, ``interpolation`` law and ``emission_rate`` (the integral).
Their rates are per eV, so they cannot be added to the line rates; a material
with no continuum returns an empty list.

#### Repeated calls, and letting the data go

``transmute()`` loads the cross sections it needs into the material and keeps
them there, so calling it again on the same material does no file reading at all.
On a steel against ENDF/B-VIII.1 that is 1.8 s of a 2.3 s call. The composition is
not modified.

This helps when a material is transmuted more than once. It hurts in a sweep over
thousands of distinct compositions, where every material would hold its nuclides' data, a few dozen for a pure metal and up to a couple of hundred for a steel, for as long as it lives.
``release_nuclear_data()`` drops it. The material stays usable, and the next call
that needs the data loads it again.

<!-- doctest: skip -->
```python
for composition in many_compositions:
    scan_mat = yamc.Material(composition=composition, density=7.9)
    scan_mat.transmute(schedule=schedule)
    scan_mat.release_nuclear_data()
```

#### Many materials at once

``yamc.transmute()`` is the plural of ``Material.transmute()``, for the cells of a
mesh from a transport run, a component broken into regions, or a sweep over
compositions. Each material gets exactly the answer its own ``transmute()``
would give, and the result is one ``TransmutationResults`` keyed by each
material's ``id``. The chain is read once, each nuclide's cross sections are
decoded once and shared, and a multigroup collapse runs once for every distinct
combination of spectrum, composition, temperature, loaded nuclide data and
shielding, before the materials are solved in parallel.

<!-- doctest: skip -->
```python
cells = [
    yamc.Material(composition={"Fe": 1.0}, density=7.874, id=i + 1, volume=1.0)
    for i in range(3)
]
cell_fluxes = [1e14, 5e13, 1e13]   # each cell's flux magnitude [n/cm^2/s]
schedules = [
    yamc.PulseSchedule([
        yamc.Pulse(rate=flux, duration=(1, "a"), source=spectrum),
        yamc.Cooldown(duration=(1, "d")),
    ])
    for flux in cell_fluxes
]
many = yamc.transmute(cells, schedules)

many.get_final_material(material_id=2)
many.get_source_rates(material_id=2)   # that cell's flux magnitude, indexed as times
many.collapse_reuse                    # {"performed": ..., "requested": 3}
```

Give one schedule for every material or one per material, in the same order.
The schedules may differ in their spectra and rates but must share one
timeline, the same durations with irradiation on the same steps. The ids must
be distinct. ``data_uncertainty``, ``self_shielding_shape`` and
``self_shielding_chord`` apply to every material as ``Material.transmute()``
applies them to one. ``collapse_reuse`` reports the collapses actually run
against one per distinct spectrum per material. Above, the three cells share
one spectrum and one composition, so they share one collapse whenever they also
load the same products: a product's cross sections are loaded only once it
crosses ``product_threshold`` over the material's own schedule, so cells whose
fluxes differ enough can load different products and need a collapse each.

#### Resonance self-shielding

The spectrum handed to ``transmute()`` is the flux outside the material. Inside
a lump the flux is depressed at the energies where the material's own total cross
section is large, so a resonance absorber shields itself and its reaction rates
come out lower than a dilute fold predicts.

Give ``transmute()`` a lump size and that depression is computed and applied:

<!-- doctest: skip -->
```python
results = material.transmute(
    schedule=schedule,
    self_shielding_shape=yamc.shapes.FoilLump(thickness=0.1),   # cm
)
```

The five shapes live in ``yamc.shapes``. The shape decides how much surface a
volume hides behind, since the mean chord is ``4V/S``.
``SphereLump()`` and ``CubeLump()`` take no arguments because
``Material(volume=...)`` already fixes them; ``FoilLump(thickness=)``,
``CylinderLump(radius=)`` and ``WireLump(radius=)`` carry the one dimension a
volume cannot imply. A sphere has the least surface for its volume, so it has the
longest chord and shields more than any other shape of the same size. That makes it
an upper bound, not a safe default, so there is no default shape.

``self_shielding_chord`` takes the mean chord ``4V/S`` in cm directly, for a lump
none of the five shapes describes. Give one or the other, not both.

Omit both and nothing is shielded: the rates are bit-identical to a run without
the argument, and no shape is inferred from a geometry this material does not
have.

The flux inside the lump comes from a slowing-down solve, which assumes nothing
about resonances being narrow, and it matches an infinite-medium Monte Carlo of
the same problem: the W186(n,gamma) group factor over 15 to 25 eV at a 1 cm chord
of tungsten metal is 0.079 against 0.074. The cheaper narrow-resonance
approximation is not offered, because whether it holds depends on the field and
the composition, which a caller cannot judge up front.

``get_self_shielding_info`` reports what was done, and is present for every
material a ``transmute()`` call solved, shielded or not:

<!-- doctest: skip -->
```python
shielding = results.get_self_shielding_info(material_id=material.id)
if shielding is not None:
    shielding["method"]            # how the depression was computed
    shielding["chord_cm"]          # None if the run was dilute
    shielding["shielded"]          # nuclides the correction reached
    shielding["not_shielded"]      # the ones it did not, and why
    shielding["strongest_factor"]  # smallest factor any group average was scaled by
```

A ``strongest_factor`` of ``1.0`` means the run shielded nothing in practice.
That is not the same as not having tried.

A dilute run fills ``would_shield`` instead: the nuclides whose own resonances
are structured enough to have suppressed a reaction, each mapped to how strongly.
It is an indicator, not a correction and not a bound. It is computed from the one
reaction and that nuclide's own density, with no geometry in it, so it can sit
either side of the real factor: a lump thinner than a centimetre of chord shields
less, and a material whose other nuclides dominate the total at the resonance dips
the flux further. On the FNS tungsten foil it reads 0.634 for W186, where the
slowing-down correction on the same foil and spectrum gives 0.730. It warns that
the answer may be high and that the nuclide is a resonance absorber. Read the size
of the effect off a shielded run.

#### Nuclear-data uncertainty

Pass a ``DataUncertainty`` and every nuclide density comes back with a standard
deviation beside it:

<!-- doctest: skip -->
```python
results = material.transmute(
    schedule=schedule,
    data_uncertainty=yamc.DataUncertainty(seed=42),
)

mid = material.id
# Both answer None for a nuclide, material or step the run does not have, so a
# real script checks rather than formatting None into the output.
mean = results.get_nuclide_density(material_id=mid, nuclide="Mn56", step=1)
sigma = results.get_nuclide_uncertainty(material_id=mid, nuclide="Mn56", step=1)
if mean is not None and sigma is not None:
    print(f"Mn56: {mean:.3e} +/- {sigma:.3e}  ({100 * sigma / mean:.1f}%)")
```

```text
Mn56: 7.663e-10 +/- 1.949e-11  (2.5%)
```

Each sample redraws the inputs listed under [Choosing what to
perturb](#choosing-what-to-perturb) from their stated uncertainties: the
activation cross sections from their ENDF MF=33 covariance and their resonance
parameters where the library carries them; the half-lives, decay energies,
decay photon lines and decay branching ratios from the decay data's own standard
deviations; the fission yields from theirs; the isomeric splits from MF=40; the
flux from the error you give it; and, on
[Model.simulate_transmutation()](simulate_transmutation.md), the
transport-tallied rates from their per-history covariance. On the spectrum calls
the drawn cross sections are folded against this material's own spectrum. On
``Model.simulate_transmutation`` they are carried through the transport instead,
so each sample's rates are the ones its own data would give, flux included. The
schedule is re-solved with the drawn rates, branching, flux and half-lives, and
the drawn decay energies are applied where decay heat is evaluated. That is
exact to all orders in the matrix exponential: nothing is linearized, and the
solver itself is untouched, only its input changes.

``DataUncertainty(seed=...)`` is reproducible. A nuclide's cross-section,
half-life, decay-branching, decay-energy, decay-photon, fission-yield and
isomeric-branching draws in a given sample are a pure function of
``(seed, sample, nuclide)``, shared by every material of the run. The exception
is nuclides that an applied cross-material covariance links (see [What it does
not cover](#what-it-does-not-cover)): they are drawn jointly, so their
cross-section draws differ between a run with and without the partner. The flux
draw is a function of ``(seed, sample, spectrum)``, the spectrum's place among
the schedule's spectra. The statistical draw is keyed on
``(seed, sample, material)``, the material by its place in the geometry rather
than its id, and made jointly over the material's tallied rates,
so adding or removing a tallied rate changes the draws of the others, while
different materials, whose tallies are separate estimates, draw independently.
The flux draw carries no material key: it is keyed on the spectrum's place in
each material's own schedule, so on a multi-material ``transmute()`` the
materials whose schedules put a spectrum in the same place draw identical flux
deviates. Their flux errors are then fully correlated, which is right for one
shared tally and wrong for separately tallied cells. In every case the same seed
gives the same answer whatever the sample count or iteration order.

``DataUncertainty(convergence=...)`` sets how many samples run. It is the target
for each sigma's standard error relative to the sigma, 0.05 by default, judged at
every step on each nuclide density within 1e-6 of that step's largest and on the
total activity, decay heat and decay photon line rate. The standard error
carries the sample kurtosis, so a skewed output needs more samples than a
Gaussian one. Leave ``samples`` unset and the solver adds samples 64 at a time
until every one of those sigmas meets the target, running at least 128 and at
most 1024. A run the cap stops sets ``hit_cap`` in the report, and
``unconverged`` lists every output, nuclide and step that missed. Ctrl-C stops
a run at the end of the 64 samples it is solving and returns results built from
those done, with ``stopped_early`` set in the report. On
``Model.simulate_transmutation(method="independent")`` with the
``cross_sections`` source on, the count is fixed before the transport, which
carries every sample: ``samples``, or 256 at the default target. Every sample is solved, and whatever missed the
target is reported the same way. Setting ``samples`` bounds cost or reproduces a
specific run; ``convergence`` is the accuracy dial.

Omitting the argument costs nothing. No covariance is read from disk, no matrix
is folded or factorized, and the inventories are bit-identical.

##### Choosing what to perturb

Ten sources can be perturbed, and by default every one that applies to the call
is:

<!-- doctest: skip -->
```python
yamc.DataUncertainty.available_sources()
# ['cross_sections', 'flux_spectrum', 'half_life', 'decay_branching',
#  'statistical', 'decay_energy', 'decay_photon_lines', 'fission_yield',
#  'isomer_branching', 'composition']

# isolate one contribution
xs_only = yamc.DataUncertainty(seed=42, sources=["cross_sections"])
```

- ``cross_sections``: the activation cross sections, from the evaluation's MF=33
  covariance. Where a nuclide's data folder carries its resonance parameters
  (MF=2 and MF=32, ``resonance_parameters.arrow``, in the published libraries),
  each sample draws the parameters themselves, rebuilds the resonance range's
  cross sections from the draw and Doppler broadens the change, so that range's
  uncertainty is exact in the parameters rather than first order. A nuclide
  whose parameters cannot be sampled keeps the first-order MF=32 rows of
  ``covariance.arrow``, and the report's ``resonance_parameters`` says which
  and why. On the spectrum calls a sample's cross sections are folded against
  the spectrum the rates are collapsed with. On
  ``Model.simulate_transmutation(method="independent")`` nothing is folded: the
  one transport carries a likelihood-ratio weight per sample, as
  ``simulate_transport(data_uncertainty=...)`` does, and tallies every
  reaction rate, isomeric partial, fission-yield weight and flux bin once per
  sample under that sample's cross sections and resonance parameters. A sample's
  rates are then those its own data would give, flux included: a stronger
  resonance deepens its own self-shielding dip, and a perturbed scatterer moves
  every rate it shapes. The report's ``flux_response`` reads
  ``"replica_weights"`` there (``"supplied"`` on the spectrum calls), and
  ``transport_replicas`` gives the count. With
  [the coupled method](simulate_transmutation.md#uncertainty-with-the-coupled-method)
  each replica's transports read nuclear data with that replica's draw applied
  instead, and this source needs ``statistical`` beside it.
- ``flux_spectrum``: the error on the spectrum you supplied, described below.
  The spectrum calls (``Material.transmute`` and ``yamc.transmute``) only. It
  moves every rate collapsed from the spectrum's groups, and every isomeric
  split and ``(n,n')`` channel with the groups its states are produced in. A
  rate it cannot move is named in ``flux_rates_without_terms``, a gap.
- ``half_life``: each reachable unstable nuclide's half-life, from the decay
  data's standard deviation on it. A sample's half-lives are used in its solve
  and again in the activity, decay heat and dose evaluated from its inventory.
  That keeps a saturated activity (``lambda N = R``) insensitive to its own
  half-life, where using the nominal value in either place would hand it the
  density's whole spread. A decay photon ``PulseSchedule.time_correct_tally``
  applies it, and ``decay_photon_lines`` (below), and no other source.
- ``decay_branching``: the decay branching ratios of each reachable parent with
  two or more modes and a stated sigma, however many modes it has. Each draw
  keeps the parent's total and every ratio between zero and it, and each mode
  takes its evaluated ratio as its mean and its stated sigma as its standard
  deviation, so a small branch with a large relative sigma is drawn skewed
  rather than held. A mode is held only when its stated sigma is one no ratio
  with that mean can have, or it states none and is not the complement of the
  rest. The report names every parent held whole
  (``no_decay_branching_uncertainty``, ``decay_branchings_too_wide``) or drawn
  short of its stated sigmas (``decay_branchings_partly_held``,
  ``decay_branchings_sigma_adjusted``). Only the inventory moves: a drawn
  parent's lines and decay energy per decay follow its nominal branching.
- ``composition``: every component of the material given as a
  [``Range``](#composition-ranges), drawn uniformly over it and independently of
  the others, with the balance taking up the change. Only a range you give is
  drawn; natural abundances and the density never are. It applies to
  ``Material.transmute()`` without self-shielding and to
  ``Model.simulate_transmutation(method="coupled")``, which transports every
  replica on its own composition. A self-shielded solve, ``method="independent"``
  and a shutdown dose take their reaction rates at one composition, so they raise
  for a material with ranges unless ``sources`` leaves ``composition`` out, which
  holds it at the middle of its ranges.
- ``statistical``: the Monte Carlo uncertainty of transport-tallied reaction
  rates, from their per-history covariance, so rates scored by the same
  histories move together.
  [Model.simulate_transmutation()](simulate_transmutation.md) only. With
  [the coupled method](simulate_transmutation.md#uncertainty-with-the-coupled-method)
  it gives each replica its own transport seed instead.
- ``decay_energy``: each nuclide's mean decay energy, from the sigmas the decay
  data gives its recoverable-heat components (beta, gamma, alpha), or from the
  total's sigma where no component carries one. The evaluation
  states no correlation between the components, so they are drawn as
  independent and the total's sigma is taken as their quadrature sum. With
  ``decay_photon_lines`` on, as it is by default, the gamma part follows each
  sample's drawn photon lines instead, and the beta and alpha parts keep these
  draws. A decay energy never enters the solve, so this moves decay heat and
  nothing else.
- ``decay_photon_lines``: each decay photon spectrum's normalisation (FD for
  lines, FC for a continuum), one draw per spectrum shared by all its lines, and
  each line's own intensity (dRI) and energy (dER), from the decay data's
  MT=457 sigmas. It moves the decay photon spectrum, the contact dose and,
  through the gamma decay energy, the decay heat; no photon enters the solve.
  The decay data does not state how a nuclide's photon intensities correlate
  beyond the shared normalisation, so each photon output is given at both
  ends: ``standard_deviation`` takes them independent and ``standard_deviation_correlated`` fully
  correlated.
- ``fission_yield``: each fissioning parent's independent yields (MT=454), from
  the sigma the evaluation states on each, drawn on the tape's own products and
  summed onto the chain's the way the converter summed the nominal yields. No
  evaluation states a correlation between yields, so each is drawn
  independently and a draw's yields are not renormalised. It needs a chain
  carrying the evaluated yields (``fission_yields/evaluated_yields.arrow``);
  without them every parent is listed under ``no_fission_yield_uncertainty``.
- ``isomer_branching``: the isomeric split of every reachable reaction whose
  evaluation states the MF=40 covariance of its final states' production (the
  branching subsection's ``branching_covariance.arrow``). Each state's
  production is drawn on the covariance's own grid, folded against the same
  spectrum as the nominal split, and the split remade from the draw. Where the
  list names its ground state only the shares move, and the reaction total
  stays the cross sections' own, so the total's uncertainty is not counted
  twice. An isomer listed alone, and every ``(n,n')`` isomer, is made at its
  drawn production, so its MF=40 sigma replaces the MF=33 sigma of its reaction
  that it carries under ``cross_sections`` alone, and can be the smaller. On
  ``Model.simulate_transmutation(method="independent")`` the transport scores
  each stated state's production on its covariance intervals, once per sample
  under the replica weights, and each sample re-splits the tallied partials
  from its draw. With
  [the coupled method](simulate_transmutation.md#uncertainty-with-the-coupled-method)
  every step of a replica tallies its partials on production curves that carry the replica's draw.

A call ignores the sources that do not apply to it, and ``sources`` in the report
below lists the ones that did.

Restricting ``sources`` isolates one contribution, so the growth of the inventory
sigma as a source is added can be measured directly. Naming a source this build
cannot perturb raises an error instead of being ignored, so a source that is not
implemented yet cannot look like one that contributed nothing.

``flux_spectrum`` propagates the error bar on the spectrum you supplied, which
means the pulse has to carry one. ``Pulse(flux_standard_deviation=...)`` takes the per-bin
standard deviation, in the same units and the same order as the ``Histogram``
values; from a yamc run that is ``results[tally].standard_deviation``, scaled by
whatever factor the mean was. The error is taken relative to the ``Histogram``
values as given, so a mean multiplied by the source strength beside an unscaled
standard deviation reads a flux error smaller by that factor, and nothing flags
it.

<!-- doctest: skip -->
```python
pulse = yamc.Pulse(
    rate=total_flux,
    duration=(1, "h"),
    source=spectrum,
    flux_standard_deviation=flux_sigma,   # per bin, same order as the Histogram values
)
```

A per-bin sigma treats the bins as independent, and the bins of a Monte Carlo
tally are not: the same histories score them, so they move together, and their
standard deviations alone understate the error of every rate that sums over a
band. ``Pulse(flux_covariance=...)`` takes the full covariance of the
``Histogram`` values instead, in the square of their units, which a tally built
with ``Tally(covariance=True)`` reports as ``results[tally].covariance``. It
scales with the square of the factor the mean was scaled by: a mean multiplied by
the source strength ``S`` needs the covariance multiplied by ``S**2``. Give one or
the other.

Omitting both is the common case: a spectrum taken from a published reference set
carries no stated error. The ``flux_spectrum`` source then contributes nothing and
says so in the report's ``spectra_without_flux_sigma``, rather than reading as a
flux known exactly.

##### Where the uncertainty comes from

``DataUncertainty(attribution=True)`` also says which source and which
evaluation a nuclide's spread comes from, read with
``get_uncertainty_breakdown``. It is off by default because it costs further
solves, one ensemble per source and one deterministic solve per contributor,
and it changes none of the numbers the run otherwise reports.

<!-- doctest: skip -->
```python
attributed = material.transmute(
    schedule=schedule,
    data_uncertainty=yamc.DataUncertainty(seed=42, attribution=True),
)
breakdown = attributed.get_uncertainty_breakdown(material_id=mid, nuclide="Mn56", step=1)
if breakdown is not None:          # None unless attribution=True
    breakdown["variance"]          # the total, the square of get_nuclide_uncertainty
    breakdown["by_source"]         # each source alone, resampled; these sum to the total
    breakdown["unattributed"]      # what that sum leaves: interaction and sampling noise
    breakdown["contributors"]      # [(source, nuclide, reaction, variance)], largest first
```

``by_source`` resamples each source on its own, so it says how much of the
spread is statistical and how much is each kind of nuclear data; the sources
are independent and their variances add. ``contributors`` is first order and
names the evaluation to look at: within the cross sections a nuclide's whole
evaluation has a ``reaction`` of ``None`` and each channel alone names its
reaction, and a half-life or a decay branching has ``None`` too. The
total stays the resampled one.
With [the coupled method](simulate_transmutation.md#uncertainty-with-the-coupled-method)
each ``by_source`` entry is a coupled ensemble of its own, and there are no
``contributors``.

##### How a sample is drawn

A nuclide's cross sections are drawn once per sample, over the cells of its
covariance (each reaction's energy intervals), and every spectrum, step and
channel reads its rate off that one draw. The relative cells are a multivariate
lognormal with mean one and the evaluation's own covariance, drawn through the
``ln(1 + C)`` transform, so each cell keeps its stated variance and its stated
correlations with the others, and every perturbed cross section is positive. A
rate is linear in the cross section, so a channel's rate is its nominal rate
plus its partial rates times the cells' changes, which is exact rather than a
linearization. Two fully correlated cells with different sigmas, or an
anticorrelation with ``1 + C <= 0``, have no lognormal with that covariance; the
nearest one is drawn and the nuclide is named in ``lognormal_not_carried``,
which describes the distribution rather than a defect of the data and is not a
gap. Cells stated in barns (LB=0) and short-range ones (LB=8) are drawn as
Gaussians, so a rate read off them, or off a channel that subtracts reactions,
can come out negative; it is set to zero and counted in ``rates_floored``,
beside ``rates_sampled``. For a cell whose relative sigma approaches or exceeds 1
the lognormal is heavy-tailed, so an ensemble of the size the run stops at (at
most 1024) tends to report a sigma below the stated one. The standard error the
stopping rule judges carries the sample kurtosis, which slows the run down on
such a tail, but a tail no sample has reached yet does not show in it.

A half-life or decay energy is multiplied by a lognormal factor of the same
kind, with mean one and variance equal to its squared relative sigma, drawn per
nuclide (for decay energy, per beta, gamma and alpha component, or on the total
where no component carries a sigma). The decay data states an expected value and
a standard deviation and no correlation, so each draw keeps exactly what the
evaluation states and cannot go negative, and there is no floor. A decay photon
``time_correct_tally`` draws its half-lives the same way. A sigma no draw can
carry, one stated on a decay energy of zero or one that is not finite, is held at
nominal and listed in ``half_life_uncertainty_not_carried`` or
``decay_energy_uncertainty_not_carried``.

A flux bin is scaled by a lognormal factor with mean one too: bin by bin from
``flux_standard_deviation``, or through the same ``ln(1 + C)`` transform from
``flux_covariance``, where a covariance no lognormal carries is drawn at the
nearest one and named in ``flux_lognormal_not_carried``. No flux bin is floored.
The tallied rates of the ``statistical`` source are drawn from a Gaussian on
their per-history covariance, since that carries the correlations between rates
scored by the same histories. A tallied rate drawn below zero is set to zero and
counted in ``statistical_floored``, beside ``statistical_sampled``. A count well
above zero says the sigma is a large enough share of the value that a Gaussian
no longer describes it.

A parent's decay branching ratios sum to a fixed total, so the deviations of a
draw sum to zero. Of the zero-sum covariances that realise every stated sigma,
the draw takes the one of largest entropy, which assumes no correlation the sum
rule does not force (for two or three modes it is the only one); where the
largest sigma exceeds the sum of the others', that mode is drawn at their sum.
Every moving mode but one is a logit-normal on ``[0, T]``, ``T`` the parent's
total, fitted so that its mean and standard deviation are the evaluated ratio
and its sigma, and the modes are coupled through a Gaussian copula that carries
the target covariance. The last mode is their complement, which keeps the
total. A draw whose complement would fall below zero is pulled back towards
nominal and counted in ``decay_branchings_floored``, beside
``decay_branchings_sampled``.

Evaluated covariance matrices are not always positive semi-definite, and one
that is not has no square root to sample from. The repair is on the correlation
matrix of a nuclide's cells with a positive stated variance: it is replaced by
the nearest correlation matrix and scaled back by the evaluated sigmas, so every
cell is sampled at its evaluated sigma exactly and only the correlations move,
by as little as a positive semi-definite matrix allows. A cell stated with a
negative variance, or with a zero one and a covariance to another cell, has no
correlation to keep and is held at nominal. A channel that folds several cells
reads their correlations, so its sigma can still move, either way. A matrix
counts as repaired when that correlation matrix has an eigenvalue below ``-m *
1e-12`` (``m`` the number of cells with a positive stated variance), or when a
cell is stated with a negative variance, or with a zero one and a covariance to
another cell. Judged on the correlation matrix, the round-off of the
eigendecomposition is on each cell's own scale, so a PSD matrix that comes back
a few ulps negative is not a repair, and a cell with a huge variance cannot hide
a real repair among the others. ``covariance_repaired`` lists the distinct
nuclides, not a count over spectra, with a repaired channel a draw can move (a
positive rate on a spectrum the schedule irradiates with), and any makes
``has_gaps`` true. The report covers the nuclides the material can populate: the
fold takes every chain nuclide with data, which from almost any composition is
the chain's whole closure, so a nuclide is reported only when an upper bound on
its density over the schedule, at nominal rates, reaches the solver's floor of
``1e-30`` atoms/b-cm. One the bound leaves out cannot move any nominal density
by as much as that floor, but a replica's rates on a wide channel can sit orders
above nominal, so the repaired nuclides outside the bound with a channel a draw
can move are named in ``covariance_repaired_outside_bound``, and any of those
makes ``has_gaps`` true as well, since the bound says nothing about a replica.
``covariance_repairs`` gives one entry per repaired populated nuclide and
spectrum, including repairs no draw can move, with ``lambda_min`` (the most
negative eigenvalue of the cells' correlation matrix before the repair),
``largest_correlation_change`` and ``correlation_frobenius_change`` (how far
that correlation matrix moved), ``cells``, ``held_cells``, ``converged`` and,
per channel, ``evaluated_variance`` (the folded diagonal as stated, which can be
negative), ``evaluated_sigma`` (``None`` for a negative variance) and
``sampled_sigma``. ``worst_sigma_change`` is the largest ``|sampled / evaluated
sigma - 1|`` over the repaired channels a draw can move, and
``rate_weighted_sigma_change`` is the weighted mean of each channel's own
``|sampled / evaluated sigma - 1|`` over every sampled channel of a populated
nuclide, each weighted by its rate at unit flux times its spectrum's fluence in
the schedule times its parent's initial density. The weight is on each channel's
change, not on its sigma, so a wide channel with a small rate cannot drown out a
repair on the channels that carry the reactions. The initial density makes it a
measure of first-generation reactions: a nuclide the material starts without
carries no weight, and its repairs show in ``worst_sigma_change`` and
``covariance_repairs`` instead. The sampled sigma is read off the factorization
for every matrix, so on a matrix that needed no repair the decomposition's
round-off shows here as it is, far below any real repair. Either headline can be
``float('inf')`` when a repair gives spread to a channel stated with none, and
strict JSON does not accept that.

``sigma_at_least_one`` and ``sigma_at_least_ten`` name the sampled channels,
keyed ``"Nuclide (n,x)"``, of populated nuclides with a positive rate on a
spectrum the schedule irradiates with, whose folded relative sigma as evaluated
is at least one or ten. At that width the spread depends on the lognormal chosen to carry
the evaluation's two moments, not on the evaluation alone.
``sigma_at_least_one_outside_bound`` does the same for the nuclides outside the
populated bound, since a replica's draw on exactly such a channel can sit orders
above nominal and populate the nuclide; the ten-or-more subset reads off its
values. They are not a gap.

##### What it does not cover

Every input below is held at its evaluated or nominal value in every sample, or
drawn without a correlation the data states. Some carry published uncertainties
the converted data does not hold yet, some have none to read, and some are a
property of the model rather than of the data. Most leave a term out of the
reported spread, so the sigma is too small by it. Some can go either way:
self-shielding and, on the spectrum calls, the flux's response to the data,
because holding them also removes a feedback that narrows the spread, and the
dropped correlations, because a missing correlation can raise or lower the sigma
of a sum. Each item says which way it goes, and where.

- **Decay branching ratios the draw holds.** A mode whose stated sigma no
  ratio with its mean can have, a mode stating no sigma that is not the
  complement of the rest, and a parent with no sigma at all are held at their
  evaluated ratios, and each is listed in the report under the reason. A drawn
  parent's per-decay emission, its lines and decay energy, stays that of the
  nominal scheme. The sigma is read from the decay data's
  ``branching_ratio_uncertainty`` column, so a library converted before that
  column existed carries none and lists its parents under
  ``no_decay_branching_uncertainty``.
- **Fission yield correlations.** The ``fission_yield`` source draws each
  stated yield independently, since no evaluation publishes a correlation
  between yields, and does not renormalise a draw's yields to the nominal
  total. A parent whose tape yields do not sum back to the chain's
  (``fission_yields_mapping_mismatch``) is held. On the spectrum calls the
  weights that combine a nuclide's yield sets by incident energy come from the
  nominal spectrum in every sample; on ``Model.simulate_transmutation`` each
  sample's are tallied under its own data.
- **Isomeric branching without MF=40.** The ``isomer_branching`` source draws
  the split between a product's ground and metastable states where the
  evaluation states MF=40. A split with no MF=40 on any of its states is held
  and listed in ``no_isomer_branching_uncertainty``, and MF=40 blocks that
  cannot be used are counted per parent in ``isomer_branching_blocks_not_used``.
  ENDF/B-VIII.1, FENDL-3.2d and TENDL state no correlation in MF=40 between a
  product's states, or with the reaction's MF=33, so the split's uncertainty is
  only partly stated ([Covariance is presence, not
  coverage](nuclear_data_libraries.md#covariance-is-presence-not-coverage)).
  With ``transmutation_branch_ratios`` configured, the ``(n,n')`` channels the
  overlay adds to reach a metastable state, In115 to In115m among them, come
  from its MF=10 partials with no group-averaged cross section behind them. On
  the spectrum calls their cross-section covariance is MT=4's, weighted as MT=4
  while their rate is the metastable production, so a relative MT=4 block lists
  them in ``partials_above_rate``, where the sigma is overstated.
- **Resonance-parameter covariance (MF=32) neither sampled nor written.** Many
  evaluations keep the resolved-resonance uncertainty on capture, elastic and
  fission in MF=32 and leave MF=33 at zero over that range, which reaches down
  to thermal. Where the data folder carries the resonance parameters, the
  ``cross_sections`` source samples them exactly; otherwise the converter's
  first-order MF=32 rows in ``covariance.arrow`` are folded. What is left held
  is a range whose formalism is not reconstructed, and data converted before
  either was written, on which a product made by capture at thermal or
  resonance energies draws little or none of its cross section's uncertainty.
  ENDF/B-VIII.1 W186 is the example: its resonance parameters carry about 1.5%
  on capture below 10 keV, where its MF=33 gives zero, so with MF=33 alone the
  nuclide is still listed under ``perturbed`` and the gap shows in that
  channel's ``rate_fraction_covered``, which counts only rate from energies
  with a nonzero stated variance: W186 ``(n,gamma)`` reads about 0.07 on a
  fusion spectrum.
- **MF=33 blocks that are not used.** What is folded is each reaction's own
  MF=33 blocks, including those whose ``MAT1`` names the evaluation itself, and
  four more kinds. A lumped reaction (MT=851 to 870) with one component is that
  component; with several, a component with no covariance of its own takes the
  lump's relative perturbation, so the components move together and their sum
  moves as the lump states. Tungsten's ``(n,2n)``, the channel behind most of a
  tungsten first wall's decay heat, is one: ENDF/B-VIII.1, JEFF-4.0 and
  FENDL-3.2d give its covariance only lumped with ``(n,2np)``. A level sum with
  no covariance of its own is derived from its levels, each reading its own
  blocks or its lump's, so W186 ``(n,p)`` reads MT=855, the sum of MT=600 and
  MT=649. An LTY=0 NC block's reaction gets the covariance derived from the
  reactions it names (ENDF/B-VIII.1 O16 ``(n,p)`` is stated only that way). A
  block correlating two evaluations the run both holds is applied and counted in
  ``applied_cross_material``, and its two nuclides are drawn jointly, one draw
  per sample shared by every material: the neutron standards, ENDF/B-VIII.1 U235
  fission with U238 fission and capture, Pu239 fission, Au197 capture and Li6
  ``(n,t)``. Where the covariance stated between them is not admissible beside
  each one's own, the closest admissible one is drawn and the group is named in
  ``cross_material_adjusted``, a gap. Four kinds are left out. A block
  correlating with an evaluation the run does not hold, or where one of the two
  reactions has no relative covariance to correlate, is skipped and counted in
  ``skipped_cross_material``, and so is a block whose partner is not a cross
  section (``XMF1`` other than 0 or 3, ``skipped_other_file``). NC blocks that
  cannot be derived (LTY 1 to 4, or an LTY=0 block that fails, counted in
  ``skipped_nc``) are skipped, so a reaction whose covariance is given only that
  way draws none. A lump stated only in barns (an absolute or short-range block)
  says nothing of how its sum splits, so it is not given to its components and
  is listed in ``lumped_covariance_not_assignable``; no published library has
  one. Blocks on partial levels (MT=600 to 849 and 875 to 891) are folded where
  an NC block or a level sum names them, and are otherwise neither used nor
  counted, since the chain drives the total and has no rate for a level alone. A
  nuclide whose only blocks are of the skipped kinds is listed under
  ``no_covariance_data``, and a channel missing its covariance shows in
  ``rate_fraction_covered`` and a lower ``rate_fraction_covered_total``.
- **Self-shielding.** With ``self_shielding_shape`` or ``self_shielding_chord``
  set, every sample uses the flux depression computed from the evaluated cross
  sections, and that pulls two ways. A perturbed capture cross section neither
  deepens nor relieves its own dip, and that feedback narrows the spread, since
  a larger capture then absorbs from a smaller flux. The elastic and total
  covariance never reaches the depression either, and that term widens the
  spread where the evaluation states a resonance-range elastic uncertainty.
  Which wins depends on the evaluation. For Au197 capture in a 0.1 mm foil under
  a 1/E spectrum on VITAMIN-J-175, ENDF/B-VIII.1 states no such elastic
  uncertainty, and the held sigma is too large: 1.70% held against 0.96% with
  the feedback. TENDL-2017 states one, and there the held sigma is too small:
  5.34% held against 6.07% with the feedback and the elastic term together.
  Those figures fold the shielded partial rates, as the covariance fold does:
  on a self-shielded run the partials come from the same shielded flux as the
  rate they are divided by.
- **The flux's response to the data, on the spectrum calls.** In
  ``Material.transmute`` and ``yamc.transmute`` the flux is your input, and a
  perturbed cross section does not change it. The term left out is the flux's
  response to each perturbed channel, which grows with how much that channel
  shapes the flux. It is negligible for a trace nuclide or a weak channel, and
  not for a material that shapes its own flux or for the main constituents of a
  shield. A larger Li6(n,t) cross section in a breeder depresses the flux it
  sees, the same narrowing feedback as self-shielding, so holding the flux
  overstates that rate's sigma. A shield's cross sections move the flux of every
  product behind it, however trace, and leaving that out understates those
  products' sigmas. Elastic scattering, which shapes the flux without
  transmuting anything, is not drawn on these calls at all.
  ``Model.simulate_transmutation`` carries all of this, elastic scattering
  included: with ``method="independent"`` its transport's replica weights move
  the flux with each sample's cross sections, and with ``method="coupled"``
  each replica is transported on its own drawn data.
- **Decay photon spectrum covariance and continuum shape.** The
  ``decay_photon_lines`` source draws each spectrum's normalisation and each
  line's intensity and energy. MT=457 can also state a covariance between a
  spectrum's lines (LCOV), and no library ships one, so the lines of a spectrum
  are drawn independently apart from their shared normalisation, and the
  photon outputs are given at both ends of that range (``standard_deviation`` and
  ``standard_deviation_correlated``). A continuum's shape is held, and only its
  normalisation is drawn. Decay photon transport draws the normalisations alone.
- **Dose constants.** Contact dose is built from the material's photon mass
  attenuation coefficients, the air mass energy-absorption coefficients or the
  ICRP-116 conversion coefficients (by the ``units``: Gy or Sv), and a build-up
  factor (tabulated per line and material, or the constant ``build_up``). A
  decay photon dose tally is scored with fluence-to-dose coefficients. None of these
  tables publishes a per-value uncertainty, so none is perturbed.
- **Natural isotopic abundances.** An element is expanded into its isotopes with
  the same abundances in every sample. The published isotopic-composition tables
  state an uncertainty or a range of natural variation on every isotope of a
  multi-isotope element, above 1% of the value for about a third of them (Li6's
  stated range, which includes commercially depleted lithium, spans a factor of
  four). The bundled table carries each isotope's stated uncertainty, or for
  the twelve elements the tables give as an interval, that interval, readable
  through ``yamc.data.natural_abundance_records()``. For an interval element the
  tables state no distribution within it. Every sample uses the lookup value,
  so none of that spread is propagated: the tables' representative value, or for
  an interval element a single best measurement, which for Li6 (0.07589) sits
  near the top of its interval, [0.019, 0.078].
- **Atomic masses.** Each nuclide's mass, from AME2020, converts between mass and
  atoms the same way in every sample. AME2020 states an uncertainty on every
  mass, and the bundled table does not carry it.
- **Element fractions and density.** These are your input, and what you give as
  a number starts every sample at that value. Give a fraction's limits as a
  [``Range``](#composition-ranges) to propagate them. For dose from a trace impurity it can outweigh everything
  above: in a 316L-type steel with 0.1 wt% cobalt, irradiated for five years at
  1e14 n/cm^2/s in an illustrative first-wall spectrum, the contact dose at ten
  years' cooling is almost all Co60, about 70% of it made from the cobalt itself,
  so a 30% uncertainty on the cobalt content is about 21% on the dose.

The report's ``not_perturbed`` names what the run held at nominal. Every run
names the isomeric branching of reactions with no stated MF=40, the MT=5 product
multiplicities (how the drawn ``(n,X)`` rate splits among its products), the
MF=33 blocks that are not used (with an evaluation the run does not hold, a
partner that is not a cross section, NC blocks that cannot be derived, and lumps
stated in barns), MF=32 neither sampled nor in ``covariance.arrow``, the decay
photon spectrum covariance and continuum shape, the three dose tables and the
build-up factor, material composition not given as a ``Range``, density, natural isotopic abundance
and atomic mass (AME2020). The rest depend on the run. Half-life, decay
branching, decay energy, decay photon lines, fission yield, isomeric branching
and the activation cross sections are named when ``sources`` leaves them out,
and when decay branching is drawn for any parent, the per-branch decay emission
(lines and decay energy following the nominal branching) is named instead. On a
spectrum call the flux spectrum is named when no spectrum's flux is drawn, and
named as held for spectra without a sigma only when some are drawn and some are
not. On a transport call the tallied-rate statistics are named when the
``statistical`` source is off or there are no tallied rates to draw. With
self-shielding set and the cross sections drawn, each replica re-solves its
flux shapes from its own perturbed cross sections, and what that holds at
nominal is named: the cross sections, in the mixture total, of nuclides not
perturbed point by point (``shielding_rate_level``), and the shape's response
in the damage energy when damage is asked for.

Because a reported sigma of zero can mean "well known" or "nothing published",
the report, ``get_data_uncertainty_info``, keeps a nuclide with no usable MF=33
(``no_covariance_data``: none in the evaluation, or none this run could use,
such as blocks all skipped as above or all for reactions the run does not drive)
apart from one that states it. A channel whose stated covariance is zero over
part of its range, as in the MF=32 case above, stays under ``perturbed``, and
``rate_fraction_covered`` gives the share of its rate from energies with a
nonzero stated variance:

<!-- doctest: skip -->
```python
info = results.get_data_uncertainty_info(material_id=mid)
if info is not None:            # None unless data_uncertainty was passed
    info["sources"]             # the sources that applied to this run
    info["perturbed"]           # nuclides that had usable MF=33 covariance
    info["no_covariance_data"]  # nuclides with none usable, absent or skipped
    info["rate_fraction_covered"]  # per channel, the share of the rate the fold
                                   # divides by (shielded on a self-shielded run)
                                   # from energies with a nonzero stated variance
    info["rate_fraction_covered_total"]  # ... over the run, by production; None on
                                         # a transport run or when a partials map
                                         # lists a channel
    info["skipped_cross_material"]    # blocks naming an evaluation not in the run
    info["applied_cross_material"]    # ... and those applied, drawn jointly
    info["skipped_other_file"]        # blocks whose partner is not a cross section
    info["skipped_nc"]                # NC blocks that could not be derived
    info["lumped_covariance_not_assignable"]  # lumps stated only in barns
    info["partials_above_rate"]  # channels whose partial rates add up to more
                                 # than the rate: sigma overstated
    info["partials_below_rate"]  # ... add up to less: sigma understated
    info["sigma_at_least_one"]   # channels with a relative sigma of 1 or more
    info["half_lives_perturbed"]      # nuclides whose half-life was drawn
    info["no_half_life_uncertainty"]  # ... and those whose data states no sigma
    info["decay_branchings_perturbed"]      # multi-mode parents whose split was drawn
    info["no_decay_branching_uncertainty"]  # multi-mode parents with no sigma
    info["decay_branchings_partly_held"]    # drawn with some modes held
    info["decay_branchings_sigma_adjusted"] # drawn short of a stated sigma
    info["decay_photon_lines_perturbed"]    # nuclides whose photon data was drawn
    info["fission_yields_perturbed"]        # fissioning parents whose yields were drawn
    info["isomer_branchings_perturbed"]     # reactions whose isomeric split was drawn
    info["no_isomer_branching_uncertainty"] # splits held, no MF=40 on any state
    info["resonance_parameters"]  # per nuclide: parameters sampled, or
                                  # first-order rows and why
    info["decay_energies_perturbed"]  # nuclides whose decay energy was drawn
    info["no_decay_energy_uncertainty"]  # ... and those whose data states none
    info["half_life_uncertainty_not_carried"]     # a stated sigma no draw can
    info["decay_energy_uncertainty_not_carried"]  # carry, held at nominal
    info["flux_response"]       # "supplied", or "replica_weights" on a transport run
    info["samples"]             # how many samples ran
    info["converged"]           # True if every tracked sigma met the target
    info["unconverged"]         # ... and the ones that did not, worst first
    info["not_perturbed"]       # held inputs this run names, as above
    info["has_gaps"]            # True if a nuclide, covariance block or spectrum
                                # had no usable uncertainty, a block was skipped,
                                # malformed or of an unsupported layout, either
                                # partials check listed a channel, a covariance
                                # was repaired, a half-life or decay energy had
                                # no stated sigma or one no draw can carry, a
                                # parent's decay branching was held or drawn
                                # short, or an isomeric split had no MF=40
```

A ``sigma`` of ``0.0`` for a nuclide listed in ``no_covariance_data`` is not a
claim of certainty. It means the evaluation says nothing this run could use,
and the same goes for a half-life or decay energy listed as having no stated
sigma.

##### Uncertainty on activity, decay heat and dose

Activity, decay heat, contact dose and the decay-photon spectrum are all functions
of a whole inventory, so their spread has to be taken over the ensemble rather
than built from per-nuclide sigmas. Each has a getter that does this,
evaluating the quantity once per replica and taking the spread of the result.
On ``Model.simulate_transmutation`` with replica weights, every sample's rates
come from the same transport histories, and the Monte Carlo noise those carry
is measured (each sample is solved again from the even half of the histories)
and removed from these spreads and from ``get_nuclide_uncertainty``; the
report's ``noise_removed`` says it was, and ``noisy`` names the tracked sigmas
where the noise removed was large, which more histories would sharpen:

<!-- doctest: skip -->
```python
activity = results.get_activity_uncertainty(material_id=mid, step=1)   # Bq
heat = results.get_decay_heat_uncertainty(material_id=mid, step=1)     # W
dose = results.get_contact_dose_uncertainty(material_id=mid, step=1)   # Gy/h

if activity is not None:
    print(f"{activity.nominal:.4g} +/- {activity.standard_deviation:.2g} Bq "
          f"({activity.relative_standard_deviation:.1%}, {activity.replicas} replicas)")
```

```text
1.38e+11 +/- 7.6e+09 Bq (5.5%, 320 replicas)
```

Each returns an ``Estimate``. ``nominal`` is the unperturbed run and is there
whether or not uncertainty was asked for, while ``mean``, ``standard_deviation`` and
``relative_standard_deviation`` are ``None`` below two replicas, because a spread over
fewer than two samples is unmeasured rather than zero. Comparing ``mean``
against ``nominal`` is useful, but a gap between them needs interpreting. With the
cross sections alone and little burnup, the inventory is close to linear in the
drawn rates, whose mean is the nominal rate, so the two agree to within the
sampling error. With half-lives perturbed they need not: a nuclide's activity
after a long cooling is convex in its drawn half-life, so its mean sits above
nominal although the draw itself is unbiased, by nearly 20% for a 3% half-life
sigma thirty half-lives into cooling. A product reached through two or more
perturbed steps that share a draw (the flux or the statistical draw) is
nonlinear in that draw too: its mean moves from nominal by about the covariance
of the shared draws, the product of the steps' relative sigmas times their
correlation, with no bias in the draw. That is above nominal for positively
correlated steps, such as two rates folded from one flux given by per-bin
sigmas, and below it where a stated correlation is negative. Outside these
cases, a gap says the perturbation is biased rather than merely wide, and the
floored counters above say where a draw was cut.

``by_nuclide=True`` returns a ``dict[str, Estimate]`` instead of one total. Those
do not add up to the total in quadrature, and are not meant to.

Activity, decay heat and the photon spectrum need the material's ``volume``, since
a quantity in becquerel does. Contact dose does not, because the estimate takes
the material for a half-space.

Contact dose is also the one quantity here that is not linear in the atom
densities: the material attenuates its own decay photons, so the emitters sit in
the numerator and the whole inventory in the denominator, and a replica that makes
more of an emitter also absorbs more of it. Scaling the nominal dose by the
density spread would report the activity's uncertainty, which is wrong by the
whole value; evaluating per replica captures the cancellation.

The decay-photon spectrum comes back line by line:

<!-- doctest: skip -->
```python
lines = results.get_decay_photon_spectrum_uncertainty(material_id=mid, step=1)
brightest = sorted(lines or [], key=lambda line: line.nominal, reverse=True)
for line in brightest[:5]:
    print(f"{line.energy:10.1f} eV  {line.nominal:.3e} photons/s  "
          f"emitted in {line.emitting}/{line.replicas} replicas")
```

```text
  846754.0 eV  5.657e+10 photons/s  emitted in 320/320 replicas
 1434060.0 eV  4.948e+10 photons/s  emitted in 320/320 replicas
 1778850.0 eV  2.226e+10 photons/s  emitted in 320/320 replicas
 1810720.0 eV  1.556e+10 photons/s  emitted in 320/320 replicas
 2113050.0 eV  8.202e+09 photons/s  emitted in 320/320 replicas
```

The set of lines is not the same in every replica: a nuclide that falls below the
density floor in one draw takes its lines out of that draw. The spectrum is
reported over the union, a line missing from a replica counts as a zero in it, and
``emitting`` says how many replicas emitted it at all, which separates a dim line
from one that is sometimes absent.

For any other quantity, ``get_uncertainty_inventories`` returns every replica's
full inventory to evaluate over, as raw replicas, with no noise removed:

<!-- doctest: skip -->
```python
inventories = results.get_uncertainty_inventories(material_id=mid, step=1)
# evaluate the quantity once per replica, then take its spread
```

The inventories are densities only: a replica's drawn half-lives and decay
energies are not returned with them. Evaluating a quantity that reads a decay
constant or a decay energy from them with the chain's nominal values gives it
the wrong spread, the one the ``half_life`` item under [Choosing what to
perturb](#choosing-what-to-perturb) describes: a saturated activity then picks
up the density's whole spread. Activity, decay heat, contact dose and the photon
spectrum have the getters above. For any other such quantity, run with
``sources`` leaving out ``half_life`` and ``decay_energy``, and read its spread
as excluding those two.

Summing per-nuclide sigmas in quadrature instead would assume the nuclides vary
independently, and they do not: a parent and its daughter move together, because
every daughter atom came out of a parent atom.

#### Displacement damage

``displacement_damage=True`` makes ``transmute()`` (and ``yamc.transmute()``)
also compute the radiation damage the schedule does: the damage energy deposited
per atom and the NRT displacements per atom (dpa, ASTM E521). Each nuclide's
MT=444 damage-energy cross section is folded against the pulse spectrum by the
same collapse as the reaction rates, at each step's composition and flux, and
cooldowns add nothing. Off by default, and then MT=444 is not fetched and nothing
about the solve changes.

Pass ``data_uncertainty`` as well and the dpa comes back with its nuclear-data
spread. Below, a year in the three-group spectrum of the example above, with
every source that applies:

<!-- doctest: skip -->
```python
iron = yamc.Material(composition={"Fe": 1.0}, density=7.874, volume=1.0)
results = iron.transmute(
    schedule=yamc.PulseSchedule([
        yamc.Pulse(rate=total_flux, duration=(1, "a"), source=spectrum),
        yamc.Cooldown(duration=(1, "d")),
    ]),
    displacement_damage=True,
    data_uncertainty=yamc.DataUncertainty(seed=42),
)

results.get_dpa(material_id=iron.id)                # one value per state, cumulative
# [0.0, 6.4939, 6.4939]
results.get_dpa(material_id=iron.id, element="Fe")  # one element's dpa
results.get_damage_energy(material_id=iron.id)      # eV per atom, before the NRT conversion

dpa = results.get_dpa_uncertainty(material_id=iron.id, step=1)
# Estimate(nominal=6.4939e0, standard_deviation=1.5820e-1 +/- 6.90e-3, median=..., interval=(..., ...), replicas=256)
results.get_damage_energy_uncertainty(material_id=iron.id, step=1)
```

The values are cumulative, one per state aligned with ``times``: entry 0 is the
initial composition and is zero. The material total weights each element's dpa
by its atom fraction, and ``get_displacement_damage_info`` gives the
displacement threshold energy used for each element and its source, and lists
the nuclides with no MT=444 (whose damage is not counted).
``displacement_energies={"Fe": 40.0}`` replaces a threshold.

The dpa above is 6.49 with a 2.4% sigma from the iron cross sections. Each
replica's dpa is accumulated over its own inventory, with the damage-energy rate
moved by its draw:

- ``cross_sections``: MT=444 has no covariance of its own, but it is the sum over
  reactions of each cross section times the damage energy that reaction
  deposits, so a draw moves it by each reaction's deposit times its drawn
  change. Elastic and inelastic scattering, which carry most of it, are drawn
  with the activation channels as one evaluation.
  ``get_data_uncertainty_info(...)["damage_energy"]`` gives, per nuclide of the
  starting composition, the share of its MT=444 rate the reactions' deposits
  reproduce (``explained``, 1.00 for Fe56 here) and the relative sigma of its
  drawn rate (``sigma``, 2.8% for Fe56). The part they do not reproduce,
  fission's share above all, is held at nominal.
- ``flux_spectrum``: the damage energy's own group terms under the replica's
  flux draw, where the pulse carries a ``flux_standard_deviation`` or ``flux_covariance``.

The damage energy of transmutation products, short-range (LB=8) covariance
blocks and the displacement threshold energies are held at nominal. Asking for
damage widens each nuclide's drawn cross sections to the reactions its damage
energy comes from, so for a given seed the other draws differ from those of a
run without ``displacement_damage``.

See also [Model.simulate_transmutation()](simulate_transmutation.md) for coupled transport-transmutation.
