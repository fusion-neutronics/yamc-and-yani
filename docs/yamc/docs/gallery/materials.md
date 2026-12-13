# Materials gallery

*A gallery of one feature, each picture with the code that draws it. [Materials](../materials.md) explains every option used here, and the [Examples](../examples/index.md) put the features together into complete analyses.*

The materials of a helium-cooled pebble bed blanket, built the ways yamc
offers: from elements and nuclides, with enriched lithium, from the PNNL
collection, and mixed into a homogenised blanket. No nuclear data is needed to
build a material, only to transport through it.

```python
import yamc
```

## From nuclides and elements

An element symbol expands to the element's natural isotopes, a nuclide name is
used as given, and a chemical formula expands to its elements. The structural
steel, Eurofer, from its main alloying elements by mass:

```python
eurofer = yamc.Material(
    composition={"Fe": 0.8888, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "Ta": 0.0012, "C": 0.001},
    density=7.78,
    fraction_type="mass",
    name="eurofer",
)
helium = yamc.Material(composition={"He4": 1.0}, density=8e-3, name="helium coolant")  # 8 MPa, 400 C
beryllium = yamc.Material(composition={"Be": 1.0}, density=1.85, name="beryllium")
print(len(eurofer.nuclides), "nuclides:", ", ".join(name for name, _ in eurofer.nuclides))
```

```text
20 nuclides: Fe54, Fe56, Fe57, Fe58, Cr50, Cr52, Cr53, Cr54, W180, W182, W183, W184, W186, Mn55, V50, V51, Ta180_m1, Ta181, C12, C13
```

## Enrichment

Natural lithium is 7.6% Li6, and a ceramic breeder usually needs more.
``yamc.enriched`` sets the enrichment inside a composition, here lithium
orthosilicate at 60% Li6 by atom:

```python
breeder = yamc.Material(
    composition={"Li": yamc.enriched(4, target="Li6", percent=60.0), "Si": 1, "O": 4},
    density=2.4,
    name="Li4SiO4 60% Li6",
)
atoms = breeder.get_atoms_per_barn_cm()
print(f"Li6 {atoms['Li6']:.4e}, Li7 {atoms['Li7']:.4e} atoms/barn-cm")
```

```text
Li6 2.9460e-02, Li7 1.9640e-02 atoms/barn-cm
```

## The PNNL collection

Common materials need not be typed in: ``yamc.materials.pnnl`` holds the 410
of the PNNL compendium, under the report's own names. ``search`` finds them:

```python
pnnl = yamc.materials.pnnl
print(pnnl.search("concrete")[:5])
concrete = pnnl["Concrete, Portland"]
water = pnnl.material("Water, Liquid", temperature=600)
```

## Mixing materials

A neutronics model often smears a fine structure into one homogenised
material. The breeder zone here is pebbles, beryllium, helium and steel
plates, by volume:

```python
breeder_zone = yamc.Material.mix_materials(
    [breeder, beryllium, helium, eurofer],
    [0.15, 0.45, 0.30, 0.10],
    fraction_type="volume",
    name="breeder zone",
)
print(f"{breeder_zone.density:.3f} {breeder_zone.density_units}")
```

```text
1.973 g/cm3
```

The density of the mix follows from the volume fractions, so a third of it
being helium shows up as a homogenised density well below the beryllium's.
