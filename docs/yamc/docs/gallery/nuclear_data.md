# Nuclear data gallery

*A gallery of one feature, each picture with the code that draws it. [Nuclear data](../nuclear_data.md) explains every option used here, and the [Examples](../examples/index.md) put the features together into complete analyses.*

Before building a model it pays to look at the data it will run on: which
nuclides breed tritium, at what energies, and how far a neutron gets in a
material before it collides. Every plot on this page comes straight from the
cross sections yamc transports with, downloaded on first use.

```python
import matplotlib.pyplot as plt

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
```

## Nuclide cross sections

The reactions behind a fusion blanket: tritium production in Li6 and Li7, and
neutron multiplication by (n,2n) in Be9. ``"H3-production"`` is every reaction
that makes a triton (MT 205, which ENDF calls ``(n,Xt)``), so it includes Li7's
(n,n't) as well as Li6's (n,t). It is the same name a tritium production tally
scores, so the curve plotted here is the one a TBR tally folds with the flux.

```python
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for nuclide, reaction in [("Li6", "H3-production"), ("Li7", "H3-production"), ("Be9", "(n,2n)")]:
    xs, energy = yamc.Nuclide(nuclide).microscopic_cross_section(reaction=reaction, temperature="294")
    ax.loglog(energy, xs, label=f"{nuclide} {reaction}")
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Cross section [barn]")
ax.legend()
fig.savefig("nuclide_cross_sections.png", dpi=100)
```

![Li6 and Li7 tritium production and Be9 (n,2n)](nuclear_data/nuclide_cross_sections.png)

Li6 breeds at every energy, most of all at thermal energies, where its cross
section rises as 1/v. Li7 breeds only above about 3 MeV, and Be9 multiplies
neutrons above about 2 MeV.

## Element cross sections

An element's cross section is its isotopes' cross sections weighted by their
natural abundances, in barns:

```python
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for element, reaction in [("Li", "H3-production"), ("Pb", "(n,2n)")]:
    xs, energy = yamc.Element(element).microscopic_cross_section(reaction=reaction, temperature="294")
    ax.loglog(energy, xs, label=f"{element} {reaction}")
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Cross section [barn]")
ax.legend()
fig.savefig("element_cross_sections.png", dpi=100)
```

![Natural lithium tritium production and lead (n,2n)](nuclear_data/element_cross_sections.png)

Natural lithium is 7.6% Li6, so below a few MeV its tritium production is the
Li6 curve scaled down by 13. Lead is the neutron multiplier in a lithium-lead
blanket, with an (n,2n) threshold near 7 MeV.

## Material cross sections

A material's macroscopic cross section, in 1/cm, folds in its composition and
density, so breeders and shields can be compared as built. Tritium production
in three breeders:

```python
breeders = {
    "FLiBe": yamc.Material(composition={"Li2BeF4": 1.0}, density=1.94),
    "lithium orthosilicate": yamc.Material(composition={"Li4SiO4": 1.0}, density=2.4),
    "lithium lead": yamc.Material(composition={"Pb": 0.83, "Li": 0.17}, density=9.4),
}
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for name, material in breeders.items():
    xs, energy = material.macroscopic_cross_section(reaction="H3-production")
    ax.loglog(energy, xs, label=name)
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Tritium production [1/cm]")
ax.legend()
fig.savefig("breeder_cross_sections.png", dpi=100)
```

![Tritium production in FLiBe, lithium orthosilicate and lithium lead](nuclear_data/breeder_cross_sections.png)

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
    xs, energy = material.macroscopic_cross_section(reaction=101)
    ax.loglog(energy, xs, label=name)
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Neutron disappearance [1/cm]")
ax.legend()
fig.savefig("shield_cross_sections.png", dpi=100)
```

![Neutron disappearance in concrete, polyethylene and tungsten](nuclear_data/shield_cross_sections.png)

## Temperature

Hotter nuclei move faster, which Doppler broadens each resonance: it is lower
and wider. The same steel at three temperatures, around the Fe56 resonance at
1.15 keV:

```python
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for temperature in [294, 600, 1200]:
    steel = pnnl.material("Steel, Stainless 316", temperature=temperature)
    xs, energy = steel.macroscopic_cross_section(reaction="(n,total)")
    ax.plot(energy, xs, label=f"{temperature} K")
ax.set_xlim(1.142e3, 1.160e3)
ax.set_ylim(0.0, 5.0)
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("Total cross section [1/cm]")
ax.legend()
fig.savefig("temperature.png", dpi=100)
```

![Stainless steel total cross section at 294, 600 and 1200 K](nuclear_data/temperature.png)

## Mean free path

The mean free path, one over the total macroscopic cross section, is how far a
neutron goes on average before its next collision, and it sizes everything from
a blanket's thickness to a mesh's voxels:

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

![Neutron mean free path in concrete, polyethylene, tungsten and lithium lead](nuclear_data/mean_free_path.png)

## Your own evaluation

To transport with an evaluation that is not in a published library, convert
the ENDF file to Arrow on your own machine: see
[From an ENDF file to a transport simulation](../examples/endf_to_transport.md).
