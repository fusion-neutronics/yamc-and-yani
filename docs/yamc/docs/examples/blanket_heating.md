# How much heat does the blanket make, and where?

The blanket has to carry away the nuclear heat, and its coolant is sized for
it. At 500 MW of fusion power 400 MW leave the plasma as neutrons, but the
blanket makes more heat than that: the Li6(n,t) reaction releases 4.8 MeV, and
neutron captures release several MeV of binding energy as photons. How much
heat do the first wall, the breeder and the shield make, how much of it is
carried by photons, and how is it spread through the depth of the breeder?
The blanket is the one the [TBR example](tbr_sweep.md) chose, with the
tungsten armour of the [first wall dpa example](first_wall_dpa.md).

**Uses:** the ``heating`` score per particle on cells
([Tallies](../tallies.md)), coupled neutron-photon transport
([Simulate transport](../simulate_transport.md)), and conversion of the
[results](../results.md) to power and power density.

## Materials

Tungsten armour, a Eurofer first wall, lead-lithium with its lithium enriched
to 60% Li6, and an SS316 shield from the
[PNNL collection](../materials.md#material-collections). The photon cross
sections are needed because the photons are transported: without
``transport_secondary_photons=True`` their energy would be missing, not
deposited where they were made.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
eurofer = yamc.Material(
    composition={"Fe": 0.89, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "C": 0.001},
    density=7.78,
    fraction_type="mass",
    name="eurofer",
)
breeder = yamc.Material(
    composition={"Pb": 0.83, "Li": yamc.enriched(0.17, target="Li6", percent=60.0)},
    density=9.4,
    name="lithium lead",
)
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")
```

## Geometry, source and tallies

Concentric spheres around a 4 m plasma: 2 mm of armour, 2 cm of first wall,
60 cm of breeder in six layers 10 cm thick, and 30 cm of shield. The layers
are cells of their own so the heating can be read layer by layer. Each
[tally](../tallies.md) scores the heating of one particle type in every cell.

```python
radii = [400.0, 400.2, 402.2, 412.2, 422.2, 432.2, 442.2, 452.2, 462.2, 492.2]
spheres = [yamc.Sphere(radius=r) for r in radii[:-1]] + [yamc.Sphere(radius=radii[-1], boundary="vacuum")]
materials = [tungsten, eurofer] + [breeder] * 6 + [steel]
names = ["armour", "first wall"] + [f"breeder {10 * k}-{10 * k + 10} cm" for k in range(6)] + ["shield"]
cells = [
    yamc.Cell(region=inner.above & outer.below, material=material, name=name)
    for inner, outer, material, name in zip(spheres[:-1], spheres[1:], materials, names)
]
geometry = yamc.Geometry([yamc.Cell(region=spheres[0].below, name="plasma"), *cells])

neutron_heating = yamc.Tally(scores=["heating"], cells=cells, particle="neutron", name="neutron")
photon_heating = yamc.Tally(scores=["heating"], cells=cells, particle="photon", name="photon")
model = yamc.Model(
    geometry=geometry,
    source=yamc.NeutronSource(),
    tallies=[neutron_heating, photon_heating],
    transport_secondary_photons=True,
    verbose=[],
)
results = model.simulate_transport(total_particles=1_000_000)
```

## The heat in each part

500 MW of D-T fusion makes 1.77e20 neutrons a second. With that source
strength set, the heating converts to megawatts:

```python
neutrons_per_second = 500e6 / (17.59e6 * 1.602176634e-19)
neutron_power = neutrons_per_second * 14.06e6 * 1.602176634e-19 / 1e6  # MW
power = results.with_source_strength(neutrons_per_second)
neutron_mw = np.array(power[neutron_heating].to("MW").mean)
photon_mw = np.array(power[photon_heating].to("MW").mean)

parts = {"armour": [0], "first wall": [1], "breeder": list(range(2, 8)), "shield": [8]}
print("               neutron   photon    total")
for part, index in parts.items():
    n, p = neutron_mw[index].sum(), photon_mw[index].sum()
    print(f"{part:>11}  {n:7.1f}  {p:7.1f}  {n + p:7.1f} MW")
total = neutron_mw.sum() + photon_mw.sum()
print(f"{'total':>11}  {neutron_mw.sum():7.1f}  {photon_mw.sum():7.1f}  {total:7.1f} MW")
print(f"energy multiplication: {total:.0f} MW of heat from {neutron_power:.0f} MW of neutrons, {total / neutron_power:.2f}")
```

```text
               neutron   photon    total
     armour      0.5     11.9     12.4 MW
 first wall     12.1     29.7     41.8 MW
    breeder    232.8    148.6    381.4 MW
     shield      2.5     26.2     28.6 MW
      total    247.9    216.4    464.3 MW
energy multiplication: 464 MW of heat from 400 MW of neutrons, 1.16
```

## Through the depth of the breeder

Divided by each cell's volume, the heating becomes a power density, which is
what the coolant has to take away locally:

```python
density = power[neutron_heating].to("W/cm3").mean, power[photon_heating].to("W/cm3").mean
depth = np.array(radii) - 400.0  # cell edges, from the plasma-facing surface
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
ax.stairs(density[0], depth, label="neutron")
ax.stairs(density[1], depth, label="photon")
ax.set_yscale("log")
ax.set_xlabel("depth from the plasma-facing surface [cm]")
ax.set_ylabel("heating [W/cm3]")
ax.legend()
fig.savefig("blanket_heating.png", dpi=100)
for name, n, p in zip(names, *density):
    print(f"{name:>18}: {n + p:6.2f} W/cm3, {p / (n + p):4.0%} from photons")
layers = neutron_mw[2:8] + photon_mw[2:8]
print(f"the first 20 cm of breeder make {layers[:2].sum() / layers.sum():.0%} of its heat")
```

```text
            armour:  30.90 W/cm3,  96% from photons
        first wall:  10.34 W/cm3,  71% from photons
   breeder 0-10 cm:   7.09 W/cm3,  54% from photons
  breeder 10-20 cm:   3.95 W/cm3,  39% from photons
  breeder 20-30 cm:   2.49 W/cm3,  30% from photons
  breeder 30-40 cm:   1.61 W/cm3,  23% from photons
  breeder 40-50 cm:   1.09 W/cm3,  16% from photons
  breeder 50-60 cm:   0.91 W/cm3,  16% from photons
            shield:   0.33 W/cm3,  91% from photons
the first 20 cm of breeder make 61% of its heat
```

![Neutron and photon heating density from the armour to the shield](blanket_heating/blanket_heating.png)

## What it shows

- The blanket makes 16% more heat than the neutrons bring in: 464 MW from
  400 MW. The extra comes from the Li6(n,t) reactions and from the binding
  energy neutron captures release as photons.
- Photons carry almost half of the heat, 216 MW, and they decide where much of
  it goes. Tungsten and steel stop photons well and barely slow neutrons, so
  photons make 96% of the armour's heat and 91% of the shield's. In the
  breeder, where the tritons and recoils of Li6(n,t) deposit their energy on
  the spot, neutrons make most of it.
- The breeder takes 381 MW, 82% of the total, and the heat is front-loaded:
  the power density falls about eightfold across its 60 cm, from 7.1 W/cm3 in
  the first 10 cm to 0.9 W/cm3 in the last, and the first 20 cm make 61% of
  it.
- The armour has the highest power density of all, 31 W/cm3, almost all from
  photons, over a thickness of only 2 mm.

## Conclusion

At 500 MW of fusion power this blanket's coolant has to carry about 380 MW
from the breeder and 54 MW from the first wall and armour, with 29 MW more in
the shield, 464 MW of nuclear heat in all. The first wall and the divertor
also receive the 100 MW of alpha power, which leaves the plasma as radiation
and particles and which this model does not include. Because the heat is
concentrated at the front, the coolant flow is set by the first 10 to 20 cm of
the breeder, where the power density is several times its average.

A full-coverage sphere returns more neutrons into the blanket than a real
machine with ports and a divertor, so the energy multiplication here is at the
upper end of what a detailed model would give.
