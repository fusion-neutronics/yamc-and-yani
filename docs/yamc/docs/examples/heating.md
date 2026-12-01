# Heating

Nuclear heating sets how much a blanket's coolant has to carry away, and its
spread sets the thermal stresses. Neutrons heat a material through the recoils
and charged particles their reactions make; the photons those reactions emit
carry part of the energy elsewhere before depositing it. The model is a
tungsten first wall, a lithium lead blanket and a steel shield around a
14.06 MeV point source.

```python
import math

import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
breeder = yamc.Material(composition={"Pb": 0.83, "Li": 0.17}, density=9.4, name="lithium lead")
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")

plasma, first_wall, blanket, shield = (
    yamc.Sphere(radius=50.0),
    yamc.Sphere(radius=52.0),
    yamc.Sphere(radius=102.0),
    yamc.Sphere(radius=122.0, boundary="vacuum"),
)
cells = [
    yamc.Cell(region=plasma.above & first_wall.below, material=tungsten, name="first wall"),
    yamc.Cell(region=first_wall.above & blanket.below, material=breeder, name="blanket"),
    yamc.Cell(region=blanket.above & shield.below, material=steel, name="shield"),
]
geometry = yamc.Geometry([yamc.Cell(region=plasma.below, name="plasma"), *cells])
```

## Neutron and gamma heating on a cell

A heating tally per particle type splits the deposited energy between
neutrons and photons. The photons are only there with
``transport_secondary_photons=True``; without it their energy would be missing,
not deposited locally. With a source strength set, ``to`` converts the result
to watts, here for a 500 MW D-T plasma's 1.8e20 neutrons per second:

```python
neutron_heating = yamc.Tally(scores=["heating"], cells=cells, particle="neutron")
photon_heating = yamc.Tally(scores=["heating"], cells=cells, particle="photon")
model = yamc.Model(
    geometry=geometry,
    source=yamc.NeutronSource(),
    tallies=[neutron_heating, photon_heating],
    transport_secondary_photons=True,
)
results = model.simulate_transport().with_source_strength(1.8e20)

neutron_mw = results[neutron_heating].to("MW").mean
photon_mw = results[photon_heating].to("MW").mean
for cell, n, p in zip(cells, neutron_mw, photon_mw):
    print(f"{cell.name}: neutron {n:.1f} MW, photon {p:.1f} MW")
print(f"total {sum(neutron_mw) + sum(photon_mw):.0f} MW of the plasma's {1.8e20 * 14.06e6 * 1.602e-19 / 1e6:.0f} MW of neutrons")
```

```text
first wall: neutron 4.1 MW, photon 90.6 MW
blanket: neutron 104.3 MW, photon 156.7 MW
shield: neutron 5.5 MW, photon 86.0 MW
total 447 MW of the plasma's 405 MW of neutrons
```

The blanket and shield return more energy than the neutrons brought in: the
exothermic Li6(n,t) reaction releases 4.8 MeV per triton, and neutron captures
release several MeV of binding energy as photons. Photons carry most of the
heat into the tungsten, a heavy element neutrons barely heat.

## Neutron and gamma heating on a tet mesh

The heating inside the blanket, on the tets of a tet-meshed CAD model of it
(needs ``pip install "yamc[cad]"``). The tallies are per tet, so dividing by
the tets' volumes gives a heating density:

```python
import cadquery as cq

spheres = [cq.Workplane("XY").sphere(r) for r in (50.0, 52.0, 102.0, 122.0)]
assembly = cq.Assembly()
for name, outer, inner in zip(["first wall", "blanket", "shield"], spheres[1:], spheres[:-1]):
    assembly.add(outer.cut(inner), name=name)
tet_geometry = yamc.MeshGeometry.from_cadquery(
    assembly,
    materials={"first wall": tungsten, "blanket": breeder, "shield": steel},
    tet_volumes=["blanket"],
    target_edge_length=8.0,
)
tet_neutron = yamc.Tally(scores=["heating"], mesh=tet_geometry, particle="neutron")
tet_photon = yamc.Tally(scores=["heating"], mesh=tet_geometry, particle="photon")
model = yamc.Model(
    geometry=tet_geometry,
    source=yamc.NeutronSource(),
    tallies=[tet_neutron, tet_photon],
    transport_secondary_photons=True,
)
results = model.simulate_transport(total_particles=500_000).with_source_strength(1.8e20)

in_blanket = np.array([name == "blanket" for name in tet_geometry.tet_volume_names])
depth = np.linalg.norm(np.array(tet_geometry.vertices)[np.array(tet_geometry.tetrahedra)].mean(axis=1), axis=1) - 52.0
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for label, tally in [("neutron", tet_neutron), ("photon", tet_photon)]:
    density = np.array(results[tally].to("W/cm3").mean)
    ax.semilogy(depth[in_blanket], density[in_blanket], ".", ms=2, label=label)
ax.set_xlabel("depth into the blanket [cm]")
ax.set_ylabel("heating [W/cm3]")
ax.legend()
fig.savefig("blanket_heating.png", dpi=100)
```

![Neutron and photon heating density in each tet of the blanket](heating/blanket_heating.png)

Photons heat the front of the blanket most, close to the tungsten, and both
rise again at the back, where neutrons slowed in the steel shield come back
and are captured. The photon tallies are the noisier: fewer photons than
neutrons cross each tet.
