# DPA

Displacements per atom (DPA) measure how much radiation damage a material
takes: how many times, on average, each atom has been knocked out of its place
in the lattice. Structural limits on a first wall are set in DPA. The model is
a tungsten first wall in front of a lithium lead blanket, with a steel shield
behind it, around a 14.06 MeV point source.

```python
import math

import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"

tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
breeder = yamc.Material(composition={"Pb": 0.83, "Li": 0.17}, density=9.4, name="lithium lead")
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")

plasma, first_wall, blanket, shield = (
    yamc.Sphere(radius=50.0),
    yamc.Sphere(radius=52.0),
    yamc.Sphere(radius=102.0),
    yamc.Sphere(radius=122.0, boundary="vacuum"),
)
first_wall_cell = yamc.Cell(region=plasma.above & first_wall.below, material=tungsten, name="first wall")
geometry = yamc.Geometry(
    [
        yamc.Cell(region=plasma.below, name="plasma"),
        first_wall_cell,
        yamc.Cell(region=first_wall.above & blanket.below, material=breeder),
        yamc.Cell(region=blanket.above & shield.below, material=steel),
    ]
)
```

## DPA on a cell

The ``damage-energy`` score (MT 444) is the energy that goes into displacing
atoms, in eV per source neutron. The NRT model turns it into displacements: a
recoil that leaves damage energy ``T`` displaces ``0.8 T / (2 E_d)`` atoms,
where ``E_d`` is the material's displacement threshold, 90 eV for tungsten.
Dividing by the cell's atoms and multiplying by the neutrons a year gives DPA
per full-power year:

```python
damage = yamc.Tally(scores=["damage-energy"], cells=first_wall_cell)
results = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[damage]).simulate_transport()

displacement_threshold = 90.0  # eV, tungsten
neutrons_per_second = 1.8e20  # a 500 MW D-T plasma
neutrons_per_year = neutrons_per_second * 365.25 * 24 * 3600
volume = 4 / 3 * math.pi * (52.0**3 - 50.0**3)  # cm3
atoms = sum(tungsten.get_atoms_per_barn_cm().values()) * 1e24 * volume

damage_energy = results[damage].mean[0]  # eV per source neutron
dpa = 0.8 * damage_energy / (2 * displacement_threshold) / atoms * neutrons_per_year
wall_load = neutrons_per_second * 14.06e6 * 1.602e-19 / (4 * math.pi * 0.5**2) / 1e6  # MW/m2
print(f"{damage_energy:.0f} eV per source neutron, {dpa:.0f} DPA per full-power year")
print(f"neutron wall load {wall_load:.0f} MW/m2, so {dpa / wall_load:.1f} DPA per full-power year per MW/m2")
```

```text
39579 eV per source neutron, 242 DPA per full-power year
neutron wall load 129 MW/m2, so 1.9 DPA per full-power year per MW/m2
```

The DPA is large because the wall is small: all 500 MW of neutrons cross a
sphere of radius 50 cm, 129 MW/m2, where a power plant's wall takes 1 to
2 MW/m2. Per MW/m2 of wall load, a figure that roughly carries over to a larger
machine, it is 1.9 DPA a year.

## DPA on a tet mesh first wall

A cell's DPA is its average, and the damage peaks on the plasma-facing side.
A tet mesh of the first wall shows where (needs ``pip install "yamc[cad]"``).
The wall is now a 1 m square tungsten plate in front of a box of breeder, with
the source 5 cm in front of it, so the damage varies across its face as well
as through it. A mesh geometry with no vacuum boundary of its own gets one
10 cm outside its bounding box, and the source has to be inside that:

```python
import cadquery as cq

plate = cq.Workplane("XY").box(2, 100, 100).translate((51, 0, 0))
breeder_box = cq.Workplane("XY").box(50, 100, 100).translate((77, 0, 0))
assembly = cq.Assembly()
assembly.add(plate, name="first wall")
assembly.add(breeder_box, name="blanket")
wall = yamc.MeshGeometry.from_cadquery(
    assembly,
    materials={"first wall": tungsten, "blanket": breeder},
    tet_volumes=["first wall"],
    target_edge_length=4.0,
)
tet_damage = yamc.Tally(scores=["damage-energy"], mesh=wall)
near_source = yamc.NeutronSource(position=(45.0, 0.0, 0.0))
results = yamc.Model(geometry=wall, source=near_source, tallies=[tet_damage]).simulate_transport(
    total_particles=1_000_000
)

in_wall = np.array([name == "first wall" for name in wall.tet_volume_names])
centres = np.array(wall.vertices)[np.array(wall.tetrahedra)].mean(axis=1)[in_wall]
atom_density = sum(tungsten.get_atoms_per_barn_cm().values()) * 1e24  # atoms per cm3
per_tet = np.array(results[tet_damage].mean)[in_wall] / np.array(wall.tet_volumes)[in_wall]
dpa = 0.8 * per_tet / (2 * displacement_threshold) / atom_density * neutrons_per_year

front = centres[:, 0] < 51.0  # the plasma-facing half of the plate
distance = np.linalg.norm(centres - [45.0, 0.0, 0.0], axis=1)
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
points = left.scatter(centres[front, 1], centres[front, 2], c=dpa[front], s=8, cmap="viridis", norm="log")
left.set_aspect("equal")
left.set_xlabel("y [cm]")
left.set_ylabel("z [cm]")
fig.colorbar(points, ax=left, label="DPA per full-power year")
right.loglog(distance, dpa, ".", ms=2, label="tets")
r = np.array([6.0, 80.0])
right.loglog(r, dpa.max() * (r / r[0]) ** -2, "k--", lw=1, label="1/r$^2$")
right.set_xlabel("distance from the source [cm]")
right.set_ylabel("DPA per full-power year")
right.legend()
fig.savefig("first_wall_dpa.png", dpi=100)
```

![DPA in each tet of the first wall plate, seen from the plasma, and against distance from the source](dpa/first_wall_dpa.png)

The damage peaks at the centre of the plate, nearest the source, and falls
off a little faster than the square of the distance across its face, as the
tungsten in front attenuates the flux too. The small tets along the plate's
edges see few neutrons, which is the scatter at the far end. The whole 500 MW
of neutrons start 6 cm from the plate here, so the absolute values only say
where the damage goes, not how much a real wall takes.
