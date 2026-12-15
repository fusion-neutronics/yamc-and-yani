# Where does a blanket module make its tritium, and where is its first wall damaged?

A test blanket module is a curved slice of breeding blanket: 1 m tall and 16
degrees of a ring 4 m in radius, with 5 mm of
tungsten armour, a 2 cm Eurofer first wall, two 25 cm boxes of lithium lead
enriched to 60% Li6, and a 10 cm steel back plate. It sits 1 m from a D-T
neutron source, at a strength that gives a neutron wall load of 1 MW/m² at
the centre of its face. How much tritium does it make, how is that shared
between the two breeder boxes and through their depth, and how fast is each
part of the first wall damaged?

**Uses:** CAD geometry from CadQuery with tets in some volumes
([Geometry](../geometry.md#cad-geometry)), ``H3-production`` binned by
material, on the tets and on a regular mesh, and ``damage-energy`` on the tets
of one volume ([Tallies](../tallies.md)).

## Materials

Each breeder box gets its own material, the same lithium lead in both, so a
tally binned by material gives each box its own result.

```python
import cadquery as cq
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"


def lithium_lead(name):
    return yamc.Material(
        composition={"Pb": 0.83, "Li": yamc.enriched(0.17, target="Li6", percent=60.0)},
        density=9.4,
        name=name,
    )


tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
eurofer = yamc.Material(
    composition={"Fe": 0.89, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "C": 0.001},
    density=7.78,
    fraction_type="mass",
    name="eurofer",
)
front_breeder, rear_breeder = lithium_lead("front breeder"), lithium_lead("rear breeder")
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")
```

## Geometry

Each layer is a ring cut down to a 16 degree wedge, built in CadQuery and
meshed by yamc. The first wall and both breeder boxes are filled with tets, 2
cm across in the first wall and 5 cm in the breeder, for the tallies to bin
on; transport tracks on the surfaces either way. Outside the parts is void, closed by a vacuum box 10 cm
outside the module and the source.

```python
radius, half_angle, half_height = 400.0, np.radians(8.0), 50.0
layers = [  # part name, thickness in cm, material
    ("armour", 0.5, tungsten),
    ("first_wall", 2.0, eurofer),
    ("front_breeder", 25.0, front_breeder),
    ("rear_breeder", 25.0, rear_breeder),
    ("back_plate", 10.0, steel),
]


def wedge_of_ring(inner, outer):
    ring = cq.Workplane("XY").circle(outer).circle(inner).extrude(2 * half_height)
    reach = 2 * outer
    wedge = (
        cq.Workplane("XY")
        .polyline([(0, 0), (reach, -reach * np.tan(half_angle)), (reach, reach * np.tan(half_angle))])
        .close()
        .extrude(2 * half_height)
    )
    return ring.intersect(wedge).translate((0, 0, -half_height))


assembly = cq.Assembly()
inner = radius
for name, thickness, _ in layers:
    assembly.add(wedge_of_ring(inner, inner + thickness), name=name)
    inner += thickness

geometry = yamc.MeshGeometry.from_cadquery(
    assembly,
    {name: m for name, _, m in layers},
    tet_volumes=["first_wall", "front_breeder", "rear_breeder"],
    target_edge_length={"first_wall": 2.0, "front_breeder": 5.0, "rear_breeder": 5.0},
)
for name, volume in zip(geometry.volume_names, geometry.volume_measures):
    print(f"{name:>14}: {volume / 1e3:8.2f} litres")
print(f"{len(geometry.tetrahedra):,} tets")
```

```text
        armour:     5.59 litres
    first_wall:    22.42 litres
 front_breeder:   289.73 litres
  rear_breeder:   307.18 litres
    back_plate:   127.76 litres
151,540 tets
```

The volumes are those of the CAD solids: the armour, 16/360 of a ring 5 mm
thick, 400 cm in radius and 1 m tall, is 5.59 litres.

## Source and tallies

The source is a 14.06 MeV point 1 m in front of the middle of the module's
face. Four tallies:

- tritium production binned by material, which is per breeder box;
- the same on every tet, to see where in each box it is made;
- the same on a regular mesh through the middle of the module, independent of
  how the CAD was meshed;
- the damage energy on each tet of the first wall alone, with
  ``mesh=(geometry, "first_wall")``.

```python
source = yamc.NeutronSource(position=(radius - 100.0, 0.0, 0.0))
tritium_by_box = yamc.Tally(scores=["H3-production"], materials=[front_breeder, rear_breeder], name="tritium by box")
tritium_on_tets = yamc.Tally(scores=["H3-production"], mesh=geometry, name="tritium on tets")
grid = yamc.RegularRectangularMesh(lower_left=[395.0, -65.0, -5.0], upper_right=[465.0, 65.0, 5.0], shape=[70, 65, 1])
tritium_on_grid = yamc.Tally(scores=["H3-production"], mesh=grid, name="tritium on grid")
damage = yamc.Tally(scores=["damage-energy"], mesh=(geometry, "first_wall"), name="first wall damage")

model = yamc.Model(
    geometry=geometry,
    source=source,
    tallies=[tritium_by_box, tritium_on_tets, tritium_on_grid, damage],
    verbose=[],
)
results = model.simulate_transport(total_particles=10_000_000, seed=1)
```

## The source strength

A point source of strength ``S`` puts ``S / (4 pi d²)`` neutrons through each
square metre facing it at a distance ``d``. At 14.06 MeV a wall load of
1 MW/m² is 4.44e17 neutrons/m²/s, so 1 m away:

```python
mev = 1.602176634e-13  # J
strength = 1e6 / (14.06 * mev) * 4 * np.pi * 1.0**2
per_second = results.with_source_strength(strength)
print(f"source strength {strength:.3g} neutrons/s")
```

```text
source strength 5.58e+18 neutrons/s
```

## How much tritium, and from which box

Binned by material, and the same from the tets of each box added up:

```python
by_box = per_second[tritium_by_box].to("1/s")
on_tets = np.array(results[tritium_on_tets].mean) * strength
tet_names = np.array(geometry.tet_volume_names)
avogadro, tritium_molar_mass = 6.02214076e23, 3.016
for i, name in enumerate(["front_breeder", "rear_breeder"]):
    rate = by_box.mean[i]
    grams_a_day = rate * 86400 / avogadro * tritium_molar_mass
    print(
        f"{name:>14}: {rate:.4g} +/- {by_box.standard_deviation[i]:.2g} tritium atoms/s "
        f"({grams_a_day * 1e3:.3g} mg a day); its tets add to {on_tets[tet_names == name].sum():.4g}"
    )
per_source = sum(results[tritium_by_box].mean)
print(f"tritium atoms per source neutron: {per_source:.4f}")
```

```text
 front_breeder: 5.165e+16 +/- 1.2e+14 tritium atoms/s (22.4 mg a day); its tets add to 5.165e+16
  rear_breeder: 2.735e+16 +/- 9.9e+13 tritium atoms/s (11.8 mg a day); its tets add to 2.735e+16
tritium atoms per source neutron: 0.0142
```

Through the depth of the module, from each tet's distance from the axis, and
across a slice of the regular mesh:

```python
vertices = np.array(geometry.vertices)
centroids = vertices[np.array(geometry.tetrahedra)].mean(axis=1)
depth = np.hypot(centroids[:, 0], centroids[:, 1]) - (radius + 2.5)
in_breeder = np.isin(tet_names, ["front_breeder", "rear_breeder"])
edges = np.arange(0.0, 50.0 + 2.5, 2.5)
made, _ = np.histogram(depth[in_breeder], edges, weights=on_tets[in_breeder])
volume, _ = np.histogram(depth[in_breeder], edges, weights=np.array(geometry.tet_volumes)[in_breeder])

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
left.stairs(made / volume, edges)
left.axvline(25.0, color="grey", lw=0.8)
left.set_yscale("log")
left.set_xlabel("depth into the breeder [cm]")
left.set_ylabel("tritium made [atoms/(cm$^3$ s)]")
grid_rate = np.array(per_second[tritium_on_grid].to("1/(cm3 s)").to_numpy("mean"))[0][0]  # indexed [y, x]
image = right.imshow(
    grid_rate, extent=(395, 465, -65, 65), origin="lower", aspect="auto",
    norm=matplotlib.colors.LogNorm(vmin=grid_rate.max() / 100, vmax=grid_rate.max()), cmap="viridis",
)
image.cmap.set_under("white")
right.set_xlabel("x [cm]")
right.set_ylabel("y [cm]")
fig.colorbar(image, ax=right, label="tritium made [atoms/(cm$^3$ s)]")
fig.savefig("tritium.png", dpi=100)
```

![Tritium production against depth into the breeder, and on a slice through the module](blanket_module/tritium.png)

## Damage across the first wall

The NRT model turns damage energy into displacements, ``0.8 T / (2 E_d)`` atoms
for damage energy ``T``, with a displacement threshold ``E_d`` of 40 eV for
iron. Dividing by the atoms in each tet gives its dpa, and a year at full power
its dpa a year. Each tet is small, 0.3 cm³ on average, so its own result is
noisy; the plot sums the tets in 5 cm patches of the face, which is what a
designer would read off it:

```python
in_wall = tet_names == "first_wall"
wall_volumes = np.array(geometry.tet_volumes)[in_wall]
atoms_per_cm3 = sum(eurofer.get_atoms_per_barn_cm().values()) * 1e24
damage_energy = np.array(results[damage].mean)  # eV per source neutron, one per first-wall tet
seconds_per_year = 365.25 * 24 * 3600
dpa_a_year = 0.8 * damage_energy / (2 * 40.0) / (atoms_per_cm3 * wall_volumes) * strength * seconds_per_year
scored = damage_energy > 0
relative_error = np.array(results[damage].standard_deviation)[scored] / damage_energy[scored]

wall = centroids[in_wall]
along = np.degrees(np.arctan2(wall[:, 1], wall[:, 0]))
middle = (np.abs(along) < 1.0) & (np.abs(wall[:, 2]) < 5.0)
corner = (np.abs(along) > 6.5) & (np.abs(wall[:, 2]) > 42.0)
print(f"{in_wall.sum():,} first-wall tets, {scored.sum():,} scored, median statistical error {np.median(relative_error):.1%}")
print(f"middle of the face: {dpa_a_year[middle].mean():.2f} dpa a year")
print(f"corners:            {dpa_a_year[corner].mean():.2f} dpa a year")
print(f"whole first wall:   {np.average(dpa_a_year, weights=wall_volumes):.2f} dpa a year")

patches = (np.linspace(-56.0, 56.0, 23), np.linspace(-50.0, 50.0, 21))  # about 5 cm square
energy_sum, *_ = np.histogram2d(radius * np.radians(along), wall[:, 2], patches, weights=damage_energy)
volume_sum, *_ = np.histogram2d(radius * np.radians(along), wall[:, 2], patches, weights=wall_volumes)
patch_dpa = 0.8 * energy_sum / (2 * 40.0) / (atoms_per_cm3 * volume_sum) * strength * seconds_per_year
fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
image = ax.pcolormesh(*patches, patch_dpa.T, cmap="viridis")
ax.set_aspect("equal")
ax.set_xlabel("along the face [cm]")
ax.set_ylabel("z [cm]")
fig.colorbar(image, ax=ax, label="dpa a year")
fig.savefig("first_wall_dpa.png", dpi=100)
```

```text
70,298 first-wall tets, 70,290 scored, median statistical error 12.7%
middle of the face: 4.96 dpa a year
corners:            2.80 dpa a year
whole first wall:   4.05 dpa a year
```

![dpa a year across the first wall, in 5 cm patches](blanket_module/first_wall_dpa.png)

## What it shows

- **The front box makes two thirds of the tritium**, 22 mg a day against 12,
  at 1 MW/m². The production rises over the first 5 to 10 cm of breeder, as
  the 14 MeV neutrons slow down to where Li6 captures them best, then falls by
  a factor of three to the back of the rear box. The tets of each box add up to
  the tally binned by its material, so the two meshes describe the same
  answer.
- **Production follows the source, not the CAD.** On the regular mesh the
  rate peaks in the middle of the front face, nearest the source, and falls
  towards the sides, where neutrons leak out of a module with no neighbours.
  The regular mesh is independent of how the CAD was meshed, which makes it
  the one to compare against another code or another design.
- **The first wall's damage peaks in the middle of the face**, at 5 dpa a
  year, and falls to 2.8 in the corners, which are 25% further from the source
  and face it at a slant. The 2 cm tets are fine enough to resolve this but
  each holds 0.3 cm³, so a tet's own result carries a 13% statistical error,
  and the plot reads it in patches of about a hundred tets.

## Conclusion

A single module in front of a point source is a lower bound: in a full
machine neutrons scattered back from the rest of the blanket add to the flux
on every module, raising both the tritium and the damage. The workflow is the
same with the whole machine: the CAD goes in through CadQuery, the volumes the
tallies need are filled with tets, and a tet tally gives results that follow
the CAD's own shape, ready to pass to a thermal or structural model on the same
mesh.
