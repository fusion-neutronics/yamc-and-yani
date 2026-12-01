# Flux

The neutron flux, and the photon flux the neutrons make, in a spherical
blanket: a tungsten first wall, lithium lead and a steel shield around a
14.06 MeV point source. The same model is used on the other tally pages.

```python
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
first_wall_cell = yamc.Cell(region=plasma.above & first_wall.below, material=tungsten, name="first wall")
blanket_cell = yamc.Cell(region=first_wall.above & blanket.below, material=breeder, name="blanket")
shield_cell = yamc.Cell(region=blanket.above & shield.below, material=steel, name="shield")
geometry = yamc.Geometry(
    [yamc.Cell(region=plasma.below, name="plasma"), first_wall_cell, blanket_cell, shield_cell]
)
```

## Cell and material

A flux tally on cells scores each cell's track length per source neutron, in
cm; divided by the cell's volume it is the average flux. A tally on materials
does the same over every cell that material fills. With no stop condition the
run goes on until every bin passes the statistical checks:

```python
cell_flux = yamc.Tally(scores=["flux"], cells=[first_wall_cell, blanket_cell, shield_cell])
material_flux = yamc.Tally(scores=["flux"], materials=[tungsten, breeder, steel])
model = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[cell_flux, material_flux])
results = model.simulate_transport()

for name, by_cell, by_material in zip(
    ["first wall", "blanket", "shield"], results[cell_flux].mean, results[material_flux].mean
):
    print(f"{name}: {by_cell:.2f} cm (cell), {by_material:.2f} cm (material)")
```

```text
first wall: 31.63 cm (cell), 31.63 cm (material)
blanket: 898.61 cm (cell), 898.61 cm (material)
shield: 137.74 cm (cell), 137.74 cm (material)
```

Each material fills one cell here, so the two agree.

## Regular, cylindrical and tet mesh

A mesh tally scores the flux in every voxel, the shape of the field rather
than its average. A regular mesh over the whole model, and a cylindrical one
whose cells follow the sphere's symmetry better:

```python
regular = yamc.Tally(
    scores=["flux"],
    mesh=yamc.RegularRectangularMesh.from_domain(geometry, shape=[61, 61, 61]),
)
cylindrical = yamc.Tally(
    scores=["flux"],
    mesh=yamc.RegularCylindricalMesh(r_bounds=(0.0, 122.0), z_bounds=(-122.0, 122.0), shape=[61, 1, 61]),
)
model = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[regular, cylindrical])
results = model.simulate_transport(total_particles=1_000_000)

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
xy = np.array(results[regular].to_numpy("mean"))[0, :, 30, :] / 4.0**3  # per cm3
image = left.imshow(xy, extent=(-122, 122, -122, 122), origin="lower", norm="log")
left.set_title("regular mesh, y = 0")
left.set_xlabel("x [cm]")
left.set_ylabel("z [cm]")
fig.colorbar(image, ax=left, label="flux [1/cm2 per source neutron]")

cylinder = np.array(results[cylindrical].to_numpy("mean"))[0]  # (z, phi, r)
r = np.linspace(0, 122, 62)
volumes = np.pi * (r[1:] ** 2 - r[:-1] ** 2) * 4.0
right.semilogy((r[1:] + r[:-1]) / 2, cylinder[30, 0, :] / volumes)
right.set_title("cylindrical mesh, midplane")
right.set_xlabel("r [cm]")
right.set_ylabel("flux [1/cm2 per source neutron]")
fig.savefig("mesh_flux.png", dpi=100)
```

![Neutron flux on a regular and a cylindrical mesh](flux/mesh_flux.png)

A tet mesh follows the geometry exactly. A tet-meshed ``MeshGeometry`` of the
same blanket, from CadQuery (needs ``pip install "yamc[cad]"``), tallies on
its own tets:

```python
import cadquery as cq

assembly = cq.Assembly()
spheres = [cq.Workplane("XY").sphere(r) for r in (50.0, 52.0, 102.0, 122.0)]
for name, outer, inner in zip(["first wall", "blanket", "shield"], spheres[1:], spheres[:-1]):
    assembly.add(outer.cut(inner), name=name)
tet_blanket = yamc.MeshGeometry.from_cadquery(
    assembly,
    materials={"first wall": tungsten, "blanket": breeder, "shield": steel},
    tet_volumes=["blanket"],
    target_edge_length=8.0,
)
tet_flux = yamc.Tally(scores=["flux"], mesh=tet_blanket)
model = yamc.Model(geometry=tet_blanket, source=yamc.NeutronSource(), tallies=[tet_flux])
results = model.simulate_transport(total_particles=200_000)

centres = np.array(tet_blanket.vertices)[np.array(tet_blanket.tetrahedra)].mean(axis=1)
in_blanket = np.array([name == "blanket" for name in tet_blanket.tet_volume_names])
flux = np.array(results[tet_flux].mean) / np.array(tet_blanket.tet_volumes)
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
ax.semilogy(np.linalg.norm(centres[in_blanket], axis=1), flux[in_blanket], ".", ms=2)
ax.set_xlabel("distance from the source [cm]")
ax.set_ylabel("flux [1/cm2 per source neutron]")
fig.savefig("tet_flux.png", dpi=100)
```

![Neutron flux in each tet of the blanket, against its distance from the source](flux/tet_flux.png)

Every tet at the same depth has nearly the same flux, as the sphere's symmetry
says it must, and the scatter is the statistics of the smaller tets.

## Spectrum on a cell

``energy_bins`` takes any bin edges, and ``energy_group_structure`` a
standard group structure by name. The blanket's spectrum both ways:

```python
linear = yamc.Tally(scores=["flux"], cells=blanket_cell, energy_bins=np.linspace(0, 14.1e6, 142).tolist())
ccfe = yamc.Tally(scores=["flux"], cells=blanket_cell, energy_group_structure="CCFE-709")
model = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[linear, ccfe])
results = model.simulate_transport(total_particles=1_000_000)

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
left.stairs(results[linear].mean, np.array(linear.energy_bins) / 1e6)
left.set_xlabel("Energy [MeV]")
left.set_ylabel("flux per bin [cm per source neutron]")
left.set_yscale("log")
right.stairs(results[ccfe].mean, ccfe.energy_bins)
right.set_xscale("log")
right.set_xlim(1e-2, 2e7)
right.set_yscale("log")
right.set_xlabel("Energy [eV]")
fig.savefig("spectrum_bins.png", dpi=100)
```

![Blanket spectrum in 141 linear bins and in the CCFE-709 groups](flux/spectrum_bins.png)

Linear bins show the 14 MeV peak and the inelastic continuum below it but
squash everything under 100 keV into the first bin. The 709 log-spaced groups
show the whole spectrum, down to thermal energies, but per bin they fall with
the bins' shrinking widths at low energy.

## Spectrum on a lethargy scale

Dividing each group by its lethargy width, ``ln(E_upper / E_lower)``, takes
the bin widths out, so the plot's area is proportional to the flux. It is the
usual way to show a fusion spectrum:

```python
bins = np.array(ccfe.energy_bins)
per_lethargy = np.array(results[ccfe].mean) / np.log(bins[1:] / bins[:-1])
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
ax.stairs(per_lethargy, bins)
ax.set_xscale("log")
ax.set_xlim(1e-1, 2e7)
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("flux per unit lethargy [cm per source neutron]")
fig.savefig("spectrum_lethargy.png", dpi=100)
```

![Blanket spectrum per unit lethargy](flux/spectrum_lethargy.png)

## Gamma spectrum from secondary gammas

With ``transport_secondary_photons=True`` the photons that neutron collisions
make are transported too, and a tally with ``particle="photon"`` scores them:

```python
photon_spectrum = yamc.Tally(
    scores=["flux"], cells=blanket_cell, particle="photon", energy_bins=np.linspace(0, 10e6, 201).tolist()
)
model = yamc.Model(
    geometry=geometry, source=yamc.NeutronSource(), tallies=[photon_spectrum], transport_secondary_photons=True
)
results = model.simulate_transport(total_particles=500_000)

fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
ax.stairs(results[photon_spectrum].mean, np.array(photon_spectrum.energy_bins) / 1e6)
ax.set_yscale("log")
ax.set_xlabel("Photon energy [MeV]")
ax.set_ylabel("photon flux per bin [cm per source neutron]")
fig.savefig("photon_spectrum.png", dpi=100)
```

![Photon spectrum in the blanket](flux/photon_spectrum.png)

The lines are lead's: neutron inelastic scattering leaves Pb206, Pb207 and
Pb208 in excited states that decay by photon emission, Pb208's 2.6 MeV line
the highest of them.
