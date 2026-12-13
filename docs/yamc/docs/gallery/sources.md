# Sources gallery

*A gallery of one feature, each picture with the code that draws it. [Sources](../sources.md) explains every option used here, and the [Examples](../examples/index.md) put the features together into complete analyses.*

Where particles start, at what energy and in which direction. A source's
``sample_n`` draws birth sites and energies without running any transport,
which is how each source on this page is checked by eye. For a list of sources,
``yamc.sources.sample_n(sources, n)`` shares the ``n`` draws out by strength,
as transport picks between them.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc
```

## Point source

Neutrons from a D-T plasma are not all 14.06 MeV: the ions' thermal motion
spreads them out. ``fusion_neutron_spectrum`` gives that spread for an ion
temperature, here 20 keV:

```python
point = yamc.NeutronSource(
    position=(0.0, 0.0, 0.0),
    energy=yamc.sources.fusion_neutron_spectrum(ion_temp=20e3),
)
positions, energies = point.sample_n(100_000)
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.hist(np.array(energies) / 1e6, bins=100)
ax.set_xlabel("Energy [MeV]")
ax.set_ylabel("Neutrons")
fig.savefig("point_source_energy.png", dpi=100)
```

![Energy of D-T neutrons from a 20 keV plasma](sources/point_source_energy.png)

## Ring source

A ring of radius 300 cm in the midplane, the simplest stand-in for a tokamak
plasma. The direction is isotropic unless given:

```python
ring = yamc.NeutronSource(
    position=yamc.sources.CylindricalRing(radius=300.0),
)
positions, _ = ring.sample_n(2_000)
x, y, z = np.array(positions).T
fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
ax.scatter(x, y, s=1)
ax.set_aspect("equal")
ax.set_xlabel("x [cm]")
ax.set_ylabel("y [cm]")
fig.savefig("ring_source.png", dpi=100)
```

![Ring source birth sites, seen from above](sources/ring_source.png)

## Tokamak source

``tokamak_source`` builds a plasma source from the shape of the plasma and its
density and temperature profiles. It returns one source per small region of the
plasma (15,836 here), each with its share of the emission as its strength, so
the emission follows the hot dense core.
The shape is the one the [CSG tokamak](geometry.md#csg-tokamak) is built
around, so the plasma source and the first wall fit each other.

```python
shape = yamc.sources.TokamakShape(
    major_radius=906.0,
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_factor=0.44789,
)
plasma = yamc.sources.tokamak_source(
    shape=shape,
    mode="H",
    ion_density_centre=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_pedestal=1.09e20,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6.0,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    pedestal_radius=0.8 * shape.minor_radius,
)


# Birth sites shared out between the sources by strength, as transport picks them.
positions, energies = (np.array(a) for a in yamc.sources.sample_n(plasma, 40_000, seed=1))
radius = np.hypot(positions[:, 0], positions[:, 1])
fig, ax = plt.subplots(figsize=(5, 6), layout="constrained")
points = ax.scatter(radius, positions[:, 2], c=energies / 1e6, s=1, cmap="plasma")
ax.set_aspect("equal")
ax.set_xlabel("R [cm]")
ax.set_ylabel("z [cm]")
fig.colorbar(points, label="Energy [MeV]")
fig.savefig("tokamak_source.png", dpi=100)
print(f"{len(plasma)} sources")
```

![Tokamak plasma source birth sites, coloured by energy](sources/tokamak_source.png)

The few points near 2.5 MeV are D-D neutrons, which the plasma makes alongside
the D-T ones.

## Stellarator source

The same for a stellarator, from a ``StellaratorShape``. Seen from above, the
five field periods show:

```python
stellarator_shape = yamc.sources.StellaratorShape(
    num_field_periods=5,
    r_modes=[(0, 0, 0), (1, 1, 0), (1, 1, 1), (1, -1, -1)],
    r_lmn=[600.0, 150.0, 50.0, 50.0],
    z_modes=[(1, -1, 0), (1, -1, 1), (1, 1, -1)],
    z_lmn=[150.0, -50.0, 50.0],
)
stellarator_plasma = yamc.sources.stellarator_source(
    shape=stellarator_shape,
    mode="H",
    ion_density_centre=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_pedestal=1.09e20,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6.0,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    pedestal_rho=0.8,
)
positions = np.array(yamc.sources.sample_n(stellarator_plasma, 40_000, seed=1)[0])
fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
ax.scatter(positions[:, 0], positions[:, 1], s=1, alpha=0.3)
ax.set_aspect("equal")
ax.set_xlabel("x [cm]")
ax.set_ylabel("y [cm]")
fig.savefig("stellarator_source.png", dpi=100)
```

![Stellarator plasma source birth sites, seen from above](sources/stellarator_source.png)

## Gamma source

Photon sources take the same distributions. The lines of a decay are in the
decay data, so a radionuclide's gamma source comes from a material of it
rather than from a table typed in. Co-60:

```python
yamc.transmutation_decay_data = "endf-b8.1"

cobalt = yamc.Material(composition={"Co60": 1.0}, density=8.9, volume=1.0)
energies, rates = cobalt.decay_photon_spectrum()
for energy, rate in zip(energies, rates):
    if rate > 1e-3 * max(rates):
        print(f"{energy / 1e6:.4f} MeV: {rate:.3e} photons/s")
co60 = yamc.PhotonSource(energy=yamc.sources.Discrete(energies, rates))
```

```text
1.1732 MeV: 3.721e+14 photons/s
1.3325 MeV: 3.726e+14 photons/s
```

Two lines of equal intensity, from 1 cm3 of Co-60.

The same call on a material irradiated with ``material.transmute`` gives the
decay photons of everything the irradiation made, which is the source for a
shutdown dose calculation; see the [Variance reduction](../examples/variance_reduction.md)
example's photon flask for this source in a shield.

## Regular mesh source

A source spread over the voxels of a mesh, each voxel emitting in proportion to
its strength. Here the strength falls off from the middle of a 1 m cube, as a
Gaussian:

```python
cube = yamc.RegularRectangularMesh(lower_left=[-50, -50, -50], upper_right=[50, 50, 50], shape=[20, 20, 20])
centres = np.linspace(-47.5, 47.5, 20)
z, y, x = np.meshgrid(centres, centres, centres, indexing="ij")  # tally bin order: x fastest
strengths = np.exp(-(x**2 + y**2 + z**2) / (2 * 20.0**2)).ravel()
mesh_source = yamc.NeutronSource(
    position=yamc.sources.MeshDistribution(cube, strengths=strengths.tolist())
)
positions, _ = mesh_source.sample_n(20_000)
fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
ax.hist2d(np.array(positions)[:, 0], np.array(positions)[:, 1], bins=20, range=[[-50, 50], [-50, 50]])
ax.set_aspect("equal")
ax.set_xlabel("x [cm]")
ax.set_ylabel("y [cm]")
fig.savefig("mesh_source.png", dpi=100)
```

![Birth sites of a Gaussian source on a regular mesh](sources/mesh_source.png)

The strengths are in the order a tally on the same mesh numbers its bins, so a
mesh tally's ``mean`` can become a source directly.

## Tet mesh source

A tet mesh of a CAD body can carry a source too, one strength per tet. With no
strengths each tet emits in proportion to its volume, a source uniform through
the body: here a 10 cm sphere meshed with tets (needs ``pip install "yamc[cad]"``).

```python
import cadquery as cq

assembly = cq.Assembly()
assembly.add(cq.Workplane("XY").sphere(10.0), name="pellet")
pellet = yamc.MeshGeometry.from_cadquery(
    assembly,
    materials={"pellet": yamc.Material(composition={"Li6": 1.0}, density=0.46)},
    tet_volumes=["pellet"],
    target_edge_length=2.0,
)
tet_source = yamc.NeutronSource(position=yamc.sources.MeshDistribution(pellet))
positions, _ = tet_source.sample_n(20_000)
radius = np.linalg.norm(np.array(positions), axis=1)
fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
ax.hist(radius, bins=50, density=True, label="sampled")
r = np.linspace(0, 10, 100)
ax.plot(r, 3 * r**2 / 10**3, label="uniform sphere")
ax.set_xlabel("Birth radius [cm]")
ax.legend()
fig.savefig("tet_source.png", dpi=100)
```

![Radius of the birth sites in a tet-meshed sphere, against a uniform sphere](sources/tet_source.png)
