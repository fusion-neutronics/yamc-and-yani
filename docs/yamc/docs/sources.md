# Sources

!!! example "See it in use"
    Used in: [What TBR does my blanket give?](examples/tbr_sweep.md), [How much faster is variance reduction behind a shield?](examples/variance_reduction.md), [Can one sector stand for the whole machine?](examples/sector_model.md).

### Source

A source defines where, in what direction, and at what energy particles are born. All parameters are keyword-only.

```python
source = yamc.NeutronSource(
    position=(0, 0, 0),
    energy=14.06e6,
)
```

Defaults: origin at ``[0, 0, 0]``, 14.06 MeV, isotropic, neutron, strength 1.0.

``position`` accepts a plain ``(x, y, z)`` tuple and ``energy`` a single value in
eV as shorthand for a fixed point and a monoenergetic source. Pass an explicit
spatial or energy distribution (see below) when you need a ring, a spectrum, or
any other multi-location / multi-energy source.

The spatial, energy and angular distributions below live in the ``yamc.sources``
submodule (``yamc.sources.Discrete``, ``yamc.sources.Isotropic``, ...). The
``NeutronSource`` / ``PhotonSource`` builders themselves stay at the top level;
you can also ``from yamc import sources`` and write ``sources.Discrete(...)``.

### Spatial distributions

```python
# Fixed point, using the (x, y, z) tuple shorthand
source = yamc.NeutronSource(position=(0, 0, 0), energy=14.06e6)

# Cylindrical ring source (a bare ring). For a real tokamak plasma, with
# its shape and its density/temperature profiles, see
# "Parametric tokamak plasma source" below.
source = yamc.NeutronSource(
    # A full ring of radius 300 cm in the midplane: phi defaults to a full
    # turn and z to 0. Each takes a number or a distribution.
    position=yamc.sources.CylindricalRing(radius=300.0),
    energy=14.06e6,
)
```

Its birth sites, drawn with [``sample_n``](#sampling-birth-sites), seen from above:

```python
import matplotlib.pyplot as plt
import numpy as np

positions, _ = source.sample_n(2_000)
x, y, z = np.array(positions).T
fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
ax.scatter(x, y, s=1)
ax.set_aspect("equal")
ax.set_xlabel("x [cm]")
ax.set_ylabel("y [cm]")
fig.savefig("ring_source.png", dpi=100)
```

![Ring source birth sites, seen from above](sources/ring_source.png)

### Splitting a deep problem at a surface

A run can stop every particle that reaches a surface and save it, and a second
run can start from them. It helps when one part of a problem is run once and
the other many times (a machine, then several layouts of the shield around it),
or when each half needs a different treatment.

```python
split = yamc.Plane(axis="x", offset=15)  # a surface two cells share

first = model.simulate_transport(1_000_000, record_surfaces=split)
assert first.surface_source is not None  # None only without record_surfaces
first.surface_source.to_arrow("split.arrow")

second = yamc.Model(
    geometry=geometry,
    source=yamc.SurfaceSource.from_arrow("split.arrow").with_replays(10),
    tallies=[tally],
).simulate_transport()

mean = first[tally].mean[0] + second[tally].mean[0]
```

**Add the two runs' tallies.** The first scores what happens before a particle
first reaches the surface; the second everything after, including what comes
back through it. Give the second run the whole geometry, so that what comes
back is transported. A tally only the second run can reach is the second run's
alone.

**Results are per source particle of the first run**, in both. Each history of
the second run starts every particle, neutrons and photons, that one history of
the first sent through. Its standard errors therefore hold the first run's noise
as well as its own, and it has at most as many histories as the first run. It
runs all of them unless ``total_particles`` or another stop condition ends it
sooner.

**``with_replays(n)``** starts each particle ``n`` times with a share of its
weight. It lowers the noise the second run adds, not the first run's. When more
replays no longer lower the error, record more source particles.

The second run can only start what the first one caught. When a few rare
particles carry most of the answer, a first run without weight windows may catch
almost none of them, and the second then reads low with an error bar that does
not show it. Record under weight windows in that case. On a tokamak with a 3 m
concrete shield, 10 million histories without windows caught 3 of the fast
neutrons heading for the detector and gave a neutron dose far too low; 4 million
under windows caught 7 million, and two such runs came within 0.2 % and 3 % of
the unsplit dose, each with a standard error of 2 %.

Weight windows work in both runs. Windows made for the whole problem serve both
halves, and are the better choice when they can be made: behind 40 cm of iron
split at 5 cm they made the second run about 5 times more efficient, against
about 3 times for windows generated from the recording. Give a generation from a recording more histories than one
from an ordinary source: in the same problem, 2 of 42 runs under windows made
with 20,000 histories did worse than no windows, and none of 18 with 100,000. ``source.moved(rotation, translation)`` carries the particles into
a second model built in another frame, and ``source.to_dict()`` gives them as
columns. Recording needs a CSG surface that particles can cross (not a vacuum,
reflective or periodic one) and ``tracking_mode="surface"``; both runs are CPU
only.

### Source on a mesh

``yamc.sources.MeshDistribution`` spreads a source over the elements of a mesh:
the voxels of a ``RegularRectangularMesh``, the cells of a
``RegularCylindricalMesh``, or the tetrahedra of a tet ``MeshGeometry``. Each
element emits in proportion to its strength, from a point uniform within it.
Pass it as ``position=`` to ``NeutronSource`` or ``PhotonSource``.

```python
mesh = yamc.RegularRectangularMesh([0, 0, 0], [10, 10, 10], [2, 1, 1])
space = yamc.sources.MeshDistribution(mesh, strengths=[3.0, 1.0])
source = yamc.PhotonSource(position=space, energy=1e6)

print(space.num_elements)    # 2
print(space.total_strength)  # 4.0
```

Here three quarters of the photons are born in the voxel with ``x`` from 0 to
5 cm and one quarter in the other.

``strengths`` takes one non-negative value per element, in the order a tally
on the same mesh numbers its bins, so a mesh tally's ``mean`` can be passed in
directly. Omitted, each element's strength is its volume, which makes the
source uniform over the mesh. Elements with zero strength never emit. A list of
the wrong length, a NaN, infinite or negative value, or strengths that sum to
zero raise ``ValueError``. When the strengths are rates (particles per second),
``total_strength`` is the source rate to scale per-source-particle tallies by.

``cells=`` (a ``Cell`` or a list of them) or ``materials=`` (a ``Material`` or
a list) keeps each element's strength but has it emit only from the parts of it
inside those cells, or inside the cells filled with those materials. A decay
photon source on a voxel half filled with steel is then born in the steel, not
in the void beside it. These need the geometry, so they apply in a ``Model``
run; ``space.sample()`` on its own draws from the whole element.

A source whose strength falls off as a Gaussian from the middle of a 1 m cube:

```python
import matplotlib.pyplot as plt
import numpy as np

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

The tets of a CAD body with no strengths given, a source uniform through the
body, here a 10 cm sphere:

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

### Energy distributions

<!-- run-online: gamma_shield -->

```python
# Monoenergetic
energy = 14.06e6

# Discrete line spectrum, e.g. Co-60's two main decay gammas,
# 1.17 MeV and 1.33 MeV, emitted in ~equal intensity
energy = yamc.sources.Discrete([1.1732e6, 1.3325e6], [0.5, 0.5])

# Histogram (piecewise-constant) spectrum: n+1 ascending bin edges (eV) and one
# per-bin weight. Weights are per-bin probability mass and are normalized
# internally, so a raw multigroup flux per group can be passed directly. Here
# 30% of neutrons are born uniformly in [0, 1] MeV and 70% in [1, 20] MeV.
energy = yamc.sources.Histogram([0.0, 1e6, 20e6], [0.3, 0.7])

# The bin edges can also be a built-in group structure name instead of a list
# (e.g. "CCFE-709", "UKAEA-1102"); pass one weight per group. yamc.group_structure()
# returns the edges of any of them, and yamc.group_structure_names() lists them;
# see the table under Tallies > Energy binning.
energy = yamc.sources.Histogram("CCFE-709", flux_per_group)   # 709 weights

# Uniform range
energy = yamc.sources.Uniform(1e6, 20e6)

# Gaussian
energy = yamc.sources.Normal(14.06e6, 3e5)

# Density at a list of energies, linear in between
energy = yamc.sources.Tabular([1e6, 2e6, 3e6], [0.0, 1.0, 0.0])

# DT fusion neutron spectrum: a slightly lopsided peak, a yamc.sources.NeutronPeak,
# with the mean and width of Ballabio et al.
energy = yamc.sources.fusion_neutron_spectrum(ion_temp=20000.0)
# DD fusion neutron spectrum
energy = yamc.sources.fusion_neutron_spectrum(ion_temp=20000.0, reactants='DD')
# TT fusion neutron spectrum, spread from 0 to over 9 MeV
energy = yamc.sources.fusion_neutron_spectrum(ion_temp=20000.0, reactants='TT')
```

The D-T spectrum at an ion temperature of 20 keV: the ions' thermal motion
spreads the neutrons around 14.06 MeV.

```python
import matplotlib.pyplot as plt
import numpy as np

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

A plasma of deuterium and tritium makes D-D and T-T neutrons as well. The share of
each, the mean energy and the neutrons per second all follow from the fuel and the
ion temperature:

```python
fuel = {"D": 0.5, "T": 0.5}
fractions = yamc.sources.fusion_neutron_fractions(ion_temp=20e3, fuel=fuel)
sources = [
    yamc.NeutronSource(
        energy=yamc.sources.fusion_neutron_spectrum(ion_temp=20e3, reactants=reactants),
        strength=fraction,
    )
    for reactants, fraction in fractions.items()
]
print({reactants: round(fraction, 4) for reactants, fraction in fractions.items()})

energy = yamc.sources.fusion_neutron_mean_energy(ion_temp=20e3, fuel=fuel)
# Neutrons per second of a 500 MW plasma, for with_source_strength
rate = yamc.sources.fusion_neutron_rate(fusion_power=500e6, ion_temp=20e3, fuel=fuel)
print(f"{energy / 1e6:.3f} MeV, {rate:.3e} neutrons/s")
```

```text
{'DT': 0.9926, 'DD': 0.003, 'TT': 0.0044}
14.004 MeV, 1.783e+20 neutrons/s
```

The lines of a decay are in the decay data, so a radionuclide's gamma source can
come from a material of it rather than from a table typed in:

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

### Angular distributions

```python
direction = yamc.sources.Isotropic()                 # default, usually omitted
direction = yamc.sources.Monodirectional([0, 0, 1])  # beam in +z
```

### Parametric tokamak plasma source

`yamc.sources.tokamak_source()` builds a tokamak's neutron source from the
plasma itself (its shape, confinement mode, and ion density and temperature
profiles) rather than from a hand-placed ring.

Bind the common parameters with `functools.partial`, then override the sector
or fuel when calling the source factory.

```python
from functools import partial

import yamc

# Shape (cm, dimensionless)
shape = yamc.sources.TokamakShape(
    major_radius=906.0,
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_factor=0.44789,
)

make_plasma_source = partial(
    yamc.sources.tokamak_source,
    shape=shape,
    # Confinement mode: "L", "H" or "A"
    mode="H",
    # Ion density profile (m^-3, cm for the pedestal radius)
    ion_density_centre=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_pedestal=1.09e20,
    ion_density_separatrix=3e19,
    pedestal_radius=0.8 * 292.258,
    # Ion temperature profile (eV)
    ion_temperature_centre=45.9e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6.0,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
)

sources = make_plasma_source()
model = yamc.Model(geometry=geometry, source=sources, tallies=tallies)
```

Lengths are in cm, ion densities in m^-3, ion temperatures in eV and angles in
radians. The full argument list is in the [API reference](api.md).

The shape is its own object, `TokamakShape`, so it can be checked before any
source is built. It refuses an unphysical shape (a minor radius not less than
the major radius, a triangularity outside -1 to 1, a Shafranov factor of half
the minor radius or more) when it is constructed, and gives the plasma volume
and points on any flux surface. `vertical_shift` raises the whole plasma by a
height in cm, for a plasma whose midplane is not at `z = 0`:

```python
shape.volume()                  # plasma volume inside the boundary, cm^3
r, z = shape.evaluate(1.0, 0.0) # outboard midplane of the boundary, cm
```

`evaluate(rho, theta)` takes the normalised radius `rho` (0 on the magnetic
axis, 1 on the boundary) and the poloidal angle `theta` in radians. Either may
be a sequence, so a whole flux surface comes back in one call.

It returns a list of `NeutronSource`s. The plasma is split into 200 radial
shells in `rho`, each one source per reaction. A shell samples positions with
the neutron source density at `rho` times the volume element of the shape, so
neutrons are born along the flux surfaces, and emits the spectrum of its
reaction at its emission-weighted ion temperature. Strengths are normalised to sum to 1, so
the absolute neutron rate comes from the simulation's source rate. Pass the list
straight to `Model(source=...)`, as under
"Multiple sources and strength weighting" below.

#### Toroidal sectors

A wedge model only needs the matching wedge of plasma. `start_angle` and
`rotation_angle` are in radians; a negative `rotation_angle` sweeps the other
way.

```python
import math

sources = make_plasma_source(
    start_angle=0.0,
    rotation_angle=math.pi / 4,   # a 45 degree sector
)
```

#### Fuel

`fuel` takes atom fractions that sum to 1, and defaults to 50:50 D-T. The
supported species are `"D"` and `"T"`, giving T(d,n)4He, D(d,n)3He and T(t,2n)4He
neutrons.

```python
sources = make_plasma_source(fuel={"D": 1.0})          # D-D only
sources = make_plasma_source(fuel={"D": 0.4, "T": 0.6})
```

For 50:50 D-T fuel at reactor temperatures about 1% of the neutrons are not from
D-T: for the parameters above 0.5% are from D-D and 0.7% from T-T. The D-D ones
have a peak at 2.5 MeV. Those from T-T are spread from 0 to over 9 MeV, as the two
neutrons of a reaction share its energy with the alpha particle.

#### Plasma profiles

The profiles the source is built from are exposed on their own, for plotting
and for sanity-checking a parameter set. They depend only on the minor radius,
and each accepts a float or a sequence of floats.

```python
densities = yamc.sources.tokamak_ion_density(
    mode="H",
    ion_density_centre=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_pedestal=1.09e20,
    ion_density_separatrix=3e19,
    minor_radius=292.258,
    pedestal_radius=0.8 * 292.258,
    r=[0.0, 100.0, 292.258],           # cm
)

temperatures = yamc.sources.tokamak_ion_temperature(
    r=[0.0, 100.0, 292.258],
    mode="H",
    ion_temperature_centre=45.9e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6.0,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    minor_radius=292.258,
    pedestal_radius=0.8 * 292.258,
)
```

`tokamak_neutron_source_density()` completes the set: it gives the Bosch-Hale
reaction rate density in neutrons/s/m^3. Mapping flux coordinates onto
`(R, Z)`, with the elongation, triangularity and Shafranov shift applied, is
`TokamakShape.evaluate()` above.

Plotting the two profiles across the plasma:

```python
import matplotlib.pyplot as plt
import yamc

minor_radius = 292.258
pedestal_radius = 0.8 * minor_radius
radii = [i * minor_radius / 200 for i in range(201)]

densities = yamc.sources.tokamak_ion_density(
    mode="H",
    minor_radius=minor_radius,
    pedestal_radius=pedestal_radius,
    ion_density_centre=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_pedestal=1.09e20,
    ion_density_separatrix=3e19,
    r=radii,
)
temperatures = yamc.sources.tokamak_ion_temperature(
    mode="H",
    minor_radius=minor_radius,
    pedestal_radius=pedestal_radius,
    r=radii,
    ion_temperature_centre=45.9e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6.0,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
)

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
top.plot(radii, densities)
top.set_ylabel("Ion density [m$^{-3}$]")
bottom.plot(radii, temperatures)
bottom.set_xlabel("Minor radius [cm]")
bottom.set_ylabel("Ion temperature [eV]")
for axis in (top, bottom):
    axis.axvline(0.8 * minor_radius, ls="--", c="grey", lw=1, label="pedestal")
    axis.grid(True, alpha=0.3)
top.legend()
plt.show()
```

#### Plotting the emission

Sampling the sources shows the plasma's poloidal cross-section: the D-shape
from the triangularity, the elongation, and the emission concentrated near the
magnetic axis.

```python
import math

import matplotlib.pyplot as plt
import numpy as np
import yamc

sources = make_plasma_source()

# Share the points out between the sources by strength, the way the transport
# picks them. Sampling every source equally would instead give each shell the
# same weight, hiding both the peaked emission and the few D-D and T-T neutrons.
positions, sampled = yamc.sources.sample_n(sources, 40_000, seed=1)
radii = [math.hypot(x, y) for x, y, _ in positions]
heights = [z for _, _, z in positions]
energies = [energy / 1e6 for energy in sampled]

fig, ax = plt.subplots(figsize=(5, 6), layout="constrained")
scatter = ax.scatter(radii, heights, c=energies, s=1, cmap="plasma")
ax.set_xlabel("R [cm]")
ax.set_ylabel("Z [cm]")
ax.set_aspect("equal")
fig.colorbar(scatter, ax=ax, label="Birth energy [MeV]")
fig.savefig("tokamak_source.png", dpi=100)
```

![Tokamak plasma source birth sites, coloured by energy](sources/tokamak_source.png)

Emission crowds towards the magnetic axis, where the plasma is hottest, and
the sparse points at lower energies are the D-D and T-T neutrons, about 1.2% of
the yield for 50:50 D-T fuel at these temperatures.

### Stellarator plasma source

`yamc.sources.stellarator_source()` builds a stellarator's neutron source from
its shape and the same ion density and temperature profiles as the tokamak
source.

The shape is a `StellaratorShape`: R and Z as Fourier-Zernike series, in the
conventions of [DESC](https://github.com/PlasmaControl/DESC),

$$
R(\rho, \theta, \zeta) = \sum_{lmn} R_{lmn}\, \mathcal{R}_l^{|m|}(\rho)\, \Theta_m(\theta)\, \Phi_n(\zeta)
$$

and likewise for Z. $\mathcal{R}_l^{|m|}$ is the Zernike radial polynomial
($\mathcal{R}_l^{|m|}(1) = 1$, $l \ge |m|$, $l - |m|$ even), $\Theta_m$ is
$\cos(m\theta)$ for $m \ge 0$ and $\sin(|m|\theta)$ for $m < 0$, and $\Phi_n$
is $\cos(n N \zeta)$ for $n \ge 0$ and $\sin(|n| N \zeta)$ for $n < 0$, with
$N$ the number of field periods. $\rho$ is the square root of the normalised
toroidal flux and $\zeta$ the cylindrical toroidal angle. Each mode is an
`(l, m, n)` triple and coefficients are in cm. A rotating ellipse with five
field periods, $R = R_0 + a\rho\cos\theta + e\rho\cos(\theta - N\zeta)$ and
$Z = a\rho\sin\theta - e\rho\sin(\theta - N\zeta)$, is seven coefficients:

```python
import yamc

shape = yamc.sources.StellaratorShape(
    num_field_periods=5,
    r_modes=[(0, 0, 0), (1, 1, 0), (1, 1, 1), (1, -1, -1)],
    r_lmn=[600.0, 150.0, 50.0, 50.0],
    z_modes=[(1, -1, 0), (1, -1, 1), (1, 1, -1)],
    z_lmn=[150.0, -50.0, 50.0],
)

sources = yamc.sources.stellarator_source(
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
    pedestal_rho=0.8,
)
model = yamc.Model(geometry=geometry, source=sources, tallies=tallies)
```

The constructor refuses a shape whose surfaces reach $R \le 0$, self-intersect
or are not nested. `shape.evaluate(rho, theta, zeta)` gives $(R, Z)$ for floats
or sequences, and `shape.volume()` the plasma volume.

The plasma is split into 50 radial shells in $\rho$, each one source per
reaction. A shell samples positions with density $S(\rho)\, R\, |\tau|$, the
neutron source density times the volume element of the shape, and emits the
spectrum of its reaction at its emission-weighted ion temperature. Strengths are
normalised to sum to 1, and `fuel` works as for the tokamak source.

`start_angle` and `rotation_angle` (radians, defaults 0 and $2\pi$) cut the
plasma to a toroidal sector, as for the tokamak source. Give a sector model
the source of its own sector: half a field period between `"stellarator"`
boundaries takes `start_angle=0, rotation_angle=math.pi / nfp`. Each shell's
strength is its emission over the sector, exact for any sector, so a sector
that is not a whole number of half periods still weights the shells right.

The profiles are the tokamak ones with the minor radius replaced by $\rho$, so
`pedestal_rho` (between 0 and 1) places the pedestal. To plot them, call
`tokamak_ion_density()` / `tokamak_ion_temperature()` with `minor_radius=1`,
`pedestal_radius=pedestal_rho` and `r` set to the $\rho$ values.

#### From DESC

A DESC equilibrium already is this series. Its coefficients are in m:

<!-- doctest: skip -->
```python
import desc.io

eq = desc.io.load("equilibrium.h5")
shape = yamc.sources.StellaratorShape(
    num_field_periods=int(eq.NFP),
    r_modes=eq.R_basis.modes.tolist(),
    r_lmn=(100 * eq.R_lmn).tolist(),
    z_modes=eq.Z_basis.modes.tolist(),
    z_lmn=(100 * eq.Z_lmn).tolist(),
)
```

The W7-X equilibrium from
[DESC's examples](https://github.com/PlasmaControl/DESC/blob/master/desc/examples/W7-X_output.h5)
([MIT license](https://github.com/PlasmaControl/DESC/blob/master/LICENSE)),
converted this way, is in `docs/data/w7x_fourier_zernike.json`. Its flux surfaces at the start, a
quarter and half way through a field period, and where its neutrons are born:

```python exec="1" html="1" source="above"
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import yamc

shape = yamc.sources.StellaratorShape(**json.load(open("docs/data/w7x_fourier_zernike.json")))
sources = yamc.sources.stellarator_source(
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
    pedestal_rho=0.8,
)

# Birth sites, shared out between the sources by strength as the transport does.
points = np.array(yamc.sources.sample_n(sources, 300_000, seed=1)[0])
phi = np.arctan2(points[:, 1], points[:, 0])
major = np.hypot(points[:, 0], points[:, 1])

period = 2 * math.pi / shape.num_field_periods
thetas = np.linspace(0, 2 * math.pi, 200)
fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, fraction in zip(axes, (0.0, 0.25, 0.5)):
    zeta = fraction * period
    near = np.abs((phi - zeta + math.pi) % (2 * math.pi) - math.pi) < 0.01
    ax.scatter(major[near], points[near, 2], s=1, alpha=0.3, color="tab:orange", rasterized=True)
    for rho in (0.25, 0.5, 0.75, 1.0):
        r, z = shape.evaluate(rho, thetas, zeta)
        ax.plot(r, z, color="k", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("R [cm]")
    ax.set_title(f"{fraction:g} of a field period")
axes[0].set_ylabel("Z [cm]")
axes[3].scatter(points[::10, 0], points[::10, 1], s=0.5, alpha=0.2, color="tab:orange", rasterized=True)
axes[3].set_aspect("equal")
axes[3].set_xlabel("x [cm]")
axes[3].set_ylabel("y [cm]")
axes[3].set_title("birth sites, top view")
fig.tight_layout()

from io import StringIO as _S
_b = _S(); plt.savefig(_b, format="svg", bbox_inches="tight"); print(_b.getvalue())
```

Emission is concentrated on the magnetic axis, where the plasma is hottest.

#### From VMEC and VMEC++

A wout file stores $R$ and $Z$ on a set of radial surfaces in the basis
$\cos(m\theta - n\zeta)$ / $\sin(m\theta - n\zeta)$. VMEC2000, VMEC++ and
DESC's VMEC export all write it as classic NetCDF, which
`scipy.io.netcdf_file` reads:

<!-- doctest: skip -->
```python
from scipy.io import netcdf_file

with netcdf_file("wout_example.nc", mmap=False) as wout:
    arrays = {name: wout.variables[name].data.copy() for name in ("nfp", "xm", "xn", "rmnc", "zmns")}
```

The function below turns those arrays into a `StellaratorShape`. It splits
each term into the product basis, then fits every $(m, n)$ coefficient across
the surfaces with Zernike radial polynomials, choosing the degree by
cross-validation on alternate surfaces. It needs only numpy; copy it as it
stands. Here it runs on the arrays of the CTH-like equilibrium from
[VMEC++'s examples](https://github.com/proximafusion/vmecpp/blob/main/examples/data/wout_cth_like_fixed_bdy.nc)
([MIT license](https://github.com/proximafusion/vmecpp/blob/main/LICENSE.txt)),
kept in `docs/data/cth_like_wout.json`, and the fitted surfaces (lines) are drawn
over the wout's own (dots):

```python exec="1" html="1" source="above"
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import yamc


def zernike_radial(rho, ell, m):
    """R_l^m(rho) = (-1)^k rho^m P_k^(m, 0)(1 - 2 rho^2), k = (l - m) / 2."""
    x, p_prev, p = 1.0 - 2.0 * rho**2, np.zeros_like(rho), np.ones_like(rho)
    for j in range(1, (ell - m) // 2 + 1):
        if j == 1:
            p_prev, p = p, (m + 1) + 0.5 * (m + 2) * (x - 1.0)
            continue
        s = 2 * j + m
        p_prev, p = p, (
            (s - 1) * (s * (s - 2) * x + m**2) * p - 2 * (j + m - 1) * (j - 1) * s * p_prev
        ) / (2 * j * (j + m) * (s - 2))
    return (-1) ** ((ell - m) // 2) * rho**m * p


def shape_from_wout(nfp, xm, xn, rmnc, zmns, rmns=None, zmnc=None, max_degree=20):
    """A StellaratorShape from wout arrays (m, shape (ns, mn_mode))."""
    rho = np.sqrt(np.linspace(0.0, 1.0, len(rmnc)))
    folds = (np.arange(len(rho))[0::2], np.arange(len(rho))[1::2])

    def fit(values, m):
        def design(r, degree):
            return np.column_stack([zernike_radial(r, m + 2 * i, m) for i in range(degree + 1)])

        def held_out_error(degree):
            return max(
                np.abs(design(rho[b], degree) @ np.linalg.lstsq(design(rho[a], degree), values[a], rcond=None)[0] - values[b]).max()
                for a, b in (folds, folds[::-1])
            )

        degree = min(range(min(max_degree, len(folds[1]) - 2) + 1), key=held_out_error)
        return [m + 2 * i for i in range(degree + 1)], np.linalg.lstsq(design(rho, degree), values, rcond=None)[0]

    shape = {"num_field_periods": int(nfp)}
    for name, cos, sin in (("r", rmnc, rmns), ("z", zmnc, zmns)):
        columns = {}
        for j, (m, n) in enumerate(zip(np.asarray(xm, int), np.asarray(xn, int) // int(nfp))):
            c = 0.0 if cos is None else np.asarray(cos)[:, j]
            s = 0.0 if sin is None else np.asarray(sin)[:, j]
            m, sign, n = int(m), int(np.sign(n)), int(abs(n))
            # cos(a - b) = cos a cos b + sin a sin b, sin(a - b) = sin a cos b - cos a sin b
            terms = [((m, n), c), ((m, -n), -sign * s)]
            if m > 0:
                terms += [((-m, -n), sign * c), ((-m, n), s)]
            for mode, value in terms:
                columns[mode] = columns.get(mode, 0.0) + value
        modes, lmn = [], []
        for (m, n), values in columns.items():
            if np.all(np.asarray(values) == 0.0):
                continue
            ells, coefficients = fit(values, abs(m))
            modes += [(ell, m, n) for ell in ells]
            lmn += (100.0 * coefficients).tolist()
        shape[f"{name}_modes"], shape[f"{name}_lmn"] = modes, lmn
    return yamc.sources.StellaratorShape(**shape)


wout = json.load(open("docs/data/cth_like_wout.json"))
shape = shape_from_wout(**wout)

# The wout's own surfaces, summed from its Fourier coefficients (m to cm).
xm, xn = np.array(wout["xm"]), np.array(wout["xn"])
rmnc, zmns = 100 * np.array(wout["rmnc"]), 100 * np.array(wout["zmns"])
thetas = np.linspace(0, 2 * math.pi, 400)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, zeta in zip(axes, (0.0, math.pi / wout["nfp"])):
    phase = np.outer(thetas, xm) - xn * zeta
    for j in range(0, len(rmnc), 2):
        rho = math.sqrt(j / (len(rmnc) - 1))
        ax.plot(np.cos(phase) @ rmnc[j], np.sin(phase) @ zmns[j], ".", ms=1.5, color="tab:blue", rasterized=True)
        r, z = shape.evaluate(rho, thetas, zeta)
        ax.plot(r, z, color="k", lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("R [cm]")
    ax.set_title(f"zeta = {zeta:.2f}")
axes[0].set_ylabel("Z [cm]")
fig.tight_layout()

from io import StringIO as _S
_b = _S(); plt.savefig(_b, format="svg", bbox_inches="tight"); print(_b.getvalue())
```

The fit reproduces the stored surfaces to well under a millimetre, and unlike
interpolation between surfaces it follows the $\rho^{|m|}$ behaviour of the
coefficients near the magnetic axis, where emission peaks. For equilibria with
`lasym` set, pass `rmns` and `zmnc` too.

### Multiple sources and strength weighting

Pass a list of sources with relative strengths to ``Model()``.

<!-- doctest: skip -->
```python
source_a = yamc.NeutronSource(
    position=(0, 0, -7),
    energy=14.06e6,
    strength=2.0,
)
source_b = yamc.NeutronSource(
    position=(0, 0, 7),
    energy=2.5e6,
    strength=1.0,
)
model = yamc.Model(geometry=geometry, source=[source_a, source_b])
```

Each history picks its source with probability proportional to its strength,
so here two thirds of the particles start at ``z = -7`` with 14.06 MeV.

### Sampling birth sites

``sample_n(n)`` on a source draws ``n`` particles without running any
transport, returning their positions (cm) and energies (eV). For a list of
sources, ``yamc.sources.sample_n(sources, n, seed=None)`` draws ``n`` in all,
each from a source picked by strength exactly as transport picks them. That is
what a plot of a parametric plasma source (hundreds of sources, one per shell
and reaction) needs: the points follow the emission, and the D-D fraction is
right.

<!-- doctest: skip -->
```python
positions, energies = source_a.sample_n(1000)
positions, energies = yamc.sources.sample_n([source_a, source_b], 3000, seed=1)
```

### VTK-HDF source export

Sampled source points can be exported for [ParaView](https://www.paraview.org/) visualization.
``samples`` is the number of points in all: for a list of sources each point
comes from a source picked by strength, as transport picks them, and carries
its source's index as ``source_id``.

<!-- doctest: skip -->
```python
source.to_vtkhdf("source_points.vtkhdf", samples=1000)
yamc.sources.to_vtkhdf(plasma_sources, "plasma_points.vtkhdf", samples=50_000)
```

The viewer below is rendered live when these docs are built: it samples a tokamak-like cylindrical-ring plasma source, writes ``source_points.vtkhdf``, reads it back, and shows the sampled emission sites as a point cloud coloured by energy (drag to rotate, scroll to zoom).

```python exec="1" html="1"
import html
import math

import numpy as np
import pyvista as pv
from vtkmodules.vtkIOHDF import vtkHDFReader

import yamc

pv.OFF_SCREEN = True
source = yamc.NeutronSource(
    position=yamc.sources.CylindricalRing(
        radius=yamc.sources.Normal(300, 25),        # fuzzy major radius (cm)
        z=yamc.sources.Normal(0, 20),               # spread about the midplane
    ),
    energy=yamc.sources.Normal(14.06e6, 3e5),
)
source.to_vtkhdf("source_points.vtkhdf", samples=4000)

reader = vtkHDFReader()
reader.SetFileName("source_points.vtkhdf")
reader.Update()
points = pv.wrap(reader.GetOutput())

plotter = pv.Plotter(window_size=(760, 560))
plotter.add_mesh(points, scalars="energy", cmap="plasma", render_points_as_spheres=True,
                 point_size=5, show_scalar_bar=False)
plotter.add_axes()
plotter.camera_position = "iso"

doc = plotter.export_html(filename=None).read()
print(
    f'<iframe srcdoc="{html.escape(doc, quote=True)}" width="100%" height="580" '
    'style="border:1px solid #ddd;border-radius:4px"></iframe>'
)
```



