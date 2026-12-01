# Surface current

A surface tally counts particles crossing a surface: how many neutrons leave a
blanket, or reach the back of a shield, and at what energies and angles. The
model is a 14.06 MeV point source in a sphere of lithium lead 50 cm in radius,
inside a 30 cm steel shell.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"

breeder = yamc.Material(composition={"Pb": 0.83, "Li": 0.17}, density=9.4)
steel = yamc.materials.pnnl["Steel, Stainless 316"]
inner = yamc.Sphere(radius=50.0)
outer = yamc.Sphere(radius=80.0, boundary="vacuum")
geometry = yamc.Geometry(
    [
        yamc.Cell(region=inner.below, material=breeder),
        yamc.Cell(region=inner.above & outer.below, material=steel),
    ]
)
```

## Current above, below and net

``current-above`` counts crossings towards the surface's ``.above`` side, here
outwards, ``current-below`` crossings back inwards, and ``current-net`` the
difference, each per source neutron:

```python
currents = yamc.Tally(scores=["current-above", "current-below", "current-net"], surfaces=inner)
results = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[currents]).simulate_transport()
outwards, inwards, net = results[currents].mean
print(f"out {outwards:.3f}, back in {inwards:.3f}, net {net:.3f} per source neutron")
```

```text
out 5.458, back in 3.983, net 1.474 per source neutron
```

Each crossing counts, so a neutron that scatters back and forth across the
surface is counted every time, and both directions come out well above one.
The net is above one too: (n,2n) in the lead makes more neutrons than the
source gives.

## Leakage from a sphere

On the outer surface nothing comes back: a vacuum boundary removes every
particle that crosses it. So there ``current-above`` is the leakage and equals
``current-net``, and ``current-below`` is zero:

```python
leakage = yamc.Tally(scores=["current-above", "current-below", "current-net"], surfaces=outer)
results = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[leakage]).simulate_transport()
outwards, inwards, net = results[leakage].mean
print(f"out {outwards:.4f}, in {inwards:.4f}, net {net:.4f} per source neutron")
```

```text
out 0.6850, in 0.0000, net 0.6850 per source neutron
```

## Spectrum on a surface

``energy_bins`` bins the crossings by the particle's energy as it crosses:
the spectrum of the neutrons leaving the breeder and of those leaking out of
the steel:

```python
bins = yamc.group_structure("CCFE-709")
leaving_breeder = yamc.Tally(scores=["current-above"], surfaces=inner, energy_group_structure="CCFE-709")
leaking = yamc.Tally(scores=["current-above"], surfaces=outer, energy_group_structure="CCFE-709")
results = yamc.Model(
    geometry=geometry, source=yamc.NeutronSource(), tallies=[leaving_breeder, leaking]
).simulate_transport(total_particles=1_000_000)

lethargy = np.log(np.array(bins[1:]) / np.array(bins[:-1]))
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for label, tally in [("leaving the breeder", leaving_breeder), ("leaking out of the steel", leaking)]:
    ax.stairs(np.array(results[tally].mean) / lethargy, bins, label=label)
ax.set_xscale("log")
ax.set_xlim(1e-1, 2e7)
ax.set_xlabel("Energy [eV]")
ax.set_ylabel("current per unit lethargy per source neutron")
ax.legend()
fig.savefig("surface_spectra.png", dpi=100)
```

![Spectra of the neutrons crossing the two surfaces](surface_current/surface_spectra.png)

## Angular binning

``cosine_bins`` bins the crossings by the cosine of the angle between the
particle's direction and the surface normal, which points to ``.above``: 1 is
straight out, 0 grazing. A detector looking at the outer surface through a
collimator 10 degrees wide sees only the neutrons whose direction lies within
10 degrees of the normal:

```python
collimator = np.cos(np.radians(10.0))
angular = yamc.Tally(scores=["current-above"], surfaces=outer, cosine_bins=np.linspace(0.0, 1.0, 21).tolist())
seen = yamc.Tally(scores=["current-above"], surfaces=outer, cosine_bins=[0.0, collimator, 1.0])
results = yamc.Model(
    geometry=geometry, source=yamc.NeutronSource(), tallies=[angular, seen]
).simulate_transport(total_particles=1_000_000)

fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
ax.stairs(results[angular].mean, np.linspace(0.0, 1.0, 21))
ax.set_xlabel("cosine of the angle to the surface normal")
ax.set_ylabel("leakage per source neutron")
fig.savefig("angular_leakage.png", dpi=100)
print(f"within 10 degrees of the normal: {results[seen].mean[1] / sum(results[seen].mean):.1%} of the leakage")
```

```text
within 10 degrees of the normal: 4.2% of the leakage
```

![Leakage binned by the cosine of its angle to the surface normal](surface_current/angular_leakage.png)
