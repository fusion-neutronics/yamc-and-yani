# How much faster does variance reduction get a deep-shielding answer?

Most fusion shielding questions ask for a result behind metres of concrete or
steel, where an analog simulation sends almost no particles. Variance reduction
spends the run's time where the tally needs it, without changing the answer.
yamc has two techniques: survival biasing, which keeps particles alive through
absorbing material, and weight windows, which split particles as they go deeper
and roulette them where they are not needed.

Every section below is a complete problem, run once without variance reduction
and once with it, for the same wall-clock time. The timings are from 2 CPU
cores. A machine with more cores finishes each run sooner, but the comparison
between the two runs comes out the same.

**Uses:** [weight windows](../weight_windows.md) and survival biasing
([Models](../models.md)), mesh [tallies](../tallies.md), stop conditions
([Simulate transport](../simulate_transport.md)) and mesh slices of the
[results](../results.md).

## Survival biasing for the tritium breeding ratio

A breeder blanket absorbs most of the neutrons that enter it: that is its job.
In an analog run each history ends at its first absorption, wherever that is.
With survival biasing a neutron is never absorbed outright; at each collision
its weight drops by the chance it would have been absorbed, and it carries on.
More of each history scores, so the tally converges in fewer histories, though
each history takes longer.

The blanket is a 50 cm shell of lithium orthosilicate, enriched to 60% Li6,
around a 1 m radius void with a 14.06 MeV point source at the centre. The tally
is the tritium production in the blanket, which per source neutron is the
tritium breeding ratio.

```python
import time

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"

breeder = yamc.Material(
    composition={"Li": yamc.enriched(4, target="Li6", percent=60.0), "Si": 1, "O": 4},
    density=2.4,
)
first_wall = yamc.Sphere(radius=100)
outer = yamc.Sphere(radius=150, boundary="vacuum")
void = yamc.Cell(region=first_wall.below)
blanket = yamc.Cell(region=first_wall.above & outer.below, material=breeder)
tbr = yamc.Tally(scores=["H3-production"], cells=blanket, name="tbr")
blanket_geometry = yamc.Geometry([void, blanket])

analog_blanket = yamc.Model(geometry=blanket_geometry, source=yamc.NeutronSource(), tallies=[tbr])
biased_blanket = yamc.Model(
    geometry=blanket_geometry,
    source=yamc.NeutronSource(),
    tallies=[tbr],
    variance_reduction=[yamc.SurvivalBiasing()],
)
for name, blanket_model in [("analog", analog_blanket), ("survival biasing", biased_blanket)]:
    blanket_model.convergence_targets = [yamc.ConvergenceTarget("relative_error", 0.0005, tally="tbr")]
    run = blanket_model.simulate_transport()
    print(
        f"{name}: TBR {run[tbr].mean[0]:.4f} +/- {run[tbr].standard_deviation[0]:.4f} "
        f"after {run[tbr].n_histories:,} neutrons in {run.elapsed:.0f} s"
    )
```

Each run stops as soon as the TBR is known to 0.05%:

```text
analog: TBR 0.8970 +/- 0.0004 after 5,003,260 neutrons in 40 s
survival biasing: TBR 0.8968 +/- 0.0004 after 2,103,260 neutrons in 23 s
```

The biased run gets to the same precision with less than half the neutrons,
in 23 seconds rather than 40: each history takes longer, as it no longer ends
at the first absorption, but scores more. The two TBRs agree within their
errors. ``SurvivalBiasing()`` needs no arguments; its roulette settings are the
usual defaults.

Survival biasing helps where histories end in absorption. It does not get
particles through a thick shield, which is what the weight windows below do.

## Weight windows for neutrons in a bioshield

A tokamak hall is a cylinder 8 m across and 6 m high, with concrete walls, floor
and roof 2 m thick and a metre of air outside them. Neutrons of 14.06 MeV are
born on a ring of 2 m radius in the middle of the hall, roughly where the plasma
would be. The question is the neutron flux everywhere, and outside the shield in
particular, where people work.

```python
concrete = yamc.materials.pnnl["Concrete, Portland"]
air = yamc.materials.pnnl["Air (dry, near sea level)"]

hall = (
    yamc.Cylinder(axis="z", radius=400).below
    & yamc.Plane(axis="z", offset=-300).above
    & yamc.Plane(axis="z", offset=300).below
)
shield = (
    yamc.Cylinder(axis="z", radius=600).below
    & yamc.Plane(axis="z", offset=-500).above
    & yamc.Plane(axis="z", offset=500).below
)
outside = (
    yamc.Cylinder(axis="z", radius=700, boundary="vacuum").below
    & yamc.Plane(axis="z", offset=-600, boundary="vacuum").above
    & yamc.Plane(axis="z", offset=600, boundary="vacuum").below
)
geometry = yamc.Geometry(
    [
        yamc.Cell(region=hall, material=air, name="hall"),
        yamc.Cell(region=shield & ~hall, material=concrete, name="bioshield"),
        yamc.Cell(region=outside & ~shield, material=air, name="outside"),
    ]
)

source = yamc.NeutronSource(
    position=yamc.sources.CylindricalRing(radius=200.0),
)

mesh = yamc.RegularRectangularMesh.from_domain(geometry, shape=54_400)
flux = yamc.Tally(scores=["flux"], mesh=mesh, name="flux")
model = yamc.Model(geometry=geometry, source=source, tallies=[flux])
```

``from_domain`` fits the mesh to the geometry's bounding box and shares the
54,400 voxels out as near-cubes: 40 × 40 × 34 here, 35 cm on a side, so the
wall is about six voxels thick.

### Generating the windows

``generate_weight_windows`` makes the windows on the tally's mesh. It runs
two short passes with every density reduced, and each pass stops once the flux
it scores has converged, so there is no particle count to choose. The
reduction is chosen from the shield's optical depth.

```python
start = time.perf_counter()
windows = model.generate_weight_windows(yamc.WeightWindowGeneratorDeGVR(mesh=mesh))
generation_time = time.perf_counter() - start
```

```text
DeGVR auto density_reduction: N = 5.00 (estimated optical depth tau = 33.38)
```

The shield is 33 mean free paths thick for a 14 MeV neutron, so the passes ran
with every density divided by 5 and then by 2.5. They took 27 minutes:
7 minutes for 9.5 million histories in the first pass and 20 for 2.1 million in
the second, which already runs with windows and follows each neutron's split
copies through the concrete. ``windows.generation`` gives these numbers, and
both passes stopped on ``convergence_targets``, which means the windows were
built from a converged flux.

### Running with the windows, and without

The production run gets the windows and 15 minutes. The analog run gets the
same 15 minutes plus the 27 the windows took to make, so both cost the same
time:

```python
ww_model = yamc.Model(
    geometry=geometry, source=source, tallies=[flux], variance_reduction=[windows]
)
ww = ww_model.simulate_transport(max_runtime=(15, "min"))
analog = model.simulate_transport(max_runtime=generation_time + ww.elapsed)
```

In its 42 minutes the analog run follows 64 million neutrons. The run with
windows follows 0.8 million source neutrons in its 15 minutes, which split into
59 million particles on their way through the wall.

### Results

The flux on a slice through the middle of the hall, with its relative error
below it. A voxel that nothing reached is left white. The plotting function is
used again in the sections below.

```python
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


def plot_slice(runs, geometry, label, filename):
    """Each run's mean and relative error on the xz slice through the mesh's middle."""
    outline = geometry.sample_slice(basis="xz")
    edges = np.where(np.array(outline.edges("material")), 1.0, np.nan)
    fig, axes = plt.subplots(2, len(runs), figsize=(10, 8), sharex=True, sharey=True, layout="constrained")
    for column, (title, result) in enumerate(runs.items()):
        mean = result.extract_mesh_slice(basis="xz")
        rel_err = np.array(result.extract_mesh_slice(basis="xz", value="relative_error"))
        unscored = np.array(mean) == 0
        top = np.max(mean)
        mean_map = axes[0, column].imshow(
            np.ma.masked_where(unscored, mean), extent=mean.extent, origin="lower", norm=LogNorm(top * 1e-10, top)
        )
        error_map = axes[1, column].imshow(
            np.ma.masked_where(unscored, rel_err), extent=mean.extent, origin="lower", vmin=0, vmax=1, cmap="magma_r"
        )
        axes[0, column].set_title(title)
        axes[1, column].set_xlabel("x [cm]")
    for ax in axes.flat:
        ax.imshow(edges, extent=outline.extent, origin="lower", cmap="gray", interpolation="nearest")
    for ax in axes[:, 0]:
        ax.set_ylabel("z [cm]")
    fig.colorbar(mean_map, ax=axes[0], label=label)
    fig.colorbar(error_map, ax=axes[1], label="relative error")
    fig.savefig(filename, dpi=100)


runs = {"Analog": analog[flux], "Weight windows": ww[flux]}
plot_slice(runs, geometry, "neutron flux [cm per source neutron]", "bioshield_flux_maps.png")
```

![Neutron flux and its relative error, analog and with weight windows](variance_reduction/bioshield_flux_maps.png)

The analog run gets most of the way into the wall, but its outer part is
reached only a few times, with errors near 100%, and almost nothing gets out. With the windows every voxel scores, through the wall and in the air
outside it. The same along a line through the wall, just above the midplane:

```python
x_centers, y_centers, z_centers = (np.array(c) for c in mesh.centers)
# An open circle and a cross stay visible where the two runs lie on top of each other.
markers = {"Analog": "o", "Weight windows": "x"}
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for title, result in runs.items():
    # The middle row of the middle xz slice: a line along x.
    middle_row = len(z_centers) // 2
    mean = np.array(result.extract_mesh_slice(basis="xz"))[middle_row]
    error = mean * np.array(result.extract_mesh_slice(basis="xz", value="relative_error"))[middle_row]
    scored = mean > 0
    ax.errorbar(
        x_centers[scored], mean[scored], yerr=error[scored], fmt=markers[title], mfc="none", ms=8, capsize=2, label=title
    )
for wall in (-600, -400, 400, 600):
    ax.axvline(wall, color="grey", lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("x [cm]")
ax.set_ylabel("neutron flux [cm per source neutron]")
ax.legend()
fig.savefig("bioshield_flux_profile.png", dpi=100)
```

![Neutron flux along a line through the wall](variance_reduction/bioshield_flux_profile.png)

The flux falls by seven orders of magnitude across the 2 m of concrete. In the
air outside it the windows put about 20% error on each voxel. To count it over
every voxel beyond the shield:

```python
zc, yc, xc = np.meshgrid(z_centers, y_centers, x_centers, indexing="ij")
radius = np.hypot(xc, yc)
beyond_shield = ((radius > 600) | (abs(zc) > 500)) & (radius < 700)
for title, result in runs.items():
    mean = result.to_numpy("mean")[0][beyond_shield]
    rel_err = result.to_numpy("rel_err")[0][beyond_shield]
    scored = mean > 0
    print(
        f"{title}: {np.mean(scored):.0%} of the voxels beyond the shield scored, "
        f"median relative error {np.median(rel_err[scored]):.2f}"
    )
```

```text
Analog: 2% of the voxels beyond the shield scored, median relative error 1.00
Weight windows: 100% of the voxels beyond the shield scored, median relative error 0.19
```

Windows change how many particles go where, not the answer. Where both runs
converged, inside the hall and the first part of the wall, they agree:

```python
a, w = analog[flux].to_numpy("mean"), ww[flux].to_numpy("mean")
both = (analog[flux].to_numpy("rel_err") < 0.05) & (ww[flux].to_numpy("rel_err") < 0.05) & (a > 0)
print(f"{both.sum()} voxels, median ratio {np.median(w[both] / a[both]):.4f}")
```

```text
10784 voxels, median ratio 0.9999
```

### What the windows did

```python
print(ww.weight_window_stats)
```

```text
{'histories': 798613, 'particles': 58833548, 'max_particles_per_history': 10006,
 'checks': 1801817301, 'no_window': 0, 'split_events': 22775378,
 'split_copies': 58007786, 'max_split_copies_per_history': 10000,
 'splits_capped_at_max_split': 473712, 'split_budget': 10000,
 'histories_at_split_budget': 263, 'splits_cut_short': 1632660,
 'roulette_kills': 32447747, 'roulette_survivals': 7294919,
 'weight_floor_roulettes': 0, 'weight_floor_kills': 0}
```

Every collision found a window (``no_window`` is 0), and 263 of 0.8 million
histories, 0.03%, reached the split budget, well below the 5% at which the run
warns. About 2% of splits wanted more than ``max_split`` copies: neighbouring
voxels whose windows differ by more than a factor of 10, as the flux does across
35 cm of concrete. A finer mesh would bring that down, at the cost of a longer
generation. [Judging windows](../weight_windows.md#judging-windows) goes
through each of these.

## Weight windows for a photon source

<!-- run-online: weight_windows -->

An activated component goes into a transport flask: a steel can with a 2 cm
liner, 20 cm of lead and a 3 cm steel skin, standing in the middle of a room.
The component is a Co-60 source at the flask's centre, emitting its two gamma
lines. The question is the photon flux in the room around the flask.

```python
yamc.photon_cross_section_data = "endf-b8.1"

steel = yamc.materials.pnnl["Steel, Stainless 316"]
lead = yamc.materials.pnnl["Lead"]


def can(radius, half_height, boundary=None):
    return (
        yamc.Cylinder(axis="z", radius=radius, boundary=boundary).below
        & yamc.Plane(axis="z", offset=-half_height, boundary=boundary).above
        & yamc.Plane(axis="z", offset=half_height, boundary=boundary).below
    )


cavity, liner, shield, skin = can(30, 50), can(32, 52), can(52, 72), can(55, 75)
room = can(100, 100, boundary="vacuum")
flask_geometry = yamc.Geometry(
    [
        yamc.Cell(region=cavity, material=air, name="cavity"),
        yamc.Cell(region=liner & ~cavity, material=steel, name="liner"),
        yamc.Cell(region=shield & ~liner, material=lead, name="lead"),
        yamc.Cell(region=skin & ~shield, material=steel, name="skin"),
        yamc.Cell(region=room & ~skin, material=air, name="room"),
    ]
)
co60 = yamc.PhotonSource(energy=yamc.sources.Discrete([1.173e6, 1.332e6], [1.0, 1.0]))
flask_mesh = yamc.RegularRectangularMesh.from_domain(flask_geometry, shape=125_000)  # 4 cm voxels
photon_flux = yamc.Tally(scores=["flux"], mesh=flask_mesh, particle="photon", name="photon_flux")
flask = yamc.Model(geometry=flask_geometry, source=co60, tallies=[photon_flux])
```

The flask wall is 22 mean free paths thick for these photons. The windows are
for photons, so the generator is told so, and each pass is capped at 30
minutes:

```python
start = time.perf_counter()
photon_windows = flask.generate_weight_windows(
    yamc.WeightWindowGeneratorDeGVR(mesh=flask_mesh, particle="photon"),
    max_runtime=(30, "min"),
)
generation_time = time.perf_counter() - start

ww = yamc.Model(
    geometry=flask_geometry, source=co60, tallies=[photon_flux], variance_reduction=[photon_windows]
).simulate_transport(max_runtime=(10, "min"))
analog = flask.simulate_transport(max_runtime=generation_time + ww.elapsed)

plot_slice(
    {"Analog": analog[photon_flux], "Weight windows": ww[photon_flux]},
    flask_geometry, "photon flux [cm per source photon]", "flask_flux_maps.png",
)
```

![Photon flux around the flask and its relative error, analog and with weight windows](variance_reduction/flask_flux_maps.png)

The analog run gets through the lead only a few times in 50 minutes and
reaches 3% of the room. With the windows every voxel of the room scores, but
with a median relative error of 0.59, and the error map shows straight streaks
running out from the flask.

The generation shows why. Uncapped, on the same flask in a larger room with
10 cm voxels, the second pass had not converged after 1 h 45 min. Here it stopped at a ``bin_relative_error`` of
0.59 against the 0.1 it aims for, after 1.1 million histories that made 436
million particles:

```python
g = photon_windows.generation
print(g["asymptotic"]["stop_reason"], g["asymptotic"]["bin_relative_error"])
s = g["asymptotic"]["weight_window_stats"]
print(s["particles"], s["checks"], s["splits_capped_at_max_split"] / s["split_events"])
```

```text
max_runtime 0.594
435563589 134907463 0.14
```

A window acts only where a particle collides. In lead the windows fall by more
than ``max_split`` from one 4 cm voxel to the next, so 14% of splits are cut
short and photons leave the lead heavier than the windows outside it. Outside
is air, where a photon almost never collides, so nothing splits it: each
heavy photon crosses the room as one track, and those tracks are the streaks.
The neutrons in the bioshield had the same air outside but left the concrete
much closer to their windows, after many collisions per voxel.
