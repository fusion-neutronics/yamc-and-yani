# How much does a shield cut the dose beside a port plug pulled out for maintenance?

After a year of DT operation the machine is shut down and a port plug is
pulled out of its port and set down in the hall for maintenance. A worker has
to stand in front of it, facing the end that faced the plasma. How high is the
dose rate there, how much does a thin tungsten wall put up between the plug
and the worker take off it, and which radionuclides set it?

The machine changes along the way: the shield wall is not there during
operation, the plug moves out of its port, and in the end the plug is taken
away to storage. yamc follows all of this in one model and one run: the plug
and the shield are bodies, and each step of the schedule says where they are.

**Uses:** [bodies](../geometry.md#bodies) ([Geometry](../geometry.md)), layouts
on a pulse schedule ([Simulate decay photons](../simulate_decay_photons.md#a-machine-that-changes-between-steps)),
dose coefficients on a mesh [tally](../tallies.md) and unit conversion of the
[results](../results.md).

## Materials

The vessel and the plug are 316 stainless steel with 0.1% cobalt, the impurity
that makes Co60. The shield is tungsten. ENDF/B-VIII.1 gives the neutron and
photon cross sections and the decay data.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"
yamc.transmutation_decay_data = "endf-b8.1"
yamc.transmutation_reactions = "endf-b8.1"
yamc.transmutation_fission_yields = "endf-b8.1"

steel = yamc.Material(
    composition={"Fe": 0.664, "Cr": 0.17, "Ni": 0.12, "Mo": 0.025, "Mn": 0.02, "Co": 0.001},
    density=8.0,
    fraction_type="mass",
    name="steel",
)
tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
```

## The machine and its moving parts

A small spherical plasma chamber (60 cm radius) sits inside a 50 cm thick steel
vessel, in a hall 5 m in radius. A port, a 36 cm radius hole along +x, goes
through the vessel. The DT neutrons start at the centre.

The parts that change are bodies. A body is a group of cells in its own
frame, placed in a host cell by a ``translation`` (and a ``rotation``). It
overlays its host: the host's material, here none (the hall is void), fills
the space around it. Everything that is ever in the machine goes into the
model, each part where it stands when it is in place:

- the **port plug**, a steel cylinder 70 cm across and 50 cm long, built
  centred on the origin of its own frame and placed in its port;
- the **shield**, a tungsten wall 2 cm thick, 1.2 m wide and 2 m tall, placed
  where it will be put up during maintenance.

The hall and the port that opens into it are one cell, which hosts both
bodies, so the plug can move from the port into the hall.

```python
plasma = yamc.Sphere(radius=60.0)
vessel = yamc.Sphere(radius=110.0)
world = yamc.Sphere(radius=500.0, boundary="vacuum")
port_wall = yamc.Cylinder(axis="x", radius=36.0)
x0 = yamc.Plane(axis="x", offset=0.0)
port = plasma.above & vessel.below & port_wall.below & x0.above


def box(half_x: float, half_y: float, half_z: float) -> yamc.Region:
    """The inside of a box centred on the origin of a body's frame."""
    return (yamc.Plane(axis="x", offset=-half_x).above & yamc.Plane(axis="x", offset=half_x).below
            & yamc.Plane(axis="y", offset=-half_y).above & yamc.Plane(axis="y", offset=half_y).below
            & yamc.Plane(axis="z", offset=-half_z).above & yamc.Plane(axis="z", offset=half_z).below)


plug = yamc.Body(
    name="port plug",
    cells=[yamc.Cell(
        name="port plug",
        region=(yamc.Cylinder(axis="x", radius=35.0).below
                & yamc.Plane(axis="x", offset=-25.0).above
                & yamc.Plane(axis="x", offset=25.0).below),
        material=steel,
    )],
    translation=(85.0, 0.0, 0.0),  # in the port: x from 60 to 110 cm
)
shield = yamc.Body(
    name="shield",
    cells=[yamc.Cell(name="shield", region=box(1.0, 60.0, 100.0), material=tungsten)],
    translation=(250.0, 260.0, 0.0),  # where it is put up
)
hall = yamc.Cell(name="hall", region=(vessel.above & world.below) | port, bodies=[plug, shield])

machine = yamc.Model(
    geometry=yamc.Geometry([
        yamc.Cell(name="plasma", region=plasma.below),
        yamc.Cell(name="vessel", region=plasma.above & vessel.below & (port_wall.above | x0.below),
                  material=steel),
        hall,
    ]),
    source=yamc.NeutronSource(energy=yamc.sources.Discrete([14.06e6], [1.0])),
)
```

## The campaign

Each pulse and cooldown takes a ``layout``: the bodies that are not as built
during that step, each with ``None`` (taken out) or a move ``(dx, dy, dz)``
from where it was built. A body the layout does not name is where it was
built, and a step with no layout keeps the one before.

| step | what happens | layout |
|---|---|---|
| a year of DT operation | the shield is not there | ``{"shield": None}`` |
| 1 d cooling | nothing moves | none: the one above carries on |
| 1 h | the plug is pulled out and set down | ``{"port plug": (200, 260, 0), "shield": None}`` |
| 1 h | the shield is put up | ``{"port plug": (200, 260, 0)}`` |
| 30 d | the plug goes to storage | ``{"port plug": None}`` |

The plug is moved 2 m out along the port's axis and 2.6 m to the side, so it
sits clear of the open port, with the end that faced the plasma now facing
back towards the machine at x = 260 cm. The shield is out during the pulse,
so it is never activated: it only stops photons once it is up, 10 cm in front
of the plug. The plug's activation goes with it when it moves. Taking the plug
away leaves the port open.

The source rate, 2 × 10¹⁸ neutrons a second, puts about 1 MW/m² of neutrons on
the chamber wall.

```python
PULLED_OUT = (200.0, 260.0, 0.0)
schedule = yamc.PulseSchedule([
    yamc.Pulse(rate=2e18, duration=(365, "d"), layout={"shield": None}),
    yamc.Cooldown(duration=(1, "d")),
    yamc.Cooldown(duration=(1, "h"), layout={"port plug": PULLED_OUT, "shield": None}),
    yamc.Cooldown(duration=(1, "h"), layout={"port plug": PULLED_OUT}),
    yamc.Cooldown(duration=(30, "d"), layout={"port plug": None}),
])
```

## Tallies and the run

The worker is a box the size of a standing person, 60 by 60 cm and 1.8 m tall,
20 cm in front of the plug's plasma-facing end (and 10 cm behind the shield
when it is up). A second tally maps the dose rate over the hall in a 10 cm
slice through the midplane. Both fold the photon flux with the ICRP-116
effective dose coefficients for an antero-posterior exposure.

```python
worker = yamc.Tally(
    name="worker",
    scores=["flux"],
    particle="photon",
    dose_coefficients=("photon", "AP"),
    mesh=yamc.RegularRectangularMesh(lower_left=[180, 230, -90], upper_right=[240, 290, 90],
                                     shape=[1, 1, 1]),
)
hall_mesh = yamc.RegularRectangularMesh(lower_left=[-150, -150, -5], upper_right=[400, 350, 5],
                                        shape=[110, 100, 1])
hall_map = yamc.Tally(
    name="hall map",
    scores=["flux"],
    particle="photon",
    dose_coefficients=("photon", "AP"),
    mesh=hall_mesh,
)

dose = yamc.simulate_decay_photons(machine, schedule, tallies=[worker, hall_map],
                                   total_particles=2_000_000)
at_worker = dose["worker"].to("Sv/h")
hall_dose = dose["hall map"].to("Sv/h")
```

One run gives the dose at the end of every step. Each history transports one
DT neutron in the machine as operated, and each decay photon it makes once for
every layout the schedule is observed in: as operated, plug pulled out, shield
up, and plug gone. It takes about 5 minutes on a 16-core (32-thread)
workstation and peaks at 1.5 GB of memory.

## Results

Row 0 of every result is the end of the pulse; rows 1 to 4 are the four
cooling steps.

```python
steps = ["1 d after shutdown", "plug pulled out", "shield up", "plug in storage"]
mean = at_worker.mean[1:, 0]
std = at_worker.standard_deviation[1:, 0]
for name, m, s in zip(steps, mean, std):
    print(f"{name:>20}: {m:7.3g} +/- {s:.2g} Sv/h")
```

```text
  1 d after shutdown:    1.54 +/- 0.32 Sv/h
     plug pulled out:     531 +/- 13 Sv/h
           shield up:      20 +/- 2.3 Sv/h
     plug in storage:    1.97 +/- 0.33 Sv/h
```

The maps show the hall in each cooling step. The white circle is the
vessel's outer surface and the cyan square is the worker. The flat mesh results put x
fastest, so they reshape to (z, y, x), which is ``hall_mesh.shape`` reversed.

```python
maps = hall_dose.mean.reshape(-1, *hall_mesh.shape[::-1])[:, 0]
fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True, constrained_layout=True)
vmax = maps[1:].max()
for ax, step, title in zip(axes.flat, (1, 2, 3, 4), steps):
    image = ax.imshow(maps[step], origin="lower", extent=(-150, 400, -150, 350),
                      norm="log", vmin=vmax * 1e-6, vmax=vmax, cmap="inferno")
    ax.set_title(title)
    ax.set_facecolor("black")  # voxels no photon reached
    ax.add_patch(plt.Circle((0, 0), 110, fill=False, ec="white", lw=0.8))
    ax.add_patch(plt.Rectangle((180, 230), 60, 60, fill=False, ec="cyan", lw=1.5))
for ax in axes[1]:
    ax.set_xlabel("x [cm]")
for ax in axes[:, 0]:
    ax.set_ylabel("y [cm]")
fig.colorbar(image, ax=axes, label="dose rate [Sv/h]")
fig.savefig("dose_maps.png", dpi=100)
```

![Dose rate maps of the hall in each cooling step](maintenance_dose/dose_maps.png)

``by_nuclide`` splits the dose at the worker by the radionuclide that emitted
the photons.

```python
by_nuclide = {n: v[1:, 0] for n, v in at_worker.by_nuclide.items()}
top = sorted(by_nuclide, key=lambda n: -by_nuclide[n][1])[:5]
for n in top:
    print(f"{n:>6}: " + "  ".join(f"{v:9.3g}" for v in by_nuclide[n]))

fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(len(steps))
ax.errorbar(x, mean, yerr=2 * std, fmt="ko-", capsize=4, label="total (2 standard errors)")
for n in top:
    ax.plot(x, np.ma.masked_equal(by_nuclide[n], 0.0), "o--", label=n)
ax.set_xticks(x, steps)
ax.set_yscale("log")
ax.set_ylabel("dose rate at the worker [Sv/h]")
ax.legend(loc="upper right", fontsize="small")
fig.tight_layout()
fig.savefig("worker_dose.png", dpi=100)
```

```text
  Co58:      0.18        302       7.91      0.409
  Mn54:     0.252        128       3.92      0.367
  Co60:     0.727       43.5       5.01       1.07
  Ni57:         0       16.6       2.04          0
  Cr51:    0.0561       11.1     0.0777     0.0367
```

![Dose rate at the worker per step, in total and from the largest radionuclides](maintenance_dose/worker_dose.png)

## What it shows

**With the plug in its port**, a day after shutdown, the dose rate where the
worker will stand is 1.5 Sv/h. It comes from the outside of the machine (the
vessel and the back of the plug), activated by the few neutrons that get
through their 50 cm of steel. This small machine has no bioshield, so the hall
is never a place to linger.

**Pulling the plug out raises it about 350 times, to 530 Sv/h.** The worker
stands 20 cm from the end of the plug that faced the plasma for a year, and the
map shows the plug as a second source in the hall, brightest at that end. The
open port behind it now lets a beam out along +x.

**The 2 cm tungsten wall cuts it about 27 times, to 20 Sv/h**, and the shadow
it casts is plain in the map. A day after a year of operation, 57% of the dose
beside the bare plug is Co58 and 24% is Mn54, which fast neutrons make from the
steel's nickel and iron by (n,p) reactions in the plug's front. Their lines,
at 0.81 and 0.83 MeV, keep only about 3% of their dose behind the wall. The
harder lines of Co60 (1.17 and 1.33 MeV) and Ni57 (1.38 MeV) keep about a
tenth, so behind the shield Co60's share grows from 8% to 25%. Cr51's 0.32 MeV line
is all but stopped.

**Thirty days after the plug has gone to storage, the dose is 2.0 Sv/h**, no
lower than with the plug in its port. The plug was a source, but it was also
the port's door: with it gone, the activated chamber wall shines out through
the open port, and the long-lived Co60 and Mn54 hardly decay in 30 days.

The dose beside the plug is known to 2.5%. The smaller doses come from fewer
photons and are known to 12 to 21%. The steps share their histories, and each
decay photon is followed through every layout on the same random numbers, so
the shield's effect is measured on the same photons with the wall up and
down.

## Conclusion

A worker beside a port plug pulled out after a year of DT operation would get
about 530 Sv/h, nearly all from the plug's plasma-facing end, and mostly from
Co58 and Mn54. A 2 cm tungsten wall between them cuts that about 27 times, to
20 Sv/h, and hardens what gets through, so each further centimetre of tungsten
would cut less than the first two did on average. A few Sv/h come from the
rest of the machine, round the shield and out of the open port, and only
shielding the worker from the machine as well as from the plug would remove
them.

In yamc the whole campaign is one model and one run. The plug and the shield
are bodies, built into the model where they stand when they are in place, and
one layout per step says which of them are out or moved. Taking a part out is
``None``, putting it in is leaving it unnamed, and moving it is a shift from
where it was built.
