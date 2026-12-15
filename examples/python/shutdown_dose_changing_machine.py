"""Shutdown dose rate of a machine that changes along its schedule.

A small "reactor": a steel first-wall shell around a plasma, a steel port
plug, and a steel shield wall that is only put up for maintenance. The
campaign is

1. a DD phase (2.45 MeV neutrons), before the plug is installed,
2. a DT phase (14.06 MeV neutrons), with the plug in its port,
3. a day of cooling as it stands,
4. maintenance: the plug is pulled 300 cm out along x into the hot cell,
5. a shield wall is put up beside it, and the dose is watched for a week,
6. decommissioning: the plug is taken away altogether; the wall stays.

How each change is written:

- Every part that is ever added, taken out or moved is a ``yamc.Body`` in the
  model, built where it stands when it is in place: here the plug (in its
  port) and the shield (where it will be put up). The model is built once.
- ``layout=`` on a step names the bodies that are NOT as built in that step:
  ``None`` takes one out, ``(dx, dy, dz)`` moves it that far from where it was
  built. A body the layout does not name is where it was built.
- A part put in later is taken out (``None``) in the steps before it arrives.
- A step without ``layout=`` keeps the previous step's.

The plug's activation follows it when it moves, starts only from the DT phase
(it was out during DD) and stops counting once it is gone. The shield is never
activated, as it is out during both pulses. One transport run gives the dose at
the end of every step. The docs example "How much does a shield cut the dose
beside a port plug pulled out for maintenance?" is the same kind of campaign
with real materials, worked through to a dose rate at a worker's position.

Uses the ``tests/`` fixtures (Fe54-58 neutron + Fe photon data + the SFR chain).

Run (from the repo root):  python examples/python/shutdown_dose_changing_machine.py
"""
import yamc

DATA_DIR = "tests"
CHAIN = f"{DATA_DIR}/transmutation-endf-b8.1-sfr.arrow"
yamc.transmutation_decay_data = CHAIN
yamc.transmutation_reactions = CHAIN
yamc.transmutation_fission_yields = CHAIN


IRON = {"Fe54": 0.0585, "Fe56": 0.9175, "Fe57": 0.0212, "Fe58": 0.0028}


def steel():
    """Iron with its natural isotopes: Fe54(n,p) makes Mn54 (312 d) and Fe58
    capture makes Fe59 (44 d), so the dose outlives the hours-long Mn56."""
    mat = yamc.Material(composition=IRON, density=7.874, temperature=294)
    mat.read_nuclear_data({n: f"{DATA_DIR}/{n}.arrow" for n in IRON},
                          photon_data={"Fe": f"{DATA_DIR}/Fe.arrow"})
    return mat


def neutrons(energy):
    """A point source of mono-energetic neutrons at the plasma's centre."""
    return yamc.NeutronSource(energy=yamc.sources.Discrete([energy], [1.0]))


# The port plug in its own frame, placed in its port at x = 70 cm.
plug = yamc.Body(
    name="port plug",
    cells=[yamc.Cell(name="port plug", region=yamc.Sphere(radius=8.0).below, material=steel())],
    translation=(70.0, 0.0, 0.0),
)
# The shield wall: a steel slab, 5 cm thick, built where it will be put up,
# beside the hot cell.
shield = yamc.Body(
    name="shield",
    cells=[yamc.Cell(
        name="shield",
        region=(yamc.Plane(axis="x", offset=-30.0).above & yamc.Plane(axis="x", offset=30.0).below
                & yamc.Plane(axis="y", offset=-2.5).above & yamc.Plane(axis="y", offset=2.5).below
                & yamc.Plane(axis="z", offset=-30.0).above & yamc.Plane(axis="z", offset=30.0).below),
        material=steel(),
    )],
    translation=(370.0, 42.5, 0.0),
)
plasma = yamc.Sphere(radius=50.0)
wall = yamc.Sphere(radius=60.0)
world = yamc.Sphere(radius=500.0, boundary="vacuum")
reactor = yamc.Model(
    geometry=yamc.Geometry([
        yamc.Cell(name="plasma", region=plasma.below),
        yamc.Cell(name="first wall", region=plasma.above & wall.below, material=steel()),
        yamc.Cell(name="hall", region=wall.above & world.below, bodies=[plug, shield]),
    ]),
    source=neutrons(14.06e6),  # DT, for the pulses that give no source of their own
    verbose=[],
)

schedule = yamc.PulseSchedule([
    # DD phase: the plug is not installed yet and the shield is not up.
    yamc.Pulse(source=neutrons(2.45e6), rate=1e16, duration=(30, "d"),
               layout={"port plug": None, "shield": None}),
    # DT phase (the model's source): the plug is put in, so it is no longer
    # named and sits where it was built. The shield is still not up.
    yamc.Pulse(rate=1e17, duration=(30, "d"), layout={"shield": None}),
    yamc.Cooldown(duration=(1, "d")),                                 # as it stands
    # Maintenance: the plug is pulled 300 cm out along x into the hot cell.
    yamc.Cooldown(duration=(1, "d"), layout={plug: (300, 0, 0), shield: None}),
    # The shield is put up: no longer named, it is where it was built. The
    # plug is still pulled out, so its move is given again.
    yamc.Cooldown(duration=(1, "d"), layout={plug: (300, 0, 0)}),
    # Five more days as they stand (each step keeps the previous layout).
    *[yamc.Cooldown(duration=(1, "d")) for _ in range(5)],
    yamc.Cooldown(duration=(30, "d"), layout={plug: None}),          # plug taken away
])

# The hot cell: a box around the plug's parked position.
hot_cell = yamc.RegularRectangularMesh(lower_left=[345, -25, -25], upper_right=[395, 25, 25],
                                       shape=[1, 1, 1])
dose_tally = yamc.Tally(scores=["flux"], name="hot cell", mesh=hot_cell, particle="photon")

dose = yamc.simulate_shutdown_dose(reactor, schedule, tallies=[dose_tally],
                                   total_particles=100_000)["hot cell"]

labels = ["end of DD", "end of DT", "1 d cooled", "plug pulled out", "shield up"] \
    + [f"maint. day {d}" for d in range(3, 8)] + ["plug taken away"]
for label, t, mean, std in zip(labels, dose.times, dose.mean, dose.standard_deviation):
    print(f"{label:>16}  t={t / 86400:6.1f} d   flux {mean[0]:.3e} +/- {std[0]:.1e} photon-cm/s")

# The plug dominates once it is parked in the hot cell.
worst = max(dose.by_nuclide, key=lambda n: dose.by_nuclide[n][3].sum())
print(f"largest contributor once the plug is pulled out: {worst}")
