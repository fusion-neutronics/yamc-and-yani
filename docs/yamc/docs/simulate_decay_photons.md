# Simulate decay photons

After irradiation, activated materials keep emitting decay gammas. The dose rate once the neutron source is switched off is the shutdown dose rate. YAMC computes it from a single transport run with the N1S (Novel-1-Step) method, published by UKAEA ([Eade et al. 2022](https://doi.org/10.1016/j.fusengdes.2022.113213)) as an extension of D1S (Direct-1-Step, [Valenza et al. 2001](https://doi.org/10.1016/S0920-3796(01)00188-0)), as opposed to R2S (Rigorous-2-Step), which runs a separate activation step. As in D1S, decay photons are coupled directly into the neutron transport run, replacing the prompt photons. Unlike D1S, which emits only the decay gammas of the nuclide a reaction makes, N1S follows every decay path from the reaction product to a photon emitter, so the decay gammas of decay products are included. Time correction factors (TCFs) are computed automatically for every path and applied in post-processing, so the irradiation and cooling schedule can change without re-running transport. R2S is available too, through ``yamc.simulate_decay_photons(method="r2s")``: see [Rigorous two-step (R2S)](#rigorous-two-step-r2s).

### Overview

1. Bin a photon tally by decay-photon emitter (``parent_nuclides=`` the model's ``radionuclides()``)
2. Run transport with ``use_decay_photons=True``
3. Describe the irradiation/cooling timeline as a ``PulseSchedule``
4. Call ``schedule.time_correct_tally(...)`` to get the dose rate(s)

### Workflow

<!-- doctest: skip -->
```python
import yamc

# A N1S run transports neutrons and photons, so it needs both cross-section settings.
yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

_chain = "transmutation-endf-b8.1-sfr.arrow"
yamc.transmutation_decay_data = _chain
yamc.transmutation_reactions = _chain
yamc.transmutation_fission_yields = _chain

# 1. Bin a photon tally by decay-photon emitter.
#    parent_nuclides=... makes the tally score one bin per emitter, so each
#    emitter's decay photons can be scaled independently in post-processing.
#    The emitters come from the model's materials, so no schedule is needed
#    yet. Any spatial filter works: a mesh here, but
#    cells and materials work too.
mesh = yamc.RegularRectangularMesh.from_domain(geometry, shape=1_000_000)
radionuclides = yamc.Model(geometry=geometry, source=source).radionuclides()
dose_tally = yamc.Tally(
    scores=["flux"],
    particle="photon",
    parent_nuclides=radionuclides,
    mesh=mesh,
)

# 2. Run transport with decay photons
model = yamc.Model(
    geometry=geometry,
    tallies=[dose_tally],
    source=source,
    transport_secondary_photons=True,
    use_decay_photons=True,
)
results = model.simulate_transport(total_particles=1000000)

# 3. Describe the irradiation/cooling timeline. Each Pulse carries its own
#    source + rate (n/s) + (value, unit) duration; a Cooldown has no source.
schedule = yamc.PulseSchedule([
    yamc.Pulse(source=source, rate=1e14, duration=(1, "a")),   # 1 year irradiation
    yamc.Cooldown(duration=(30, "d")),                          # 30 days cooling
])

# 4. Time-correct the tally into dose rate(s). steps defaults to all schedule
#    steps; an int selects one (negative counts from the end). There is no
#    pre-irradiation baseline row to slice off.
dose = schedule.time_correct_tally(results[dose_tally], steps=-1)  # end of cooling
print(dose.units)      # ['cm/s']: the tally's unit per source particle, times the pulses' rate
print(dose.mean)       # one value per mesh cell
print(dose.standard_deviation)    # matching uncertainty
print(dose.by_nuclide) # per-emitter breakdown
```

### Units

A ``DoseResult`` is per bin, in ``dose.units``: the tally's unit per source
particle times the pulses' rate in particles per second. A photon flux tally
gives ``"cm/s"`` (a track length), and one with dose coefficients gives
``"pSv·cm²·cm/s"``. ``to()`` converts, dividing each bin by its volume for a
per-volume unit, and converts every array (``mean``, ``standard_deviation``,
``by_nuclide`` and the nuclear-data uncertainties):

<!-- doctest: skip -->
```python
dose_tally = yamc.Tally(
    scores=["flux"],
    particle="photon",
    parent_nuclides=radionuclides,
    mesh=mesh,
    dose_coefficients=("photon", "AP"),
)
# ... transport as above ...
dose = schedule.time_correct_tally(results[dose_tally], steps=-1)
dose.to("uSv/h").mean     # dose rate per mesh cell, in microsieverts per hour
dose.to("mSv/h").mean
flux = schedule.time_correct_tally(results[flux_tally], steps=-1)  # a plain photon flux tally
flux.to("1/(cm2 s)").mean  # photon flux per mesh cell
```

A per-volume unit needs the bin volumes: a mesh tally's, or a cell tally's
whose cells were given a ``volume`` (or whose material has one and fills that
cell alone). Pass the tally result as it
comes: the schedule's pulse rates are the source strength, so a result already
given one with ``with_source_strength`` is refused rather than scaled twice.
``yamc.simulate_decay_photons`` returns the same ``DoseResult``, so
``dose["dose"].to("uSv/h")`` works there too.

``radionuclides()`` names an emitter a reaction makes directly as itself
(``"Co60"``), and one made through a decaying parent by its decay path
(``"Cs137>Ba137m"``), since the parent's half-life sets when its photons
arrive. An emitter made both ways is two bins, each with its own time
correction, and ``dose.by_nuclide`` is keyed the same way.

The ``DoseResult`` values are numpy float64 arrays. For a single ``int``
``steps`` they are 1-D; for the default (all steps) or a list of steps they
are 2-D (one row per step), and
``dose.times`` gives the elapsed time at the end of each selected step. The
flat bin layout per row is score then mesh (the general order is in
[Spatial binning](tallies.md#spatial-binning)). The mesh index varies x
fastest, so ``dose.mean.reshape(mesh.shape[::-1])`` gives the axes
(z, y, x), and ``reshape(-1, *mesh.shape[::-1])`` does the same for 2-D
results, with the step first. Each ``dose.by_nuclide`` value is a view
into one array, in the shape of ``dose.mean``, so the breakdown costs no
copy.

### Nuclear-data uncertainty on the dose

``dose.standard_deviation`` is the transport's statistical error alone. Pass
``data_uncertainty`` and the time correction's nuclear-data uncertainty comes
back beside it:

<!-- doctest: skip -->
```python
dose = schedule.time_correct_tally(
    results[dose_tally],
    steps=-1,
    data_uncertainty=yamc.DataUncertainty(),
)
dose.data_standard_deviation            # from the nuclear data, same shape as dose.mean
dose.total_standard_deviation           # standard_deviation and data_standard_deviation in quadrature
dose.data_uncertainty_info   # what was sampled, what states no sigma, the
                             # replica count, the convergence target and
                             # whether every factor's sigma met it
```

Two sources act here. ``"half_life"`` acts through the time correction: a
time-correction factor is an activity over the schedule, and the tally's photon
yield is per decay, so the half-lives enter there and nowhere else. Each
replica draws every half-life feeding an emitter once and uses it for every
campaign. ``"decay_photon_lines"`` acts through each photon spectrum's
normalisation (FD for lines, FC for a continuum), which scales an emitter's whole
spectrum and so its tally, and is applied after the fact. The draws are those a
transmutation with the same seed makes. ``dose.data_standard_deviation_correlated`` and
``dose.total_standard_deviation_correlated`` give the upper end of the range left by the
unstated correlation between an emitter's gamma and x-ray normalisations. The
line intensities and energies change the spectrum's shape, which would need
line-resolved tallies, and are held; ENDF/B-VIII.1 folds the normalisation's
sigma into the line intensities, so under it almost nothing is drawn. Decay
branching ratios also shape the dose, through the share of a parent's decays
that feeds an emitter (which the photon yield carries, so a time correction is
the time dependence alone), but are held at nominal here, and
``data_uncertainty_info`` lists everything held under ``not_perturbed``. The two sigmas are
independent (one comes from transport sampling, the other from the evaluated
half-lives), so they add in quadrature. Without ``data_uncertainty``
the three attributes are ``None``.

The time correction leaves out the activation cross sections, which make the
emitters and usually dominate. ``yamc.simulate_decay_photons`` takes
``data_uncertainty`` too and draws them as well, ``samples`` replicas (32
when not set) in the one run:

<!-- doctest: skip -->
```python
dose = yamc.simulate_decay_photons(
    model, schedule, tallies=[dose_tally], total_particles=100_000,
    data_uncertainty=yamc.DataUncertainty(seed=1),
)["dose"]
dose.data_standard_deviation   # per step and bin, the cross sections included
dose.data_uncertainty_info     # samples, sources, not_perturbed, half_lives_perturbed
```

- **N1S** carries a likelihood-ratio weight per replica on every history: on
  the neutrons through the transport, and on each decay photon from the
  reaction that made its emitter. Each replica's dose is time corrected with
  that replica's half-lives and photon normalisations, as above.
- **R2S** solves each region's inventory per replica as ``Model.simulate_transmutation``
  does, so it draws what that draws (cross sections, flux spectrum,
  half-lives, branching, yields), and each decay photon carries its emission
  rate in every replica over the nominal one through the photon transport.
  With a ``mesh`` each part of a cell in an element takes the replica rates
  the transport tallied inside it. The decay photon spectra are held at
  nominal.

Either way the dose itself is the one a run without ``data_uncertainty``
gives, the replicas' spread is taken with the Monte Carlo noise in it
removed, and the correlation between radionuclides, cells and steps is kept.
On a steel shell irradiated for 30 days the two methods agree: 2.4% and 2.5%
at shutdown, 1.5% and 1.4% after 30 days. A sigma the run's histories cannot
resolve from their own noise comes out as zero: run more histories, or
weight windows, until ``standard_deviation`` is well below it. A
``convergence`` target is refused: the sample count is fixed.

### Mixed-spectrum (DD + DT) campaigns

A schedule can mix sources, for example a DT pulse, cooling, then a DD pulse. Each
distinct spectrum activates the materials differently, so run transport once
per source and pass ``time_correct_tally`` a dict mapping each source in
``schedule.sources`` to its run's tally result; the per-source corrections are
summed exactly.

<!-- doctest: skip -->
```python
dt = yamc.NeutronSource(energy=yamc.sources.fusion_neutron_spectrum(ion_temp=20000.0, reactants="DT"))
dd = yamc.NeutronSource(energy=yamc.sources.fusion_neutron_spectrum(ion_temp=20000.0, reactants="DD"))

schedule = yamc.PulseSchedule([
    yamc.Pulse(source=dt, rate=1e18, duration=(1, "a")),
    yamc.Cooldown(duration=(1, "d")),
    yamc.Pulse(source=dd, rate=5e17, duration=(30, "d")),
    yamc.Cooldown(duration=(7, "d")),
])

# One transport run per source, the same model otherwise.
model_dt = yamc.Model(geometry=geometry, tallies=[dose_tally], source=dt,
                      transport_secondary_photons=True, use_decay_photons=True)
model_dd = yamc.Model(geometry=geometry, tallies=[dose_tally], source=dd,
                      transport_secondary_photons=True, use_decay_photons=True)
results_dt = model_dt.simulate_transport(total_particles=1_000_000)
results_dd = model_dd.simulate_transport(total_particles=1_000_000)
dose = schedule.time_correct_tally({dt: results_dt[dose_tally],
                                    dd: results_dd[dose_tally]})
```

### A machine that changes between steps

The workflow above activates and transports in one geometry. A real machine
changes: it is irradiated with DD neutrons and then with DT, components are
added between campaigns, and during shutdown, maintenance and decommissioning
they are moved or taken out. ``yamc.simulate_decay_photons`` follows these
changes in one run. A complete analysis is in the example
[How much does a shield cut the dose beside a port plug pulled out for maintenance?](examples/maintenance_dose.md).

**Build the machine once, with every part that changes as a body.** The model
holds every component that will ever be in the machine. Each one that is
added, taken out or moved at some point in the schedule is a
[``Body``](geometry.md#bodies): a group of cells in its own frame, placed in
a host cell (here, the hall) whose material fills the space around it. Every
other cell is an ordinary cell and never changes.

<!-- doctest: skip -->
```python
plug = yamc.Body(name="port plug", cells=plug_cells, translation=(85, 0, 0))
shield = yamc.Body(name="shield", cells=shield_cells, translation=(250, 260, 0))
hall = yamc.Cell(name="hall", region=hall_region, bodies=[plug, shield])
machine = yamc.Model(geometry=yamc.Geometry([plasma, vessel, hall]), source=dt_source)
```

The machine as built has every body in place, at its ``translation`` and
``rotation``.

**Say, in each step, which bodies are not as built.** ``layout=`` on a
``Pulse`` or a ``Cooldown`` is a dict from a body (the ``Body`` or its name)
to where it is during that step:

| value | meaning |
|---|---|
| ``None`` | taken out: its cells are not there |
| ``(dx, dy, dz)`` | moved this far, in cm, from where it was built |
| a 4x4 matrix (nested lists) | a rigid move (turn and shift) of the body as built |

Three rules fill in the rest:

- A body the dict does not name is where it was built.
- A step with no ``layout=`` keeps the previous step's.
- The first step's default is the machine as built, and ``layout={}`` puts
  every body back where it was built.

**Take a part out.** Give it ``None``. A part that is out emits nothing and
stops nothing: no photon is born in it or crosses it. Its activation keeps
decaying, and counts again in a later step that brings it back.

<!-- doctest: skip -->
```python
yamc.Cooldown(duration=(30, "d"), layout={"port plug": None})  # plug taken away
```

**Put a new part in.** Build it into the model where it will stand, and take
it out of the steps before it arrives. A part that is out during a pulse is
not activated by that pulse.

<!-- doctest: skip -->
```python
yamc.Pulse(rate=2e18, duration=(365, "d"), layout={"shield": None})  # shield not there yet
yamc.Cooldown(duration=(1, "h"), layout={})                          # shield put up
```

**Move a part.** Give the move from where it was built, not from where the
previous step had it. The part's activation moves with it: its decay photons
are born where it now is, their directions turned with it. The host's own
material (the air of a hall, the water of a pool) was activated around the
part where it stood. Where a moved part now covers some of that material, the
part has pushed it aside: its decay photons are born at uniform points of the
host's remaining space, as a well-mixed gas or liquid would carry them, so no
activity is lost and none is born inside the part. Host material the part
does not cover stays where it was activated.

<!-- doctest: skip -->
```python
yamc.Cooldown(duration=(1, "h"), layout={"port plug": (200, 260, 0)})  # out and aside
```

**Change several parts in one step.** One layout names every body that is not
as built in that step, so the plug pulled out while the shield is not yet up
is

<!-- doctest: skip -->
```python
yamc.Cooldown(duration=(1, "h"), layout={"port plug": (200, 260, 0), "shield": None})
```

and leaving the shield out of the next step's layout puts it up.

**Irradiate with another source.** A pulse irradiates with its own
``source``, or with the model's when it gives none. A DD campaign before the
DT one is ``yamc.Pulse(source=dd_source, rate=1e16, duration=(30, "d"))``.

Every layout is checked as the geometry is when it is built: a body stays
inside its host (unless ``allow_clipping``) and does not overlap the other
bodies of its host. Every step is observed at its end. A whole campaign:

<!-- doctest: skip -->
```python
schedule = yamc.PulseSchedule([
    # A year of DT operation. The shield is not there yet.
    yamc.Pulse(rate=2e18, duration=(365, "d"), layout={"shield": None}),
    # A day after shutdown, nothing moved (no layout: the one above carries on).
    yamc.Cooldown(duration=(1, "d")),
    # The plug is pulled out and set down aside. The shield is still not up.
    yamc.Cooldown(duration=(1, "h"), layout={"port plug": (200, 260, 0), "shield": None}),
    # The shield is put up: it is no longer named, so it is where it was built.
    yamc.Cooldown(duration=(1, "h"), layout={"port plug": (200, 260, 0)}),
    # The plug goes to storage. The shield stays.
    yamc.Cooldown(duration=(30, "d"), layout={"port plug": None}),
])

# A photon tally, without parent_nuclides: the dose is split by radionuclide
# anyway. Each tally needs a name; results are keyed by it.
worker = yamc.Tally(scores=["flux"], name="worker", mesh=mesh, particle="photon",
                    dose_coefficients=("photon", "AP"))
dose = yamc.simulate_decay_photons(machine, schedule, tallies=[worker],
                                   total_particles=1_000_000)
dose["worker"].to("uSv/h").mean   # one row per schedule step
dose["worker"].standard_deviation            # the whole calculation's standard error
dose["worker"].by_nuclide       # by emitter, as for method="r2s"
dose["worker"].times
```

``by_nuclide`` is keyed by emitter for either method: Co57 made directly and Co57
made by Ni57's decay are one ``"Co57"`` entry, so an N1S and an R2S result
compare key for key. (``time_correct_tally`` keeps the decay paths apart, as
above.)

A history transports one source neutron per *irradiation*, a distinct pair of
layout and source among the pulses (one above), each in its layout with decay
photons on. A decay photon is not transported where it is born. For each
layout the schedule is observed in (four above: as operated, plug pulled out,
shield put up, and plug gone), its emitter is carried to where it is in that
layout (moved with its body, or nowhere while the body is out) and a copy of
the photon is transported from there. Each copy's scores are kept apart by irradiation, layout and
radionuclide until the history ends, when they are combined into the history's
dose at the end of every step, with the time correction factors of each
irradiation's own pulses. So a schedule costs one neutron per irradiation and
one photon per decay photon and observed layout, however many steps it has.
Nothing is held between irradiation and observation, so memory does not grow
with the run; a tally's statistics are one row per step, and its breakdown by
radionuclide is kept once, not per thread.

``standard_deviation`` is the standard error of the whole calculation. It is the spread of
the per-history doses, so it covers the neutron transport as well as the photon
transport, and the correlation one history carries between radionuclides,
irradiations and layouts. For a machine that never changes, the estimate is
that of the single-model run above: the same expectation and the same standard
error. The copies of a decay photon in different layouts draw the same random
numbers, so a difference between layouts (the dose with the plug in, against
pulled out) is estimated with less noise than two separate runs give. As with
the single-model run, only the decay photons score, not the photons they make
(fluorescence, bremsstrahlung, annihilation), and neither the neutrons nor
their prompt photons do. Runs on the CPU, under MPI too (N1S and R2S alike):
the histories are split across ranks by global index, so a run on any number
of ranks gives the serial answer. Making windows for the schedule
(``model.generate_weight_windows(schedule=...)``) still runs on one process. Where the dose is
deep (behind a shield, far from the activated parts), weight windows made for
the schedule speed it up: see [Weight windows](#weight-windows).

A mesh geometry (``yamc.MeshGeometry`` as the model's geometry) has no bodies,
so it takes no layouts; a CAD body (``Body(mesh=...)``) in a CSG host moves
like any other. ``schedule.time_correct_tally`` refuses a schedule with
layouts, since a single-model run cannot follow them.

### Weight windows

``model.generate_weight_windows``, given the schedule and the tallies, makes
weight windows for them, and the dose runs under them from the model's
``variance_reduction``:

<!-- doctest: skip -->
```python
windows = machine.generate_weight_windows(
    schedule=schedule, tallies=[worker], max_runtime=(5, "min"))
machine.variance_reduction = windows
dose = yamc.simulate_decay_photons(machine, schedule, tallies=[worker],
                                   max_runtime=(1, "h"))
windows.to_arrow("sdr_windows.arrow")  # reuse them for the same schedule
```

There is a neutron window for each layout a pulse irradiates in and a photon
window for each layout a step is observed in, and a decay photon is split or
rouletted as it is born by what its radionuclide adds to the doses observed,
so a photon from a radionuclide that has decayed away is not transported at
full weight. The windows aim at every step's dose in every tally bin to the
same relative error. The mean is unchanged; only the error and the cost per
history change. ``max_runtime`` (or ``total_particles``) is the generation's
whole budget: a few minutes, more for a large model. Windows serve only a
schedule whose steps sit in the same layouts, not beside windows for one
geometry, and only ``simulate_decay_photons`` runs under them, by either method
(R2S: see [Rigorous two-step (R2S)](#rigorous-two-step-r2s));
``simulate_transport`` refuses a model that carries them.

Whether the budget was enough shows in
``windows.generation["importance"]["resolved_score_share"]``: per window (its
particle and layout in ``generation["fields"]``), the share of the paths that
scored in the importance pass along which the window rests on an importance.
Where it is under half, the generation prints a warning and
``windows.diagnose()`` returns it (``importance_paths_unresolved``): runs of
those steps can be carried by a few heavy histories, and a longer generation
pays.

<!-- doctest: skip -->
```python
for f in windows.diagnose():
    print(f["message"])
```

The share of bins with an importance (``known_share``) says less: most bins of
a large mesh are rarely entered and never resolve, however well the windows
serve the dose. How they are made, what each knob does and
what they gained on benchmarks:
[Decay photon windows over a schedule](weight_windows.md#decay-photon-windows-over-a-schedule-simulate_decay_photons).

### Is the result to be trusted?

An N1S run checks each step of each tally, with or without windows. A step
whose scored bins have a relative variance of the variance
(``dose["worker"].variance_of_variance``, per step and bin) above 0.10 is
carried by a few large scores, so its mean can sit well below the truth
however small its ``standard_deviation`` looks. The run prints a warning for it, and
``diagnose()`` returns it as ``step_undersampled`` with what to change:

- without windows, generate some;
- with the model's own windows, which are one set for every step and layout,
  use windows made for the schedule;
- with windows made for the schedule, it depends on their generation. If the
  windows the step rests on (the photon windows of its layout and the neutron
  windows of every irradiation) have an importance along under half the
  paths that scored when they were generated, generate them longer. Otherwise
  they are not short of statistics on the paths their generation found: run
  longer (a longer generation helps only if it was too short to find the
  paths the large scores came by).

A step that scored nothing where other steps scored is ``step_unscored``: its
dose there is unmeasured, not zero. ``diagnose()`` also says what the windows did in the run
(``split_budget``, ``weight_floor_roulettes``, ``no_window_collisions``,
``splits_capped``), as a single-model run's ``diagnose()`` does, and
``weight_window_stats`` holds the counts behind them: ``particles`` over
``histories`` is what a history costs, and ``split_copies`` and
``roulette_kills`` how hard the windows worked for it.

<!-- doctest: skip -->
```python
dose = yamc.simulate_decay_photons(machine, schedule, tallies=[worker],
                                   max_runtime=(1, "h"))
for f in dose["worker"].diagnose():
    print(f["code"], f["values"].get("step"), f["message"], f["suggest"])
```

### Rigorous two-step (R2S)

``yamc.simulate_decay_photons(model, schedule, tallies=..., method="r2s")``
computes the dose with the rigorous two-step method
([Chen and Fischer 2002](method.md#references)) instead of the one-step method
above. It takes the same model and schedule (see
[A machine that changes between steps](#a-machine-that-changes-between-steps)),
and does the transport itself:

1. One neutron transport, in the layout the pulses irradiate in, tallies the
   neutron spectrum of every material-filled cell.
2. Each cell's inventory is solved through the whole schedule with its own
   spectrum, so activation products that are themselves activated, and burnup,
   are included.
3. At the end of each step every cell emits its decay photons uniformly over its
   volume, in that step's layout, and one photon transport per step scores the
   tallies. ``by_nuclide`` breaks the dose down by emitting radionuclide.

A cell of a moved body emits where the body now is, and one of a body taken out
emits nothing while it is out. A host's activation that a moved body covers is
displaced through the rest of the host, as with ``method="n1s"``. R2S transports the neutrons once, so every pulse
must irradiate in the same layout with the same source; ``method="n1s"`` takes
a schedule that irradiates in several. A cell's volume is estimated by sampling
unless ``Cell(volume=...)`` gives it.

A whole cell emitting uniformly is the method's weak point in a thick component,
where the activation falls with depth. It reads high there: photons born nearer
the surface escape more easily. A 1 cm nickel ball around a 14 MeV point source
gives a dose a day after a year's irradiation 10% above N1S's with the ball as
one cell, 3% above with a 4 x 4 x 4 mesh over it and 1% above with 10 x 10 x 10.
Most of the gap is the 122 keV photons of Co57, which a threshold reaction
makes near the source. N1S, which emits each photon where its reaction happened,
has no such error. Pass a ``RegularRectangularMesh`` over the
activated components as ``mesh`` and the source follows the flux instead
(cell-under-mesh R2S): every part of a material-filled cell under a voxel is a
region of its own, solved with reaction rates scored from the flights inside it
at the energies they flew at, exactly as a cell's are, and emitting uniformly
over that part. Cells do not have to be split. Below, a 40 cm iron bar is irradiated by 14 MeV neutrons from one end,
and the photon flux is scored in a box beside each end:

<!-- doctest: skip -->
```python
iron = yamc.Material(composition={"Fe": 1.0}, density=7.874)
world = yamc.Sphere(radius=400.0, boundary="vacuum")
bar = (yamc.Plane("x", 0.0).above & yamc.Plane("x", 40.0).below
       & yamc.Cylinder("x", radius=2.0).below)
irradiation = yamc.Model(
    geometry=yamc.Geometry([
        yamc.Cell(region=bar, material=iron),
        yamc.Cell(region=~bar & world.below),
    ]),
    source=yamc.NeutronSource(position=(-0.5, 0, 0)),
)
schedule = yamc.PulseSchedule([
    yamc.Pulse(rate=1e12, duration=(1, "h")),
    yamc.Cooldown(duration=(1, "h")),
])

def box(x):
    return yamc.RegularRectangularMesh(lower_left=[x - 5, -5, 5],
                                       upper_right=[x + 5, 5, 15], shape=[1, 1, 1])

tallies = [yamc.Tally(scores=["flux"], name="near", mesh=box(0), particle="photon"),
           yamc.Tally(scores=["flux"], name="far", mesh=box(40), particle="photon")]

cells = yamc.simulate_decay_photons(irradiation, schedule, tallies=tallies,
                                    total_particles=4000, method="r2s")
voxels = yamc.simulate_decay_photons(
    irradiation, schedule, tallies=tallies, total_particles=4000, method="r2s",
    mesh=yamc.RegularRectangularMesh(lower_left=[0, -2, -2],
                                     upper_right=[40, 2, 2], shape=[8, 1, 1]),
)
for name, dose in (("cells", cells), ("mesh", voxels)):
    near, far = dose["near"].mean[1][0], dose["far"].mean[1][0]
    print(f"{name}: near / far = {near / far:.2f}")
# cells: near / far = 0.79
# mesh: near / far = 41.60
```

With whole cells the bar emits evenly along its length, so the two ends read
about the same. With eight 5 cm voxels along it, the source sits where the
neutrons activated the iron, and the end facing the neutron source reads forty
times the other. Fe56(n,p)Mn56 dominates both.

The parts' volumes are estimated by sampling each voxel, so a part smaller than
about 0.2% of its voxel can be missed. Voxels no neutron reaches are not
activated. The mesh is laid over the machine in the layout the pulses
irradiate in, and a voxel part of a body's cell moves with its body. ``mesh``
is for R2S only and is refused with ``method="n1s"``.

R2S's ``standard_deviation`` includes the noise of the neutron transport that
made the activation as well as the photon transport's. The neutron
transport's chunks of histories are split into ten groups, each region (a
cell, or a cell's part in a mesh element) is solved again from each group's
rates alone, and each decay photon
carries its emission in every group over the nominal one, so the one photon
transport scores every group's dose. Their spread over the groups, divided by
the number of groups, is the dose's variance from the activation, the
correlation between regions scored by the same histories included, and it
adds to the photon transport's in quadrature. Ten groups know it to about a
quarter. ``dose.activation_standard_deviation`` is that part alone, so
comparing it with ``standard_deviation`` says which transport to give more
histories or better windows. The extra solves cost about ten times the regions' inventory solves:
on a 40 cm steel slab activated on 720 regions, a run 15% longer. That noise
can dominate. On that slab, with the photon flux over the whole slab, the
dose's spread over eight seeds was 1.7% at shutdown and 4.2% ten years on,
where the photon error alone read 0.8% and 1.4%, and the whole error reads
1.9% and 3.3%. For an iron ball 20 cm from the source, where few neutrons
reach it, the spread over twelve seeds was 15%, the photon error 0.2%, and
the whole error reads 11%.

With ``data_uncertainty`` (whose replicas the decay photons carry in place of
the groups), or when the groups' sums over the photon tallies' bins and
threads would pass 2 GiB, ``standard_deviation`` is the photon transport's
error alone. The tally's ``diagnose()`` then says so
(``r2s_error_without_activation_noise``): judge the error by the dose's spread
over a few seeds there.

``total_particles`` sets the neutron histories and each step's photon
histories, so R2S runs one neutron transport and one photon transport per step.

The windows that ``model.generate_weight_windows(schedule=..., tallies=...)``
makes for the schedule serve R2S as they do N1S (see
[Weight windows](#weight-windows)): put them on the model
(``model.variance_reduction = windows``). The neutron transport runs under the neutron window of the irradiated layout,
aimed at the dose through the activation it makes, and each step's photon
transport under the photon window of the step's layout. A step's decay
photons start at unit weight and its results are multiplied by the photons
it emits per second, so that photon window is scaled to them: a photon born
where the importance (one over the window) is its mean over the step's
source starts at its survival weight. The photons are drawn by where they
matter: each radionuclide of each region in proportion to its emission rate
times its photons' importance, at a weight that leaves the dose unchanged.
Behind a shield few photons then start in the front face, where most of the
activity is and from where they seldom get through. Each decay photon is aimed at the
tally regions in sight, or into its bin's direction lobe, and meets the
window where it is born, as N1S decay photons do. The class factors of N1S
do not apply: each step's source is already the inventory of that step.
A step whose decay photons are all born where its layout's photon window
has none runs analog, as there is nothing to scale the window by, and the
tally's ``diagnose()`` says so (``r2s_step_without_windows``).
Judge what the windows gain by ``standard_deviation``, which carries the
neutron transport's noise: on a steel slab the photon window alone cut the photon
transport's error fourfold and left that spread where analog's was, while
both windows gained 4.7 to 7 times from a day after shutdown on (see
[Decay photon windows over a schedule](weight_windows.md#decay-photon-windows-over-a-schedule-simulate_decay_photons)).

Without them, both transports play the model's own weight windows for one
geometry, if it carries any: neutron windows in the
neutron transport, photon windows in each step's, unscaled. Photon windows
made with a photon source of unit weight (``yamc.PhotonSource`` over the
activated parts, aimed at the same tallies) fit them.

``max_runtime`` (seconds, or a ``(value, unit)`` tuple) is a wall-time budget
for the whole calculation, with either method, in place of or beside
``total_particles``. With N1S it is the budget of the one run. With R2S each
transport stops on its share of the time left, and a photon run that stops
early scores the histories it reached.

### Reference

- ``model.radionuclides()``: the decay-photon emitters reachable from a Model's materials, each named as itself or, where made through a decaying parent, by its decay path (``"Cs137>Ba137m"``); pass to ``Tally(parent_nuclides=...)``.
- ``yamc.Pulse(rate, duration, source=None, flux_standard_deviation=None, flux_covariance=None, layout=None)``: an irradiation campaign. ``duration`` is seconds or a ``(value, unit)`` tuple (units: s and its prefixes such as ms, min, h, d, and a for a year, the annum; the same time units tally results take). ``source`` is the NeutronSource for transport and decay photon runs. ``Model.simulate_transmutation`` may omit it and transports the model's source; ``Material.transmute`` needs one whose energy is a ``Histogram``, and there ``rate`` is the total flux in n/cm^2/s, and ``flux_standard_deviation`` or ``flux_covariance`` its uncertainty (see [Materials](materials.md)).
  ``layout`` places the model's bodies during the pulse, for ``simulate_decay_photons``: ``{body or name: None, (dx, dy, dz) or a 4x4 matrix}``, relative to where each body was built; ``None`` keeps the previous step's. ``.layout`` returns it as ``{name: None or 4x4 matrix}``.
- ``yamc.Cooldown(duration, layout=None)``: a cooling step (no source); ``layout`` as for ``Pulse``.
- ``yamc.simulate_decay_photons(model, schedule, tallies, total_particles=None, seed=1, threads=None, method="n1s", mesh=None, max_runtime=None, data_uncertainty=None)``: what the decay photons of ``model`` score (a dose, flux, spectrum, heating) over a schedule whose steps may move or take out its bodies, in ``tallies`` that each have ``particle="photon"``; returns ``{tally name: DoseResult}`` with one row per step; with N1S, each has ``.variance_of_variance`` and ``.diagnose()`` ([Is the result to be trusted?](#is-the-result-to-be-trusted)). ``method="n1s"`` (the default) is the one-step method of [A machine that changes between steps](#a-machine-that-changes-between-steps); ``method="r2s"``, with ``mesh`` optional, is [Rigorous two-step (R2S)](#rigorous-two-step-r2s). Either method runs under the model's ``variance_reduction``, windows made for the schedule included ([Weight windows](#weight-windows)). ``data_uncertainty`` adds ``.data_standard_deviation`` / ``.total_standard_deviation`` / ``.data_uncertainty_info`` ([Nuclear-data uncertainty on the dose](#nuclear-data-uncertainty-on-the-dose)).
- ``model.generate_weight_windows(schedule=schedule, tallies=tallies, total_particles=None, seed=1, threads=None, max_runtime=None)``: a ``DecayPhotonWeightWindows``, to put on the model (``model.variance_reduction = windows``) for ``simulate_decay_photons``; ``.generation``, ``.diagnose()``, ``.step_weights``, ``.window(particle, step)``, ``.to_arrow(path)``, ``DecayPhotonWeightWindows.from_arrow(source)``.
- ``yamc.PulseSchedule([steps...])``: the timeline; ``.sources`` lists its distinct sources, ``len(schedule)`` its step count.
- ``schedule.time_correct_tally(results, steps=None, data_uncertainty=None)``: returns a ``DoseResult`` with ``.mean`` / ``.standard_deviation`` / ``.by_nuclide`` / ``.times``, and ``.data_standard_deviation`` / ``.total_standard_deviation`` / ``.data_uncertainty_info`` when ``data_uncertainty`` is given.

Parent-nuclide binning is set by the ``parent_nuclides=`` argument on
``Tally`` (step 1). No separate setup call is needed.
