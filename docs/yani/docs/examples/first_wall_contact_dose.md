# When can a first-wall tile be picked up by hand?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

A tungsten tile taken off the first wall of a fusion machine is intensely
radioactive. Whether a person can handle it, rather than a remote manipulator,
comes down to its contact dose rate: the dose rate with a hand on its surface.
This example irradiates a tungsten tile in a first-wall spectrum, follows its
contact dose rate from shutdown out to a thousand years, and finds when it
falls below a hands-on limit, and which nuclides decide that.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum

The neutron spectrum at the first wall is a 14 MeV peak from the plasma above a
tail of neutrons that have scattered back from the blanket. A coarse histogram
of that shape is assumed here. For a real machine the spectrum comes from a
transport calculation of its geometry, which
[yamc](https://fusion-energy.github.io/yamc-and-yani/yamc/) does: its
[flux spectrum tally](https://fusion-energy.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra)
gives one per cell, and its group values can be passed straight in as the
`probabilities` below. See [Spectra](../usage.md#spectra).

```python
import yani

yani.neutron_cross_section_data = "tendl-2025"
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_branch_ratios = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"      # TENDL has no decay data
yani.transmutation_fission_yields = "endf-b8.1"  # nor fission yields

# A first-wall spectrum: a 14 MeV peak from the plasma above a broad
# scattered tail. Replace it with your own, such as a yamc tally.
first_wall = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e2, 1e4, 1e5, 1e6, 5e6, 1.3e7, 1.5e7],
        probabilities=[0.02, 0.05, 0.08, 0.08, 0.15, 0.20, 0.10, 0.32],
    )
)
```

## Irradiate the tile

Two full-power years at a total flux of 5e14 n/cm²/s, then cooling steps from
an hour to a thousand years, log-spaced by
[`cooldown_steps`](../usage.md#schedules):

```python
# Contact dose is the dose rate at the surface of a thick slab of the material,
# so it needs no volume: a bigger tile of the same material reads the same.
tile = yani.Material(composition={"W": 1.0}, density=19.3)

# Two full-power years at 5e14 n/cm2/s, then cooling from an hour to 1000 years.
cooling = yani.cooldown_steps((1, "h"), (1000, "a"), 70)
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=5e14, duration=(2, "a"), source=first_wall)] + cooling
)
results = tile.transmute(schedule=schedule)

# One material per state: the initial tile, the tile at shutdown, then the end
# of each cooling step. cooling_times shares that index: None before shutdown.
states = results.step_materials(material_id=tile.id)
years = results.cooling_times(tile.id, units="a")
shutdown, cooled, years = states[1], states[2:], years[2:]
```

## When does it fall below the limit?

Handling limits are written in effective dose, which a unit in sieverts asks
for (one in grays gives the absorbed dose in air). 10 µSv/h is used here as the
hands-on limit; set it to the one that applies to you.
[`time_below`](../usage.md#how-long-until-a-limit-is-met) decays the shutdown
inventory exactly, to whatever time it takes, and returns the time after which
the dose stays below the limit, so the answer does not depend on where the
cooling steps fall or stop:

```python
dose = [m.contact_dose(units="uSv/h") for m in cooled]

print(f"at shutdown: {shutdown.contact_dose(units='Sv/h'):.3g} Sv/h")
print(f"after 1000 years: {dose[-1]:.3g} uSv/h")
print(f"below 10 uSv/h after {shutdown.time_below(10, 'uSv/h', time_units='a'):.3g} years")
```

```text
at shutdown: 1.03e+05 Sv/h
after 1000 years: 9.62 uSv/h
below 10 uSv/h after 280 years
```

Not for almost three centuries, and then only just. To see why, plot the total with the
nuclides behind it.
[`largest_contributors`](../usage.md#results) picks the ones with the largest
share of the dose at any time, so the long-lived ones that carry the tail are
kept beside the short-lived ones that dominate at shutdown, and everything else
is summed into "other":

```python
import matplotlib.pyplot as plt

# The nine nuclides with the largest share of the total at any time, so the
# long-lived ones that carry the tail are kept along with the short-lived ones.
series = yani.largest_contributors(cooled, units="uSv/h", count=9)

fig, ax = plt.subplots()
ax.plot(years, dose, color="black", linewidth=2, label="total")
for name, values in series.items():
    other = name == "other"
    ax.plot(years, values, label=name, color="black" if other else None, linestyle=":" if other else "-")
ax.axhline(10, color="red", linestyle="--", label="10 µSv/h")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(1e-2, max(dose) * 4)
ax.set_xlabel("time after shutdown [years]")
ax.set_ylabel("contact dose rate [µSv/h]")
ax.legend(fontsize="small", ncol=2)
fig.savefig("first_wall_contact_dose.png", dpi=150)
```

![Contact dose rate of the tungsten tile against time after shutdown](../images/first_wall_contact_dose.png)

At shutdown the tile reads about 1.0×10⁵ Sv/h, nearly all of it W187 (24 hour
half-life) from capture on W186. Once that has gone, within weeks, Ta182 (114
days) carries the dose for years, with Re184 beside it. By ten years the dose
has fallen by seven decades. Ta179 takes over for a while, and then Hf178m2,
with its 31 year half-life, carries the dose for the next two centuries.

What sets the floor is Re186m, made by capture on Re185, which W184 makes in
turn. Its half-life is about 200,000 years, and it decays to Re186, whose
photons give the dose. That is why the Re186 line falls and then turns flat:
the Re186 made directly during the irradiation decays with its own 3.7 day
half-life over the first few months, until what is left is the Re186 that
Re186m keeps making, in equilibrium with it and decaying only as slowly as
Re186m does. The pair holds the tile at about 9.6 µSv/h, just under the
limit, for as long as Re186m lasts. So this tile is hands-on material after 280
years, once Hf178m2 has gone, but with no margin: a little more Re186m and it
would stay above the limit for tens of thousands of years. Which side it lands
on depends on the fluence: a shorter
irradiation or a softer spectrum makes less Re186m. That is the question to
put to this calculation with your own spectrum and lifetime.
