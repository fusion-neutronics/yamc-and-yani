# How much tritium sits in a lithium-lead breeder?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

A fusion plant makes its own tritium, by neutron capture on Li6 in its
breeding blanket. In a lithium-lead blanket the liquid metal circulates out
of the blanket to an extraction system, which takes the tritium out to the
fuel cycle. The tritium in the breeder at any moment is a safety concern and a
loss from the fuel cycle, and how much there is depends on how fast it is
extracted. This example breeds tritium in PbLi with continuous extraction to a
storage tank, and follows both inventories through a month of operation and
the years after.

## Installing

```bash
pip install yani matplotlib
```

## The data

The breeder takes both its cross sections and its reaction network from
ENDF/B-VIII.1:

```python
import yani

yani.neutron_cross_section_data = "endf-b8.1"
yani.transmutation_reactions = "endf-b8.1"
yani.transmutation_branch_ratios = "endf-b8.1"
yani.transmutation_decay_data = "endf-b8.1"
yani.transmutation_fission_yields = "endf-b8.1"
```

## The breeder, the tank and the extraction

The spectrum in a lithium-lead blanket is softened by the lead, with many
neutrons slowed to where Li6 captures them best. A coarse histogram of that
shape is assumed here. For a real blanket it comes from a transport
calculation, which [yamc](https://fusion-energy.github.io/yamc-and-yani/yamc/)
does with its
[flux spectrum tally](https://fusion-energy.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra).

The breeder is a cubic metre of Pb-17Li enriched to 90% Li6. The tank is
outside the machine and is never irradiated. It starts empty, holding only
what is extracted into it.
[`Processing`](../usage.md#continuous-processing) moves the tritium from the
breeder to the tank with a 2 hour half-time, the time the loop takes to
extract half of what is in the breeder, and vents the helium the Li6 makes:

```python
blanket = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e2, 1e4, 1e5, 1e6, 5e6, 1.3e7, 1.5e7],
        probabilities=[0.06, 0.12, 0.14, 0.12, 0.18, 0.20, 0.06, 0.12],
    )
)

breeder = yani.Material(
    composition={"Pb": 0.83, "Li": yani.enriched(0.17, target="Li6", percent=90)},
    density=9.4,
    volume=1e6,           # cm3
    name="PbLi breeder",
)
tank = yani.Material.from_atom_densities({}, volume=1e5, name="tank")   # starts empty

loop = yani.Processing()
loop.add_transfer(breeder, "H3", rate=(2, "h"), rate_units="half-time", destination=tank)
loop.add_transfer(breeder, "He", rate=(2, "h"), rate_units="half-time")   # vented
```

## Run a month of operation

Thirty days at 1e14 n/cm²/s, as daily steps so the inventories are reported
each day, then cooling to ten years. Processing is passed to the batch
[`yani.transmute`](../usage.md#continuous-processing), and the tank, named
only as a destination, is carried in the results under its own id:

```python
days = 30
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=1e14, duration=(1, "d"), source=blanket)] * days
    + yani.cooldown_steps((1, "d"), (10, "a"), 10)
)
results = yani.transmute(materials=[breeder], schedules=schedule, processing=loop)
print(sorted(results.material_ids))

def tritium_grams(material: yani.Material, step: int) -> float:
    """The tritium in `material` at the end of `step`, in grams."""
    inventory = results.get_material(material.id, step)
    assert inventory is not None
    grams = inventory.amount(units="g", by_nuclide=True)
    assert isinstance(grams, dict)
    return grams.get("H3", 0.0)

elapsed = [t / 86400 for t in results.times]
for step in [1, 2, 10, 30, 31, 40]:
    print(f"day {elapsed[step]:7.1f}: breeder {tritium_grams(breeder, step):.3g} g, "
          f"tank {tritium_grams(tank, step):.4g} g")
```

```text
[1, 2]
day     1.0: breeder 0.566 g, tank 4.144 g
day     2.0: breeder 0.566 g, tank 8.853 g
day    10.0: breeder 0.565 g, tank 46.46 g
day    30.0: breeder 0.563 g, tank 140 g
day    31.0: breeder 0.000137 g, tank 140.6 g
day  3682.5: breeder 0 g, tank 80.1 g
```

```python
import matplotlib.pyplot as plt

steps = range(1, len(elapsed))  # the tank is empty at step 0
fig, ax = plt.subplots()
ax.plot(elapsed[1:], [tritium_grams(breeder, s) for s in steps], label="in the breeder")
ax.plot(elapsed[1:], [tritium_grams(tank, s) for s in steps], label="extracted to the tank")
ax.set_xscale("symlog", linthresh=1)
ax.set_xlabel("days from the start of operation")
ax.set_ylabel("tritium [g]")
ax.legend()
fig.savefig("tritium_extraction.png", dpi=150)
```

![Tritium in the breeder and in the tank against time](../images/tritium_extraction.png)

The cubic metre breeds 4.7 g of tritium a day at this flux. Within hours the
breeder reaches a steady inventory of 0.57 g, where extraction takes out as
much as is bred, and stays there; the tank fills at the breeding rate. The
steady inventory is the breeding rate times the mean time a triton stays in
the breeder, the half-time divided by ln 2, so it is proportional to the
half-time: an extraction system that took a day rather than two hours would
hold twelve times as much. After shutdown the breeder empties in a day, and
the tank's 140 g decays with tritium's 12.3 year half-life, to 80 g after ten
years.

Over a month the Li6 burns by about half a percent, so the breeding rate hardly
changes. Over a blanket's life it does, and
`add_feed(breeder, {"Li6": 1.0}, rate=..., proportional_to="Li7")` holds the
enrichment by feeding Li6 in proportion to what is left. The same
`Processing` takes a `(times, rates)` table for an extraction rate that
changes, and `steps=` for one that runs only during some steps.
