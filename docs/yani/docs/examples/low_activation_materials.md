# Which structural alloy activates least?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

Reduced-activation alloys were developed for fusion by leaving out the
elements that make long-lived nuclides: nickel, molybdenum, niobium and cobalt
from steel, replaced by tungsten, vanadium and tantalum. This example puts
three candidates for a first wall side by side under the same irradiation: a
conventional austenitic stainless steel, the reduced-activation ferritic
martensitic steel Eurofer97, and the vanadium alloy V-4Cr-4Ti. It compares
their decay heat, how long until each can be recycled by remote handling or by
hand, and their waste category.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum and the alloys

The first-wall spectrum is the one assumed in
[the contact dose example](first_wall_contact_dose.md). For a real machine it
comes from a transport calculation, which
[yamc](https://fusion-energy.github.io/yamc-and-yani/yamc/) does with its
[flux spectrum tally](https://fusion-energy.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra).
The steels come from [`yani.materials.fusion`](../usage.md#materials), by
mass with their impurities at their specified maxima, since they decide the
long-lived activity. The vanadium alloy is typed out with assumed round-number
impurities; the collection's `V-4Cr-4Ti-with-impurities` carries the measured
ones of the NIFS-HEAT-2 heat instead.

```python
import yani

yani.neutron_cross_section_data = "tendl-2025"
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_branch_ratios = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"      # TENDL has no decay data
yani.transmutation_fission_yields = "endf-b8.1"  # nor fission yields

first_wall = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e2, 1e4, 1e5, 1e6, 5e6, 1.3e7, 1.5e7],
        probabilities=[0.02, 0.05, 0.08, 0.08, 0.15, 0.20, 0.10, 0.32],
    )
)

stainless = yani.materials.fusion.material(key="316L(N)-IG-with-impurities", name="316L(N)-IG")
eurofer = yani.materials.fusion.material(key="Eurofer97-with-impurities", name="Eurofer97")
# Round-number impurities by mass: here the metallic impurities decide the
# answer.
vanadium = yani.Material(
    composition={
        "V": 0.9183, "Cr": 0.04, "Ti": 0.04, "Si": 0.0004, "O": 0.0003,
        "N": 0.0001, "C": 0.0001, "Al": 0.0001, "Fe": 0.0001, "Mo": 0.00001,
        "Nb": 0.000001,
    },
    fraction_type="mass", density=6.05, name="V-4Cr-4Ti",
)
alloys = [stainless, eurofer, vanadium]
```

## Irradiate all three at once

Five full-power years at 5e14 n/cm²/s, then cooling to 1000 years. The three
share one schedule, so [one call](../usage.md#several-materials-at-once)
solves them together:

```python
cooling = yani.cooldown_steps((1, "d"), (1000, "a"), 60)
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=5e14, duration=(5, "a"), source=first_wall)] + cooling
)
results = yani.transmute(materials=alloys, schedules=schedule)

# Step 0 is the initial alloy and step 1 shutdown, so the cooling steps are 2
# onwards, in step_materials and cooling_times alike.
years = results.cooling_times(alloys[0].id, units="a")[2:]
```

## Compare them

The limits are the ones used in fusion waste studies: 10 mSv/h for recycling
by remote handling, 10 µSv/h for hands-on recycling, and the UK's 12 GBq/t
(12,000 Bq/g) of beta and gamma activity for low-level waste, the `UK_LLW`
limit set. [`time_below`](../usage.md#how-long-until-a-limit-is-met) and
`time_to_clear` decay the shutdown inventory exactly, to whatever time it
takes, so the answers are not cut off at the last cooling step:

```python
dose = {}
for alloy in alloys:
    steps = results.step_materials(material_id=alloy.id)
    shutdown = steps[1]
    dose[alloy.name] = [m.contact_dose(units="Sv/h") for m in steps[2:]]
    print(f"{alloy.name}: {steps[2].decay_heat(units='W/kg'):.3g} W/kg after a day, "
          f"remote recycling after {shutdown.time_below(10, 'mSv/h', time_units='a'):.3g} years, "
          f"hands-on after {shutdown.time_below(10, 'uSv/h', time_units='a'):.3g} years, "
          f"LLW after {shutdown.time_to_clear('UK_LLW', time_units='a'):.3g} years")
```

```text
316L(N)-IG: 21.1 W/kg after a day, remote recycling after 4.95e+03 years, hands-on after 1.2e+07 years, LLW after 5.19e+06 years
Eurofer97: 11.9 W/kg after a day, remote recycling after 68.3 years, hands-on after 5.39e+05 years, LLW after 6.83e+06 years
V-4Cr-4Ti: 13.4 W/kg after a day, remote recycling after 6.1 years, hands-on after 3.75e+05 years, LLW after 1.56e+04 years
```

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
for name, values in dose.items():
    ax.plot(years, values, label=name)
ax.axhline(1e-2, color="grey", linestyle="--")
ax.text(years[0], 1.4e-2, "remote recycling", color="grey")
ax.axhline(1e-5, color="grey", linestyle=":")
ax.text(years[0], 1.4e-5, "hands-on", color="grey")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("time after shutdown [years]")
ax.set_ylabel("contact dose rate [Sv/h]")
ax.legend()
fig.savefig("low_activation_materials.png", dpi=150)
```

![Contact dose of three first-wall alloys against time after shutdown](../images/low_activation_materials.png)

The decay heat a day after shutdown differs by less than a factor of two, but
the dose a decade later differs by more than a million. For the first ten
years each alloy's dose is Co60 and Mn54: the stainless steel reads 800 Sv/h
from its 0.05% cobalt, Eurofer 20 Sv/h from its 0.01%, and the vanadium alloy, with almost no
iron or cobalt, 0.5 mSv/h. So V-4Cr-4Ti can be recycled by remote handling
after six years, Eurofer after 70, once its Co60 has gone, and the stainless
steel only after almost 5,000 years.

What is left after a century is set by impurities in every alloy: Nb94, from
niobium and from molybdenum by Mo94(n,p), with Nb91 beside it. Its 20,000-year
half-life still holds the stainless steel at 13 mSv/h after a thousand years,
just above the remote recycling limit, and Eurofer, with 0.005% niobium, at
about 1 mSv/h. The vanadium alloy is at 0.04 mSv/h, Nb94 and Al26 from its
aluminium. None of the three reaches hands-on
recycling within 100,000 years at these specified maxima.
[`largest_contributors`](../usage.md#results) gives the activity breakdown that
decides the waste category, for one step:

```python
for alloy in alloys:
    cooled = results.step_materials(material_id=alloy.id)[2:]
    at_100 = next(m for m, y in zip(cooled, years) if y >= 100)
    top = yani.largest_contributors([at_100], units="Bq/g", count=3)
    print(alloy.name, {name: f"{values[0]:.2g}" for name, values in top.items()})
```

```text
316L(N)-IG {'Ni63': '7.5e+07', 'Nb91': '1.6e+07', 'Mo93': '2.1e+06', 'other': '4.2e+06'}
Eurofer97 {'Ni63': '2.5e+05', 'C14': '2.3e+05', 'H3': '4.8e+04', 'other': '1.1e+05'}
V-4Cr-4Ti {'C14': '7.8e+04', 'H3': '2.1e+04', 'Nb91': '6.3e+03', 'other': '3e+03'}
```

None of the three is low-level waste for at least 15,000 years, and the
reason is not the alloying elements. In the vanadium alloy the largest
activity after a century is C14, made by N14(n,p) on the nitrogen, and in
Eurofer it is C14 beside Ni63 from its 0.01% nickel: 0.03% nitrogen in the
steel and 0.01% in the vanadium are enough to keep each above
12,000 Bq/g for thousands of years, and Eurofer for millions, because of
Mn53 (3.7 million years) from its iron, which no specification can remove. In the stainless steel it is Ni63 from its 12%
nickel. Nitrogen is the impurity a low-level waste target puts the tightest
limit on, as the [impurity limits example](impurity_limits.md) shows for the
dose.
