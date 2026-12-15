# What do five years at full power do to a tungsten first wall?

Neutrons turn tungsten into rhenium, rhenium into osmium, and leave hydrogen
and helium behind. Rhenium and osmium harden tungsten and make it brittle,
and helium swells it. The first wall here is the one of the
[dpa example](first_wall_dpa.md): 2 mm of tungsten armour on 2 cm of Eurofer,
in front of 60 cm of lithium lead at 60% Li6, around a 4 m plasma making
500 MW of D-T fusion. How much rhenium, osmium, tantalum and gas are in the
armour after five full-power years, does the breeding change as the blanket
burns, and does it matter that a real machine runs in pulses?

**Uses:** coupled transport and transmutation with
``simulate_transmutation()``, the model's tallies at every step, the
inventory and gas production through time
([Transmutation](../simulate_transmutation.md)), and ``transmute()`` on a
tallied spectrum for a pulsed schedule ([Materials](../materials.md#transmutation)).

## Materials and geometry

Materials that transmute are marked ``transmutable=True`` and given their
volume, which for a spherical shell is exact. The transmutation data come from
ENDF/B-VIII.1, as the cross sections do.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.transmutation_decay_data = "endf-b8.1"
yamc.transmutation_reactions = "endf-b8.1"
yamc.transmutation_fission_yields = "endf-b8.1"


def shell(inner, outer):
    return 4 / 3 * np.pi * (outer**3 - inner**3)


tungsten = yamc.Material(
    composition={"W": 1.0}, density=19.3, name="tungsten", transmutable=True, volume=shell(400.0, 400.2)
)
eurofer = yamc.Material(
    composition={"Fe": 0.89, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "C": 0.001},
    density=7.78,
    fraction_type="mass",
    name="eurofer",
)
breeder = yamc.Material(
    composition={"Pb": 0.83, "Li": yamc.enriched(0.17, target="Li6", percent=60.0)},
    density=9.4,
    name="lithium lead",
    transmutable=True,
    volume=shell(402.2, 462.2),
)
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")

plasma = yamc.Sphere(radius=400.0)
armour_back = yamc.Sphere(radius=400.2)
first_wall_back = yamc.Sphere(radius=402.2)
breeder_back = yamc.Sphere(radius=462.2)
shield_back = yamc.Sphere(radius=492.2, boundary="vacuum")
armour = yamc.Cell(region=plasma.above & armour_back.below, material=tungsten, name="armour")
blanket = yamc.Cell(region=first_wall_back.above & breeder_back.below, material=breeder, name="breeder")
geometry = yamc.Geometry(
    [
        yamc.Cell(region=plasma.below, name="plasma"),
        armour,
        yamc.Cell(region=armour_back.above & first_wall_back.below, material=eurofer, name="first wall"),
        blanket,
        yamc.Cell(region=breeder_back.above & shield_back.below, material=steel, name="shield"),
    ]
)
```

## Five years at full power

Three tallies come along with every step's transport: the TBR, the damage
energy in the armour, and the armour's flux spectrum, kept for the pulsed
schedule further down. Each year is one step, and ``"coupled"`` runs the
transport again at every step on the compositions the burning has reached.

```python
source = yamc.NeutronSource()
tbr = yamc.Tally(scores=["H3-production"], cells=blanket, name="tbr")
damage = yamc.Tally(scores=["damage-energy"], cells=armour, name="armour damage")
armour_spectrum = yamc.Tally(scores=["flux"], cells=armour, energy_group_structure="CCFE-709", name="armour spectrum")
model = yamc.Model(geometry=geometry, source=source, tallies=[tbr, damage, armour_spectrum], verbose=[])

neutrons_per_second = 500e6 / (17.59e6 * 1.602176634e-19)
schedule = yamc.PulseSchedule(
    [yamc.Pulse(source=source, rate=neutrons_per_second, duration=(1, "a")) for _ in range(5)]
)
results = model.simulate_transmutation(method="coupled", schedule=schedule, total_particles=200_000, seed=1)
years = np.array(results.times) / (365.25 * 24 * 3600)
```

Each step is a transport and a depletion of the armour and the breeder, whose
lead makes a long chain of products: the five steps took 19 minutes on 4 cores.

## What the armour turns into

The atom fraction of each element in the armour, from the composition at
every step:

```python
def element_fractions(material_id, step):
    nuclides = results.get_material_nuclides(material_id=material_id, step=step)
    total = sum(nuclides.values())
    fractions = {}
    for nuclide, density in nuclides.items():
        element = "".join(c for c in nuclide.split("_")[0] if c.isalpha())
        fractions[element] = fractions.get(element, 0.0) + density / total
    return fractions


evolution = [element_fractions(tungsten.id, step) for step in range(len(years))]
gas = results.get_gas_production(material_id=tungsten.id)
assert gas is not None
print(" year      Re appm     Os appm     Ta appm      H appm     He appm")
for step, year in enumerate(years):
    row = "".join(f"{evolution[step].get(e, 0.0) * 1e6:12.4g}" for e in ("Re", "Os", "Ta"))
    print(f"{year:5.1f}{row}{gas['H'][step]:12.4g}{gas['He'][step]:12.4g}")
```

```text
 year      Re appm     Os appm     Ta appm      H appm     He appm
  0.0           0           0           0           0           0
  1.0        3536       43.44       969.8       7.461       2.507
  2.0        7852       206.4        2487       14.98        5.02
  3.0   1.203e+04       491.8        4019       22.58       7.546
  4.0   1.604e+04       897.5        5498       30.23       10.08
  5.0    1.99e+04        1422        6915       37.93       12.61
```

## Tallies as the blanket burns

The TBR and the armour's damage energy, from each step's own transport:

```python
tbrs, tbr_errors = results.tally_evolution(tbr)
damages, _ = results.tally_evolution(damage)
li6 = results.get_nuclide_evolution(material_id=breeder.id, nuclide="Li6")
assert li6 is not None
for year, value, error, energy, lithium in zip(years[:-1], tbrs, tbr_errors, damages, li6):
    print(
        f"year {year:.0f} to {year + 1:.0f}: TBR {value[0]:.4f} +/- {error[0]:.4f}, "
        f"Li6 {lithium / li6[0]:.4f} of the start, armour damage energy {energy[0]:.4g} eV per neutron"
    )
print(f"after five years Li6 is {li6[-1] / li6[0]:.4f} of the start")
```

```text
year 0 to 1: TBR 1.4285 +/- 0.0038, Li6 1.0000 of the start, armour damage energy 4988 eV per neutron
year 1 to 2: TBR 1.4206 +/- 0.0037, Li6 0.9828 of the start, armour damage energy 4962 eV per neutron
year 2 to 3: TBR 1.4106 +/- 0.0037, Li6 0.9657 of the start, armour damage energy 4998 eV per neutron
year 3 to 4: TBR 1.4076 +/- 0.0037, Li6 0.9488 of the start, armour damage energy 4984 eV per neutron
year 4 to 5: TBR 1.4168 +/- 0.0037, Li6 0.9321 of the start, armour damage energy 4946 eV per neutron
after five years Li6 is 0.9154 of the start
```

## Pulses

A tokamak does not run continuously. With the spectrum the armour saw in the
first year, ``transmute()`` follows the armour through a week of two-hour
pulses with an hour between them, and through a week at the same average
flux without the pulses. No transport runs: the flux is the tally's track
length per cm³ times the source rate.

```python
first_year = results.tally_results(1)
assert first_year is not None
armour_flux = np.array(first_year[armour_spectrum].to("1/(cm2 s)").mean)  # per energy group
total_flux = armour_flux.sum()
shape = yamc.NeutronSource(energy=yamc.sources.Histogram("CCFE-709", armour_flux.tolist()))

pulsed = yamc.PulseSchedule(
    [
        step
        for _ in range(7 * 8)
        for step in (yamc.Pulse(source=shape, rate=total_flux, duration=(2, "h")), yamc.Cooldown(duration=(1, "h")))
    ]
)
steady = yamc.PulseSchedule(
    [yamc.Pulse(source=shape, rate=total_flux * 2 / 3, duration=(3, "h")) for _ in range(7 * 8)]
)
fresh = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten", transmutable=True, volume=1.0)
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for label, plan in (("2 h pulses, 1 h dwell", pulsed), ("steady at the same average", steady)):
    run = fresh.transmute(schedule=plan)
    states = run.step_materials(material_id=fresh.id)
    hours = np.array(run.times) / 3600
    activity = np.array([state.activity(units="GBq/g") for state in states])
    ax.plot(hours, activity, label=label)
    w187 = [state.activity(units="GBq/g", by_nuclide=True).get("W187", 0.0) for state in states]
    print(f"{label}: {activity[-1]:.4g} GBq/g at the end of the week, {w187[-1] / activity[-1]:.0%} of it W187")
ax.set_xlabel("hours")
ax.set_ylabel("armour activity [GBq/g]")
ax.legend()
fig.savefig("pulses.png", dpi=100)
```

```text
2 h pulses, 1 h dwell: 108.9 GBq/g at the end of the week, 81% of it W187
steady at the same average: 110.6 GBq/g at the end of the week, 81% of it W187
```

![Armour activity through a week of pulses and at a steady flux](first_wall_transmutation/pulses.png)

## What it shows

- **Rhenium builds up at 0.4 at% a year**, from W186 capturing a neutron and
  the W187 it makes decaying, to 2 at% after five years. Osmium, made from
  rhenium in turn, grows faster than the square of the time: it is 0.1 at% after
  five years and rising faster than rhenium. Tantalum, from the (n,p) and
  (n,2n) family of reactions on tungsten, reaches 0.7 at%.
- **The gas is little:** 38 appm of hydrogen and 13 of helium in five years,
  against 2 at% of rhenium. Tungsten's threshold reactions that make gas are
  small, which is one reason it is used here.
- **The blanket burns, and the TBR barely moves.** Five years use up 8.5% of
  the Li6, but the TBR changes by less than 1%, within the tally's statistical
  error from one step to the next: at 60% enrichment the blanket has Li6 to
  spare, and the coupled run shows it rather than assuming it.
- **The armour's damage energy per neutron does not change** as rhenium and
  osmium build up: at a few per cent they do not alter how neutrons slow down.
- **Pulses do not matter for these nuclides.** Through a week of two-hour
  pulses the activity follows the steady run at the same average flux to
  within 2%, rippling by the share W187 (24 h half-life) loses in each hour of
  dwell. Nuclides with half-lives of minutes would ripple far more, and only
  for them does the schedule have to follow the pulses.

## Conclusion

After five full-power years the armour is 97% tungsten, with 2% rhenium,
0.7% tantalum and 0.1% osmium. That is enough rhenium and osmium to start
forming brittle phases, so the composition from a coupled run is what a
materials model of the armour should start from. The average flux is good
enough to compute the long-lived inventory, and ``transmute()`` on a tallied
spectrum follows a pulsed schedule exactly when the short-lived nuclides
matter.
