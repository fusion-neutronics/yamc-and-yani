# When can the activated first wall and shield leave the site?

After five full-power years at 500 MW, the tungsten armour, the Eurofer first
wall and the stainless steel shield of the machine in the
[dpa example](first_wall_dpa.md) come out radioactive. How active are they,
how much heat do they make and how much gamma dose is there beside them, and
how long must each decay before it is low-level waste, or clear of
regulation altogether?

**Uses:** a flux spectrum on cells ([Tallies](../tallies.md)), ``transmute()``
with a cooling curve, and activity, decay heat, contact dose and clearance
([Materials](../materials.md#transmutation)).

## Spectra from one transport

The machine is the dpa example's, with a flux spectrum on 709 groups in each
part to be assessed. The parts' materials are made ``transmutable``, with a
volume of 1 cm³: every result below is per gram or per kilogram, so the
volume only has to be there.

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


tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten", transmutable=True, volume=1.0)
eurofer = yamc.Material(
    composition={"Fe": 0.89, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "C": 0.001},
    density=7.78,
    fraction_type="mass",
    name="eurofer",
    transmutable=True,
    volume=1.0,
)
breeder = yamc.Material(
    composition={"Pb": 0.83, "Li": yamc.enriched(0.17, target="Li6", percent=60.0)}, density=9.4, name="lithium lead"
)
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")
steel.transmutable, steel.volume = True, 1.0

radii = [400.0, 400.2, 402.2, 462.2, 492.2]
spheres = [yamc.Sphere(radius=r) for r in radii[:-1]] + [yamc.Sphere(radius=radii[-1], boundary="vacuum")]
parts = {  # name: (material, inner sphere index)
    "armour": (tungsten, 0),
    "first wall": (eurofer, 1),
    "shield": (steel, 3),
}
cells = {
    name: yamc.Cell(
        region=spheres[i].above & spheres[i + 1].below, material=material, name=name,
        volume=shell(radii[i], radii[i + 1]),
    )
    for name, (material, i) in parts.items()
}
geometry = yamc.Geometry(
    [
        yamc.Cell(region=spheres[0].below, name="plasma"),
        *cells.values(),
        yamc.Cell(region=spheres[2].above & spheres[3].below, material=breeder, name="breeder"),
    ]
)
spectra = yamc.Tally(scores=["flux"], cells=list(cells.values()), energy_group_structure="CCFE-709", name="spectra")
model = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[spectra], verbose=[])
neutrons_per_second = 500e6 / (17.59e6 * 1.602176634e-19)
flux = np.array(
    model.simulate_transport(total_particles=500_000, seed=1).with_source_strength(neutrons_per_second)[spectra]
    .to("1/(cm2 s)").mean
).reshape(len(cells), -1)
for name, groups in zip(cells, flux):
    print(f"{name:>10}: {groups.sum():.3g} n/cm2/s")
```

```text
    armour: 1.5e+15 n/cm2/s
first wall: 1.5e+15 n/cm2/s
    shield: 1.07e+14 n/cm2/s
```

## Five years, then a century of cooling

Each part is irradiated for five years in its own spectrum, then cooled from
an hour to a hundred years. ``cooldown_steps`` spaces the cooling points
evenly in log time:

```python
cooling = yamc.cooldown_steps((1, "h"), (100, "a"), 40)
cooled = {}
for (name, (material, _)), groups in zip(parts.items(), flux):
    shape = yamc.NeutronSource(energy=yamc.sources.Histogram("CCFE-709", groups.tolist()))
    schedule = yamc.PulseSchedule([yamc.Pulse(source=shape, rate=groups.sum(), duration=(5, "a"))] + cooling)
    run = material.transmute(schedule=schedule)
    cooled[name] = run.step_materials(material_id=material.id)[1:]  # shutdown, then each cooling point
times = np.array(run.times[1:])
years_cooled = (times - times[0]) / (365.25 * 24 * 3600)
```

## Activity, heat and dose

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
quantities = [
    ("activity [Bq/g]", lambda m: m.activity(units="Bq/g")),
    ("decay heat [W/kg]", lambda m: m.decay_heat(units="W/kg")),
    ("contact dose [Sv/h]", lambda m: m.contact_dose(units="Sv/h")),
]
for ax, (label, quantity) in zip(axes, quantities):
    for name, states in cooled.items():
        ax.loglog(years_cooled[1:], [quantity(state) for state in states[1:]], label=name)
    ax.set_xlabel("years after shutdown")
    ax.set_ylabel(label)
axes[0].legend()
fig.savefig("cooling.png", dpi=100)

for name, states in cooled.items():
    for when, state in (("at shutdown", states[0]), ("10 years on", states[np.searchsorted(years_cooled, 10.0)])):
        largest = sorted(state.activity(units="Bq/g", by_nuclide=True).items(), key=lambda kv: -kv[1])[:3]
        print(
            f"{name:>10} {when:>11}: {state.activity(units='Bq/g'):.3g} Bq/g, "
            f"{state.contact_dose(units='uSv/h'):.3g} uSv/h; mostly "
            + ", ".join(f"{nuclide} ({value / state.activity(units='Bq/g'):.0%})" for nuclide, value in largest)
        )
```

![Activity, decay heat and contact dose of each part against cooling time](activation_waste/cooling.png)

```text
    armour at shutdown: 7.46e+11 Bq/g, 1.15e+10 uSv/h; mostly W185 (48%), W181 (22%), W187 (17%)
    armour 10 years on: 6.11e+06 Bq/g, 520 uSv/h; mostly Ta179 (99%), H3 (1%), Re187 (0%)
first wall at shutdown: 3.81e+11 Bq/g, 4.38e+10 uSv/h; mostly Fe55 (59%), Mn56 (23%), Cr51 (7%)
first wall 10 years on: 1.03e+10 Bq/g, 2.87e+05 uSv/h; mostly Fe55 (100%), Mn54 (0%), H3 (0%)
    shield at shutdown: 8.7e+09 Bq/g, 1.93e+09 uSv/h; mostly Mn56 (49%), Mo99 (12%), Fe55 (11%)
    shield 10 years on: 5.44e+07 Bq/g, 2.56e+05 uSv/h; mostly Fe55 (78%), Ni63 (21%), Co60 (1%)
```

## How long until it can go

``time_to_clear`` finds how long each part must decay to stay below a set of
limits for good. Three UK sets: very low level waste (VLLW), low level waste
(LLW), and out of scope of regulation (EPR 2016):

```python
limits = {"UK_VLLW": "very low level", "UK_LLW": "low level", "UK_EPR16_out_of_scope": "out of scope"}


def years(t):
    return f"{t:.3g} years" if t < 1e5 else "never (over 100,000 years)"


for name, states in cooled.items():
    print(f"{name}:")
    for limit, label in limits.items():
        after_century = states[-1].clearance_index(limit)
        print(f"  {label:>14}: {years(states[0].time_to_clear(limit, time_units='a')):>27}, "
              f"set after a century by {after_century.dominant(1)[0][0]}")
```

```text
armour:
  very low level:  never (over 100,000 years), set after a century by H3
       low level:                  32.8 years, set after a century by H3
    out of scope:  never (over 100,000 years), set after a century by Re187
first wall:
  very low level:  never (over 100,000 years), set after a century by Mn53
       low level:  never (over 100,000 years), set after a century by Mn53
    out of scope:  never (over 100,000 years), set after a century by Be10
shield:
  very low level:  never (over 100,000 years), set after a century by Ni63
       low level:  never (over 100,000 years), set after a century by Ni63
    out of scope:  never (over 100,000 years), set after a century by Nb91
```

## What it shows

- **At shutdown the armour and the first wall are equally active**, a few
  hundred GBq/g each, but from different nuclides: tungsten's own capture and
  (n,2n) products in the armour, iron's Fe55 and Mn56 in the first wall. The
  contact dose beside the first wall is four times the armour's, because the
  armour's emitters give mostly low-energy photons and Mn56's are hard.
- **The armour cools fastest.** Its tungsten isotopes have half-lives of days
  to months, so after ten years its activity is down by five orders of
  magnitude, to Ta179 (1.8 years). It reaches low level waste after 33 years.
- **The steels do not cool to low level waste in any useful time.** Fe55
  (2.7 years) holds the first wall's activity up for decades, and behind it is
  Mn53 (3.7 million years), made from Fe54 by (n,d) and (n,np): about
  20,000 Bq/g after a century, against the UK low level limit of 12 Bq/g. The shield is held up by Ni63 (101
  years) and, longer still, Ni59, from the nickel in SS316.
- **Clearance out of regulation is out of reach for all three.** Each part
  stays above the EPR16 out-of-scope limits for more than 100,000 years: the
  long-lived products of trace and minor elements (Re187, Be10, Nb91) set it.

## Conclusion

Of the three, only the tungsten armour becomes low level waste within a
working lifetime. The steels are held above the limit by nuclides made from
their main elements: Mn53 from iron in both, and Ni59 and Ni63 from the nickel
of SS316. Changing the minor elements of a steel cannot remove Mn53, so at a
first wall's fluence any steel stays above the low level limit, and only its
time in the machine or its disposal route can change. The same steps, a
spectrum tally, ``transmute()`` and ``time_to_clear``, rank candidate
materials for a component before it is designed.
