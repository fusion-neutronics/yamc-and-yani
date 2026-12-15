# Which structural alloy lets the vacuum vessel become low level waste?

The first wall of a power plant stays above the low level waste limit
whatever steel it is made of (see the [activation example](activation_waste.md)).
The vacuum vessel sits behind the blanket and shield, in a flux a thousand
times lower, for the life of the plant. There the choice of alloy can decide
whether it is low level waste when the plant closes. Which of the candidate
alloys in yamc's fusion materials collection gets there, after how long, and
what holds back the ones that don't?

**Uses:** the [fusion materials collection](../materials.md#material-collections),
a flux spectrum on cells ([Tallies](../tallies.md)), ``transmute()`` over a
plant lifetime, and contact dose and clearance
([Materials](../materials.md#transmutation)).

## The candidates

Four alloys from ``yamc.materials.fusion``: the reduced-activation ferritic
martensitic steels Eurofer97 and F82H, the ITER vessel's 316L(N)-IG, and the
vanadium alloy V-4Cr-4Ti. What decides a waste class is mostly the
impurities, and the collection's entries are not alike there: ``entry(name)["source"]``
says Eurofer97 and 316L(N)-IG carry their specified impurity maxima, while
the F82H and V-4Cr-4Ti entries are analyses of their alloying elements alone.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.transmutation_decay_data = "endf-b8.1"
yamc.transmutation_reactions = "endf-b8.1"
yamc.transmutation_fission_yields = "endf-b8.1"

names = ["Eurofer97", "F82H", "316L(N)-IG", "V-4Cr-4Ti"]
for name in names:
    print(f"{name:>11}: {yamc.materials.fusion.entry(name)['source']}")
```

```text
  Eurofer97: F4E-2008-GRT-010 technical specification: target values for C, Mn, Cr, Ta, W and N, mid-range V (0.15-0.25 wt%), maxima for every impurity; density at room temperature
       F82H: IEA heat 9741 analysis of the alloying elements; no impurity analysis is bundled
 316L(N)-IG: ITER grade 316L(N): mid-range of the specified alloying ranges, maxima for the impurities (Co 0.05, Nb 0.01, Ta 0.01 wt%)
  V-4Cr-4Ti: NIFS-HEAT-2 analysis of Cr, Ti, C, N and O; no metallic impurity analysis is bundled
```

Compared as they are, an alloy with no impurities would win by default. So
F82H and V-4Cr-4Ti are given Eurofer97's specified impurity maxima for every
element they don't already have, taken from their main element (iron or
vanadium), and the four are compared on equal terms:

```python
eurofer = yamc.materials.fusion.entry("Eurofer97")["composition"]
impurities = {element: fraction for element, fraction in eurofer.items() if fraction <= 1e-4}


def with_impurities(name, main):
    entry = yamc.materials.fusion.entry(name)
    composition = dict(entry["composition"])
    added = {element: f for element, f in impurities.items() if element not in composition}
    composition[main] -= sum(added.values())
    composition.update(added)
    return yamc.Material(
        composition=composition, density=entry["density"], fraction_type="mass", name=name
    )


alloys = {
    "Eurofer97": yamc.materials.fusion.material("Eurofer97"),
    "F82H": with_impurities("F82H", "Fe"),
    "316L(N)-IG": yamc.materials.fusion.material("316L(N)-IG"),
    "V-4Cr-4Ti": with_impurities("V-4Cr-4Ti", "V"),
}
print("impurities added where missing:", ", ".join(f"{e} {f * 1e6:.0f} wppm" for e, f in impurities.items()))
```

```text
impurities added where missing: O 100 wppm, Al 100 wppm, Ni 100 wppm, Cu 100 wppm, Co 100 wppm, P 50 wppm, S 50 wppm, Mo 50 wppm, Nb 50 wppm, B 20 wppm
```

## The vessel's spectrum

The machine is a sphere around a 4 m plasma: 2 mm of tungsten armour, a 2 cm
Eurofer first wall, 60 cm of lead-lithium breeder, 30 cm of water-cooled
steel shield and a 6 cm vessel. One transport gives the spectrum in the
first wall and in the vessel, on 709 groups, at 500 MW:

```python
tungsten = yamc.materials.fusion.material("Tungsten")
breeder = yamc.materials.fusion.material("Pb-17Li")
water = yamc.Material(composition={"H2O": 1.0}, density=1.0, name="water")
shield = yamc.Material.mix_materials([alloys["316L(N)-IG"], water], [0.6, 0.4], fraction_type="volume", name="shield")

radii = [400.0, 400.2, 402.2, 462.2, 492.2, 498.2]
spheres = [yamc.Sphere(radius=r) for r in radii[:-1]] + [yamc.Sphere(radius=radii[-1], boundary="vacuum")]
fills = [tungsten, alloys["Eurofer97"], breeder, shield, alloys["316L(N)-IG"]]
labels = ["armour", "first wall", "breeder", "shield", "vessel"]
cells = [
    yamc.Cell(region=inner.above & outer.below, material=fill, name=label)
    for inner, outer, fill, label in zip(spheres[:-1], spheres[1:], fills, labels)
]
geometry = yamc.Geometry([yamc.Cell(region=spheres[0].below, name="plasma"), *cells])
assessed = [cells[1], cells[4]]
spectra = yamc.Tally(scores=["flux"], cells=assessed, energy_group_structure="CCFE-709", name="spectra")
model = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[spectra], verbose=[])
neutrons_per_second = 500e6 / (17.59e6 * 1.602176634e-19)
result = model.simulate_transport(total_particles=1_000_000, seed=1).with_source_strength(neutrons_per_second)
flux = np.array(result[spectra].to("1/(cm2 s)").mean).reshape(len(assessed), -1)
for cell, groups in zip(assessed, flux):
    print(f"{cell.name:>10}: {groups.sum():.3g} n/cm2/s")
```

```text
first wall: 2.55e+15 n/cm2/s
    vessel: 1.6e+11 n/cm2/s
```

## Thirty years, then a century of cooling

Each alloy is irradiated for 30 full-power years in the vessel's spectrum,
then cooled. The same is done in the first wall's spectrum for comparison,
though a first wall would be replaced every few years:

```python
cooling = yamc.cooldown_steps((1, "d"), (100, "a"), 30)
cooled = {}
for place, groups in zip(["first wall", "vessel"], flux):
    shape = yamc.NeutronSource(energy=yamc.sources.Histogram("CCFE-709", groups.tolist()))
    schedule = yamc.PulseSchedule([yamc.Pulse(source=shape, rate=groups.sum(), duration=(30, "a"))] + cooling)
    for name, alloy in alloys.items():
        alloy.transmutable, alloy.volume = True, 1.0
        run = alloy.transmute(schedule=schedule)
        cooled[place, name] = run.step_materials(material_id=alloy.id)[1:]
times = np.array(run.times[1:])
years_cooled = (times - times[0]) / (365.25 * 24 * 3600)
```

## Dose and waste class

```python
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for name in names:
    states = cooled["vessel", name]
    ax.loglog(years_cooled[1:], [s.contact_dose(units="uSv/h") for s in states[1:]], label=name)
ax.set_xlabel("years after shutdown")
ax.set_ylabel("contact dose of the vessel [µSv/h]")
ax.legend()
fig.savefig("vessel_dose.png", dpi=100)


def years(t):
    return f"{t:.3g} years" if t < 1e5 else "never"


for place in ["first wall", "vessel"]:
    print(f"{place}:")
    for name in names:
        states = cooled[place, name]
        llw = states[0].time_to_clear("UK_LLW", time_units="a")
        held_by = states[-1].clearance_index("UK_LLW").dominant(2)
        at_ten = states[np.searchsorted(years_cooled, 10.0)]
        dose = at_ten.contact_dose(units="uSv/h", by_nuclide=True)
        top = max(dose, key=dose.get)
        print(
            f"  {name:>11}: LLW after {years(llw):>11}; at 10 years {sum(dose.values()):8.3g} uSv/h, "
            f"{dose[top] / sum(dose.values()):.0%} {top}; after a century held by "
            + ", ".join(f"{n} ({v:.2g})" for n, v in held_by)
        )
```

![Contact dose of the vacuum vessel for each alloy against cooling time](vessel_material/vessel_dose.png)

```text
first wall:
    Eurofer97: LLW after       never; at 10 years 1.76e+08 uSv/h, 100% Co60; after a century held by Pt193 (6.4e+02), C14 (1.4e+02)
         F82H: LLW after       never; at 10 years 1.76e+08 uSv/h, 100% Co60; after a century held by Pt193 (1.1e+03), Ni63 (99)
   316L(N)-IG: LLW after       never; at 10 years 1.41e+09 uSv/h, 100% Co60; after a century held by Ni63 (3.9e+04), Nb91 (3.7e+03)
    V-4Cr-4Ti: LLW after 7.18e+04 years; at 10 years 7.27e+07 uSv/h, 100% Co60; after a century held by Ni63 (99), C14 (40)
vessel:
    Eurofer97: LLW after    35 years; at 10 years 9.71e+04 uSv/h, 100% Co60; after a century held by C14 (0.064), Ni63 (0.039)
         F82H: LLW after  34.5 years; at 10 years 9.66e+04 uSv/h, 100% Co60; after a century held by Ni63 (0.039), Nb94 (0.002)
   316L(N)-IG: LLW after 1.83e+03 years; at 10 years 5.15e+05 uSv/h, 100% Co60; after a century held by Ni63 (45), Ni59 (0.7)
    V-4Cr-4Ti: LLW after  31.9 years; at 10 years 1.02e+05 uSv/h, 100% Co60; after a century held by Ni63 (0.039), C14 (0.018)
```

Each nuclide after "held by" is followed by its share of the UK low level
waste index, the sum over nuclides of activity over its limit: above 1 is
above the limit.

## What it shows

- **At the first wall no alloy gets there.** The steels stay above the
  low level limit for good, as in the [activation example](activation_waste.md),
  held by Ni63 from their nickel and by long chains through the tungsten
  of the reduced-activation steels (W to Re to Os to Pt193). The vanadium
  alloy would take 70,000 years.
- **In the vessel the three low-activation alloys are alike.** With the same
  impurities, Eurofer97, F82H and V-4Cr-4Ti all reach low level waste 32 to
  35 years after shutdown, and their dose after a few years is the same,
  all of it Co60 from 100 wppm of cobalt. 316L(N)-IG, with 12% nickel and
  five times the cobalt, takes 1,800 years, held by Ni63 (101 years) and
  Ni59.
- **The impurities decide it, not the alloy.** Taken straight from the
  collection, F82H gave a contact dose 2,000 times lower than Eurofer97's
  at ten years, and V-4Cr-4Ti reached low level waste in under three years.
  Both came from their entries having no impurities at all.

## Conclusion

Any of the reduced-activation alloys makes a vessel that is low level waste
about 35 years after the plant closes, while the austenitic 316L(N)-IG
doesn't in any useful time. Between the reduced-activation alloys, the
difference is the cobalt and nickel the specification allows, so the
specification is worth tightening more than the alloy is worth changing.
Compare alloys from the collection only after giving them the same
impurities: F82H and V-4Cr-4Ti come without any.
