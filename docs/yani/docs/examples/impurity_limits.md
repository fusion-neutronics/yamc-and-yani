# How pure must Eurofer be to recycle by hand after a century?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

Eurofer97 is made without the elements that make long-lived nuclides, but
not entirely: niobium and cobalt are present as impurities, and a few parts
per million of them decide the dose a century after shutdown. This example
sweeps the two together, solving every combination in one call, to
find the specification that brings a first wall below a hands-on recycling
limit after 100 years.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum and the steel

The first-wall spectrum is the one assumed in
[the contact dose example](first_wall_contact_dose.md). For a real machine it
comes from a transport calculation, which
[yamc](https://fusion-energy.github.io/yamc-and-yani/yamc/) does with its
[flux spectrum tally](https://fusion-energy.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra).
Eurofer97 is given by mass at its specified alloying composition, with niobium
and cobalt set per case, 50 wppm each of nickel, copper and molybdenum, and
iron the balance:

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

def eurofer(nb_ppm: float, co_ppm: float, mo_ppm: float = 50) -> yani.Material:
    """Eurofer97 by mass with niobium, cobalt and molybdenum in wppm, iron the
    balance."""
    nb, co, mo = nb_ppm * 1e-6, co_ppm * 1e-6, mo_ppm * 1e-6
    return yani.Material(
        composition={
            "Fe": 0.8883 - nb - co - mo, "Cr": 0.09, "W": 0.011, "Mn": 0.004,
            "V": 0.002, "Ta": 0.0012, "C": 0.0011, "N": 0.0003, "Si": 0.0005,
            "Ni": 0.00005, "Cu": 0.00005, "Nb": nb, "Co": co, "Mo": mo,
        },
        fraction_type="mass",
        density=7.75,
        name=f"Nb {nb_ppm:g}, Co {co_ppm:g}, Mo {mo_ppm:g}",
    )
```

## Solve the sweep

The specified maxima are 50 wppm of niobium and 100 of cobalt. The sweep
stays below them, up to 10 of niobium and 50 of cobalt, fifteen steels in all. They share one
[schedule](../usage.md#schedules), five full-power years at 5e14 n/cm²/s and
then a single cooling step of 100 years, so one
[batch call](../usage.md#several-materials-at-once) solves them together:

```python
niobium = [0.1, 0.3, 1, 3, 10]
cobalt = [0.5, 5, 50]
steels = {(nb, co): eurofer(nb, co) for co in cobalt for nb in niobium}

schedule = yani.PulseSchedule(steps=[
    yani.Pulse(rate=5e14, duration=(5, "a"), source=first_wall),
    yani.Cooldown((100, "a")),
])
results = yani.transmute(materials=list(steels.values()), schedules=schedule)

dose = {}
for key, steel in steels.items():
    after = results.step_materials(material_id=steel.id)[-1]
    dose[key] = after.contact_dose(units="uSv/h")
for co in cobalt:
    print(f"Co {co:>4g} wppm:", ", ".join(f"{dose[nb, co]:.3g}" for nb in niobium), "uSv/h")
```

```text
Co  0.5 wppm: 48.7, 53.1, 68.4, 112, 265 uSv/h
Co    5 wppm: 54.5, 58.9, 74.2, 118, 271 uSv/h
Co   50 wppm: 112, 116, 131, 175, 328 uSv/h
```

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
for co in cobalt:
    ax.plot(niobium, [dose[nb, co] for nb in niobium], marker="o", label=f"Co {co:g} wppm")
ax.axhline(10, color="red", linestyle="--", label="10 µSv/h")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("niobium [wppm]")
ax.set_ylabel("contact dose rate after 100 years [µSv/h]")
ax.legend()
fig.savefig("impurity_limits.png", dpi=150)
```

![Contact dose of Eurofer after 100 years against its niobium and cobalt content](../images/impurity_limits.png)

With 10 wppm of niobium and 50 of cobalt the steel reads 330 µSv/h after a century, and both
impurities matter. Niobium makes Nb94, with a 20,000-year half-life, by
capture on Nb93, and each wppm of it adds about 22 µSv/h. Cobalt makes Co60, which at 5.3 years has gone
through only 19 half-lives by 100 years, so 50 wppm still adds 63 µSv/h;
5 wppm brings that down to 6. But even at 0.1 wppm of niobium and 0.5 of
cobalt the steel is at 49 µSv/h, five times over the limit. The rest has
other sources:

```python
purest = eurofer(0.1, 0.5)
purer = eurofer(0.1, 0.5, mo_ppm=0.5)
check = yani.transmute(materials=[purest, purer], schedules=schedule)
for steel in [purest, purer]:
    after = check.step_materials(material_id=steel.id)[-1]
    top = yani.largest_contributors([after], units="uSv/h", count=4)
    print(steel.name, {name: f"{values[0]:.2g}" for name, values in top.items()})
paths = check.get_production_routes(purer.id, "Co60", step=1)
assert paths is not None  # None if the result holds no such material or step
for route in paths["routes"][:7]:
    print(f"  {route['route']:<52} {route['share']:6.1%}")
```

```text
Nb 0.1, Co 0.5, Mo 50 {'Nb94': '21', 'Nb91': '10', 'Co60': '6.7', 'Hf178_m2': '4.9', 'other': '6'}
Nb 0.1, Co 0.5, Mo 0.5 {'Co60': '6.7', 'Hf178_m2': '4.9', 'Hf178_m1': '3.2', 'Nb94': '2.4', 'other': '2.8'}
  Fe58(n,gamma)Fe59(BETA-)Co59(n,gamma)Co60             23.8%
  Ni60(n,p)Co60_m1(IT)Co60                              19.3%
  Ni60(n,p)Co60                                         13.3%
  Cu63(n,a)Co60_m1(IT)Co60                              13.0%
  Cu63(n,a)Co60                                         10.8%
  Fe58(n,gamma)Fe59(BETA-)Co59(n,gamma)Co60_m1(IT)Co60   8.8%
  Co59(n,gamma)Co60                                      7.1%
```

With niobium gone, most of the Nb94 and the Nb91 left come from the 50 wppm
of molybdenum, through Mo94(n,p) and Mo92 reactions, and reducing molybdenum
to 0.5 wppm removes them but for the 2.4 µSv/h of Nb94 the 0.1 wppm of
niobium still makes. What remains, 20 µSv/h, cannot be specified away.
Most of its Co60 is not from cobalt at all. The iron makes a third of it, by
capture on Fe58 to Fe59, which decays to Co59, which captures again; the
nickel impurity makes another third through Ni60(n,p), and the copper
impurity a quarter through Cu63(n,α). The 0.5 wppm of cobalt makes a tenth.
[Production routes](../usage.md#production-routes) follow each route as far
as it goes, two captures and a decay here, with nothing to set. The hafnium
isomers and Re186 come from the 1.1% tungsten and 0.12% tantalum that make
Eurofer what it is.

So after five full-power years at this flux, Eurofer cannot be handled by
hand after a century however pure it is made: its iron and its alloying
elements hold it at twice the limit. Purity still buys a great deal, from
330 to 20 µSv/h, and with it remote recycling much sooner. Hands-on recycling
needs a lower fluence, a longer wait, or another limit. The same sweep with
the cooling step changed, or with a lower flux, answers either.
