# How much helium does a Eurofer first wall make?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

Fast neutrons knock protons and alpha particles out of steel through (n,p) and
(n,α) reactions. The hydrogen mostly diffuses out, but the helium stays in the
lattice, collects at grain boundaries and embrittles the steel. It is one of
the effects that limit how long a first wall can stay in service. This example
follows the hydrogen and helium made in a Eurofer97 first wall over five
full-power years.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum and the steel

The first-wall spectrum is the one assumed in
[the contact dose example](first_wall_contact_dose.md): a coarse histogram of a
14 MeV peak above a scattered tail. For a real machine it comes from a
transport calculation, which
[yamc](https://fusion-neutronics.github.io/yamc-and-yani/yamc/) does with its
[flux spectrum tally](https://fusion-neutronics.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra).
Eurofer97 comes from [`yani.materials.fusion`](../usage.md#materials), by mass with iron the balance and the
impurities at their specified maxima.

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

eurofer = yani.materials.fusion["Eurofer97-with-impurities"]
```

## Irradiate and read the gas

Five full-power years at 5e14 n/cm²/s, given as five one-year steps so the gas
is reported at the end of each year.
[`get_gas_production`](../usage.md#inventory-and-gas-production-diagnostics)
gives each gas in appm, atoms per million of the steel's starting atoms:

```python
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=5e14, duration=(1, "a"), source=first_wall)] * 5
)
results = eurofer.transmute(schedule=schedule)
gas = results.get_gas_production(material_id=eurofer.id)
assert gas is not None

years = [t / (365.25 * 86400) for t in results.times]
for year, he, h in zip(years[1:], gas["He"][1:], gas["H"][1:]):
    print(f"after {year:.0f} years: He {he:5.0f} appm, H {h:5.0f} appm")
print({name: round(values[-1], 1) for name, values in gas.items()})
```

```text
after 1 years: He   272 appm, H  1133 appm
after 2 years: He   542 appm, H  2266 appm
after 3 years: He   810 appm, H  3398 appm
after 4 years: He  1076 appm, H  4530 appm
after 5 years: He  1342 appm, H  5660 appm
{'H': 5660.1, 'H1': 5548.7, 'H2': 109.9, 'H3': 1.5, 'He': 1341.9, 'He3': 0.2, 'He4': 1341.6}
```

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
for name in ["He", "H"]:
    ax.plot(years, gas[name], marker="o", label=name)
ax.set_xlabel("full-power years")
ax.set_ylabel("gas produced [appm]")
ax.legend()
fig.savefig("first_wall_gas_production.png", dpi=150)
```

![Hydrogen and helium made in a Eurofer first wall against full-power years](../images/first_wall_gas_production.png)

The steel makes about 270 appm of helium and 1,100 appm of hydrogen a year at
this flux, almost all of it He4 and H1 from (n,α) and (n,p) on iron. Both grow
linearly because the iron hardly burns up. The helium is what matters: a few
hundred appm is where Eurofer's fracture toughness is expected to suffer at
first-wall temperatures, so under this flux it arrives within the first
full-power year. The material's own small hydrogen content is not counted,
because `produced=True` (the default) subtracts what the steel started with.

The ratio of helium to displacement damage is what tells a fusion irradiation
apart from a fission one, where it is far smaller. The
[first-wall dpa example](first_wall_dpa.md) works it out for this wall.
