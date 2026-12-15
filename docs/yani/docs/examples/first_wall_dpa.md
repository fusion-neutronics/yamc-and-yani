# How long until a Eurofer first wall reaches its dpa limit?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

Neutrons knock atoms out of their lattice sites, and the resulting
displacements per atom (dpa) is the measure of radiation damage that design
limits are written in. A blanket's first wall is replaced when it reaches its
limit, which makes the dpa rate one of the numbers that sets a fusion plant's
availability. This example works out the dpa of a Eurofer97 first wall year by
year, finds when it reaches a limit, and sets it beside the helium it makes.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum and the steel

The same first-wall spectrum and Eurofer97 as the
[gas production example](first_wall_gas_production.md). For a real machine
the spectrum comes from a transport calculation, which
[yamc](https://fusion-neutronics.github.io/yamc-and-yani/yamc/) does with its
[flux spectrum tally](https://fusion-neutronics.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra).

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

## Irradiate with displacement damage

`displacement_damage=True` adds the NRT dpa to the solve
([Displacement damage](../usage.md#displacement-damage)). Each element needs a
displacement threshold energy. yani has them for most metals, from ASTM E521
and the OECD-NEA, but not for the light elements and metalloids the steel holds
as traces (boron, nitrogen, oxygen, silicon, phosphorus and sulphur), and it
does not guess them. Without them the iron dpa is still reported, but the
material total, which weights every element, is refused, so they are given
here. Together they are well under 0.1% of the steel, so a value anywhere from
10 to 100 eV moves the total by about half a percent.

```python
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=5e14, duration=(1, "a"), source=first_wall)] * 5
)
results = eurofer.transmute(
    schedule=schedule,
    displacement_damage=True,
    displacement_energies={el: 25.0 for el in ["B", "N", "O", "Si", "P", "S"]},   # eV
)
dpa = results.get_dpa(material_id=eurofer.id)
iron = results.get_dpa(material_id=eurofer.id, element="Fe")
gas = results.get_gas_production(material_id=eurofer.id)
assert dpa is not None and iron is not None and gas is not None

years = [t / (365.25 * 86400) for t in results.times]
for i in range(1, len(years)):
    print(f"after {years[i]:.0f} years: {dpa[i]:5.1f} dpa (iron {iron[i]:5.1f}), "
          f"{gas['He'][i] / dpa[i]:.1f} appm He per dpa")

# The dpa grows linearly, so the time to a limit is a division.
limit = 20.0
print(f"{limit:.0f} dpa after {limit / (dpa[-1] / years[-1]):.2f} full-power years")
```

```text
after 1 years:  17.6 dpa (iron  17.5), 15.5 appm He per dpa
after 2 years:  35.2 dpa (iron  35.1), 15.4 appm He per dpa
after 3 years:  52.8 dpa (iron  52.7), 15.3 appm He per dpa
after 4 years:  70.4 dpa (iron  70.2), 15.3 appm He per dpa
after 5 years:  88.0 dpa (iron  87.8), 15.3 appm He per dpa
20 dpa after 1.14 full-power years
```

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(years, dpa, marker="o", color="black", label="Eurofer97")
ax.axhline(limit, color="red", linestyle="--", label=f"{limit:.0f} dpa limit")
ax.set_xlabel("full-power years")
ax.set_ylabel("displacement damage [dpa]")
ax.legend()
fig.savefig("first_wall_dpa.png", dpi=150)
```

![Displacement damage of a Eurofer first wall against full-power years](../images/first_wall_dpa.png)

At 5e14 n/cm²/s the wall takes about 18 dpa a year, so a 20 dpa limit, the
figure used for a first set of blankets, is reached after a little over a
full-power year. The steel is nearly all iron, and the material total sits
within a few tenths of a percent of the iron's own dpa.
`get_displacement_damage_info` lists the threshold energy used for each
element and where it came from.

The ratio of about 15 appm of helium per dpa is the signature of a fusion
spectrum: the 14 MeV neutrons are above the (n,α) thresholds of iron, where a
fission spectrum has few neutrons, and a fission reactor gives steel well
under 1 appm per dpa. That is why a fission irradiation can reach a fusion
dpa without testing what the helium does, and why the dpa limit alone does not
settle a first wall's life.
