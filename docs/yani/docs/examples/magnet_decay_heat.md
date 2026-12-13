# How much heat do the superconducting coils make after shutdown?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

The toroidal field coils of an ITER-like machine are low temperature
superconductor: Nb3Sn strands in a copper matrix, inside a stainless steel
jacket, held at about 4.5 K. The neutrons that get through the blanket and the
vacuum vessel activate the winding pack, and once the plasma stops its decay
heat still lands on the cryogenic system, where every watt costs many times
that in refrigerator power. This example activates a winding pack and its four
constituents, follows the decay heat from a minute to ten years after
shutdown, and finds which constituent and which nuclides make it.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum

Behind the blanket and the vessel most of the 14 MeV peak has gone, and the
flux is dominated by neutrons that have slowed down. A coarse histogram of that
shape is assumed here. For a real machine the spectrum comes from a transport
calculation of its geometry, which
[yamc](https://fusion-neutronics.github.io/yamc-and-yani/yamc/) does: its
[flux spectrum tally](https://fusion-neutronics.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra) gives one per cell, and its group values can be
passed straight in as the `probabilities` below. See
[Spectra](../usage.md#spectra).

```python
import yani

yani.neutron_cross_section_data = "tendl-2025"
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_branch_ratios = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"      # TENDL has no decay data
yani.transmutation_fission_yields = "endf-b8.1"  # nor fission yields

# Behind the blanket and vacuum vessel the 14 MeV peak is mostly gone, and the
# flux is dominated by slowed-down neutrons.
magnet_spectrum = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e2, 1e4, 1e5, 1e6, 5e6, 1.5e7],
        probabilities=[0.25, 0.15, 0.17, 0.13, 0.17, 0.11, 0.02],
    )
)
```

## The winding pack

The jacket, the copper, the Nb3Sn and the glass insulation are built as
materials of their own, from the bundled
[PNNL compendium](../usage.md#materials) where it has them, and mixed by
volume into one homogenised winding pack. The fractions are typical of a cable
in conduit conductor rather than any one design:

```python
pnnl = yani.materials.pnnl
jacket = pnnl.material("Steel, Stainless 316L", name="316L jacket")
copper = pnnl.material("Copper", name="copper")
nb3sn = yani.Material(composition={"Nb": 3, "Sn": 1}, density=8.9, name="Nb3Sn")
insulation = pnnl.material("Fiberglass, Type E", name="glass insulation")

# A homogenised winding pack, by volume. Helium and epoxy are left out: neither
# activates appreciably.
constituents = [jacket, copper, nb3sn, insulation]
winding_pack = yani.Material.mix_materials(
    constituents, [0.50, 0.25, 0.10, 0.15], fraction_type="volume", name="winding pack"
)
```

## Irradiate it

One full-power year at a total flux of 5e9 n/cm²/s. The winding pack and the
four constituents go through [one batch solve](../usage.md#several-materials-at-once),
which shares the spectrum collapse between them:

```python
# One full-power year at 5e9 n/cm2/s, then cooling from a minute to ten years.
cooling = yani.cooldown_steps((1, "min"), (10, "a"), 50)
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=5e9, duration=(1, "a"), source=magnet_spectrum)] + cooling
)
results = yani.transmute(
    materials=[winding_pack, *constituents], schedules=schedule
)

# Step 0 is the initial state and step 1 shutdown, so the cooling steps are 2
# onwards, in step_materials and cooling_times alike.
days = results.cooling_times(winding_pack.id, units="d")[2:]
states = results.step_materials(material_id=winding_pack.id)
pack = states[2:]
heat = [m.decay_heat(units="W/m3") for m in pack]

def at(day: float) -> float:
    """The winding pack's decay heat at the first step at or after `day`."""
    return heat[next(i for i, d in enumerate(days) if d >= day)]

print(f"at shutdown: {states[1].decay_heat(units='W/m3'):.3g} W/m3")
print(f"after a day: {at(1):.3g} W/m3, after a month: {at(30):.3g} W/m3, after a year: {at(365.25):.3g} W/m3")

for m in constituents:
    per_kg = results.step_materials(material_id=m.id)[1].decay_heat(units="W/kg")
    print(f"{m.name:>17}: {per_kg:.2g} W/kg at shutdown")
```

```text
at shutdown: 5.66 W/m3
after a day: 0.486 W/m3, after a month: 0.121 W/m3, after a year: 0.0185 W/m3
      316L jacket: 0.00061 W/kg at shutdown
           copper: 0.0013 W/kg at shutdown
            Nb3Sn: 0.00014 W/kg at shutdown
 glass insulation: 0.00025 W/kg at shutdown
```

Per kilogram the copper makes twice the heat of the steel at shutdown, and the
superconductor itself the least of the four. The winding pack's total falls
tenfold in the first day and by another factor of 25 over the rest of the year.

## Which nuclides make it

[`largest_contributors`](../usage.md#results) picks the nuclides with the
largest share of the decay heat at any time, so the short-lived ones that
dominate at shutdown and the long-lived ones that carry the tail are both
kept:

```python
import matplotlib.pyplot as plt

# The six nuclides with the largest share of the total at any time, so the
# long-lived ones that carry the tail are kept along with the short-lived ones.
series = yani.largest_contributors(pack, units="W/m3", count=6)

fig, ax = plt.subplots()
ax.plot(days, heat, color="black", linewidth=2, label="total")
for name, values in series.items():
    other = name == "other"
    ax.plot(days, values, label=name, color="black" if other else None, linestyle=":" if other else "-")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(heat[0] / 1e5, heat[0] * 3)
ax.set_xlabel("time after shutdown [days]")
ax.set_ylabel("winding pack decay heat [W/m³]")
ax.legend(fontsize="small", ncol=2)
fig.savefig("magnet_decay_heat.png", dpi=150)
```

![Decay heat of the winding pack, by nuclide, against time after shutdown](../images/magnet_decay_heat.png)

For the first hours it is Mn56 (2.6 hours) from the steel's manganese and Cu64
(12.7 hours) from the copper, with Cu66 (5 minutes) in the first minutes. After
a couple of days both have gone and Co58 (71 days), made by Ni58(n,p) in the
steel, carries the heat for months. Past a year it is Mn54 from the iron, Sb125
from the tin of the superconductor, and Co60, made here from the steel's nickel
by Ni60(n,p) and from the copper by Cu63(n,α).

The PNNL steel carries no cobalt. A real jacket steel does, up to 0.05% by mass
in ITER's 316LN, and capture on Co59 makes Co60 far faster than either route
above, so add the cobalt your specification allows before trusting the tail.
[`get_production_routes`](../usage.md#production-routes) says which route
made a product.
