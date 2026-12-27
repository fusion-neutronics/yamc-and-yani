# How much does self-shielding change a tungsten divertor's activation?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

Tungsten has some of the strongest capture resonances of any element. In a
thick piece, the neutrons at a resonance energy are absorbed in the first
fraction of a millimetre, so the metal deeper in sees a flux with holes at
exactly the energies that make W187 and Re186m. A spectrum calculation that
treats the tungsten as dilute, with the flux unchanged by the metal, makes too
much of both. This example activates a divertor monoblock with and without the
correction and shows what it changes.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum and the monoblock

The divertor sits further from the plasma than the first wall and sees more
scattered neutrons. A coarse histogram of that shape is assumed here. For a
real machine it comes from a transport calculation, which
[yamc](https://fusion-energy.github.io/yamc-and-yani/yamc/) does with its
[flux spectrum tally](https://fusion-energy.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra).
A transport calculation with the monoblocks in its geometry already has their
flux dips in its spectrum, if its energy groups are fine enough to resolve
them, and must not be corrected again. The correction is for a spectrum
calculated without the tungsten in it, or tallied on coarse groups.

A monoblock is close to a 2.3 cm cube. Its `volume` is what
[`CubeLump`](../usage.md#self-shielding) reads its side from:

```python
import yani

yani.neutron_cross_section_data = "tendl-2025"
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_branch_ratios = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"      # TENDL has no decay data
yani.transmutation_fission_yields = "endf-b8.1"  # nor fission yields

divertor = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e2, 1e4, 1e5, 1e6, 5e6, 1.3e7, 1.5e7],
        probabilities=[0.04, 0.08, 0.10, 0.09, 0.15, 0.20, 0.08, 0.26],
    )
)

def monoblock() -> yani.Material:
    return yani.Material(composition={"W": 1.0}, density=19.3, volume=2.3**3)

# Two full-power years at 3e14 n/cm2/s, then cooling from an hour to 100 years.
cooling = yani.cooldown_steps((1, "h"), (100, "a"), 40)
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=3e14, duration=(2, "a"), source=divertor)] + cooling
)
```

## Activate it twice

Once as dilute, and once with `self_shielding_shape=yani.shapes.CubeLump()`,
which corrects each resonance absorber's group cross sections for the cube's
mean chord:

```python
dilute, shielded = monoblock(), monoblock()
dilute_results = dilute.transmute(schedule=schedule)
shielded_results = shielded.transmute(
    schedule=schedule, self_shielding_shape=yani.shapes.CubeLump()
)

info = shielded_results.get_self_shielding_info(shielded.id)
assert info is not None
print(f"{info['method']} correction, chord {info['chord_cm']:.2f} cm, "
      f"strongest factor {info['strongest_factor']:.3f}")

for nuclide in ["W185", "W187", "Re186_m1", "Re188"]:
    a = dilute_results.get_nuclide_density(dilute.id, nuclide, 1)
    b = shielded_results.get_nuclide_density(shielded.id, nuclide, 1)
    assert a is not None and b is not None
    print(f"{nuclide:>8}: {b / a:.2f} of the dilute inventory at shutdown")
```

```text
slowing-down correction, chord 1.53 cm, strongest factor 0.038
    W185: 0.97 of the dilute inventory at shutdown
    W187: 0.14 of the dilute inventory at shutdown
Re186_m1: 0.14 of the dilute inventory at shutdown
  Re188: 0.14 of the dilute inventory at shutdown
```

The products of capture on W186 (W187, and Re188 from a second capture on
W187) and on Re185 (Re186m) are cut by a factor of seven: those captures are
almost all in the large resonances, which the cube shields. W185 comes from
W184 capture and W186(n,2n), much of it in the fast range where nothing is
shielded, and hardly changes.

## The contact dose

```python
import matplotlib.pyplot as plt

# Step 0 is the initial block and step 1 shutdown, so the cooling steps are 2
# onwards, in step_materials and cooling_times alike.
years = shielded_results.cooling_times(shielded.id, units="a")[2:]
dose = {}
for label, results, block in [("dilute", dilute_results, dilute),
                              ("self-shielded", shielded_results, shielded)]:
    cooled = results.step_materials(material_id=block.id)[2:]
    dose[label] = [m.contact_dose(units="Sv/h") for m in cooled]

for i in [0, 10, 20, 30, 39]:  # an hour, half a day, two months, 4 and 100 years
    print(f"{years[i]:9.3g} years: dilute {dose['dilute'][i]:.3g} Sv/h, "
          f"shielded {dose['self-shielded'][i]:.3g} Sv/h, "
          f"ratio {dose['self-shielded'][i] / dose['dilute'][i]:.2f}")

fig, ax = plt.subplots()
for label, values in dose.items():
    ax.plot(years, values, label=label)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("time after shutdown [years]")
ax.set_ylabel("contact dose rate [Sv/h]")
ax.legend()
fig.savefig("divertor_self_shielding.png", dpi=150)
```

```text
 0.000114 years: dilute 9.55e+04 Sv/h, shielded 1.44e+04 Sv/h, ratio 0.15
  0.00381 years: dilute 3.84e+04 Sv/h, shielded 6.65e+03 Sv/h, ratio 0.17
    0.127 years: dilute 1.28e+03 Sv/h, shielded 1.23e+03 Sv/h, ratio 0.96
     4.25 years: dilute 0.221 Sv/h, shielded 0.212 Sv/h, ratio 0.96
      100 years: dilute 8.83e-06 Sv/h, shielded 4.75e-06 Sv/h, ratio 0.54
```

![Contact dose of a tungsten monoblock with and without self-shielding](../images/divertor_self_shielding.png)

The correction matters at the two ends and hardly at all in between. For the
first days the dose is W187's, and the shielded monoblock reads a seventh of
the dilute one: what a remote-handling design is sized for is overstated
sevenfold if the shielding is left out. From a month to a few years the dose is
Ta182 and Re184, made by fast reactions on W182 and W184, and the two runs
agree within 4%. After a century the dilute run's dose is 40% Re186 and 12%
Re186m, the pair fed by capture on Re185, and the shielded run's is mostly
Hf178m2, with the Re186 pair cut by the same factor of seven. The dose falls
from 8.8 to 4.8 µSv/h, from just under a 10 µSv/h hands-on limit to half of
it: how much margin this tungsten has after a century depends on getting its
resonances right.

`get_self_shielding_info` on the dilute run is worth reading even when no
correction is wanted: its `would_shield` names the nuclides whose own
resonances are strong enough to matter, which here are W182, W183 and W186,
with W180 and W184 barely affected. A dilute run that lists them is one whose
answer may be high.
