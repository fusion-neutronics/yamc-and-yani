# Does pulsed operation change the decay heat?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

A tokamak like DEMO does not run continuously: it burns for a couple of hours,
then dwells for some minutes while its central solenoid recharges. Activation
calculations often replace that with a continuous irradiation at the average
flux, which delivers the same fluence in one step. This example runs a month of
DEMO-like pulses against that average and compares the decay heat after
shutdown, to show when the shortcut holds and when it does not.

## Installing

```bash
pip install yani matplotlib
```

## The spectrum, the steel and the two schedules

The first-wall spectrum is that of the
[gas production example](first_wall_gas_production.md), and the steel is
Eurofer97 by mass with assumed impurities. For a real machine
the spectrum comes from a transport calculation, which
[yamc](https://fusion-energy.github.io/yamc-and-yani/yamc/) does with its
[flux spectrum tally](https://fusion-energy.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra).

The pulsed [schedule](../usage.md#schedules) is 2 hour burns at 5e14 n/cm²/s
separated by 10 minute dwells, for 30 days. The continuous one runs over the
same span at the flux that gives the same fluence:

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

def eurofer(name: str) -> yani.Material:
    return yani.Material(
        composition={
            "Fe": 0.8882, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002,
            "Ta": 0.0012, "C": 0.0011, "N": 0.0003, "Si": 0.0005, "Ni": 0.00005,
            "Mo": 0.00005, "Cu": 0.00005, "Co": 0.00005, "Nb": 0.00001,
        },
        fraction_type="mass",
        density=7.75,
        name=name,
    )

flux, burn, dwell = 5e14, (2, "h"), (10, "min")
pulses = 332                                  # 30 days of 2 h 10 min cycles
pulse = yani.Pulse(rate=flux, duration=burn, source=first_wall)
steps = yani.pulse_train(pulse, dwell, pulses)  # ends on the last burn
train = yani.PulseSchedule(steps)
average = yani.Pulse(rate=train.fluence / train.duration, duration=train.duration, source=first_wall)

cooling = yani.cooldown_steps((1, "s"), (1, "a"), 50)
pulsed, continuous = eurofer("pulsed"), eurofer("continuous")
results = yani.transmute(
    materials=[pulsed, continuous],
    schedules=[
        yani.PulseSchedule(steps=steps + cooling),
        yani.PulseSchedule(steps=[average] + cooling),
    ],
)
print(f"{len(steps)} steps against 1, average flux {average.rate:.3g} n/cm2/s")
```

```text
663 steps against 1, average flux 4.62e+14 n/cm2/s
```

The two schedules have different numbers of steps. The batch
[`yani.transmute`](../usage.md#several-materials-at-once) solves each on its
own timeline into one result, and `get_material_times(material_id)` gives each
material's times.

## Compare the decay heat

```python
import matplotlib.pyplot as plt

def cooled(material: yani.Material) -> list[yani.Material]:
    return results.step_materials(material_id=material.id)[-len(cooling):]

seconds = results.cooling_times(continuous.id, units="s")[2:]
heat = {
    "pulsed": [m.decay_heat(units="W/kg") for m in cooled(pulsed)],
    "continuous": [m.decay_heat(units="W/kg") for m in cooled(continuous)],
}
ratio = [p / c for p, c in zip(heat["pulsed"], heat["continuous"])]
for i in [0, 21, 27, 30, 33, 49]:
    print(f"{seconds[i]:10.3g} s: pulsed {heat['pulsed'][i]:.4g} W/kg, "
          f"continuous {heat['continuous'][i]:.4g} W/kg, {ratio[i] - 1:+.2%}")

fig, ax = plt.subplots()
ax.plot(seconds, [100 * (r - 1) for r in ratio], color="black")
ax.set_xscale("log")
ax.set_xlabel("time after shutdown [s]")
ax.set_ylabel("pulsed above continuous [%]")
fig.savefig("pulsed_irradiation.png", dpi=150)
```

```text
         1 s: pulsed 83.92 W/kg, continuous 81.81 W/kg, +2.58%
  1.64e+03 s: pulsed 66.82 W/kg, continuous 65.56 W/kg, +1.93%
  1.36e+04 s: pulsed 29.41 W/kg, continuous 28.89 W/kg, +1.80%
   3.9e+04 s: pulsed 6.96 W/kg, continuous 6.879 W/kg, +1.18%
  1.12e+05 s: pulsed 2.198 W/kg, continuous 2.195 W/kg, +0.13%
  3.16e+07 s: pulsed 0.2521 W/kg, continuous 0.2521 W/kg, +0.00%
```

![Decay heat of pulsed against continuous irradiation](../images/pulsed_irradiation.png)

The average is good to 3% at shutdown and exact after a couple of days. How
far it is off for each nuclide depends on its half-life against the 2 h 10 min
cycle. A nuclide much shorter-lived than a burn, such as V52 (3.7 minutes),
is at saturation with the flux of the last burn, which is the full 5e14, while
the continuous run saturates it at the 8% lower average: the pulsed run has
8.3% more, the ratio of cycle to burn. A nuclide much longer-lived than a
cycle only sees the fluence, which is the same. Mn56, which makes most of the
heat in the first hours, has a 2.6 hour half-life, close to one cycle, and
comes out between the two at about 2%.

So for decay heat from hours after shutdown, waste and long-term dose, the
average is all a calculation needs, and it is one step rather than 663. For
the first hours, which set the cooling a component needs when it comes out
of the machine, the pulses are worth keeping, or at least the last few at
full flux after an average for the rest.
