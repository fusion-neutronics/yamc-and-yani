# How thick a concrete shield does a D-T neutron generator need?

A compact D-T neutron generator makes 1e10 neutrons a second at 14.06 MeV. The
people who work beside it should get no more than 2.5 µSv an hour, the rate at
which 2,000 working hours a year add up to 5 mSv. How thick does a concrete
shield around it have to be, and how close does a hand estimate with a removal
cross section come to the answer?

**Uses:** dose coefficients on a cell [tally](../tallies.md), automatic
[weight windows](../weight_windows.md) for the thick shields, and unit
conversion of the [results](../results.md).

## Materials

Portland concrete and dry air from the
[PNNL collection](../materials.md#material-collections). ENDF/B-VIII.1 gives
the neutron and photon cross sections, because neutron captures in the
concrete make photons that add to the dose.

```python
import math

import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

concrete = yamc.materials.pnnl.material("Concrete, Portland", name="concrete")
air = yamc.materials.pnnl.material("Air (dry, near sea level)", name="air")
```

## Geometry, source and tallies

The generator sits at the centre of a concrete shell whose inner surface is
1 m away. The dose is scored in a shell of air 3 m from the source, 20 cm
thick. Source and shield are spherically symmetric, so the dose is the same all
round, and scoring it over the whole shell rather than in a person-sized cell
on one side catches every particle that gets there. The shell's volume is
exact, so the tally converts to a dose rate with no volume given.

Two dose [tallies](../tallies.md) use the ICRP-116 coefficients for a
front-on (antero-posterior) exposure: ``"neutron_photon"`` weights each
particle by its own coefficients into one result, whose error is that of the
total, and ``"neutron"`` gives the neutrons' share of it.

```python
def shielded_generator(thickness):
    """The generator inside `thickness` cm of concrete, and its dose tallies 3 m out."""
    cavity = yamc.Sphere(radius=100.0)
    shield = yamc.Sphere(radius=100.0 + thickness)
    near, far = yamc.Sphere(radius=290.0), yamc.Sphere(radius=310.0)
    room = yamc.Sphere(radius=400.0, boundary="vacuum")
    three_metres = yamc.Cell(region=near.above & far.below, material=air, name="3 m")
    geometry = yamc.Geometry(
        [
            yamc.Cell(region=cavity.below, material=air),
            yamc.Cell(region=cavity.above & shield.below, material=concrete),
            yamc.Cell(region=shield.above & near.below, material=air),
            three_metres,
            yamc.Cell(region=far.above & room.below, material=air),
        ]
    )
    total = yamc.Tally(
        scores=["flux"], cells=three_metres, dose_coefficients=("neutron_photon", "AP"), name="total"
    )
    neutron = yamc.Tally(scores=["flux"], cells=three_metres, dose_coefficients=("neutron", "AP"), name="neutron")
    model = yamc.Model(
        geometry=geometry,
        source=yamc.NeutronSource(),
        tallies=[total, neutron],
        transport_secondary_photons=True,
        verbose=[],
    )
    return model, total, neutron
```

## The sweep

Six thicknesses, from 25 cm to 1.5 m. Behind a metre of concrete an analog run
reaches the tally shell with very few particles, so every run first generates
[weight windows](../weight_windows.md) for the model. Given only a time
limit, the generator chooses the mesh, the particles (neutrons, and the photons
the dose tallies score) and the energy groups, and aims the windows at the
model's tallies. Each thickness gets a minute of window generation and a
minute of transport.

```python
thicknesses = [25.0, 50.0, 75.0, 100.0, 125.0, 150.0]
rates = {}
for thickness in thicknesses:
    model, total, neutron = shielded_generator(thickness)
    model.variance_reduction = model.generate_weight_windows(max_runtime=(1, "min"))
    results = model.simulate_transport(max_runtime=(1, "min")).with_source_strength(1e10)  # neutrons per second
    dose = results[total].to("uSv/h")
    rates[thickness] = (dose.mean[0], dose.standard_deviation[0], results[neutron].to("uSv/h").mean[0])

print("concrete   dose rate at 3 m      from neutrons")
for thickness, (mean, sd, neutrons) in rates.items():
    print(f"{thickness:6.0f} cm  {mean:9.4g} +/- {sd:.2g} uSv/h   {neutrons / mean:5.0%}")
```

```text
concrete   dose rate at 3 m      from neutrons
    25 cm       4965 +/- 1.2 uSv/h     97%
    50 cm      999.9 +/- 0.52 uSv/h     95%
    75 cm      176.2 +/- 0.15 uSv/h     90%
   100 cm      29.18 +/- 0.029 uSv/h     84%
   125 cm      4.722 +/- 0.0072 uSv/h     76%
   150 cm     0.7794 +/- 0.0015 uSv/h     66%
```

## A hand estimate

Behind a thick hydrogenous shield the fast neutron flux falls roughly as
``exp(-Σ_R x)``, with a removal cross section ``Σ_R`` of about 0.089 per cm,
the value usually quoted for ordinary concrete. With ``h`` the dose coefficient
at 14.06 MeV, the dose rate ``r`` from the source is then about
``S h exp(-Σ_R x) / (4 π r²)``, the uncollided dose with the shield's removal
taken out:

```python
energies, coefficients, _, _ = yamc.data.dose_coefficients("neutron", geometry="AP").as_energy_function()
h = np.exp(np.interp(np.log(14.06e6), np.log(energies), np.log(coefficients)))  # pSv cm2
removal = {
    x: 1e10 * h * math.exp(-0.089 * x) / (4 * math.pi * 300.0**2) * 3600 * 1e-6  # uSv/h
    for x in thicknesses
}

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
ax.errorbar(
    thicknesses,
    [rates[x][0] for x in thicknesses],
    yerr=[2 * rates[x][1] for x in thicknesses],
    marker="o",
    capsize=3,
    label="transport, neutrons and photons",
)
ax.plot(thicknesses, [rates[x][2] for x in thicknesses], "o:", label="transport, neutrons only")
ax.plot(thicknesses, list(removal.values()), "s--", label="removal cross section estimate")
ax.axhline(2.5, color="grey", lw=0.8, label="2.5 uSv/h")
ax.set_yscale("log")
ax.set_xlabel("concrete thickness [cm]")
ax.set_ylabel("dose rate 3 m from the source [uSv/h]")
ax.legend()
fig.savefig("generator_shield.png", dpi=100)

log_rate = np.log([rates[x][0] for x in thicknesses])
needed = np.interp(-np.log(2.5), -log_rate, thicknesses)
estimate_needed = math.log(removal[thicknesses[0]] / 2.5) / 0.089 + thicknesses[0]
print(f"transport: {needed:.0f} cm of concrete for 2.5 uSv/h")
print(f"removal estimate: {estimate_needed:.0f} cm")
behind = np.exp(np.interp(estimate_needed, thicknesses, log_rate))
print(f"transport behind {estimate_needed:.0f} cm: {behind:.0f} uSv/h, {behind / 2.5:.0f} times the target")
for x in thicknesses:
    print(f"{x:6.0f} cm  transport / estimate = {rates[x][0] / removal[x]:.1f}")
```

```text
transport: 134 cm of concrete for 2.5 uSv/h
removal estimate: 98 cm
transport behind 98 cm: 33 uSv/h, 13 times the target
    25 cm  transport / estimate = 2.9
    50 cm  transport / estimate = 5.4
    75 cm  transport / estimate = 8.9
   100 cm  transport / estimate = 13.6
   125 cm  transport / estimate = 20.3
   150 cm  transport / estimate = 31.1
```

![Dose rate 3 m from the generator against concrete thickness](generator_shield/generator_shield.png)

## What it shows

- From 75 cm on, each 25 cm of concrete cuts the dose about sixfold. The
  removal estimate cuts it ninefold, ``exp(0.089 * 25)``, so the two drift
  apart with thickness: the estimate is 2.9 times low behind 25 cm and 31
  times low behind 1.5 m. It treats any neutron that collides as gone. The
  transport also follows those that scattered and still got through, the
  build-up a thick shield has to allow for.
- Photons from neutron captures in the concrete make a growing share of the
  dose: 3% behind 25 cm, a third behind 1.5 m. A neutron-only calculation
  would understate the dose behind a thick shield by that much.
- With weight windows each thickness took two minutes, generation included,
  and the dose behind 1.5 m is known to 0.2%.

## Conclusion

The generator needs about 1.35 m of concrete for 2.5 µSv/h at 3 m. The removal
cross section estimate says 98 cm, and behind 98 cm the dose rate would be
13 times the target. A removal cross section is a quick first
estimate of a shield's thickness, not a design value.

The model is a bare shell in open space. A real room's walls and floor scatter
some of the dose back, and penetrations through the shield (cable ducts, a
door) let more through, so a design adds those to this result.
