# Dose

Dose is what shielding is designed against: the effective dose to a person
from the neutrons and photons that get through. yamc folds the ICRP-116
effective dose coefficients into a flux tally, so a tally scores dose directly.

```python
import math

import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

concrete = yamc.materials.pnnl["Concrete, Portland"]
air = yamc.materials.pnnl["Air (dry, near sea level)"]
```

## Dose on a cell, neutrons and photons together

A 14.06 MeV point source inside a 50 cm concrete shell, and the dose 3 m from
the source outside it. Source and shield are spherically symmetric, so the
dose is the same everywhere at that distance, and scoring it in a shell of air
around the whole shield, 2.7 to 3.3 m out, catches every particle that gets
there; a person-sized cell on one side would see a few hundred times fewer.
``("neutron_photon", "AP")`` weights each particle by its own coefficients, for
a front-on (antero-posterior) exposure, into one result, so the error is that
of the total:

```python
inner, outer = yamc.Sphere(radius=100.0), yamc.Sphere(radius=150.0)
near, far = yamc.Sphere(radius=270.0), yamc.Sphere(radius=330.0)
room = yamc.Sphere(radius=400.0, boundary="vacuum")
three_metres = yamc.Cell(
    region=near.above & far.below, material=air, volume=4 / 3 * math.pi * (330.0**3 - 270.0**3)
)
geometry = yamc.Geometry(
    [
        yamc.Cell(region=inner.below, material=air),
        yamc.Cell(region=inner.above & outer.below, material=concrete),
        yamc.Cell(region=outer.above & near.below, material=air),
        three_metres,
        yamc.Cell(region=far.above & room.below, material=air),
    ]
)
dose = yamc.Tally(scores=["flux"], cells=three_metres, dose_coefficients=("neutron_photon", "AP"))
neutron_dose = yamc.Tally(scores=["flux"], cells=three_metres, dose_coefficients=("neutron", "AP"))
model = yamc.Model(
    geometry=geometry, source=yamc.NeutronSource(), tallies=[dose, neutron_dose], transport_secondary_photons=True
)
results = model.simulate_transport().with_source_strength(1e10)  # neutrons per second

total = results[dose].to("uSv/h")
neutrons = results[neutron_dose].to("uSv/h")
print(f"{total.mean[0]:.1f} +/- {total.standard_deviation[0]:.1f} uSv/h, {neutrons.mean[0] / total.mean[0]:.0%} of it from neutrons")
```

```text
903.8 +/- 57.0 uSv/h, 95% of it from neutrons
```

The source is a small D-T neutron generator, 1e10 neutrons per second. The
dose is per unit volume of the cell it is scored in, which is why the cell
needs its ``volume``.

## Dose for a shot of an ICF device

An inertial fusion device makes its neutrons in one shot, here 1e18 of them,
about 3 MJ of D-T fusion. The target chamber is an aluminium sphere 5 m in
radius, inside a 20 m wide hall with concrete walls 2 m thick. Beyond 2 m of
concrete an analog run reaches almost nothing, so the run uses weight windows,
for neutrons and for the photons they make (see
[Variance reduction](variance_reduction.md)). Generating photon windows can run
long, so each generation pass is capped at 30 minutes:

```python
aluminium = yamc.materials.pnnl["Aluminum"]
chamber_inside, chamber_outside = yamc.Sphere(radius=500.0), yamc.Sphere(radius=510.0)
hall, wall = yamc.Sphere(radius=1000.0), yamc.Sphere(radius=1200.0)
site = yamc.Sphere(radius=1400.0, boundary="vacuum")
icf = yamc.Geometry(
    [
        yamc.Cell(region=chamber_inside.below),
        yamc.Cell(region=chamber_inside.above & chamber_outside.below, material=aluminium),
        yamc.Cell(region=chamber_outside.above & hall.below, material=air),
        yamc.Cell(region=hall.above & wall.below, material=concrete),
        yamc.Cell(region=wall.above & site.below, material=air),
    ]
)
mesh = yamc.RegularRectangularMesh.from_domain(icf, shape=[56, 56, 56])
dose_map = yamc.Tally(scores=["flux"], mesh=mesh, dose_coefficients=("neutron_photon", "AP"))
icf_model = yamc.Model(geometry=icf, source=yamc.NeutronSource(), tallies=[dose_map], transport_secondary_photons=True)
neutron_windows, photon_windows = icf_model.generate_weight_windows(
    yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle=["neutron", "photon"]), max_runtime=(30, "min")
)
icf_model.variance_reduction = [neutron_windows, photon_windows]
results = icf_model.simulate_transport(max_runtime=(15, "min"))

per_shot = results.with_source_strength(1e18, per="pulse")[dose_map].to("mSv/pulse")
dose_slice = np.array(per_shot.to_numpy("mean"))[0, 28, :, :]
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
image = ax.imshow(np.ma.masked_equal(dose_slice, 0), extent=(-1400, 1400, -1400, 1400), origin="lower", norm="log")
ax.set_xlabel("x [cm]")
ax.set_ylabel("y [cm]")
fig.colorbar(image, label="dose per shot [mSv]")
fig.savefig("icf_dose_per_shot.png", dpi=100)
```

![Neutron and photon dose per shot around an ICF device](dose/icf_dose_per_shot.png)

Inside the hall the dose falls with distance from the target; the 2 m
concrete wall takes it down by about seven orders of magnitude. The windows
make the dose outside the wall scoreable at all, with 26 thousand histories
in 15 minutes.

## Dose rate in a bioshield

The same tally for a steady source gives a dose rate. A magnetic confinement
device at 1.8e20 neutrons per second (500 MW of D-T fusion) in the same hall,
from the same run, in Sv per second:

```python
per_second = results.with_source_strength(1.8e20)[dose_map].to("Sv/s")
centres = np.linspace(-1375, 1375, 56)
radius = np.hypot(*np.meshgrid(centres, centres))
rate = np.array(per_second.to_numpy("mean"))[0, 28, :, :]
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
ax.semilogy(radius[rate > 0], rate[rate > 0], ".", ms=2)
for edge in (510, 1000, 1200):
    ax.axvline(edge, color="grey", lw=0.8)
ax.set_xlabel("distance from the source [cm]")
ax.set_ylabel("dose rate [Sv/s]")
fig.savefig("bioshield_dose_rate.png", dpi=100)
```

![Dose rate against distance from a 500 MW source](dose/bioshield_dose_rate.png)

## Silicon dose in a cell

Electronics care about the dose absorbed in silicon, not in a person. A tally
with ``response=`` scores a material that is not in the geometry, as if a
small detector of it sat there. The neutron heating of silicon in the ICF
hall, in a box of air where a control rack might stand, per shot:

```python
silicon = yamc.Material(composition={"Si": 1.0}, density=2.33)
rack_region = (
    yamc.Plane(axis="x", offset=700.0).above & yamc.Plane(axis="x", offset=760.0).below
    & yamc.Plane(axis="y", offset=-30.0).above & yamc.Plane(axis="y", offset=30.0).below
    & yamc.Plane(axis="z", offset=-100.0).above & yamc.Plane(axis="z", offset=100.0).below
)
rack = yamc.Cell(region=rack_region, material=air, volume=60.0 * 60.0 * 200.0)
hall_air = chamber_outside.above & hall.below & ~rack_region
icf_with_rack = yamc.Geometry(
    [
        yamc.Cell(region=chamber_inside.below),
        yamc.Cell(region=chamber_inside.above & chamber_outside.below, material=aluminium),
        yamc.Cell(region=hall_air, material=air),
        rack,
        yamc.Cell(region=hall.above & wall.below, material=concrete),
        yamc.Cell(region=wall.above & site.below, material=air),
    ]
)
silicon_rack = yamc.Tally(scores=["heating"], cells=rack, response=silicon, particle="neutron")
results = yamc.Model(
    geometry=icf_with_rack, source=yamc.NeutronSource(), tallies=[silicon_rack]
).simulate_transport(total_particles=1_000_000)
energy = results.with_source_strength(1e18, per="pulse")[silicon_rack].to("J/cm3/pulse").mean[0]
print(f"rack: {energy / 2.33e-3:.1f} Gy per shot")  # 2.33e-3 kg of silicon per cm3
```

```text
rack: 1.1 Gy per shot
```

The energy per cm3 is turned into Gy by hand, with silicon's density: a
per-mass unit such as ``to("Gy/pulse")`` takes its mass from the cell's own
material, the air of the rack, not from the ``response`` material.

## An analytical check

A hand calculation checks the transport. Behind a thick hydrogenous shield
the fast neutron flux falls roughly as ``exp(-Σ_R x)``, with a removal cross
section ``Σ_R`` of about 0.089 per cm for ordinary concrete, so the
uncollided dose from a point source, ``S h exp(-Σ_R x) / (4 π r²)``, with ``h``
the dose coefficient at 14.06 MeV, estimates the dose behind ``x`` cm of
concrete. Against the transport for three thicknesses:

```python
energies, coefficients, _, _ = yamc.data.dose_coefficients("neutron", geometry="AP").as_energy_function()
h = np.exp(np.interp(np.log(14.06e6), np.log(energies), np.log(coefficients)))  # pSv cm2
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
thicknesses = [25.0, 50.0, 75.0]
transport, removal = [], []
for x in thicknesses:
    inside, outside = yamc.Sphere(radius=100.0), yamc.Sphere(radius=100.0 + x)
    shell = yamc.Sphere(radius=110.0 + x, boundary="vacuum")
    volume = 4 / 3 * math.pi * ((110.0 + x) ** 3 - (100.0 + x) ** 3)
    detector = yamc.Cell(region=outside.above & shell.below)
    shield_geometry = yamc.Geometry(
        [yamc.Cell(region=inside.below), yamc.Cell(region=inside.above & outside.below, material=concrete), detector]
    )
    tally = yamc.Tally(scores=["flux"], cells=detector, dose_coefficients=("neutron", "AP"))
    run = yamc.Model(geometry=shield_geometry, source=yamc.NeutronSource(), tallies=[tally]).simulate_transport()
    transport.append(run[tally].mean[0] / volume)  # pSv per source neutron
    r = 105.0 + x
    removal.append(h * math.exp(-0.089 * x) / (4 * math.pi * r**2))
ax.semilogy(thicknesses, transport, "o-", label="transport")
ax.semilogy(thicknesses, removal, "s--", label="removal cross section")
ax.set_xlabel("concrete thickness [cm]")
ax.set_ylabel("neutron dose [pSv per source neutron]")
ax.legend()
fig.savefig("removal_check.png", dpi=100)
```

![Transport against the removal cross section estimate](dose/removal_check.png)

The transport sits three to ten times above the estimate, and the gap grows
with thickness. The removal estimate keeps only the neutrons that have not yet
scattered, at the source's 14.06 MeV, while the transport also counts those
that scattered and still got through, the buildup that a thick shield's
design has to allow for. The transport falls more slowly, by a factor of
seven or eight per 25 cm against twelve to fourteen for the estimate, which is
why ``Σ_R`` is a tool for a first sizing and not for a design.
