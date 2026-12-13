# How much dose does one shot of an ICF device give, in its hall and outside it?

An inertial fusion device makes its neutrons in one shot, here 1e18 of them,
about 3 MJ of D-T fusion. The target chamber is an aluminium sphere 5 m in
radius inside a hall 20 m across, with concrete walls 2 m thick. How much dose
does a shot give in the hall, where the electronics sit, and outside the wall,
where people may be, and how many shots a year can the device make before the
dose outside the wall reaches 1 mSv?

**Uses:** dose coefficients on a mesh and a cell [tally](../tallies.md),
``response=`` for the dose in silicon, results per pulse
([Results](../results.md)), and automatic
[weight windows](../weight_windows.md) for neutrons and photons together.

## Materials

Aluminium, Portland concrete and dry air from the
[PNNL collection](../materials.md#material-collections), and silicon for the
electronics. ENDF/B-VIII.1 gives the neutron and photon cross sections:
behind 2 m of concrete the photons that neutron captures make are a large
part of the dose.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

aluminium = yamc.materials.pnnl.material("Aluminum", name="aluminium")
concrete = yamc.materials.pnnl.material("Concrete, Portland", name="concrete")
air = yamc.materials.pnnl.material("Air (dry, near sea level)", name="air")
silicon = yamc.Material(composition={"Si": 1.0}, density=2.33, name="silicon")
```

## Geometry, source and tallies

Concentric spheres make the chamber, the hall, the wall and the air outside
it, out to 14 m. An air shell 50 cm thick just outside the wall is where a
person outside would stand. A control rack, a box 60 cm by 60 cm by 2 m, stands
in the hall 7 m from the target. The source is the default ``NeutronSource``,
a 14.06 MeV isotropic point at the centre.

Three tallies use the ICRP-116 coefficients for a front-on exposure, with
``"neutron_photon"`` weighting each particle by its own coefficients: a mesh
of the dose everywhere, the dose in the shell outside the wall, and in the
rack the heating of silicon by neutrons and photons, scored with
``response=`` as if a small piece of silicon sat there, whatever the rack's own
material.

```python
chamber_inside, chamber_outside = yamc.Sphere(radius=500.0), yamc.Sphere(radius=510.0)
hall, wall = yamc.Sphere(radius=1000.0), yamc.Sphere(radius=1200.0)
outside = yamc.Sphere(radius=1250.0)
site = yamc.Sphere(radius=1400.0, boundary="vacuum")
rack_region = (
    yamc.Plane(axis="x", offset=700.0).above & yamc.Plane(axis="x", offset=760.0).below
    & yamc.Plane(axis="y", offset=-30.0).above & yamc.Plane(axis="y", offset=30.0).below
    & yamc.Plane(axis="z", offset=-100.0).above & yamc.Plane(axis="z", offset=100.0).below
)
rack = yamc.Cell(region=rack_region, material=air, name="rack")
beyond_wall = yamc.Cell(region=wall.above & outside.below, material=air, name="outside the wall")
geometry = yamc.Geometry(
    [
        yamc.Cell(region=chamber_inside.below, name="chamber"),
        yamc.Cell(region=chamber_inside.above & chamber_outside.below, material=aluminium),
        yamc.Cell(region=chamber_outside.above & hall.below & ~rack_region, material=air, name="hall"),
        rack,
        yamc.Cell(region=hall.above & wall.below, material=concrete, name="wall"),
        beyond_wall,
        yamc.Cell(region=outside.above & site.below, material=air),
    ]
)

mesh = yamc.RegularRectangularMesh.from_domain(geometry, shape=[56, 56, 56])
dose_map = yamc.Tally(scores=["flux"], mesh=mesh, dose_coefficients=("neutron_photon", "AP"), name="map")
dose_outside = yamc.Tally(
    scores=["flux"], cells=beyond_wall, dose_coefficients=("neutron_photon", "AP"), name="outside"
)
silicon_rack = yamc.Tally(scores=["heating"], cells=rack, response=silicon, name="silicon")
model = yamc.Model(
    geometry=geometry,
    source=yamc.NeutronSource(),
    tallies=[dose_map, dose_outside, silicon_rack],
    transport_secondary_photons=True,
    verbose=[],
)
```

## Weight windows and the run

Of the neutrons that leave the chamber, very few get through 2 m of concrete:
an analog run would score almost nothing outside the wall. So the run uses
[weight windows](../weight_windows.md). With no arguments the generator
chooses the window mesh and the energy groups, makes windows for the neutrons
and for the photons the dose tallies score, and aims them at all three
tallies at once. Generation and the run are each capped at 20 minutes:

```python
model.variance_reduction = model.generate_weight_windows(max_runtime=(20, "min"))
results = model.simulate_transport(max_runtime=(20, "min"))
per_shot = results.with_source_strength(1e18, per="pulse")
print(f"{results[dose_outside].n_histories:,} histories")
```

```text
1,240,527,991 histories
```

## The dose in the hall and through the wall

A slice through the centre of the dose map, and every voxel's dose against its
distance from the target:

```python
dose = np.array(per_shot[dose_map].to("mSv/pulse").to_numpy("mean"))[0]  # indexed [z, y, x]
centres = np.linspace(-1400 + 25, 1400 - 25, 56)
z, y, x = np.meshgrid(centres, centres, centres, indexing="ij")
radius = np.sqrt(x**2 + y**2 + z**2)

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
image = left.imshow(
    np.ma.masked_equal(dose[28], 0), extent=(-1400, 1400, -1400, 1400), origin="lower", norm="log"
)
left.set_xlabel("x [cm]")
left.set_ylabel("y [cm]")
fig.colorbar(image, ax=left, label="dose per shot [mSv]")
scored = dose > 0
right.semilogy(radius[scored], dose[scored], ".", ms=1, alpha=0.3)
for edge in (510, 1000, 1200):
    right.axvline(edge, color="grey", lw=0.8)
right.set_xlabel("distance from the target [cm]")
right.set_ylabel("dose per shot [mSv]")
fig.savefig("icf_dose_per_shot.png", dpi=100)
```

![Dose per shot around the ICF chamber, a slice and against distance](icf_shot_dose/icf_dose_per_shot.png)

## Outside the wall and in the rack

The shell outside the wall gives the dose a person there would get per shot,
and the rack the dose its silicon absorbs. With ``response=silicon`` a per-mass
unit takes its mass from the silicon, not from the rack's air, so the heating
converts straight to grays of silicon:

```python
outside_dose = per_shot[dose_outside].to("uSv/pulse")
rack_dose = per_shot[silicon_rack].to("Gy/pulse")
print(f"outside the wall: {outside_dose.mean[0]:.3g} +/- {outside_dose.standard_deviation[0]:.2g} uSv per shot")
print(f"silicon in the rack: {rack_dose.mean[0]:.3g} +/- {rack_dose.standard_deviation[0]:.2g} Gy per shot")
print(f"shots a year before 1 mSv outside the wall: {1000 / outside_dose.mean[0]:,.0f}")
```

```text
outside the wall: 13.1 +/- 0.13 uSv per shot
silicon in the rack: 3 +/- 0.059 Gy per shot
shots a year before 1 mSv outside the wall: 76
```

## What it shows

- Inside the hall a shot gives of the order of 100 Sv. The dose falls only two
  or three times from the chamber to the concrete, less than the inverse square
  of the distance would give: neutrons scattered back off the wall fill the
  hall. Nobody can be in the hall during a shot.
- The 2 m wall takes the dose down by more than six orders of magnitude, to
  13 µSv per shot outside it. Deep in the concrete the dose falls about tenfold
  for every 30 to 40 cm.
- The electronics rack 7 m from the target absorbs 3 Gy of silicon dose per
  shot. That is the ionising dose. Neutrons also displace silicon atoms, which
  harms some devices (power transistors, optoelectronics) at lower fluences and
  needs a 1 MeV equivalent fluence tally of its own.
- One call to ``generate_weight_windows()``, with no target named, served all
  three tallies: the dose outside the wall is known to 1% and the rack's to 2%
  from the same 35 minute job.
- The lowest points on the right are voxels in the corners of the mesh, only
  partly inside the 14 m model.

## Conclusion

At this yield, 76 shots a year would give 1 mSv just outside the wall. A
device firing more often needs a thicker wall (each extra 30 to 40 cm of
concrete allows about ten times as many shots), more distance to where the
public can be, or a controlled area around the wall. The hall itself is out of
bounds during shots, and so is its electronics: at 3 Gy a shot, unhardened
parts reach the tens to hundreds of grays at which they commonly start to fail
within a few tens of shots, so the controls belong behind shielding or outside
the hall.
