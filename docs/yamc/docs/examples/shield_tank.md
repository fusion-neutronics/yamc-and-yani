# How much gets out of a neutron generator's shield tank, and where?

A D-T neutron generator making 1e10 neutrons a second sits in the cavity of a
steel tank of water: a 10 cm steel liner around the generator, 40 cm of water,
and a 5 cm steel skin, 1.3 m across and 1.6 m tall. How far do the neutrons
get, what do they turn into, how many neutrons and photons get out and through
which side, and what dose would electronics mounted on the skin take?

**Uses:** flux on cells and on materials, a cylindrical and a regular mesh,
energy spectra, the secondary photons of coupled transport, surface currents
with ``cosine_bins``, the ``leakage`` score, and ``response=`` for the dose in
silicon ([Tallies](../tallies.md), [Results](../results.md)).

## Materials

Stainless steel and water from the
[PNNL collection](../materials.md#material-collections), and silicon for the
electronics. The photons neutrons make in the water and the steel are wanted
too, so the photon cross sections are set as well.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

steel = yamc.materials.pnnl.material("Steel, Stainless 304", name="steel")
water = yamc.materials.pnnl.material("Water, Liquid", name="water")
silicon = yamc.Material(composition={"Si": 1.0}, density=2.33, name="silicon")
```

## Geometry

Each layer is a cylinder closed by two planes. The outside of the skin is the
edge of the model: its cylinder and its two end planes are vacuum boundaries,
so whatever crosses them has left. The skin is two cells, the side wall and the
two end lids, to tell apart what leaves through each. The cells are given their
volumes, so their fluxes convert to per cm².

```python
def can(radius, half_height, boundary=None):
    """The inside of a cylinder closed at z = +-half_height, and its surfaces."""
    side = yamc.Cylinder(axis="z", radius=radius, boundary=boundary)
    bottom = yamc.Plane(axis="z", offset=-half_height, boundary=boundary)
    top = yamc.Plane(axis="z", offset=half_height, boundary=boundary)
    return side.below & bottom.above & top.below, (side, bottom, top)


def volume(radius, half_height):
    return np.pi * radius**2 * 2 * half_height


cavity_region, _ = can(10.0, 10.0)
liner_region, _ = can(20.0, 20.0)
water_region, (water_side, water_bottom, water_top) = can(60.0, 75.0)
tank_region, (side, bottom, top) = can(65.0, 80.0, boundary="vacuum")

cavity = yamc.Cell(region=cavity_region, name="cavity")
liner = yamc.Cell(
    region=liner_region & ~cavity_region, material=steel, name="liner",
    volume=volume(20, 20) - volume(10, 10),
)
tank_water = yamc.Cell(
    region=water_region & ~liner_region, material=water, name="water",
    volume=volume(60, 75) - volume(20, 20),
)
wall = yamc.Cell(
    region=side.below & water_side.above & water_bottom.above & water_top.below,
    material=steel, name="wall", volume=volume(65, 75) - volume(60, 75),
)
lids = yamc.Cell(
    region=tank_region & ~(water_bottom.above & water_top.below),
    material=steel, name="lids", volume=volume(65, 80) - volume(65, 75),
)
geometry = yamc.Geometry([cavity, liner, tank_water, wall, lids])
```

## Tallies

Each tally answers one part of the question:

- the flux in each cell, and the same flux binned by material, which adds up
  the three steel cells;
- neutron and photon spectra in the liner, the water and the wall;
- the flux against radius through the middle of the tank, on a cylindrical
  mesh one ring per cm;
- the dose silicon would take anywhere in a slice through the tank, on a
  regular mesh, with ``response=silicon`` scoring silicon's heating whatever
  is really there;
- what leaves: the current out through each of the three outer surfaces, its
  direction, and the ``leakage`` score, which needs no surfaces and is split
  by the cell a particle leaves from.

```python
photon_bins = np.linspace(0.0, 12e6, 121).tolist()
layers = [liner, tank_water, wall]

flux_cells = yamc.Tally(scores=["flux"], cells=layers + [lids], particle="neutron", name="flux by cell")
flux_materials = yamc.Tally(scores=["flux"], materials=[steel, water], particle="neutron", name="flux by material")
neutron_spectra = yamc.Tally(
    scores=["flux"], cells=layers, energy_group_structure="VITAMIN-J-175", particle="neutron",
    name="neutron spectra",
)
photon_spectra = yamc.Tally(scores=["flux"], cells=layers, energy_bins=photon_bins, particle="photon", name="photon spectra")

rings = yamc.RegularCylindricalMesh(r_bounds=(0.0, 65.0), z_bounds=(-10.0, 10.0), shape=(65, 1, 1))
radial = {
    particle: yamc.Tally(scores=["flux"], mesh=rings, particle=particle, name=f"radial {particle}")
    for particle in ("neutron", "photon")
}
slice_mesh = yamc.RegularRectangularMesh(lower_left=[-65, -1, -80], upper_right=[65, 1, 80], shape=[65, 1, 80])
silicon_dose = yamc.Tally(scores=["heating"], mesh=slice_mesh, response=silicon, name="silicon dose")

outer = [side, bottom, top]
current = {
    particle: yamc.Tally(
        scores=["current-above", "current-below"], surfaces=outer, particle=particle, name=f"current {particle}"
    )
    for particle in ("neutron", "photon")
}
directions = {
    particle: yamc.Tally(
        scores=["current-above"], surfaces=side, cosine_bins=np.linspace(0.0, 1.0, 11).tolist(),
        particle=particle, name=f"directions {particle}",
    )
    for particle in ("neutron", "photon")
}
leakage = {
    "neutron": yamc.Tally(
        scores=["leakage"], cells=[wall, lids], energy_group_structure="VITAMIN-J-175",
        particle="neutron", name="leakage neutron",
    ),
    "photon": yamc.Tally(
        scores=["leakage"], cells=[wall, lids], energy_bins=photon_bins, particle="photon", name="leakage photon"
    ),
}
```

## Run

``transport_secondary_photons=True`` follows the photons the neutrons make. The
results are per source neutron until a source strength is set: here the
generator's 1e10 neutrons a second.

```python
model = yamc.Model(
    geometry=geometry,
    source=yamc.NeutronSource(),
    tallies=[
        flux_cells, flux_materials, neutron_spectra, photon_spectra, *radial.values(), silicon_dose,
        *current.values(), *directions.values(), *leakage.values(),
    ],
    transport_secondary_photons=True,
    verbose=[],
)
results = model.simulate_transport(total_particles=2_000_000, seed=1)
per_second = results.with_source_strength(1e10)
```

## Where the neutrons are

Flux on cells, and flux on materials. The steel bin of the material tally is
the sum of the liner, the wall and the lids:

```python
cells = per_second[flux_cells].to("1/(cm2 s)")
for cell, mean, sd in zip(layers + [lids], cells.mean, cells.standard_deviation):
    print(f"{cell.name:>6}: {mean:.3g} +/- {sd:.2g} n/cm2/s")
by_material = results[flux_materials]
by_cell = results[flux_cells]
print(f"steel, binned by material: {by_material.mean[0]:.6g} cm per source neutron")
print(f"liner + wall + lids:       {by_cell.mean[0] + by_cell.mean[2] + by_cell.mean[3]:.6g} cm per source neutron")
```

```text
 liner: 9.56e+06 +/- 7.2e+03 n/cm2/s
 water: 3.74e+05 +/- 2.4e+02 n/cm2/s
  wall: 9.8e+03 +/- 56 n/cm2/s
  lids: 2.02e+03 +/- 38 n/cm2/s
steel, binned by material: 42.3816 cm per source neutron
liner + wall + lids:       42.3816 cm per source neutron
```

The cylindrical mesh gives the flux against radius through the middle of the
tank. ``to()`` divides each ring by its own volume, which grows with radius:

```python
r = np.linspace(0.5, 64.5, 65)
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
for particle, tally in radial.items():
    flux = per_second[tally].to("1/(cm2 s)")
    ax.semilogy(r, flux.mean, label=f"{particle}s")
for edge in (10, 20, 60):
    ax.axvline(edge, color="grey", lw=0.8)
ax.set_xlabel("radius [cm]")
ax.set_ylabel("flux [1/(cm$^2$ s)]")
ax.legend()
fig.savefig("radial_flux.png", dpi=100)
```

![Neutron and photon flux against radius through the middle of the tank](shield_tank/radial_flux.png)

## What they turn into

Spectra per unit lethargy, so that equal areas under the curves hold equal
numbers of neutrons, and the photon spectra:

```python
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
edges = np.array(neutron_spectra.energy_bins)
lethargy = np.diff(np.log(edges))
spectra = np.array(per_second[neutron_spectra].to("1/(cm2 s)").mean).reshape(3, -1)
for cell, spectrum in zip(layers, spectra):
    left.stairs(spectrum / lethargy, edges, label=cell.name)
left.set_xscale("log")
left.set_yscale("log")
left.set_xlabel("neutron energy [eV]")
left.set_ylabel("flux per unit lethargy [1/(cm$^2$ s)]")
left.legend()
photons = np.array(per_second[photon_spectra].to("1/(cm2 s)").mean).reshape(3, -1)
for cell, spectrum in zip(layers, photons):
    right.stairs(spectrum, np.array(photon_bins) / 1e6, label=cell.name)
right.set_yscale("log")
right.set_xlabel("photon energy [MeV]")
right.set_ylabel("flux per 100 keV [1/(cm$^2$ s)]")
right.legend()
fig.savefig("spectra.png", dpi=100)
```

![Neutron spectra per unit lethargy and photon spectra in the liner, water and wall](shield_tank/spectra.png)

## What gets out, and where

The current out through each outer surface. Outward is ``.above`` for the
cylinder and the top plane, and ``.below`` for the bottom plane. Nothing comes
back in through a vacuum boundary, so the inward currents are zero. The
``leakage`` score counts the same particles without naming a surface, split by
the cell they leave from:

```python
for particle in ("neutron", "photon"):
    above, below = np.array(per_second[current[particle]].to("1/s").mean).reshape(2, 3)
    out = {"side": above[0], "bottom": below[1], "top": above[2]}
    inward = above[1] + below[0] + below[2]
    leaked = per_second[leakage[particle]].to("1/s")
    from_wall, from_lids = np.array(leaked.mean).reshape(2, -1).sum(axis=1)
    print(f"{particle}s out per second: " + ", ".join(f"{k} {v:.3g}" for k, v in out.items())
          + f" (inward {inward:.3g})")
    print(f"  surfaces add to {sum(out.values()):.5g}, leakage adds to {from_wall + from_lids:.5g}"
          f" ({from_wall:.3g} from the wall, {from_lids:.3g} from the lids)")
```

```text
neutrons out per second: side 1.69e+08, bottom 7.42e+06, top 7.23e+06 (inward 0)
  surfaces add to 1.8394e+08, leakage adds to 1.8394e+08 (1.69e+08 from the wall, 1.52e+07 from the lids)
photons out per second: side 1.1e+09, bottom 9.07e+07, top 9.07e+07 (inward 0)
  surfaces add to 1.2858e+09, leakage adds to 1.2857e+09 (1.1e+09 from the wall, 1.9e+08 from the lids)
```

The spectra of what leaks, and the angle it leaves the side at, from the
``cosine_bins`` of the side's current (a cosine of 1 is straight out along the
normal):

```python
fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
leaked = {
    particle: np.array(per_second[leakage[particle]].to("1/s").mean).reshape(2, -1).sum(axis=0)
    for particle in ("neutron", "photon")
}
bins = np.array(leakage["neutron"].energy_bins)
left.stairs(leaked["neutron"] / np.diff(np.log(bins)), bins)
left.set_xscale("log")
left.set_yscale("log")
left.set_xlabel("neutron energy [eV]")
left.set_ylabel("neutrons out per second per unit lethargy")
middle.stairs(leaked["photon"], np.array(photon_bins) / 1e6, color="C1")
middle.set_yscale("log")
middle.set_xlabel("photon energy [MeV]")
middle.set_ylabel("photons out per second per 100 keV")
cosine_edges = np.linspace(0.0, 1.0, 11)
for particle in ("neutron", "photon"):
    out = np.array(per_second[directions[particle]].to("1/s").mean)
    right.stairs(out / out.sum() / np.diff(cosine_edges), cosine_edges, label=f"{particle}s")
right.set_xlabel("cosine of the angle to the outward normal")
right.set_ylabel("fraction per unit cosine")
right.legend()
fig.savefig("leakage.png", dpi=100)
```

![Leakage spectra, and the angle particles leave the side wall at](shield_tank/leakage.png)

## The dose to electronics on the skin

The silicon dose on the slice, in µGy an hour:

```python
dose = np.array(per_second[silicon_dose].to("uGy/h").to_numpy("mean"))[0, :, 0, :]  # indexed [score, z, y, x]
fig, ax = plt.subplots(figsize=(5, 5.5), layout="constrained")
image = ax.imshow(np.ma.masked_equal(dose, 0), extent=(-65, 65, -80, 80), origin="lower", norm="log")
ax.set_xlabel("x [cm]")
ax.set_ylabel("z [cm]")
fig.colorbar(image, ax=ax, label="silicon dose [µGy/h]")
fig.savefig("silicon_dose.png", dpi=100)
skin = dose[30:50, [0, -1]].mean()
lid = dose[[0, -1], 25:40].mean()
print(f"silicon on the side of the skin, at mid-height: {skin:.3g} uGy/h")
print(f"silicon on the middle of a lid: {lid:.3g} uGy/h")
```

![Silicon dose rate on a slice through the tank](shield_tank/silicon_dose.png)

```text
silicon on the side of the skin, at mid-height: 1.59e+03 uGy/h
silicon on the middle of a lid: 611 uGy/h
```

## What it shows

- **The water does the shielding.** The neutron flux falls by a factor of 180
  across the 40 cm of water, about a factor of e every 8 cm, while the steel
  liner, close to the source, mostly slows the 14 MeV neutrons by inelastic
  scattering: its spectrum has the broad bump below 1 MeV, where the water's
  is flat down to thermal.
- **Beyond 29 cm, photons outnumber neutrons.** The neutrons the water stops
  are captured, mostly by hydrogen, whose 2.2 MeV line is the largest feature
  of the water's photon spectrum. The photons fall only tenfold across the
  water, so most of what leaves the tank is photons: 1.3e9 a second, seven for
  every neutron. The iron capture lines near 7.6 MeV and oxygen's 6.1 MeV line
  stand out in what leaks.
- **What leaks, and where.** 1.8% of the generator's neutrons leave, nine in
  ten through the side wall, which is closer to the source and larger than the
  two lids. The neutron leakage spectrum is dominated by neutrons that crossed
  with little scattering, at 14 MeV. Both particles leave peaked along the
  outward normal, as particles that crossed a thick shield do.
- **Two ways of counting agree.** The material binning gives exactly the sum
  of the three steel cells, and the ``leakage`` score, with no surfaces
  defined, gives the same neutrons per second as the currents through the
  three outer surfaces. The photon totals differ by 0.01% because the
  ``leakage`` tally's energy bins stop at 12 MeV and the surface currents have
  no energy bins.
- **Electronics on the skin** would take about 1.6 mGy of silicon dose an hour
  on the side and 0.6 mGy an hour on the lids, 14 Gy a year of running on the
  side: a commercial chip would want shielding or moving.

## Conclusion

For this tank the water is the shield and steel only spreads the energy: the
neutrons it lets through are few, and it trades them for capture gammas, which
then dominate what gets out. A better tank would add boron to the water, to
capture neutrons with a 0.48 MeV gamma rather than 2.2 MeV, or lead outside the
steel skin. The same tallies, run again with either, say how much each helps.
