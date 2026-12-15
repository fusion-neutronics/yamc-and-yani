# Can one sector stand for the whole tokamak?

A tokamak repeats around its axis: 18 toroidal field coils, and here 18
equatorial ports, one between each pair. One 20° sector with periodic sides,
or half of it between two mirrors, should give the whole machine's answers.
Do they agree with the whole machine on TBR, port plug heating and leakage,
and what does cutting the model buy?

**Uses:** periodic and reflective [boundary conditions](../geometry.md#boundary-conditions),
a [plasma source](../sources.md#parametric-tokamak-plasma-source) cut to a
[toroidal sector](../sources.md#toroidal-sectors), planes at any angle and
[flux surfaces](../geometry.md#plasma-and-formula-surfaces) for the geometry,
and the ``heating`` and ``leakage`` [scores](../tallies.md).

## Materials

A Eurofer first wall, lead-lithium with its lithium enriched to 60% Li6,
and SS316 for the shield and the port plugs, from the
[PNNL collection](../materials.md#material-collections):

```python
import math
import time

import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"

eurofer = yamc.Material(
    composition={"Fe": 0.89, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "C": 0.001},
    density=7.78,
    fraction_type="mass",
    name="eurofer",
)
breeder = yamc.Material(
    composition={"Pb": 0.83, "Li": yamc.enriched(0.17, target="Li6", percent=60.0)},
    density=9.4,
    name="lithium lead",
)
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")
```

## Geometry and source

The layers follow the plasma's shape: a 2 cm first wall, 60 cm of breeder
and 30 cm of shield, each an [offset](../geometry.md#plasma-and-formula-surfaces)
of the plasma boundary. A port is a 1.2 m by 1.6 m steel plug through all
three, with a 4 cm gap around it, centred on the outboard midplane at
toroidal angle ``k × 20°``. The planes that bound it are planes through or
beside the axis at any angle, so the whole machine needs no rotated copies.

``build`` makes the model inside ``sides``, the region it is cut to, with a
port at each angle in ``ports`` and the plasma source cut to the same angles.
Every model scores the TBR in the breeder, the heating in its port plugs, and
what leaves through its vacuum boundaries.

```python
shape = yamc.sources.TokamakShape(
    major_radius=600.0, minor_radius=200.0, elongation=1.7, triangularity=0.33, shafranov_factor=0.0
)
plasma = yamc.FluxSurface(shape, rho=1.0)
wall = yamc.OffsetSurface(plasma, distance=2.0)
blanket = yamc.OffsetSurface(plasma, distance=62.0)
shield = yamc.OffsetSurface(plasma, distance=92.0)


def toroidal(angle, offset=0.0, boundary=None):
    """The plane through the z axis at toroidal angle `angle`, moved `offset` cm off it:
    its .above side is the side the angle grows into."""
    return yamc.Plane(axis=(-math.sin(angle), math.cos(angle), 0.0), offset=offset, boundary=boundary)


def duct(angle, half_width, half_height):
    """A straight duct at toroidal angle `angle`, from the major radius outwards."""
    outwards = yamc.Plane(axis=(math.cos(angle), math.sin(angle), 0.0), offset=600.0)
    return (
        toroidal(angle, -half_width).above
        & toroidal(angle, half_width).below
        & outwards.above
        & yamc.Plane(axis="z", offset=-half_height).above
        & yamc.Plane(axis="z", offset=half_height).below
    )


def build(sides, ports, source_angles):
    world = (
        yamc.Cylinder(axis="z", radius=1000.0, boundary="vacuum").below
        & yamc.Plane(axis="z", offset=-600.0, boundary="vacuum").above
        & yamc.Plane(axis="z", offset=600.0, boundary="vacuum").below
    )
    if sides is not None:
        world = world & sides
    plugs = [duct(angle, 60.0, 80.0) for angle in ports]
    openings = [duct(angle, 64.0, 84.0) for angle in ports]
    opening = openings[0]
    for o in openings[1:]:
        opening = opening | o
    breeder_cell = yamc.Cell(region=wall.above & blanket.below & ~opening & world, material=breeder, name="breeder")
    plug_cells = [
        yamc.Cell(region=p & plasma.above & shield.below & world, material=steel, name=f"plug {k}")
        for k, p in enumerate(plugs)
    ]
    cells = [
        yamc.Cell(region=plasma.below & world, name="plasma"),
        yamc.Cell(region=plasma.above & wall.below & ~opening & world, material=eurofer, name="first wall"),
        breeder_cell,
        yamc.Cell(region=blanket.above & shield.below & ~opening & world, material=steel, name="shield"),
        *plug_cells,
        *[
            yamc.Cell(region=o & ~p & plasma.above & shield.below & world, name=f"gap {k}")
            for k, (o, p) in enumerate(zip(openings, plugs))
        ],
        yamc.Cell(region=shield.above & world, name="hall"),
    ]
    start, span = source_angles
    source = yamc.sources.tokamak_source(
        shape=shape,
        mode="H",
        ion_density_centre=1.09e20,
        ion_density_peaking_factor=1,
        ion_density_pedestal=1.09e20,
        ion_density_separatrix=3e19,
        pedestal_radius=0.8 * 200.0,
        ion_temperature_centre=45.9e3,
        ion_temperature_peaking_factor=8.06,
        ion_temperature_beta=6.0,
        ion_temperature_pedestal=6.09e3,
        ion_temperature_separatrix=0.1e3,
        start_angle=start,
        rotation_angle=span,
        mesh_resolution=(50, 50),
    )
    tallies = [
        yamc.Tally(scores=["H3-production"], cells=[breeder_cell], nuclides=["Li6", "Li7"], name="tbr"),
        yamc.Tally(scores=["heating"], cells=plug_cells, name="plug heating"),
        yamc.Tally(scores=["leakage"], name="leakage"),
    ]
    return yamc.Model(geometry=yamc.Geometry(cells), source=source, tallies=tallies, verbose=[])
```

## Three models of one machine

- **The whole machine:** all 18 ports and the whole plasma.
- **A 20° periodic sector:** from -10° to 10°, around the port at 0°. Two
  periodic planes that meet on the axis are a rotational pair: a particle
  leaving through one comes back in through the other, turned by 20°, so it
  carries on into the next sector the way it was going.
- **10° between mirrors:** half the sector, from 0° to 10°. The port and the
  plasma are symmetric about the plane through the port's centre, so a
  mirror there and another halfway to the next port stand for the rest.

Each source is cut to its model's angles. Every source particle starts in
the model, so the tallies per source particle are the whole machine's,
whichever model scores them: the TBR is the machine's, and the heating is
that of all 18 plugs together.

```python
step = 2 * math.pi / 18
models = {
    "whole machine": build(None, [k * step for k in range(18)], (0.0, 2 * math.pi)),
    "20° periodic sector": build(
        toroidal(-step / 2, boundary="periodic").above & toroidal(step / 2, boundary="periodic").below,
        [0.0],
        (-step / 2, step),
    ),
    "10° between mirrors": build(
        toroidal(0.0, boundary="reflective").above & toroidal(step / 2, boundary="reflective").below,
        [0.0],
        (0.0, step / 2),
    ),
}
models["20° periodic sector"].geometry.plot(
    origin=(700.0, 0.0, 0.0), width=(900.0, 500.0), color_by="material"
).to_png("sector.png")

results = {}
print("                        TBR                plug heating [MeV]    leakage            run")
for name, model in models.items():
    start = time.perf_counter()
    results[name] = model.simulate_transport(total_particles=200_000)
    seconds = time.perf_counter() - start
    tbr, heat, leak = (results[name][tally] for tally in model.tallies)
    print(
        f"{name:>20}: {tbr.aggregate_mean:.4f} ± {tbr.aggregate_standard_deviation:.4f}   "
        f"{heat.aggregate_mean / 1e6:.4f} ± {heat.aggregate_standard_deviation / 1e6:.4f}   "
        f"{leak.aggregate_mean:.4f} ± {leak.aggregate_standard_deviation:.4f}   {seconds:4.0f} s"
    )
```

```text
                        TBR                plug heating [MeV]    leakage            run
       whole machine: 1.3171 ± 0.0026   0.1961 ± 0.0016   0.0775 ± 0.0006    221 s
 20° periodic sector: 1.3207 ± 0.0026   0.1949 ± 0.0016   0.0770 ± 0.0006    184 s
 10° between mirrors: 1.3213 ± 0.0026   0.1961 ± 0.0016   0.0778 ± 0.0006    162 s
```

![The 20° periodic sector at the midplane, around its port](sector_model/sector.png)

The three agree on all three answers, within about one standard deviation
of each other. The machine's
total plug heating converges at the same rate in all three, as every model
scores it from the same number of source particles; the sectors run faster
per particle because a particle in them meets one port's surfaces, not 18.

## One port's answer

The difference is in what one port gets. In the whole machine a plug scores
only the particles that reach it, one in 18; in the sector every particle
belongs to its one plug:

```python
whole = results["whole machine"][models["whole machine"].tallies[1]]
sector = results["20° periodic sector"][models["20° periodic sector"].tallies[1]]
one_plug = np.array(whole.mean) * 18
print(f"one plug, whole machine:  {one_plug[0] / 1e6:.4f} MeV, relative error {whole.relative_error[0]:.4f}")
print(f"one plug, 20° sector:     {sector.mean[0] / 1e6:.4f} MeV, relative error {sector.relative_error[0]:.4f}")
print(f"spread of the 18 plugs in the whole machine: {np.std(one_plug) / np.mean(one_plug):.4f}")
ratio = (whole.relative_error[0] / sector.relative_error[0]) ** 2
print(f"the whole machine needs {ratio:.0f} times the particles for one plug's answer")
```

```text
one plug, whole machine:  0.1986 MeV, relative error 0.0365
one plug, 20° sector:     0.1949 MeV, relative error 0.0083
spread of the 18 plugs in the whole machine: 0.0291
the whole machine needs 19 times the particles for one plug's answer
```

## Conclusion

A sector gives the whole machine's TBR, plug heating and leakage, and gives
any one port's answer for about an 18th of the particles. Periodic sides
need nothing of the sector but that it repeats; mirrors need it to be
symmetric as well, here about the port's centre, and halve it again. Cut the
source to the same angles as the geometry, so that every particle starts in
the model.
