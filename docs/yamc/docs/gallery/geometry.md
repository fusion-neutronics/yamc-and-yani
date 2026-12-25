# Geometry gallery

*A gallery of one feature, each picture with the code that draws it. [Geometry](../geometry.md) explains every option used here, and the [Examples](../examples/index.md) put the features together into complete analyses.*

Fusion geometry built the ways yamc offers: CSG from surfaces, surfaces from a
formula, layers that follow a plasma's shape, and CAD meshed for transport.
Every geometry here is plotted with ``geometry.plot``, which colours each cell
by its material.

```python
import yamc

tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
eurofer = yamc.Material(
    composition={"Fe": 0.89, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "C": 0.001},
    density=7.78, fraction_type="mass", name="eurofer",
)
helium = yamc.Material(composition={"He4": 1.0}, density=8e-3, name="helium")
breeder = yamc.Material(composition={"Pb": 0.83, "Li": 0.17}, density=9.4, name="lithium lead")
```

## CSG construction

A slice of a blanket module: 2 mm of tungsten armour on a 25 mm Eurofer first
wall with five helium channels through it, then 50 cm of lithium lead. A
surface's ``.below`` and ``.above`` are its two sides; ``&`` intersects
regions, ``|`` joins them and ``~`` takes the rest of space.

```python
armour_front, wall_front = yamc.Plane(axis="x", offset=0.0), yamc.Plane(axis="x", offset=0.2)
wall_back, blanket_back = yamc.Plane(axis="x", offset=2.7), yamc.Plane(axis="x", offset=52.7)
sides = (
    yamc.Plane(axis="y", offset=-10.0, boundary="vacuum").above
    & yamc.Plane(axis="y", offset=10.0, boundary="vacuum").below
    & yamc.Plane(axis="z", offset=-10.0, boundary="vacuum").above
    & yamc.Plane(axis="z", offset=10.0, boundary="vacuum").below
)
channels = yamc.Cylinder(axis="y", x0=1.45, z0=-8.0, radius=0.5).below
for z0 in (-4.0, 0.0, 4.0, 8.0):
    channels = channels | yamc.Cylinder(axis="y", x0=1.45, z0=z0, radius=0.5).below

front = yamc.Plane(axis="x", offset=-20.0, boundary="vacuum")
module = yamc.Geometry(
    [
        yamc.Cell(region=front.above & armour_front.below & sides, name="plasma side"),
        yamc.Cell(region=armour_front.above & wall_front.below & sides, material=tungsten),
        yamc.Cell(region=wall_front.above & wall_back.below & sides & ~channels, material=eurofer),
        yamc.Cell(region=channels & sides, material=helium),
        yamc.Cell(region=wall_back.above & blanket_back.below & sides, material=breeder),
    ]
)
module.plot(basis="xz", origin=(5.0, 0.0, 0.0), width=(30.0, 20.0), color_by="material").to_png("blanket_module.png")
```

![Blanket module slice](geometry/blanket_module.png)

## Implicit surface

A surface can also be a formula in x, y and z, as an ``ImplicitSurface``:
its ``.below`` is where the formula is negative. Here the steel of a module is
a gyroid lattice, a sheet around the gyroid's minimal surface, and the breeder
fills the two channels either side of it. A second formula rounds the
module's corners.

```python
lattice = yamc.ImplicitSurface(
    "abs(sin(pi / 2 * x) * cos(pi / 2 * y) + sin(pi / 2 * y) * cos(pi / 2 * z)"
    " + sin(pi / 2 * z) * cos(pi / 2 * x)) - 0.3"
)
rounded_box = yamc.ImplicitSurface("((x - 21) / 20)^8 + (y / 20)^8 + (z / 20)^8 - 1")
first_wall_back = yamc.Plane(axis="x", offset=1.0)
world = yamc.Sphere(radius=100.0, boundary="vacuum")

inside = rounded_box.below & first_wall_back.above
first_wall = (
    yamc.Plane(axis="x", offset=0.0).above & first_wall_back.below
    & yamc.Plane(axis="y", offset=-20.0).above & yamc.Plane(axis="y", offset=20.0).below
    & yamc.Plane(axis="z", offset=-20.0).above & yamc.Plane(axis="z", offset=20.0).below
)
gyroid_module = yamc.Geometry(
    [
        yamc.Cell(region=first_wall, material=tungsten),
        yamc.Cell(region=inside & lattice.below, material=eurofer, name="structure"),
        yamc.Cell(region=inside & lattice.above, material=breeder, name="breeder"),
        yamc.Cell(region=world.below & ~first_wall & ~inside),
    ]
)
gyroid_module.plot(basis="xy", origin=(20.0, 0.0, 0.0), width=(50.0, 50.0), color_by="material").to_png(
    "gyroid_module.png"
)
```

![Gyroid lattice blanket module](geometry/gyroid_module.png)

## CSG tokamak

<!-- run-online: tokamak -->

A ``TokamakShape`` describes a plasma's cross section. ``FluxSurface`` turns
it into a surface, and ``OffsetSurface`` makes the surface a fixed distance
outside another, so a first wall and blanket follow the plasma exactly. The
same shape drives the tokamak plasma source on the
[Sources](sources.md#tokamak-source) page.

```python
shape = yamc.sources.TokamakShape(
    major_radius=906.0,
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_factor=0.44789,
)
plasma = yamc.FluxSurface(shape)
first_wall_front = yamc.OffsetSurface(plasma, 15.0)
first_wall_back = yamc.OffsetSurface(plasma, 17.0)
blanket_back = yamc.OffsetSurface(plasma, 67.0)
world = yamc.Sphere(radius=1400.0, boundary="vacuum")

tokamak_blanket = yamc.Cell(region=first_wall_back.above & blanket_back.below, material=breeder)
tokamak = yamc.Geometry(
    [
        yamc.Cell(region=plasma.below, name="plasma"),
        yamc.Cell(region=plasma.above & first_wall_front.below, name="scrape-off layer"),
        yamc.Cell(region=first_wall_front.above & first_wall_back.below, material=tungsten),
        tokamak_blanket,
        yamc.Cell(region=blanket_back.above & world.below),
    ]
)
tokamak.plot(basis="xz", width=(2800.0, 1200.0), color_by="material").to_png("tokamak.png")
```

![CSG tokamak first wall and blanket](geometry/tokamak.png)

## CSG stellarator

The same, for a stellarator: a ``StellaratorShape`` from Fourier-Zernike
coefficients, here a five-period shape, with the layers offset from it.

```python
a, e = 150.0, 50.0
stellarator_shape = yamc.sources.StellaratorShape(
    num_field_periods=5,
    r_modes=[(0, 0, 0), (1, 1, 0), (1, 1, 1), (1, -1, -1)],
    r_lmn=[600.0, a, e, e],
    z_modes=[(1, -1, 0), (1, -1, 1), (1, 1, -1)],
    z_lmn=[a, -e, e],
)
plasma = yamc.FluxSurface(stellarator_shape)
first_wall_front = yamc.OffsetSurface(plasma, 15.0)
first_wall_back = yamc.OffsetSurface(plasma, 17.0)
blanket_back = yamc.OffsetSurface(plasma, 67.0)
world = yamc.Sphere(radius=1100.0, boundary="vacuum")
stellarator = yamc.Geometry(
    [
        yamc.Cell(region=plasma.below, name="plasma"),
        yamc.Cell(region=plasma.above & first_wall_front.below, name="scrape-off layer"),
        yamc.Cell(region=first_wall_front.above & first_wall_back.below, material=tungsten),
        yamc.Cell(region=first_wall_back.above & blanket_back.below, material=breeder),
        yamc.Cell(region=blanket_back.above & world.below),
    ]
)
stellarator.plot(basis="xy", width=(2200.0, 2200.0), color_by="material").to_png("stellarator.png")
```

![CSG stellarator first wall and blanket, seen from above](geometry/stellarator.png)

## Cell volumes

Tallies per unit volume and transmutation both need a cell's volume. yamc
estimates it by sampling points in the cell's bounding box, and gives the
statistical error:

```python
volume = tokamak_blanket.calculate_volume(samples=1_000_000)
print(f"tokamak blanket: {volume.volume / 1e6:.1f} +/- {volume.standard_deviation / 1e6:.1f} m3")
print(f"plasma: {shape.volume() / 1e6:.0f} m3")
```

## CAD construction

Shapes that CSG cannot describe come from CAD. ``MeshGeometry.from_cadquery``
meshes a [CadQuery](https://cadquery.readthedocs.io/) assembly for transport,
with the materials keyed by the parts' names. A blanket module with rounded
edges and four coolant pipes running through its breeder (the assembly is
built with CadQuery, ``pip install cadquery``):

```python
import cadquery as cq

box = cq.Workplane("XY").box(50, 40, 40).edges("|Z").fillet(4)
pipes = (
    cq.Workplane("XZ")
    .rarray(20, 20, 2, 2)
    .circle(3)
    .extrude(25, both=True)
)
casing = box.cut(cq.Workplane("XY").box(46, 36, 36))
breeder_zone = cq.Workplane("XY").box(46, 36, 36).cut(pipes)
coolant = cq.Workplane("XY").box(46, 36, 36).intersect(pipes)

assembly = cq.Assembly()
assembly.add(casing, name="casing")
assembly.add(breeder_zone, name="breeder")
assembly.add(coolant, name="coolant")

cad_module = yamc.MeshGeometry.from_cadquery(
    assembly, materials={"casing": eurofer, "breeder": breeder, "coolant": helium}
)
cad_module.plot(basis="xz", color_by="material").to_png("cad_module.png")
for name, volume in zip(cad_module.volume_names, cad_module.volume_measures):
    print(f"{name}: {volume:.0f} cm3")
```

![CAD blanket module](geometry/cad_module.png)

The volumes come from the mesh itself, which keeps each solid's CAD volume.

## Hybrid CSG with a CAD body

A CAD body can sit inside a CSG cell, so the detailed part is CAD and the
rest of the model stays CSG. The module above sits in front of a CSG shield
block, inside a void room. ``translation`` places it in the CSG frame:

```python
slot = yamc.Sphere(x0=0.0, radius=40.0)
shield_block = (
    yamc.Plane(axis="x", offset=40.0).above & yamc.Plane(axis="x", offset=100.0).below
    & yamc.Plane(axis="y", offset=-60.0).above & yamc.Plane(axis="y", offset=60.0).below
    & yamc.Plane(axis="z", offset=-60.0).above & yamc.Plane(axis="z", offset=60.0).below
)
room = yamc.Sphere(radius=200.0, boundary="vacuum")
hybrid = yamc.Geometry(
    [
        yamc.Cell(
            region=slot.below,
            bodies=[yamc.Body(mesh=cad_module, translation=(5.0, 0.0, 0.0))],
        ),
        yamc.Cell(region=shield_block, material=eurofer),
        yamc.Cell(region=room.below & slot.above & ~shield_block),
    ]
)
hybrid.plot(basis="xz", width=(240.0, 240.0), color_by="material").to_png("hybrid.png")
```

![CAD module inside a CSG cell, beside a CSG shield block](geometry/hybrid.png)

The space between the module and the sphere that hosts it is the cell's own
``material``, void here.
