# Geometry

!!! example "See it in use"
    Used in: [How much gets out of a shield tank, and where?](examples/shield_tank.md), [Where does a CAD blanket module make its tritium?](examples/blanket_module.md), [What TBR does my blanket give?](examples/tbr_sweep.md), [How much faster is variance reduction behind a shield?](examples/variance_reduction.md), [How hot does a liquid breeder get?](examples/thermal_coupling.md), [Can one sector stand for the whole machine?](examples/sector_model.md).

## Units

yamc works in cm: CSG surfaces, cell volumes, mesh vertices, sources and tally
volumes are all in cm, and densities in g/cm³. CSG geometry is always given in
cm. Mesh geometry can be given in mm or m too: ``MeshGeometry.from_cadquery``,
``from_tets``, ``from_arrow`` and ``UnstructuredMesh`` take
``length_unit="mm"``, ``"cm"`` (the default) or ``"m"``. The other lengths
given to those constructors (``target_edge_length``, ``tolerance``,
``graveyard_offset``, ``contact_tolerance``) are taken in the same unit, and
the mesh is scaled to cm on the way in. Everything read back (vertices,
volumes, bounding boxes, ``to_arrow`` files) is in cm. A mesh smaller than
1 mm or larger than 50 m across is warned about, since that is what a model
read in the wrong unit looks like. Exports convert back:
``to_vtkhdf(length_unit="m")``, and tally results through ``TallyResult.to``.

<!-- doctest: skip -->
```python
# A STEP file drawn in mm; tolerance and target_edge_length are in mm too
geometry = yamc.MeshGeometry.from_cadquery(
    cq.importers.importStep("blanket.step"), materials, length_unit="mm",
    tet_volumes=["breeder"], target_edge_length=20.0,
)
```

## CSG Geometry

YAMC uses constructive solid geometry (CSG) to define simulation domains. Surfaces partition space into half-spaces, which are combined with boolean operations to form regions, cells, and ultimately a geometry.

### Surfaces

All surfaces take an optional ``surface_id`` and ``boundary`` (``None`` to transmit, ``"vacuum"``, ``"reflective"``, ``"periodic"`` or ``"stellarator"``; see [Boundary conditions](#boundary-conditions)).

**Planes** are infinite planar surfaces:

```python
# Axis-aligned planes
xp = yamc.Plane(axis="x", offset=5.0)
yp = yamc.Plane(axis="y", offset=0.0)
zp = yamc.Plane(axis="z", offset=-10.0)

# General plane: ax + by + cz = d
p = yamc.Plane(axis=(1.0, 1.0, 0.0), offset=5.0 / ((1.0**2 + 1.0**2 + 0.0**2) ** 0.5))
```

A **sphere** is centered at ``(x0, y0, z0)`` with radius ``r``:

```python
sphere = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=10.0)
```

**Cylinders** are infinite along their axis:

```python
# Axis-aligned cylinders
zc = yamc.Cylinder(axis="z", x0=0.0, y0=0.0, radius=5.0)
xc = yamc.Cylinder(axis="x", y0=0.0, z0=0.0, radius=3.0)
yc = yamc.Cylinder(axis="y", x0=0.0, z0=0.0, radius=3.0)

# General cylinder (arbitrary axis)
cyl = yamc.Cylinder(axis=(1.0, 1.0, 0.0), x0=0.0, y0=0.0, z0=0.0, radius=5.0)
```

For **tori**, ``r_major`` is the major radius and ``r_minor`` the minor
radius along the symmetry axis; pass ``r_minor_2`` for a different
transverse minor radius (an elliptical cross-section). ``axis`` is
``'x'``, ``'y'``, or ``'z'`` (arbitrary directions are not yet
supported):

```python
zt = yamc.Torus(axis="z", x0=0.0, y0=0.0, z0=0.0, r_major=10.0, r_minor=3.0)
xt = yamc.Torus(axis="x", r_major=10.0, r_minor=3.0)
yt = yamc.Torus(axis="y", r_major=10.0, r_minor=3.0)
```

**Cones** have the apex at ``(x0, y0, z0)`` and ``opening_angle``, the
half-opening angle in degrees. A cone has both nappes by default, meeting
at the apex. ``sheet="+"`` keeps only the nappe on the side of the apex
the axis points to, and ``sheet="-"`` only the other one, so the cone ends
at its apex. Inside that nappe is ``.below``; everything else, the inside
of the other nappe included, is ``.above``:

```python
import math

# Axis-aligned cones
zc = yamc.Cone(axis="z", x0=0.0, y0=0.0, z0=0.0, opening_angle=math.degrees(math.atan(0.25**0.5)))
xc = yamc.Cone(axis="x", opening_angle=math.degrees(math.atan(1.0**0.5)))
yc = yamc.Cone(axis="y", opening_angle=math.degrees(math.atan(1.0**0.5)))

# General cone (arbitrary axis)
cone = yamc.Cone(axis=(0.0, 1.0, 0.0), x0=0.0, y0=0.0, z0=0.0, opening_angle=math.degrees(math.atan(0.5**0.5)))

# One nappe: the cone opening upwards from its apex at z = 2, and nothing below
upper = yamc.Cone(axis="z", z0=2.0, opening_angle=30.0, sheet="+")
```

A **conical frustum** is a cone cut off by two planes perpendicular to its
axis: the TRC body of combinatorial geometry. ``ConicalFrustum`` builds it
from the radius ``r1`` of its base, centred on ``base``, the radius ``r2`` of
its top, and the ``height`` between them along ``axis``. Like a surface, it
has a ``.below`` (its inside) and an ``.above`` (its outside) to build
regions with. Its three surfaces are ``.side`` (a one-sheet cone),
``.base_plane`` and ``.top_plane``, and ``boundary`` applies to all of them.
Equal radii make a cylinder, and a zero radius a whole cone with its apex on
that end:

```python
nozzle = yamc.ConicalFrustum(base=(0.0, 0.0, 0.0), axis="z", height=10.0, r1=5.0, r2=2.0)
inner = yamc.ConicalFrustum(base=(0.0, 0.0, 0.0), axis="z", height=10.0, r1=4.0, r2=1.0)
wall = nozzle.below & inner.above
```

The **general quadric** is a catch-all primitive,
``a x^2 + b y^2 + c z^2 + d xy + e yz + f xz + g x + h y + j z + k = 0``.
The coefficient names skip ``i``. It is useful for porting existing
models and for surfaces with no dedicated variant. The dedicated
variants are faster and give finite bounding boxes, so prefer
them when one fits:

```python
# A sphere of radius 10 written as a quadric
q = yamc.Quadric(a=1.0, b=1.0, c=1.0, k=-100.0)
```

### Plasma and formula surfaces

`FluxSurface` builds a CSG surface from the same tokamak or stellarator shape
used by a plasma source. `rho=1` is the plasma boundary; smaller positive
values select an interior flux surface. `OffsetSurface` makes a layer at a
signed distance in cm, positive outwards:

```python
plasma_shape = yamc.sources.TokamakShape(
    major_radius=100.0, minor_radius=20.0, elongation=1.5,
    triangularity=0.2, shafranov_factor=0.0,
)
plasma_boundary = yamc.FluxSurface(plasma_shape, rho=1.0)
wall_boundary = yamc.OffsetSurface(plasma_boundary, distance=2.0)
plasma_region = plasma_boundary.below
first_wall_region = plasma_boundary.above & wall_boundary.below
```

Offsets compose by adding their distances. A large offset can have creases
where fronts meet; construction warns rather than silently changing the
distance. These are geometric surfaces, not a material or source assignment.
[Fusion geometries](#fusion-geometries) builds a whole tokamak and stellarator
this way.

`ImplicitSurface` accepts a formula whose zero is the surface. Its negative
side is `.below`; `^` is the formula language's power operator:

```python
custom_surface = yamc.ImplicitSurface("sqrt(x^2 + y^2 + z^2) - 5")
custom_region = custom_surface.below
```

Use the dedicated primitives when they fit: they are faster and provide finite
bounds directly. A formula value is not necessarily a signed distance; see the
[API reference](api.md) for the permitted functions and domain restrictions.

**Boundary types** are set on the outermost surfaces:

- ``"transmission"`` (default): particles pass through freely
- ``"vacuum"``: particles are killed on crossing

```python
outer = yamc.Sphere(radius=50.0, boundary="vacuum")
```

### Boundary conditions

A surface's ``boundary`` says what happens to a particle that reaches it:

| ``boundary`` | The particle | Used for |
|---|---|---|
| ``None`` (default) | crosses into the next cell | every internal surface |
| ``"vacuum"`` | leaves the problem (a leak) | the outer edge of the model |
| ``"reflective"`` | turns back into its cell, mirrored in the surface | a plane of symmetry |
| ``"periodic"`` | comes back in through the plane paired with it | a cell of a repeating lattice, a sector of a machine |
| ``"stellarator"`` | comes back in through the same plane, turned over | half a field period of a stellarator |

A mirror lets a symmetric model be cut in half (or in quarters, with two
mirrors), at a fraction of the cost:

```python
mirror = yamc.Plane(axis="x", offset=0.0, boundary="reflective")
world = yamc.Sphere(radius=100.0, boundary="vacuum")
half = yamc.Cell(region=world.below & mirror.above, material=steel)
```

Only a model whose geometry, materials and source are all symmetric about
the mirror can be cut this way. Every source particle of the half model
starts in the half, so per source particle its tallies are twice the whole
model's in the same cells (four times with two mirrors): divide by 2 (or
4) to compare with the whole model, or to normalise to the whole source. A surface tally on a mirror scores each
particle twice, arriving and leaving, so its net current is zero.

Periodic planes come in pairs, which yamc finds itself: two parallel
periodic planes facing each other across the model are a pair, and a
particle leaving through one comes back in through the other at the same
place along it, in the same direction. One cell of a lattice of identical
cells, with periodic sides, stands for the whole infinite lattice:

```python
sides = None
for axis in "xy":
    slab = (
        yamc.Plane(axis=axis, offset=-5.0, boundary="periodic").above
        & yamc.Plane(axis=axis, offset=5.0, boundary="periodic").below
    )
    sides = slab if sides is None else sides & slab
ends = yamc.Plane(axis="z", offset=-20.0, boundary="vacuum").above & yamc.Plane(
    axis="z", offset=20.0, boundary="vacuum"
).below
pin = yamc.Sphere(radius=3.0)
lattice_cell = [
    yamc.Cell(region=pin.below, material=steel),
    yamc.Cell(region=pin.above & sides & ends, material=water),
]
```

Where the cell is symmetric about its faces, mirrors would do as well;
periodic sides are needed where it is not (an off-centre pin, say).

Two periodic planes that meet, with no parallel partner, are a rotational
pair instead: a particle leaving the sector between them through one comes
back in through the other, turned about the line where they meet by the
sector's angle. One sector of a machine that repeats around an axis, such
as one of a tokamak's 18 toroidal field coil sectors, stands for the whole
machine:

```python
import math

sector = math.radians(20.0)  # 360° / 18
floor = yamc.Plane(axis="y", offset=0.0, boundary="periodic")
side = yamc.Plane(
    axis=(math.sin(sector), -math.cos(sector), 0.0), offset=0.0, boundary="periodic"
)
wedge = floor.above & side.above  # the 20° between the two planes
```

Unlike mirrors on the sector's sides, a rotational pair carries a particle
on into the next sector the way it was going, which is right for paths
across the sector (along a gap or a port, say) even where the sector is not
mirror-symmetric. The sector's angle must divide 360°.

Only planes can be periodic. Each periodic plane pairs with the one
parallel periodic plane facing it, if there is one; the two periodic planes
left without one pair as a rotation, so there can be at most one rotational
pair.

A stellarator repeats around its axis every field period (72° for five
periods), and each field period is the same as itself turned 180° about a
line across the axis in the midplane: (R, φ, Z) to (R, -φ, -Z). So half a
field period, between two ``"stellarator"`` planes through the axis, stands
for the whole machine. A particle leaving through either plane comes back
in through the same plane, turned 180° about the line in it along the
midplane, which carries it into the neighbouring half period as it is seen
from inside this one:

```python
import math

half_period = math.radians(36.0)  # 360° / (2 × 5 periods)
floor = yamc.Plane(axis="y", offset=0.0, boundary="stellarator")
side = yamc.Plane(
    axis=(math.sin(half_period), -math.cos(half_period), 0.0),
    offset=0.0,
    boundary="stellarator",
)
half = floor.above & side.above  # the 36° between the two planes
```

Cut the plasma source to the same 36°, with
`stellarator_source(..., start_angle=0.0, rotation_angle=half_period)`: a
source particle born outside the model is refused.

The two planes must meet on the machine's axis at an angle that is half a
field period (360° over it an even number), with the midplane through the
origin: the turn is about the line in each plane that crosses the axis at
right angles at the axis's point nearest the origin. Mirrors on these
planes would be wrong, as they keep Z where the machine turns it to -Z.

Any CSG surface can reflect; only planes can be periodic or stellarator
surfaces. All three need surface tracking (the default ``tracking_mode``)
on the CPU: Woodcock and hybrid tracking and the GPU refuse a model with
one, as does a mesh geometry with a ``boundary:reflective`` surface. A
particle that turns back 10,000 times without a collision (in a void closed
by mirrors or periodic planes, say) is reported as lost.

### Halfspaces and regions

Surfaces divide space into two halfspaces. The ``.below`` property gives the inside/below side (negative sense), ``.above`` gives the outside/above side (positive sense).

```python
sphere = yamc.Sphere(radius=10.0)
inside = sphere.below   # r < 10
outside = sphere.above  # r > 10
```

### Boolean operators

Regions are combined with ``&`` (intersection), ``|`` (union), and ``~`` (complement) to build more complicated shapes.

**Intersection** (``&``) is the space where both regions overlap:

```python
# A cylinder capped by two planes gives a finite cylinder
cylinder = yamc.Cylinder(axis="z", radius=5.0)
bottom = yamc.Plane(axis="z", offset=-10.0)
top = yamc.Plane(axis="z", offset=10.0)
capped_cylinder = cylinder.below & bottom.above & top.below
```

**Union** (``|``) is the space belonging to either region:

```python
# Two cylinders forming a cross
cyl_x = yamc.Cylinder(axis="x", radius=2.0)
cyl_z = yamc.Cylinder(axis="z", radius=2.0)
cross = cyl_x.below | cyl_z.below
```

**Complement** (``~``) is everything outside a region:

```python
# Hollow cylinder (pipe)
inner_cyl = yamc.Cylinder(axis="z", radius=3.0)
outer_cyl = yamc.Cylinder(axis="z", radius=5.0)
bottom = yamc.Plane(axis="z", offset=-10.0)
top = yamc.Plane(axis="z", offset=10.0)
pipe = ~inner_cyl.below & outer_cyl.below & bottom.above & top.below
```

**Combining them** gives, for example, a box with a cylindrical hole:

```python
# Box
xmin, xmax = yamc.Plane(axis="x", offset=-8.0), yamc.Plane(axis="x", offset=8.0)
ymin, ymax = yamc.Plane(axis="y", offset=-8.0), yamc.Plane(axis="y", offset=8.0)
zmin, zmax = yamc.Plane(axis="z", offset=-8.0), yamc.Plane(axis="z", offset=8.0)
box = xmin.above & xmax.below & ymin.above & ymax.below & zmin.above & zmax.below

# Cylindrical hole through the box
hole = yamc.Cylinder(axis="z", radius=3.0)
box_with_hole = box & ~hole.below  # box minus cylinder interior
```

### Cells

A cell combines a region with an optional material fill. Cells with no fill are void.

<!-- doctest: skip -->
```python
steel = yamc.Material(composition={"Fe": 1.0}, density=7.874, name="steel")
water = yamc.Material(composition={"H2O": 1.0}, density=1.0, name="water")

# Steel pipe filled with water, inside a vacuum box
pipe_cell = yamc.Cell(region=pipe, material=steel, name="pipe")
water_cell = yamc.Cell(region=inner_cyl.below & bottom.above & top.below, material=water, name="coolant")
void_cell = yamc.Cell(region=box & outer_cyl.above, name="void")
```

### Geometry

A ``Geometry`` is constructed from a list of cells. IDs are not assigned by the ``Geometry``: every ``Cell`` and every ``Material`` gets one when it is built (the ``id=`` given, or else a fresh one), so a ``Tally`` can filter on cells or materials before the ``Geometry`` exists. A ``Geometry`` refuses two cells with the same ID, and two different materials with the same ID.

<!-- doctest: skip -->
```python
geometry = yamc.Geometry([pipe_cell, water_cell, void_cell])
```

### Fusion geometries

A blanket module, a tokamak, a stellarator and a lattice, from these materials:

```python
tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
eurofer = yamc.Material(
    composition={"Fe": 0.89, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "C": 0.001},
    density=7.78, fraction_type="mass", name="eurofer",
)
helium = yamc.Material(composition={"He4": 1.0}, density=8e-3, name="helium")
breeder = yamc.Material(composition={"Pb": 0.83, "Li": 0.17}, density=9.4, name="lithium lead")
```

#### Blanket module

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

#### Tokamak

<!-- run-online: tokamak -->

A ``TokamakShape`` describes a plasma's cross section, ``FluxSurface`` turns it
into a surface and ``OffsetSurface`` makes a surface a fixed distance outside
another (see [Plasma and formula surfaces](#plasma-and-formula-surfaces)), so
the first wall, blanket and vessel follow the plasma exactly. The same shape
drives the [tokamak plasma source](sources.md#parametric-tokamak-plasma-source),
so the source and the first wall fit each other.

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
vessel_back = yamc.OffsetSurface(plasma, 87.0)
world = yamc.Sphere(radius=1400.0, boundary="vacuum")
tokamak = yamc.Geometry(
    [
        yamc.Cell(region=plasma.below, name="plasma"),
        yamc.Cell(region=plasma.above & first_wall_front.below, name="scrape-off layer"),
        yamc.Cell(region=first_wall_front.above & first_wall_back.below, material=tungsten, name="first wall"),
        yamc.Cell(region=first_wall_back.above & blanket_back.below, material=breeder, name="blanket"),
        yamc.Cell(region=blanket_back.above & vessel_back.below, material=eurofer, name="vessel"),
        yamc.Cell(region=vessel_back.above & world.below, name="outside"),
    ]
)
tokamak.plot(basis="xz", width=(2800.0, 1400.0), color_by="material").to_png("tokamak_by_material.png")
```

![Tokamak slice coloured by material](geometry/tokamak_by_material.png)

#### Stellarator

The same for a stellarator: a ``StellaratorShape`` from Fourier-Zernike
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

#### Gyroid lattice

An ``ImplicitSurface`` makes shapes no primitive describes. Here the steel of a module is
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


### Bodies

A ``Body`` is geometry with its own local frame, placed inside a *host
cell*: either a list of cells (a CSG universe) or a ``MeshGeometry`` (a CAD
body). The placed body overlays its host. A point inside one of the body's
cells belongs to that cell; anywhere else inside the host region belongs to
the host, whose own ``material`` fills the space around the body. No region
has to be cut to make room for it.

<!-- doctest: skip -->
```python
steel = yamc.Material(composition={"Fe": 1.0}, density=7.874, name="steel")
air = yamc.Material(composition={"N": 0.78, "O": 0.22}, density=0.0012, name="air")

# The plug in its own frame: a steel core in a shell, centred on the origin
core = yamc.Sphere(radius=20.0)
shell = yamc.Sphere(radius=30.0)
plug = yamc.Body(
    name="port plug",
    cells=[
        yamc.Cell(region=core.below, material=steel, name="plug core"),
        yamc.Cell(region=core.above & shell.below, material=steel, name="plug shell"),
    ],
    translation=(0.0, 0.0, 150.0),   # cm, in the host's frame
    rotation=(0.0, 0.0, 30.0),       # degrees about x, then y, then z
)

# The hall hosts the plug; its air fills the space around it
wall = yamc.Sphere(radius=500.0, boundary="vacuum")
hall = yamc.Cell(region=wall.below, material=air, name="hall", bodies=[plug])
geometry = yamc.Geometry([hall])
```

| Argument | Meaning |
|---|---|
| ``name`` | Optional name, unique within a geometry. A body is moved between configurations by its name. A mesh body's cells are named ``"name/volume"`` (after the host cell when the body has no name). |
| ``cells`` | The body's cells, in its own frame. Give them to the body only, not to the ``Geometry`` too. |
| ``mesh`` | A ``MeshGeometry`` instead of ``cells``. Its volumes keep their materials; it must not set an implicit complement material (the host's material is the complement). |
| ``translation`` | ``(x, y, z)`` placement in the host's frame, cm. Default ``(0, 0, 0)``. |
| ``rotation`` | ``(rx, ry, rz)`` degrees about the x, then y, then z axes, applied before the translation. Default none. |
| ``allow_clipping`` | Let the body protrude past its host; the host's surfaces clip it. Default ``False``, which refuses a protruding body. A clipped body's cells, and materials held only by them, have no volume until ``Geometry.calculate_volume`` estimates the clipped one (``simulate_decay_photons`` estimates it itself). |

A host may hold several bodies (``Cell(bodies=[a, b])``). The geometry
checks, when it is built:

- each body lies inside its host (every vertex of a mesh body, and a grid of
  points inside a CSG body), unless ``allow_clipping``;
- bodies sharing a host do not overlap (exactly when their bounding boxes
  are apart, else by a grid of points);
- every cell of a CSG body is bounded, and its surfaces transmit (no vacuum
  or reflective boundary: the host's surfaces bound the problem) and belong
  to that body alone (a surface lives in one frame);
- bodies do not nest: a body's cells cannot host bodies themselves.

The body's cells join the geometry as ordinary cells: ``geometry.cells``
lists them after the cells given to the ``Geometry``, and a ``Tally`` filters
on them with the same ``Cell`` objects. ``Cell.calculate_volume`` on a host
estimates the space around its bodies, which is what its material fills.

Bodies need surface tracking (the default ``tracking_mode``) and run on the
CPU. A model with bodies cannot be written to JSON and read back: bodies are
saved as a fingerprint only.

A body can move or be taken out between the steps of an irradiation and
cooling schedule, with its activation going with it: ``Pulse(layout=...)``
and ``Cooldown(layout=...)`` place it by name for
``yamc.simulate_decay_photons``. See
[A machine that changes between steps](simulate_decay_photons.md#a-machine-that-changes-between-steps).

#### Bodies and universes

A CSG body is close to a *universe*, as Monte Carlo codes made for fission
cores use them: cells in their own
frame, translated and rotated into a cell of the model. The difference is
what happens to the cell it goes into.

| | Universe | YAMC body |
|---|---|---|
| The cell it goes into | is *filled*: it holds the universe and no material of its own | *hosts* it: its own material fills the space around the body |
| Making room | the universe must cover the whole cell, so the space around a component is a cell of the universe too | none: the body overlays the host, no region is cut |
| Too big for the cell | silently clipped by the cell | refused, unless ``allow_clipping`` |
| Several in one cell | one fill per cell | many bodies per host, checked not to overlap |
| CAD | a separate DAGMC universe | a ``MeshGeometry`` body in a CSG host |
| Moving between steps | a new geometry for each step | a named body moves, or is taken out, between the steps of a decay photon schedule, its activation going with it |
| Nesting and lattices | universes nest, and lattices repeat them | one level, no lattices |

Universes were made for fission cores: a pin in an assembly in a core, the
same parts repeated thousands of times in lattices, each filling its cell
completely. A fusion model is the other way round. It is a few large, distinct
components (a port plug, a blanket module, a diagnostic, a magnet) in large
spaces (a hall, a port, a vacuum vessel) that already have a material. That is
exactly what a body is for:

- a component is dropped into a space, and the space keeps its material
  around it, so no hole is cut by hand and no cell is made just to hold the
  space around the component;
- a CAD component sits inside a CSG building or port, with no separate mesh
  of the space around it;
- a mistake in placement is an error, not a silently clipped part;
- maintenance is modelled directly. A port plug pulled out, or a cask moved
  into the hall, is a body moved between the steps of a schedule, so one
  model gives the dose rate before and after
  (see [A machine that changes between steps](simulate_decay_photons.md#a-machine-that-changes-between-steps)).

What bodies leave out is what fusion models seldom need: deep nesting and
lattices of identical parts.

#### Point lookup and voxel data

Geometry can be inspected without transporting particles or loading nuclear
data. Point lookup returns `None` outside all cells:

```python
import numpy as np

point_cell = geometry.find_cell(0.0, 0.0, 0.0)
if point_cell is not None:
    print(point_cell.id, point_cell.name)
voxels = geometry.voxelize(
    lower_left=(-10.0, -10.0, -10.0), spacing=(1.0, 1.0, 1.0),
    shape=(20, 20, 20),
)
cell_grid = np.asarray(voxels.cell_ids).reshape(20, 20, 20)
material_grid = np.asarray(voxels.material_ids).reshape(20, 20, 20)
```

The requested shape is `(nx, ny, nz)`, while flat voxel arrays reshape in
`(nz, ny, nx)` C order. A cell ID of `-1` means no cell was found. These are
sampled geometry labels, not transport tally values.

### Plotting

The interactive plot renders in Jupyter notebooks and can be saved as HTML (with pan/zoom/slice controls) or PNG. ``Cell`` and ``Region`` objects also support ``.plot()``.

<!-- doctest: skip -->
```python
plot = geometry.plot(basis="xz", color_by="material", outline="cell")
plot.to_html("geometry.html")   # interactive HTML
plot.to_png("geometry.png")     # static image
png = plot.to_png()             # or the bytes, with no file

# Also works on individual cells and regions
plot = cell.plot(basis="xz")
plot = region.plot(basis="xz")
```

``resolution`` is the slice's pixel budget, 400,000 by default (about 630
pixels square), or an explicit ``(h, v)``. ``color_by="material"`` gives every
cell of a material the material's colour, whether the cell is CSG or a mesh
volume of a CAD body; ``"cell"`` (the default) gives each cell its own. A
colour comes from the id alone, so a material or cell has the same colour in
every plot, and void is light grey. ``colors={id: "#rrggbb"}`` overrides it.
The PNG has a legend beside the slice naming each material or cell shown (by
its ``name``, or ``Material 3`` / ``Cell 3`` without one); the interactive
viewer has the same legend, where a click on a swatch changes the colour.

The [tokamak](#tokamak) by cell shows the plasma, the scrape-off layer and the
outside in three colours; by material they are all void, one colour:

```python
for color_by in ("cell", "material"):
    tokamak.plot(basis="xz", width=(2800.0, 1400.0), color_by=color_by).to_png(f"tokamak_by_{color_by}.png")
```

| By cell | By material |
| --- | --- |
| ![Tokamak slice coloured by cell](geometry/tokamak_by_cell.png) | ![Tokamak slice coloured by material](geometry/tokamak_by_material.png) |

The geometry viewer below is rendered live when the docs are built (drag to pan, scroll to zoom):

```python exec="1" html="1"
import html
import yamc

steel = yamc.Material(composition={"Fe": 1.0}, density=7.874, name="steel")
water = yamc.Material(composition={"H2O": 1.0}, density=1.0, name="water")
inner, outer = yamc.Cylinder(axis="z", radius=2.0), yamc.Cylinder(axis="z", radius=8.0)
bottom, top = yamc.Plane(axis="z", offset=-12.0), yamc.Plane(axis="z", offset=12.0)
box = (
    yamc.Plane(axis="x", offset=-15.0, boundary="vacuum").above
    & yamc.Plane(axis="x", offset=15.0, boundary="vacuum").below
    & yamc.Plane(axis="y", offset=-15.0, boundary="vacuum").above
    & yamc.Plane(axis="y", offset=15.0, boundary="vacuum").below
    & yamc.Plane(axis="z", offset=-15.0, boundary="vacuum").above
    & yamc.Plane(axis="z", offset=15.0, boundary="vacuum").below
)
pipe = yamc.Cell(region=inner.above & outer.below & bottom.above & top.below, material=steel, name="pipe")
coolant = yamc.Cell(region=inner.below & bottom.above & top.below, material=water, name="coolant")
void = yamc.Cell(region=box & ~(outer.below & bottom.above & top.below), name="void")
geometry = yamc.Geometry([pipe, coolant, void])

doc = geometry.plot(basis="xz", color_by="material", outline="cell")._repr_html_()
print(f'<iframe srcdoc="{html.escape(doc, quote=True)}" width="100%" height="520" style="border:1px solid #ddd;border-radius:4px"></iframe>')
```


For manual control with matplotlib, use ``sample_slice()`` (the figure below is rendered live when the docs are built):

```python exec="1" html="1" source="above"
import numpy as np
import matplotlib.pyplot as plt
import yamc

# Steel pipe + water coolant inside a vacuum box
steel = yamc.Material(composition={"Fe": 1.0}, density=7.874, name="steel")
water = yamc.Material(composition={"H2O": 1.0}, density=1.0, name="water")
inner_cyl, outer_cyl = yamc.Cylinder(axis="z", radius=2.0), yamc.Cylinder(axis="z", radius=8.0)
bottom, top = yamc.Plane(axis="z", offset=-12.0), yamc.Plane(axis="z", offset=12.0)
box = (yamc.Plane(axis="x", offset=-15.0, boundary="vacuum").above & yamc.Plane(axis="x", offset=15.0, boundary="vacuum").below
       & yamc.Plane(axis="y", offset=-15.0, boundary="vacuum").above & yamc.Plane(axis="y", offset=15.0, boundary="vacuum").below
       & yamc.Plane(axis="z", offset=-15.0, boundary="vacuum").above & yamc.Plane(axis="z", offset=15.0, boundary="vacuum").below)
pipe = yamc.Cell(region=inner_cyl.above & outer_cyl.below & bottom.above & top.below, material=steel, name="pipe")
coolant = yamc.Cell(region=inner_cyl.below & bottom.above & top.below, material=water, name="coolant")
void = yamc.Cell(region=box & ~(outer_cyl.below & bottom.above & top.below), name="void")
geometry = yamc.Geometry([pipe, coolant, void])

slice_data = geometry.sample_slice(basis="xz", resolution=(400, 400))
cell_ids = np.array(slice_data.cell_ids).reshape(400, 400)

fig, ax = plt.subplots()
ax.imshow(cell_ids, extent=slice_data.extent, origin="lower", cmap="Set2")
ax.set_xlabel("x [cm]")
ax.set_ylabel("z [cm]")
ax.set_title("CSG geometry slice (xz)")

from io import StringIO as _S
_b = _S(); plt.savefig(_b, format="svg", bbox_inches="tight"); print(_b.getvalue())
```

### VTK-HDF geometry export

Geometry can be exported to VTK-HDF ImageData files for visualization in [ParaView](https://www.paraview.org/). ``Cell`` and ``Region`` objects also support ``to_vtkhdf()``.

<!-- doctest: skip -->
```python
geometry.to_vtkhdf("geometry.vtkhdf", resolution=10000)
cell.to_vtkhdf("cell.vtkhdf")
region.to_vtkhdf("region.vtkhdf")
```

The viewer below is rendered live when these docs are built: it voxelizes the steel-pipe-and-water geometry to ``geometry.vtkhdf``, reads it back, and shows it cut in half so the material regions are visible, coloured by ``material_id`` (drag to rotate, scroll to zoom).

```python exec="1" html="1"
import html

import pyvista as pv
from vtkmodules.vtkIOHDF import vtkHDFReader

import yamc

pv.OFF_SCREEN = True
steel = yamc.Material(composition={"Fe": 1.0}, density=7.874, name="steel")
water = yamc.Material(composition={"H2O": 1.0}, density=1.0, name="water")
inner, outer = yamc.Cylinder(axis="z", radius=2.0), yamc.Cylinder(axis="z", radius=8.0)
bottom, top = yamc.Plane(axis="z", offset=-12.0), yamc.Plane(axis="z", offset=12.0)
box = (
    yamc.Plane(axis="x", offset=-15.0, boundary="vacuum").above
    & yamc.Plane(axis="x", offset=15.0, boundary="vacuum").below
    & yamc.Plane(axis="y", offset=-15.0, boundary="vacuum").above
    & yamc.Plane(axis="y", offset=15.0, boundary="vacuum").below
    & yamc.Plane(axis="z", offset=-15.0, boundary="vacuum").above
    & yamc.Plane(axis="z", offset=15.0, boundary="vacuum").below
)
pipe = yamc.Cell(region=inner.above & outer.below & bottom.above & top.below, material=steel, name="pipe")
coolant = yamc.Cell(region=inner.below & bottom.above & top.below, material=water, name="coolant")
void = yamc.Cell(region=box & ~(outer.below & bottom.above & top.below), name="void")
geometry = yamc.Geometry([pipe, coolant, void])
geometry.to_vtkhdf("geometry.vtkhdf", resolution=300000)

reader = vtkHDFReader()
reader.SetFileName("geometry.vtkhdf")
reader.Update()
grid = pv.wrap(reader.GetOutput())
solid = grid.threshold(-0.5, scalars="material_id").clip(normal="x")  # drop void, cut in half

plotter = pv.Plotter(window_size=(760, 560))
plotter.add_mesh(solid, scalars="material_id", cmap="Set2", show_scalar_bar=False)
plotter.add_axes()
plotter.camera_position = "iso"

doc = plotter.export_html(filename=None).read()
print(
    f'<iframe srcdoc="{html.escape(doc, quote=True)}" width="100%" height="580" '
    'style="border:1px solid #ddd;border-radius:4px"></iframe>'
)
```


PyVista reads the same file in Python, here the [tokamak](#tokamak) cut in half:

```python
import pyvista as pv
from vtkmodules.vtkIOHDF import vtkHDFReader

tokamak.to_vtkhdf("tokamak.vtkhdf", resolution=3_000_000)

reader = vtkHDFReader()
reader.SetFileName("tokamak.vtkhdf")
reader.Update()
grid = pv.wrap(reader.GetOutput())
solid = grid.threshold(-0.5, scalars="material_id").clip(normal="y")

plotter = pv.Plotter(off_screen=True, window_size=[900, 600])
plotter.add_mesh(solid, scalars="material_id", cmap="Set2", show_scalar_bar=False)
plotter.camera_position = [(1800, 3200, 1600), (0, 0, 0), (0, 0, 1)]
plotter.screenshot("tokamak_3d.png")
```

![The tokamak geometry in 3D, cut in half](geometry/tokamak_3d.png)

### Volume calculation

A cell whose region has a provable closed form gets its exact volume when it
is built, with no sampling, unless it hosts bodies or is a cell of one. Proven shapes are the inside of a sphere or torus,
a cylinder or cone closed by planes across its axis, any bounded polyhedron of
planes, and unions, intersections and differences of these where one provably
holds or misses the others: spherical, cylindrical and toroidal shells, pipes,
and a block with holes inside it. A geometry also gives a material with no
volume the total of its cells' volumes once every one of them is known, so a
transmutable material in such cells needs no volume calculation.

<!-- doctest: skip -->
```python
outer = yamc.Cylinder(axis="z", radius=3.0)
inner = yamc.Cylinder(axis="z", radius=2.0)
pipe = yamc.Cell(
    region=outer.below & inner.above
    & yamc.Plane(axis="z", offset=0.0).above & yamc.Plane(axis="z", offset=5.0).below
)
print(pipe.volume)  # pi (3^2 - 2^2) 5 = 78.54 cm^3
```

Any other cell is left without a volume, and ``calculate_volume`` estimates
it by sampling random points and checking which cell contains each one. For a
cell with an exact volume it returns that, with ``standard_deviation`` 0 and
``stop_reason`` ``"analytical"``; ``Geometry.calculate_volume`` samples only the
cells without one, and nothing when every cell is exact.

<!-- doctest: skip -->
```python
# Single cell
result = cell.calculate_volume(samples=1_000_000)
print(f"Volume: {result.volume:.2f} +/- {result.standard_deviation:.2f} cm^3")

# All cells in geometry
volumes = geometry.calculate_volume(samples_per_cell=1_000_000)
for cell_id, result in volumes.items():
    print(f"Cell {cell_id}: {result.volume:.2f} cm^3")

# Every cell to 0.5%, or ten minutes, whichever comes first
volumes = geometry.calculate_volume(relative_error=0.005, max_runtime=(10, "min"))
```

The run stops on ``samples`` (``samples_per_cell`` on a geometry),
``max_runtime`` or ``relative_error``, whichever is met first, and with none
of them takes 100,000 samples per volume. Each ``VolumeResult`` says why it
stopped (``stop_reason``) and how many points it took (``samples``). A
geometry samples each cell either in the whole box, where one point serves
every cell, or in the cell's own bounding box, where a small cell is hit far
more often; the split is chosen from the box volumes. A cell no sample lands
in reports a volume of 0 with ``stop_reason="no_hits"`` and, as ``standard_deviation``,
the 95% upper bound on its volume (3 / samples of its box); with only a
``relative_error``, such a cell stops after 100,000 samples. The result does
not depend on the number of threads, so a run stopped by a count or a
precision target is reproducible; one stopped by ``max_runtime`` is not. A
cell sampled in its own box is seeded from its id, so its volume does not
change when other cells do.

Volume calculation assumes cells do not overlap: a point in two cells counts
for the first one found. ``Geometry.check_overlaps`` looks for overlapping
cells, and for gaps inside the vacuum boundary that no cell holds. It tests
each sampled point against every cell that could hold it, in the geometry's
box and in each cell's own box, so an overlap with a small cell is found too.
When every cell and the space inside the vacuum boundary have exact volumes,
it compares their sums first and samples only if they differ. "No overlaps"
means none larger than ``missed_volume`` was seen.

<!-- doctest: skip -->
```python
report = geometry.check_overlaps()  # or samples=..., max_runtime=...
for overlap in report.overlaps:
    print(f"cells {overlap.cell_ids} share {overlap.volume:.3g} cm^3")
print(report.gap_volume, report.missed_volume, report.stop_reason)
```

Meshed geometries do not need stochastic volume calculation. Each volume's
size is computed analytically (via the divergence theorem over its bounding
triangles) when the mesh is loaded, and is available as
``MeshGeometry.volume_measures``.

<!-- doctest: skip -->
```python
mesh_geom = yamc.MeshGeometry.from_arrow("geometry.arrow", materials={"fuel": fuel})

for name, vol in zip(mesh_geom.volume_names, mesh_geom.volume_measures):
    print(f"{name}: {vol:.2f} cm^3")
```

``MeshGeometry.calculate_volume()`` takes no arguments and returns the same
dict-of-VolumeResult shape as ``Geometry.calculate_volume()``, with the exact
values (``standard_deviation=0``).

<!-- doctest: skip -->
```python
volumes = mesh_geom.calculate_volume()
for vol_id, result in volumes.items():
    print(f"Volume {vol_id}: {result.volume:.2f} cm^3 (exact)")
```


## CAD Geometry

YAMC meshes CAD itself. ``MeshGeometry.from_step`` reads a STEP file, and ``MeshGeometry.from_cadquery`` takes a [CadQuery](https://cadquery.readthedocs.io/) assembly. Both read and imprint with [springrep](https://github.com/springcraft-ai/springrep), the CAD kernel built into yamc, and mesh with yamc's own mesher, so every install has them, the Pyodide build included. CadQuery is needed only to build an assembly in Python.

The CAD should be clean and watertight so that it meshes correctly and works in particle transport. Avoid gaps, overlaps and self-intersections between solids; they cause meshing failures or lost or double-counted particles.

### A STEP file

A STEP file from any CAD tool goes straight to ``from_step``. Its length unit is read from the file. The volumes are named after the products holding each solid (``material_tags="step_names"``, the default), the assembly instances placing them (``"step_instances"``), or the materials the file gives them (``"step_materials"``):

<!-- doctest: skip -->
```python
geometry = yamc.MeshGeometry.from_step(
    "reactor.step",
    materials={"breeder": breeder, "steel": steel},
    material_tags="step_materials",
)
```

### Defining geometry in CadQuery

```python
import cadquery as cq

sphere = cq.Workplane("XY").sphere(10.0)
box = cq.Workplane("XY").box(30, 30, 30).cut(sphere)  # cut, so no point is in two solids

assembly = cq.Assembly()
assembly.add(sphere, name="fuel", color=cq.Color("red"))
assembly.add(box, name="moderator", color=cq.Color("blue"))
```

### Meshing

``MeshGeometry.from_cadquery`` has CadQuery write the assembly to STEP, then
imprints its solids so that touching solids share their contact faces, meshes
every face once with [transport-mesher](https://github.com/fusion-energy/transport-mesher),
optionally fills volumes with tetrahedra, and returns the geometry, ready for transport. The
materials are keyed by the assembly's part names.

STEP export cannot write offset curves, such as ``offset2D`` makes from a spline,
so YAMC turns parts that have them into splines, within 1e-6 of the units they are
drawn in.

<!-- doctest: skip -->
```python
import yamc

fuel = yamc.Material(composition={"U235": 0.05, "U238": 0.95}, density=19.1)
moderator = yamc.Material(composition={"H2O": 1.0}, density=1.0)
materials = {"fuel": fuel, "moderator": moderator}

# Surface-only mesh, at the default tolerances (0.5 cm and 0.2 rad)
geometry = yamc.MeshGeometry.from_cadquery(assembly, materials)

# Finer facets on curved surfaces
geometry = yamc.MeshGeometry.from_cadquery(
    assembly, materials, tolerance=0.1, angular_tolerance=0.1
)

# Per-solid tolerances, keyed by material tag
geometry = yamc.MeshGeometry.from_cadquery(
    assembly, materials, tolerance={"fuel": 0.01, "moderator": 0.5}
)

# Tets in selected volumes, about 2 cm on a side
geometry = yamc.MeshGeometry.from_cadquery(
    assembly, materials, tet_volumes=["fuel"], target_edge_length=2.0
)

# or a size per volume; a volume left out of the dict takes a tenth of its
# bounding-box diagonal, as it does with no target_edge_length at all
geometry = yamc.MeshGeometry.from_cadquery(
    assembly, materials, tet_volumes=["fuel", "moderator"], target_edge_length={"fuel": 2.0}
)

# or tets added to a surface mesh afterwards (a new geometry; this one is unchanged)
geometry = geometry.add_tets(["moderator"], target_edge_length={"moderator": 4.0})
```

The tets of neighbouring volumes meet face to face on the surfaces they share,
and their outer faces are exactly the surface triangles transport tracks
against. ``geometry.mesh_report`` says what the mesher did, including what it
repaired to make the tets conformal.

A volume the tet mesher cannot fill conformally is refused rather than
returned with tets that leave its surface. Before refusing, the mesher tries
again with the volume's surface refined. A surface it shares with another
volume is refined for both, so their tets still meet. ``from_cadquery`` and
``add_tets`` then raise ``RuntimeError`` naming the volume, how many faces of
its tets lie off its surface, and what the mesher could not recover (usually
boundary edges along long, thin triangles or nearly coplanar faces, with
their lengths and fold angles). To mesh the rest, leave that volume out of
``tet_volumes`` (or out of the volumes given to ``add_tets``) so it stays
surface-only, or try another ``target_edge_length`` or a finer ``tolerance``
for it.

In a wall much thinner than ``target_edge_length`` the edges are made shorter, to
about six times its thickness, as the tets there would be flat otherwise. That
takes more tets, so it stops at a tenth of ``target_edge_length``, or sooner in a
large model. A ``UserWarning`` names the volumes whose walls are too thin even so.

The mesher prints nothing as it works. Set the ``YAMC_MESH_VERBOSE`` environment
variable to see its progress (candidate points, filters, improvement passes
and timings) on stderr, and ``YAMT_VERBOSE`` to have the SIMD instruction set
the tracker uses printed when the first mesh is built.

The volumes are named after the assembly's parts. ``material_tags="assembly_materials"`` names them by each part's ``cq.Material`` instead, and a list gives a tag per part. The materials come from the assembly, not from the STEP file CadQuery writes, since its writer drops the material of a part made by a cut, a hole or a fillet.

``tolerance`` (chordal deflection, cm, default 0.5) and ``angular_tolerance`` (radians, default 0.2, about 11.5 degrees) each take one number for every solid, or a dict keyed by material tag (every solid with that tag) or by 1-based solid ID. Solids the dict does not name take the default. A surface two solids share is meshed at the finer of their two values, and an edge at the finest of its faces', so the mesh stays watertight. A solid whose curved faces end up at different values is meshed no coarser than a fiftieth of 3V/A, so its own facets cannot sag through a thin wall toward its finer ones. On curved surfaces the angular tolerance is what limits how far the facets sag from the CAD, so it is the one to tighten for a thin curved wall.

Every edge is sampled once, for all the faces on it, within both tolerances. A plane is triangulated from its edges alone. A curved face is triangulated from its edges and a grid of points in its parameter plane, spaced so that no edge of the mesh turns the surface's normal by more than the angle or strays from it by more than the deflection, worked out from the surface's curvature along each parameter. A direction the surface is straight in, as along a cylinder, gets no grid lines. Facets lie inside a curved surface, so a mesh of a curved solid is slightly smaller than the CAD; keeping each face's volume by moving its vertices off the CAD waits for springrep to measure the volume a face encloses.

``from_cadquery`` and ``from_step`` check the result against the CAD (``fidelity_check=True``, the default) and raise ``MeshFidelityError`` for a mesh whose face areas or solid volumes are far from the exact ones springrep measures on the CAD, for a solid whose surface is open, for a solid that has collapsed (its mesh encloses less than 1% of its CAD volume), or for one whose own surface crosses itself. The last happens when a wall thinner than its facets' sag is meshed at a loose angular tolerance: its two faces cut through each other over a strip, the volume hardly changes, and particles crossing the strip meet the boundary in the wrong order. The error names each such solid, where the crossing is and the angular tolerance to tighten.

Before the checks run, every facet is compared with the CAD surface it approximates: one that faces against the surface's normal at its centroid and at all three of its vertices has folded over, which a coarse mesh of a tight spline bend can do. A few folds barely move an area or a volume, and transport crosses them without losing a particle, so the tallies would be wrong without a sign. Every face with a folded facet is meshed again at half its chordal and angular tolerances, up to four times. That is a fixed number of rounds, so the same inputs always give the same mesh. A solid whose facets still fold after that is refused, with the faces named and the tolerances they reached. ``fidelity_check=False`` skips the checks, but not the remeshing.

Two solids that overlap in the CAD deeper than twice the larger ``tolerance`` of the two, more than their facetings explain, raise ``OverlappingSolidsError``. The imprint shares the surfaces where solids coincide, but does not split solids whose surfaces cross, so such an overlap is in the CAD: transport would give it to whichever solid a particle was already in, and lose no particles to show it. ``overlaps="ignore"`` skips the check.

``threads`` (all of them by default) sets how many threads meshing uses, from the face meshing to the overlap checks and tet meshing. The mesh is the same on any number of threads.

#### A blanket module in CAD

A module with rounded edges and four coolant pipes through its breeder, with the
[materials above](#fusion-geometries):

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
```

![CAD blanket module](geometry/cad_module.png)

#### A CAD module in a CSG model

As a [body](#bodies) inside a CSG cell, the detailed part is CAD and the rest
of the model stays CSG. The module above sits in front of a CSG shield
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

### Meshing without imprinting

Imprinting merges the surfaces where solids touch, so the mesh is conformal
across them. It is also the slow part of meshing a large assembly, and it
rejects CAD that will not imprint cleanly. ``imprint=False`` skips it and
meshes every solid on its own:

<!-- doctest: skip -->
```python
geometry = yamc.MeshGeometry.from_cadquery(
    assembly, materials, imprint=False, contact_tolerance=0.05
)
```

Touching solids then meet along two separately faceted surfaces that may
overlap or leave a thin gap. ``MeshGeometry`` tracks such a mesh
discontinuously: a particle leaving one solid is placed in whichever touching
solid contains it, instead of being read off a shared surface. Solids closer
than ``contact_tolerance`` count as touching, so an overlap or a gap thinner
than it is crossed straight into the next solid, with an overlap staying with
the solid the particle was already in. A gap that is in the CAD stays a gap
whatever the tolerance: the pair is checked against the CAD and recorded as
separated. ``contact_tolerance`` defaults to twice ``tolerance`` (with
per-solid values, twice the largest), which covers the slivers that two
facetings of one CAD surface leave between them; raise it to accept sloppier
CAD.

Two solids overlapping deeper than ``contact_tolerance``, or without it twice
the larger ``tolerance`` of the two, is an error by
default. ``overlaps="smaller_wins"`` gives each such overlap to the smaller
solid of the pair, wherever a particle arrives from, and takes the shared
volume off the larger one. ``overlaps="ignore"`` skips the check.

The mesh file records how it was made, and ``MeshGeometry`` reports it:

<!-- doctest: skip -->
```python
print(geometry.discontinuous)      # True for a mesh made without imprinting
print(geometry.contact_tolerance)  # cm; None for a mesh tracked conformally
```

An imprinted mesh is tracked discontinuously too where the imprint left solids
touching without a shared surface (two solids that meet only along a line, say,
whose facetings then cross near it). Shared surfaces still hand over by
topology, and a particle leaving a solid through a surface it does not share is
placed in whichever touching solid contains it. Loading says when it does this,
and uses the contact tolerance the file records or, without one, 1e-4 of the
mesh's diagonal. A mesh from another writer that does not record imprinting is
only warned about, since such solids could be a real overlap, which
discontinuous tracking would hide; pass ``contact_tolerance`` to track it
discontinuously.

### Saving and loading

<!-- doctest: skip -->
```python
# Arrow IPC, for MeshGeometry.from_arrow (materials are not saved)
geometry.to_arrow("geometry.arrow")
data = geometry.to_arrow()  # no path: the file's bytes, e.g. in Pyodide

# VTKHDF, for ParaView: triangles and tets with each cell's volume_id
geometry.to_vtkhdf("geometry.vtkhdf")
```

### A tet mesh from another code

A tet mesh from FEniCSx or any other mesher can be the geometry itself.
The volumes are the names in ``tet_materials``, and their surfaces are built
from the faces where the material changes, so a field on those tets (a
temperature or a density from a thermal or CFD solve) needs no mapping:

<!-- doctest: skip -->
```python
geometry = yamc.MeshGeometry.from_tets(
    vertices,        # [[x, y, z], ...] in cm
    tets,            # [[i, j, k, l], ...]
    tet_materials,   # ["breeder", "breeder", ..., "steel", ...]
    {"breeder": breeder, "steel": steel},
    graveyard_offset=10.0,
)
```

### MeshGeometry

``MeshGeometry.from_arrow`` loads a saved mesh, from a path or bytes, and assigns materials to each volume by name.

<!-- doctest: skip -->
```python
mesh_geom = yamc.MeshGeometry.from_arrow(
    "geometry.arrow",
    materials={
        "fuel": fuel,
        "moderator": moderator,
    },
)
```

The mesh file is a YAMC Arrow IPC mesh (``.arrow``); other meshers are supported by writing that format. A surface with the same volume on both sides is an internal face of that volume: it bounds nothing, and particles pass through it as if it were not there. The ``materials`` keys are volume names as ``mesh_geom.volume_names`` lists them: the part names (or tags) the CAD was meshed with, without a ``mat:`` prefix. A key that matches no volume raises ``ValueError``, which lists the volume names and suggests the nearest one:

```text
ValueError: 'geometry.arrow': materials keys match no volume: 'fual'. Volume names are: 'fuel', 'moderator'. Did you mean 'fuel' for 'fual'?
```

Volumes with no key are void, and are listed in one warning when the mesh is loaded:

```text
UserWarning: 1 named volume(s) have no entry in materials and are void: 'moderator'
```

Optional parameters control the vacuum boundary:

<!-- doctest: skip -->
```python
mesh_geom = yamc.MeshGeometry.from_arrow(
    "geometry.arrow",
    materials={"fuel": fuel},
    implicit_complement_material=None,  # void outside mesh
    graveyard_offset=10.0,              # vacuum shell 10 cm outside mesh
)
```

``contact_tolerance`` overrides the distance the file records and tracks the mesh discontinuously, even if it was written imprinted.

A whole-model ``MeshGeometry`` with no vacuum boundary (no ``graveyard_offset``
and no surface with a vacuum condition) is closed before transport: with a void
implicit complement it gets a vacuum box 10 cm outside the box holding the mesh
and the source (1,000 source sites sampled before transport), so a source in
front of a CAD part needs nothing set, and with
a material in the implicit complement the run is refused, since where the box
sits would decide how much of that material surrounds the model. Pass
``graveyard_offset`` to choose the margin. A mesh used as a body inside a CSG
cell is bounded by the CSG geometry and gets nothing added.

Properties:

<!-- doctest: skip -->
```python
print(mesh_geom.num_volumes)      # number of mesh volumes
print(mesh_geom.volume_names)     # material name per volume
print(mesh_geom.volume_measures)  # analytical volume per volume [cm^3]
```

A mesh with tet-meshed volumes also exposes the tets, for passing to another
code, tallying (``Tally(mesh=mesh_geom)``, see [Tallies](tallies.md)) or
setting per-tet fields: density factors, temperatures and materials (see
[Changing materials between runs](models.md#changing-materials-between-runs)):

<!-- doctest: skip -->
```python
vertices = mesh_geom.vertices              # [x, y, z] per vertex [cm]
tets = mesh_geom.tetrahedra                # four vertex indices per tet
tet_names = mesh_geom.tet_volume_names     # volume name of each tet, None outside every volume
tet_volumes = mesh_geom.tet_volumes        # cm3 per tet
mesh_geom.tet_density_factors = factors    # one per tet, read by the model each run
mesh_geom.tet_temperatures = temperatures  # K per tet, nan for the material's own
```

Plotting works the same as CSG geometry:

<!-- doctest: skip -->
```python
plot = mesh_geom.plot(basis="xz", color_by="material", outline="cell")
plot.to_html("mesh_geometry.html")
```

``MeshGeometry`` can be passed directly to ``Model()`` in place of a CSG ``Geometry``.


