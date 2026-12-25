# Visualisation gallery

*A gallery of one feature, each picture with the code that draws it. [Geometry](../geometry.md#plotting) explains every option used here, and the [Examples](../examples/index.md) put the features together into complete analyses.*

Looking at a model before running it catches most mistakes: a cell in the
wrong place, a material on the wrong cell, a source outside the plasma. This
page plots one tokamak model several ways: 2D slices from yamc, and the same
model in 3D through VTK-HDF files that ParaView or PyVista reads.

The model is the CSG tokamak from the [Geometry](geometry.md#csg-tokamak)
example, with its plasma source from [Sources](sources.md#tokamak-source):

```python
import yamc

shape = yamc.sources.TokamakShape(
    major_radius=906.0,
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_factor=0.44789,
)
tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
breeder = yamc.Material(composition={"Pb": 0.83, "Li": 0.17}, density=9.4, name="lithium lead")
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")

plasma = yamc.FluxSurface(shape)
first_wall_front = yamc.OffsetSurface(plasma, 15.0)
first_wall_back = yamc.OffsetSurface(plasma, 17.0)
blanket_back = yamc.OffsetSurface(plasma, 67.0)
vessel_back = yamc.OffsetSurface(plasma, 87.0)
world = yamc.Sphere(radius=1400.0, boundary="vacuum")
geometry = yamc.Geometry(
    [
        yamc.Cell(region=plasma.below, name="plasma"),
        yamc.Cell(region=plasma.above & first_wall_front.below, name="scrape-off layer"),
        yamc.Cell(region=first_wall_front.above & first_wall_back.below, material=tungsten, name="first wall"),
        yamc.Cell(region=first_wall_back.above & blanket_back.below, material=breeder, name="blanket"),
        yamc.Cell(region=blanket_back.above & vessel_back.below, material=steel, name="vessel"),
        yamc.Cell(region=vessel_back.above & world.below, name="outside"),
    ]
)
source = yamc.sources.tokamak_source(
    shape=shape,
    mode="H",
    ion_density_centre=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_pedestal=1.09e20,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6.0,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    pedestal_radius=0.8 * shape.minor_radius,
)
model = yamc.Model(geometry=geometry, source=source)
```

## 2D slice of a CSG geometry

``plot`` slices the geometry on a plane and colours it by cell or by
material, each with the same colour in every plot and named in the legend. In a Jupyter notebook the plot is interactive (pan, zoom, move the
slice); ``to_html`` saves that viewer and ``to_png`` a picture.

```python
for color_by in ("cell", "material"):
    plot = geometry.plot(basis="xz", width=(2800.0, 1400.0), color_by=color_by)
    plot.to_png(f"tokamak_by_{color_by}.png")
```

| By cell | By material |
| --- | --- |
| ![Tokamak slice coloured by cell](visualise/tokamak_by_cell.png) | ![Tokamak slice coloured by material](visualise/tokamak_by_material.png) |

By cell, the plasma, the scrape-off layer and the outside are three colours;
by material they are all void, one colour.

## 2D slice of a CAD and a hybrid geometry

A ``MeshGeometry`` meshed from CAD plots the same way, and so does a CSG
geometry with a CAD body filling one of its cells. A divertor-like cassette
from CadQuery, alone and then placed in a lower port cut through the
tokamak's wall layers under the plasma, as the fill of a CSG cell (built
with CadQuery, ``pip install cadquery``):

```python
import cadquery as cq

cassette_body = cq.Workplane("XZ").polyline([(-120, 0), (120, 0), (80, 80), (-80, 80)]).close().extrude(30, both=True)
target = cq.Workplane("XZ").center(0, 60).rect(120, 20).extrude(30, both=True)
assembly = cq.Assembly()
assembly.add(cassette_body.cut(target), name="cassette")
assembly.add(target, name="target")
cassette = yamc.MeshGeometry.from_cadquery(
    assembly, materials={"cassette": steel, "target": tungsten}
)
cassette.plot(basis="xz", color_by="material").to_png("cassette.png")

# a lower port through the wall layers, under the plasma, with the cassette in it
port = yamc.Cylinder(axis="z", x0=830.0, radius=130.0)
port_floor = yamc.Plane(axis="z", offset=-700.0)
in_port = port.below & port_floor.above & first_wall_front.above
hybrid = yamc.Geometry(
    [
        yamc.Cell(region=plasma.below, name="plasma"),
        yamc.Cell(region=plasma.above & first_wall_front.below, name="scrape-off layer"),
        yamc.Cell(region=first_wall_front.above & first_wall_back.below & ~in_port, material=tungsten),
        yamc.Cell(region=first_wall_back.above & blanket_back.below & ~in_port, material=breeder),
        yamc.Cell(region=blanket_back.above & vessel_back.below & ~in_port, material=steel),
        yamc.Cell(region=in_port, bodies=[yamc.Body(mesh=cassette, translation=(830.0, 0.0, -565.0))]),
        yamc.Cell(region=vessel_back.above & ~in_port & world.below),
    ]
)
hybrid.plot(basis="xz", origin=(830.0, 0.0, -500.0), width=(800.0, 600.0), color_by="material").to_png(
    "hybrid_cassette.png"
)
```

| CAD | Hybrid |
| --- | --- |
| ![CAD cassette](visualise/cassette.png) | ![The cassette in a CSG cell under the tokamak](visualise/hybrid_cassette.png) |

## Sources on a slice

A ``Model`` knows its sources, so its plot can draw birth sites on the slice:
``n_samples`` sources are sampled, and those within ``plane_tolerance`` of the
plane are drawn.

```python
model.plot(
    basis="xz", width=(2800.0, 1400.0), color_by="material", n_samples=200_000, plane_tolerance=20.0,
).to_png("tokamak_with_source.png")
```

![Plasma source birth sites on the tokamak slice](visualise/tokamak_with_source.png)

## In 3D

Geometry, sources and whole models write VTK-HDF files that
[ParaView](https://www.paraview.org/) opens. The geometry is voxelised, each
voxel carrying its cell and material ids, and a source becomes a cloud of
sampled birth sites:

```python
geometry.to_vtkhdf("tokamak_geometry.vtkhdf", resolution=3_000_000)
model.to_vtkhdf("tokamak.vtkhdf", resolution=400_000, samples=30_000)
```

``samples`` is the number of points in all. This plasma is 15,836 sources, and
each point comes from a source picked by its strength, as transport picks them,
so the cloud is densest where the emission peaks.

The same files in PyVista, the geometry cut in half to show inside:

```python
import pyvista as pv
from vtkmodules.vtkIOHDF import vtkHDFReader

reader = vtkHDFReader()
reader.SetFileName("tokamak_geometry.vtkhdf")
reader.Update()
grid = pv.wrap(reader.GetOutput())
solid = grid.threshold(-0.5, scalars="material_id").clip(normal="y")

plotter = pv.Plotter(off_screen=True, window_size=[900, 600])
plotter.add_mesh(solid, scalars="material_id", cmap="Set2", show_scalar_bar=False)
plotter.camera_position = [(1800, 3200, 1600), (0, 0, 0), (0, 0, 1)]
plotter.screenshot("tokamak_3d.png")
```

![The tokamak geometry in 3D, cut in half](visualise/tokamak_3d.png)
