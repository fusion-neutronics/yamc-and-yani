# Tritium breeding

The tritium breeding ratio (TBR) is the tritium made per source neutron. A
power plant needs it above 1, with margin for losses and decay. The model is
a spherical blanket of lithium lead behind a tungsten first wall, with a steel
shield behind it.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"

tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")


def lithium_lead(enrichment):
    """Pb-17Li with lithium enriched to ``enrichment`` percent Li6."""
    return yamc.Material(
        composition={"Pb": 0.83, "Li": yamc.enriched(0.17, target="Li6", percent=enrichment)},
        density=9.4,
        name="lithium lead",
    )


def blanket_geometry(breeder, thickness=50.0):
    """First wall, breeder and shield around a 50 cm plasma, and the breeder cell."""
    surfaces = [yamc.Sphere(radius=r) for r in (50.0, 52.0, 52.0 + thickness)]
    surfaces.append(yamc.Sphere(radius=72.0 + thickness, boundary="vacuum"))
    breeder_cell = yamc.Cell(region=surfaces[1].above & surfaces[2].below, material=breeder, name="blanket")
    geometry = yamc.Geometry(
        [
            yamc.Cell(region=surfaces[0].below, name="plasma"),
            yamc.Cell(region=surfaces[0].above & surfaces[1].below, material=tungsten),
            breeder_cell,
            yamc.Cell(region=surfaces[2].above & surfaces[3].below, material=steel),
        ]
    )
    return geometry, breeder_cell
```

## TBR on a material

``H3-production`` counts every reaction that makes a triton. Tallied on the
breeder material it gives the TBR directly. The run stops on its own once the
result passes the statistical checks:

```python
breeder = lithium_lead(90.0)
geometry, breeder_cell = blanket_geometry(breeder)
tbr = yamc.Tally(scores=["H3-production"], materials=breeder)
results = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[tbr]).simulate_transport()
print(f"TBR {results[tbr].mean[0]:.3f} +/- {results[tbr].standard_deviation[0]:.3f}")
```

```text
TBR 1.348 +/- 0.018
```

## TBR on a CSG cell and on a CAD volume

The same blanket, tallied on its CSG cell, and built in CAD and tallied on the
mesh volume. The two geometries agree to within their statistics (CAD needs
``pip install "yamc[cad]"``):

```python
import cadquery as cq

cell_tbr = yamc.Tally(scores=["H3-production"], cells=breeder_cell)
csg = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[cell_tbr]).simulate_transport()

spheres = [cq.Workplane("XY").sphere(r) for r in (50.0, 52.0, 102.0, 122.0)]
assembly = cq.Assembly()
for name, outer, inner in zip(["first wall", "blanket", "shield"], spheres[1:], spheres[:-1]):
    assembly.add(outer.cut(inner), name=name)
cad_geometry = yamc.MeshGeometry.from_cadquery(
    assembly, materials={"first wall": tungsten, "blanket": breeder, "shield": steel}
)
volume_tbr = yamc.Tally(scores=["H3-production"], materials=breeder)
cad = yamc.Model(geometry=cad_geometry, source=yamc.NeutronSource(), tallies=[volume_tbr]).simulate_transport()

for name, run, tally in [("CSG cell", csg, cell_tbr), ("CAD volume", cad, volume_tbr)]:
    print(f"{name}: TBR {run[tally].mean[0]:.3f} +/- {run[tally].standard_deviation[0]:.3f}")
```

```text
CSG cell: TBR 1.348 +/- 0.018
CAD volume: TBR 1.357 +/- 0.018
```

## TBR on a regular mesh and on a tet mesh

Where in the blanket the tritium is made, on a regular mesh and on the tets of
a tet-meshed CAD blanket:

```python
regular = yamc.Tally(
    scores=["H3-production"],
    mesh=yamc.RegularRectangularMesh.from_domain(geometry, shape=[61, 61, 61]),
)
results = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[regular]).simulate_transport(
    total_particles=1_000_000
)

tet_geometry = cad_geometry.add_tets(["blanket"], target_edge_length=8.0)
tet_tbr = yamc.Tally(scores=["H3-production"], mesh=tet_geometry)
tet_results = yamc.Model(geometry=tet_geometry, source=yamc.NeutronSource(), tallies=[tet_tbr]).simulate_transport(
    total_particles=1_000_000
)

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
xz = np.array(results[regular].to_numpy("mean"))[0, :, 30, :] / 4.0**3
# the steel makes a little tritium too, far below the breeder: show three decades
image = left.imshow(np.ma.masked_less(xz, xz.max() * 1e-3), extent=(-122, 122, -122, 122), origin="lower", norm="log")
left.set_xlabel("x [cm]")
left.set_ylabel("z [cm]")
fig.colorbar(image, ax=left, label="tritium per cm3 per source neutron")

centres = np.array(tet_geometry.vertices)[np.array(tet_geometry.tetrahedra)].mean(axis=1)
in_blanket = np.array([name == "blanket" for name in tet_geometry.tet_volume_names])
density = np.array(tet_results[tet_tbr].mean) / np.array(tet_geometry.tet_volumes)
right.semilogy(np.linalg.norm(centres[in_blanket], axis=1), density[in_blanket], ".", ms=2)
right.set_xlabel("distance from the source [cm]")
right.set_ylabel("tritium per cm3 per source neutron")
fig.savefig("tbr_mesh.png", dpi=100)
per_tet = np.array(tet_results[tet_tbr].mean)
front = np.linalg.norm(centres, axis=1) < 72.0
print(f"tet mesh total: {per_tet.sum():.3f}")
print(f"made in the front 20 cm of the 50 cm blanket: {per_tet[in_blanket & front].sum() / per_tet[in_blanket].sum():.0%}")
```

```text
tet mesh total: 1.335
made in the front 20 cm of the 50 cm blanket: 48%
```

![Tritium production on a regular mesh and in the tets of the blanket](tritium_breeding/tbr_mesh.png)

The tets' total is the blanket's TBR, to within the statistics of the cell
tally above. The density falls off with depth, by a factor of about 7 across
the blanket, so the front 20 cm makes about half the tritium. It turns up
again in the last few cm, where neutrons slowed down in the steel shield come
back and are caught by Li6.

## Enrichment and thickness study

Two design choices decide most of a blanket's TBR: how far the lithium is
enriched in Li6 and how thick the breeder is. Each point is one run, stopped
once its TBR is known to 1%:

```python
enrichments = [7.6, 30.0, 60.0, 90.0]
thicknesses = [20.0, 40.0, 60.0, 80.0, 100.0]
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for enrichment in enrichments:
    tbrs = []
    for thickness in thicknesses:
        breeder = lithium_lead(enrichment)
        geometry, _ = blanket_geometry(breeder, thickness)
        tally = yamc.Tally(scores=["H3-production"], materials=breeder, name="tbr")
        model = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[tally])
        model.convergence_targets = [yamc.ConvergenceTarget("relative_error", 0.01, tally="tbr")]
        tbrs.append(model.simulate_transport()[tally].mean[0])
    ax.plot(thicknesses, tbrs, "o-", label=f"{enrichment}% Li6")
ax.axhline(1.0, color="grey", lw=0.8)
ax.set_xlabel("breeder thickness [cm]")
ax.set_ylabel("TBR")
ax.legend()
fig.savefig("tbr_study.png", dpi=100)
```

![TBR against breeder thickness for four enrichments](tritium_breeding/tbr_study.png)

Enrichment matters most where the breeder is thin: at 20 cm, 90% Li6 breeds
four times as much tritium as natural lithium; at 1 m, 1.6 times. In this
sphere a natural lithium blanket needs about a metre to reach a TBR of one, and
a 90% enriched one about 30 cm.
