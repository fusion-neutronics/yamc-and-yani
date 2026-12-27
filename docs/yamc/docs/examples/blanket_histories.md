# What happens to a 14 MeV neutron in a blanket?

A tally gives averages. Following single particles shows what they hide: where a
neutron scatters, what it loses at each collision, and where the photons it makes
come from. The model is a spherical blanket around a 14.06 MeV point source: a
tungsten first wall, lithium lead, and a steel shield behind it. In which layer
does a neutron collide most, and which collisions take its energy?

**Uses:** ``capture_tracks`` and the tracks' DataFrame and VTK-HDF export
([Simulating transport](../simulate_transport.md#particle-tracking)), and
secondary photons ([Models](../models.md#photon-transport)).

## The model

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
breeder = yamc.Material(composition={"Pb": 0.83, "Li": 0.17}, density=9.4, name="lithium lead")
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")

plasma, first_wall, blanket, shield = (
    yamc.Sphere(radius=50.0),
    yamc.Sphere(radius=52.0),
    yamc.Sphere(radius=102.0),
    yamc.Sphere(radius=122.0, boundary="vacuum"),
)
geometry = yamc.Geometry(
    [
        yamc.Cell(region=plasma.below, name="plasma"),
        yamc.Cell(region=plasma.above & first_wall.below, material=tungsten, name="first wall"),
        yamc.Cell(region=first_wall.above & blanket.below, material=breeder, name="blanket"),
        yamc.Cell(region=blanket.above & shield.below, material=steel, name="shield"),
    ]
)
```

## Twenty neutrons

``capture_tracks`` records every event of the histories it names, here the
first 20. Tracks cost memory and time only for the histories captured.

```python
neutrons = yamc.Model(geometry=geometry, source=yamc.NeutronSource())
tracks = neutrons.simulate_transport(total_particles=20, capture_tracks=20).tracks

outline = geometry.sample_slice(basis="xz", resolution=(600, 600))
edges = np.where(np.array(outline.edges("cell")), 1.0, np.nan)


def plot_tracks(tracks, filename):
    """The tracks projected onto the xz plane, over the geometry's outline."""
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    ax.imshow(edges, extent=outline.extent, origin="lower", cmap="gray", interpolation="nearest")
    colours = {"neutron": "tab:blue", "photon": "tab:orange"}
    for track in tracks.tracks:
        x = [event.x for event in track.events]
        z = [event.z for event in track.events]
        ax.plot(x, z, lw=0.6, color=colours[track.particle_type])
    for particle, colour in colours.items():
        ax.plot([], [], color=colour, label=particle)
    ax.legend(loc="upper right")
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("z [cm]")
    fig.savefig(filename, dpi=100)


plot_tracks(tracks, "neutron_tracks.png")
```

![Twenty neutron histories in the blanket](blanket_histories/neutron_tracks.png)

Each line runs straight from one event to the next: across the empty plasma
region, then a random walk through the blanket, ending where the neutron is
absorbed or leaks out.

## The photons they make

With ``transport_secondary_photons=True`` the photons that collisions make are
followed too, and recorded in the same history. ``particle_type`` tells them
apart, and ``parent_id`` points each photon back to the particle that made it:

```python
coupled = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), transport_secondary_photons=True)
coupled_tracks = coupled.simulate_transport(total_particles=5, capture_tracks=5).tracks
plot_tracks(coupled_tracks, "coupled_tracks.png")

tracks_by_id = {(track.history, track.particle_id): track for track in coupled_tracks.tracks}
for track in coupled_tracks.tracks:
    if track.parent_id is None or track.particle_type != "photon" or track.history != 0:
        continue
    birth = track.events[0]
    parent = tracks_by_id[(track.history, track.parent_id)]
    if parent.particle_type == "neutron":
        made_at = next(e for e in parent.events if np.allclose(e.position, birth.position) and e.nuclide)
        print(f"{birth.energy_out / 1e6:.2f} MeV photon from MT {birth.reaction_mt} on {made_at.nuclide}")
```

```text
1.67 MeV photon from MT 102 on Cr53
0.57 MeV photon from MT 51 on Pb207
0.90 MeV photon from MT 52 on Pb207
0.80 MeV photon from MT 51 on Pb206
0.57 MeV photon from MT 51 on Pb207
0.13 MeV photon from MT 54 on Pb206
0.80 MeV photon from MT 51 on Pb206
0.57 MeV photon from MT 16 on Pb208
1.00 MeV photon from MT 16 on Pb206
1.10 MeV photon from MT 16 on Pb206
```

A secondary photon's birth event records the reaction that made it, as its
MT number (``reaction_mt``), and the loop finds the nuclide at the parent's
collision at the birth point. The 0.80 MeV photons are Pb206's first excited
state decaying after inelastic scattering (MT 51), and the 0.57 MeV ones
Pb207's, reached by scattering off Pb207 or by knocking a second neutron out of
Pb208 (MT 16, (n,2n)). The 1.67 MeV photon is a capture gamma (MT 102) in the
steel. The other photons in the plot are made by photons, by fluorescence and bremsstrahlung.

![Five coupled neutron-photon histories](blanket_histories/coupled_tracks.png)

## Where the energy goes

Every event becomes a row, with its position, direction, energies, cell,
nuclide and reaction, ready for pandas. Collisions per cell, and the energy a
neutron loses in each kind of collision, over 500 histories:

```python
tracks = coupled.simulate_transport(total_particles=500, capture_tracks=500).tracks
events = pd.DataFrame(tracks.to_dataframe_records())
cell_names = {1: "plasma", 2: "first wall", 3: "blanket", 4: "shield"}

collisions = events[(events.event_type == "collision") & (events.particle_type == "neutron")]
print(collisions.cell_id.map(cell_names).value_counts())

lost = collisions.assign(loss=collisions.energy_in - collisions.energy_out)
kinds = {2: "elastic", 16: "(n,2n)", **{mt: "inelastic" for mt in range(51, 92)}}
scatters = lost[lost.reaction_mt.isin(kinds)].assign(kind=lambda d: d.reaction_mt.map(kinds))
print(scatters.groupby("kind").loss.agg(["count", "mean"]))
```

```text
cell_id
blanket       112252
shield         41846
first wall      8770

            count          mean
kind
(n,2n)        449  1.220421e+07
elastic    160250  3.194699e+03
inelastic    1516  1.028736e+06
```

Elastic collisions are 98% of all scatters but take only 3 keV each on average
off a neutron, as lead is heavy. One inelastic collision takes about 1 MeV, and
an (n,2n) leaves the outgoing neutron 12 MeV lighter.

## In 3D

``tracks.to_vtkhdf`` writes a polyline per particle. Lengths are in cm, as in
the geometry's own file, so the two overlay in
[ParaView](https://www.paraview.org/). The same in PyVista:

```python
import pyvista as pv
from vtkmodules.vtkIOHDF import vtkHDFReader

coupled_tracks.to_vtkhdf("tracks.vtkhdf")
geometry.to_vtkhdf("geometry.vtkhdf", resolution=1_000_000)


def read(filename):
    reader = vtkHDFReader()
    reader.SetFileName(filename)
    reader.Update()
    return pv.wrap(reader.GetOutput())


plotter = pv.Plotter(off_screen=True, window_size=[900, 700])
cut = read("geometry.vtkhdf").threshold(0.5, scalars="material_id").clip(normal="y")
plotter.add_mesh(cut, scalars="material_id", cmap="Greys", opacity=0.4, show_scalar_bar=False)
plotter.add_mesh(read("tracks.vtkhdf"), color="tab:blue", line_width=2)
plotter.camera_position = [(0, 400, 150), (0, 0, 0), (0, 0, 1)]
plotter.screenshot("tracks_3d.png")
```

![Coupled tracks over the cut geometry](blanket_histories/tracks_3d.png)

## Conclusion

A neutron spends most of its collisions in the lithium lead, 69% of them here,
against 26% in the shield and 5% in the first wall. Nearly all are elastic and
take little energy each. The slowing down from 14 MeV is done by the few inelastic
and (n,2n) collisions, which also make many of the photons that heat the blanket.
