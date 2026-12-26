# Usage guide

**Usage: what each feature does and every option it takes.** One page per part
of the API, each covering its options, defaults and units, what each setting
does and when to change it, and the errors to expect, with short snippets you
can run in seconds. For a complete analysis from materials to a conclusion, see
the [Examples](examples/index.md) instead.

After [installing](installation.md) and importing the package, the Python API lets you
build models, run transport, and analyse the results.

```python
import yamc
```

The guide is organised by API area:

- [Nuclear data libraries](nuclear_data_libraries.md): the libraries you can choose between
- [Nuclear data](nuclear_data.md): configuring and inspecting cross sections
- [Materials](materials.md): composition, density, enrichment, properties, mixing, transmutation
- [Geometry](geometry.md): CSG surfaces and cells, CAD meshes, and plotting
- [Sources](sources.md): spatial, energy and angular distributions, and plasma sources
- [Tallies](tallies.md): scores, estimators, filters and meshes
- [Models](models.md): assembling a model and its settings
- [Weight windows](weight_windows.md): variance reduction for deep penetration and streaming
- [Simulating transport](simulate_transport.md): neutron and prompt photon transport, and its output
- [Simulating transmutation](simulate_transmutation.md): depletion and activation
- [Simulating decay photons](simulate_decay_photons.md): decay photon transport for shutdown dose rates
- [Results and post-processing](results.md): statistics, units, plotting and export

The galleries show the variety of one feature at a glance, each picture with
the code that draws it:

- [Nuclear data](gallery/nuclear_data.md): cross sections of nuclides, elements and materials
- [Materials](gallery/materials.md): the materials of a breeding blanket, built every way
- [Geometry](gallery/geometry.md): CSG, implicit, plasma-shaped, CAD and hybrid geometry
- [Sources](gallery/sources.md): point, ring, mesh and plasma sources
- [Visualisation](gallery/visualise.md): 2D slices and 3D views of a model
- [Particle tracks](gallery/particle_tracks.md): neutron and photon histories
- [Run in your browser](gallery/online.md): short examples that open in yamc online, nothing to install
