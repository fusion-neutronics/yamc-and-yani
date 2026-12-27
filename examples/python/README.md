# Python examples

Runnable scripts that exercise the `yamc` Python API: building geometries and
materials, defining sources and tallies, running transport, transmutation, photon
transport, and plotting/exporting the results.

Each script is self-contained. Run one with, for example:

```bash
python examples/python/tbr.py
```

Scripts that read nuclear data will download the required Arrow data files into
`~/.cache/yamc/` on first use (or read from the `tests/` paths some scripts
configure explicitly). Scripts marked **(mesh)** below mesh CadQuery geometry
and need `cadquery` installed.

A small subset is run automatically in CI and by the pre-commit hook as a
smoke test (see [Exercised by CI / pre-commit](#exercised-by-ci--pre-commit)).

## Getting started

- [`usage_in_python.py`](usage_in_python.py) -- minimal end-to-end script: build a CSG geometry, run transport.
- [`usage_in_python_cube.py`](usage_in_python_cube.py) -- same, for a simple cube geometry.
- [`transport_example.py`](transport_example.py) -- basic transport through a multi-region sphere geometry.

## Materials & nuclear data

- [`nuclide_example.py`](nuclide_example.py) -- inspect `Nuclide` properties and reaction product data.

## Geometry (CSG / mesh)

- [`geometry_cube.py`](geometry_cube.py) -- build a cube from planes (CSG).
- [`stellarator_csg_layers.py`](stellarator_csg_layers.py) -- stellarator plasma, first wall and blanket as CSG layers (`yamc.FluxSurface` / `yamc.OffsetSurface`), no CAD or mesh.
- [`tokamak_csg_layers.py`](tokamak_csg_layers.py) -- the same layers around a D-shaped tokamak plasma, built from the `yamc.sources.TokamakShape` that drives `tokamak_source`.
- [`implicit_surfaces.py`](implicit_surfaces.py) -- a blanket module whose steel is a gyroid lattice, with rounded edges, from formulas (`yamc.ImplicitSurface`), no CAD or mesh.
- [`two_cubes_with_gap.py`](two_cubes_with_gap.py) -- two separated cubes; transport through the implicit complement / graveyard.
- [`lost_particle.py`](lost_particle.py) -- how lost particles (geometry gaps) are reported and debugged.
- [`surface_mesh_simulation.py`](surface_mesh_simulation.py) -- **(mesh)** surface-mesh geometry from CadQuery for transport.
- [`mesh_without_imprinting.py`](mesh_without_imprinting.py) -- **(mesh)** mesh each solid on its own (`imprint=False`) and transport the discontinuous mesh; compares with the imprinted mesh.
- [`yamt_mixed_mesh_adjacent_cubes.py`](yamt_mixed_mesh_adjacent_cubes.py) -- **(mesh)** mixed tet + surface-only adjacent cubes.
- [`yamt_mixed_mesh_hollow_spheres.py`](yamt_mixed_mesh_hollow_spheres.py) -- **(mesh)** mixed tet + surface-only nested hollow spheres.

## Sources

- [`tokamak_plasma_source.py`](tokamak_plasma_source.py) -- tokamak neutron source built from plasma shape and profiles.
- [`stellarator_plasma_source.py`](stellarator_plasma_source.py) -- stellarator neutron source from a Fourier-Zernike shape and profiles.
- [`surface_source.py`](surface_source.py) -- record what leaves a vessel in one run and compare three shields from it (`capture_surface_source=`).

## Tallies & results

- [`sphere_li6_tritium.py`](sphere_li6_tritium.py) -- Li-6 (n,t) tritium-production rate; the simplest physics-relevant tally.
- [`tbr.py`](tbr.py) -- tritium breeding ratio with a per-nuclide breakdown.
- [`tbr_statistics.py`](tbr_statistics.py) -- the statistical-reliability output of a TBR tally.
- [`flux.py`](flux.py) -- energy-resolved neutron flux spectra across elements.
- [`mesh_tally_overlayed_response.py`](mesh_tally_overlayed_response.py) -- virtual `response=` overlay tally (a dose map for a nuclide or material not in the geometry).
- [`tet_mesh_tally.py`](tet_mesh_tally.py) -- **(mesh)** per-tetrahedron flux scoring on a tet mesh.
- [`get_particle_tracks.py`](get_particle_tracks.py) -- enable particle tracking and read back track data.

## Transmutation / activation

- [`transmutation_coupled_csg_vs_mesh.py`](transmutation_coupled_csg_vs_mesh.py) -- **(mesh)** coupled transmutation compared on CSG vs CAD-mesh geometry.
- [`transmutation_independent_csg_vs_mesh.py`](transmutation_independent_csg_vs_mesh.py) -- **(mesh)** independent (transport-once) transmutation on CSG vs CAD-mesh geometry.
- [`material_transmute_with_flux_from_tally.py`](material_transmute_with_flux_from_tally.py) -- standalone transmutation driven by a multigroup flux extracted from a tally.
- [`shutdown_dose_changing_machine.py`](shutdown_dose_changing_machine.py) -- shutdown dose rate with `yamc.simulate_decay_photons` over a DD then DT campaign of a machine that changes: a port plug (a `yamc.Body`) put in for DT, pulled out for maintenance and then taken away, and a shield wall put up during maintenance. One model, with each step's `layout` naming the parts that are not as built; the activation follows the plug.

## Photon transport & heating

- [`flux_photon.py`](flux_photon.py) -- photon flux spectra for a photon source across elements.
- [`flux_coupled_photon.py`](flux_coupled_photon.py) -- coupled neutron-photon flux spectra (14 MeV neutron source).
- [`photon_heating.py`](photon_heating.py) -- photon heating from a 1 MeV photon source in an iron cube.
- [`sphere_li_photon_source.py`](sphere_li_photon_source.py) -- photon source in a lithium sphere, exported to a page that re-runs in the browser.
- [`sphere_li_coupled_photon.py`](sphere_li_coupled_photon.py) -- the same for coupled neutron-photon transport.

## Weight windows

- [`bioshield_degvr.py`](bioshield_degvr.py) -- neutrons through a 3 m concrete bioshield, against analog.
- [`photon_shield_degvr.py`](photon_shield_degvr.py) -- photons through a thick iron sphere.
- [`coupled_np_degvr.py`](coupled_np_degvr.py) -- neutron and secondary-photon windows from one call.
- [`decay_photon_degvr.py`](decay_photon_degvr.py) -- windows for decay photon transport.
- [`bioshield_timed_comparison.py`](bioshield_timed_comparison.py) and [`maze_timed_comparison.py`](maze_timed_comparison.py) -- against analog at equal wall-clock time, generation included.
- [`ww_crossover_sweep.py`](ww_crossover_sweep.py) -- the shield thickness at which windows start to pay off.
- [`degvr_density_reduction_study.py`](degvr_density_reduction_study.py) -- how the density reduction affects the cost.

## Plotting / visualization

- [`manual_slice_plot_model.py`](manual_slice_plot_model.py) -- sample a model on a 2D grid and plot cells/materials/source with matplotlib.
- [`manual_slice_outline_geometry_with_mesh_tally.py`](manual_slice_outline_geometry_with_mesh_tally.py) -- mesh-tally heatmap with a geometry-outline overlay.

## Performance / benchmarks

- [`tally_speed_comparision.py`](tally_speed_comparision.py) -- particles/sec comparison with tallies enabled.
- [`benchmark_csg_vs_mesh.py`](benchmark_csg_vs_mesh.py) -- **(mesh)** CSG vs mesh geometry transport benchmark.
- [`simple_tokamak.py`](simple_tokamak.py) -- larger tokamak model (configurable particle count and tracking mode).

## Exercised by CI / pre-commit

These scripts are run automatically as a smoke test, so they are kept fast and
data-light. Keep them runnable when changing the public API.

- Python CI (`.github/workflows/ci-python.yml`, "Run example scripts"):
  [`nuclide_example.py`](nuclide_example.py), [`tbr.py`](tbr.py),
  [`usage_in_python.py`](usage_in_python.py),
  [`usage_in_python_cube.py`](usage_in_python_cube.py),
  [`get_particle_tracks.py`](get_particle_tracks.py),
  [`shutdown_dose_changing_machine.py`](shutdown_dose_changing_machine.py).
  The MPI test job additionally runs [`tbr.py`](tbr.py) under `mpirun`.
  ([`simple_tokamak.py`](simple_tokamak.py) is listed but commented out -- it
  runs 1M particles and OOMs the CI runner.)
  "Run the CAD examples" runs every script marked **(mesh)** and
  [`two_cubes_with_gap.py`](two_cubes_with_gap.py).
- Pre-commit hook (`.pre-commit-config.yaml`, `python-examples`):
  [`nuclide_example.py`](nuclide_example.py), [`tbr.py`](tbr.py),
  [`usage_in_python.py`](usage_in_python.py),
  [`usage_in_python_cube.py`](usage_in_python_cube.py),
  [`simple_tokamak.py`](simple_tokamak.py),
  [`get_particle_tracks.py`](get_particle_tracks.py).
