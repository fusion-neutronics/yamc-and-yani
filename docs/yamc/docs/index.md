# YAMC

YAMC (Yet Another Monte Carlo) is an open-source Monte Carlo particle transport code for
neutron and photon simulations, aimed at fusion neutronics workflows.

It supports constructive solid and mesh-based geometries, coupled neutron-photon transport,
transmutation, decay photon transport for shutdown dose rates, CAD geometry import, flexible tallies, and
convenient post-processing, all accessible through a Python API.

Its sister code [YANI](https://fusion-energy.github.io/yamc-and-yani/yani/) (Yet Another
Nuclide Inventory) is the inventory solver behind YAMC's transmutation, also available on its own
(`pip install yani`) for activation and depletion from a spectrum you already have.

!!! tip "Try it without installing anything"

    [**yamc online**](https://fusion-energy.github.io/yamc-and-yani/yamc-online/)
    runs yamc in your browser: pick an example, edit it and run it. It is the
    same API as `pip install yamc` and the same Rust transport engine compiled
    to WebAssembly.

    The simulation runs on your own computer, inside the browser tab, not on a
    server. Your script, model and results are never sent anywhere; the page
    only downloads yamc itself and the nuclear data your materials need.

    [Run in your browser](gallery/online.md) lists the examples, and buttons
    through these docs open the one that goes with the page.

YAMC's priorities are:

- First-class support for fusion neutronics workflows
- Runs on Linux, macOS, and Windows, on x86 and ARM CPUs and AMD, NVIDIA, and Intel GPUs, and in the browser via WebAssembly
- Straightforward installation with `pip`, no compilation step
- A fully permissively licensed open-source dependency stack
- Batteries included: CAD geometry meshing, transmutation, convenient cross section data downloading, and visualization built in

What each of those means in practice is on [Why YAMC](why_yamc.md).

## Explore

The sections below are in the same order as the menu.

- [Why YAMC](why_yamc.md): what it does well, and where to read more about each
- [Installation](installation.md): install with `pip`, no compilation step
- [Quick start](quick_start.md): a minimal simulation end to end
- [Try it online](https://fusion-energy.github.io/yamc-and-yani/yamc-online/): run yamc in your
  browser, nothing to install. [Run in your browser](gallery/online.md) lists the examples it opens.
- [Usage guide](usage_guide.md): how each part of the code works, one feature per page. Each page
  covers every option the feature takes (defaults, units, when to change it, the errors to expect)
  with short snippets that run in seconds.
    - Nuclear data: the [libraries](nuclear_data_libraries.md) to choose between, and
      [configuring and inspecting cross sections](nuclear_data.md)
    - Building a model: [materials](materials.md), [geometry](geometry.md), [sources](sources.md),
      [tallies](tallies.md), [models](models.md) and [weight windows](weight_windows.md)
    - Running it: [neutron and prompt photon transport](simulate_transport.md),
      [transmutation](simulate_transmutation.md) and
      [decay photon transport](simulate_decay_photons.md) for shutdown dose rates
    - [Results](results.md): statistics, units, plotting and export
    - Galleries, each feature's variety in pictures: [nuclear data](gallery/nuclear_data.md),
      [materials](gallery/materials.md), [geometry](gallery/geometry.md),
      [sources](gallery/sources.md), [visualisation](gallery/visualise.md) and
      [particle tracks](gallery/particle_tracks.md)
- [Examples](examples/index.md): end-to-end simulations of the kind a fusion neutronics analysis
  runs, each answering one question from materials to plots and a conclusion, and linking to the
  usage pages for the options it uses.
    - [What TBR does my blanket give?](examples/tbr_sweep.md)
    - [How much faster is variance reduction behind a shield?](examples/variance_reduction.md)
    - [How hot does the breeder get?](examples/thermal_coupling.md)
    - [Does my own ENDF evaluation agree with the library?](examples/endf_to_transport.md)
- [Method](method.md): the physics and numerics behind the code, from nuclear data, tracking and
  collisions through coupled neutron-photon transport, variance reduction, tallies and statistics
  to transmutation coupling, decay photon transport and nuclear-data uncertainty, with references
- [Validation](validation.md): the benchmarks yamc is checked against, what each one tests, and
  how to reproduce them
- [Python API](api.md): the type-annotated reference, generated from the package's stubs
- [Download as PDF](https://fusion-energy.github.io/yamc-and-yani/yamc/yamc-documentation.pdf):
  all of the above as one document

## Verification and validation

YAMC is compared with OpenMC on the same models and nuclear data, covering neutron, photon and
decay photon transport and transmutation, and with measured leakage spectra from the OKTAVIAN
spheres.

- [Validation](validation.md): what is covered, how results are graded and what is not covered yet
- [V&V site](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/):
  browse and plot the results of each release
- [V&V repository](https://github.com/fusion-energy/yamc-and-yani-verification-and-validation):
  the benchmark models, reference results and grading

## Getting help

- **Questions** about installing or using yamc, or about a result: ask on
  [GitHub Discussions](https://github.com/fusion-energy/yamc-and-yani/discussions).
- **Bugs and feature requests**: [raise an issue](https://github.com/fusion-energy/yamc-and-yani/issues).
  For a bug, include a short script that reproduces it and the version you ran.
