# YANI

YANI (Yet Another Nuclide Inventory) is an open-source inventory code for
transmutation, activation and depletion.

A material, an irradiation schedule and a neutron spectrum go in; nuclide
inventories, activity, decay heat, contact dose, ingestion and inhalation
dose, decay photon spectra, clearance indices and displacement damage (dpa) come
out at every step, all through a Python API.

Its sister code [YAMC](https://fusion-energy.github.io/yamc-and-yani/yamc/) (Yet Another
Monte Carlo) is a neutron and photon transport code for fusion that uses the same nuclear data and
runs YANI coupled to transport, for when the spectrum has to come from a geometry.

```bash
pip install yani
```

!!! tip "Try it without installing anything"

    [**yani-online**](https://fusion-energy.github.io/yamc-and-yani/yani-online/) runs
    YANI in the browser: build a material, build an irradiation and cooling
    schedule, run a real transmutation, and read back inventory, activity,
    decay heat, contact dose rate and decay photon lines.

    It is the same Rust solver compiled to WebAssembly, against the same
    continuous-energy cross sections, so it answers what the wheel answers
    rather than a reduced version of it. The page will write your setup out as a
    Python script when you want to carry it over here.

    The solve runs on your own computer, inside the browser tab, not on a
    server. Your inputs and results are never sent anywhere; the page only
    downloads yani itself and the nuclear data the solve needs.

YANI's priorities are:

- Accuracy: continuous-energy cross sections folded against your own spectrum,
  an exact matrix exponential, and nuclear-data uncertainty on every result
- Runs on Linux, macOS, and Windows, on x86 and ARM CPUs, and in the browser via WebAssembly
- Straightforward installation with `pip`, no compilation step, and nuclear data that downloads itself
- Speed: no transport solve needed, data parsed once and kept, and many materials solved in one call
- A fully permissively licensed open-source dependency stack

What each of those means in practice is on [Why YANI](why_yani.md).

## Explore

The sections below are in the same order as the menu.

- [Why YANI](why_yani.md): what it does well, and where to read more about each
- [Getting started](getting_started.md): install, and a first activation calculation end to end
- [Try it online](https://fusion-energy.github.io/yamc-and-yani/yani-online/): run YANI in your
  browser, nothing to install
- [Nuclear data libraries](libraries.md): the libraries to choose between and what each contains
- [Usage](usage.md): materials, spectra, schedules, nuclear data settings, self-shielding,
  continuous processing, derived quantities and nuclear-data uncertainty, with short snippets
- [Method](method.md): the Bateman equations and how they are solved, from the transmutation
  network and the spectrum collapse through self-shielding, schedules and derived quantities to
  uncertainty propagation, with references
- [Validation](validation.md): 510 measured cases from the IAEA's CoNDERC collection, most
  with FISPACT-II's published result beside them
- [Examples](examples/first_wall_contact_dose.md): complete calculations from start to finish,
  such as contact dose, waste, decay heat, gas production and dpa
- [API reference](api.md): the type-annotated reference, generated from the package's stubs
- [Download as PDF](https://fusion-energy.github.io/yamc-and-yani/yani/yani-documentation.pdf):
  all of the above as one document

## Getting help

- **Questions** about installing or using yani, or about a result: ask on
  [GitHub Discussions](https://github.com/fusion-energy/yamc-and-yani/discussions).
- **Bugs and feature requests**: [raise an issue](https://github.com/fusion-energy/yamc-and-yani/issues).
  For a bug, include a short script that reproduces it and the version you ran.
