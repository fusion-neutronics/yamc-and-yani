# YAMC

**Y**et **A**nother **M**onte **C**arlo. Geometry, materials and a neutron or
photon source in; fluxes, heating, tritium production, transmuted materials and
shutdown dose rates out.

[Try it online](https://fusion-energy.github.io/yamc-and-yani/yamc-online/) 🌐 |
[Documentation](https://fusion-energy.github.io/yamc-and-yani/yamc/) 📝 |
[Validation](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/) 📊 |
[PyPI](https://pypi.org/project/yamc/) 🐍

The browser version needs no install and no account. It is the same Rust
transport engine compiled to WebAssembly, against the same continuous-energy
data. The simulation runs on your own computer, inside the browser tab, not on a
server: your model and results are never sent anywhere, and the page only
downloads yamc itself and the nuclear data your materials need.

```bash
pip install yamc
```

## What it solves

Continuous-energy neutron and photon transport over CSG, CAD or mesh geometry,
on CPU or GPU, with tallies, variance reduction, transport-coupled transmutation
and decay photon transport. The solver is Rust; the wheel needs no compiler and no
external toolchain.

## Transmutation without transport

If you already have a spectrum and do not need transport, install
[yani](https://fusion-energy.github.io/yamc-and-yani/yani/) instead. It uses the same
materials, schedules and nuclear data, without the geometry.

## Getting help

- **Questions** about installing or using yamc, or about a result: ask on
  [GitHub Discussions](https://github.com/fusion-energy/yamc-and-yani/discussions).
- **Bugs and feature requests**: [raise an issue](https://github.com/fusion-energy/yamc-and-yani/issues).
  For a bug, include a short script that reproduces it and the version you ran.

## Licence

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
