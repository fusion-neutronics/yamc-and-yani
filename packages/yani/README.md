# YANI

**Y**et **A**nother **N**uclide **I**nventory. A material, an irradiation
schedule and a neutron spectrum in; inventories, activities, decay heat,
contact dose, decay photon spectra and displacement damage (dpa) out. One call
can solve many materials at once, such as the cells of a mesh, and the result
can be checked against regulatory clearance and disposal limits.

[Try it online](https://fusion-energy.github.io/yamc-and-yani/yani-online/) 🌐 |
[Documentation](https://fusion-energy.github.io/yamc-and-yani/yani/) 📝 |
[Validation](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/) 📊 |
[PyPI](https://pypi.org/project/yani/) 🐍

The browser version needs no install and no account. It is the same Rust solver
compiled to WebAssembly, against the same continuous-energy data, so it answers
what the wheel answers rather than a reduced version of it. The solve runs on
your own computer, inside the browser tab, not on a server: your inputs and
results are never sent anywhere, and the page only downloads yani itself and the
nuclear data the solve needs.

```bash
pip install yani
```

## What it solves

The nuclide inventory under irradiation is the Bateman equations with reaction
terms, `dN/dt = A N`, solved as a matrix exponential `N(t) = exp(A t) N(0)` by
CRAM at order 48. The solver is Rust; the wheel needs no compiler and no
external toolchain.

## Getting the spectrum

If you do not have a neutron spectrum for the material yet,
[YAMC](https://fusion-energy.github.io/yamc-and-yani/yamc/) computes one by Monte Carlo
transport through your geometry. It uses the same materials, schedules and
nuclear data, and can run the transmutation coupled to the transport.

## Getting help

- **Questions** about installing or using yani, or about a result: ask on
  [GitHub Discussions](https://github.com/fusion-energy/yamc-and-yani/discussions).
- **Bugs and feature requests**: [raise an issue](https://github.com/fusion-energy/yamc-and-yani/issues).
  For a bug, include a short script that reproduces it and the version you ran.

## Licence

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
