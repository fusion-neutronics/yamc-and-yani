# yani-online

### Online web app [fusion-energy.github.io/yamc-and-yani/yani-online](https://fusion-energy.github.io/yamc-and-yani/yani-online/)

[YANI](https://fusion-energy.github.io/yamc-and-yani/yani/) **Y**et **A**nother **N**uclide **I**nventory in the browser.
Build a material, build an irradiation and cooling schedule, run a real transmutation, and read back inventory, activity, decay heat, contact dose rate and decay photon lines.

The solver is the same Rust that ships in the `yani` wheel, compiled to
WebAssembly. Cross sections are continuous-energy -- nothing is collapsed to a
multigroup approximation to make it fit -- so a browser run and a `pip install
yani` run give the same answer.

Nothing is installed. The page is one self-contained file that runs the solve on
your own computer, inside the browser tab, not on a server, so your inputs and
results are never sent anywhere. Nuclear data is the only thing the form fetches
-- and only the reaction channels the chain actually names, at the one
temperature the material is at, in byte ranges out of the published files rather
than the files themselves, which is about thirty times less to download for the
same answer.

## Spectra and schedules

The **Preset** tab offers the neutron flux at five places in a typical EU DEMO
(the 2015 baseline, 2037 MW of fusion power) with each of four breeding
blankets, HCPB, HCLL, WCLL and WCCB: the first wall, the breeder zone, the
vacuum vessel, the inboard leg of the TF coil winding pack and the face of the
bioshield. They come from a Monte Carlo model in yamc that
[spectra/make_spectra.py](spectra/make_spectra.py) rebuilds, which lists the
papers its layers and compositions come from. Each is a shape with its
full-power flux and that flux's uncertainty beside it, and a description of
what it is, and what the model leaves out there, below it: **Use this flux for
every pulse** puts that magnitude in the schedule, and **One year, then
cooling** and **Five years at 80% availability, then cooling** replace the
schedule with a whole irradiation at it. The same spectra, with their
statistical errors, are in [spectra/data](spectra/data) on all ten group
structures.

## Python in the browser

The **Python** tab beside the form is an editor that runs `yani` scripts in
the page, on [Pyodide](https://pyodide.org): the `yani` wheel itself,
installed from PyPI, so a script there is a script that runs under
`pip install yani`. It covers what the form does not: loops over materials or
schedules, custom post-processing, anything the API can do. Figures from
plotly or matplotlib, and anything with a rich display such as a `Material`,
are drawn beside the editor. **Open it in the Python tab** turns the form's
setup into a script there; **Share** puts the script in a link.

Nothing of it loads until the tab is first opened, so the form starts as fast
as it always has. The tab needs the page served over http(s): it works on the
published page, not on a copy opened from a file.

## The same solver, locally

The Python package is the same solver without the browser's constraints --
scriptable, and against data already on disk rather than fetched per run:

```
pip install yani
```

The [documentation](https://fusion-energy.github.io/yamc-and-yani/yani/) covers the API.
**Download this setup as Python** on the page writes the material, the data
sources, the spectrum and the schedule out as a script that reproduces them,
with the same plots.

## Development

See [dev-readme.md](dev-readme.md) for how the page is built and vendored, where
the solve runs, what each browser engine does, and where the nuclear data comes
from.

## Licence

Dual-licensed under either of the licences at the root of this repository,
Apache-2.0 or MIT, at your option, as the solver it builds from
`crates/yani-wasm` is.
