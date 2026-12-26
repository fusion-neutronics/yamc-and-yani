# yamc-online

### Online web app [fusion-energy.github.io/yamc-and-yani/yamc-online](https://fusion-energy.github.io/yamc-and-yani/yamc-online/)

Write [yamc](https://fusion-energy.github.io/yamc-and-yani/yamc/) Python in the browser and
run it there: neutron, photon and coupled transport, variance reduction,
transmutation and activation, decay photon sources. The API is the one
`pip install yamc` gives you, so a script that runs here runs locally, and
**Download .py** saves it.

Nothing is installed. Python and yamc run on your own computer, inside the
browser tab, through [Pyodide](https://pyodide.org), not on a server. Your script,
model and results are never sent anywhere; the page only downloads Python, yamc
and the nuclear data for the nuclides a run needs, the first time it needs them.

## Using it

- **Run** (or Ctrl+Enter) runs the script in a fresh namespace, like
  `python model.py`.
- **Output** shows what the script prints, including the transport's own
  progress and tally summary.
- **Plots** shows anything passed to `show()`, and every line of the script
  that is just an object with a rich display, as a notebook cell does: a
  `model.plot()` line draws the geometry wherever it stands. Geometry plots,
  mesh tally plots, `TallyResult`, `TransportResults` and `TransmutationResults` all work.
- **Data** lists the nuclear data fetched so far, per nuclide, and how much
  memory the session is using.
- **Share** copies a link with the script compressed into it. The code travels
  in the link itself; no server stores it.
- **Stop** interrupts Python. A transport run cannot be interrupted midway, so
  during one Stop restarts Python instead, and the next run reads the nuclear
  data again from the browser, which keeps what was downloaded.

The examples menu opens on a lithium sphere, and also has a water shielding slab,
a mesh tally, a gamma shield (a photon source), coupled neutron and photon
transport, weight windows for deep penetration, a tokamak with a PbLi
breeder blanket (about 44 MB of nuclear data on its first run), lithium
activated by a given flux spectrum, and a lithium hydride sphere activated by
its own transport. They are also in [examples/](examples/) as plain scripts, in the menu's order
([examples/order.json](examples/order.json)). A link ending
`#example=<name>`, such as
[`#example=water_shield`](https://fusion-energy.github.io/yamc-and-yani/yamc-online/#example=water_shield),
opens that example; the yamc docs' "Run it online" buttons are such links.

## What the browser cannot do

- **One thread.** Pyodide has no threads, so transport runs on one core, about
  2.5 times slower than one native thread. The examples are sized to take
  seconds.
- **About 2 GB of memory for Python.** Roughly 100 nuclides of typical fusion
  materials fit.
- **`Model.to_html()` needs an installed yamc.** The page it writes carries the
  simulation engine, which is left out of the browser's download.
- **No data conversion.** The `convert_*` functions, `radionuclide_production` and
  `read_photonuclear_from_arrow` are left out of the browser's download, like
  `generate_library` and `download_library`.
- **Nuclear data is downloaded per nuclide.** Light nuclides are mostly well
  under a megabyte, though oxygen-16 is 3.5 MB; heavy ones such as lead,
  tungsten or iron are 4 to 21 MB each. The first run also fetches the
  library's index, 0.65 MB, which the sizes quoted in the examples leave out.
  The Data tab shows what was fetched.
- **Transmutation fetches the chain data, and cross sections only for the
  nuclides the irradiation produces.** The chain data is about 14 MB. With the
  lithium example's spectrum and schedule, beryllium fetches 7 nuclides and
  about 16 MB in all, aluminium 14 nuclides and about 21 MB, and natural iron
  25 nuclides and about 57 MB. Lithium's chain stays among hydrogen, helium and
  lithium, so the two lithium examples fetch little beyond the chain data.

## Development

See [dev-readme.md](dev-readme.md) for building, testing, and moving to a new
yamc release.
