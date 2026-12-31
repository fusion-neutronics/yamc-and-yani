# Developing yamc-online

## Layout

| | |
| --- | --- |
| `src/index.html`, `src/app.js` | The page: editor, tabs, worker lifecycle. |
| `src/worker.js` | Pyodide, installing yamc, the nuclear-data fetcher, running scripts. |
| `src/fetcher.js` | The worker's helper that fetches a batch of nuclear-data requests concurrently. |
| `examples/*.py` | The examples menu, in the order `examples/order.json` gives, which the yamc docs read too. Each opens with `# Title: description`. |
| `../vendor/` | The CodeMirror bundle and coi-serviceworker, which yani-online uses too, and its Plotly. Committed. |
| `../versions.mjs` | The Pyodide version (`ci-pyodide.yml`'s) and the yamc release to pin. |
| `build.mjs` | Copies `src/` and the vendored files into `dist/` and writes `dist/config.js`. |
| `../serve.mjs` | Static server, for both pages, of `dist/`, with the repository's fixtures under `/fixtures/` as a data release. |
| `verify.mjs` | Playwright checks against `dist/`. |

## Building and running

```bash
node build.mjs
node ../serve.mjs         # http://localhost:8000/
```

The page installs yamc from PyPI, at the newest release when it was built.
`node build.mjs --wheel <path>` puts a local Pyodide wheel of yamc in `dist/`
and installs that instead, which is how CI checks every pull request against
the wheel built from it (see below).

The published page is built by the release run in `ci-python.yml`, after the
wheels are on PyPI, and deployed with the docs to
`https://fusion-energy.github.io/yamc-and-yani/yamc-online/`.

`http://localhost:8000/?data=/fixtures/` reads nuclear data from the
repository's test fixtures (`crates/yamc/tests`, filled by
`scripts/fetch_test_fixtures.py`, or `YAMC_FIXTURES`) instead of the
published origin. `serve.mjs` serves them as a release called `fixtures`, with
a `latest.json` and a manifest of their sizes and sha256s worked out from the
files, so the wheel reads and checks them as it does a published release.

The page needs serving over HTTP; `file://` cannot start a module worker.

## Checking it

```bash
npm ci
node build.mjs
node scripts/fetch-fixtures.mjs   # once: what the repository's fixtures lack (photon data, H3, He3, the chain)
node verify.mjs           # against the fixtures, offline except for Pyodide and PyPI
node verify.mjs --live    # plus runs against yamc-data.xsplot.com
node scripts/check-download-sizes.mjs [--live]   # the sizes the examples quote, against a run
```

It runs the examples and checks the printed tally and inventory values against
the native wheel's to the printed digit, that the Li-6 sphere's tally passes its
statistical checks, the plot frames and the geometry viewer, that a rerun
fetches nothing, that the lithium transmutation chain reaches only H, He and Li,
tracebacks, the mesh-geometry error, the error for a script that sets no
library, a Rust panic, Stop (both the interrupt and the restart), that only
edited code is kept as a draft, share links, and that nothing but Pyodide and
yamc (from PyPI, unless the build was given `--wheel`) is fetched from
another origin. CI runs the same against the published data
`scripts/fetch-fixtures.mjs` lists, from the current endf-b8.1 release: Li6,
Li7, H1, H2, H3, He3 and O16 neutron data, H and O photon data, and the
transmutation chain. The tokamak is listed but not run: its lead is too much
data for a check.

## How it works

**The worker.** Python runs in a module worker (`src/worker.js`). Pyodide 314
refuses to start in a classic worker. Transport is one synchronous call into
wasm, so in the worker it blocks nothing the user can see.

**yamc.** The worker installs it with micropip from its Pyodide wheel on
PyPI (platform tag `pyemscripten_2026_0_wasm32`, PEP 783). It fetches the wheel
itself while Pyodide starts, rather than leaving it to `micropip.install`,
which could only begin once Pyodide had: it reads the release from PyPI's JSON
API, picks the file whose tag is the ABI in Pyodide's lock file, checks it
against PyPI's sha256, and hands the bytes to `micropip.install("emfs:...")`.
yamc has no dependencies, so micropip fetches nothing more.

**Nuclear data.** The wheel's downloader is the same Rust as native yamc,
deciding what to fetch per nuclide, but an Emscripten build has no sockets, so
it hands its GETs to the page (`yamc._core._set_data_fetcher`), as a list of
`(url, range)` requests answered with one `(status, body)` each. Files land in
Emscripten's in-memory filesystem under `~/.cache/yamc`, so reruns read them
instead of fetching again; **Clear held data** in the Data tab frees them.

The Python call is synchronous, so the worker cannot await anything during a
run. The library's `latest.json` names its current release, whose
`manifest.json` lists every file with its size and sha256; sections come from
that release's folder and are checked against it. Before a load of several
nuclides the downloader plans every request it will make and sends them in two
batches per 32 nuclides: every `version.json` and whole section first, then
the byte ranges those `version.json` indexes name. A batch goes to
`src/fetcher.js`, a helper worker that has up to 32 requests in flight with
ordinary `fetch()` (the origin speaks HTTP/2, so they share a connection) and
writes each body into a growable `SharedArrayBuffer`, while the Python worker
sleeps in `Atomics.wait` until all are answered. The helper reports each
request to the page on a `MessageChannel`, since the worker cannot pass
anything on while it sleeps. A single request, and every request on a page
that is not cross-origin isolated, is a synchronous `XMLHttpRequest` from the
worker.

The helper keeps each release file and byte range it fetches in the browser's
Cache Storage (`yamc-online-data`, one entry per file, keyed by its URL, or per
range, keyed `<url>?bytes=<first>-<last>`), and answers from there before going
to the network, so a reload or a restarted Python reads what was downloaded
instead of fetching it again. The HTTP cache cannot do this for ranges: it never
keeps a multi-range answer, and keeps a URL's single ranges in one entry that
one request at a time can fill. A release's files never change, so an entry
never goes stale; once a run reads a library's current release, the entries of
its other releases are deleted. `latest.json` and the manifest are not kept, and
the synchronous path does not use Cache Storage.

The downloader prints `Downloaded 4 of 9 nuclides` as it goes. The page keeps
one such line in the Output tab, as it does for transport's `Progress:` lines,
and shows it in the status bar.

**Stop.** With cross-origin isolation the page shares an interrupt buffer with
Pyodide, and Stop raises `KeyboardInterrupt` in the script. Transport is in Rust
and never looks at it, so if the run has not ended 1.5 s after Stop, the page
terminates the worker and starts a fresh one. GitHub Pages cannot send the
COOP/COEP headers isolation needs, so `coi-serviceworker` adds them and reloads
the page once; without it, Stop always restarts.

**Plots.** The script is compiled with each top-level expression statement
wrapped in a call that shows its value if it has `_repr_html_`, so a
`model.plot()` line draws wherever it stands; the last expression's value is
shown, or printed if it has no rich display. `show(obj)` posts
`obj._repr_html_()` to the page, which puts it in
an `<iframe sandbox="allow-scripts">`: the viewers' scripts run, but in an
opaque origin with no access to the page. The frame reports its content height
so short tables do not sit in a tall box.

**Panics.** A Rust panic reaches Python as `pyo3_runtime.PanicException`, as it
does natively, and the session carries on. If Pyodide itself dies (out of
memory, say) the page starts a new worker.

## Moving to a new yamc or Pyodide

Nothing to bump. The page pins the newest yamc on PyPI when it is built, and
the Pyodide `.github/workflows/ci-pyodide.yml` builds the wheels against: a
Pyodide wheel's platform tag (`pyemscripten_2026_0`) is the Pyodide ABI, so it
only installs on the Pyodide it was built for, and a Pyodide upgrade is a yamc
release. The build stops if the newest yamc has no wheel for that Pyodide.

To try the page against this checkout, build its Pyodide wheel with
[pyodide-build](https://pyodide.org/en/stable/development/building-packages-from-source.html)
and build the page with it, as CI does for every pull request:

```bash
python3.14 -m venv .pyb && .pyb/bin/pip install pyodide-build
.pyb/bin/pyodide xbuildenv install "$(grep -oP 'PYODIDE_VERSION: \K\S+' ../../.github/workflows/ci-pyodide.yml)"
cd ../../packages/yamc
MATURIN_PEP517_ARGS=--no-default-features ../../online/yamc/.pyb/bin/pyodide build -o dist
cd ../../online/yamc
node build.mjs --wheel ../../packages/yamc/dist/yamc-<version>-cp310-abi3-pyemscripten_2026_0_wasm32.whl
```

`--no-default-features` drops mesh geometry, CAD, GPU and the TLS stack, none of
which build or work in Pyodide.

`../vendor/codemirror.js` is rebuilt with `node scripts/vendor-codemirror.mjs`
after bumping a CodeMirror package. The script puts the licenses of the packages
at the top of the bundle.
