# Developer Info

This guide shows how to clone, build, test, and generate documentation for the project. Instructions are written for Linux but equivalent commands should be possible in Windows and Mac OS.

## 1. Clone the Repository

```bash
git clone https://github.com/fusion-energy/yamc-and-yani.git
cd yamc-and-yani
```

## 2. Install Rust

Install Rust by following the [official Rust installation guide](https://rust-lang.org/tools/install/)


## 3. Build Rust Package:

The project is a Cargo workspace of 28 crates. See [Workspace Layout](#workspace-layout) below for what lives where. Build everything with:

```bash
cargo build
```

To build only a specific crate:

```bash
cargo build -p yamc
cargo build -p yamt
cargo build -p yamm
cargo build -p yani
```

## 4. Run Rust tests

The test suite reads nuclear data from `crates/yamc/tests/*.arrow`. Those are
published data, not source, so they are **downloaded once** rather than
committed:

```bash
python scripts/fetch_test_fixtures.py     # ~530 MB, into the platform cache dir
```

It fetches the endf-b8.1 nuclide, element and transmutation-chain sections into
the same on-disk cache production uses and symlinks them into
`crates/yamc/tests/`. Re-running is cheap: anything already cached is left
alone. `--check` reports what is missing without downloading.

The cache is the platform's per-user cache directory with `yamc` appended:
`~/.cache/yamc` on Linux (`$XDG_CACHE_HOME/yamc` when that is set),
`~/Library/Caches/yamc` on macOS and `%LOCALAPPDATA%\yamc` on Windows
(`yamc.cache_dir()` reports it). There is no setting or environment variable
that moves it. The fixtures keep their own flat layout there
(`endf-b8.1-<Name>.arrow`), apart from the per-release folders the downloader
writes.

The tests find it through `yamc_test_cache` (`crates/yamc-test-cache`) rather
than resolving it themselves, so every test agrees with production on where the
cache is on every OS. A test whose fixture is missing takes its "data absent"
skip path, so a wrongly resolved cache would read green having read nothing.
`YAMC_REQUIRE_FIXTURES=1`, which CI sets after the fetch step, turns that
absence into a failure.

```bash
cargo test --workspace
```

Each crate's integration tests build as ONE binary, `tests/integration.rs`, which
declares every file under `tests/` as a module (`autotests = false`): linking one
binary per file would take most of the test build. A new test file is a line
there, `#[path = "my_test.rs"] mod my_test;`, and runs as
`cargo test -p <crate> --test integration my_test::`. A file that changes
process-wide state (`Config::global()`, `set_storage` or a `WasmSimulation`,
which installs one, the cache root, the working directory, a panic hook,
environment variables) is instead a `[[test]]` of its own in the crate's
`Cargo.toml`, because `cargo test` runs a binary's tests as threads of one
process. `every_test_file_is_built` fails for a file in
neither place.

yamc-plot's `browser_surface_eval` tests run the browser views' JavaScript
under [Node.js](https://nodejs.org), so they need `node` on PATH. Without it
they fail rather than skip, since a skip would pass having checked nothing; the
GitHub-hosted runners CI uses ship Node.

The converter's NJOY tests (in `crates/yamc-convert/tests`,
`crates/nuclear-data-build/tests` and `crates/endf`) run NJOY in process, with
[rustjoy](https://github.com/nuclidahq/rustjoy), a Rust port of NJOY2016 that
writes the same tapes. It is a dependency of the `endf` crate (its `njoy`
feature), pinned to a commit, so there is nothing to install and these tests
always run. The evaluations they convert are committed in
`crates/yamc-convert/tests/fixtures`. A debug build compiles rustjoy at
`opt-level = 2` (see the workspace `Cargo.toml`): unoptimised, it is about six
times slower.

### GPU tests - run single-threaded

The GPU path shares a **process-global cubecl client/device** (a cached
`GpuContext` singleton). Running GPU tests in parallel launches multiple
kernels concurrently on that one shared client, which intermittently corrupts
results (you'll see `alive=0, mean steps=0, zero tally` - non-deterministic).
So GPU tests **must run single-threaded**. There is a cargo alias for this:

```bash
cargo test-gpu            # = test -p yamc-gpu -p yamc --features yamc/gpu --release -- --test-threads=1
```

or spell it out:

```bash
cargo test -p yamc-gpu --release -- --test-threads=1                 # GPU kernel tests
cargo test -p yamc --features gpu --release -- --test-threads=1      # GPU integration tests
```

(On machines with no f64-capable Vulkan adapter these tests self-skip, so a
plain `cargo test --workspace` stays correct there - the flag only matters on a
real GPU box. The same applies in user code: each `model.simulate_transport(
compute='gpu')` call resets the shared client, so back-to-back calls are safe,
but only one GPU transport runs at a time within a process.)

On AMD GPUs, Mesa's driver (RADV) needs `RADV_PERFTEST=cswave32` to compile the
neutron kernels correctly. `.cargo/config.toml` sets it for `cargo test` and
`cargo run`, and `import yamc` sets it in Python. Set it yourself when running a
built test binary directly.

## 5. Build the Python Extension

(Optional) Create a Python virtual environment:
```bash
sudo apt install python3-venv
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

Build and install the Python module in editable mode. The wheel is defined by
`packages/yamc/pyproject.toml`, not by anything at the repo root, so the
package directory is what gets installed:
```bash
pip install -e packages/yamc
```

This compiles the Rust extension through the maturin build backend (in release mode) and installs `yamc` as an editable package. Edits to the Python sources under `packages/yamc/python/yamc/` are picked up immediately; after changing Rust code, re-run `pip install -e packages/yamc` to rebuild. The default features include `mesh` and `cad`.

Add the optional extras you need:
```bash
pip install -e "packages/yamc[test]"  # what the test suite imports (pytest, pyarrow, h5py, xarray, pandas)
pip install -e "packages/yamc[dev]"   # everything: test, plus maturin, cadquery, mypy, matplotlib
```

`test` and `dev` are for working on yamc, so the user documentation does not
list them. Both are defined in `packages/yamc/pyproject.toml`, and CI installs
each wheel with `[test]`, so a new test dependency is added there and nowhere
else. yani has the same two extras (`packages/yani[test]`, `packages/yani[dev]`).

For an MPI-enabled build (which requires the `mpi` cargo feature and a local MPI install), see the [installation guide](https://fusion-energy.github.io/yamc-and-yani/yamc/installation/).

> You can also build the extension directly with [maturin](https://www.maturin.rs/) from inside the package directory (for example `cd packages/yamc && maturin develop`, or `maturin build` to produce a standalone abi3 wheel) if you want finer control over the cargo features or build profile. maturin has no flag that points at a pyproject, its `-m` takes a Cargo manifest, so the package directory has to be the working directory. See the [maturin documentation](https://www.maturin.rs/) for details.

### Building for the machine you will run on

The published wheels target a baseline x86-64, so they run anywhere. If you are
building from source **on the machine that will run it** -- a cluster node, a
workstation -- you can let the compiler use that machine's instruction set:

```bash
RUSTFLAGS="-C target-cpu=native" pip install -e packages/yamc
```

Measured at about **3%** on the CRAM solve (`docs/developer/transmute_speed.md` has the
numbers and the two flags that turned out to be worth nothing). Modest, and it
costs nothing but a rebuild.

> **Never put this in a published wheel.** `native` emits whatever instructions
> the build machine happens to have, so the result crashes with an illegal
> instruction on any older CPU that lacks them, and under Rosetta 2. It is a
> from-source option for a known machine, which is why it is not in
> `.cargo/config.toml`.

Note that `[target.<triple>] rustflags` in `.cargo/config.toml` *replaces*
`[build] rustflags` rather than merging with it, so per-target flags there are
easy to get wrong; passing `RUSTFLAGS` on the command line avoids the question.

## 6. Run Python Tests

The transport, coupled-photon, N1S and transmutation regression references are
generated by yamc with fixed seeds and the local Arrow fixtures. They detect
changes in yamc; they are not evidence of agreement with another transport code.
The full transmutation chain, including MT=5, is used where supported. Nuclides
whose supplied MT=5 data are refused retain their MT=5-free inventory regression
and a separate full-chain refusal check; the reference records that distinction.
A separate check derives MT=5 production and decay from the evaluation data. Dose coefficients are checked
against published ICRP table entries, without an optional comparison-code import.

After an intentional physics or data change, regenerate the references with:

```bash
python packages/yamc/tests/regression_tests/generate_reference_data.py
```

The generator also accepts `--types` and `--nuclides` to update selected cases.
Reference updates must explain the change in the PR, including the data release
when applicable. The JSON records the generator, version, source commit, library
and seed. Missing references or references from another generator fail the tests.
Same-seed primary results use tight floating-point tolerances; comparisons between
different estimators retain statistical tolerances.

Validation against an independent transport code lives in `vv/` in this
repository, which builds each benchmark model in yamc from a spec in
[yamc-and-yani-verification-and-validation](https://github.com/fusion-energy/yamc-and-yani-verification-and-validation)
and grades it against the OpenMC records stored beside the spec. Every
pull request builds and runs each of those models with a handful of particles
(`pytest vv/tests`), so an API change that breaks one fails there; see
`vv/README.md`. The full comparison runs locally rather than in CI, as the
release check (see [Before tagging a yamc release](#before-tagging-a-yamc-release)).
Each release's graded results are shown on the
[V&V site](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/),
built from that repository and the records attached to the releases.
A self-reference update must
also be reviewed against this independent validation; updating the goldens
alone does not establish correctness.

Install test dependencies (h5py is among them only to read back the files the
VTK-HDF tests write):
```bash
pip install -e "packages/yamc[test]"
```

Run tests (the same downloaded fixtures as the Rust suite; pytest stops with the
fetch command if they are missing):
```bash
python scripts/fetch_test_fixtures.py     # once, if not already done
pytest packages/yamc/tests/
```

That command covers the CAD tests too, since `packages/yamc/tests/cad/`
sits inside it, and they self-skip unless cadquery is installed (they build
their assemblies with it; yamc itself meshes CAD with springrep and needs no
extra). To install it and run just that tier:
```bash
pip install -e "packages/yamc[test]" "cadquery>=2.8.0"
pytest packages/yamc/tests/cad/
```

A bare `pytest` from the repo root runs all three Python suites: the yamc tests
above, `packages/yani/tests/` and `pytests/parity/`. The latter two need
the standalone `yani` wheel installed and self-skip without it. The list lives
in `pytest.ini`, which also explains why each suite sits where it does.

## 7. Build Rust API Docs

```bash
cargo doc --workspace --no-deps
python -m webbrowser target/doc/yamc/index.html
```

## 8. Build Python Docs

The user docs are two [MkDocs](https://www.mkdocs.org/) sites, one per code,
each with its own `mkdocs.yml` and `docs/requirements.txt`:

| site | config | served at |
| --- | --- | --- |
| splash page | `docs/index.html` (hand-written) | `/yamc-and-yani/` |
| yamc | `docs/yamc/mkdocs.yml` | `/yamc-and-yani/yamc/` |
| yani | `docs/yani/mkdocs.yml` | `/yamc-and-yani/yani/` |

Both read the type stubs from the installed wheel and the yamc pages execute
their code blocks, so build and install the wheel first. Each site has its own
virtual environment in CI because they pin different `mkdocs-exporter` majors.

```bash
pip install -e packages/yamc
cd docs/yamc
pip install -r docs/requirements.txt && python -m playwright install chromium
mkdocs serve          # live preview at http://127.0.0.1:8000
mkdocs build          # to docs/yamc/site/
python ../shared/check_examples.py && python docs/check_extras.py
```

The same for yani from `docs/yani`, with `pip install -e packages/yani` and
`mkdocs build --strict`.

In CI the `docs` jobs of `ci-python.yml` build both sites from the wheels that
run built, on every pull request. Each merge to main runs `ci-python.yml` again
in its docs-only mode: it builds the Linux wheel of each project, both sites
against them, and assembles the splash page, both sites and both online pages
(yamc-online and yani-online, from `online/`) into one GitHub Pages
deployment, so the published docs follow main. A release run deploys them
again once the wheels are on PyPI. Each online page pins the newest release on
PyPI when it is built, so the pages run the latest release while the docs
describe main, and there is nothing to bump in `online/` after a release;
`ci-pyodide.yml` checks both pages on every pull request with the Pyodide
wheels that run built, and each page's `dev-readme.md` says how to build and
check it locally.
To republish by hand, run `ci-python.yml` from main (Actions > Python CI > Run
workflow) with **deploy docs** ticked and publish left at `none`. Pages must
have Settings > Pages > Source set to "GitHub Actions". A fork deploys its own
Pages site the same way on each merge to its main.

## Photonuclear Data Processing

TENDL gamma evaluations are photonuclear (`NSUB=0`), not photoatomic
(`NSUB=3`). `yamc.convert_photonuclear` and `yani.convert_photonuclear`
preserve one ENDF evaluation as `{Nuclide}.arrow/`:

* `photonuclear.arrow`: each MF=3 cross section, native energy grid, Q values,
  and ENDF interpolation breakpoints and schemes, in eV and barns.
* `photonuclear_sections.arrow`: every original (MF, MT) section, including
  outgoing-particle distributions, retained as ENDF text.
* `version.json`: release provenance, `particle="photonuclear"` and
  `scope="evaluated"`, written last as the completion marker.

`read_photonuclear_from_arrow` validates the tables against the preserved
MF=3 sections and reports the nuclide identity, reaction MTs, per-reaction
energy-point counts and preserved section keys. No NJOY or auxiliary atomic
tabulations are needed. `generate_library` (below) converts TENDL's gamma
sublibrary into these directories under `photonuclear/`, separately from
photoatomic `photon/` data.

This is evaluated-data processing, not photonuclear collision sampling.
The neutron and photoatomic transport loaders cannot consume these sections.
Photon-specific level-scattering kinematics and Kalbach-Mann sampling remain
separate transport work.

## Thermal Scattering Data Processing

A thermal scattering law evaluation (`NSUB=12`, MF=7) gives the scattering
law of one nuclide bound in a material, such as H in water or C in graphite.
`yamc_convert::thermal::convert_thermal` turns one, with the neutron
evaluation of its principal atom, into `thermal/<name>.arrow/` (`c_H_in_H2O`):

* `thermal.arrow`: one row describing the table: its bound nuclides, the
  principal and secondary atoms, energy_max, the temperature labels with kT,
  and the elastic kind.
* `inelastic.arrow`: one record batch per temperature. The incoherent
  inelastic cross section, and for each incident energy the outgoing
  energies, pdf, cdf and 16 equiprobable cosines (float32), as NJOY's THERMR
  and ACER (`iopt=2`) produce them. The pdf and cdf are kept as written.
* `elastic.arrow`: one record batch per temperature, straight from MF=7 MT=2:
  Bragg edges and cumulative factors (coherent), and/or the bound cross
  section per principal atom (SB over M0, as THERMR takes it) and the
  Debye-Waller integral (incoherent).
* `sab.arrow`: one record batch per temperature, the tabulated S(alpha, beta)
  as evaluated.
* `version.json`: provenance, `particle="thermal"`, and `temperature_ranges`,
  the byte range of every temperature's batch in each per-temperature
  section, written last as the completion marker.

Every cross section is per principal atom. A table processed at all of its
evaluation's temperatures is about a fifth of the size of the same data with
the equiprobable cosine pdf and cdf stored.

## Building a Whole Library

`generate_library(keyword, path)`, in both wheels, builds one of the hosted
libraries locally into a folder laid out as its published release, with the
release's `manifest.json` written last. The logic is the native-only
`crates/nuclear-data-build` crate, bound once in
`crates/yani-python/src/library.rs`:

* `recipe.rs`: per keyword, the source archives with their size and sha256
  pins (the library's own, never another's), the parts the release carries,
  the evaluations NJOY cannot process, and the disk a full build needs.
* `sources.rs`, `extract.rs`, `identify.rs`: fetch (with the browser route for
  hosts that refuse scripts), unpack per sublibrary, and name every material
  from its MF=1 MT=451 header.
* `convert.rs`: the memory-budgeted pool over every evaluation, with resume.
* `chain.rs`: the transmutation subsections, staged in `.build/chain/` and
  renamed into `transmutation/<sub>.arrow/`.
* `gates.rs`: completeness against the recipe, read back through the real
  readers, and the chain loading as a chain.
* `index.rs`: each particle's `index.json`.
* `generate.rs`: the order, the lock, `.build/state.json` (release stamp and
  builder), the NJOY and disk checks, and the manifest.
* `carry.rs`: a release built from some parts that carries the rest from the
  library's current release (`carry=`, below).

The publishing repository, `nuclear_data_generation_scripts`, builds every
release with this call and then uploads it.

### Build provenance

Every release records which build of this repository produced it, the way simulation
results record `__commit__`. The identity is `nuclear_data_schema::BuildIdentity`:
the package and version of the wheel that wrote it (`yani-python 0.22.1`, or
`yamc-python 0.24.0` for data a yamc converter wrote; the version is the
installed `yani` or `yamc` distribution's, `unknown` without one), the
commit the extension was compiled from and whether the tree had uncommitted changes, both from the
`YANI_BUILD_COMMIT` and `YANI_BUILD_DIRTY` that `crates/yani-python/build.rs`
embeds (`yani.__commit__`, `yani.__commit_dirty__`). Both are null for an
extension built outside a git checkout. It is written to:

* `manifest.json`, in `provenance`: `builder` (the package and version),
  `builder_commit`, `builder_dirty`, `njoy` (what ran NJOY:
  `endf::njoy::ENGINE`, such as `rustjoy 0.7.0+10d56585, NJOY2016 2016.80`),
  `sources` (each archive with its size and sha256) and `built`
  (per part: the `release` and `converter` that built it, and `njoy` for the
  neutron and thermal parts).
* every `version.json` and `provenance.json` (and the chain's own
  `manifest.json`), as one `converter` stamp:
  `"yani-python 0.22.1 (core <commit>)"`, with `", dirty"` after the commit
  for a tree with changes, or the package alone when the commit is unknown.
  The Python converters (`convert_neutron_transport`, `convert_photon`,
  `convert_photonuclear`, `convert_transmutation`, `convert_branching`) and
  `TransmutationChain.to_arrow` write the same stamp.
* `manifest.json`'s `converters`: each distinct `converter` stamp in the
  release, sorted. A release built by one build lists one.
* `.build/state.json`: `builder`, `builder_commit` and `builder_dirty`. A
  resume compares all three, so a folder started by one commit is not
  finished by another, even at the same `0.0.0.dev0` version.

`generate_library` refuses a whole library from an extension compiled from
uncommitted changes (commit known, dirty), since no commit describes what it
would write. A partial build (`parts`, `nuclides` or `temperatures` given),
whose manifest records those keys and which the publishing scripts refuse to
publish, is allowed. NJOY is built in, so the commit already pins it, and
`njoy` names it for a reader: rustjoy's version and commit, and the NJOY2016
version it ports. A test checks the name against the commit `Cargo.lock`
pins.

### Carried releases

A change to one part (the branching tables, say) can be published without
rebuilding the library, NJOY included: `generate_library(keyword, path,
parts=[...], carry=<manifest.json of the current release>)` builds those parts
and carries every other part over unchanged. The folder holds only the parts
built; the manifest lists them beside the carried files, each entry exactly as
the current release's manifest has it, and the publishing scripts copy those
files from the current release's prefix to the new one. The release is the
whole library, so it is not a partial build: it records no `parts`, and a dirty
extension may not make one. Its `provenance` adds `carried` (the `release`
carried from, its `manifest_sha256` and the `parts` carried), and `built` names
where each part was built, the carried parts as the carried release records
them, so `converters` lists exactly the builds whose files the release holds.

The builder refuses to carry from another library or another format, into a
release that is not newer, when every part is rebuilt, when the release has no
files for a part it would carry, or when the library's pinned sources differ
from the `sources` the carried release records. The last is what keeps a part
built now consistent with the parts carried: a chain subsection built alone
reads every sublibrary the chain is built from (the branching names its product
levels against the library's decay data), exactly as in a whole build.

## Workspace Layout

```
yamc-and-yani/
  crates/
    yamc/           -- Top-level Monte Carlo transport driver (Model,
                       simulate_transport, coupled transmutation, GPU
                       dispatch)
    yamc-particle/  -- Runtime particle state (Particle struct + helpers)
    yamc-source/    -- Particle source specs + spatial/energy/angle samplers
    yamc-geo/       -- CSG geometry primitives (surfaces, regions, BVH, slices);
                       compiles to native and wasm32
    yamc-nuclide/   -- Evaluated neutron nuclear data (Nuclide, Reaction,
                       reaction-product sampling)
    yamc-element/   -- Photoatomic interaction data (Element, photon
                       interaction cross-sections, atomic transitions,
                       TTB table build)
    yamc-materials/ -- Material composition + macroscopic cross sections
    yamc-physics/   -- Collision physics (scatter/inelastic kinematics,
                       secondary photons, TTB emission, N1S photon
                       production, particle banking)
    yamc-rng/       -- The shared PCG stream (per-history and per-secondary
                       seeding); mirrored by the GPU #[cube] twin
    yamc-tallies/   -- Tallies (filters, scores, per-history Welford
                       variance, TransportResults, Arrow IO)
    yamc-units/     -- Unit strings ("W/m3", "kBq/g", "uSv/h"): parsing and
                       conversion factors, shared by tally results and
                       yani's material outputs
    yamc-plot/      -- Shared interactive-plot HTML/JS templating used by
                       Python's Model.plot() and the browser editor
    yamc-vtkhdf/    -- What every to_vtkhdf writes: the VTK-HDF files ParaView
                       opens
    yamc-gpu/       -- GPU compute infra (Vulkan via cubecl, f64 required)
    yamc-convert/   -- Converts ENDF and ACE evaluations into transport Arrow
               data, and preserves evaluated photonuclear data
    yamc-python/    -- pyo3 bindings; built into
                       packages/yamc/python/yamc/_core.so
    yamt/           -- Mesh-based geometry runtime (BVH, Arrow IO)
    yamm/           -- CDT surface mesher with DAG scheduler
    endf/           -- Parser for ENDF-6 formatted evaluated nuclear data
                       files
    nuclear-data-schema/
                    -- The Arrow schema of the simulation-ready nuclear
                       data format, declared once
    nuclear-data-build/
                    -- Builds a whole library from its pinned source
                       archives into a release folder (native only;
                       generate_library)
    yani/           -- CRAM matrix-exponential transmutation solver
    yani-transmute/ -- Transmutation driver over yani (irradiation
                       schedules, multigroup spectrum collapse,
                       per-material inventories, reaction-rate tallies)
    yani-decay/     -- Decay-chain observables (chain enumeration, Bateman
                       activity, activity/decay heat, N1S time-correction
                       factors)
    yani-convert/   -- Converts ENDF decay, fission-yield and neutron
                       evaluations into the transmutation Arrow format yani
                       reads
    yamc-test-cache/
                    -- Finds the cached nuclear-data fixtures the test
                       suites read
    no-stub-gen/    -- No-op stub attributes, for builds that write no .pyi files
    yani-python/    -- pyo3 bindings for the transmutation stack
                       (materials, nuclides, chains, schedules,
                       inventories), shared by both wheels
    yani-wasm/      -- WebAssembly bindings for yani (transmutation and
                       activation in the browser)
    yamc-xs-wasm/   -- WebAssembly bindings the xsplot.com plotters build
                       heating-local (MT 901) and a material's macroscopic
                       cross sections with. Each plotter vendors a build of it
                       in its `pkg/`, whose `CORE_COMMIT` names the commit
  packages/
    yamc/           -- The yamc wheel: pyproject.toml, README.md, licences
      python/
        yamc/       -- Python package (re-exports from yamc._core)
          cad/      -- CAD meshing pipeline behind MeshGeometry.from_cadquery
      tests/        -- Python tests for transport (unit_tests/,
                       integration_tests/, regression_tests/, cad/ and
                       typing/)
    yani/           -- The yani wheel (python/yani/) plus the tests that
                       prove it ships none of the transport stack
  pytests/
    parity/         -- Tests needing both wheels installed at once, which is
                       why they belong to neither package
  pytest.ini        -- Repo-wide pytest config; testpaths lists all three
                       Python suites above
  examples/
    python/         -- Python example scripts (TBR, transmutation, photon
                       transport, MPI, perf matrix, etc.)
  docs/
    index.html      -- Splash page at the root of the docs site
    yamc/, yani/    -- Each code's MkDocs site (mkdocs.yml + docs/)
    developer/      -- This guide
```

The split into many small crates is intentional: `yamc-geo`, `yamc-particle`,
and `yamc-source` are wasm-compatible and free of system dependencies so
they can be reused from the browser build, while `yamc-gpu` and `yamc-plot`
are isolated so they don't pull heavy dependencies (cubecl, plot templating)
into builds that don't need them.

For `yamc-gpu` that isolation is partial: `yamc-python`'s
`default` includes `gpu`, so a plain `cargo build --workspace` or
`maturin develop` does build it. It does real work for the
targets that opt out, which reach `yamc` through
`--no-default-features`: the wasm builds and the ppc64le/riscv64
cross-checks never compile cubecl. And the crate boundary is what makes
`GpuContext::new()` returning `NoF64Adapter` on macOS a clean stub rather
than a build failure.

The transmutation stack is layered so it can be built without transport:
`yani` (solver) and `yani-decay` (chain observables) are leaves, and
`yani-transmute` reaches only `yani`, `yamc-materials`, `yamc-nuclide` and
`yamc-element`. `Model::transmute` in `yamc` is the sole part that needs
transport, because it runs a transport solve per timestep. `yamc-materials`
deliberately does not depend on `yamc-physics`, so materials and collision
physics can be compiled independently of each other.

### Profile the code

High level profile
```bash
# Build with debug symbols in release mode
cargo build --release -p yamc --example tbr
RUSTFLAGS="-C force-frame-pointers=yes" cargo build --release -p yamc --example tbr

# Profile with full call graph
sudo perf record -g --call-graph dwarf ./target/release/examples/tbr

# View interactive report
sudo perf report --no-children

# Or generate text report with full call stacks
sudo perf report --no-children --stdio > perf_report.txt
```

Detailed profile

```bash
RUSTFLAGS="-C force-frame-pointers=yes" cargo build --release -p yamc --example tbr
sudo perf record -g --call-graph dwarf ./target/release/examples/tbr
sudo perf report --no-children --stdio | head -200
```

### Test Coverage

#### Rust coverage

Install `cargo-llvm-cov` and the LLVM tools component (one-time setup):

```bash
cargo install cargo-llvm-cov
rustup component add llvm-tools-preview
```

Run tests with coverage and print a summary to the terminal:

```bash
cargo llvm-cov --workspace
```

Generate an HTML report:

```bash
cargo llvm-cov --workspace --html
python -m webbrowser target/llvm-cov/html/index.html
```

#### Python coverage

Install `pytest-cov` (one-time setup):

```bash
pip install pytest-cov
```

Run Python tests with coverage:

```bash
pytest packages/yamc/tests/ --cov=yamc --cov-report=term-missing
```

Generate an HTML report:

```bash
pytest packages/yamc/tests/ --cov=yamc --cov-report=html
python -m webbrowser htmlcov/index.html
```

### Formatting, linting and checking

The CI runs some checks on the Rust code (fmt check and clippy) and also some checks on the Python code (ruff check). The same checks can be run locally with the use of the pre-commit file.

```bash
pip install pre-commit
pre-commit run --all-files
```

If the pre-commit hooks fail (e.g. due to a missing MPI installation) and you still need to commit, you can skip the hooks with `--no-verify`:

```bash
git commit --no-verify -m "commit message"
```

## Building the wasm blobs

Two `.wasm` and `.js` pairs live under
`packages/yamc/python/yamc/_wasm/` and ship inside the `yamc` wheel:

| files | built from |
| --- | --- |
| `yamc_sim_bg.wasm`, `yamc_sim.js` | `crates/yamc`, `--out-name yamc_sim`, `--no-default-features --features wasm` (no `activation`: a page never runs decay photon transport, a transmutation or data uncertainty) |
| `yamt_bg.wasm`, `yamt.js` | `crates/yamt`, `--features wasm` |

They are not committed. The `wasm-blobs` job in `ci-python.yml` builds them and
the wheel jobs fetch them, so a fresh checkout has none until you build them:

```bash
scripts/build_wasm_blobs.sh
```

Both are read when they are used, not when yamc is built. `Model.to_html()`
base64-embeds `yamc_sim_bg.wasm` into every file it writes. A plot of a mesh
geometry embeds the yamt pair, which re-slices the mesh in the page; without
them the page keeps its first image and says so.

The script passes a `$HOME` remap on the command line because
`.cargo/config.toml` names the CI runner homes and cannot name yours: cargo
does not expand environment variables in `rustflags`. It re-supplies the
`getrandom_backend` cfg at the same time, since a `RUSTFLAGS` environment
variable replaces the target-specific array rather than adding to it. Check the
result with:

```bash
python scripts/check_binary_paths.py packages/yamc/python/yamc/_wasm/*.wasm
```

A `.js` file and its `.wasm` are a matched pair from one `wasm-bindgen`
version, so regenerate both together. `ci-wasm.yml`'s browser test is what
catches a mismatch: it builds cleanly and fails only when run.

## Releasing

Two distributions are published from this repository, and they carry
independent version numbers: `yamc` (the transport wheel) and `yani`
(the standalone transmutation wheel).

### Where the version comes from

The release tag. Each wheel's version is `project.version` in its package's
`pyproject.toml`:

| Distribution | Version field |
| --- | --- |
| `yamc` | `packages/yamc/pyproject.toml` |
| `yani` | `packages/yani/pyproject.toml` |

The committed value is a placeholder, `0.0.0.dev0`, and is never bumped by hand.
When a release is published, every wheel job runs
`scripts/set-wheel-version.sh <package> <version>` with the version the tag
names, before building. Nothing is committed back. A build from an untagged
checkout (`pip install .`, `maturin develop`, a `git+` URL) reports the
placeholder.

The crates' own versions in `crates/yamc-python/Cargo.toml` and
`crates/yani-python/Cargo.toml` are not the wheel's and are not bumped. At
runtime, read the wheel's version with `importlib.metadata.version("yamc")`
(this is what `yamc.__version__` and `yani.__version__` do), not
`CARGO_PKG_VERSION`.

### Tagging a release

A release tag **names every project it publishes and the version each goes out
at**, one project per comma:

```
yamc-0.8.1               yamc alone
yani-0.9.1               yani alone
yamc-0.8.1,yani-0.9.1    both, at their own versions
```

A leading `v` on each version is allowed (`yamc-v0.8.1`), and whitespace
around a comma is ignored. There is no bare `0.8.1` tag: one tag carries one
number, and the two distributions are versioned apart.

Each version must be a valid PEP 440 version without a local `+label`, and is
published in its canonical form: `yamc-0.9.0-rc1` goes out as `0.9.0rc1`.
An invalid version fails the release before any wheel is built.

The flow is therefore:

1. Merge to `main`. No version bump is needed in the PR.
2. Run the V&V release check of each code you release on that commit (see
   [Before tagging a yamc release](#before-tagging-a-yamc-release) and
   [Before tagging a yani release](#before-tagging-a-yani-release)) and review
   what it flags.
3. Tag with the versions to release and publish the GitHub release.
4. `.github/workflows/ci-python.yml` writes those versions into the
   `pyproject.toml` files, builds the wheels and publishes to PyPI.
5. Attach the release check's records to the release (`python vv publish`, see
   [Publishing the V&V records](#publishing-the-vv-records)). The release is
   not finished until they are attached: the next release is checked against
   them.

Before anything is uploaded, the `verify-versions` job fails the release if the
tag names no project, or if a version is already on PyPI. A manual
`workflow_dispatch` publish must give the version in its `yamc_version` /
`yani_version` input, so the placeholder cannot be published.

If a release changes the published data format (`FORMAT_VERSION`, or anything else
in `crates/nuclear-data-schema/src/`), release both `yamc` and `yani`.

### Before tagging a yamc release

Run the release check from the repository root, on the commit you mean to tag:

```bash
python vv run --release-check yamc-cpu@<commit> yamc-gpu@<commit>
```

It builds yamc at that commit the way CI builds the wheel, runs every
transport model on ENDF/B-VIII.1 on every item its spec selects, grades each
result against the OpenMC records in the pinned benchmarks checkout (reduced
chi-squared per bin, in the bands Excellent, Good, Fair and Poor), and lists
every result that dropped a band, moved more than 1 in chi-squared per bin
further from OpenMC, failed or went missing against the newest published run,
plus what improved. It is thousands of yamc results, which takes days rather
than hours, so start it well before the release; it needs the nuclear data the
benchmarks repository describes. A run that stops picks up where it stopped.
The check only reports: review what it flags and decide whether to release.

### Before tagging a yani release

Run the release check from the repository root, on the commit you mean to tag:

```bash
python vv run --release-check yani@<commit>
```

It builds yani at that commit and solves the inventory benchmarks (the IAEA
CoNDERC FNS decay heat and effective cross sections, and fission decay heat;
510 cases) on TENDL-2017 with UKAEA's decay_2012 decay data, the data the
references used. It needs no data beyond what yani fetches. Every case is
graded against FISPACT-II's published results (its band) and the measurement,
and the check lists every case that dropped a band or moved more than 0.1
percentage point of mean |ln(C/R)| further from either than in the newest
published run. Neither reference is assumed right, so a move away is either a
regression or a sign that the reference is wrong there, and the release notes
should say which. The check only reports.

### Publishing the V&V records

Once the GitHub release is made (a draft will do), attach the release check's
records to it, naming the codes as the check was given them:

```bash
python vv publish <tag> yamc-cpu@<commit> yamc-gpu@<commit>
```

```bash
python vv publish <tag> yani@<commit>
```

Every candidate record must come from the tag's commit with no uncommitted
changes. The records are attached as one asset, `vv-yamc.tar.gz` or
`vv-yani.tar.gz`, beside the references they were graded against; records are
never committed. The command can be run again, from any machine: what is
already attached is kept unless a record here replaces it, so a check run
over several sessions or machines is attached piece by piece, and it lists
what still has no record. The newest release with an asset is what the next
release check compares with. `python vv compare` shows what changed between
the records a build has now and that run. It needs `gh`, logged in.

### The Pyodide wheels

A release also publishes a Pyodide (Emscripten) wheel of each project it names,
`yamc-<version>-cp310-abi3-pyemscripten_2026_0_wasm32.whl` and
`yani-<version>-cp310-abi3-pyemscripten_2026_0_wasm32.whl`, next to the
native ones, so `micropip.install("yamc")` or `micropip.install("yani")`
in Pyodide resolves it from PyPI. Their platform tag is the
[PEP 783](https://peps.python.org/pep-0783/) one for the Pyodide release they
are built against (`PYODIDE_VERSION` in `.github/workflows/ci-pyodide.yml`), and
they install only in that Pyodide ABI. They are built with
`--no-default-features`, so they have no TLS download stack, and yamc has
no mesh geometry, CAD or GPU either. Pyodide has no sockets, so the page
installs a data fetcher with `_core._set_data_fetcher`, which `yani-python`
registers for both wheels.

`.github/workflows/ci-pyodide.yml` builds both wheels and runs each inside
Pyodide under Node: a transport for yamc, and an irradiation read back as
activity and decay heat for yani, each against the test fixtures served as
a data release. Pushes and pull requests run it on its own. A run of
`ci-python.yml` that publishes calls it as a reusable workflow for the projects
it publishes, because PyPI's trusted publishers are bound to `ci-python.yml`
and the upload has to come from there: `collect` picks each wheel up with the
native ones, refuses a release of either project without exactly one Pyodide
wheel for it, and the publish jobs upload them with the rest.
`assert-published` then checks that PyPI lists every file that was handed to
each publish job, not only that the version exists.

The wheels are not attached to the GitHub release. PyPI carries the same files,
and serves them with the CORS headers a browser needs to fetch them; GitHub
release assets do not.

### PyPI trusted publishers

Each PyPI project trusts one GitHub environment of this repository's
`ci-python.yml`:

| PyPI project | environment |
| --- | --- |
| `yamc` | `pypi-yamc` |
| `yani` | `pypi-yani` |

PyPI requires a pending trusted publisher to be unique on (owner, repository,
workflow, environment), so the two projects need distinct environments.

### Publishing without a release

`workflow_dispatch` on the same workflow publishes without a tag, for the two
cases where there should not be a release: a first upload that creates the
project on PyPI, and a re-publish of one wheel after a fix. The `yamc_version` /
`yani_version` inputs override the manifests for that run, since neither case has
a tag to check against. A dispatch that publishes builds and uploads the
Pyodide wheel of each project it publishes too, at the overridden version if
one is given.

## Nuclear data downloads

A library keyword (`endf-b8.1`, `fendl-3.2d`, ...) resolves at run time to the
library's current published release, once per process:

1. `https://yamc-data.xsplot.com/<keyword>/latest.json` names the release, its
   `format_version`, and its manifest with the manifest's size and sha256. A
   build reads only `nuclear_data_schema::FORMAT_VERSION`, the one its
   converters stamp, and refuses any other. A data fix that keeps the format
   needs no yamc release. The pointer is asked for with a query naming the
   one-hour window the request is made in,
   `latest.json?release-check=<unix seconds / 3600, rounded down>`, by the
   native and Pyodide downloader and by the browser fetcher alike
   (`yamc_nuclide::storage::release::pointer_url`, whose window is
   `POINTER_WINDOW_SECONDS`). The CDN's edge keeps its own copy of
   `latest.json` for as long as the zone's cache settings say, whatever
   `Cache-Control` the object was uploaded with, and once served a copy 5.8 days
   old that named a deleted release, so every download from an empty cache
   failed with a 404. The edge keys its cache on the query string, so the
   requests of one window are one URL, which the edge answers from one read of
   the origin at each of its locations, and the next window is a URL it has not
   seen, which goes through to the origin. No copy the edge serves is therefore
   older than one window, with no purge on publish and no zone setting needed
   to make it so, and the origin is read once per window per location however
   many processes start (a value of its own per request, used before, sent
   every process start to the origin). The manifest and the release files never
   change and are asked for plainly, so the edge caches them.

   A pointer that moves is seen by everyone within one window at the latest,
   and at once where the publish purges the edge's copies of it, which the
   publishing scripts do (`cdn.py purge-latest` in
   nuclear_data_generation_scripts, a purge by prefix, which reaches every
   query string). A process that starts inside the window where a copy
   survived is still told to read the release the pointer moved away from, so
   that release has to stay on the origin for longer than a window: the
   publishing scripts keep it for seven days (`retire_releases.py`). A check
   that has to see the origin's own answer at once, as
   `scripts/fetch_test_fixtures.py` and the live-origin test do, passes a
   `release-check` value of its own.

   The native and Pyodide downloader also keeps the answer in the cache, as
   `<cache dir>/<keyword>/latest.<window>.json`, byte for byte and named by
   the window it was fetched in. A process that starts later in that window
   reads it and asks the origin nothing, so a machine asks for a library's
   pointer at most once an hour however many processes it starts, and a warm
   cache serves a run with no request at all (and with no wait for a timeout
   when there is no connection). The first process of a later window finds no
   file under its window's name, asks, and replaces the copy. The copy is
   written only once the manifest it names has matched; one that does not
   parse, or whose manifest can no longer be had, is passed over and the
   origin asked; and a cache that cannot be written just means every process
   asks. To make a machine see a pointer that has just moved without waiting
   for the hour, delete that file. In the browser the page's own HTTP cache
   does the same job for the window's URL.
2. `<keyword>/<release>/manifest.json` lists every file of the release with its
   size and sha256. It is checked against the pointer and kept in the cache.
   It is also the index of what the release carries: a nuclide, element or
   transmutation subsection the manifest does not list is reported as not
   available, with the list of what is, and an optional section it does not
   list is simply absent (nothing is probed).
3. Each file a run needs is downloaded from `<keyword>/<release>/<path>`,
   streamed to a temporary file in the cache while its size and sha256 are
   computed, compared with the manifest, fsynced and renamed into place. A
   mismatch is a hard error naming the file, the expected value and the
   received one. Transport failures and 5xx answers are retried.

The cache layout:

```
<cache dir>/<keyword>/latest.<window>.json
<cache dir>/<keyword>/<release>/manifest.json
<cache dir>/<keyword>/<release>/neutron/<Nuclide>.arrow/<section>
<cache dir>/<keyword>/<release>/photon/<Element>.arrow/<section>
<cache dir>/<keyword>/<release>/transmutation/<subsection>.arrow/<section>
```

A file is present in a release folder only once it verified. Every file of a
library a process reads comes from one release: when `latest.json` names a
newer release than the cache holds, the files the run needs are downloaded
from the new release and the switch is logged once ("updated endf-b8.1 from
2026-10-01 to 2026-11-15"). Older release folders are left in place.

A load that reads only some MTs (activation) or some temperatures (transport
at a material temperature) fetches `reactions.arrow`, and for temperatures
`energy.arrow`, as the byte ranges of just those record batches, when they can
be verified. The byte-range index in each nuclide's `version.json` gives every
entry as `[offset, length, "<sha256>"]`, the schema message included, and
`version.json` is itself verified against the manifest before its index is
used. Each batch received is cut back out of the (merged) spans and checked
against its hash; a mismatch is a hard error naming the nuclide, the file, the
MT or temperature, and both hashes, and is not retried. The spliced copy is
cached under `temperatures/` or `subset/` in the nuclide's folder with a record
of what it holds, never under the section's own name, so it is not taken for
the whole verified file. It is logged as `<what>: <keyword> release <release>,
downloaded and verified <n> byte range(s) of <section>, <bytes> of its <total>
bytes -> <folder>`.

An index entry with no hash (a library indexed before hashes existed) cannot
be verified, so a load that needs it downloads that section whole, verified
against the manifest. So does a load that wants every temperature, or every
MT. An origin that ignores the `Range` header sends the whole object, which is
checked against the manifest and cached as the whole file. The hashes are
written by the converter, and `index_reactions` adds them to an already
converted tree (it rewrites only `version.json`), which the publishing scripts
run before building the release manifest.

The wasm32 browser fetcher (`yamc::wasm`) keeps its per-temperature ranges,
which it registers unverified; it verifies every section it fetches whole.

When the origin cannot be reached (DNS, connect, timeout, TLS, a 5xx), yamc
does not fail if the data is already local: it uses the newest cached release
holding every file the run asks for, logs that the origin was unreachable and
which release it used, and records that release in the results. Only a file
missing from the cache is an error then, and the error names it. The first
contact (`latest.json`) has a 3 s connect timeout, a 3 s request timeout and
two attempts, so an offline machine waits at most about 6 s before the cache
is used; data files have a 3 s connect timeout and a 30 s timeout on each read.

Each file a run reads whole is logged as `<what>: <keyword> release <release>,
downloaded and verified <n> file(s), <bytes> bytes -> <folder>` when it was
downloaded, and as `<what>: <keyword> release <release>, from cache <folder>`
when per-file load logging is on.

Results record the release of each library a run used: `TransportResults.runs`
entries carry `data_releases` (`release`, `manifest_sha256`, `format_version`,
`offline`, `converters`), and `TransmutationResults.data_releases`
carries the same. `converters` is the release manifest's list of the builds
that wrote its files (see "Build provenance" below), such as
`["yani-python 0.22.1 (core 250c439e...)"]`; a release published before the
build stamps lists none, and results saved before it was recorded read back
with an empty list. `combine_results` refuses to pool
runs that read different releases of one library.

A local directory passed as a data source is read with no download. One that
holds a release `manifest.json` (a library downloaded or built whole) is a
release folder, and its one path serves every setting: cross sections from
`neutron/` and `photon/`, each transmutation subsection from
`transmutation/<subsection>.arrow/`. Its manifest is parsed once per process
(again only when the file is rewritten), a `format_version` this build does not
read is refused as for a published release, and the files each load reads are
checked against the manifest's sizes (hashes are not checked on load). A
subsection the manifest does not list is refused, naming the subsections it
does carry, and so is a listed file the folder does not hold. Results record
the folder in `data_releases` under its absolute path, with `offline` false.
Any other directory is read as it is, with no manifest check: a converter's
output, a folder of `<Name>.arrow/`, or a chain directory, whose own
`manifest.json` lists `subsections` rather than `files`. Wherever a reactions
or fission-yields source resolves, the folder must hold `reactions.arrow` or
`fission_yields.arrow`: one without it is refused rather than read as a chain
with none, and `False` leaves the part out.

A bare name that is both a keyword and a directory in the working directory
(`endf-b8.1` with a folder `./endf-b8.1` beside it) is refused rather than
guessed at. `./endf-b8.1` or an absolute path names the directory.

