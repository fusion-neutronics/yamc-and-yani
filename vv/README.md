# vv: verification and validation of yamc and yani

The yamc and yani half of the V&V: the code that builds each benchmark model in
yamc or yani and runs it. Everything else, the model specs, grading
bands, OpenMC and FISPACT-II results, measurements and the `vv` package, lives
in [yamc-and-yani-verification-and-validation](https://github.com/fusion-neutronics/yamc-and-yani-verification-and-validation),
pinned here by `TAG` in `benchmarks.py`. The plan is #106.

This folder is in no wheel and no docs build.

| file | what it does |
|---|---|
| `benchmarks.py` | the pinned benchmarks: clones the tag into `vv/.benchmarks/<tag>` on first use and makes its `vv` package importable |
| `yamc_runner.py` | builds a spec's problem as a `yamc.Model`, runs it, and returns results in the shape the OpenMC runner returns; `deplete` does the same for a depletion model; `simulate` and `identity` are what `vv run` calls |
| `yani_runner.py` | solves an inventory case model's problem in yani, returning the densities, decay heat and fissions the measured quantity is derived from |
| `project.py`, `vv.toml`, `yani.toml`, `__main__.py` | the yamc and yani projects: `python vv plan` and `python vv run` from the repository root |
| `tests/test_build.py` | every spec builds and runs (or depletes) in yamc with 100 particles: the pull request check |
| `tests/test_project.py` | the yamc project's codes and records, and that `python vv` starts |
| `tests/test_yani.py` | the yani project, and one case of every inventory model solved in yani (skipped without yani) |

## Running the benchmarks

From the repository root, with the libraries' OpenMC data below
`$VV_NUCLEAR_DATA` (default `~/nuclear_data`), which is where the items come
from (see `vv.specproject` in the benchmarks repository):

```bash
python vv plan --models neutron/sphere --libraries endf-b8.1 --codes yamc-cpu==0.28.0 yamc-cpu@main
VV_ITEMS=Fe56,Fe57 python vv run --models all --libraries endf-b8.1 --codes yamc-cpu
```

yani runs the inventory case models, whose libraries are combinations of
evaluations that yani fetches itself, so no data folder is needed:

```bash
python vv run --models inventory/fns_decay_heat --libraries tendl-2017+ukdd-2012 --codes yani
```

`python vv` is yani's project when every code given is a yani build, and yamc's
otherwise. A code is `yani`, or `yamc-cpu` or `yamc-gpu`, with a PyPI release (`==0.28.0`), a commit
of this repository (`@main`, built the way CI builds the wheel, which needs
`cargo` and `maturin`, and for yamc `wasm-pack`), or nothing for the build
installed here.
Each build runs in its own cached environment unless it is the one installed
here. Records go to `vv/records/`, which is not committed: a stopped run picks
up where it stopped. `VV_ITEMS` narrows a run to some items, or the first N.

Before a release, `python vv run --release-check yamc-cpu@<commit> yamc-gpu@<commit>`
(or `yani@<commit>`) runs the fixed release-check set and compares its grades
with the newest published run, and once the release is made
`python vv publish <tag> <codes>` attaches those records to it. yamc is graded
against the OpenMC records in the benchmarks checkout, yani against FISPACT-II
and the measurement. See "Releasing" in `docs/developer/developer_info.md`.

## Running the check

With yamc or yani installed (a wheel, or `maturin develop` in `packages/yamc`
or `packages/yani`):

```bash
pytest vv/tests
```

The first run clones the benchmarks repository at the pinned tag and fetches the
nuclear data the specs name. To change a spec and the yamc side together before
the spec is tagged, point `YAMC_VV_BENCHMARKS` at a working copy of the
benchmarks repository.

A change to yamc's API that breaks a model fails here, in the pull request that
makes it. Fix `yamc_runner.py` or `yani_runner.py` in the same pull request.
