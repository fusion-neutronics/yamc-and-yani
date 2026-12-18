# vv: verification and validation of yamc and yani

The yamc and yani half of the V&V: the code that builds each benchmark model in
yamc (and, later, yani) and runs it. Everything else, the model specs, grading
bands, OpenMC and FISPACT-II results, measurements and the `vv` package, lives
in [yamc-and-yani-verification-and-validation](https://github.com/fusion-neutronics/yamc-and-yani-verification-and-validation),
pinned here by `TAG` in `benchmarks.py`. The plan is #106.

This folder is in no wheel and no docs build.

| file | what it does |
|---|---|
| `benchmarks.py` | the pinned benchmarks: clones the tag into `vv/.benchmarks/<tag>` on first use and makes its `vv` package importable |
| `yamc_runner.py` | builds a spec's problem as a `yamc.Model`, runs it, and returns results in the shape the OpenMC runner returns; `deplete` does the same for a depletion model |
| `tests/test_build.py` | every spec builds and runs (or depletes) in yamc with 100 particles: the pull request check |

## Running the check

With yamc installed (a wheel, or `maturin develop` in `packages/yamc`):

```bash
pytest vv/tests
```

The first run clones the benchmarks repository at the pinned tag and fetches the
nuclear data the specs name. To change a spec and the yamc side together before
the spec is tagged, point `YAMC_VV_BENCHMARKS` at a working copy of the
benchmarks repository.

A change to yamc's API that breaks a model fails here, in the pull request that
makes it. Fix `yamc_runner.py` in the same pull request.
