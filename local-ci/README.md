# Local CI

The Linux jobs of `.github/workflows`, run in Docker while the repository is
private and GitHub Actions is off. A stopgap: `.github/` is untouched, and this
folder can be deleted once the repository is public again.

```bash
local-ci/run.sh                # every stage
local-ci/run.sh lint rust      # some stages
local-ci/run.sh shell          # a shell in the container, the checkout at /work
```

The checkout, uncommitted work included, is copied into the container, so the
run never writes to it and your own toolchains, venvs and cargo config play no
part. Builds, nuclear-data fixtures and downloads persist in Docker volumes, so
only the first run is slow; `docker volume rm yamc-ci-cache yamc-ci-cargo
yamc-ci-cargo-git` starts from cold. Give Docker about 80 GB of disk: the image
is 7 GB and the cache volume passes 50 GB, most of it the debug build the Rust
tests link (CI frees 25 GB on its runner for the same reason).

| stage     | copies                                                                 |
|-----------|------------------------------------------------------------------------|
| `lint`    | cargo fmt, clippy `-D warnings`, ruff                                   |
| `rust`    | ci-rust.yml: build, nextest (fixtures and NJOY required), doc tests, cargo doc, examples, cross checks |
| `wasm`    | ci-wasm.yml: yamc wasm build and Firefox tests, yani-wasm              |
| `python`  | ci-python.yml: wasm blobs, both wheels, yani, yamc, CAD and parity tests, stubs and typing |
| `docs`    | ci-python.yml docs: both sites built against the wheels built here     |
| `pyodide` | ci-pyodide.yml: both Pyodide wheels, their smoke tests, both online pages |
| `mpi`     | ci-python.yml test-mpi, Linux half                                     |

Not covered: macOS, Windows, aarch64 Linux, GPU, Python versions other than
the newest, coverage, licence and commit-author checks, and anything that
publishes. Each stage names the workflow job it copies; when a workflow
changes, change `stages.sh` to match.
