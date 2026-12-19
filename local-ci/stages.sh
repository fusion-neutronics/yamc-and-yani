#!/usr/bin/env bash
# The Linux jobs of .github/workflows, run inside the local-ci image. Each stage
# names the workflow job it copies: when a workflow changes, change the stage.
set -euo pipefail
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 MPLBACKEND=Agg
pyodide_env() { sed -n "s/^  $1: *//p" .github/workflows/ci-pyodide.yml; }

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

# Fresh copy of the checkout, uncommitted work included, as its own commit, so
# the stub drift check and the wheels' __commit__ stamp have a clean HEAD.
snapshot() {
    git config --global --add safe.directory '*'
    git -C /src ls-files -z -co --exclude-standard |
        rsync -a --from0 --ignore-missing-args --files-from=- /src/ /work/
    git init -q && git add -A
    git -c user.name=local-ci -c user.email=local-ci@localhost commit -qm snapshot
    export GITHUB_SHA; GITHUB_SHA=$(git rev-parse HEAD)
}

fixtures_done=
fixtures() { [ -n "$fixtures_done" ] || { step fixtures; python3 scripts/fetch_test_fixtures.py; fixtures_done=1; }; }

# venv NAME PYTHON PACKAGES...: a fresh uv venv, activated.
venv() {
    local name=$1 py=$2; shift 2
    uv venv -q --clear -p "$py" "/work/.venvs/$name"
    source "/work/.venvs/$name/bin/activate"
    [ $# -eq 0 ] || uv pip install -q "$@"
}

# ci-rust.yml build_and_test (fmt and clippy) and ci-python.yml stubs-typing (ruff).
stage_lint() {
    step cargo fmt; cargo fmt --check --all
    step clippy; cargo clippy --workspace --lib --bins --tests --examples -- -D warnings
    step ruff; uvx -q ruff@0.15.22 check .
}

# ci-rust.yml build_and_test.
stage_rust() {
    fixtures
    venv njoy /usr/bin/python3 --extra-index-url https://shimwell.github.io/wheels njoy2016==2016.80.post8
    command -v njoy
    step build; cargo build --workspace; cargo build -p yamc-convert --bins
    step nextest; YAMC_REQUIRE_FIXTURES=1 YAMC_REQUIRE_NJOY=1 cargo nextest run --workspace --profile ci
    step doc tests; cargo test --workspace --doc --exclude yamc-python --exclude yani-python
    step cargo doc; cargo doc --workspace --no-deps
    step examples
    for e in test_sampling test_real_sampling materials_demo tbr flux_example; do cargo run -p yamc --example $e; done
    cargo run -p yamt --example benchmark --release
    step cross checks
    cargo check --workspace --target aarch64-unknown-linux-gnu
    for t in powerpc64le-unknown-linux-gnu riscv64gc-unknown-linux-gnu; do
        cargo check -p yamc --no-default-features --features arrow,download --target "$t"
    done
    deactivate
}

# ci-wasm.yml build_and_test and yani_wasm.
stage_wasm() {
    fixtures
    step yamc wasm
    (cd crates/yamc && wasm-pack build --target web --features wasm)
    cargo test -p yamc --features wasm-test --lib \
        --test wasm_sample_slice --test wasm_fetch_browser --test wasm_ranged_store \
        --test wasm_simulation --test wasm_simulation_natural_li --test wasm_thermal_store
    (cd crates/yamc && RUST_BACKTRACE=full wasm-pack test --headless --firefox --features wasm-test)
    step yani-wasm
    (cd crates/yani-wasm && wasm-pack build --target web --out-dir pkg)
    cargo test -p yani-wasm --locked
}

# ci-python.yml wasm-blobs, linux and yani-wheel: native wheels into dist/.
wheels_done=
wheels() {
    [ -z "$wheels_done" ] || return 0
    step wasm blobs
    bash scripts/build_wasm_blobs.sh
    python3 scripts/check_binary_paths.py packages/yamc/python/yamc/_wasm/*.wasm
    cargo check -p yamc-plot --features mesh
    step wheels
    uv python install -q 3.14
    local py; py=$(uv python find 3.14)
    for p in yamc yani; do
        cargo about generate about.hbs --all-features --locked -o packages/$p/THIRD-PARTY-LICENSES.html
    done
    (cd packages/yamc && uvx -q maturin build --release --out /work/dist --features mesh,cad,gpu -i "$py")
    (cd packages/yani && uvx -q maturin build --release --out /work/dist -i "$py")
    python3 scripts/check_binary_paths.py dist/*.whl
    wheels_done=1
}

# ci-python.yml yani-wheel (tests), test, test-cad, parity and stubs-typing.
stage_python() {
    wheels; fixtures
    local yamc yani; yamc=$(ls dist/yamc-*.whl); yani=$(ls dist/yani-*.whl)

    step yani tests; venv yani 3.14 "$yani[test]"
    pytest packages/yani/tests -v; deactivate

    step yamc tests; venv yamc 3.14 "$yamc[test]"
    pytest packages/yamc/tests/
    for e in nuclide_example tbr usage_in_python usage_in_python_cube get_particle_tracks shutdown_dose_changing_machine; do
        python examples/python/$e.py
    done
    deactivate

    step CAD tests; venv cad 3.14 "$yamc[test]" "cadquery>=2.8.0"
    pytest packages/yamc/tests/cad
    pytest $(grep -l 'importorskip("cadquery")' packages/yamc/tests/unit_tests/*.py)
    pytest $(grep -l 'importorskip("vtk")' packages/yamc/tests/unit_tests/*.py)
    # mesh_without_imprinting waits for imprint=False on springrep (#205).
    for e in surface_mesh_simulation tet_mesh_tally two_cubes_with_gap \
        yamt_mixed_mesh_adjacent_cubes yamt_mixed_mesh_hollow_spheres transmutation_coupled_csg_vs_mesh \
        transmutation_independent_csg_vs_mesh benchmark_csg_vs_mesh; do
        python examples/python/$e.py
    done
    deactivate

    step parity; venv parity 3.14 "$yamc[test]" "$yani"
    python - <<'PY'
import os, yamc, yani
assert yamc.Material is not yani.Material
for m in (yamc, yani):
    assert m.__commit__ == os.environ["GITHUB_SHA"], (m.__name__, m.__commit__)
    assert m.__commit_dirty__ is False, m.__name__
PY
    pytest pytests/parity -v; deactivate

    step stubs and typing; venv stubs 3.12 maturin pyright mypy pip
    (cd packages/yamc && maturin develop)
    # stub_gen links libpython, which uv's Python keeps outside the loader's path.
    LD_LIBRARY_PATH=$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))') \
        python scripts/build_stubs.py
    local stubs=(packages/yamc/python/yamc/_core/ packages/yani/python/yani/_core/)
    [ -z "$(git status --porcelain -- "${stubs[@]}")" ] ||
        { git status --short -- "${stubs[@]}"; echo "stubs are out of date: run python scripts/build_stubs.py and commit them" >&2; exit 1; }
    python scripts/check_public_surface.py
    pyright --pythonpath "$(command -v python)" packages/yamc/tests/typing/sample_usage.py
    mypy --python-executable "$(command -v python)" packages/yamc/tests/typing/sample_usage.py
    local out code=0
    out=$(mypy --python-executable "$(command -v python)" --no-error-summary packages/yamc/tests/typing/sample_errors.py 2>&1) || code=$?
    [ "$code" = 1 ] || { echo "$out"; echo "mypy should exit 1 on sample_errors.py, got $code" >&2; exit 1; }
    [ "$(grep -cE 'expression has type "int".*variable has type "str \| dict\[str, str\] \| None"' <<<"$out")" = 2 ] ||
        { echo "both particle settings must reject integer assignments" >&2; exit 1; }
    while IFS= read -r pat; do
        grep -qE -- "$pat" <<<"$out" || { echo "$out"; echo "mypy missed an expected error: $pat" >&2; exit 1; }
    done <<'EOF'
Argument "density".*\[arg-type\]
Argument "scores".*\[arg-type\]
Module has no attribute "cross_section_data"
Literal\[True\].*\[assignment\]
expression has type "bool".*variable has type "str \| None"
Argument "mesh" to "WeightWindowBounds".*expected "RegularRectangularMesh".*\[arg-type\]
Argument "mesh" to "WeightWindowGeneratorDeGVR".*expected "RegularRectangularMesh[^"]*".*\[arg-type\]
Argument "particle" to "WeightWindowGeneratorDeGVR".*\[arg-type\]
EOF
    deactivate
}

# ci-python.yml docs, against the wheels built here.
stage_docs() {
    wheels
    local site extras
    for site in yamc yani; do
        step "docs ($site)"
        extras=
        venv docs-$site 3.12 -r docs/$site/docs/requirements.txt "$site$extras @ file://$(ls /work/dist/$site-*.whl)"
        (
            cd docs/$site
            python -m playwright install chromium
            [ $site = yani ] || python docs/check_extras.py
            if [ $site = yamc ]; then mkdocs build; else mkdocs build --strict; fi
            test -s site/$site-documentation.pdf
            SITE=$site python - <<'PY'
import os, re, pathlib, sys, importlib
site = os.environ["SITE"]
mod = importlib.import_module(site)
html = pathlib.Path("site/api/index.html").read_text()
rendered = set(re.findall(rf'id="{site}\.([A-Za-z_][A-Za-z0-9_]*)"', html))
if site == "yamc":
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html).replace("&#39;", "'"))
    ok = {"Material", "Model"} <= rendered and re.search(r"density.{0,8}float", text)
    sys.exit(0 if ok else "the yamc reference is missing or untyped")
undocumented = {f"{a}_{k}" for a in ("get", "set") for k in (
    "neutron_cross_section_data", "photon_cross_section_data", "transmutation_reactions",
    "transmutation_decay_data", "transmutation_fission_yields", "transmutation_branch_ratios",
    "verbose")}
missing = sorted({n for n in mod.__all__ if not n.startswith("_")} - undocumented - rendered)
sys.exit(f"not in the yani reference: {missing}" if missing else 0)
PY
            python docs/check_examples.py
        )
        deactivate
    done
}

# ci-pyodide.yml pyodide_wheel and online, for both projects.
stage_pyodide() {
    fixtures
    local pv; pv=$(pyodide_env PYODIDE_VERSION)
    venv pyodide-build 3.14 "pyodide-build==$(pyodide_env PYODIDE_BUILD_VERSION)"
    pyodide xbuildenv install "$pv"
    pyodide xbuildenv install-emscripten
    local p
    for p in yamc yani; do
        step "pyodide wheel ($p)"
        rm -rf packages/$p/dist
        cargo about generate about.hbs --all-features --locked -o packages/$p/THIRD-PARTY-LICENSES.html
        features=; [ $p = yamc ] && features=' --features mesh,cad'
        (cd packages/$p && MATURIN_PEP517_ARGS="--no-default-features$features" pyodide build -o dist)
        python3 scripts/check_binary_paths.py packages/$p/dist/*.whl
        rm -rf /work/.venv-pyodide
        pyodide venv /work/.venv-pyodide
        /work/.venv-pyodide/bin/pip install -q packages/$p/dist/*.whl
        /work/.venv-pyodide/bin/python "scripts/pyodide_smoke_test$([ $p = yani ] && echo _yani).py" ~/.cache/yamc
    done
    deactivate
    (cd crates/yani-wasm && wasm-pack build --target web --out-dir pkg)
    for p in yamc yani; do
        step "$p-online page"
        (
            cd online/$p
            node build.mjs --wheel "$(ls /work/packages/$p/dist/*.whl)"
            npm ci
            npx playwright install chromium
            node scripts/fetch-fixtures.mjs .fixtures
            YAMC_FIXTURES=.fixtures YANI_FIXTURES=.fixtures node verify.mjs
            [ $p = yani ] || YAMC_FIXTURES=.fixtures node scripts/check-download-sizes.mjs
        )
    done
}

# ci-python.yml test-mpi (the Linux half).
stage_mpi() {
    fixtures
    step mpi; venv mpi /usr/bin/python3 maturin pytest mpi4py pip
    (cd packages/yamc && YAMC_MPI=1 maturin develop --release --features mesh,cad,gpu,mpi)
    mpirun -np 2 python -c "import yamc; print(f'Rank {yamc.parallel.mpi_rank()} of {yamc.parallel.mpi_size()}')"
    for t in test_mpi test_mpi_host; do
        python -m pytest packages/yamc/tests/$t.py -v
        mpirun -np 2 python -m pytest packages/yamc/tests/$t.py -v
    done
    mpirun -np 2 python examples/python/tbr.py
    YAMC_REQUIRE_FIXTURES=1 cargo test -p yamc --features mpi
    cargo build -p yamc --example tbr --features mpi --release
    mpirun -np 2 "$CARGO_TARGET_DIR/release/examples/tbr"
    deactivate
}

all=(lint rust wasm python docs pyodide mpi)
[ "${1:-}" = shell ] && { snapshot; exec bash; }
stages=("$@"); [ ${#stages[@]} -gt 0 ] || stages=("${all[@]}")
for s in "${stages[@]}"; do
    [[ " ${all[*]} " == *" $s "* ]] || { echo "unknown stage '$s': pick from ${all[*]} or shell" >&2; exit 2; }
done
snapshot
for s in "${stages[@]}"; do "stage_$s"; done
step "passed: ${stages[*]}"
