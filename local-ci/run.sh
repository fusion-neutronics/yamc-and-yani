#!/usr/bin/env bash
# Run the Linux CI jobs in Docker, away from this machine's toolchains.
#
#   local-ci/run.sh                 every stage
#   local-ci/run.sh lint rust       just those (lint rust wasm python docs pyodide mpi)
#   local-ci/run.sh shell           a shell in the container, the checkout at /work
#
# The checkout (tracked files plus untracked ones that are not ignored, so
# uncommitted work is tested) is copied into the container, so builds never
# touch it. Builds, fixtures and downloads persist in the yamc-ci-* volumes;
# `docker volume rm yamc-ci-cache yamc-ci-cargo yamc-ci-cargo-git` starts from cold.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"

docker build -t yamc-local-ci "$repo/local-ci"

tty=(); [ -t 0 ] && tty=(-it)
exec docker run --rm "${tty[@]}" \
    -v "$repo:/src:ro" \
    -v yamc-ci-cache:/root/.cache \
    -v yamc-ci-cargo:/root/.cargo/registry \
    -v yamc-ci-cargo-git:/root/.cargo/git \
    yamc-local-ci bash /src/local-ci/stages.sh "$@"
