# The Linux side of .github/workflows, in one image, for running CI locally
# while the repository is private. Built by local-ci/run.sh; see its README.
FROM debian:trixie
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/root/.cargo/bin:/opt/node/bin:$PATH \
    CARGO_TERM_COLOR=always \
    CARGO_NET_RETRY=10

# Debian's python3 is 3.13 with a shared libpython, which the yamc-python test
# binary links against (ci-rust.yml pins 3.13 for the same reason). firefox-esr
# is for `wasm-pack test --firefox`, the cross gcc for the aarch64 check,
# openmpi and libclang (mpi-sys runs bindgen) for the MPI job.
RUN apt-get -o Acquire::Retries=5 update && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        build-essential pkg-config cmake curl ca-certificates git rsync xz-utils \
        python3 python3-dev python3-venv libpython3-dev libhdf5-dev \
        firefox-esr gcc-aarch64-linux-gnu g++-aarch64-linux-gnu \
        libopenmpi-dev openmpi-bin libclang-dev \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL "https://github.com/astral-sh/uv/releases/latest/download/uv-$(uname -m)-unknown-linux-gnu.tar.gz" \
    | tar -xz --strip-components=1 -C /usr/local/bin

RUN arch=$(dpkg --print-architecture | sed 's/amd64/x64/') \
    && v=$(curl -fsSL https://nodejs.org/dist/index.json | python3 -c 'import json,sys; print(next(r["version"] for r in json.load(sys.stdin) if r["version"].startswith("v22.")))') \
    && mkdir /opt/node && curl -fsSL "https://nodejs.org/dist/$v/node-$v-linux-$arch.tar.xz" | tar -xJ --strip-components=1 -C /opt/node

RUN curl -fsSL -o /tmp/rustup-init "https://static.rust-lang.org/rustup/dist/$(uname -m)-unknown-linux-gnu/rustup-init" \
    && chmod +x /tmp/rustup-init && /tmp/rustup-init -y --profile minimal --component rustfmt,clippy && rm /tmp/rustup-init \
    && rustup target add wasm32-unknown-unknown wasm32-unknown-emscripten aarch64-unknown-linux-gnu \
        powerpc64le-unknown-linux-gnu riscv64gc-unknown-linux-gnu

RUN curl -fsSL "https://github.com/cargo-bins/cargo-binstall/releases/latest/download/cargo-binstall-$(uname -m)-unknown-linux-musl.tgz" \
    | tar -xz -C /root/.cargo/bin \
    && cargo binstall -y --locked cargo-nextest wasm-pack \
    && cargo install --locked --features cli cargo-about@0.9.0 \
    && cargo nextest --version && wasm-pack --version && cargo about --version

# The system libraries Playwright's Chromium needs. The browsers themselves
# are fetched at run time, at each lockfile's version, into the cache volume.
RUN npx -y playwright install-deps chromium && rm -rf /var/lib/apt/lists/*

# Everything that is slow to recreate lives under /root/.cache, one volume
# that run.sh keeps between runs: the build, the nuclear-data fixtures,
# pyodide's cross-build environment, and the uv, npm and Playwright caches.
ENV CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
    CARGO_TARGET_DIR=/root/.cache/target \
    npm_config_cache=/root/.cache/npm \
    PLAYWRIGHT_BROWSERS_PATH=/root/.cache/ms-playwright

WORKDIR /work
