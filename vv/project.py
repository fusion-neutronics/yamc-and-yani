"""yamc's and yani's verification: ``python vv plan`` and ``python vv run`` from the repository root.

Runs the benchmark specs with named builds, each in its own environment, and
files the records in ``vv/records/`` (not committed): yamc the transport
models (:data:`PROJECT`), yani the inventory case models (:data:`YANI`)::

    python vv plan --models neutron/sphere --libraries endf-b8.1 --codes yamc-cpu==0.28.0
    VV_ITEMS=Fe56,Fe57 python vv run --models neutron/sphere --libraries endf-b8.1 --codes yamc-cpu@main
    python vv plan --models inventory/fns_decay_heat --libraries tendl-2017+ukdd-2012 --codes yani

A code is ``yamc-cpu`` or ``yamc-gpu`` (the backend), or ``yani``, with an
exact release, ``==<version>`` from PyPI, or a commit of this repository,
``@<ref>``, built the way CI builds the wheel. Alone, it is the build installed
where ``vv`` runs, a working build say, whose records are told apart by its
build id. Both yamc backends of one build share its environment. A build runs
in the environment ``vv`` runs in when that has it (a clean install of that
release or commit), and otherwise in a cached one made for it. The items,
libraries and records are :mod:`vv.specproject`'s, so every code runs the same
items on the same problems as the references.

Before a release, ``python vv run --release-check <codes>`` runs the release
check's set and compares it with the newest published run, and once the
release is made ``python vv publish <tag> <codes>`` attaches its records to it
(yamc's as ``vv-yamc.tar.gz``, yani's as ``vv-yani.tar.gz``). yamc is graded
against the OpenMC records in the benchmarks checkout, yani against FISPACT-II
and the measurement.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import benchmarks

BENCHMARKS = benchmarks.checkout()

import vv  # noqa: E402  (from the benchmarks checkout)
from vv import environments  # noqa: E402
from vv.grading import GRADES  # noqa: E402
from vv.specproject import SpecProject  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REQUIREMENTS = ["numpy", "tomli; python_version < '3.11'"]


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def resolve_commit(ref: str) -> str:
    """The full hash of ``ref`` in this repository, fetching once if it is unknown."""
    for attempt in range(2):
        try:
            return _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
        except subprocess.CalledProcessError:
            if attempt == 0:
                subprocess.run(
                    ["git", "-C", str(REPO), "fetch", "--quiet", "origin"], check=False
                )
    raise ValueError(f"{ref!r} is not a commit of {REPO}")


def _installed(package: str) -> dict | None:
    """``package`` in the environment ``vv`` runs in: its version, commit and whether it is clean."""
    try:
        m = __import__(package)
    except ImportError:
        return None
    return {
        "version": m.__version__,
        "commit": m.__commit__,
        "dirty": m.__commit_dirty__,
    }


def _check(package: str, want: dict, python: Path) -> dict:
    """Refuse an environment whose ``package`` is not the release or commit asked for."""
    probe = (
        f"import json, {package} as m; "
        "print(json.dumps([m.__version__, m.__commit__, m.__commit_dirty__]))"
    )
    out = subprocess.run(
        [str(python), "-c", probe], capture_output=True, text=True, check=True
    ).stdout
    version, commit, dirty = __import__("json").loads(out.strip().splitlines()[-1])
    if ("version" in want and version != want["version"]) or (
        "commit" in want and (commit != want["commit"] or dirty)
    ):
        raise RuntimeError(
            f"the environment has {package} {version} at {commit} (dirty: {dirty}), not {want}"
        )
    return {"version": version, "commit": commit}


def build_wheel(
    package: str,
    commit: str,
    out: Path,
    wasm: bool = False,
    features: str | None = None,
) -> Path:
    """``package``'s wheel at ``commit`` of this repository, built in a throwaway worktree as CI builds it."""
    with tempfile.TemporaryDirectory(prefix=f"{package}-build-") as work:
        src = Path(work) / "src"
        _git("worktree", "add", "--detach", "--force", str(src), commit)
        try:
            env = {**os.environ, "CARGO_TARGET_DIR": str(Path(work) / "target")}
            if wasm:
                subprocess.run(
                    ["bash", "scripts/build_wasm_blobs.sh"],
                    cwd=src,
                    env=env,
                    check=True,
                )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "maturin",
                    "build",
                    "--release",
                    *(["--features", features] if features else []),
                    "-o",
                    str(out),
                    "-i",
                    sys.executable,
                ],
                cwd=src / "packages" / package,
                env=env,
                check=True,
            )
        finally:
            _git("worktree", "remove", "--force", str(src))
    wheels = sorted(out.glob(f"{package}-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(
            f"expected one {package} wheel from the build, found {wheels}"
        )
    return wheels[0]


def _check_buildable(spec: str, wasm: bool) -> None:
    missing = [t for t in ("wasm-pack", "cargo")[not wasm :] if shutil.which(t) is None]
    try:
        import maturin  # noqa: F401
    except ImportError:
        missing.append("maturin (pip install maturin)")
    if missing:
        raise ValueError(f"{spec}: building a commit needs {', '.join(missing)}")


class BuildProject(SpecProject):
    """The specs run by named builds of one of this repository's packages, published on its releases."""

    repository = "fusion-neutronics/yamc-and-yani"

    package = ""
    names: tuple[str, ...] = ()
    """The code names, e.g. the backends."""
    wasm = False
    """Whether a build first makes the WebAssembly blobs (``scripts/build_wasm_blobs.sh``)."""
    features: str | None = None
    """The features CI builds the wheel with."""
    runner_path = (HERE,)

    @functools.cached_property
    def _code(self) -> re.Pattern:
        return re.compile(
            rf"\s*({'|'.join(map(re.escape, self.names))})\s*(?:(==|@)\s*([A-Za-z0-9._/+-]+))?\s*"
        )

    def _commit_environment(self, key: str, commit: str) -> Path:
        if environments.is_ready(key):
            return environments.python(key)
        out = environments.ROOT / f"{key}-wheel"
        shutil.rmtree(out, ignore_errors=True)
        wheel = build_wheel(self.package, commit, out, self.wasm, self.features)
        return environments.ensure(
            key,
            [str(wheel), *REQUIREMENTS],
            check=functools.partial(_check, self.package, {"commit": commit}),
        )

    def parse_code(self, spec: str) -> vv.Code:
        m = self._code.fullmatch(str(spec))
        if m is None:
            raise ValueError(
                f"cannot read code {spec!r}: name one of {list(self.names)} with an exact release or a "
                f"commit of this repository, e.g. '{self.names[0]}==0.28.0' or '{self.names[-1]}@main'"
            )
        name, op, ref = m.groups()
        here = _installed(self.package)
        if op is None:
            if here is None:
                raise ValueError(
                    f"{name}: no {self.package} is installed here; name a release (==) or a commit (@)"
                )
            return vv.Code(
                spec=name,
                name=name,
                environment_key="here",
                environment=lambda: Path(sys.executable),
                is_ready=lambda: True,
            )
        if op == "==":
            want, key = {"version": ref}, f"{self.package}-{ref}"
            if here and here["version"] == ref and not here["dirty"]:
                return self._here(name, op, ref, want)
            return vv.Code(
                spec=f"{name}=={ref}",
                name=name,
                environment_key=key,
                build_seconds=120.0,
                environment=functools.partial(
                    environments.ensure,
                    key,
                    [f"{self.package}=={ref}", *REQUIREMENTS],
                    check=functools.partial(_check, self.package, want),
                ),
                is_ready=functools.partial(environments.is_ready, key),
            )
        commit = resolve_commit(ref)
        want, key = {"commit": commit}, f"{self.package}-g{commit[:12]}"
        if here and here["commit"] == commit and not here["dirty"]:
            return self._here(name, op, ref, want)
        return vv.Code(
            spec=f"{name}@{ref}",
            name=name,
            environment_key=key,
            build_seconds=1800.0,
            environment=functools.partial(self._commit_environment, key, commit),
            is_ready=functools.partial(environments.is_ready, key),
            check=functools.partial(_check_buildable, f"{name}@{ref}", self.wasm),
        )

    @staticmethod
    def _here(name, op, ref, want) -> vv.Code:
        return vv.Code(
            spec=f"{name}{op}{ref}",
            name=name,
            environment_key=f"here:{want}",
            environment=lambda: Path(sys.executable),
            is_ready=lambda: True,
        )

    def accepts(self, code: vv.Code):
        name, op, ref = self._code.fullmatch(code.spec).groups()
        if op is None:
            build = __import__(self.runner).identity()["build_id"]
            return lambda r: r.get("code_identity", {}).get("build_id") == build
        if op == "==":
            return lambda r: (
                r.get("code_identity", {}).get("version") == ref
                and not r.get("code_identity", {}).get("dirty")
            )
        commit = resolve_commit(ref)
        return lambda r: (
            r.get("code_identity", {}).get("commit") == commit
            and not r.get("code_identity", {}).get("dirty")
        )


class YamcProject(BuildProject):
    """yamc on the transport models, graded against the OpenMC records in the benchmarks checkout."""

    name = "yamc verification"
    package, names, runner = "yamc", ("yamc-cpu", "yamc-gpu"), "yamc_runner"
    wasm, features = True, "mesh,cad,gpu"
    asset, graded_against = "vv-yamc.tar.gz", ("openmc",)
    release_check = vv.ReleaseCheck(
        models=vv.ALL,
        libraries=["endf-b8.1"],
        references=[],
        bands=GRADES,
        environment={"VV_ITEMS": None},
        tolerance=1.0,  # chi2/N: a move by Monte Carlo noise alone is flagged only by its band
    )

    def fixed_records(self, model: str, library: str) -> list[Path]:
        measured = self.benchmarks / self.specs[model][0] / "measurement"
        return self.checkout_records(model, library, "openmc") + sorted(
            measured.glob("*.json")
        )


class YaniProject(BuildProject):
    """yani on the inventory case models, whose references are a measurement and FISPACT-II's published results."""

    name = "yani verification"
    package, names, runner = "yani", ("yani",), "yani_runner"
    case_models = True
    asset, graded_against = "vv-yani.tar.gz", ("fispact-ii", "measurement")
    release_check = vv.ReleaseCheck(
        models=vv.ALL,
        libraries=["tendl-2017+ukdd-2012"],
        references=[],
        bands=GRADES,
        environment={"VV_ITEMS": None},
        tolerance=0.1,  # percentage points of mean |ln(C/R)|
    )

    def fixed_records(self, model: str, library: str) -> list[Path]:
        folder = self.benchmarks / self.specs[model][0]
        return sorted(
            p
            for ref in ("measurement", "fispact-ii")
            for p in (folder / ref).glob("*.json")
        )


PROJECT = YamcProject(BENCHMARKS, HERE / "records")
YANI = YaniProject(BENCHMARKS, HERE / "records")
