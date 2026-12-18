"""yamc's verification: ``python vv plan`` and ``python vv run`` from the repository root.

Runs the benchmark specs with named yamc builds, each in its own environment,
and files the records in ``vv/records/`` (not committed)::

    python vv plan --models neutron/sphere --libraries endf-b8.1 --codes yamc-cpu==0.28.0
    VV_ITEMS=Fe56,Fe57 python vv run --models neutron/sphere --libraries endf-b8.1 --codes yamc-cpu@main

A code is ``yamc-cpu`` or ``yamc-gpu`` (the backend) with an exact release,
``==<version>`` from PyPI, or a commit of this repository, ``@<ref>``, built
the way CI builds the wheel. Alone, it is the yamc installed where ``vv`` runs,
a working build say, whose records are told apart by its build id. Both backends of one build share its environment.
A build runs in the environment ``vv`` runs in when that has it (a clean
install of that release or commit), and otherwise in a cached one made for it.
The items, libraries and records are :mod:`vv.specproject`'s, so yamc runs the
same items on the same problems as the OpenMC references.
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
from vv.specproject import SpecProject  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BACKENDS = ("yamc-cpu", "yamc-gpu")
REQUIREMENTS = ["numpy", "tomli; python_version < '3.11'"]
WHEEL_FEATURES = "mesh,cad,gpu"
"""The features CI builds the yamc wheel with."""
_CODE = re.compile(r"\s*(yamc-cpu|yamc-gpu)\s*(?:(==|@)\s*([A-Za-z0-9._/+-]+))?\s*")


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


def _installed() -> dict | None:
    """The yamc in the environment ``vv`` runs in: its version, commit and whether it is clean."""
    try:
        import yamc
    except ImportError:
        return None
    return {
        "version": yamc.__version__,
        "commit": yamc.__commit__,
        "dirty": yamc.__commit_dirty__,
    }


def _check(want: dict, python: Path) -> dict:
    """Refuse an environment whose yamc is not the release or commit asked for."""
    probe = "import json, yamc; print(json.dumps([yamc.__version__, yamc.__commit__, yamc.__commit_dirty__]))"
    out = subprocess.run(
        [str(python), "-c", probe], capture_output=True, text=True, check=True
    ).stdout
    version, commit, dirty = __import__("json").loads(out.strip().splitlines()[-1])
    if ("version" in want and version != want["version"]) or (
        "commit" in want and (commit != want["commit"] or dirty)
    ):
        raise RuntimeError(
            f"the environment has yamc {version} at {commit} (dirty: {dirty}), not {want}"
        )
    return {"version": version, "commit": commit}


def build_wheel(commit: str, out: Path) -> Path:
    """yamc's wheel at ``commit`` of this repository, built in a throwaway worktree as CI builds it."""
    with tempfile.TemporaryDirectory(prefix="yamc-build-") as work:
        src = Path(work) / "src"
        _git("worktree", "add", "--detach", "--force", str(src), commit)
        try:
            env = {**os.environ, "CARGO_TARGET_DIR": str(Path(work) / "target")}
            subprocess.run(
                ["bash", "scripts/build_wasm_blobs.sh"], cwd=src, env=env, check=True
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "maturin",
                    "build",
                    "--release",
                    "--features",
                    WHEEL_FEATURES,
                    "-o",
                    str(out),
                    "-i",
                    sys.executable,
                ],
                cwd=src / "packages" / "yamc",
                env=env,
                check=True,
            )
        finally:
            _git("worktree", "remove", "--force", str(src))
    wheels = sorted(out.glob("yamc-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one yamc wheel from the build, found {wheels}")
    return wheels[0]


def _commit_environment(key: str, commit: str) -> Path:
    if environments.is_ready(key):
        return environments.python(key)
    out = environments.ROOT / f"{key}-wheel"
    shutil.rmtree(out, ignore_errors=True)
    wheel = build_wheel(commit, out)
    return environments.ensure(
        key,
        [str(wheel), *REQUIREMENTS],
        check=functools.partial(_check, {"commit": commit}),
    )


def _check_buildable(spec: str) -> None:
    missing = [t for t in ("wasm-pack", "cargo") if shutil.which(t) is None]
    try:
        import maturin  # noqa: F401
    except ImportError:
        missing.append("maturin (pip install maturin)")
    if missing:
        raise ValueError(f"{spec}: building a yamc commit needs {', '.join(missing)}")


class YamcProject(SpecProject):
    name = "yamc verification"
    runner = "yamc_runner"
    runner_path = (HERE,)

    def parse_code(self, spec: str) -> vv.Code:
        m = _CODE.fullmatch(str(spec))
        if m is None:
            raise ValueError(
                f"cannot read code {spec!r}: name one of {list(BACKENDS)} with an exact release or a "
                "commit of this repository, e.g. 'yamc-cpu==0.28.0' or 'yamc-gpu@main'"
            )
        name, op, ref = m.groups()
        here = _installed()
        if op is None:
            if here is None:
                raise ValueError(
                    f"{name}: no yamc is installed here; name a release (==) or a commit (@)"
                )
            return vv.Code(
                spec=name,
                name=name,
                environment_key="here",
                environment=lambda: Path(sys.executable),
                is_ready=lambda: True,
            )
        if op == "==":
            want, key = {"version": ref}, f"yamc-{ref}"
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
                    [f"yamc=={ref}", *REQUIREMENTS],
                    check=functools.partial(_check, want),
                ),
                is_ready=functools.partial(environments.is_ready, key),
            )
        commit = resolve_commit(ref)
        want, key = {"commit": commit}, f"yamc-g{commit[:12]}"
        if here and here["commit"] == commit and not here["dirty"]:
            return self._here(name, op, ref, want)
        return vv.Code(
            spec=f"{name}@{ref}",
            name=name,
            environment_key=key,
            build_seconds=1800.0,
            environment=functools.partial(_commit_environment, key, commit),
            is_ready=functools.partial(environments.is_ready, key),
            check=functools.partial(_check_buildable, f"{name}@{ref}"),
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
        name, op, ref = _CODE.fullmatch(code.spec).groups()
        if op is None:
            import yamc_runner

            build = yamc_runner.identity()["build_id"]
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


PROJECT = YamcProject(BENCHMARKS, HERE / "records")
