"""The benchmarks this V&V runs against, pinned to one tag of
fusion-neutronics/yamc-and-yani-verification-and-validation.

That repository holds the specs, the reference records, the measurements and
the ``vv`` package. All of them come from the same checkout at :data:`TAG`, so
the package and the data it reads can never drift apart. Bumping :data:`TAG` is
how a new spec, band or reference reaches this repository.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

TAG = "0.5.0"
URL = "https://github.com/fusion-neutronics/yamc-and-yani-verification-and-validation"
HERE = Path(__file__).resolve().parent


def checkout() -> Path:
    """The benchmarks checkout, with its ``vv`` package importable.

    ``YAMC_VV_BENCHMARKS`` names a working copy to use instead, for changing a
    spec and the yamc side together before the change is tagged. Otherwise the
    tag is cloned into ``vv/.benchmarks/<TAG>`` on first use.
    """
    path = Path(os.environ.get("YAMC_VV_BENCHMARKS") or HERE / ".benchmarks" / TAG)
    if not path.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--depth",
                "1",
                "--branch",
                TAG,
                URL,
                str(path),
            ],
            check=True,
        )
    src = str(path / "packages" / "vv" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return path


def spec_paths(domain: str = "transport") -> list[Path]:
    """Every model spec of ``domain``, measured or not."""
    root = checkout()
    return sorted(
        [
            *root.glob(f"experiments/{domain}/*/*/spec.toml"),
            *root.glob(f"reference-codes/{domain}/*/*/spec.toml"),
        ]
    )
