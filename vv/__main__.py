"""``python vv <command>`` from the repository root: the ``vv`` command on this repository's project.

The ``vv`` package comes from the pinned benchmarks checkout (``benchmarks.py``),
so it is not installed; see ``project.py`` for the codes and ``vv plan --help``.
Given only yani codes (``--codes yani==0.30.0``, or ``publish <tag> yani@<tag>``) it is yani's project, on the
inventory case models (``yani.toml``); otherwise yamc's (``vv.toml``).
"""

import argparse
import sys
from pathlib import Path

import benchmarks

benchmarks.checkout()

from vv.cli import main  # noqa: E402


def config(argv: list[str]) -> str:
    """``yani.toml`` when every code ``argv`` names is a yani build, else ``vv.toml``."""
    ap = argparse.ArgumentParser(add_help=False)
    for flag in ("--codes", "--release-check"):
        ap.add_argument(flag, nargs="+", default=[])
    known, rest = ap.parse_known_args(argv)
    codes = [c.strip() for c in known.codes + known.release_check]
    if rest[:1] == ["publish"]:  # vv publish <tag> <code>...
        codes += [c.strip() for c in rest[2:] if not c.startswith("-")]
    return (
        "yani.toml" if codes and all(c.startswith("yani") for c in codes) else "vv.toml"
    )


if __name__ == "__main__":
    sys.exit(main(config=Path(__file__).resolve().parent / config(sys.argv[1:])))
