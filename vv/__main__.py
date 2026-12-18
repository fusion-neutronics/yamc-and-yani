"""``python vv <command>`` from the repository root: the ``vv`` command on this repository's project.

The ``vv`` package comes from the pinned benchmarks checkout (``benchmarks.py``),
so it is not installed; see ``project.py`` for the codes and ``vv plan --help``.
"""

import sys
from pathlib import Path

import benchmarks

benchmarks.checkout()

from vv.cli import main  # noqa: E402

sys.exit(main(config=Path(__file__).resolve().parent / "vv.toml"))
