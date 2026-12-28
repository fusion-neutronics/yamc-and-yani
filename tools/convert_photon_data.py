# SPDX-License-Identifier: MIT
"""Convert the density effect data out of HDF5 into a plain text form.

`endf` keeps its dependencies minimal, and an HDF5 reader would mean a C
library, so `density_effect.h5` is rewritten as a whitespace-separated text
file. It is left uncompressed: the converter reads it at *runtime*, and xz would
mean a decompressor there.

    DENSITY
    Z <z> <nss> <I> <num_electrons...> <ionization_energy...>
    ...

Floats are written with `repr`, the shortest string that round-trips, so the
conversion is exact rather than nearly exact.

    python tools/convert_photon_data.py --from DIR

Writes `density_effect_sternheimer1982.txt` into `crates/yamc-convert/data`. The
HDF5 file is not in this repository; `DIR` is the directory holding it. See
`crates/yamc-convert/data/README.md`.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Where the converted tabulations are written.
DATA = ROOT / "crates" / "yamc-convert" / "data"

#: The data covers Z = 1 to 100.
MAX_Z = 100


def floats(values) -> str:
    return " ".join(repr(float(v)) for v in values)


def display(path: Path) -> str:
    """`path` relative to the repository when it is inside it, else as given."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


#: Named in the file itself, so it does not need this script to explain it.
DENSITY_HEADER = [
    "# Mean excitation energy I, subshell occupancies and subshell ionization",
    "# energies in eV. Z = 1 to 100.",
    "#",
    "# NIST ESTAR mean excitation energies with Sternheimer, Berger and Seltzer",
    "# (1982). ESTAR publishes through a web form, so there is no archive to",
    "# download and verify. See the README.md beside this file.",
    "#",
    "# Built by tools/convert_photon_data.py from density_effect.h5.",
]


def write(target: Path, lines: list[str]) -> None:
    target.write_text("\n".join(lines) + "\n")
    print(
        f"{display(target)}: {target.stat().st_size / 1e3:.0f} kB",
        file=sys.stderr,
    )


def main() -> None:
    import argparse

    import h5py

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from",
        dest="source",
        type=Path,
        required=True,
        metavar="DIR",
        help="directory holding density_effect.h5",
    )
    args = parser.parse_args()

    out = []

    with h5py.File(args.source / "density_effect.h5", "r") as f:
        out.append("DENSITY")
        for z in range(1, MAX_Z + 1):
            group = f[f"{z:03}"]
            num_electrons = group["num_electrons"][()]
            ionization = group["ionization_energy"][()]
            nss = len(num_electrons)
            assert len(ionization) == nss, f"Z={z}: ragged density effect data"
            out.append(
                f"Z {z} {nss} {float(group.attrs['I'])!r} "
                f"{floats(num_electrons)} {floats(ionization)}"
            )

    write(DATA / "density_effect_sternheimer1982.txt", DENSITY_HEADER + out)


if __name__ == "__main__":
    main()
