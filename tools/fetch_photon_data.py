"""Build the Compton profile tabulation from the DABAX copy of Biggs et al.

The profiles are Biggs, Mendelsohn and Mann (1975). The DABAX library holds
them with the total profile the paper prints beside each element's subshells,
and xraylib distributes that file. The totals are what checks the subshells:
each is the occupancy-weighted sum of its row.

Writes `crates/yamc-convert/data/compton_profiles.txt`, a line for each subshell:

    COMPTON
    pz <values...>
    Z <z> <subshell> <electrons> <J...>

The subshells are named as ENDF names them, `K` or `N7`. Biggs does not split the
spin-orbit pairs up to Z = 35: the two subshells of a pair get the same profile
there, and share its electrons as they would in a full pair. There are no binding
energies: they come by name from the evaluation being converted. The ones in the
DABAX file are not Biggs's, and are zero for the outer shells.

Floats are written with `repr`, the shortest string that round-trips.

    python tools/fetch_photon_data.py                      # download and write
    python tools/fetch_photon_data.py --check              # compare, write nothing
    python tools/fetch_photon_data.py --source ComptonProfiles.dat

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "crates" / "yamc-convert" / "data" / "compton_profiles.txt"

URL = (
    "https://raw.githubusercontent.com/tschoonj/xraylib/xraylib-4.1.5/"
    "data/comptonprofiles/ComptonProfiles.dat"
)
SHA256 = "f4ae65a360bc89a95a9a58f626757de74ec29eb450825c1d0e45945d15abba2e"

MAX_Z = 100
N_PZ = 31

#: Values the DABAX file misprints, as (Z, subshell, pz): (printed, right).
#: This one lost its exponent. The total it is part of is 0.057.
MISPRINTS = {(63, "L2", 30.0): (4.61, 0.00461)}

#: Subshells in the file's column order with the electrons each holds, for the
#: elements whose spin-orbit pairs Biggs splits.
CAPACITY = {
    "K": 2,
    "L1": 2, "L2": 2, "L3": 4,
    "M1": 2, "M2": 2, "M3": 4, "M4": 4, "M5": 6,
    "N1": 2, "N2": 2, "N3": 4, "N4": 4, "N5": 6, "N6": 6, "N7": 8,
    "O1": 2, "O2": 2, "O3": 4, "O4": 4, "O5": 6, "O6": 6, "O7": 8,
    "P1": 2, "P2": 2, "P3": 4, "P4": 4,
    "Q1": 2,
}  # fmt: skip

#: The elements of Biggs's ground states that hold each subshell opened after
#: krypton. The others are in every element from there on.
HOLDS = {
    "N4": range(39, 101),
    "N5": range(42, 101),
    "N6": range(58, 101),
    "N7": range(63, 101),
    "O1": [z for z in range(37, 101) if z != 46],
    "O2": range(49, 101),
    "O3": range(51, 101),
    "O4": [57, 58, 64, *range(71, 101)],
    "O5": range(75, 101),
    "O6": range(91, 101),
    "O7": range(95, 101),
    "P1": range(55, 101),
    "P2": range(81, 101),
    "P3": range(83, 101),
    "P4": [89, 90, 91, 92, 93, 96],
    "Q1": range(87, 101),
}

#: The same for the columns of the elements with unsplit pairs, by the first that
#: holds the pair.
UNSPLIT = {
    ("K",): 1, ("L1",): 3, ("L2", "L3"): 5, ("M1",): 11,
    ("M2", "M3"): 13, ("M4", "M5"): 21, ("N1",): 19, ("N2", "N3"): 31,
}  # fmt: skip


def columns(z: int) -> list[tuple[str, ...]]:
    """The subshells that each profile of element `z` covers."""
    if z <= 35:
        return [names for names, first in UNSPLIT.items() if z >= first]
    return [(name,) for name in CAPACITY if z in HOLDS.get(name, (z,))]


def read(text: str) -> dict[int, tuple[list[float], list[list[float]]]]:
    """Occupancies and rows `[pz, total, J...]` of each element."""
    elements: dict[int, tuple[list[float], list[list[float]]]] = {}
    for line in text.splitlines():
        fields = line.split()
        if line.startswith("#S"):
            occupancies, rows = elements[int(fields[1])] = ([], [])
        elif line.startswith("#UOCCUP"):
            occupancies += map(float, fields[1:])
        elif fields and not line.startswith("#"):
            rows.append([float(f) for f in fields])
    return elements


def element(z: int, occupancies: list[float], rows: list[list[float]]) -> list[str]:
    """The lines of element `z`, its subshells named and its totals checked."""
    covered = columns(z)
    holds = [sum(CAPACITY[name] for name in names) for names in covered]
    if len(holds) != len(occupancies) or any(n > most for n, most in zip(occupancies, holds)):
        raise SystemExit(f"Z={z}: occupancies {occupancies} do not fit subshells {covered}")
    if sum(occupancies) != z:
        raise SystemExit(f"Z={z}: {sum(occupancies)} electrons")
    if len(rows) != N_PZ:
        raise SystemExit(f"Z={z}: {len(rows)} momentum values, not {N_PZ}")

    profiles = []
    for pz, total, *values in rows:
        for i, names in enumerate(covered):
            printed, right = MISPRINTS.get((z, names[0], pz), (None, None))
            if values[i] == printed:
                values[i] = right
        # The totals are printed to two figures at high momentum.
        summed = sum(n * j for n, j in zip(occupancies, values))
        if abs(summed / total - 1.0) > 0.055:
            raise SystemExit(f"Z={z} pz={pz}: subshells sum to {summed}, total is {total}")
        profiles.append(values)
    return [
        f"Z {z} {name} {floats([n * CAPACITY[name] / most])} {floats(j)}"
        for names, n, most, j in zip(covered, occupancies, holds, zip(*profiles))
        for name in names
    ]


def floats(values) -> str:
    return " ".join(repr(float(v)) for v in values)


def build(source: bytes) -> str:
    digest = hashlib.sha256(source).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"the source has sha256 {digest}, expected {SHA256}")
    elements = read(source.decode())
    pz = [row[0] for row in elements[1][1]]
    lines = [
        "# Compton profiles J(pz) per subshell, with subshell occupancies. Z = 1 to 100,",
        "# on one grid of 31 momenta. The pairs Biggs leaves unsplit (Z < 36) have the",
        "# same profile twice.",
        "#",
        "# Biggs, Mendelsohn and Mann, At. Data Nucl. Data Tables 16 (1975) 201,",
        "# from the DABAX file ComptonProfiles.dat distributed with xraylib.",
        "#",
        "# Built by tools/fetch_photon_data.py from",
        f"# {URL}",
        f"# sha256 {SHA256}",
        "COMPTON",
        f"pz {floats(pz)}",
    ]
    for z in range(1, MAX_Z + 1):
        lines += element(z, *elements[z])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", type=Path, help="use this local copy instead of downloading")
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare with what is on disk and write nothing; exits non-zero on a difference",
    )
    args = parser.parse_args()

    if args.source:
        source = args.source.read_bytes()
    else:
        with urllib.request.urlopen(URL) as response:
            source = response.read()
    text = build(source)
    if not args.check:
        OUTPUT.write_text(text)
    elif OUTPUT.read_text() != text:
        raise SystemExit(f"{OUTPUT.name} differs from what the source produces")
    print(f"{OUTPUT.name}: {len(text) / 1e3:.0f} kB", file=sys.stderr)


if __name__ == "__main__":
    main()
