"""Write the Compton profile tabulation from a folder of relativistic profiles.

The folder has a JSON file for each element, with `z`, `symbol` and `subshells`.
Each of its subshells gives `n`, `l` and `two_j`, the electrons in it (`occupancy`)
and the profile, `j` at the momenta `pz`, in atomic units and linear in between.

Writes `crates/yamc-convert/data/compton_profiles.txt`, which has room for momenta of
each subshell's own: `tools/fetch_photon_data.py` has its layout. The tables of the
folder are finer than transport needs, so this leaves out the momenta that a straight
line between others does without, see `TOLERANCE`. What that does to the distribution
of the electrons is printed at the end.

    python tools/write_compton_profiles.py <folder> --source "<what to cite>"

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "crates" / "yamc-convert" / "data" / "compton_profiles.txt"

MAX_Z = 100

#: How far the straight lines may be from the profile, as a fraction of it. Few
#: electrons are where it is low, so there it can be more: by the fourth root of how
#: far the profile has fallen, up to `LOOSEST` times as much.
TOLERANCE = 1e-3
LOOSEST = 50.0

#: The digits written. A tenth of the tolerance is left to rounding.
DIGITS = 6


def designator(subshell: dict) -> str:
    """ENDF's name for a subshell: `K` for 1s1/2, `L3` for 2p3/2, `N7` for 4f7/2."""
    n, orbital, two_j = subshell["n"], subshell["l"], subshell["two_j"]
    if abs(two_j - 2 * orbital) != 1:
        raise SystemExit(f"no subshell has l = {orbital} and 2j = {two_j}")
    number = 2 * orbital + (two_j > 2 * orbital)
    return "KLMNOPQ"[n - 1] + (str(number) if n > 1 else "")


def thinned(pz: list[float], j: list[float]) -> list[int]:
    """The points to keep, each as far from the last as the tolerance lets it be."""
    allowed = [TOLERANCE * v * min((j[0] / v) ** 0.25, LOOSEST) for v in j]
    kept = [0]
    while kept[-1] < len(pz) - 1:
        start = farthest = kept[-1]
        # The slopes of the lines that pass every point so far closely enough.
        least, most = float("-inf"), float("inf")
        for i in range(start + 1, len(pz)):
            run, rise = pz[i] - pz[start], j[i] - j[start]
            if least <= rise / run <= most:
                farthest = i
            least = max(least, (rise - allowed[i]) / run)
            most = min(most, (rise + allowed[i]) / run)
            if least > most:
                break
        kept.append(max(farthest, start + 1))
    return kept


def share_below(pz: list[float], j: list[float]) -> list[float]:
    """The share of the electrons whose momentum is below each, by size."""
    steps = zip(pz, pz[1:], j, j[1:])
    areas = list(accumulate((0.5 * (b - a) * (u + v) for a, b, u, v in steps), initial=0.0))
    return [area / areas[-1] for area in areas]


def moved(pz: list[float], j: list[float], kept: list[int]) -> float:
    """The largest share of the electrons that leaving points out moves past a momentum."""
    line = []
    for a, b in zip(kept, kept[1:]):
        slope = (j[b] - j[a]) / (pz[b] - pz[a])
        line += [j[a] + slope * (pz[i] - pz[a]) for i in range(a, b)]
    line.append(j[kept[-1]])
    return max(abs(a - b) for a, b in zip(share_below(pz, j), share_below(pz, line)))


def element(z: int, file: Path) -> tuple[list[str], int, float]:
    """The lines of an element, how many points they have and the most that moved."""
    data = json.loads(file.read_text())
    if data["z"] != z:
        raise SystemExit(f"{file.name} is not element {z}")
    lines, points, worst = [], 0, 0.0
    for subshell in sorted(data["subshells"], key=designator):
        pz, j, electrons = subshell["pz"], subshell["j"], subshell["occupancy"]
        falls = all(a >= b > 0.0 for a, b in zip(j, j[1:]))
        if pz[0] != 0.0 or len(pz) != len(j) or sorted(set(pz)) != pz or not falls:
            raise SystemExit(f"{file.name} {designator(subshell)}: not a profile from 0 up")
        kept = thinned(pz, j)
        points += len(kept)
        worst = max(worst, moved(pz, j, kept))
        lines += [
            "pz " + " ".join(f"{pz[i]:.{DIGITS}g}" for i in kept),
            f"Z {z} {designator(subshell)} {electrons:.9g} "
            + " ".join(f"{j[i]:.{DIGITS}g}" for i in kept),
        ]
    total = sum(subshell["occupancy"] for subshell in data["subshells"])
    if abs(total - z) > 1e-6 * z:
        raise SystemExit(f"{file.name} has {total} electrons")
    return lines, points, worst


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path, help="the JSON files, named by atomic number")
    parser.add_argument("--source", required=True, help="what to cite, for the file's header")
    args = parser.parse_args()

    files = {int(f.name[:3]): f for f in args.folder.glob("[0-9][0-9][0-9]*.json")}
    missing = [z for z in range(1, MAX_Z + 1) if z not in files]
    if missing:
        raise SystemExit(f"{args.folder} has no file for elements {missing}")

    lines = [
        "# Compton profiles J(pz) per subshell, with subshell occupancies. Z = 1 to 100,",
        "# each subshell on momenta of its own.",
        "#",
        f"# {args.source}",
        "#",
        "# Built by tools/write_compton_profiles.py.",
        "COMPTON",
    ]
    subshells, points, worst = 0, 0, 0.0
    for z in range(1, MAX_Z + 1):
        of_element, n, off = element(z, files[z])
        lines += of_element
        subshells += len(of_element) // 2
        points += n
        worst = max(worst, off)
    text = "\n".join(lines) + "\n"
    OUTPUT.write_text(text)
    print(
        f"{OUTPUT.name}: {len(text) / 1e6:.1f} MB, {subshells} subshells with "
        f"{points / subshells:.0f} momenta each on average. Leaving the others out moves at "
        f"most {worst:.1e} of a subshell's electrons past any momentum.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
