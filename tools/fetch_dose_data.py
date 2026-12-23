"""Fetch and check the photon coefficient tabulations the contact dose folds against.

Two files under `crates/yamc-nuclide/src/data/photon_attenuation/`, both fetched
from NIST by this script, so anyone can rebuild them:

`mass_energy_absorption_air_nist126.txt` is mu_en/rho for dry air near sea
level, from the static HTML table of NIST SRD 126.

`mass_attenuation_xcom.txt` is mu/rho with coherent scattering for Z = 1 to 100,
from the query form of NIST XCOM (SRD 8), on its standard grid from 1 keV to
20 MeV. It is also held against an independent NIST tabulation: SRD 126's
per-element tables cover the same coefficient for Z = 1 to 92 on a coarser grid.
Z = 93 to 100 have no SRD 126 tables and go without that second check.

    python tools/fetch_dose_data.py            # fetch and write both, then check mu/rho
    python tools/fetch_dose_data.py --check    # compare both, write nothing

Absorption edges are skipped by the comparison: both tabulations record an edge
as two rows at one energy, and which row a reader lands on is a property of the
reader, not of the data.

Standard library only, so it runs anywhere without a data-science stack.
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Where the tabulations live.
DATA = ROOT / "crates" / "yamc-nuclide" / "src" / "data" / "photon_attenuation"
AIR_FILE = DATA / "mass_energy_absorption_air_nist126.txt"
ATTENUATION_FILE = DATA / "mass_attenuation_xcom.txt"

#: NIST Standard Reference Database 126, X-Ray Mass Attenuation Coefficients.
NIST_AIR_URL = "https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/air.html"
NIST_ELEMENT_URL = "https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z{z:02d}.html"

#: NIST XCOM (SRD 8), which answers one element per form submission.
NIST_XCOM_URL = "https://physics.nist.gov/cgi-bin/Xcom/xcom3_1"
XCOM_ELEMENT_RANGE = range(1, 101)
#: XCOM's standard grid runs on to 100 GeV; the photon data here stops at 20 MeV.
XCOM_MAX_ENERGY = 20.0e6

#: SRD 126 tabulates the elements up to uranium; XCOM goes further.
NIST_ELEMENT_RANGE = range(1, 93)

#: The disagreement XCOM's mu/rho is allowed against SRD 126. The two
#: are close rather than identical: they round to different digit counts, and
#: SRD 126 was published in 1995 against a later XCOM. Measured over the 3311
#: shared points, all but a handful agree to under 1%, and the worst is 2.49% at
#: Z=87 (francium) at 1 keV -- the lowest energy of an element with no stable
#: isotope, where the two evaluations have the least to go on. A 3% ceiling
#: passes that and still fails loudly if the file is ever replaced by something
#: that is not this database.
TOLERANCE = 0.03

#: Points past this are listed individually, so a rerun says where the two
#: tabulations part company rather than only how far.
NOTABLE = 0.01

AIR_HEADER = """Mass energy-absorption coefficients mu_en/rho for air, in units of cm^2/g.

Air (dry, near sea level). NIST Standard Reference Database 126: X-Ray Mass
Attenuation Coefficients, Table 4 (doi: 10.18434/T4D01F), fetched from
https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/air.html by
tools/fetch_dose_data.py. The K edge of argon is two rows at the same energy:
the first holds the value below the edge, the second the value above it.

Energy (eV)     mu_en/rho (cm^2/g)"""


ATTENUATION_HEADER = """# Photon mass attenuation coefficients mu/rho, in units of cm^2/g, per element.
#
# NIST Standard Reference Database 8: XCOM Photon Cross Sections Database
# (doi: 10.18434/T48G6X), fetched from
# https://physics.nist.gov/cgi-bin/Xcom/xcom3_1 by tools/fetch_dose_data.py.
# Total attenuation with coherent scattering, on XCOM's standard grid from 1 keV
# to 20 MeV plus each element's absorption edges, for Z = 1 to 100. An edge is
# two points at the same energy: the first holds the value below the edge, the
# second the value above it.
#
# One line per element:
#
#     Z <atomic number> <n> <n energies, eV> <n coefficients, cm^2/g>"""


#: physics.nist.gov answers 403 to the default urllib user agent.
USER_AGENT = "yamc-data-fetch (tools/fetch_dose_data.py)"


def download(url: str, form: dict | None = None) -> str:
    body = None if form is None else urllib.parse.urlencode(form).encode()
    request = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("latin-1")


def parse_nist_table(html: str) -> list[tuple[float, float, float]]:
    """Rows of `(energy MeV, mu/rho, mu_en/rho)` from a NIST SRD 126 page.

    The pages print their table twice, once per column layout; the copies are
    identical, so the first run of ascending energies is the whole table.
    """
    text = re.sub(r"<[^>]+>", " ", html)
    numbers = [float(token) for token in re.findall(r"\d\.\d+E[+-]\d+", text)]
    if len(numbers) % 3 != 0:
        raise ValueError(f"expected triples of numbers, parsed {len(numbers)}")
    rows = [tuple(numbers[i : i + 3]) for i in range(0, len(numbers), 3)]
    for i in range(1, len(rows)):
        if rows[i][0] < rows[i - 1][0]:
            return rows[:i]
    return rows


def read_attenuation(path: Path) -> dict[int, list[tuple[float, float]]]:
    """`{Z: [(energy eV, mu/rho cm^2/g), ...]}` from the packed table.

    One element per line: `Z <atomic number> <n> <n energies> <n coefficients>`.
    """
    tables: dict[int, list[tuple[float, float]]] = {}
    for line in path.read_text().splitlines():
        tokens = line.split()
        if not tokens or tokens[0] != "Z":
            continue
        z, count = int(tokens[1]), int(tokens[2])
        body = tokens[3:]
        if len(body) != 2 * count:
            raise ValueError(f"Z={z} declares {count} points but carries {len(body)} numbers")
        energies = [float(token) for token in body[:count]]
        values = [float(token) for token in body[count:]]
        tables[z] = list(zip(energies, values))
    return tables


def parse_xcom(html: str) -> list[tuple[float, float]]:
    """`(energy eV, mu/rho cm^2/g)` up to 20 MeV from an XCOM result page.

    A row is the edge label (usually empty), the energy, five partial
    coefficients, then the totals with and without coherent scattering.
    """
    rows = []
    for row in re.findall(r"<tr[^>]*>\s*(<td.*?)</tr>", html, re.S):
        cells = [
            re.sub(r"<[^>]+>|&nbsp;", "", cell).strip()
            for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        ]
        if len(cells) == 9 and re.fullmatch(r"\d\.\d+E[+-]\d+", cells[1]):
            energy = float(cells[1]) * 1e6
            if energy <= XCOM_MAX_ENERGY:
                rows.append((energy, float(cells[7])))
    return rows


def fetch_attenuation(check_only: bool) -> bool:
    """Fetch mu/rho from XCOM and write it, or compare it against the file."""
    lines = ["MASS_ATTENUATION"]
    points = 0
    for z in XCOM_ELEMENT_RANGE:
        form = {"ZNum": z, "OutOpt": "PIC", "Output": "on"}
        rows = parse_xcom(download(NIST_XCOM_URL, form))
        if not rows or rows[-1][0] != XCOM_MAX_ENERGY:
            raise ValueError(f"Z={z}: XCOM's table does not reach 20 MeV")
        points += len(rows)
        numbers = [f"{energy:.10g}" for energy, _mu in rows]
        numbers += [f"{mu:.10g}" for _energy, mu in rows]
        lines.append(f"Z {z} {len(rows)} " + " ".join(numbers))
        print(f"Z={z:3d} fetched", end="\r", flush=True)
    rendered = ATTENUATION_HEADER + "\n" + "\n".join(lines) + "\n"
    if check_only:
        if ATTENUATION_FILE.read_text() == rendered:
            print(f"mu/rho: {points} points, identical to {ATTENUATION_FILE.name}")
            return True
        print(
            f"mu/rho: FETCHED TABLE DIFFERS from {ATTENUATION_FILE.name}",
            file=sys.stderr,
        )
        return False
    ATTENUATION_FILE.write_text(rendered)
    print(f"mu/rho: wrote {points} points to {ATTENUATION_FILE.name}")
    return True


def format_air(rows: list[tuple[float, float, float]]) -> str:
    lines = [f"{energy * 1e6:.10g}".rjust(11) + f"  {mu_en:.10g}" for energy, _mu, mu_en in rows]
    return AIR_HEADER + "\n" + "\n".join(lines) + "\n"


def fetch_air(check_only: bool) -> bool:
    """Fetch air's mu_en/rho and write it, or compare it against the file."""
    rows = parse_nist_table(download(NIST_AIR_URL))
    rendered = format_air(rows)
    if check_only:
        current = AIR_FILE.read_text()
        if current == rendered:
            print(f"air: {len(rows)} points, identical to {AIR_FILE.name}")
            return True
        print(f"air: FETCHED TABLE DIFFERS from {AIR_FILE.name}", file=sys.stderr)
        return False
    AIR_FILE.write_text(rendered)
    print(f"air: wrote {len(rows)} points to {AIR_FILE.name}")
    return True


def without_edges(rows: list[tuple[float, float]]) -> dict[float, float]:
    """Drop the energies a table records twice -- the absorption edges."""
    seen: dict[float, int] = {}
    for energy, _value in rows:
        seen[energy] = seen.get(energy, 0) + 1
    return {energy: value for energy, value in rows if seen[energy] == 1}


def check_attenuation() -> bool:
    """Hold the XCOM mu/rho against NIST SRD 126, element by element."""
    xcom = read_attenuation(ATTENUATION_FILE)

    worst = (0.0, None)
    notable = []
    compared = 0
    for z in NIST_ELEMENT_RANGE:
        published = parse_nist_table(download(NIST_ELEMENT_URL.format(z=z)))
        ours = without_edges(xcom[z])
        theirs = without_edges([(energy * 1e6, mu) for energy, mu, _mu_en in published])
        for energy, mu in theirs.items():
            if energy not in ours:
                continue
            compared += 1
            difference = abs(ours[energy] - mu) / mu
            if difference > worst[0]:
                worst = (difference, (z, energy, ours[energy], mu))
            if difference > NOTABLE:
                notable.append((difference, z, energy))
        print(f"Z={z:3d} checked", end="\r", flush=True)

    difference, where = worst
    print(f"mu/rho: compared {compared} points over Z = 1 to 92" + " " * 20)
    if where is not None:
        z, energy, ours_value, theirs_value = where
        print(
            f"mu/rho: worst disagreement {difference * 100:.3f}% at Z={z}, "
            f"{energy:.6g} eV ({ours_value:.6g} vs {theirs_value:.6g})"
        )
    print(f"mu/rho: {len(notable)} points disagree by more than {NOTABLE * 100:.0f}%")
    for point_difference, z, energy in sorted(notable, reverse=True):
        print(f"          Z={z:3d}  {energy:>10.6g} eV  {point_difference * 100:.3f}%")
    if difference > TOLERANCE:
        print(f"mu/rho: EXCEEDS the {TOLERANCE * 100:.1f}% tolerance", file=sys.stderr)
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare against the files on disk and write nothing",
    )
    parser.add_argument(
        "--skip-attenuation",
        action="store_true",
        help="skip mu/rho, which downloads 192 pages",
    )
    arguments = parser.parse_args()

    ok = fetch_air(arguments.check)
    if not arguments.skip_attenuation:
        ok = fetch_attenuation(arguments.check) and ok
        ok = check_attenuation() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
