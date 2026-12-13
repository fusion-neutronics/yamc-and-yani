# SPDX-License-Identifier: MIT
"""Write a small synthetic H1-like evaluation whose capture photon is MF=6 LAW=2.

JENDL-5 and JEFF-4.0 give H1's capture photon as MF=6 LAW=2, a two-body
photon of energy AWP shifted by awr/(awr+1) of the incident energy, at incident
energies up to 200 MeV. NJOY's ACER writes that with zero probability from
0.0253 eV up (issue #101): above 100 MeV the 11-character fields of its
intermediate tape round the shifted energy to 100 eV, so its union of lines
gains a second one 48 eV below, and no record's line matches the union after
that. This reproduces it: the same 155 incident energies (ten below thermal,
the rest up to 200 MeV) and the same photon. The cross sections are invented.

    python tools/make_law2_photon_endf.py crates/endf/fixtures/synthetic-law2-photon.endf
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from endf_writer import Section, descriptive, write_material

MAT, ZA, AWR = 125, 1001.0, 0.9991673
EMAX = 2.0e8
PHOTON = 2.2233e6
Q_CAPTURE = 2.2246e6
GRID = [1e-5 * 1e3 ** (i / 9) for i in range(10)] + [
    0.0253 * (EMAX / 0.0253) ** (i / 144) for i in range(145)
]


def mf3(mt: int, xs, q: float = 0.0) -> list[str]:
    s = Section(MAT, 3, mt)
    s.cont(ZA, AWR, 0, 0, 0, 0)
    s.tab1(q, q, 0, 0, GRID, [xs(e) for e in GRID])
    return s.finish()


def capture(e: float) -> float:
    return 0.3326 * math.sqrt(0.0253 / e)


def elastic(e: float) -> float:
    return 20.0 if e < 1e4 else 20.0 * (1e4 / e) ** 0.3


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    # No resolved resonances: the scattering radius alone.
    mf2 = Section(MAT, 2, 151)
    mf2.cont(ZA, AWR, 0, 0, 1, 0)
    mf2.cont(ZA, 1.0, 0, 0, 1, 0)
    mf2.cont(1e-5, EMAX, 0, 0, 0, 0)
    mf2.cont(0.5, 1.2763, 0, 0, 0, 0)

    # Isotropic elastic scattering.
    mf4 = Section(MAT, 4, 2)
    mf4.cont(ZA, AWR, 0, 0, 0, 0)
    mf4.cont(0.0, AWR, 1, 1, 0, 0)

    # The capture photon: LAW=2, yield 1, AWP the photon energy, a small P1
    # term at each incident energy as JENDL-5 gives.
    mf6 = Section(MAT, 6, 102)
    mf6.cont(ZA, AWR, 0, 1, 1, 0)
    mf6.tab1(0.0, PHOTON, 0, 2, [1e-5, EMAX], [1.0, 1.0])
    mf6.tab2(0.0, 0.0, 0, 0, len(GRID))
    for e in GRID:
        mf6.list_record(0.0, e, 0, 0, 1, [0.01 * min(e / 1e6, 1.0)])

    sections = [
        mf2.finish(),
        mf3(1, lambda e: capture(e) + elastic(e)),
        mf3(2, elastic),
        mf3(102, capture, Q_CAPTURE),
        mf4.finish(),
        mf6.finish(),
    ]
    directory = [(1, 451, 0)] + [
        (int(s[0][70:72]), int(s[0][72:75]), len(s) - 1) for s in sections
    ]
    header = descriptive(
        MAT,
        ZA,
        AWR,
        # NSUB=10, incident neutron data.
        10,
        directory,
        "  1-H -  1",
        [
            "----SYNTHETIC         MATERIAL  125",
            "-----INCIDENT NEUTRON DATA",
            "------ENDF-6 FORMAT",
        ],
        author="tools/make_law2_photon_endf.py",
        lrp=1,
        emax=EMAX,
    )
    write_material(Path(sys.argv[1]), MAT, [header, *sections])


if __name__ == "__main__":
    main()
