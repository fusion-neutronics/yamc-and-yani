#!/usr/bin/env python3
"""Regenerate the bundled intake dose coefficients from ICRP Publication 119.

Usage:
    python scripts/gen_icrp119.py [--cached P119.pdf]

ICRP Publication 119 (2012) compiles the committed effective dose coefficients
of ICRP Publication 72 for members of the public. Table F.1 gives ingestion,
with a row for each gut transfer factor f1 a nuclide has, and Table G.1
inhalation of particulates of 1 um AMAD, with a row for each lung absorption
type F, M or S. This reads the adult column of both into
``crates/yamc-nuclide/src/data/effective_dose/icrp119.json``, which
``yamc-nuclide`` embeds beside the ICRP-74 and ICRP-116 tables.

The corrigenda in ICRP Publication 123 rename seven rows of Table G.1 to the
nuclide names of ICRP Publication 107 and reprint Table F.1 with the same
renames, which `CORRECTIONS` holds. Each has to apply exactly once, so a
different printing fails rather than half applies.

The chemical form of an activated nuclide is rarely known, so the reader takes
the largest of each nuclide's coefficients by a route; the table keeps every
form.

ICRP publishes the tables as a PDF, read here with ``pdftotext -layout``. Its
text layer writes the minus sign of an exponent as the control character
0x02, and every coefficient is below one, so each value is checked to have a
negative exponent. Each nuclide's printed half-life is checked against the
ENDF/B-VIII.1 decay data yamc publishes, which catches a row keyed to the
wrong state of an isomer pair. That needs ``yani`` and ``pyarrow``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import tempfile
import urllib.request
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUTPUT = REPO / "crates/yamc-nuclide/src/data/effective_dose/icrp119.json"

URL = (
    "https://icrp.org/docs/P%20119%20JAICRP%2041(s)%20Compendium%20of%20Dose%20"
    "Coefficients%20based%20on%20ICRP%20Publication%2060.pdf"
)
CORRIGENDA_URL = "https://www.icrp.org/docs/P123%20Corrigenda%20to%20P119.pdf"

#: The ICRP 123 corrigenda, as (name, half-life) printed -> name it should
#: read, or None for a row to remove. The 1.0E13 y Ta-180 row is the
#: observationally stable isomer, which ICRP 107 does not address.
CORRECTIONS = {
    ("Nb-98", "51.5 m"): "Nb-98m",
    ("Rh-102", "2.9 y"): "Rh-102m",
    ("Rh-102m", "207 d"): "Rh-102",
    ("Ta-180", "1.0E13 y"): None,
    ("Ta-180m", "8.1 h"): "Ta-180",
    ("Ir-192m", "241 y"): "Ir-192n",
    ("Es-250", "2.1 h"): "Es-250m",
}
#: Half-lives the tables print that are not the nuclide's: the corrigenda's
#: own correction, read before the check.
HALF_LIFE_CORRECTIONS = {("Th-232", "1.405E1 y"): "1.405E10 y"}

#: Isomers ICRP 107 calls "m" that are the second excited state ENDF numbers:
#: it lists only states that live long enough to matter, and ENDF counts the
#: short-lived one below as well. Read as the first, each would take the dose
#: of a state that lives years for one that lives seconds.
ISOMER_STATES = {
    "Hf177_m1": "Hf177_m2",  # 51.4 m, not the 1.09 s state
    "Hf178_m1": "Hf178_m2",  # 31 y, not the 4.0 s state
    "Hf179_m1": "Hf179_m2",  # 25.1 d, not the 18.7 s state
    "Ta182_m1": "Ta182_m2",  # 15.84 m, not the 0.28 s state
    "Ir194_m1": "Ir194_m2",  # 171 d, not the 32 ms state
}

#: Nuclides whose half-life as these tables print it, from ICRP 38, differs
#: from the decay data's by more than `HALF_LIFE_TOLERANCE` because it has been
#: measured again since. Each is the only state it could be.
REMEASURED = {
    "Si32": "450 y; 153 y since",
    "Fe60": "1E5 y; 2.62E6 y since",
    "Se79": "65000 y; 2.95E5 y since",
    "Tc97": "2.6E6 y; 4.21E6 y since",
    "Ag108_m1": "127 y; 438 y since",
    "In115": "5.1E15 y; 4.41E14 y since",
    "Sn126": "1.0E5 y; 2.3E5 y since",
    "Tb157": "150 y; 71 y since",
    "Hg194": "260 y; 444 y since",
    "Pb202": "3E5 y; 5.25E4 y since",
    "Te123": "1E13 y; observationally stable since, so it never has an activity",
}
HALF_LIFE_TOLERANCE = 1.5

SECONDS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "y": 365.25 * 86400.0}

_VALUE = r"\d\.\dE-\d\d"
_NAME = r"[A-Z][a-z]?-\d+[mn]?"
_HALF = r"[\d.]+(?:E\d+)?\s[smhdy]"
#: Table F.1: name and half-life on a nuclide's first row, then the infant f1
#: and coefficient, the f1 from one year on, and the coefficients at 1, 5,
#: 10 and 15 years and as an adult. A footnote marker trails an f1.
_INGESTION = re.compile(
    rf"^(?:({_NAME})\s+({_HALF})\s+)?([\d.]+)(\S*)\s+({_VALUE})\s+([\d.]+)\S*\s+"
    rf"({_VALUE})\s+({_VALUE})\s+({_VALUE})\s+({_VALUE})\s+({_VALUE})$"
)
#: Table G.1: the same with the absorption type before the f1. A row may start
#: with a qualifier in brackets, "(inorganic)", under the nuclide's name.
_INHALATION = re.compile(
    rf"^(?:({_NAME})\s+({_HALF})\s+|\([a-z]+\)\s+)?([FMS])\S*\s+([\d.]+)\S*\s+({_VALUE})\s+"
    rf"([\d.]+)\S*\s+({_VALUE})\s+({_VALUE})\s+({_VALUE})\s+({_VALUE})\s+({_VALUE})$"
)
#: Two forms of one nuclide that share an f1, told apart by the footnote
#: marker on the f1, which has to be the one printed.
_FOOTNOTED = {
    ("H-3", "*"): "organically bound tritium",
    ("H-3", ""): "tritiated water",
    ("S-35", "à"): "organic sulphur",
    ("S-35", "§"): "inorganic sulphur",
}


_ICRP_NAME = re.compile(r"^([A-Z][a-z]?)-(\d+)([mn]?)$")


def read_nuclide(printed: str) -> str:
    """yamc's name for an ICRP 107 one: "Ag-108m" is Ag108_m1 and "Ir-192n"
    Ir192_m2, the first and second isomers ICRP lists."""
    match = _ICRP_NAME.match(printed)
    if match is None:
        raise SystemExit(f"{printed!r} is not a nuclide name")
    element, mass, state = match.groups()
    return f"{element}{mass}" + {"": "", "m": "_m1", "n": "_m2"}[state]


def decay_half_lives() -> dict[str, float]:
    """Half-lives in seconds of the ENDF/B-VIII.1 decay data yamc publishes."""
    import pyarrow.ipc
    import yani

    release = yani.download_library("endf-b8.1", parts=["decay"])
    path = Path(release["path"]) / "transmutation/decay.arrow/nuclides.arrow"
    table = pyarrow.ipc.open_file(path).read_all()
    names, half_lives = table["name"].to_pylist(), table["half_life"].to_pylist()
    return {n: h for n, h in zip(names, half_lives) if h is not None}


def retrieved_date(downloaded: bool) -> str:
    """Today for a download. A build from a cached copy keeps the date the
    table already records, so it does not claim the source was read again."""
    if not downloaded and OUTPUT.exists():
        return json.loads(OUTPUT.read_text())["retrieved"]
    return date.today().isoformat()


def fetch(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "yamc scripts/gen_icrp119.py"})
    with urllib.request.urlopen(request, timeout=300) as handle:
        destination.write_bytes(handle.read())


def to_text(pdf: Path) -> list[str]:
    out = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True
    ).stdout.decode("utf-8", errors="replace")
    return out.replace("\x02", "-").split("\n")


def section(lines: list[str], start: str, end: str) -> list[str]:
    first = next(i for i, line in enumerate(lines) if line.startswith(start))
    last = next(i for i, line in enumerate(lines) if end in line and i > first)
    return [line.strip() for line in lines[first:last]]


def half_life_seconds(text: str) -> float:
    value, unit = text.split()
    return float(value) * SECONDS[unit]


def read_rows(lines: list[str], pattern: re.Pattern, label: str) -> list[dict]:
    """Each row with its nuclide and half-life as printed, carried down from
    the nuclide's first row. A line with five coefficients on it that the
    pattern does not read fails the build."""
    rows: list[dict] = []
    name = half = None
    for line in lines:
        match = pattern.match(line)
        if match is None:
            if len(re.findall(_VALUE, line)) >= 5:
                raise SystemExit(f"{label}: cannot read {line!r}")
            continue
        if match.group(1):
            name, half = match.group(1), match.group(2)
        if name is None:
            raise SystemExit(f"{label}: a row before any nuclide: {line!r}")
        rows.append({"name": name, "half_life": half, "groups": match.groups()})
    return rows


def correct(rows: list[dict], label: str) -> list[dict]:
    """Apply `CORRECTIONS` and `HALF_LIFE_CORRECTIONS`, every one of which has
    to match a nuclide of the table."""
    seen: dict[tuple[str, str], int] = {}
    out = []
    for row in rows:
        key = (row["name"], row["half_life"])
        if key in HALF_LIFE_CORRECTIONS:
            seen[key] = 1
            row = {**row, "half_life": HALF_LIFE_CORRECTIONS[key]}
        if key in CORRECTIONS:
            seen[key] = 1
            if CORRECTIONS[key] is None:
                continue
            row = {**row, "name": CORRECTIONS[key]}
        out.append(row)
    missing = sorted(k for k in {**CORRECTIONS, **HALF_LIFE_CORRECTIONS} if k not in seen)
    if missing:
        raise SystemExit(f"{label}: corrections that match no row: {missing}")
    return out


def adult(value: str) -> float:
    number = float(value)
    if not 0.0 < number < 1.0:
        raise SystemExit(f"{value} Sv/Bq is not a coefficient: its exponent is misread")
    return number


def ingestion(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for row in rows:
        g = row["groups"]
        out.setdefault(row["name"], []).append(
            {"f1": float(g[5]), "marker": g[3], "sv_per_bq": adult(g[10])}
        )
    for name, forms in out.items():
        f1s = [form["f1"] for form in forms]
        for form in forms:
            if f1s.count(form["f1"]) == 1:
                form["form"] = f"f1 {form['f1']:g}"
                continue
            label = _FOOTNOTED.get((name, form["marker"]))
            if label is None:
                raise SystemExit(
                    f"{name}: two ingestion rows share f1 {form['f1']:g} and "
                    f"marker {form['marker']!r} names neither"
                )
            form["form"] = f"f1 {form['f1']:g}, {label}"
    return {name: [{"form": f["form"], "sv_per_bq": f["sv_per_bq"]} for f in forms]
            for name, forms in out.items()}


def inhalation(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for row in rows:
        g = row["groups"]
        out.setdefault(row["name"], []).append(
            {"type": g[2], "f1": float(g[5]), "sv_per_bq": adult(g[10])}
        )
    result = {}
    for name, forms in out.items():
        types = [form["type"] for form in forms]
        result[name] = [
            {
                "form": f"Type {f['type']}"
                + (f", f1 {f['f1']:g}" if types.count(f["type"]) > 1 else ""),
                "sv_per_bq": f["sv_per_bq"],
            }
            for f in forms
        ]
        if len({f["form"] for f in result[name]}) != len(forms):
            raise SystemExit(f"{name}: two inhalation rows of the same type and f1")
    return result


def keyed(table: dict[str, list[dict]], half_lives_printed: dict[str, str],
          decay: dict[str, float], label: str) -> dict[str, dict]:
    """The table keyed by yamc's nuclide name, each form to its coefficient,
    after checking each printed half-life against the decay data's."""
    out: dict[str, dict[str, float]] = {}
    off = []
    for printed, forms in table.items():
        name = ISOMER_STATES.get(read_nuclide(printed), read_nuclide(printed))
        if name in out:
            raise SystemExit(f"{label}: {printed} and another row both read as {name}")
        own = decay.get(name)
        printed_s = half_life_seconds(half_lives_printed[printed])
        if name in REMEASURED:
            pass
        elif own is None:
            off.append((printed, half_lives_printed[printed], "no half-life in the decay data"))
        elif abs(math.log(printed_s / own)) > math.log(HALF_LIFE_TOLERANCE):
            off.append((printed, half_lives_printed[printed], f"{own / SECONDS['y']:.4g} y"))
        out[name] = {f["form"]: f["sv_per_bq"] for f in forms}
    if off:
        raise SystemExit(
            f"{label}: {len(off)} half-lives differ from the decay data's by more than "
            f"{HALF_LIFE_TOLERANCE}x, which a row keyed to the wrong state would: {off}"
        )
    unused = sorted(set(REMEASURED) - set(out))
    if unused:
        raise SystemExit(f"{label}: REMEASURED names nuclides the table does not: {unused}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", type=Path, help="local copy of the PDF")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as workdir:
        pdf = args.cached
        if pdf is None:
            pdf = Path(workdir) / "icrp119.pdf"
            fetch(URL, pdf)
        lines = to_text(pdf)

    f1 = correct(read_rows(section(lines, "Table F.1. E", "ANNEX G."), _INGESTION, "F.1"), "F.1")
    g1 = correct(read_rows(section(lines, "Table G.1. E", "ANNEX H."), _INHALATION, "G.1"), "G.1")
    half_lives = {row["name"]: row["half_life"] for row in f1 + g1}
    decay = decay_half_lives()
    ingested = keyed(ingestion(f1), half_lives, decay, "F.1")
    inhaled = keyed(inhalation(g1), half_lives, decay, "G.1")
    if not 700 < len(ingested) == len(inhaled) < 800:
        raise SystemExit(f"{len(ingested)} ingested and {len(inhaled)} inhaled nuclides")

    payload = {
        "_generated_by": "scripts/gen_icrp119.py",
        "source": (
            "ICRP Publication 119 (2012), Annex F Table F.1 and Annex G Table G.1, "
            "adult, as corrected by the ICRP Publication 123 corrigenda"
        ),
        "url": URL,
        "corrigenda_url": CORRIGENDA_URL,
        "copyright": "ICRP Publication 119. (c) 2012 ICRP. Published by Elsevier Ltd.",
        "retrieved": retrieved_date(downloaded=args.cached is None),
        "units": "Sv/Bq",
        "notes": (
            "Committed effective dose to age 70 per becquerel taken in by an adult "
            "member of the public, as compiled from ICRP Publication 72. Inhalation is "
            "of particulates of 1 um AMAD. Each nuclide maps its forms, the f1 values "
            "of Table F.1 or the absorption types of Table G.1, to their coefficients. "
            "The library uses the largest, since an activated material's chemical "
            "form is rarely known."
        ),
        "ingestion": dict(sorted(ingested.items())),
        "inhalation": dict(sorted(inhaled.items())),
    }
    # One line a nuclide: its forms are an object with nothing nested in it.
    text = json.dumps(payload, indent=1, ensure_ascii=False)
    text = re.sub(r"\{\n\s+([^{}]*?)\n\s+\}", lambda m: "{" + re.sub(r",\n\s+", ", ", m.group(1)) + "}", text)
    OUTPUT.write_text(text + "\n")
    print(f"wrote {OUTPUT}: {len(ingested)} nuclides ingested, {len(inhaled)} inhaled")


if __name__ == "__main__":
    main()
