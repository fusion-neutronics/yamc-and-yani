"""MkDocs hook writing the fusion materials table.

``<!-- fusion-materials -->`` in a page of either site becomes a table of every
material in the bundled fusion collection, read from the file the packages are
built from: name, density, composition and source, with a link to where the
values can be read.
"""

from __future__ import annotations

from pathlib import Path

MARKER = "<!-- fusion-materials -->"
DATA = Path(__file__).parents[2] / "crates/yamc-materials/src/collections/fusion.txt"
TWIN = "-with-impurities"

# Where values can be read. A plain name also serves its -with-impurities twin.
LINKS = {
    "Eurofer97": "[specification table](https://doi.org/10.1016/j.fusengdes.2018.06.027)",
    "F82H": "[heat 9741 analyses](https://publikationen.bibliothek.kit.edu/270042354)",
    "316L(N)-IG": "[ITER materials, Co and Nb limits](https://www.fusion.qst.go.jp/ITER/FDR/PDD/PDD_2_13_Materials.pdf)",
    "V-4Cr-4Ti": "[NIFS-HEAT-2 analysis](https://doi.org/10.1016/j.nme.2020.100782)",
    "CuCrZr-IG": "[ITER materials, Cr and Zr ranges](https://doi.org/10.1016/j.jnucmat.2007.03.017)",
    "Tungsten": "[Plansee tungsten](https://www.plansee.com/en/materials/tungsten/alloys.html)",
    "Beryllium S-65C-with-impurities": "[ITER armour, uranium limit](https://www.ipp.mpg.de/1533163/Tutorial_Hirai.pdf)",
    "Pb-17Li": "[Mas de les Valls et al.](https://doi.org/10.1016/j.jnucmat.2008.02.016)",
    "Li4SiO4": "[Roux et al.](https://doi.org/10.1016/S0022-3115(96)00136-5)",
    "Li2TiO3": "[Roux et al.](https://doi.org/10.1016/S0022-3115(96)00136-5)",
}


def table() -> str:
    """The collection as a Markdown table."""
    rows = [
        "| Name | Density (g/cm³) | Composition (mass fractions) | Source |",
        "| --- | --- | --- | --- |",
    ]
    names = set()
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        _, name, density, _, composition, source = line.split("|", 5)
        names.add(name)
        parts = composition.split()
        fractions = ", ".join(
            f"{element} {float(value):g}" for element, value in zip(parts[::2], parts[1::2])
        )
        # The DOI link replaces the address some sources end with.
        source = source.split(", https://")[0]
        link = LINKS.get(name) or LINKS.get(name.removesuffix(TWIN))
        if link:
            source += f". See {link}"
        rows.append(f"| `{name}` | {float(density):.2f} | {fractions} | {source} |")
    if unknown := LINKS.keys() - names:
        raise ValueError(f"{DATA.name} has no {', '.join(sorted(unknown))} to link")
    return "\n".join(rows)


def on_page_markdown(markdown: str, **_) -> str:
    return markdown.replace(MARKER, table()) if MARKER in markdown else markdown
