"""MkDocs hook linking the docs to yamc-online's examples.

The examples are online/yamc/examples/*.py, in the menu order
online/yamc/examples/order.json gives: the same scripts yamc-online opens, and
ci-pyodide.yml runs in yamc-online on every pull request. Two markers in a page:

``<!-- run-online: water_shield -->``
    a "Run ... online" button that opens yamc-online on that example
    (``#example=water_shield``). An unknown name stops the build.

``<!-- online-examples -->``
    every example, in menu order, with its description, its button and its
    script folded under it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

URL = "https://fusion-neutronics.github.io/yamc-and-yani/yamc-online/"
EXAMPLES = Path(__file__).resolve().parents[3] / "online" / "yamc" / "examples"
MARKER = re.compile(r"^<!-- run-online: (\w+) -->$", re.MULTILINE)


def _example(name: str) -> dict[str, str]:
    code = (EXAMPLES / f"{name}.py").read_text()
    header = []
    for line in code.splitlines():
        if not line.startswith("#"):
            break
        header.append(line.lstrip("#").strip())
    title, _, description = " ".join(header).partition(":")
    description = description.strip()
    return {
        "name": name,
        "title": title.strip(),
        "description": description[:1].upper() + description[1:],
        "code": code,
    }


ORDER = json.loads((EXAMPLES / "order.json").read_text())
BY_NAME = {name: _example(name) for name in ORDER}


def _button(name: str) -> str:
    if name not in BY_NAME:
        raise ValueError(
            f"<!-- run-online: {name} -->: yamc-online has no such example; it has {', '.join(ORDER)}"
        )
    return f"[Run “{BY_NAME[name]['title']}” online]({URL}#example={name}){{ .md-button .md-button--primary }}"


def _gallery() -> str:
    sections = []
    for ex in BY_NAME.values():
        code = "\n".join(
            f"    {line}" if line else "" for line in ex["code"].rstrip().splitlines()
        )
        sections.append(
            f"## {ex['title']}\n\n{ex['description']}\n\n{_button(ex['name'])}\n\n"
            f'??? example "The script"\n\n    ```python\n{code}\n    ```\n'
        )
    return "\n".join(sections)


def on_page_markdown(markdown: str, **_) -> str:
    markdown = markdown.replace("<!-- online-examples -->", _gallery())
    return MARKER.sub(lambda m: _button(m.group(1)), markdown)
