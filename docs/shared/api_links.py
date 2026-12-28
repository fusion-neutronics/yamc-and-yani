"""MkDocs hook linking API names in the prose to their API reference entries.

Inline code that names one entry of the API page, such as ``Tally``,
``Material.transmute()`` or ``decay_photon_spectrum(units="1/s")``, becomes a
link to it and stays in code style. The names are read from the API page of the
same build, so a new entry is linked and a renamed one is not left dangling.

A name is linked only when it can mean one thing:

* it matches exactly one entry, by its full path or the end of it
  (``transmute()`` is a method of several classes, so it is left alone, while
  ``Material.transmute()`` is linked);
* a bare lower-case word (``mesh``, ``checks``) is more often an argument or a
  dictionary key than the entry of that name, so it needs a dot, an underscore
  or a call to count.

Code blocks, headings, existing links and the API page itself are not touched.
"""

from __future__ import annotations

import re
from collections import defaultdict

from mkdocs.plugins import event_priority

API_PAGE = "api.md"
ENTRY = re.compile(r'<h[1-6] id="([\w.]+)" class="doc ')
NAME = re.compile(r"([A-Za-z_]\w*(?:\.\w+)*)(\(.*\))?", re.DOTALL)
# A whole <code>, or any other tag: enough to know what surrounds the code.
TOKEN = re.compile(r"<code>([^<]*)</code>|<(/?)(pre|a|h[1-6])\b[^>]*>")


def index(api_html: str) -> dict[str, list[str]]:
    """The API page's entries by every dotted ending of their path."""
    endings = defaultdict(list)
    for entry in dict.fromkeys(ENTRY.findall(api_html)):
        parts = entry.split(".")
        for start in range(len(parts)):
            endings[".".join(parts[start:])].append(entry)
    return endings


def resolve(code: str, endings: dict[str, list[str]]) -> str | None:
    """The one entry ``code`` names, or ``None``."""
    match = NAME.fullmatch(code)
    if not match:
        return None
    name, call = match.groups()
    if name.islower() and not (call or "." in name or "_" in name):
        return None
    entries = endings.get(name, [])
    if name in entries:
        return name
    return entries[0] if len(entries) == 1 else None


def link(html: str, api_url: str, endings: dict[str, list[str]]) -> str:
    """``html`` with its API names linked to ``api_url``."""
    inside = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal inside
        code, closing, tag = match.groups()
        if tag:
            inside += -1 if closing else 1
            return match.group()
        entry = None if inside else resolve(code, endings)
        return f'<a href="{api_url}#{entry}">{match.group()}</a>' if entry else match.group()

    return TOKEN.sub(replace, html)


# Last, so the API page's own references are already resolved.
@event_priority(-100)
def on_env(env, *, config, files, **_):
    api = files.get_file_from_path(API_PAGE)
    endings = index(api.page.content)
    if not endings:
        raise ValueError(f"{API_PAGE} has no API entries to link to")
    for file in files.documentation_pages():
        if file is not api and file.page.content:
            file.page.content = link(file.page.content, api.url_relative_to(file), endings)
    return env
