"""The installed package carries the text of both licences it is offered under.

`pyproject.toml` lists them in `license-files`, but a listed file that is missing
is left out of the wheel without an error, so the wheel itself is checked.
"""

from importlib.metadata import metadata

import pytest


@pytest.mark.parametrize("name", ["LICENSE-MIT", "LICENSE-APACHE"])
def test_licence_file_is_shipped(name):
    assert name in metadata("yani").get_all("License-File", [])
