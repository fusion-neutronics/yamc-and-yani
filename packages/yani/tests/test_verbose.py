"""`yani.verbose` lists what yani prints, as yamc's `Model(verbose=...)` names
it, and is the same setting as `yamc.verbose`. Needs no nuclear data.
"""

import pytest

yani = pytest.importorskip("yani", reason="standalone yani wheel not installed")


@pytest.fixture(autouse=True)
def _restore():
    before = yani.verbose
    yield
    yani.verbose = before


def test_the_default_is_progress_eta_and_summary():
    assert yani.verbose == ["progress", "eta", "summary"]


def test_flags_read_back_in_canonical_order():
    yani.verbose = ["data-gaps", "Progress"]
    assert yani.verbose == ["progress", "data_gaps"]
    yani.verbose = []
    assert yani.verbose == []


def test_an_unknown_flag_names_the_valid_ones():
    with pytest.raises(ValueError, match='"tally".*"data_gaps"'):
        yani.verbose = ["tally"]
