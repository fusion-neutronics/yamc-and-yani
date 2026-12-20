"""Isomeric branching from several sources, in order.

``transmutation_branch_ratios`` takes one branching source or several. Each
reaction takes its isomeric split, and that split's MF=40 covariance, from the
first source that evaluates it, so the order is the whole meaning of the list
and is kept as given. ``irdff-ii``, the IAEA dosimetry library IRDFF-II,
publishes isomeric branching and nothing else, so naming it as any other kind
of source is refused before anything is downloaded.

The end-to-end case downloads ENDF/B-VIII.1 and IRDFF-II data, as the other
transmutation tests download theirs.
"""

import time
import warnings

import pytest

yani = pytest.importorskip("yani", reason="standalone yani wheel not installed")


@pytest.mark.parametrize(
    "assigned",
    ["endf-b8.1", ["endf-b8.1"], ["irdff-ii", "endf-b8.1"], [], None],
)
def test_the_setting_reads_back_as_it_was_assigned(assigned):
    """A string stays a string and a list a list, a list of one included."""
    yani.transmutation_branch_ratios = assigned
    assert yani.transmutation_branch_ratios == assigned
    assert type(yani.transmutation_branch_ratios) is type(assigned)


def test_several_sources_keep_their_order():
    yani.transmutation_branch_ratios = ("endf-b8.1", "irdff-ii")
    assert yani.transmutation_branch_ratios == ["endf-b8.1", "irdff-ii"]


@pytest.mark.parametrize(
    "sources, message",
    [(["irdff-ii", "irdff-ii"], "listed twice"), (["irdff-ii", ""], "empty")],
)
def test_a_list_that_cannot_mean_anything_is_refused_and_changes_nothing(sources, message):
    yani.transmutation_branch_ratios = "endf-b8.1"
    with pytest.raises(ValueError, match=message):
        yani.transmutation_branch_ratios = sources
    assert yani.transmutation_branch_ratios == "endf-b8.1"


def test_a_source_is_a_string():
    with pytest.raises(TypeError):
        yani.transmutation_branch_ratios = True


@pytest.mark.parametrize(
    "setting",
    [
        "neutron_cross_section_data",
        "transmutation_decay_data",
        "transmutation_reactions",
        "transmutation_fission_yields",
    ],
)
def test_irdff_ii_is_refused_as_anything_but_a_branching_source(setting):
    before = getattr(yani, setting)
    with pytest.raises(ValueError, match="supplies isomeric branching only"):
        setattr(yani, setting, "irdff-ii")
    assert getattr(yani, setting) == before


def test_irdff_ii_is_refused_as_one_nuclide_s_source_too():
    with pytest.raises(ValueError, match="supplies isomeric branching only"):
        yani.neutron_cross_section_data = {"Fe56": "irdff-ii"}
    with pytest.raises(ValueError, match="supplies isomeric branching only"):
        yani.set_neutron_cross_section_data_entry("Fe56", "irdff-ii")


def _nb93_report(sources):
    """The branching report of a Nb93 foil under a 13.5-14.5 MeV group, and
    the warnings its solve gave."""
    yani.neutron_cross_section_data = "endf-b8.1"
    yani.transmutation_decay_data = "endf-b8.1"
    yani.transmutation_reactions = "endf-b8.1"
    yani.transmutation_fission_yields = "endf-b8.1"
    yani.transmutation_branch_ratios = sources
    foil = yani.Material({"Nb93": 1.0}, density=8.57, temperature=294, volume=1.0)
    spectrum = yani.NeutronSource(energy=yani.sources.Histogram([1.35e7, 1.45e7], [1.0]))
    schedule = yani.PulseSchedule([yani.Pulse(rate=1.0e10, duration=(1, "h"), source=spectrum)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = _retrying_downloads(lambda: foil.transmute(schedule=schedule))
    return results.get_branching_report(foil.id, 1), [str(w.message) for w in caught]


def _retrying_downloads(run, attempts=3, pause=10.0):
    """``run()``, tried again after a pause when it fails only because the
    nuclear-data origin could not be reached: the libraries this test needs
    are downloaded when it runs, and from a busy CI runner the origin
    sometimes misses the short first-contact timeout."""
    for attempt in range(attempts):
        try:
            return run()
        except OSError as e:
            if "could not be reached" not in str(e) or attempt == attempts - 1:
                raise
            time.sleep(pause)
    raise AssertionError("unreachable")


def test_the_report_names_the_source_of_each_split():
    """IRDFF-II first: Nb93 (n,n') and (n,2n) take IRDFF-II's splits, on
    ENDF/B-VIII.1 totals, so the run says it is mixed. ENDF/B-VIII.1 alone: its
    own (n,n') split and no (n,2n) split, as it evaluates none, so all of
    (n,2n) goes to Nb92's ground state, none to its 10-day isomer, and the run
    blames ENDF/B-VIII.1 rather than take IRDFF-II's split unasked."""
    report, caught = _nb93_report(["irdff-ii", "endf-b8.1"])
    source = {(c["parent"], c["reaction"]): c["source"] for c in report["channels"]}
    assert source[("Nb93", "(n,n')")] == "irdff-ii"
    assert source[("Nb93", "(n,2n)")] == "irdff-ii"
    assert report["sources"][0] == "irdff-ii"
    assert report["mixed"] is True
    nb93 = [c for c in report["channels"] if c["parent"] == "Nb93" and c["source"]]
    assert {c["cross_section_library"] for c in nb93} == {"endf-b8.1"}
    assert ("Nb93", "(n,2n)") not in {(m["parent"], m["reaction"]) for m in report["missing"]}
    assert not [w for w in caught if "Nb93 (n,2n) -> Nb92" in w]

    report, caught = _nb93_report("endf-b8.1")
    source = {(c["parent"], c["reaction"]): c["source"] for c in report["channels"]}
    assert source[("Nb93", "(n,n')")] == "endf-b8.1"
    assert ("Nb93", "(n,2n)") not in source
    assert report["sources"] == ["endf-b8.1"]
    assert report["mixed"] is False
    missing = {(m["parent"], m["reaction"]): m for m in report["missing"]}
    n2n = missing[("Nb93", "(n,2n)")]
    assert (n2n["product"], n2n["isomers"]) == ("Nb92", ["Nb92_m1"])
    assert 1e-3 < n2n["material_share"] <= n2n["removal_share"] <= 1.0
    [warning] = [w for w in caught if "gives no split" in w]
    assert warning.startswith("the isomeric branching source endf-b8.1 gives no split for ")
    assert "\n  Nb93 (n,2n) -> Nb92, none to Nb92_m1: " in warning
