"""yani's side of the V&V: the project, and one case of every inventory case model solved in yani.

Like ``test_build.py`` for yamc, this is the check that an API change breaks the
V&V in the pull request that makes it. One case per model on the first library
the spec names is enough for that; how close yani comes to the measurement is
the release check's question.
"""

import json
from pathlib import Path

import pytest

import vv
from vv import quantities, spec
from vv.grading import GRADES

yani = pytest.importorskip("yani")
import project  # noqa: E402
import yani_runner  # noqa: E402
from vv.job import NoData  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
CASES = {
    "inventory/fns_decay_heat": "Fe/2000exp_5min",
    "inventory/effective_cross_sections": "JAEA-FNS-pos3/Fe-56(n,p)Mn-56",
    "inventory/fission_decay_heat": "U235_thermal/Dickens_pulse",
}


def _spec(model: str) -> spec.Spec:
    return project.YANI.specs[model][1]


def test_yani_runs_the_inventory_case_models_and_yamc_the_rest():
    assert set(project.YANI.models()) == set(CASES)
    assert not set(project.PROJECT.models()) & set(CASES)


def test_codes_and_the_project_the_vv_command_picks():
    release = project.YANI.parse_code("yani==99.0")
    assert (release.spec, release.name, release.key) == (
        "yani==99.0",
        "yani",
        "yani-99.0",
    )
    with pytest.raises(ValueError, match="cannot read code"):
        project.YANI.parse_code("yamc-cpu==99.0")
    config = _config()
    assert config(["plan", "--codes", "yani==1.0", "yani@main"]) == "yani.toml"
    assert config(["publish", "yani-0.9.1", "yani@yani-0.9.1"]) == "yani.toml"
    assert config(["publish", "yamc-0.8.1", "yamc-cpu@yamc-0.8.1"]) == "vv.toml"
    assert (
        config(["plan", "--codes", "yani", "yamc-cpu", "--models", "all"]) == "vv.toml"
    )
    assert config(["run", "--release-check", "yani"]) == "yani.toml"
    assert config(["plan", "--models", "all"]) == "vv.toml"


def _config():
    import importlib.util

    s = importlib.util.spec_from_file_location("vv_main", HERE / "__main__.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)  # not run as __main__, so it only defines config
    return m.config


def test_the_references_are_the_measurement_and_fispact():
    records = project.YANI.fixed_records(
        "inventory/fns_decay_heat", "tendl-2017+ukdd-2012"
    )
    assert {p.parent.name for p in records} == {"measurement", "fispact-ii"} and len(
        records
    ) == 132 + 130


def test_an_element_the_library_lacks_is_refused_and_named(monkeypatch):
    monkeypatch.setattr(
        yani_runner, "_published", lambda nuclide, library: not nuclide.startswith("Ir")
    )
    p = _spec("inventory/fns_decay_heat").problem(
        "tendl-2017+ukdd-2012", "Ir/2000exp_5min"
    )
    with pytest.raises(
        NoData, match=r"tendl-2017 publishes no evaluation for Ir \(Ir191, Ir193\)"
    ):
        yani_runner.simulate(p)


@pytest.mark.parametrize("model", CASES)
def test_one_case_solves_in_yani_and_is_graded(model, tmp_path):
    s = _spec(model)
    p = s.problem(s.libraries[0], CASES[model])
    results = yani_runner.simulate(p)
    assert len(results["densities"]) == len(p.depletion.timesteps)
    values = quantities.derive(p, results)
    measured = quantities.values(
        p.measure["quantity"],
        json.loads(
            next(
                r
                for r in project.YANI.fixed_records(model, s.libraries[0])
                if json.loads(r.read_text())["item"] == CASES[model]
            ).read_text()
        )["results"],
    )
    assert len(values) == len(measured) and all(v > 0 for v in values)
    # Within a factor of two of the measurement: a solve, not a judgement of it.
    assert all(0.5 < v / m < 2 for v, m in zip(values, measured) if m)
    # Graded against FISPACT-II, where it has results, and the measurement, as the release check grades it.
    library = s.libraries[0]
    mine = tmp_path / "yani.json"
    mine.write_text(
        json.dumps({"results": vv.records.encode({**results, "values": values})})
    )
    entries = [_entry(model, library, "yani", mine)] + [
        _entry(model, library, json.loads(r.read_text())["code"], r)
        for r in project.YANI.fixed_records(model, library)
        if json.loads(r.read_text())["item"] == CASES[model]
    ]
    for e in entries[1:]:
        assert e.item == CASES[model]
    (grade,) = project.YANI.grades(vv.publish.Run([], [], [], entries)).values()
    assert grade.band in GRADES and set(grade.distances) == {
        e.code for e in entries[1:]
    }
    assert "measurement" in grade.distances


def _entry(model, library, code, path):
    data = path.read_bytes()
    item = json.loads(data).get("item", CASES[model])
    return vv.publish.Entry(
        model, library, code, code, item, "b", None, False, str(path),
        vv.publish.blob_id(data),
    )  # fmt: skip
