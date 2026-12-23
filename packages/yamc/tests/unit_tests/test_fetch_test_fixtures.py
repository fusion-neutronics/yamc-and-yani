"""scripts/fetch_test_fixtures.py: choosing a staged release instead of the one
latest.json names, and the checks on a staged release's manifest.

Nothing here touches the network: the script's ``get`` is replaced by a fake
origin.
"""

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "fetch_test_fixtures.py"


@pytest.fixture
def script(monkeypatch):
    """The script as a module, with no staged release in the environment."""
    spec = importlib.util.spec_from_file_location("fetch_test_fixtures", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv(module.RELEASE_ENV, raising=False)
    return module


def _manifest(script, release, **overrides):
    manifest = {
        "keyword": script.LIBRARY,
        "release": release,
        "format_version": max(script.FORMAT_VERSIONS),
        "files": [{"path": "neutron/Li6.arrow/nuclide.arrow", "bytes": 3, "sha256": "abc"}],
    }
    manifest.update(overrides)
    return json.dumps(manifest).encode()


def _serve(monkeypatch, script, objects):
    """Answer ``get`` from ``objects`` (path under the origin -> bytes), and a
    missing object as the origin's 404 does: by ending the run."""

    def get(url):
        path = url.removeprefix(f"{script.ORIGIN}/")
        if path not in objects:
            raise SystemExit(f"failed to fetch {url}: HTTP Error 404: Not Found")
        return objects[path]

    monkeypatch.setattr(script, "get", get)


def test_no_release_named_reads_latest(script):
    assert script.chosen_release(None) is None


def test_the_flag_names_a_release(script):
    assert script.chosen_release("2026-12-10") == ("2026-12-10", "--release")


def test_the_variable_names_a_release(script, monkeypatch):
    monkeypatch.setenv(script.RELEASE_ENV, "2026-12-10")
    assert script.chosen_release(None) == ("2026-12-10", script.RELEASE_ENV)


def test_the_flag_wins_over_the_variable(script, monkeypatch):
    monkeypatch.setenv(script.RELEASE_ENV, "2026-12-10")
    assert script.chosen_release("2026-12-11") == ("2026-12-11", "--release")


def test_an_empty_variable_is_unset(script, monkeypatch):
    # What a workflow passing an unset repository variable gives.
    monkeypatch.setenv(script.RELEASE_ENV, "")
    assert script.chosen_release(None) is None


@pytest.mark.parametrize("bad", ["../2026-12-10", "2026/12/10", ".hidden", "a b"])
def test_a_release_id_is_one_path_segment(script, bad):
    with pytest.raises(SystemExit, match="is not a release id"):
        script.chosen_release(bad)


def test_a_staged_release_is_read_from_its_own_manifest(script, monkeypatch, tmp_path):
    payload = _manifest(script, "2026-12-10")
    _serve(monkeypatch, script, {f"{script.LIBRARY}/2026-12-10/manifest.json": payload})
    pointer, fetched = script.staged_pointer("2026-12-10")
    assert pointer["release"] == "2026-12-10"
    assert pointer["manifest"] == "2026-12-10/manifest.json"
    assert pointer["manifest_bytes"] == len(payload)
    assert pointer["manifest_sha256"] == script.sha256_hex(payload)
    files = script.release_files(pointer, tmp_path, check=False, fetched=fetched)
    assert list(files) == ["neutron/Li6.arrow/nuclide.arrow"]
    # A staged manifest is not kept as the one a later run checks latest.json's
    # against.
    assert not (tmp_path / f"{script.LIBRARY}-fixtures-manifest.json").exists()


def test_a_staged_manifest_must_name_its_release(script, monkeypatch, tmp_path):
    payload = _manifest(script, "2026-11-13")
    _serve(monkeypatch, script, {f"{script.LIBRARY}/2026-12-10/manifest.json": payload})
    pointer, fetched = script.staged_pointer("2026-12-10")
    with pytest.raises(SystemExit, match="has release '2026-11-13', expected '2026-12-10'"):
        script.release_files(pointer, tmp_path, check=True, fetched=fetched)


def test_a_staged_manifest_must_be_a_format_this_build_reads(script, monkeypatch, tmp_path):
    payload = _manifest(script, "2026-12-10", format_version=max(script.FORMAT_VERSIONS) + 1)
    _serve(monkeypatch, script, {f"{script.LIBRARY}/2026-12-10/manifest.json": payload})
    pointer, fetched = script.staged_pointer("2026-12-10")
    with pytest.raises(SystemExit, match="format_version"):
        script.release_files(pointer, tmp_path, check=True, fetched=fetched)


def test_a_release_that_is_not_there_ends_the_run(script, monkeypatch):
    _serve(monkeypatch, script, {})
    with pytest.raises(SystemExit, match="404"):
        script.staged_pointer("2026-12-10")


def test_a_manifest_that_is_not_json_ends_the_run(script, monkeypatch):
    _serve(monkeypatch, script, {f"{script.LIBRARY}/2026-12-10/manifest.json": b"<html>"})
    with pytest.raises(SystemExit, match="not a valid release manifest"):
        script.staged_pointer("2026-12-10")
