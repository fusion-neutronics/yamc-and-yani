"""The yamc project ``python vv plan`` and ``python vv run`` use."""

import subprocess
import sys
from pathlib import Path

import project
import pytest
import yamc_runner

HERE = Path(__file__).resolve().parents[1]


def test_codes():
    with pytest.raises(ValueError, match="cannot read code"):
        project.PROJECT.parse_code("yamc==0.28.0")
    release = project.PROJECT.parse_code("yamc-gpu==99.0")
    assert (release.spec, release.name, release.key) == (
        "yamc-gpu==99.0",
        "yamc-gpu",
        "yamc-99.0",
    )
    assert (
        project.PROJECT.parse_code("yamc-cpu==99.0").key == release.key
    )  # both backends share it
    commit = project.resolve_commit("HEAD")
    assert (
        project.PROJECT.parse_code(f"yamc-cpu@{commit[:10]}").spec
        == f"yamc-cpu@{commit[:10]}"
    )
    with pytest.raises(ValueError, match="not a commit"):
        project.resolve_commit("no-such-ref-anywhere")


def test_records_count_for_the_build_they_name():
    accepts = project.PROJECT.accepts(project.PROJECT.parse_code("yamc-cpu==99.0"))
    assert accepts({"code_identity": {"version": "99.0", "dirty": False}})
    assert not accepts({"code_identity": {"version": "99.0", "dirty": True}})
    here = project.PROJECT.accepts(project.PROJECT.parse_code("yamc-cpu"))
    assert here({"code_identity": yamc_runner.identity()})
    assert not here({"code_identity": {"build_id": "0.0.1+unknown"}})


def test_the_vv_command_runs_from_the_repository_root():
    out = subprocess.run(
        [sys.executable, "vv", "plan", "--help"],
        cwd=HERE.parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--models" in out
