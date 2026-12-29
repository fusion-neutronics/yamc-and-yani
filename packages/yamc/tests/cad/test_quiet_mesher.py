"""The tet mesher and the SIMD report print nothing unless asked for with the
YAMC_MESH_VERBOSE and YAMT_VERBOSE environment variables. Both are read once per
process, so the verbose case runs in a child process."""

import os
import subprocess
import sys
import textwrap

import pytest

cq = pytest.importorskip("cadquery")

SCRIPT = textwrap.dedent(
    """
    import cadquery as cq
    import yamc
    steel = yamc.Material(composition={"Fe": 1.0}, density=7.9)
    assembly = cq.Assembly()
    assembly.add(cq.Workplane().box(10, 10, 10), name="steel")
    yamc.MeshGeometry.from_cadquery(
        assembly, {"steel": steel}, tet_volumes=["steel"], target_edge_length=3.0
    )
    """
)


def _run(env_extra):
    env = {k: v for k, v in os.environ.items() if k not in ("YAMC_MESH_VERBOSE", "YAMT_VERBOSE")}
    env.update(env_extra)
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, check=True
    )
    return done.stdout + done.stderr


def test_meshing_a_model_prints_nothing():
    output = _run({})
    assert "[vol]" not in output and "[bcc]" not in output and "[improve]" not in output, output
    assert "YAMT SIMD" not in output, output


def test_the_progress_shows_when_asked_for():
    output = _run({"YAMC_MESH_VERBOSE": "1", "YAMT_VERBOSE": "1"})
    assert "[vol]" in output and "[improve]" in output, output
    assert "YAMT SIMD" in output, output
