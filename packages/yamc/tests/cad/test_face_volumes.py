"""Curved faces meshed to the volume the CAD face encloses.

A chordal mesh inscribes a curved surface, so a coarse mesh of a curved solid is several percent
too small. The mesher moves the vertices inside each curved edge and each curved face off the
surface, by no more than the deflection, until the facets enclose the CAD volume, without adding
a triangle. Expected volumes are closed forms.
"""

import math

import numpy as np
import pytest

import yamc
from yamc.cad import _springrep

cq = pytest.importorskip("cadquery")

# A deflection of 3% of the sphere's radius and half a radian.
COARSE = dict(tolerance=0.3, angular_tolerance=0.5)

SOLIDS = {
    "sphere": (lambda: cq.Workplane().sphere(10), 4000 * math.pi / 3),
    "cylinder": (lambda: cq.Workplane().cylinder(20, 5), 500 * math.pi),
    "torus": (lambda: cq.Workplane().add(cq.Solid.makeTorus(20, 5)), 1000 * math.pi**2),
}


def _mesh(monkeypatch, preserve, **parts):
    monkeypatch.setattr(_springrep, "_PRESERVE_FACE_VOLUMES", preserve)
    assembly = cq.Assembly()
    for name, shape in parts.items():
        assembly.add(shape, name=name)
    return yamc.MeshGeometry.from_cadquery(assembly, {}, **COARSE)


def _errors(geometry, exact):
    return [measured / want - 1.0 for measured, want in zip(geometry.volume_measures, exact)]


def _vertices(geometry):
    return np.asarray(geometry.vertices, dtype=float).reshape(-1, 3)


@pytest.mark.parametrize("name", list(SOLIDS))
def test_a_coarse_mesh_encloses_the_cad_volume(name, monkeypatch):
    """Plain, each mesh is 3 to 4% small; kept, it is within 0.1%, on the same triangles. The
    cylinder's curved face has no vertex of its own, so only its rims move, each but the vertex
    where the closed edge starts and ends."""
    build, exact = SOLIDS[name]
    plain = _mesh(monkeypatch, False, part=build())
    kept = _mesh(monkeypatch, True, part=build())
    before = abs(_errors(plain, [exact])[0])
    after = abs(_errors(kept, [exact])[0])
    assert before > 0.02
    assert after < 1e-3
    assert after < before / 20
    assert kept.num_triangles == plain.num_triangles


def test_no_vertex_moves_further_than_the_deflection(monkeypatch):
    """A ball with a bore: its sphere, its bore and the circles where they meet all move, and
    every vertex stays within the deflection of where it was meshed."""

    def bored():
        return cq.Workplane().sphere(10).cut(cq.Workplane().cylinder(30, 4))

    plain = _vertices(_mesh(monkeypatch, False, part=bored()))
    kept = _vertices(_mesh(monkeypatch, True, part=bored()))
    assert kept.shape == plain.shape
    moved = np.linalg.norm(kept - plain, axis=1)
    assert moved.max() > 0.01
    assert moved.max() <= COARSE["tolerance"] * (1.0 + 1e-9)


def test_a_shared_curved_face_corrects_both_solids(monkeypatch):
    """A ball in a spherical shell, imprinted: the sphere they share is one set of vertices, so
    moving it corrects both solids, and both stay closed (the fidelity check looks for open
    edges)."""

    def parts():
        core = cq.Workplane().sphere(5)
        return {"core": core, "shell": cq.Workplane().sphere(10).cut(core)}

    exact = [500 * math.pi / 3, 3500 * math.pi / 3]
    before = _errors(_mesh(monkeypatch, False, **parts()), exact)
    after = _errors(_mesh(monkeypatch, True, **parts()), exact)
    for b, a in zip(before, after):
        assert abs(b) > 0.03
        assert abs(a) < 1e-3


def test_the_mesh_report_says_what_moved(monkeypatch):
    build, _ = SOLIDS["cylinder"]
    report = _mesh(monkeypatch, True, part=build()).mesh_report["face_volumes"]
    assert report["edges_moved"] == 2
    assert report["faces_no_interior"] == 1
    assert report["edges_unmatched"] == 0
    assert report["faces_unmatched"] == 0
    assert report["faces_integration_failed"] == 0
    assert _mesh(monkeypatch, False, part=build()).mesh_report["face_volumes"] is None
