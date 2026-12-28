"""Tet meshes of imprinted solids are conformal.

Each solid's tet mesher can add points on its boundary, so before the repair
its tets presented a refined surface where the other solid sharing that
surface did not (hanging faces), and the tets' boundary faces did not match
the surface triangles transport tracks against. After meshing, every tet
volume's boundary faces must be exactly its surface triangles, and the solids'
tets must meet face to face on the surfaces they share.
"""

from collections import Counter

import numpy as np
import pytest

import yamc

cq = pytest.importorskip("cadquery")


def _faces(vertices, cells, k):
    """The faces of *cells* (k = 3 for triangles, 4 for tets), as sorted
    coordinate tuples, counted."""
    v = [tuple(p) for p in vertices]
    out = Counter()
    for c in cells:
        if k == 3:
            out[tuple(sorted(v[i] for i in c))] += 1
        else:
            for drop in range(4):
                out[tuple(sorted(v[c[j]] for j in range(4) if j != drop))] += 1
    return out


def _check(assembly, tags, edge, tmp_path):
    yamc.MeshGeometry.from_cadquery(
        assembly, {}, material_tags=tags, tet_volumes=tags, target_edge_length=edge
    ).to_arrow(tmp_path / "m.arrow")
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.8)
    _check_conformal(yamc.MeshGeometry.from_arrow(str(tmp_path / "m.arrow"), {t: iron for t in tags}))


def _check_conformal(mesh):
    vertices, triangles = mesh.vertices, mesh.triangles
    tets = np.array(mesh.tetrahedra)
    volume_ids = np.array(mesh.tet_volume_ids)
    all_tet_faces = _faces(vertices, tets, 4)
    for v, name in enumerate(mesh.volume_names):
        own = _faces(vertices, tets[volume_ids == v], 4)
        boundary = {f for f, n in own.items() if n == 1}
        surface = set(_faces(vertices, [triangles[i] for i in mesh.volume_triangle_indices(v)], 3))
        assert boundary == surface, f"{name}: tet boundary faces differ from its surface"
        # tet volume equals the surface's
        a, b, c, d = (np.array(vertices)[tets[volume_ids == v][:, i]] for i in range(4))
        tet_volume = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))).sum() / 6
        assert tet_volume == pytest.approx(mesh.volume_measures[v], rel=1e-9)
    # every face is in one tet (a boundary) or two (inside, or on a shared
    # surface): a face in three would be overlapping tets
    assert max(all_tet_faces.values()) <= 2


def test_sphere_in_box(tmp_path):
    sphere = cq.Workplane("XY").sphere(4.0)
    box = cq.Workplane("XY").box(12, 12, 12).cut(sphere)
    assembly = cq.Assembly()
    assembly.add(sphere, name="sphere")
    assembly.add(box, name="box")
    _check(assembly, ["sphere", "box"], 1.04, tmp_path)


def test_touching_cuboids(tmp_path):
    a = cq.Workplane("XY").box(4, 4, 4)
    b = cq.Workplane("XY").box(4, 4, 4).translate((4, 0, 0))
    assembly = cq.Assembly()
    assembly.add(a, name="a")
    assembly.add(b, name="b")
    _check(assembly, ["a", "b"], 0.8, tmp_path)


def test_thin_pipe(tmp_path):
    """The facets of a pipe much longer than its wall is thick can only be
    tet-meshed once they are refined, and transport then has to track against
    the refined ones."""
    assembly = cq.Assembly()
    assembly.add(cq.Workplane("XY").circle(1.0).circle(0.9).extrude(30), name="pipe")
    _check(assembly, ["pipe"], 3.0, tmp_path)


def test_thin_pipe_and_its_fluid(tmp_path):
    """The pipe's facets are refined to mesh it, and its fluid has to be meshed
    over the same ones for their tets to meet."""
    assembly = cq.Assembly()
    assembly.add(cq.Workplane("XY").circle(1.0).circle(0.9).extrude(15), name="pipe")
    assembly.add(cq.Workplane("XY").circle(0.9).extrude(15), name="fluid")
    _check(assembly, ["pipe", "fluid"], 3.0, tmp_path)


def test_a_pipe_added_around_its_meshed_fluid():
    """A volume meshed later meets the tets that are already there."""
    assembly = cq.Assembly()
    assembly.add(cq.Workplane("XY").circle(1.0).circle(0.9).extrude(5), name="pipe")
    assembly.add(cq.Workplane("XY").circle(0.9).extrude(5), name="fluid")
    surface = yamc.MeshGeometry.from_cadquery(assembly, {}, material_tags=["pipe", "fluid"])
    both = surface.add_tets(["fluid"], 3.0).add_tets(["pipe"], 3.0)
    _check_conformal(both)


def test_a_solid_that_cannot_be_tet_meshed_is_named():
    """The tet mesher's refusal reaches the caller naming the solid."""
    assembly = cq.Assembly()
    assembly.add(cq.Workplane("XY").box(4, 4, 4), name="a")
    with pytest.raises(RuntimeError, match=r"volume 'a' could not be tet-meshed: .*interior points"):
        yamc.MeshGeometry.from_cadquery(
            assembly, {}, material_tags=["a"], tet_volumes=["a"], target_edge_length=1e-4
        )
