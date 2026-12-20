"""Per-solid tolerances: ``tolerance`` and ``angular_tolerance`` as a dict by solid id or tag.

Each solid is meshed at its own values, a face two solids share at the finer of them, and an
edge at the finest of its faces'. The triangles bounding a solid say how finely it was meshed:
its volume does not, as each curved face is moved to its CAD volume.
"""

import math

import numpy as np
import pytest

import yamc

cq = pytest.importorskip("cadquery")


def _apart():
    """Two 5 cm spheres far apart, so each is meshed only at its own values."""
    return (
        cq.Assembly()
        .add(cq.Workplane().sphere(5), name="fine")
        .add(cq.Workplane().sphere(5), name="coarse", loc=cq.Location((20, 0, 0)))
    )


def _nested():
    """A 5 cm core in a shell out to 10 cm: the core's only face is the shell's inner face."""
    core = cq.Workplane().sphere(5)
    return cq.Assembly().add(core, name="core").add(cq.Workplane().sphere(10).cut(core), name="shell")


def _triangles(geometry):
    """The triangles bounding each volume."""
    return [len(geometry.volume_triangle_indices(v)) for v in range(len(geometry.volume_names))]


def test_each_solid_is_meshed_as_finely_as_it_asks():
    """Each sphere gets the triangles it gets with its value for both."""
    geometry = yamc.MeshGeometry.from_cadquery(
        _apart(), {}, angular_tolerance={"fine": 0.05, "coarse": 0.4}
    )
    fine = _triangles(yamc.MeshGeometry.from_cadquery(_apart(), {}, angular_tolerance=0.05))
    coarse = _triangles(yamc.MeshGeometry.from_cadquery(_apart(), {}, angular_tolerance=0.4))
    assert _triangles(geometry) == [fine[0], coarse[1]]
    assert coarse[1] * 5 < fine[0]


def test_solid_ids_and_material_tags_both_set_values():
    by_tag = yamc.MeshGeometry.from_cadquery(_apart(), {}, angular_tolerance={"coarse": 0.4})
    by_id = yamc.MeshGeometry.from_cadquery(_apart(), {}, angular_tolerance={2: 0.4})
    assert by_tag.volume_measures == by_id.volume_measures
    # The fine sphere takes the default, 0.2.
    default = yamc.MeshGeometry.from_cadquery(_apart(), {})
    assert by_tag.volume_measures[0] == default.volume_measures[0]
    assert by_tag.volume_measures[1] != default.volume_measures[1]


def test_numpy_numbers_are_accepted():
    geometry = yamc.MeshGeometry.from_cadquery(
        _apart(), {}, angular_tolerance={np.int64(2): np.float64(0.4)}
    )
    reference = yamc.MeshGeometry.from_cadquery(_apart(), {}, angular_tolerance={2: 0.4})
    assert geometry.volume_measures == reference.volume_measures


def test_float_and_uniform_dicts_mesh_identically():
    one = yamc.MeshGeometry.from_cadquery(_apart(), {}, tolerance=0.2, angular_tolerance=0.1)
    each = yamc.MeshGeometry.from_cadquery(
        _apart(), {}, tolerance={1: 0.2, 2: 0.2}, angular_tolerance={"fine": 0.1, "coarse": 0.1}
    )
    assert one.volume_measures == each.volume_measures
    assert one.num_triangles == each.num_triangles


def test_a_shared_face_is_meshed_at_the_finer_values_of_its_solids():
    """The core is bounded only by the face it shares with the shell, so it is meshed alike
    whichever of the two asks for the finer values."""
    core_fine = yamc.MeshGeometry.from_cadquery(
        _nested(), {}, angular_tolerance={"core": 0.05, "shell": 0.4}
    )
    shell_fine = yamc.MeshGeometry.from_cadquery(
        _nested(), {}, angular_tolerance={"core": 0.4, "shell": 0.05}
    )
    assert core_fine.volume_measures[0] == shell_fine.volume_measures[0]
    assert _triangles(core_fine)[0] == _triangles(shell_fine)[0]
    both_coarse = yamc.MeshGeometry.from_cadquery(_nested(), {}, angular_tolerance=0.4)
    assert _triangles(both_coarse)[0] * 5 < _triangles(core_fine)[0]


def test_a_solid_given_two_values_is_refused():
    with pytest.raises(ValueError, match="two tolerance values"):
        yamc.MeshGeometry.from_cadquery(_apart(), {}, tolerance={1: 0.1, "fine": 0.2})


def test_an_id_that_is_not_a_solid_is_refused():
    with pytest.raises(ValueError, match="largest solid id is 2"):
        yamc.MeshGeometry.from_cadquery(_apart(), {}, tolerance={3: 0.1})
    with pytest.raises(ValueError, match="solid ids start at 1"):
        yamc.MeshGeometry.from_cadquery(_apart(), {}, tolerance={0: 0.1})


def test_a_material_tag_on_no_solid_is_refused():
    with pytest.raises(ValueError, match="'blanket' in angular_tolerance is on no solid"):
        yamc.MeshGeometry.from_cadquery(_apart(), {}, angular_tolerance={"blanket": 0.1})


@pytest.mark.parametrize(
    "value, error",
    [({1.5: 0.1}, TypeError), ({1: "fine"}, TypeError), ({1: -0.1}, ValueError), (math.inf, ValueError)],
)
def test_bad_tolerances_are_refused(value, error):
    with pytest.raises(error, match="tolerance"):
        yamc.MeshGeometry.from_cadquery(_apart(), {}, tolerance=value)
