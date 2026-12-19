"""The thin layer behind ``MeshGeometry.from_step`` and ``MeshGeometry.from_cadquery``.

springrep, a CAD kernel in Rust built into yamc, reads the STEP file, checks its solids for
overlaps, imprints them so touching solids share their contact faces, and meshes every face
once (:func:`yamc._core.springrep_mesh_step`). This module only turns options into that call,
raises its findings as errors, and fills tet volumes. A cadquery assembly is written to STEP
by cadquery itself, so yamc never imports cadquery.
"""

from __future__ import annotations

import os
import tempfile

from yamc._core import springrep_mesh_step

# Chordal deflection (cm) and angular deflection (radians) of the surface mesh.
_DEFAULT_TOLERANCE = 0.5
_DEFAULT_ANGULAR_TOLERANCE = 0.2

# Where the CAD options springrep cannot honour yet are tracked.
_TRACKING = "https://github.com/fusion-neutronics/yamc-and-yani/issues/205"


class MeshFidelityError(ValueError):
    """The surface mesh deviates grossly from the CAD it was meshed from."""


class OverlappingSolidsError(ValueError):
    """Two input solids claim the same region of space."""


def _positive(value, name):
    if isinstance(value, dict):
        raise NotImplementedError(
            f"{name} by solid needs meshing an imprinted assembly with options per part, "
            f"which springrep does not offer yet: give one {name} for every solid "
            f"(tracked in {_TRACKING})"
        )
    if not (isinstance(value, (int, float)) and value > 0):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return float(value)


def _mesh_geometry_from_step(
    step,
    materials,
    *,
    material_tags="step_names",
    tet_volumes=None,
    target_edge_length=None,
    implicit_complement_material=None,
    graveyard_offset=None,
    boundary_tags=None,
    cm_per_unit=1.0,
    tolerance=None,
    angular_tolerance=None,
    fidelity_check=True,
    overlaps="error",
    mesh_threads="all",
    _cm_per_file_mm=0.1,
):
    """The body of ``MeshGeometry.from_step``.

    *step* is a path or the file's bytes. Every length option is in the caller's unit, scaled
    to cm by *cm_per_unit*; the file's own lengths are read in its unit, and
    *_cm_per_file_mm* says how many cm a millimetre of it is.
    """
    from yamc import MeshGeometry

    if not isinstance(step, (bytes, bytearray)):
        with open(os.fspath(step), "rb") as f:
            step = f.read()
    if overlaps not in ("error", "ignore"):
        raise NotImplementedError(
            f"overlaps={overlaps!r} needs meshing without imprinting, which springrep does not "
            f"offer yet: use 'error' or 'ignore' (tracked in {_TRACKING})"
        )

    def cm(x):
        return None if x is None else x * cm_per_unit

    tolerance = _DEFAULT_TOLERANCE if tolerance is None else cm(_positive(tolerance, "tolerance"))
    angular_tolerance = _positive(
        _DEFAULT_ANGULAR_TOLERANCE if angular_tolerance is None else angular_tolerance,
        "angular_tolerance",
    )
    if isinstance(target_edge_length, dict):
        target_edge_length = {k: cm(v) for k, v in target_edge_length.items()}
    else:
        target_edge_length = cm(target_edge_length)

    result = springrep_mesh_step(
        bytes(step),
        _cm_per_file_mm,
        tolerance,
        angular_tolerance,
        material_tags,
        boundary_tags=boundary_tags,
        check_overlaps=overlaps == "error",
    )
    tags = result["tags"]
    if result["overlaps"]:
        found = "; ".join(
            f"{tags[a - 1]!r} (solid {a}) and {tags[b - 1]!r} (solid {b}), "
            f"{depth:.4g} cm deep"
            for a, b, depth in result["overlaps"]
        )
        raise OverlappingSolidsError(
            f"solids overlap: {found}. Each region of space must belong to one solid; fix the "
            "CAD, or pass overlaps='ignore' to mesh it anyway"
        )
    if fidelity_check and result["problems"]:
        raise MeshFidelityError(
            "the surface mesh is far from the CAD:\n  "
            + "\n  ".join(result["problems"])
            + "\nTry a smaller tolerance or angular_tolerance, or pass fidelity_check=False"
        )
    geometry = MeshGeometry.from_arrow(
        result["arrow"],
        materials,
        implicit_complement_material=implicit_complement_material,
        graveyard_offset=cm(graveyard_offset),
    )
    # No face is moved off the CAD to keep its volume yet (that needs springrep's per-face
    # volume, tracked in #205), so there are no face-volume statistics to report.
    geometry = geometry._with_report({"overlaps": [], "face_volumes": None})
    if tet_volumes:
        geometry = geometry.add_tets(list(tet_volumes), target_edge_length, mesh_threads=mesh_threads)
    return geometry


def _leaf_parts(assembly):
    """The parts of a cadquery assembly that hold its shapes, depth first."""
    for child in assembly.children:
        if child.children:
            yield from _leaf_parts(child)
        else:
            yield child


def _solid_tags(assembly, material_tags):
    """One tag per solid, in the order cadquery writes the solids to STEP, from one tag per
    leaf part (or the ``"assembly_names"`` and ``"assembly_materials"`` shortcuts)."""
    leaves = list(_leaf_parts(assembly))
    if material_tags == "assembly_names":
        part_tags = [leaf.name for leaf in leaves]
    elif material_tags == "assembly_materials":
        part_tags = []
        for leaf in leaves:
            material = getattr(leaf, "material", None)
            if material is None or getattr(material, "name", None) is None:
                raise ValueError(
                    f"Part {leaf.name!r} has no material assigned. Assign materials with "
                    "cq.Material('name') or provide an explicit material_tags list."
                )
            part_tags.append(str(material.name))
    elif isinstance(material_tags, str):
        raise ValueError(
            "material_tags string must be 'assembly_names' or 'assembly_materials', "
            f"got {material_tags!r}"
        )
    else:
        part_tags = [str(t) for t in material_tags]
        if len(part_tags) != len(leaves):
            raise ValueError(f"{len(part_tags)} material tags for {len(leaves)} parts")
    tag_of = dict(zip((leaf.name for leaf in leaves), part_tags))
    tags = []
    for shape, name, location, _ in assembly:
        leaf = name.rsplit("/", 1)[-1]
        if leaf not in tag_of:
            raise ValueError(f"part {name!r} holds a shape but has children: give it its own part")
        tags += [tag_of[leaf]] * len(shape.moved(location).Solids())
    return tags


def _step_of(assembly):
    """The assembly written as STEP by cadquery."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "assembly.step")
        assembly.export(path)
        with open(path, "rb") as f:
            return f.read()


def _mesh_geometry_from_cadquery(
    assembly,
    materials,
    material_tags="assembly_names",
    cm_per_unit=1.0,
    imprint=True,
    contact_tolerance=None,
    **options,
):
    """The body of ``MeshGeometry.from_cadquery``: the assembly goes to STEP through cadquery,
    and from there the way ``from_step`` goes. Materials come from the assembly, not the file,
    since cadquery's STEP writer drops the material of a part made by a boolean or a fillet.
    """
    if not imprint or contact_tolerance is not None:
        raise NotImplementedError(
            "meshing without imprinting (imprint=False, contact_tolerance) needs contact "
            f"detection between unimprinted solids, which springrep does not offer yet "
            f"(tracked in {_TRACKING})"
        )
    tags = _solid_tags(assembly, material_tags)
    # cadquery writes the numbers the assembly was drawn with as millimetres.
    return _mesh_geometry_from_step(
        _step_of(assembly),
        materials,
        material_tags=tags,
        cm_per_unit=cm_per_unit,
        _cm_per_file_mm=cm_per_unit,
        **options,
    )
