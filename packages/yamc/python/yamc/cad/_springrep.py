"""The thin layer behind ``MeshGeometry.from_step`` and ``MeshGeometry.from_cadquery``.

springrep, a CAD kernel in Rust built into yamc, reads the STEP file and imprints its solids so
touching solids share their contact faces; yamm, yamc's mesher, meshes every face once from
springrep's geometry (:class:`yamc._core.SpringrepModel`). This module only turns options into
those calls, raises their findings as errors, and fills tet volumes. A cadquery assembly is
written to STEP by cadquery itself, so yamc never imports cadquery.
"""

from __future__ import annotations

import math
import numbers
import os
import tempfile
import warnings

from yamc._core import _SpringrepModel

# Chordal deflection (cm) and angular deflection (radians) of the surface mesh of a solid the
# caller does not set. Chosen on large imported B-spline models, where 0.5 / 0.2 kept the worst
# solid's volume within 0.1% and lost no particles.
_DEFAULT_TOLERANCE = 0.5
_DEFAULT_ANGULAR_TOLERANCE = 0.2

# Move vertices so every curved face's mesh encloses the CAD face's volume (see
# SpringrepModel.mesh). Off only to compare against.
_PRESERVE_FACE_VOLUMES = True


class MeshFidelityError(ValueError):
    """The surface mesh deviates grossly from the CAD it was meshed from."""


class OverlappingSolidsError(ValueError):
    """Two input solids claim the same region of space."""


def _positive_finite(value, label, expected="a number"):
    """*value* as a float, refusing anything but a positive finite number."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{label} must be {expected}, got {type(value).__name__}")
    if not (value > 0 and math.isfinite(value)):
        raise ValueError(f"{label} must be positive and finite, got {value!r}")
    return float(value)


def _check_per_solid(value, name):
    """A per-solid setting checked before the CAD is read, so a mistake fails fast: a number
    for every solid, or a dict from 1-based solid id or material tag to a number. Returns it
    with its keys as int or str and its numbers as floats."""
    if not isinstance(value, dict):
        return _positive_finite(
            value, name, "a number, or a dict from solid id or material tag to a number"
        )
    checked = {}
    for key, number in value.items():
        if isinstance(key, bool) or not isinstance(key, (numbers.Integral, str)):
            raise TypeError(
                f"{name} keys must be int (solid id) or str (material tag), "
                f"got {type(key).__name__}"
            )
        if not isinstance(key, str):
            key = int(key)
            if key < 1:
                raise ValueError(f"{name} key {key} is not a solid id: solid ids start at 1")
        checked[key] = _positive_finite(number, f"{name}[{key!r}]")
    return checked


def _per_solid(value, name, default, solid_tags):
    """One value per solid, in solid id order, from a setting checked by
    :func:`_check_per_solid`. A material tag sets every solid with that tag; solids the dict
    does not name take *default*."""
    count = len(solid_tags)
    if not isinstance(value, dict):
        return [value] * count
    resolved = {}
    for key, number in value.items():
        if isinstance(key, int):
            if key > count:
                raise ValueError(
                    f"{name} key {key} is not a solid id: the largest solid id is {count}"
                )
            sids = [key]
        else:
            sids = [i + 1 for i, tag in enumerate(solid_tags) if tag == key]
            if not sids:
                raise ValueError(
                    f"Material tag {key!r} in {name} is on no solid. The solids' "
                    f"material tags are: {sorted(set(solid_tags))}"
                )
        for sid in sids:
            if resolved.setdefault(sid, number) != number:
                raise ValueError(
                    f"Solid {sid} ({solid_tags[sid - 1]!r}) is given two {name} "
                    f"values, {resolved[sid]!r} and {number!r}, by solid id and "
                    "by material tag. Give each solid one value."
                )
    return [resolved.get(sid, default) for sid in range(1, count + 1)]


def _rayon_threads(threads):
    """*threads*, checked: ``None`` leaves the work on rayon's global pool."""
    if threads is None or (type(threads) is int and threads > 0):
        return threads
    raise ValueError(f"threads must be None (all) or a positive integer, got {threads!r}")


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
    tolerance=_DEFAULT_TOLERANCE,
    angular_tolerance=_DEFAULT_ANGULAR_TOLERANCE,
    fidelity_check=True,
    imprint=True,
    contact_tolerance=None,
    overlaps="error",
    threads=None,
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
    if overlaps not in ("error", "smaller_wins", "ignore"):
        raise ValueError(
            f"overlaps must be 'error', 'smaller_wins' or 'ignore', got {overlaps!r}"
        )
    if imprint and contact_tolerance is not None:
        raise ValueError(
            "contact_tolerance only applies with imprint=False: an imprinted mesh shares the "
            "surface between touching solids, so there is no contact to resolve"
        )
    if imprint and overlaps == "smaller_wins":
        raise ValueError(
            "overlaps='smaller_wins' needs imprint=False: an imprinted mesh is tracked across "
            "the surfaces its solids share, which cannot give an overlap to one of them"
        )
    if contact_tolerance is not None:
        if isinstance(contact_tolerance, bool) or not isinstance(contact_tolerance, numbers.Real):
            raise TypeError(
                "contact_tolerance must be a number, one distance for the whole model, got "
                f"{type(contact_tolerance).__name__}"
            )
        if not (contact_tolerance >= 0.0 and math.isfinite(contact_tolerance)):
            raise ValueError(
                f"contact_tolerance must be a non-negative distance, got {contact_tolerance!r}"
            )

    def cm(x):
        return None if x is None else x * cm_per_unit

    tolerance = _check_per_solid(tolerance, "tolerance")
    if isinstance(tolerance, dict):
        tolerance = {k: cm(v) for k, v in tolerance.items()}
    else:
        tolerance = cm(tolerance)
    angular_tolerance = _check_per_solid(angular_tolerance, "angular_tolerance")
    if isinstance(target_edge_length, dict):
        target_edge_length = {k: cm(v) for k, v in target_edge_length.items()}
    else:
        target_edge_length = cm(target_edge_length)
    threads = _rayon_threads(threads)

    model = _SpringrepModel(bytes(step), _cm_per_file_mm, material_tags, imprint=imprint)
    tags = model.tags
    tolerance = _per_solid(tolerance, "tolerance", _DEFAULT_TOLERANCE, tags)
    result = model.mesh(
        tolerance,
        _per_solid(angular_tolerance, "angular_tolerance", _DEFAULT_ANGULAR_TOLERANCE, tags),
        boundary_tags=boundary_tags,
        overlaps=overlaps,
        contact_tolerance=cm(contact_tolerance),
        fidelity_check=fidelity_check,
        threads=threads,
        preserve_face_volumes=_PRESERVE_FACE_VOLUMES,
    )

    def name(sid):
        return f"solid {sid} ({tags[sid - 1]!r})"

    if fidelity_check and result["problems"]:
        raise MeshFidelityError(
            "Surface mesh deviates grossly from the CAD. Transport on such a mesh produces "
            "wrong physics, often without losing a particle. Problems:\n  "
            + "\n  ".join(result["problems"])
            + "\nPass fidelity_check=False to bypass this gate."
        )
    if result["overlaps"]:
        per_solid = contact_tolerance is None
        found = "\n  ".join(
            f"{name(a)} and {name(b)} overlap {depth:.4g} deep"
            + (
                f", more than the {2 * max(tolerance[a - 1], tolerance[b - 1]):.4g} their "
                "facetings explain"
                if per_solid
                else ""
            )
            + f" (roughly {100 * exposure:.2g}% of tracks cross the overlap)"
            for a, b, depth, exposure in result["overlaps"]
        )
        limit = (
            "twice the larger deflection of the two solids"
            if per_solid
            else f"the contact tolerance ({cm(contact_tolerance):g})"
        )
        if imprint:
            how = (
                "The imprint shares the surfaces where solids coincide, but does not split "
                "solids whose surfaces cross: both come out whole and still overlap. Transport "
                "then gives the overlap to whichever solid a particle was already in, which "
                "gives wrong tallies and no lost particles. Cut one solid from the other in the "
                "CAD (for instance b = b.cut(a)), or mesh with imprint=False and "
                "overlaps='smaller_wins' to give each overlap to the smaller solid of the pair."
            )
        else:
            how = (
                "Without imprinting, an overlap belongs to whichever solid a particle was "
                "already in. That is harmless for the slivers two facetings of one surface leave "
                "between them, but a solid sitting inside another is never entered by particles "
                "arriving from outside it, which gives wrong tallies and no lost particles. Cut "
                "one solid from the other in the CAD (for instance b = b.cut(a)); or pass "
                "overlaps='smaller_wins' to give each overlap to the smaller solid of the pair; "
                "or, if the overlap is modelling slack you accept, pass a contact_tolerance "
                "above its depth."
            )
        raise OverlappingSolidsError(
            f"Solids overlap deeper than {limit}:\n  {found}\n{how} Pass overlaps='ignore' to "
            "bypass this gate."
        )
    if result["smaller_wins_lines"]:
        warnings.warn(
            "Resolving overlapping solids, smaller solid wins:\n  "
            + "\n  ".join(result["smaller_wins_lines"]),
            stacklevel=3,
        )
    geometry = MeshGeometry.from_arrow(
        result["arrow"],
        materials,
        implicit_complement_material=implicit_complement_material,
        graveyard_offset=cm(graveyard_offset),
    )
    geometry = geometry._with_report(
        {"overlaps": list(result["smaller_wins"]), "face_volumes": result["face_volumes"]}
    )
    if tet_volumes:
        geometry = geometry.add_tets(list(tet_volumes), target_edge_length, threads=threads)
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


def _faces_in(step):
    """The number of faces in STEP text."""
    return step.count(b"ADVANCED_FACE(")


def _step_of(export):
    """The STEP text that *export*, a method of a cadquery assembly or shape, writes."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "assembly.step")
        export(path)
        with open(path, "rb") as f:
            return f.read()


def _step_of_assembly(assembly):
    """The STEP text of a cadquery assembly, with every face of its parts.

    cadquery's STEP writer leaves out, without a word, every face with an offset curve for an
    edge (https://github.com/Open-Cascade-SAS/OCCT/issues/1968), so the parts that lose faces are
    written as splines.
    """
    step = _step_of(assembly.export)
    # cadquery writes a shape once per color, however many parts share it.
    parts = [
        ((frozenset(shape.Faces()), color and color.toTuple()), shape, name, location, color)
        for shape, name, location, color in assembly
    ]
    if _faces_in(step) >= sum(len(faces) for faces, _ in {key for key, *_ in parts}):
        return step
    whole, splines, lost = type(assembly)(), {}, []
    for number, (key, shape, name, location, color) in enumerate(parts):
        if key not in splines:
            faces = len(key[0])
            if _faces_in(_step_of(shape.exportStep)) < faces:
                shape = shape.toSplines(9, 1e-6)
                missing = faces - _faces_in(_step_of(shape.exportStep))
                if missing > 0:
                    lost.append(f"{name.rsplit('/', 1)[-1]!r} ({missing} of {faces} faces)")
            splines[key] = shape
        whole.add(splines[key], loc=location, name=str(number), color=color)
    if lost:
        raise ValueError(f"cadquery's STEP export loses faces of {', '.join(lost)}")
    return _step_of(whole.export)


def _mesh_geometry_from_cadquery(
    assembly,
    materials,
    material_tags="assembly_names",
    cm_per_unit=1.0,
    **options,
):
    """The body of ``MeshGeometry.from_cadquery``: the assembly goes to STEP through cadquery,
    and from there the way ``from_step`` goes. Materials come from the assembly, not the file,
    since cadquery's STEP writer drops the material of a part made by a boolean or a fillet.
    """
    tags = _solid_tags(assembly, material_tags)
    # cadquery writes the numbers the assembly was drawn with as millimetres.
    return _mesh_geometry_from_step(
        _step_of_assembly(assembly),
        materials,
        material_tags=tags,
        cm_per_unit=cm_per_unit,
        _cm_per_file_mm=cm_per_unit,
        **options,
    )
