"""VTK-HDF export for ParaView visualization.

Provides ``to_vtkhdf`` methods on Tally, Geometry, Model, Cell,
Region, NeutronSource/PhotonSource and Tracks objects. The files are written
by the Rust core (``yamc._core._Hdf5File``), so nothing beyond yamc is needed.

Usage::

    tally.to_vtkhdf("heating.vtkhdf", scaling_factor=1.6e-19 * 1e21)
    results.with_source_strength(1e20)[tally].to("W/m3").to_vtkhdf(
        "heating.vtkhdf", length_unit="m"
    )
    geometry.to_vtkhdf("geometry.vtkhdf", resolution=10000)
    model.to_vtkhdf("model.vtkhdf", samples=1000)  # geometry + source blocks
    model.to_vtkhdf("source.vtkhdf", include=["source"])
    results.tracks.to_vtkhdf("tracks.vtkhdf")  # one polyline per particle
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from yamc._core import _Hdf5File, _reduce_mesh_tally_block
from yamc._core import sources as _sources
from yamc._core import SurfaceSource as _SurfaceSource

if TYPE_CHECKING:
    import yamc


VTK_TETRA = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# The same units, and factors, as the plots' axis_units.
_CM_TO = {"mm": 10.0, "cm": 1.0, "m": 0.01, "km": 1e-5}


def _length_scale(length_unit):
    """The factor that turns yamc's cm into ``length_unit`` for written
    coordinates. Only positions are scaled; the data arrays are unchanged."""
    if length_unit not in _CM_TO:
        raise ValueError(
            f"length_unit must be one of {sorted(_CM_TO)}, got {length_unit!r}"
        )
    return _CM_TO[length_unit]



def _root(f, length_unit):
    """Create the VTKHDF root group, recording the unit of its coordinates
    as a ``length_unit`` attribute so a reader can tell cm from m."""
    root = f.create_group("VTKHDF")
    _set_length_units(root, length_unit)
    return root


def _set_length_units(group, length_unit):
    """Record ``length_unit`` on a VTKHDF group."""
    group.set_fixed_ascii_attr("length_units", length_unit)


def _score_name(score):
    """Convert a tally score (int or str) to a dataset-friendly string."""
    if isinstance(score, int):
        return f"MT{score}"
    return str(score)


def _write_imagedata_header(root, origin, spacing, shape, scale):
    """Write VTK-HDF ImageData header attributes, positions times ``scale``."""
    root.set_attr("Version", np.array([2, 1], dtype="int64"))
    root.set_fixed_ascii_attr("Type", "ImageData")
    root.set_attr(
        "Direction", np.array([1, 0, 0, 0, 1, 0, 0, 0, 1], dtype="float64")
    )
    root.set_attr("Origin", np.array(origin, dtype="float64") * scale)
    root.set_attr("Spacing", np.array(spacing, dtype="float64") * scale)
    root.set_attr(
        "WholeExtent",
        np.array([0, shape[0], 0, shape[1], 0, shape[2]], dtype="int32"),
    )


def _write_unstructured_header(root, tally, scale):
    """Write VTK-HDF UnstructuredGrid header from tally unstructured mesh data."""
    root.set_attr("Version", np.array([2, 1], dtype="int64"))
    root.set_fixed_ascii_attr("Type", "UnstructuredGrid")

    vertices = np.array(tally.unstructured_mesh_vertices, dtype="float64")
    tets = np.array(tally.unstructured_mesh_connectivity, dtype="int64")
    n_points = len(vertices)
    n_cells = len(tets)

    root.create_dataset("NumberOfPoints", np.array([n_points], dtype="int64"))
    root.create_dataset("NumberOfCells", np.array([n_cells], dtype="int64"))

    connectivity = tets.flatten()
    root.create_dataset(
        "NumberOfConnectivityIds", np.array([len(connectivity)], dtype="int64")
    )
    root.create_dataset("Points", vertices * scale)
    root.create_dataset("Connectivity", connectivity)

    offsets = np.arange(0, n_cells * 4 + 1, 4, dtype="int64")
    root.create_dataset("Offsets", offsets)

    types = np.full(n_cells, VTK_TETRA, dtype="uint8")
    root.create_dataset("Types", types)


def _compute_grid(ll, ur, resolution):
    """Compute (nx, ny, nz, dx, dy, dz) from bounding box and total voxel count."""
    wx = ur[0] - ll[0]
    wy = ur[1] - ll[1]
    wz = ur[2] - ll[2]
    vol = wx * wy * wz
    if vol <= 0:
        raise ValueError("Bounding box has zero or negative volume")
    voxel_size = (vol / resolution) ** (1 / 3)
    nx = max(1, round(wx / voxel_size))
    ny = max(1, round(wy / voxel_size))
    nz = max(1, round(wz / voxel_size))
    return nx, ny, nz, wx / nx, wy / ny, wz / nz


def _check_finite_bbox(bb, label="Object"):
    """Raise if the bounding box contains infinities."""
    if not bb.is_finite():
        raise ValueError(
            f"{label} bounding box is infinite. "
            "Use a finite geometry or provide bounds explicitly."
        )
    return list(bb.lower_left), list(bb.upper_right)


# ---------------------------------------------------------------------------
# Tally writer
# ---------------------------------------------------------------------------


def mesh_tally_to_vtkhdf(
    path: str,
    tally: yamc.Tally,
    *,
    scores: Sequence[int | str] | None = None,
    datasets: Sequence[str] = ("mean", "standard_deviation", "relative_error"),
    sum_energy: bool = True,
    sum_nuclides: bool = True,
    volume_normalization: bool = True,
    scaling_factor: float = 1.0,
    length_unit: str = "cm",
) -> None:
    """Write mesh tally results to a VTK-HDF file for ParaView visualization.

    Args:
        path: Output file path (recommended extension: ``.vtkhdf``).
        tally: A :class:`yamc.Tally` with a ``mesh`` or
            ``mesh`` set.
        scores: Which scores to include -- by name (str) or index (int).
            Default ``None`` writes all scores.
        datasets: Which statistics to write as CellData arrays.  Any
            combination of ``"mean"``, ``"standard_deviation"``,
            ``"relative_error"``.
        sum_energy: If *True* (default), sum over energy bins.  If
            *False*, write per-energy-bin arrays (``{score}_E0_mean``, …).
        sum_nuclides: If *True* (default), sum over parent nuclide bins.
            If *False*, write per-nuclide arrays
            (``{score}_{nuclide}_mean``, …).
        volume_normalization: If *True* (default), divide results by the
            mesh element volume.  For regular meshes every voxel has the
            same volume (dx·dy·dz); for unstructured meshes each
            tetrahedron volume is used.
        scaling_factor: Multiplicative factor applied to mean and
            standard_deviation values (default 1.0).  Useful for unit
            conversions (e.g. source strength).  Applied after volume
            normalization.
        length_unit: Unit of the written mesh coordinates, ``"cm"``
            (default), ``"m"``, ``"mm"`` or ``"km"``. Only the coordinates are scaled:
            volume-normalized values stay per cm³ whatever this is.

    The values are per source particle. For physical units (``"W/m3"``,
    ``"1/(cm2 s)"``, ...) write the result instead, with
    :func:`tally_result_to_vtkhdf`.
    """
    _write_mesh_tally(
        path,
        tally,
        tally,
        units=None,
        scores=scores,
        datasets=datasets,
        sum_energy=sum_energy,
        sum_nuclides=sum_nuclides,
        volume_normalization=volume_normalization,
        scaling_factor=scaling_factor,
        length_unit=length_unit,
    )


def tally_result_to_vtkhdf(
    path: str,
    result: yamc.TallyResult,
    *,
    scores: Sequence[int | str] | None = None,
    datasets: Sequence[str] = ("mean", "standard_deviation", "relative_error"),
    sum_energy: bool = True,
    sum_nuclides: bool = True,
    length_unit: str = "cm",
) -> None:
    """Write a mesh tally result, in its own units, to a VTK-HDF file.

    The values are written exactly as ``result`` holds them, so the units are
    whatever ``result.units`` says: set a source strength and convert first to
    get physical units, e.g. ``"W/m3"``, ``"1/(cm2 s)"`` or
    ``"reactions/(m3 s)"`` (``TallyResult.to`` divides by each element's
    volume for a per-volume unit). Each mean and standard deviation dataset
    carries a ``units`` attribute; relative errors carry ``"1"``.

    Pair a per-m³ unit with ``length_unit="m"`` so the coordinates and the
    values agree; the two are independent.

    Args:
        path: Output file path (recommended extension: ``.vtkhdf``).
        result: A mesh tally's :class:`yamc.TallyResult`, e.g.
            ``results.with_source_strength(1e20)[tally].to("W/m3")``.
        scores: Which scores to include -- by name (str) or index (int).
            Default ``None`` writes all scores.
        datasets: Which statistics to write as CellData arrays.  Any
            combination of ``"mean"``, ``"standard_deviation"``,
            ``"relative_error"``.
        sum_energy: If *True* (default), sum over energy bins.
        sum_nuclides: If *True* (default), sum over parent nuclide bins.
        length_unit: Unit of the written mesh coordinates, ``"cm"``
            (default), ``"m"``, ``"mm"`` or ``"km"``.
    """
    _write_mesh_tally(
        path,
        result.tally,
        result,
        units=result.units,
        scores=scores,
        datasets=datasets,
        sum_energy=sum_energy,
        sum_nuclides=sum_nuclides,
        volume_normalization=False,
        scaling_factor=1.0,
        length_unit=length_unit,
    )


def _write_mesh_tally(
    path,
    tally,
    stats,
    *,
    units,
    scores,
    datasets,
    sum_energy,
    sum_nuclides,
    volume_normalization,
    scaling_factor,
    length_unit,
):
    """Write ``mean``/``standard_deviation`` (flat, in ``tally``'s bin order)
    on ``tally``'s mesh. ``units`` is one string per score, written as each
    dataset's ``units`` attribute, or ``None`` to write none."""
    scale = _length_scale(length_unit)

    # --- Discover tally dimensions via properties ----------------------------
    unstructured = tally.has_unstructured_mesh
    mesh = tally.mesh  # RegularRectangularMesh or None

    if getattr(tally, "cylindrical_mesh", None) is not None:
        # ParaView ImageData assumes a regular Cartesian grid, which cannot
        # represent a cylindrical mesh. Volume-normalised results are still
        # available directly via ``tally`` + ``mesh.element_volume(i)``.
        raise NotImplementedError(
            "VTK-HDF export is not yet supported for cylindrical meshes; "
            "access tally results and RegularCylindricalMesh.element_volume() "
            "directly instead."
        )

    if mesh is None and not unstructured:
        raise ValueError("Tally must have a mesh set")

    all_scores = tally.scores
    n_scores = len(all_scores)
    n_parent_bins = tally.n_parent_bins
    n_energy_bins = tally.n_energy_bins
    n_mesh_bins = tally.n_mesh_bins

    # --- Resolve requested score indices ------------------------------------
    if scores is None:
        score_indices = list(range(n_scores))
    else:
        score_indices = []
        for s in scores:
            if isinstance(s, int):
                if s < 0 or s >= n_scores:
                    raise ValueError(
                        f"Score index {s} out of range (0..{n_scores - 1})"
                    )
                score_indices.append(s)
            else:
                for i, sc in enumerate(all_scores):
                    if str(sc) == str(s):
                        score_indices.append(i)
                        break
                else:
                    raise ValueError(f"Score '{s}' not found in tally")

    # --- Fetch and reshape raw data to 4-D ----------------------------------
    # Flat layout: [score][parent][energy][mesh]  (mesh fastest)
    raw_mean = np.array(stats.mean)
    expected_bins = n_scores * n_parent_bins * n_energy_bins * n_mesh_bins
    if raw_mean.size != expected_bins:
        raise ValueError(
            f"Tally has {raw_mean.size} result bins but "
            f"scores x parent_nuclides x energy_bins x mesh_bins = {expected_bins}. "
            "Tallies with additional bin dimensions (e.g. a per-nuclide "
            "``nuclides`` list) are not supported by VTK-HDF export."
        )
    raw_mean = raw_mean.reshape(
        n_scores, n_parent_bins, n_energy_bins, n_mesh_bins
    )
    raw_std = None
    if "standard_deviation" in datasets or "relative_error" in datasets:
        raw_std = np.array(stats.standard_deviation).reshape(raw_mean.shape)

    # --- Iteration labels for parent / energy dimensions --------------------
    parent_nuclide_names = tally.parent_nuclides
    if sum_nuclides or parent_nuclide_names is None:
        parent_iter = [(None, None)]  # will sum
    else:
        parent_iter = [
            (nuc, i) for i, nuc in enumerate(parent_nuclide_names)
        ]

    energy_bin_edges = tally.energy_bins
    if sum_energy or energy_bin_edges is None:
        energy_iter = [(None, None)]  # will sum
    else:
        energy_iter = [(f"E{i}", i) for i in range(n_energy_bins)]

    # --- Mesh 3-D shape for ImageData ---------------------------------------
    if not unstructured:
        nx, ny, nz = mesh.shape

    # --- Compute per-element volumes for normalization ----------------------
    if volume_normalization:
        if not unstructured:
            dx, dy, dz = mesh.width
            vol = np.full(n_mesh_bins, dx * dy * dz)
        else:
            # One boundary crossing for all element volumes.
            vol = np.asarray(tally.mesh_element_volumes())

    # --- Build CellData dict ------------------------------------------------
    # The numeric reduction (sum over parent/energy bins with covariance, volume
    # normalization, scaling, relative error) runs in the Rust core; Python
    # keeps the dataset naming and the file layout. The whole score block
    # crosses the boundary once per score.
    vol_arg = vol.tolist() if volume_normalization else None
    parent_indices = [p_idx for _, p_idx in parent_iter]
    energy_indices = [e_idx for _, e_idx in energy_iter]

    cell_data = {}

    for si in score_indices:
        sname = _score_name(all_scores[si])
        # raw_mean[si] is (n_parent, n_energy, n_mesh); flatten C-order so the
        # layout matches the Rust reducer's [parent][energy][mesh] expectation.
        block_mean = raw_mean[si].reshape(-1).tolist()
        block_std = None if raw_std is None else raw_std[si].reshape(-1).tolist()

        reductions = _reduce_mesh_tally_block(
            block_mean,
            block_std,
            n_parent_bins,
            n_energy_bins,
            n_mesh_bins,
            parent_indices,
            energy_indices,
            vol_arg,
            scaling_factor,
            source=stats,
            score_index=si,
        )

        red_idx = 0
        for p_label, p_idx in parent_iter:
            for e_label, e_idx in energy_iter:
                m, s, r = reductions[red_idx]
                red_idx += 1
                m = np.asarray(m, dtype="float64")
                s = np.asarray(s, dtype="float64")
                r = np.asarray(r, dtype="float64")

                # Dataset name: {score}[_{nuclide}][_E{i}]_{value}
                parts = [sname]
                if p_label is not None:
                    parts.append(p_label)
                if e_label is not None:
                    parts.append(e_label)
                prefix = "_".join(parts)

                # Energy bin boundaries and units as dataset attribute metadata
                attrs = {}
                if e_idx is not None and energy_bin_edges is not None:
                    attrs["energy_low_eV"] = energy_bin_edges[e_idx]
                    attrs["energy_high_eV"] = energy_bin_edges[e_idx + 1]

                for val in datasets:
                    if val == "mean":
                        arr = m
                    elif val == "standard_deviation":
                        arr = s
                    elif val == "relative_error":
                        arr = r
                    else:
                        raise ValueError(f"Unknown value type '{val}'")

                    ds_attrs = dict(attrs)
                    if units is not None:
                        ds_attrs["units"] = "1" if val == "relative_error" else units[si]
                    ds_name = f"{prefix}_{val}"
                    if not unstructured:
                        cell_data[ds_name] = (arr.reshape(nz, ny, nx), ds_attrs)
                    else:
                        cell_data[ds_name] = (arr, ds_attrs)

    # --- Write HDF5 file ----------------------------------------------------
    with _Hdf5File(path) as f:
        root = _root(f, length_unit)

        if not unstructured:
            _write_imagedata_header(root, mesh.lower_left, mesh.width, mesh.shape, scale)
        else:
            _write_unstructured_header(root, tally, scale)

        cd = root.create_group("CellData")
        for name, (data, ds_attrs) in cell_data.items():
            cd.create_dataset(name, data, dtype="float64", attrs=ds_attrs)


# ---------------------------------------------------------------------------
# Weight-window writer
# ---------------------------------------------------------------------------


def weight_windows_to_vtkhdf(
    path: str,
    windows: yamc.WeightWindowBounds,
    *,
    results: yamc.TransportResults | None = None,
    length_unit: str = "cm",
) -> None:
    """Write weight windows to a VTK-HDF ImageData file for ParaView.

    Writes ``lower_bound`` and ``upper_bound`` CellData arrays on the window
    mesh, one pair per energy group (``lower_bound_E0``, ... with
    ``energy_low_eV`` and ``energy_high_eV`` attributes) when the windows have
    energy bins. A voxel without a window is NaN. Windows
    ``Model.generate_weight_windows`` returned also get
    ``window_relative_error``, how uncertain each window's flux is. Windows
    with direction lobes (``direction_lobes``) also get ``lobe_direction``,
    the unit vector each bin's importance peaks in (zero where a bin has no
    lobe, so ParaView's glyphs show them as arrows), ``lobe_concentration``,
    ``lobe_scale`` and ``lobe_share`` (NaN where a bin has none).

    With ``results`` from a run with ``weight_window_maps=True``, also writes
    that run's map for these windows' particle, one array per counter and
    group (``checks``, ``split_copies``, ``roulette_kills``,
    ``mean_log_distance``, ... with the same ``_E0`` suffixes), so ParaView
    shows where the windows split, rouletted or did nothing beside the
    windows themselves, and per tally where its scores came from
    (``second_moment_share <tally>`` and ``mean_share <tally>``).

    Args:
        path: Output file path (recommended extension: ``.vtkhdf``).
        windows: A :class:`yamc.WeightWindowBounds`.
        results: A :class:`yamc.TransportResults` whose
            ``weight_window_maps`` to write beside the bounds, or ``None``.
        length_unit: Unit of the written coordinates, ``"cm"`` (default),
            ``"m"``, ``"mm"`` or ``"km"``. The bounds are written unchanged.

    Raises:
        ValueError: ``results`` has no map for these windows' particle, or
            its run used other windows: their fingerprints differ (see
            ``WeightWindowBounds.fingerprint``), or for results that predate
            fingerprints, the map's shape does.
    """
    scale = _length_scale(length_unit)
    mesh = windows.mesh
    nx, ny, nz = mesh.shape
    edges = windows.energy_bins
    n_groups = 1 if edges is None else len(edges) - 1
    lower = np.asarray(windows.lower_bounds, dtype="float64").reshape(n_groups, nz, ny, nx)
    upper = np.asarray(windows.upper_bounds, dtype="float64").reshape(n_groups, nz, ny, nx)
    no_window = lower < 0.0
    lower[no_window] = np.nan
    upper[no_window] = np.nan
    arrays = [("lower_bound", lower), ("upper_bound", upper)]
    generation = windows.generation
    if generation is not None and generation.get("window_relative_error") is not None:
        error = np.asarray(generation["window_relative_error"], dtype="float64")
        arrays.append(("window_relative_error", error.reshape(n_groups, nz, ny, nx)))
    lobes = windows.direction_lobes
    if lobes is not None:
        direction = np.zeros((len(lobes), 3))
        concentration = np.full(len(lobes), np.nan)
        lobe_scale = np.full(len(lobes), np.nan)
        share = np.full(len(lobes), np.nan)
        for b, lobe in enumerate(lobes):
            if lobe is not None:
                direction[b], concentration[b], lobe_scale[b], share[b] = lobe
        arrays.append(("lobe_direction", direction.reshape(n_groups, nz, ny, nx, 3)))
        arrays.append(("lobe_concentration", concentration.reshape(n_groups, nz, ny, nx)))
        arrays.append(("lobe_scale", lobe_scale.reshape(n_groups, nz, ny, nx)))
        arrays.append(("lobe_share", share.reshape(n_groups, nz, ny, nx)))
    if results is not None:
        arrays += _weight_window_map_arrays(results, windows, (n_groups, nz, ny, nx))
    with _Hdf5File(path) as f:
        root = _root(f, length_unit)
        _write_imagedata_header(root, mesh.lower_left, mesh.width, mesh.shape, scale)
        cd = root.create_group("CellData")
        for g in range(n_groups):
            suffix = "" if edges is None else f"_E{g}"
            attrs = None
            if edges is not None:
                attrs = {"energy_low_eV": edges[g], "energy_high_eV": edges[g + 1]}
            for name, data in arrays:
                cd.create_dataset(name + suffix, data[g], attrs=attrs)


def _weight_window_map_arrays(results, windows, shape):
    """The (name, array) pairs of ``results``' map for ``windows``' particle,
    each array of ``shape`` (groups, nz, ny, nx)."""
    maps = results.weight_window_maps
    particle = windows.particle
    if maps is None or particle not in maps:
        raise ValueError(
            f"these results carry no weight-window map for {particle}s: run with "
            "simulate_transport(..., weight_window_maps=True) using these windows"
        )
    used = {run.get("weight_windows", {}).get(particle) for run in results.runs} - {None}
    if used and windows.fingerprint not in used:
        raise ValueError(
            f"these {particle} windows are not the ones the run used (their fingerprints "
            "differ, see WeightWindowBounds.fingerprint): write the windows the run used"
        )
    entry = maps[particle]
    if tuple(entry["shape"]) != tuple(shape):
        raise ValueError(
            f"the {particle} map has shape {tuple(entry['shape'])} but the windows have "
            f"{tuple(shape)}: write the windows the run used"
        )
    names = [k for k in entry if k not in ("shape", "energy_bins", "score_origins")]
    arrays = [(name, np.asarray(entry[name], dtype="float64").reshape(shape)) for name in names]
    for tally, shares in (entry.get("score_origins") or {}).items():
        for name, values in shares.items():
            arrays.append((f"{name} {tally}", np.asarray(values, dtype="float64").reshape(shape)))
    return arrays


# ---------------------------------------------------------------------------
# Geometry writer
# ---------------------------------------------------------------------------


def _sample_geometry_grid(geometry, resolution, datasets):
    """Voxelize a geometry; return (ll, spacing, shape, cell_data dict).

    The per-voxel cell/material lookup runs in the Rust core
    (``Geometry.voxelize``); Python only computes the grid sizing and reshapes
    the flat result.
    """
    ds_set = set(datasets)
    _GEOM_DATASETS = {"material_id", "cell_id"}
    unknown = ds_set - _GEOM_DATASETS
    if unknown:
        raise ValueError(
            f"Unknown dataset(s) {unknown}. Valid options: {_GEOM_DATASETS}"
        )

    bb = geometry.bounding_box()
    ll, ur = _check_finite_bbox(bb, "Geometry")
    nx, ny, nz, dx, dy, dz = _compute_grid(ll, ur, resolution)

    vox = geometry.voxelize(ll, (dx, dy, dz), (nx, ny, nz))

    cell_data = {}
    if "material_id" in ds_set:
        cell_data["material_id"] = np.asarray(
            vox.material_ids, dtype="int32"
        ).reshape(nz, ny, nx)
    if "cell_id" in ds_set:
        cell_data["cell_id"] = np.asarray(
            vox.cell_ids, dtype="int32"
        ).reshape(nz, ny, nx)
    return ll, [dx, dy, dz], [nx, ny, nz], cell_data


def _write_geometry_group(root, ll, spacing, shape, cell_data, scale):
    """Write a voxelized geometry as ImageData into a VTKHDF group."""
    _write_imagedata_header(root, ll, spacing, shape, scale)
    cd = root.create_group("CellData")
    for name, arr in cell_data.items():
        cd.create_dataset(name, arr)


def geometry_to_vtkhdf(
    path: str,
    geometry: yamc.Geometry,
    *,
    resolution: int = 10000,
    datasets: Sequence[str] = ("material_id", "cell_id"),
    length_unit: str = "cm",
) -> None:
    """Write geometry to VTK-HDF ImageData with material and cell IDs.

    Samples the geometry on a 3-D regular grid and writes the requested
    CellData arrays.

    Args:
        path: Output ``.vtkhdf`` path.
        geometry: A :class:`yamc.Geometry` object.
        resolution: Approximate total number of voxels (default 10 000).
        datasets: Which CellData arrays to write.  Any combination of
            ``"material_id"`` and ``"cell_id"``.
        length_unit: Unit of the written coordinates, ``"cm"``
            (default, yamc's own), ``"m"``, ``"mm"`` or ``"km"``. Only positions are
            scaled, so files written with the same unit overlay in ParaView;
            data arrays are written exactly as without it.
    """
    scale = _length_scale(length_unit)
    ll, spacing, shape, cell_data = _sample_geometry_grid(
        geometry, resolution, datasets
    )
    with _Hdf5File(path) as f:
        root = _root(f, length_unit)
        _write_geometry_group(root, ll, spacing, shape, cell_data, scale)


# ---------------------------------------------------------------------------
# Cell writer
# ---------------------------------------------------------------------------


def cell_to_vtkhdf(
    path: str,
    cell: yamc.Cell,
    *,
    resolution: int = 10000,
    datasets: Sequence[str] = ("material_id", "cell_id"),
    length_unit: str = "cm",
) -> None:
    """Write a single cell to VTK-HDF ImageData.

    Samples the cell on a 3-D regular grid covering its bounding box and
    writes the requested CellData arrays.

    Args:
        path: Output ``.vtkhdf`` path.
        cell: A :class:`yamc.Cell` object.
        resolution: Approximate total number of voxels (default 10 000).
        datasets: Which CellData arrays to write.  Any combination of
            ``"material_id"`` and ``"cell_id"``.
        length_unit: Unit of the written coordinates, ``"cm"``
            (default, yamc's own), ``"m"``, ``"mm"`` or ``"km"``. Only positions are
            scaled, so files written with the same unit overlay in ParaView;
            data arrays are written exactly as without it.
    """
    scale = _length_scale(length_unit)
    ds_set = set(datasets)
    _CELL_DATASETS = {"material_id", "cell_id"}
    unknown = ds_set - _CELL_DATASETS
    if unknown:
        raise ValueError(
            f"Unknown dataset(s) {unknown}. Valid options: {_CELL_DATASETS}"
        )

    bb = cell.bounding_box()
    ll, ur = _check_finite_bbox(bb, "Cell")
    nx, ny, nz, dx, dy, dz = _compute_grid(ll, ur, resolution)

    want_cell = "cell_id" in ds_set
    want_mat = "material_id" in ds_set

    cid = cell.id if cell.id is not None else 1
    mid = -1
    if want_mat:
        mat = cell.material
        if mat is not None:
            mid = mat.id

    # The per-voxel inside/outside test runs in the Rust core; Python paints
    # the resolved cell/material id onto the returned mask.
    inside = np.asarray(
        cell.voxelize(ll, (dx, dy, dz), (nx, ny, nz)), dtype="int32"
    ).reshape(nz, ny, nx)

    with _Hdf5File(path) as f:
        root = _root(f, length_unit)
        _write_imagedata_header(root, ll, [dx, dy, dz], [nx, ny, nz], scale)
        cd = root.create_group("CellData")
        if want_mat:
            cd.create_dataset("material_id", np.where(inside == 1, mid, -1), dtype="int32")
        if want_cell:
            cd.create_dataset("cell_id", np.where(inside == 1, cid, -1), dtype="int32")


# ---------------------------------------------------------------------------
# Region writer
# ---------------------------------------------------------------------------


def region_to_vtkhdf(
    path: str,
    region: yamc.Region | yamc.Halfspace,
    *,
    resolution: int = 10000,
    length_unit: str = "cm",
) -> None:
    """Write a region to VTK-HDF ImageData.

    Samples the region on a 3-D regular grid and writes a ``region``
    CellData array (1 = inside, 0 = outside).

    Args:
        path: Output ``.vtkhdf`` path.
        region: A :class:`yamc.Region` or halfspace object.
        resolution: Approximate total number of voxels (default 10 000).
        length_unit: Unit of the written coordinates, ``"cm"``
            (default, yamc's own), ``"m"``, ``"mm"`` or ``"km"``. Only positions are
            scaled, so files written with the same unit overlay in ParaView;
            data arrays are written exactly as without it.
    """
    scale = _length_scale(length_unit)

    bb = region.bounding_box()
    ll, ur = _check_finite_bbox(bb, "Region")
    nx, ny, nz, dx, dy, dz = _compute_grid(ll, ur, resolution)

    # The per-voxel inside/outside test runs in the Rust core.
    inside = np.asarray(
        region.voxelize(ll, (dx, dy, dz), (nx, ny, nz)), dtype="int32"
    ).reshape(nz, ny, nx)

    with _Hdf5File(path) as f:
        root = _root(f, length_unit)
        _write_imagedata_header(root, ll, [dx, dy, dz], [nx, ny, nz], scale)
        cd = root.create_group("CellData")
        cd.create_dataset("region", inside)


# ---------------------------------------------------------------------------
# Source writer
# ---------------------------------------------------------------------------

VTK_VERTEX = 1


def _sample_source_points(sources, samples):
    """``samples`` points from the sources in all, shared out by strength as
    transport picks them; return (points, energies, source_ids) arrays."""
    first = sources[0] if isinstance(sources, (list, tuple)) and sources else sources
    if isinstance(first, _SurfaceSource):
        positions, energies = first._sample_points(samples)
        source_ids = np.zeros(samples)
    else:
        positions, energies, source_ids = _sources._sample_n_by_source(sources, samples)
    points = np.asarray(positions, dtype="float64").reshape(-1, 3)
    energies = np.asarray(energies, dtype="float64")
    source_ids = np.asarray(source_ids, dtype="int32")
    return points, energies, source_ids


def _write_source_group(root, points, energies, source_ids, scale):
    """Write sampled source points as a vertex cloud into a VTKHDF group."""
    n = len(points)
    root.set_attr("Version", np.array([2, 1], dtype="int64"))
    root.set_fixed_ascii_attr("Type", "UnstructuredGrid")

    root.create_dataset("NumberOfPoints", np.array([n], dtype="int64"))
    root.create_dataset("NumberOfCells", np.array([n], dtype="int64"))
    root.create_dataset("NumberOfConnectivityIds", np.array([n], dtype="int64"))
    root.create_dataset("Points", points * scale)
    root.create_dataset("Connectivity", np.arange(n, dtype="int64"))
    root.create_dataset("Offsets", np.arange(n + 1, dtype="int64"))
    root.create_dataset("Types", np.full(n, VTK_VERTEX, dtype="uint8"))

    pd = root.create_group("PointData")
    pd.create_dataset("energy", energies)
    pd.create_dataset("source_id", source_ids)


def source_to_vtkhdf(
    path: str,
    sources: yamc.NeutronSource
    | yamc.PhotonSource
    | yamc.SurfaceSource
    | Sequence[yamc.NeutronSource | yamc.PhotonSource],
    *,
    samples: int = 1000,
    length_unit: str = "cm",
) -> None:
    """Write source sample points to a VTK-HDF UnstructuredGrid file.

    Samples ``samples`` points in all, each from a source picked by its
    strength as transport picks them (see :func:`yamc.sources.sample_n`), and
    writes the positions as a point cloud, so the cloud follows the emission.
    Each point carries ``energy`` and ``source_id`` (the index of its source
    in the list) PointData so sources can be distinguished in ParaView.

    Args:
        path: Output ``.vtkhdf`` path.
        sources: A single :class:`yamc.NeutronSource` (or :class:`yamc.PhotonSource`), a list of
            them, or a :class:`yamc.SurfaceSource`.
        samples: Number of sample points in all, shared out between the
            sources by strength (default 1 000).
        length_unit: Unit of the written coordinates, ``"cm"``
            (default, yamc's own), ``"m"``, ``"mm"`` or ``"km"``. Only positions are
            scaled, so files written with the same unit overlay in ParaView;
            data arrays are written exactly as without it.
    """
    scale = _length_scale(length_unit)
    points, energies, source_ids = _sample_source_points(sources, samples)
    with _Hdf5File(path) as f:
        root = _root(f, length_unit)
        _write_source_group(root, points, energies, source_ids, scale)


# ---------------------------------------------------------------------------
# Model writer
# ---------------------------------------------------------------------------


def model_to_vtkhdf(
    path: str,
    model: yamc.Model,
    *,
    include: str | Sequence[str] = ("geometry", "source"),
    resolution: int = 10000,
    datasets: Sequence[str] = ("material_id", "cell_id"),
    samples: int = 1000,
    length_unit: str = "cm",
) -> None:
    """Write model geometry and/or sampled source points to one VTK-HDF file.

    With both blocks selected (the default) the file is a VTK-HDF
    PartitionedDataSetCollection holding an ImageData block named
    ``geometry`` and a point-cloud block named ``source``; opening it in
    ParaView (5.12+) shows both together.  With a single entry the file
    is a plain dataset, identical to ``Geometry.to_vtkhdf`` /
    ``NeutronSource.to_vtkhdf`` output.

    Args:
        path: Output ``.vtkhdf`` path.
        model: A :class:`yamc.Model`.
        include: Which blocks to write -- an iterable containing
            ``"geometry"`` and/or ``"source"`` (default both).
        resolution: Approximate total voxel count for the geometry block
            (default 10 000).
        datasets: Geometry CellData arrays to write.  Any combination of
            ``"material_id"`` and ``"cell_id"``.
        samples: Number of sample points in the source block, in all,
            shared out between the sources by strength (default 1 000).
        length_unit: Unit of the written coordinates, ``"cm"``
            (default, yamc's own), ``"m"``, ``"mm"`` or ``"km"``. Only positions are
            scaled, so files written with the same unit overlay in ParaView;
            data arrays are written exactly as without it.
    """
    scale = _length_scale(length_unit)

    if isinstance(include, str):
        include = (include,)
    include = tuple(dict.fromkeys(include))  # dedupe, preserve order
    unknown = set(include) - {"geometry", "source"}
    if unknown:
        raise ValueError(
            f"Unknown include entries {unknown}. "
            "Valid options: 'geometry', 'source'"
        )
    if not include:
        raise ValueError("include must contain 'geometry' and/or 'source'")

    if len(include) == 1:
        if include[0] == "geometry":
            geometry_to_vtkhdf(
                path,
                model.geometry,
                resolution=resolution,
                datasets=datasets,
                length_unit=length_unit,
            )
        else:
            source_to_vtkhdf(
                path, model.source, samples=samples, length_unit=length_unit
            )
        return

    # Sample everything before touching the file so bad inputs fail fast
    # without leaving a partial file behind.
    blocks = {
        "geometry": _sample_geometry_grid(model.geometry, resolution, datasets),
        "source": _sample_source_points(model.source, samples),
    }

    # The collection layout also needs creation-order tracking on the VTKHDF
    # group, the blocks and an Assembly group, plus a soft link from Assembly to
    # each block. Opening the file with ``blocks`` adds those. The Assembly group
    # is copied from a skeleton, as the hdf5-pure crate that writes the file
    # cannot yet create a soft link
    # (https://github.com/CramBL/hdf5-pure/issues/1541). Once it can, the
    # Assembly group and its links can be described here like the rest, and
    # ``blocks`` can go.
    with _Hdf5File(path, blocks=list(include)) as f:
        root = _root(f, length_unit)
        root.set_attr("Version", np.array([2, 2], dtype="int64"))
        root.set_fixed_ascii_attr("Type", "PartitionedDataSetCollection")

        for idx, name in enumerate(include):
            block = root.create_group(name)
            _set_length_units(block, length_unit)
            block.set_attr("Index", idx)
            if name == "geometry":
                _write_geometry_group(block, *blocks["geometry"], scale)
            else:
                _write_source_group(block, *blocks["source"], scale)


# ---------------------------------------------------------------------------
# Polyline writer (particle tracks)
# ---------------------------------------------------------------------------


def polylines_to_vtkhdf(
    path: str,
    points: Sequence[Sequence[float]],
    offsets: Sequence[int],
    *,
    point_data: dict | None = None,
    cell_data: dict | None = None,
    length_unit: str = "cm",
) -> None:
    """Write polylines to a VTK-HDF PolyData file.

    Line ``j`` runs through ``points[offsets[j]:offsets[j + 1]]``.

    Args:
        path: Output ``.vtkhdf`` path.
        points: ``[x, y, z]`` per point (cm).
        offsets: Start of each line in ``points``, plus the point count
            (length = number of lines + 1, first entry 0).
        point_data: Arrays of one value per point, keyed by name.
        cell_data: Arrays of one value per line, keyed by name.
        length_unit: Unit of the written coordinates, ``"cm"``
            (default, yamc's own), ``"m"``, ``"mm"`` or ``"km"``. Only positions are
            scaled, so files written with the same unit overlay in ParaView;
            data arrays are written exactly as without it.
    """
    with _Hdf5File(path) as f:
        _add_polylines(f, points, offsets, point_data, cell_data, length_unit)


def _add_polylines(f, points, offsets, point_data, cell_data, length_unit):
    """Lay out the polylines of ``polylines_to_vtkhdf`` in the open file ``f``;
    return its VTKHDF group, for the caller to add to."""
    scale = _length_scale(length_unit)
    points = np.asarray(points, dtype="float64").reshape(-1, 3)
    offsets = np.asarray(offsets, dtype="int64")
    n_points, n_lines = len(points), len(offsets) - 1
    if n_lines < 0 or offsets[0] != 0 or offsets[-1] != n_points:
        raise ValueError(
            f"offsets must start at 0 and end at the point count ({n_points}), "
            f"got {offsets[:1].tolist()} ... {offsets[-1:].tolist()}"
        )
    for kind, data, n in (("point", point_data, n_points), ("cell", cell_data, n_lines)):
        for name, values in (data or {}).items():
            if len(values) != n:
                raise ValueError(f"{kind}_data[{name!r}] has {len(values)} values, expected {n}")

    root = _root(f, length_unit)
    root.set_attr("Version", np.array([2, 1], dtype="int64"))
    root.set_fixed_ascii_attr("Type", "PolyData")
    root.create_dataset("NumberOfPoints", np.array([n_points], dtype="int64"))
    root.create_dataset("Points", points * scale)
    # PolyData requires all four topology groups; only Lines is populated.
    for name in ("Vertices", "Lines", "Polygons", "Strips"):
        lines = name == "Lines"
        g = root.create_group(name)
        g.create_dataset("NumberOfCells", np.array([n_lines if lines else 0], dtype="int64"))
        g.create_dataset(
            "NumberOfConnectivityIds", np.array([n_points if lines else 0], dtype="int64")
        )
        g.create_dataset("Offsets", offsets if lines else np.zeros(1, dtype="int64"))
        g.create_dataset("Connectivity", np.arange(n_points if lines else 0, dtype="int64"))
    for group, data in (("PointData", point_data), ("CellData", cell_data)):
        g = root.create_group(group)
        for name, values in (data or {}).items():
            g.create_dataset(name, values)
    return root


def tracks_to_vtkhdf(
    path: str, tracks: yamc.Tracks, *, length_unit: str = "cm"
) -> None:
    """Write particle tracks to a VTK-HDF PolyData file, one polyline per track.

    Per point (``PointData``): ``energy`` (eV, after the event), ``weight``,
    ``event_type`` and ``cell_id`` (-1 if unknown). Per line (``CellData``):
    ``particle_type``, ``particle_id``, ``parent_id`` (-1 for source
    particles), ``generation`` and ``history``. ``event_type`` and
    ``particle_type`` are integer codes (ParaView colours by numbers); their
    names are stored in the root attributes ``event_type_names`` and
    ``particle_type_names``. Coordinates are in ``length_unit``, so tracks
    overlay ``Model.to_vtkhdf`` output written with the same unit in ParaView.

    Args:
        path: Output ``.vtkhdf`` path.
        tracks: The ``Tracks`` from ``Model.simulate_transport(capture_tracks=...)``.
        length_unit: Unit of the written coordinates, ``"cm"``
            (default, yamc's own), ``"m"``, ``"mm"`` or ``"km"``. Only positions are
            scaled, so files written with the same unit overlay in ParaView;
            data arrays are written exactly as without it.
    """
    p = tracks.polylines()
    with _Hdf5File(path) as f:
        root = _add_polylines(
            f,
            p["points"],
            p["offsets"],
            {k: p[k] for k in ("energy", "weight", "event_type", "cell_id")},
            {k: p[k] for k in ("particle_type", "particle_id", "parent_id", "generation", "history")},
            length_unit,
        )
        for key in ("event_type_names", "particle_type_names"):
            root.set_ascii_strings_attr(key, p[key])
