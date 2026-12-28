"""``TallyResult.to_xarray`` and ``to_dataset``: a result with the values of its
axes (score names, nuclide names, energy bin edges) attached, for named and
labelled indexing. xarray is imported on use, so yamc does not need it.
"""


def _import_xarray():
    try:
        import xarray
    except ImportError as exc:  # pragma: no cover - only without xarray installed
        raise ImportError(
            "This needs xarray. Install it with `pip install yamc[xarray]`."
        ) from exc
    return xarray


def _tally_axis_coords(tally, dims, shape):
    """Best-effort coordinate values per tally axis.

    Attaches a coordinate only when its length matches the axis size; axes
    without retrievable coordinate values (e.g. mesh voxels) are left as plain
    integer indices, which is still a valid xarray.
    """
    coords = {}
    for dim, size in zip(dims, shape):
        values = None
        if dim == "score":
            values = [str(s) for s in (tally.scores or [])]
        elif dim == "nuclide":
            values = list(tally.nuclides or [])
        elif dim == "parent_nuclide":
            values = list(tally.parent_nuclides or [])
        elif dim == "energy":
            edges = tally.energy_bins
            if edges is not None and len(edges) == size + 1:
                # one coordinate per bin -- label by the bin's lower edge (eV)
                values = list(edges[:-1])
        if values is not None and len(values) == size:
            coords[dim] = values
    return coords


def _units_attrs(result):
    """The ``units`` attribute (CF convention) when every score shares one,
    plus the source strength the values carry."""
    units = result.units
    attrs = {"units": units[0]} if len(set(units)) == 1 else {}
    if result.source_strength is not None:
        attrs["source_strength"], attrs["source_strength_per"] = result.source_strength
    return attrs


def _with_score_units(obj, result):
    """Scores with different units get them as a ``units`` coordinate on the
    ``score`` axis, since one ``units`` attribute cannot hold them. The
    energy axis is labelled in eV."""
    units = result.units
    if len(set(units)) > 1 and "score" in obj.dims:
        obj = obj.assign_coords(units=("score", units))
    if "energy" in obj.coords:
        obj["energy"].attrs["units"] = "eV"
    return obj


def to_xarray(self, field="mean"):
    """Return one tally field as a labelled ``xarray.DataArray``.

    Dimensions are named from ``dim_labels`` and carry real coordinate values
    (score names, nuclide names, energy-bin lower edges in eV) wherever yamc
    knows them. ``attrs["units"]`` holds the unit of the values (see
    ``TallyResult.units``), and ``attrs["source_strength"]`` the source
    strength when one is set. Requires xarray (``pip install yamc[xarray]``).

    Args:
        field (str): which field -- ``"mean"`` (default), ``"standard_deviation"``,
            ``"rel_err"``, ``"variance"``, ``"count"``, or ``"vov"`` (the
            dimensionless relative variance of the variance).
    """
    xr = _import_xarray()
    arr = self.to_numpy(field)
    dims = list(self.dim_labels)
    coords = _tally_axis_coords(self.tally, dims, self.shape)
    attrs = _units_attrs(self)
    if field in ("rel_err", "count", "vov"):
        attrs["units"] = "1"
    elif field == "variance" and "units" in attrs:
        attrs["units"] = f"({attrs['units']})2"
    da = xr.DataArray(arr, dims=dims, coords=coords, name=self.tally.name or field, attrs=attrs)
    if field not in ("mean", "standard_deviation"):
        if "energy" in da.coords:
            da["energy"].attrs["units"] = "eV"
        return da
    return _with_score_units(da, self)


def to_dataset(self):
    """Return ``mean``, ``standard_deviation`` and ``rel_err`` as one labelled
    ``xarray.Dataset`` sharing the tally's named, coordinate-bearing axes.

    ``mean`` and ``standard_deviation`` carry ``attrs["units"]`` (see
    ``TallyResult.units``), ``rel_err`` is ``"1"``, and the dataset's attrs
    hold the source strength when one is set. Requires xarray
    (``pip install yamc[xarray]``).
    """
    xr = _import_xarray()
    dims = list(self.dim_labels)
    coords = _tally_axis_coords(self.tally, dims, self.shape)
    attrs = _units_attrs(self)
    units = {"units": attrs.pop("units")} if "units" in attrs else {}
    data_vars = {
        "mean": (dims, self.to_numpy("mean"), units),
        "standard_deviation": (dims, self.to_numpy("standard_deviation"), units),
        "rel_err": (dims, self.to_numpy("rel_err"), {"units": "1"}),
    }
    return _with_score_units(xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs), self)
