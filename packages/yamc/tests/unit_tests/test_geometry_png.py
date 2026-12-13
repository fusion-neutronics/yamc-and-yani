"""Geometry PNG plots: a readable size by default, and colours that belong to
the material or cell, not to the order a slice meets them."""

import struct

import yamc


def _png_size(data):
    return struct.unpack(">II", data[16:24])


def _geometry():
    steel = yamc.Material(composition={"Fe": 1.0}, density=7.9, name="steel")
    inner = yamc.Sphere(radius=10.0)
    outer = yamc.Sphere(radius=30.0, boundary="vacuum")
    return yamc.Geometry(
        [
            yamc.Cell(region=inner.below, material=steel, name="core"),
            yamc.Cell(region=inner.above & outer.below, name="gap"),
        ]
    )


def test_the_default_png_is_a_readable_size():
    width, height = _png_size(_geometry().plot(basis="xz").to_png())
    # 400,000 pixels of slice, about 630 square, plus axes and legend.
    assert width >= 630 and height >= 630, (width, height)


def test_resolution_still_sets_the_size():
    small = _png_size(_geometry().plot(basis="xz", resolution=10_000).to_png())
    large = _png_size(_geometry().plot(basis="xz").to_png())
    assert small[0] < large[0] and small[1] < large[1]


def test_sample_slice_keeps_its_default():
    s = _geometry().sample_slice(basis="xz")
    assert len(s.cell_ids) * len(s.cell_ids[0]) <= 40_000
