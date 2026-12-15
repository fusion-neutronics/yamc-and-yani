"""Geometry.check_overlaps finds overlapping cells and gaps."""

import math

import pytest

import yamc


def _lens(r, d):
    """Volume two spheres of radius r, d apart, share."""
    return math.pi * (4 * r + d) * (2 * r - d) ** 2 / 12


def test_overlapping_cells_are_found():
    a = yamc.Cell(region=yamc.Sphere(radius=2.0).below)
    b = yamc.Cell(region=yamc.Sphere(x0=2.0, radius=2.0).below)
    report = yamc.Geometry([a, b]).check_overlaps(samples=200_000, seed=4)
    assert [o.cell_ids for o in report.overlaps] == [(a.id, b.id)]
    overlap = report.overlaps[0]
    assert abs(overlap.volume - _lens(2.0, 2.0)) < 5 * overlap.standard_deviation
    # No vacuum boundary: nothing to call a gap.
    assert report.gap_volume is None
    assert report.stop_reason == "samples"
    assert report.missed_volume > 0


def test_a_small_overlap_is_found():
    """A small cell inside a large one is sampled in its own box."""
    big = yamc.Cell(region=yamc.Sphere(radius=10.0).below)
    small = yamc.Cell(region=yamc.Sphere(x0=3.0, radius=0.2).below)
    report = yamc.Geometry([big, small]).check_overlaps(seed=2)
    assert len(report.overlaps) == 1
    assert report.overlaps[0].volume == pytest.approx(4 / 3 * math.pi * 0.008, rel=0.05)


def test_exact_cells_that_fill_the_boundary_need_no_sampling():
    inner = yamc.Sphere(radius=2.0)
    outer = yamc.Sphere(radius=5.0, boundary="vacuum")
    geometry = yamc.Geometry([yamc.Cell(region=inner.below), yamc.Cell(region=inner.above & outer.below)])
    report = geometry.check_overlaps()
    assert report.stop_reason == "analytical"
    assert report.overlaps == []
    assert (report.gap_volume, report.samples, report.missed_volume) == (0.0, 0, 0.0)


def test_a_gap_is_found():
    s1, s2 = yamc.Sphere(radius=1.0), yamc.Sphere(radius=2.0)
    outer = yamc.Sphere(radius=5.0, boundary="vacuum")
    geometry = yamc.Geometry([yamc.Cell(region=s1.below), yamc.Cell(region=s2.above & outer.below)])
    report = geometry.check_overlaps(samples=400_000)
    assert report.overlaps == []
    assert abs(report.gap_volume - 4 / 3 * math.pi * 7) < 5 * report.gap_standard_deviation


def test_max_runtime_and_reproducibility():
    a = yamc.Cell(region=yamc.Sphere(radius=2.0).below)
    b = yamc.Cell(region=yamc.Sphere(x0=2.0, radius=2.0).below)
    geometry = yamc.Geometry([a, b])
    assert geometry.check_overlaps(max_runtime=0.05).stop_reason == "max_runtime"
    first = geometry.check_overlaps(samples=50_000, seed=9).overlaps[0]
    again = geometry.check_overlaps(samples=50_000, seed=9).overlaps[0]
    assert (first.volume, first.num_hits) == (again.volume, again.num_hits)
    with pytest.raises(ValueError, match="samples must be positive"):
        geometry.check_overlaps(samples=0)
