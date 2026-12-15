import math

import pytest
import yamc


def test_sphere_volume():
    """Sphere volume should be within 2% of 4/3 * pi * r^3."""
    r = 5.0
    s = yamc.Sphere(x0=0, y0=0, z0=0, radius=r)
    region = s.below
    result = region.calculate_volume(samples=1_000_000, seed=42)
    analytical = 4.0 / 3.0 * math.pi * r**3
    assert abs(result.volume - analytical) / analytical < 0.02


def _capped_sphere(r):
    """A sphere cut by a plane through it: no closed form is proven for it,
    so its volume is sampled."""
    return yamc.Sphere(x0=0, y0=0, z0=0, radius=r).below & yamc.Plane(axis="x", offset=0.5 * r).below


def test_cell_volume_attribute_populated():
    """After cell.calculate_volume(), cell.volume should be set."""
    cell = yamc.Cell(region=_capped_sphere(3.0))
    assert cell.volume is None
    result = cell.calculate_volume(samples=500_000, seed=42)
    assert cell.volume is not None
    assert cell.volume == result.volume


def test_geometry_populates_all_cells():
    """After geometry.calculate_volume(), all cell volumes should be set."""
    s1 = yamc.Sphere(x0=0, y0=0, z0=0, radius=3.0)
    s2 = yamc.Sphere(x0=10, y0=0, z0=0, radius=2.0)
    mat = yamc.Material(composition={"H": 1.0}, density=1.0, density_units="g/cc", name="Test")
    cell1 = yamc.Cell(region=s1.below, material=mat)
    cell2 = yamc.Cell(region=s2.below, material=mat)
    geometry = yamc.Geometry([cell1, cell2])
    volumes = geometry.calculate_volume(samples_per_cell=1_000_000, seed=42)

    assert cell1.id in volumes
    assert cell2.id in volumes
    # Check volumes are reasonable
    analytical_1 = 4.0 / 3.0 * math.pi * 3.0**3
    analytical_2 = 4.0 / 3.0 * math.pi * 2.0**3
    assert abs(volumes[cell1.id].volume - analytical_1) / analytical_1 < 0.02
    assert abs(volumes[cell2.id].volume - analytical_2) / analytical_2 < 0.05  # smaller sphere, more variance
    # Check cells in geometry have volumes set
    for c in geometry.cells:
        assert c.volume is not None


def test_region_volume():
    """Region.calculate_volume samples a region with no proven closed form."""
    result = _capped_sphere(4.0).calculate_volume(samples=500_000, seed=42)
    # The sphere minus its cap of height r/2: pi h^2 (3r - h) / 3.
    r, h = 4.0, 2.0
    expected = 4.0 / 3.0 * math.pi * r**3 - math.pi * h**2 * (3 * r - h) / 3
    assert abs(result.volume - expected) / expected < 0.02
    assert result.standard_deviation > 0
    assert result.num_hits > 0
    assert result.stop_reason == "samples"


def test_custom_bounding_box():
    """Explicit bounding box works for regions with infinite extents."""
    # Half-space: everything below z=5. Infinite region.
    zp = yamc.Plane(axis="z", offset=5.0)
    region = zp.below  # below z=5

    # Providing a finite bounding box should work
    bbox = yamc.BoundingBox([-1, -1, 0], [1, 1, 5])
    result = region.calculate_volume(samples=100_000, bounding_box=bbox, seed=42)
    # The entire bbox is inside the region (z ranges 0..5, all < 5)
    bbox_vol = 2.0 * 2.0 * 5.0  # 20 cm^3
    assert abs(result.volume - bbox_vol) / bbox_vol < 0.01


def test_concentric_shells():
    """Inner sphere + shell volumes should sum to outer sphere volume."""
    r_inner = 3.0
    r_outer = 5.0
    s_inner = yamc.Sphere(x0=0, y0=0, z0=0, radius=r_inner)
    s_outer = yamc.Sphere(x0=0, y0=0, z0=0, radius=r_outer)

    mat = yamc.Material(composition={"H": 1.0}, density=1.0, density_units="g/cc", name="Test")

    inner_cell = yamc.Cell(region=s_inner.below, material=mat)
    shell_cell = yamc.Cell(region=s_inner.above & s_outer.below, material=mat)
    geometry = yamc.Geometry([inner_cell, shell_cell])
    volumes = geometry.calculate_volume(samples_per_cell=1_000_000, seed=42)

    total = volumes[inner_cell.id].volume + volumes[shell_cell.id].volume
    analytical_outer = 4.0 / 3.0 * math.pi * r_outer**3
    assert abs(total - analytical_outer) / analytical_outer < 0.02

    analytical_inner = 4.0 / 3.0 * math.pi * r_inner**3
    assert abs(volumes[inner_cell.id].volume - analytical_inner) / analytical_inner < 0.03


def test_seed_reproducibility():
    """Same seed should produce same results."""
    cell = yamc.Cell(region=_capped_sphere(5.0))
    r1 = cell.calculate_volume(samples=100_000, seed=123)
    r2 = cell.calculate_volume(samples=100_000, seed=123)
    assert r1.volume == r2.volume
    assert r1.num_hits == r2.num_hits


def test_geometry_propagates_material_volume():
    """geometry.calculate_volume() should set material.volume inside cells."""
    r = 5.0
    s = yamc.Sphere(x0=0, y0=0, z0=0, radius=r)
    mat = yamc.Material(
        composition={"Fe": 1.0},
        density=7.87, density_units="g/cc",
        name="Iron",
        transmutable=True,
    )

    cell = yamc.Cell(region=s.below, material=mat)
    geometry = yamc.Geometry([cell])
    geometry.calculate_volume(samples_per_cell=1_000_000, seed=42)

    # The material inside the geometry cell should now have volume set
    cell_from_geom = geometry.cells[0]
    assert cell_from_geom.material is not None
    assert cell_from_geom.material.volume is not None
    analytical = 4.0 / 3.0 * math.pi * r**3
    assert abs(cell_from_geom.material.volume - analytical) / analytical < 0.02


def test_shared_transmutable_material_gets_the_total_volume():
    """A transmutable material in two cells gets the volume of both."""
    s1 = yamc.Sphere(x0=0, y0=0, z0=0, radius=3.0)
    s2 = yamc.Sphere(x0=10, y0=0, z0=0, radius=2.0)
    mat = yamc.Material(
        composition={"Fe": 1.0},
        density=7.87, density_units="g/cc",
        name="Iron",
        transmutable=True,
    )

    cell1 = yamc.Cell(region=s1.below, material=mat)
    cell2 = yamc.Cell(region=s2.below, material=mat)
    geometry = yamc.Geometry([cell1, cell2])
    geometry.calculate_volume(samples_per_cell=1_000_000, seed=42)

    analytical = 4.0 / 3.0 * math.pi * (3.0**3 + 2.0**3)
    for cell in geometry.cells:
        assert abs(cell.material.volume - analytical) / analytical < 0.03


def test_exact_volumes():
    """Regions with a proven closed form get their exact volume, unsampled."""
    sphere = yamc.Sphere(radius=5.0)
    result = sphere.below.calculate_volume()
    assert result.volume == pytest.approx(4.0 / 3.0 * math.pi * 125.0, rel=1e-12)
    assert (result.standard_deviation, result.num_hits, result.stop_reason) == (0.0, 0, "analytical")
    # A pipe: between two coaxial cylinders, closed by planes across the axis.
    outer = yamc.Cylinder(axis="z", radius=3.0)
    inner = yamc.Cylinder(axis="z", radius=2.0)
    bottom = yamc.Plane(axis="z", offset=-1.0)
    top = yamc.Plane(axis="z", offset=4.0)
    pipe = outer.below & inner.above & bottom.above & top.below
    assert pipe.calculate_volume().volume == pytest.approx(math.pi * 5.0 * 5.0, rel=1e-12)
    # A torus shell.
    t_out = yamc.Torus(axis="z", r_major=10.0, r_minor=3.0)
    t_in = yamc.Torus(axis="z", r_major=10.0, r_minor=2.0)
    shell = (t_out.below & t_in.above).calculate_volume()
    assert shell.volume == pytest.approx(2 * math.pi**2 * 10.0 * (9.0 - 4.0), rel=1e-12)


def test_cell_takes_its_exact_volume():
    """A cell built from a provable region knows its volume; a given volume wins."""
    sphere = yamc.Sphere(radius=2.0)
    assert yamc.Cell(region=sphere.below).volume == pytest.approx(4.0 / 3.0 * math.pi * 8.0)
    assert yamc.Cell(region=sphere.below, volume=1.0).volume == 1.0
    assert yamc.Cell(region=_capped_sphere(2.0)).volume is None


def test_geometry_gives_a_material_the_exact_volume_of_its_cells():
    """A transmutable material in exactly-known cells gets their total volume
    from the geometry, with no calculate_volume call."""
    inner = yamc.Sphere(radius=3.0)
    outer = yamc.Sphere(radius=5.0, boundary="vacuum")
    iron = yamc.Material(composition={"Fe": 1.0}, density=7.87, transmutable=True)
    geometry = yamc.Geometry([yamc.Cell(region=inner.below), yamc.Cell(region=inner.above & outer.below, material=iron)])
    assert geometry.cells[1].material.volume == pytest.approx(4.0 / 3.0 * math.pi * (125.0 - 27.0))
    # The caller's material is not changed.
    assert iron.volume is None


def test_geometry_samples_only_what_is_not_exact():
    """Exact cells keep their exact volume; only the others are sampled."""
    s = yamc.Sphere(radius=3.0)
    far = yamc.Sphere(x0=10.0, radius=3.0)
    exact_cell = yamc.Cell(region=s.below)
    capped_cell = yamc.Cell(region=far.below & yamc.Plane(axis="x", offset=11.5).below)
    volumes = yamc.Geometry([exact_cell, capped_cell]).calculate_volume(samples_per_cell=1_000_000, seed=3)
    assert volumes[exact_cell.id].stop_reason == "analytical"
    assert volumes[exact_cell.id].volume == pytest.approx(36.0 * math.pi, rel=1e-12)
    assert volumes[capped_cell.id].stop_reason == "samples"
    r, h = 3.0, 1.5
    expected = 36.0 * math.pi - math.pi * h**2 * (3 * r - h) / 3
    assert abs(volumes[capped_cell.id].volume - expected) / expected < 0.03


def test_stop_reasons_and_sample_counts():
    region = _capped_sphere(3.0)
    by_count = region.calculate_volume(samples=50_000, seed=1)
    assert (by_count.samples, by_count.stop_reason) == (50_000, "samples")
    by_default = region.calculate_volume(seed=1)
    assert (by_default.samples, by_default.stop_reason) == (100_000, "samples")
    precise = region.calculate_volume(relative_error=0.003, seed=1)
    assert precise.stop_reason == "relative_error"
    assert precise.standard_deviation / precise.volume <= 0.003
    assert region.calculate_volume(relative_error=0.003, seed=1).samples == precise.samples
    timed = region.calculate_volume(max_runtime=0.05, seed=1)
    assert timed.stop_reason == "max_runtime" and timed.samples > 0
    # the first condition met wins
    assert region.calculate_volume(samples=1000, relative_error=1e-6, seed=1).stop_reason == "samples"


def test_a_region_never_hit_reports_an_upper_bound():
    # a sphere sampled in a box that does not hold it
    away = yamc.BoundingBox([20.0] * 3, [21.0] * 3)
    r = _capped_sphere(3.0).calculate_volume(samples=30_000, bounding_box=away)
    assert (r.volume, r.num_hits, r.stop_reason) == (0.0, 0, "no_hits")
    assert r.standard_deviation == pytest.approx(3.0 / 30_000)
    alone = _capped_sphere(3.0).calculate_volume(relative_error=0.01, bounding_box=away)
    assert alone.stop_reason == "no_hits" and alone.samples >= 100_000


def test_a_small_cell_reaches_a_precision_target_in_its_own_box():
    """A small cell far from a large one is sampled in its own box, so it
    reaches the target, and its volume does not change when the other cell
    does."""
    big = yamc.Cell(region=_capped_sphere(50.0))
    small = yamc.Cell(region=yamc.Sphere(x0=60, y0=0, z0=0, radius=1.0).below & yamc.Plane(axis="x", offset=60.5).below)
    volumes = yamc.Geometry([big, small]).calculate_volume(relative_error=0.01, seed=5)
    assert all(v.stop_reason == "relative_error" for v in volumes.values())
    r = volumes[small.id]
    exact = 4.0 / 3.0 * math.pi - math.pi * 0.5**2 * (3 - 0.5) / 3
    assert r.volume == pytest.approx(exact, abs=4 * r.standard_deviation)
    other = yamc.Cell(region=_capped_sphere(40.0))
    again = yamc.Geometry([other, small]).calculate_volume(relative_error=0.01, seed=5)[small.id]
    assert (again.num_hits, again.samples) == (r.num_hits, r.samples)


@pytest.mark.parametrize("kwargs", [{"samples": 0}, {"relative_error": 0.0}, {"relative_error": -1.0}])
def test_bad_stop_conditions_are_refused(kwargs):
    with pytest.raises(ValueError):
        _capped_sphere(3.0).calculate_volume(**kwargs)
