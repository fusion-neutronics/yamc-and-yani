"""Cone surfaces: the XCone/YCone/ZCone plus the arbitrary-axis Cone, with
both nappes or one, and the ConicalFrustum body built from them.

The general quadric is the oracle: a finite cone-capped cell
bounded by a ZCone written both ways must transport bit-identically.
"""
import math

import pytest

import yamc


def _build(cone_surface):
    material = yamc.Material(composition={"Li6": 1.0}, density=0.46,
                             temperature=294)
    material.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    # Finite region: inside the lower cone sheet, between two z-planes.
    z_lo = yamc.Plane(axis="z", offset=-10.0, boundary="vacuum")
    z_hi = yamc.Plane(axis="z", offset=-1.0, boundary="vacuum")
    cell = yamc.Cell(name="cone_frustum",
                     region=cone_surface.below & z_lo.above & z_hi.below,
                     material=material, id=1)
    source = yamc.NeutronSource(position=[0.0, 0.0, -5.0],
                                energy=yamc.sources.Discrete([14.06e6], [1.0]))
    tally = yamc.Tally(scores=["flux"], name="flux", cells=cell,
                       particle="neutron")
    return yamc.Model(geometry=yamc.Geometry(cells=[cell]),
                      tallies=[tally], source=source,
                      verbose=[])


def test_zcone_as_quadric_is_bit_identical():
    r2 = 0.25
    cone = yamc.Cone(axis="z", x0=0.0, y0=0.0, z0=0.0,
                     opening_angle=math.degrees(math.atan(r2**0.5)),
                     boundary="vacuum")
    assert "Cone" in repr(cone)
    # (x)^2 + (y)^2 - r2 z^2 = 0 as a quadric.
    quadric = yamc.Quadric(a=1.0, b=1.0, c=-r2, boundary="vacuum")

    res_c = _build(cone).simulate_transport(total_particles=20_000, seed=42, threads=1)
    res_q = _build(quadric).simulate_transport(total_particles=20_000, seed=42, threads=1)
    c, q = res_c["flux"].mean[0], res_q["flux"].mean[0]
    assert c > 0.0
    # The two solvers are different algebraic arrangements of the same
    # quadratic, so boundary distances can differ in the last ULP;
    # identical histories agree to ~1e-15, statistics differ at ~1e-2.
    assert abs(c - q) < 1e-12 * c, f"cone {c!r} vs quadric {q!r}"


def test_axis_cones_construct():
    for axis in ("x", "y", "z"):
        s = yamc.Cone(axis=axis, x0=1.0, y0=2.0, z0=3.0,
                      opening_angle=math.degrees(math.atan(0.5**0.5)))
        assert "Cone" in repr(s)
    s = yamc.Cone(axis=(0.0, 1.0, 0.0), x0=1.0, y0=2.0, z0=3.0,
                  opening_angle=math.degrees(math.atan(0.5**0.5)))
    assert "Cone" in repr(s)
    # A non-unit axis is normalized by the constructor (no longer an error).
    s = yamc.Cone(axis=(0.0, 2.0, 0.0), x0=0.0, y0=0.0, z0=0.0,
                  opening_angle=math.degrees(math.atan(0.5**0.5)))
    assert "Cone" in repr(s)


def test_one_sheet_cone_keeps_one_nappe():
    up = yamc.Cone(axis="z", z0=1.0, opening_angle=30.0, sheet="+")
    down = yamc.Cone(axis="z", z0=1.0, opening_angle=30.0, sheet="-")
    both = yamc.Cone(axis="z", z0=1.0, opening_angle=30.0)
    assert "sheet='+'" in repr(up) and "sheet='-'" in repr(down)
    assert "sheet" not in repr(both)
    above, below = (0.0, 0.0, 4.0), (0.0, 0.0, -2.0)
    assert both.evaluate(above) < 0 and both.evaluate(below) < 0
    assert up.evaluate(above) < 0 < up.evaluate(below)
    assert down.evaluate(below) < 0 < down.evaluate(above)
    # On its own nappe a one-sheet cone is the double cone.
    assert up.evaluate((0.5, 0.2, 3.0)) == both.evaluate((0.5, 0.2, 3.0))
    # A ray across the axis below the apex crosses only the lower nappe.
    assert up.distance_to_surface((-5.0, 0.0, -2.0), (1.0, 0.0, 0.0)) is None
    d = down.distance_to_surface((-5.0, 0.0, -2.0), (1.0, 0.0, 0.0))
    assert d == pytest.approx(5.0 - 3.0 * math.tan(math.radians(30.0)))


def test_one_sheet_cone_sheet_follows_the_axis_direction():
    # sheet='+' is the nappe the axis points to, so a reversed axis keeps
    # the other one.
    up = yamc.Cone(axis=(0.0, 0.0, 1.0), opening_angle=30.0, sheet="+")
    flipped = yamc.Cone(axis=(0.0, 0.0, -1.0), opening_angle=30.0, sheet="+")
    assert up.evaluate((0.0, 0.0, 2.0)) < 0 < flipped.evaluate((0.0, 0.0, 2.0))
    assert flipped.evaluate((0.0, 0.0, -2.0)) < 0 < up.evaluate((0.0, 0.0, -2.0))


@pytest.mark.parametrize("sheet", ["both", "+1", 1, "up"])
def test_cone_refuses_an_unknown_sheet(sheet):
    with pytest.raises((ValueError, TypeError)):
        yamc.Cone(axis="z", sheet=sheet)


@pytest.mark.parametrize("angle", [0.0, 90.0, -10.0, 120.0])
def test_cone_refuses_an_opening_angle_outside_0_to_90(angle):
    with pytest.raises(ValueError, match="opening_angle"):
        yamc.Cone(axis="z", opening_angle=angle)


def test_conical_frustum_surfaces_and_repr():
    f = yamc.ConicalFrustum(base=(1.0, 2.0, 3.0), axis="z", height=10.0,
                            r1=5.0, r2=2.0, boundary="vacuum")
    assert "sheet='-'" in repr(f.side)
    assert "Plane(axis=z)" in repr(f.base_plane)
    assert f.base_plane.z0 == 3.0 and f.top_plane.z0 == 13.0
    for s in (f.side, f.base_plane, f.top_plane):
        assert s.boundary == "vacuum"
        assert s.surface_id is not None
    assert len({f.side.surface_id, f.base_plane.surface_id,
                f.top_plane.surface_id}) == 3
    assert repr(f) == ("ConicalFrustum(base=(1, 2, 3), axis='z', height=10, "
                       "r1=5, r2=2)")
    widening = yamc.ConicalFrustum(base=(0, 0, 0), axis="z", height=4.0,
                                   r1=1.0, r2=3.0)
    assert "sheet='+'" in repr(widening.side)
    cylinder = yamc.ConicalFrustum(base=(0, 0, 0), axis="x", height=4.0,
                                   r1=2.0, r2=2.0)
    assert "Cylinder(axis=x)" in repr(cylinder.side)


def test_conical_frustum_regions():
    f = yamc.ConicalFrustum(base=(0.0, 0.0, 1.0), axis="z", height=10.0,
                            r1=5.0, r2=2.0)
    inside, outside = f.below, f.above
    # Radius 3.5 halfway up.
    for p, is_inside in [
        ((3.4, 0.0, 6.0), True),
        ((0.0, 3.6, 6.0), False),
        ((0.0, 0.0, 0.9), False),
        ((0.0, 0.0, 11.1), False),
        ((4.9, 0.0, 1.1), True),
        ((1.9, 0.0, 10.9), True),
        # Inside the double cone's other nappe, beyond the apex at z = 17.7.
        ((0.0, 0.0, 30.0), False),
    ]:
        assert inside.contains(p) is is_inside, p
        assert outside.contains(p) is not is_inside, p


def test_conical_frustum_refuses_bad_shapes():
    for kwargs, match in [
        (dict(height=0.0, r1=1.0, r2=2.0), "height"),
        (dict(height=-1.0, r1=1.0, r2=2.0), "height"),
        (dict(height=1.0, r1=-1.0, r2=2.0), "radii"),
        (dict(height=1.0, r1=0.0, r2=0.0), "radii"),
    ]:
        with pytest.raises(ValueError, match=match):
            yamc.ConicalFrustum(base=(0, 0, 0), axis="z", **kwargs)
    with pytest.raises(ValueError):
        yamc.ConicalFrustum(base=(0, 0, 0), axis=(0, 0, 0), height=1.0,
                            r1=1.0, r2=2.0)


def test_conical_frustum_volume():
    # An oblique frustum and its complement inside a sphere: the frustum
    # has its analytic volume, and the two cells fill the sphere.
    h, r1, r2 = 6.0, 3.0, 1.0
    f = yamc.ConicalFrustum(base=(0.5, -0.5, -2.0), axis=(1.0, 2.0, 2.0),
                            height=h, r1=r1, r2=r2)
    radius = 12.0
    ball = yamc.Sphere(radius=radius, boundary="vacuum")
    material = yamc.Material(composition={"Li6": 1.0}, density=0.46,
                             temperature=294)
    # The sphere bounds both cells: an oblique frustum's own region has no
    # finite box to sample in.
    body = yamc.Cell(region=f.below & ball.below, material=material, id=1)
    rest = yamc.Cell(region=f.above & ball.below, material=material, id=2)
    geometry = yamc.Geometry(cells=[body, rest])
    samples = 2_000_000
    volumes = geometry.calculate_volume(samples=samples, seed=3)
    exact = math.pi * h * (r1 * r1 + r1 * r2 + r2 * r2) / 3.0
    got = volumes[1]
    assert abs(got.volume - exact) < 4.0 * got.std_dev, (got.volume, exact)
    # Together the cells are the sphere, to the sampling error of the
    # fraction of the sphere's box it fills.
    box = (2.0 * radius) ** 3
    total = volumes[1].volume + volumes[2].volume
    p = total / box
    sd = box * math.sqrt(p * (1.0 - p) / samples)
    sphere = 4.0 / 3.0 * math.pi * radius**3
    assert abs(total - sphere) < 4.0 * sd, (total, sphere)


def test_conical_frustum_transports_as_its_quadric_and_planes():
    # A frustum of radius 2 at z = 0 and 1 at z = 1 is the cone
    # x^2 + y^2 = (z - 2)^2 between two planes. With the same histories the
    # flux agrees to rounding, as for the cone and quadric above.
    frustum = yamc.ConicalFrustum(base=(0.0, 0.0, 0.0), axis="z", height=1.0,
                                  r1=2.0, r2=1.0, boundary="vacuum")
    quadric = yamc.Quadric(a=1.0, b=1.0, c=-1.0, j=4.0, k=-4.0,
                           boundary="vacuum")
    z_lo = yamc.Plane(axis="z", offset=0.0, boundary="vacuum")
    z_hi = yamc.Plane(axis="z", offset=1.0, boundary="vacuum")

    def run(region):
        material = yamc.Material(composition={"Li6": 1.0}, density=0.46,
                                 temperature=294)
        material.read_nuclear_data({"Li6": "tests/Li6.arrow"})
        cell = yamc.Cell(name="frustum", region=region, material=material,
                         id=1)
        source = yamc.NeutronSource(
            position=[0.3, -0.2, 0.5],
            energy=yamc.sources.Discrete([14.06e6], [1.0]))
        tally = yamc.Tally(scores=["flux"], name="flux", cells=cell,
                           particle="neutron")
        model = yamc.Model(geometry=yamc.Geometry(cells=[cell]),
                           tallies=[tally], source=source, verbose=[])
        res = model.simulate_transport(total_particles=20_000, seed=7,
                                       threads=1)
        return res["flux"].mean[0]

    f = run(frustum.below)
    q = run(quadric.below & z_lo.above & z_hi.below)
    assert f > 0.0
    assert abs(f - q) < 1e-12 * f, f"frustum {f!r} vs quadric {q!r}"
