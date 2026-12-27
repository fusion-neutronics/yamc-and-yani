"""Input that would give a wrong or confusing answer is refused."""

import pytest
import yamc

NAN = float("nan")


@pytest.mark.parametrize("radius", [0, -1, NAN, float("inf")])
def test_a_radius_must_be_positive(radius):
    for build in (
        lambda: yamc.Sphere(radius=radius),
        lambda: yamc.Cylinder(axis="z", radius=radius),
        lambda: yamc.Torus(axis="z", r_major=radius, r_minor=1),
        lambda: yamc.Torus(axis="z", r_major=5, r_minor=radius),
    ):
        with pytest.raises(ValueError, match="must be positive and finite"):
            build()


def test_radii_are_required_and_quadrics_must_vary():
    with pytest.raises(TypeError, match="radius"):
        yamc.Sphere()
    with pytest.raises(TypeError, match="radius"):
        yamc.Cylinder(axis="z")
    with pytest.raises(TypeError, match="r_major"):
        yamc.Torus(axis="z")
    with pytest.raises(ValueError, match="non-zero"):
        yamc.Quadric(k=1.0)
    with pytest.raises(ValueError, match="x0 must be finite"):
        yamc.Sphere(x0=NAN, radius=1)


def test_a_surface_prints_its_dimensions():
    assert "Sphere(x0=1, radius=2)" in repr(yamc.Sphere(x0=1, radius=2))
    assert "Plane(axis=x, offset=3)" in repr(yamc.Plane("x", 3))
    assert "opening_angle=30)" in repr(yamc.Cone("z", opening_angle=30))
    assert "r_major=5, r_minor=1)" in repr(yamc.Torus(axis="z", r_major=5, r_minor=1))


@pytest.mark.parametrize("energy", [0.0, -5.0, NAN])
def test_a_birth_energy_must_be_positive(energy):
    with pytest.raises(ValueError):
        yamc.NeutronSource(energy=energy)
    with pytest.raises(ValueError):
        yamc.NeutronSource(energy=yamc.sources.Discrete([energy], [1.0]))
    with pytest.raises(ValueError):
        yamc.NeutronSource(energy=yamc.sources.Normal(energy, 1.0))


def test_only_a_histogram_may_start_at_zero():
    yamc.sources.Histogram([0.0, 1.0], [1.0])
    with pytest.raises(ValueError, match="negative"):
        yamc.sources.Histogram([-1.0, 1.0], [1.0])
    with pytest.raises(ValueError, match="negative"):
        yamc.NeutronSource(energy=yamc.sources.Uniform(-1.0, 1.0))


def _li6():
    material = yamc.Material(composition={"Li6": 1.0}, density=0.5)
    material.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    return material


def _ball(*cells, **source):
    return yamc.Model(
        yamc.Geometry(list(cells)), source=yamc.NeutronSource(**source), verbose=[]
    )


def test_a_source_above_the_cross_sections_is_refused():
    ball = yamc.Sphere(radius=5, boundary="vacuum")
    cell = yamc.Cell(region=ball.below, material=_li6())
    with pytest.raises(ValueError, match="cross sections of Li6 stop at"):
        _ball(cell, energy=1e12).simulate_transport(total_particles=10)


def test_overlapping_cells_are_refused_before_transport():
    ball, core = yamc.Sphere(radius=10, boundary="vacuum"), yamc.Sphere(radius=5)
    inner = yamc.Cell(region=core.below, name="core", id=1)
    model = _ball(inner, yamc.Cell(region=ball.below, id=2))
    with pytest.raises(ValueError, match=r'cell 1 \("core"\) and cell 2 overlap'):
        model.simulate_transport(total_particles=10)
    apart = yamc.Cell(region=ball.below & core.above, id=2)
    _ball(inner, apart).simulate_transport(total_particles=10)


@pytest.mark.parametrize("name", ["neutron_cross_sections_data", "transmutation_reaction"])
def test_a_misspelt_setting_is_refused(name):
    with pytest.raises(AttributeError, match="has no setting"):
        setattr(yamc, name, "endf-b8.1")


def test_nuclear_data_sets_every_source_and_refuses_a_bad_library():
    names = yamc._DATA_SETTINGS
    saved = {name: getattr(yamc, name) for name in names}
    try:
        yamc.nuclear_data = "endf-b8.1"
        assert {getattr(yamc, name) for name in names} == {"endf-b8.1"}
        yamc.transmutation_decay_data = "jeff-4.0"
        assert yamc.nuclear_data is None
        for name in names:
            with pytest.raises(ValueError, match="bogus"):
                setattr(yamc, name, "bogus")
    finally:
        for name, value in saved.items():
            setattr(yamc, name, value)


def test_a_material_prints_its_largest_fractions_first():
    material = yamc.Material(
        composition={"H1": 1e-20, "Fe56": 1.0}, density=7.8, name="steel"
    )
    text = str(material)
    assert "Name: steel" in text
    assert text.index("Fe56") < text.index("H1")
    assert "0.0000000" not in text


def test_a_tally_of_several_scores_has_no_total():
    ball = yamc.Sphere(radius=5, boundary="vacuum")
    cell = yamc.Cell(region=ball.below, material=_li6())
    tally = yamc.Tally(scores=["flux", "absorption"])
    model = yamc.Model(
        yamc.Geometry([cell]), source=yamc.NeutronSource(), tallies=[tally], verbose=[]
    )
    result = model.simulate_transport(total_particles=50)[tally]
    with pytest.raises(ValueError, match="several scores"):
        result.aggregate_mean
    assert "mean flux" in repr(result)


def test_a_particle_count_is_a_whole_number_however_written():
    ball = yamc.Sphere(radius=5, boundary="vacuum")
    model = yamc.Model(
        yamc.Geometry([yamc.Cell(region=ball.below)]),
        source=yamc.NeutronSource(direction=(0, 0, 2)),
    )
    assert model.simulate_transport(total_particles=1e2) is not None
    for count in (-1, 0, 1.5):
        with pytest.raises(ValueError, match="total_particles must be a whole number of at least 1"):
            model.simulate_transport(total_particles=count)
    with pytest.raises(TypeError, match="total_particles must be a whole number"):
        model.simulate_transport(total_particles=True)


def test_small_mistakes_are_named():
    ball = yamc.Sphere(radius=5, boundary="vacuum")
    with pytest.raises(TypeError, match="surface.below"):
        yamc.Cell(region=ball)
    with pytest.raises(ValueError, match="at least one cell"):
        yamc.Geometry([])
    with pytest.raises(ValueError, match="scores is empty"):
        yamc.Tally(scores=[])
    with pytest.raises(ValueError, match="'flux' is given twice"):
        yamc.Tally(scores=["flux", "flux"])
    geometry = yamc.Geometry([yamc.Cell(region=ball.below)])
    for bad in ({"color_by": "bogus"}, {"outline": "bogus"}, {"resolution": 0}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            geometry.plot(**bad)


def test_a_material_name_and_volume_can_be_cleared():
    material = yamc.Material(composition={"Li6": 1.0}, density=0.5, volume=2.0, name="a")
    material.name = material.volume = None
    assert material.name is None and material.volume is None


def test_a_position_may_be_drawn_from_negative_values():
    """The distributions refuse a negative energy, not a negative position."""
    for z in (yamc.sources.Uniform(-5, 5), yamc.sources.Normal(0, 1), yamc.sources.Discrete([-1.0], [1.0])):
        yamc.sources.CylindricalRing(radius=1.0, z=z)


def test_a_tally_refuses_a_bin_that_could_never_score():
    ball = yamc.Sphere(radius=5, boundary="vacuum")
    cell = yamc.Cell(region=ball.below, id=3)
    with pytest.raises(ValueError, match="cell 3 is given twice"):
        yamc.Tally(scores=["flux"], cells=[cell, cell])
    with pytest.raises(ValueError, match="is given twice"):
        yamc.Tally(scores=["current-net"], surfaces=[ball, ball])
    with pytest.raises(ValueError, match="Mn56 is given twice"):
        yamc.Tally(scores=["flux"], parent_nuclides=["Mn56", "Mn56"])


def test_a_tally_refuses_a_nan_and_units_that_are_not_text():
    with pytest.raises(ValueError, match="strictly ascending"):
        yamc.Tally(scores=["flux"], energy_bins=[1.0, NAN, 3.0])
    with pytest.raises(ValueError, match="finite"):
        yamc.Tally(
            scores=["flux"], energy_function=([1.0, 2.0], [1.0, NAN]), interpolation="linear"
        )
    with pytest.raises(TypeError, match="must be strings"):
        yamc.Tally(scores=["flux"], energy_function=([1.0, 2.0], [1.0, 2.0], 5, "linear"))


def test_a_refused_cell_leaves_the_tally_as_it_was():
    cell = yamc.Cell(region=yamc.Sphere(radius=5).below, id=3)
    tally = yamc.Tally(scores=["flux"], cells=cell)
    with pytest.raises(TypeError, match="cells must be"):
        tally.cells = "steel"
    assert tally.cells == [3]


def test_a_reaction_product_refuses_an_unknown_particle():
    with pytest.raises(ValueError, match="'neutron' or 'photon'"):
        yamc.ReactionProduct("electron", "prompt", 0.0)
