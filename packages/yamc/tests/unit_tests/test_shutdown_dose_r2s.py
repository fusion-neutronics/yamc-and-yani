"""simulate_decay_photons(method="r2s"): cell-based rigorous two-step.

Iron (the cell or body "rod") is irradiated by 14 MeV neutrons from the origin, and the
dose is a photon flux in a box above it. Fe56(n,p)Mn56 dominates, which N1S
also captures, so where the decay photons are born uniformly through the cell
(a thin shell around the source) the two methods must agree.
"""
import os

import numpy as np
import pytest
import yamc

CHAIN = "tests/transmutation-endf-b8.1-sfr.arrow"
PARTICLES = 4000


@pytest.fixture(autouse=True)
def _chain():
    yamc.transmutation_decay_data = CHAIN
    yamc.transmutation_reactions = CHAIN
    yamc.transmutation_fission_yields = CHAIN


def _iron(nuclide="Fe56", fraction_type="atom"):
    mat = yamc.Material(composition={nuclide: 1.0}, density=7.874, temperature=294,
                        fraction_type=fraction_type)
    mat.read_nuclear_data({nuclide: f"tests/{nuclide}.arrow"},
                          photon_data={"Fe": "tests/Fe.arrow"})
    return mat


def _source():
    return yamc.NeutronSource(position=(0, 0, 0), energy=yamc.sources.Discrete([14.06e6], [1.0]))


def _model():
    """A void hall holding the body "rod": an iron ball of radius 2 at the origin."""
    world = yamc.Sphere(radius=400.0, boundary="vacuum")
    ball = yamc.Cell(name="rod", region=yamc.Sphere(radius=2.0).below, material=_iron())
    hall = yamc.Cell(name="space", region=world.below,
                     bodies=[yamc.Body(name="rod", cells=[ball])])
    return yamc.Model(geometry=yamc.Geometry([hall]), source=_source(), verbose=[])


MESH = yamc.RegularRectangularMesh(lower_left=[-10, -10, 10], upper_right=[10, 10, 30],
                                   shape=[1, 1, 1])


def _dose(model, steps, method="r2s"):
    tally = yamc.Tally(scores=["flux"], name="dose", mesh=MESH, particle="photon")
    return yamc.simulate_decay_photons(
        model, yamc.PulseSchedule(steps), tallies=[tally], total_particles=PARTICLES, seed=3,
        method=method,
    )["dose"]


def _total(dose):
    return np.array(dose.mean).sum(axis=1)


def _shell(fraction_type="atom"):
    """A 1 cm iron shell at radius 10 around the source: uniformly irradiated."""
    world = yamc.Sphere(radius=400.0, boundary="vacuum")
    a, b = yamc.Sphere(radius=10.0), yamc.Sphere(radius=11.0)
    cells = [yamc.Cell(name="in", region=a.below),
             yamc.Cell(name="rod", region=a.above & b.below, material=_iron(fraction_type=fraction_type)),
             yamc.Cell(name="out", region=b.above & world.below)]
    return yamc.Model(geometry=yamc.Geometry(cells), source=_source(), verbose=[])


def test_r2s_agrees_with_n1s_on_single_step_activation():
    steps = [
        yamc.Pulse(rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h")),
        yamc.Cooldown(duration=(1, "d")),
    ]
    shell = _shell()
    r2s, n1s = _dose(shell, steps), _dose(shell, steps, method="n1s")
    a, b = _total(r2s), _total(n1s)
    sigma = np.hypot(np.array(r2s.standard_deviation).sum(axis=1), np.array(n1s.standard_deviation).sum(axis=1))
    assert r2s.times == n1s.times == [3600.0, 7200.0, 7200.0 + 86400.0]
    assert np.all(a > 0) and a[0] > a[1] > a[2]
    assert np.all(np.abs(a - b) < 5 * sigma), (a, b, sigma)
    assert max(r2s.by_nuclide, key=lambda n: np.sum(r2s.by_nuclide[n][1])) == "Mn56"
    # The breakdown sums to the total.
    by_nuc = sum(np.array(v).sum(axis=1) for v in r2s.by_nuclide.values())
    assert np.allclose(by_nuc, a)


def _far_ball():
    """An iron ball of radius 2 at the origin, 20 cm from an isotropic 14 MeV source: few
    neutrons reach it, so its activation is noisy, while its decay photons scored in a
    box around it are not."""
    world = yamc.Sphere(radius=400.0, boundary="vacuum")
    ball = yamc.Sphere(radius=2.0)
    cells = [yamc.Cell(name="rod", region=ball.below, material=_iron()),
             yamc.Cell(name="space", region=ball.above & world.below)]
    source = yamc.NeutronSource(position=(20, 0, 0),
                                energy=yamc.sources.Discrete([14.06e6], [1.0]))
    return yamc.Model(geometry=yamc.Geometry(cells), source=source, verbose=[])


def _leaves_out(dose):
    return [f for f in dose.diagnose() if f["code"] == "r2s_error_without_activation_noise"]


@pytest.mark.parametrize("on_mesh", [False, True])
def test_r2s_error_carries_the_activation_noise(on_mesh):
    """standard_deviation carries the noise of the neutron transport that made the
    activation, on whole cells and on a mesh. On a ball few neutrons reach it matches the
    dose's spread over twelve seeds (15%), where the photon transport's error alone read
    0.2%: activation_standard_deviation, its part from the activation, carries nearly all
    of it."""
    box = yamc.RegularRectangularMesh(lower_left=[-10] * 3, upper_right=[10] * 3, shape=[1, 1, 1])
    mesh = (yamc.RegularRectangularMesh(lower_left=[-2] * 3, upper_right=[2] * 3, shape=[2] * 3)
            if on_mesh else None)
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h")), yamc.Cooldown(duration=(1, "h"))]
    means, sds, activation = [], [], []
    for seed in range(1, 13):
        tally = yamc.Tally(scores=["flux"], name="dose", mesh=box, particle="photon")
        dose = yamc.simulate_decay_photons(
            _far_ball(), yamc.PulseSchedule(steps), tallies=[tally], total_particles=20_000,
            seed=seed, method="r2s", mesh=mesh)["dose"]
        means.append(np.array(dose.mean)[1, 0])
        sds.append(np.array(dose.standard_deviation)[1, 0])
        activation.append(np.array(dose.activation_standard_deviation)[1, 0])
        assert activation[-1] <= sds[-1]
        assert not _leaves_out(dose)
    spread = np.std(means, ddof=1)
    reported = np.sqrt(np.mean(np.square(sds)))
    assert spread / np.mean(means) > 0.05
    assert 0.6 < reported / spread < 1.6, (reported, spread)
    assert np.sqrt(np.mean(np.square(activation))) > 0.95 * reported
    assert dose.to("cm/s/cm3").activation_standard_deviation is not None


def test_photon_windows_made_for_a_unit_source_fit_the_decay_photons(capfd):
    """Each step's decay photons start at unit weight and its results are multiplied by
    the photons emitted per second, so photon windows made for a photon source of unit
    weight fit them. Carried at the step's rate, they met windows near one and split up to
    every history's budget."""
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h")), yamc.Cooldown(duration=(1, "h"))]
    shell = _shell()
    plain = _dose(shell, steps)
    # A stand-in decay source: unit-weight photons spread evenly through the shell.
    around = yamc.RegularRectangularMesh(lower_left=[-11, -11, -11], upper_right=[11, 11, 11],
                                         shape=[1, 1, 1])
    stand_in = yamc.Model(
        geometry=shell.geometry, verbose=[],
        source=yamc.PhotonSource(
            position=yamc.sources.MeshDistribution(around, cells=shell.geometry.cells[1]),
            energy=yamc.sources.Discrete([0.85e6], [1.0])),
        tallies=[yamc.Tally(scores=["flux"], name="dose", mesh=MESH, particle="photon")],
    )
    over = yamc.RegularRectangularMesh(lower_left=[-12, -12, -12], upper_right=[12, 12, 32],
                                       shape=[6, 6, 11])
    windows = stand_in.generate_weight_windows(
        yamc.WeightWindowGeneratorDeGVR(mesh=over, particle="photon", energy_bins=None),
        total_particles=20_000, seed=1)
    shell.variance_reduction = [windows]
    capfd.readouterr()
    windowed = _dose(shell, steps)
    assert "split budget" not in capfd.readouterr().err
    a, b = _total(plain), _total(windowed)
    sigma = np.hypot(np.array(plain.standard_deviation).sum(axis=1), np.array(windowed.standard_deviation).sum(axis=1))
    assert np.all(a > 0) and np.all(np.abs(a - b) < 5 * sigma), (a, b, sigma)


def test_a_body_taken_out_emits_nothing_and_a_moved_one_emits_where_it_is():
    away = _total(_dose(_model(), [
        yamc.Pulse(rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h"), layout={"rod": None}),
        yamc.Cooldown(duration=(1, "s"), layout={"rod": (0, 0, 300)}),
    ]))
    assert away[0] > 0
    assert away[1] == 0.0
    # 300 cm away the box sees almost nothing of it.
    assert 0 < away[2] < 0.01 * away[0]


def test_bad_method_and_two_irradiations_are_refused():
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h"))]
    with pytest.raises(ValueError, match='method must be "n1s" or "r2s"'):
        _dose(_model(), steps, method="r3s")
    # R2S transports the neutrons once: every pulse irradiates the same
    # machine with the same source.
    with pytest.raises(ValueError, match="same configuration with the same source"):
        _dose(_model(), steps + [yamc.Pulse(rate=1e12, duration=(1, "h"),
                                            layout={"rod": (0, 0, 10)})])
    with pytest.raises(ValueError, match="same configuration with the same source"):
        _dose(_model(), steps + [yamc.Pulse(source=_source(), rate=1e12, duration=(1, "h"))])


@pytest.mark.parametrize("mesh", [None, "mesh"], ids=["cells", "mesh"])
def test_a_mass_fraction_material_activates_as_its_atom_fraction_twin(mesh):
    """Pure Fe56 by mass is the same material as by atom, so on one seed the
    doses match; R2S used to refuse a mass-fraction material after transport."""
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h")), yamc.Cooldown(duration=(1, "h"))]
    mesh = mesh and yamc.RegularRectangularMesh(lower_left=[-12, -12, -12],
                                                upper_right=[12, 12, 12], shape=[1, 1, 1])
    tally = yamc.Tally(scores=["flux"], name="dose", mesh=MESH, particle="photon")
    dose = [yamc.simulate_decay_photons(
        _shell(f), yamc.PulseSchedule(steps), tallies=[tally], total_particles=1000, seed=3,
        method="r2s", mesh=mesh)["dose"] for f in ("mass", "atom")]
    assert _total(dose[0]).sum() > 0
    np.testing.assert_allclose(_total(dose[0]), _total(dose[1]), rtol=1e-9)


# Cell-under-mesh R2S.

SHELL_MESH = yamc.RegularRectangularMesh(lower_left=[-12, -12, -12], upper_right=[12, 12, 12],
                                         shape=[3, 3, 3])
SHELL_CYL = yamc.RegularCylindricalMesh(r_bounds=(0, 12), z_bounds=(-12, 12), shape=(3, 4, 3))


def _mesh_and_cells(model, steps, mesh):
    """The dose by cell-under-mesh R2S on `mesh` and by whole-cell R2S."""
    tally = yamc.Tally(scores=["flux"], name="dose", mesh=MESH, particle="photon")
    by_mesh = yamc.simulate_decay_photons(
        model, yamc.PulseSchedule(steps), tallies=[tally], total_particles=PARTICLES, seed=3,
        method="r2s", mesh=mesh,
    )["dose"]
    return by_mesh, _dose(model, steps)


def _assert_agree(by_mesh, cells):
    a, b = _total(by_mesh), _total(cells)
    sigma = np.hypot(np.array(by_mesh.standard_deviation).sum(axis=1), np.array(cells.standard_deviation).sum(axis=1))
    # Both score their rates continuous-energy on the same neutron histories,
    # so what differs is where the photons are born: the noise.
    assert np.all(np.abs(a - b) < 5 * sigma), (a, b, sigma)


@pytest.mark.parametrize("mesh", [SHELL_MESH, SHELL_CYL], ids=["rectangular", "cylindrical"])
def test_mesh_r2s_agrees_with_cells_on_a_uniformly_irradiated_shell(mesh):
    steps = [
        yamc.Pulse(rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h")),
    ]
    by_mesh, cells = _mesh_and_cells(_shell(), steps, mesh)
    _assert_agree(by_mesh, cells)
    assert max(by_mesh.by_nuclide, key=lambda n: np.sum(by_mesh.by_nuclide[n][1])) == "Mn56"


def _two_irons():
    """Fe56 ball (radius 2) in an Fe54 skin (to radius 3), void beyond."""
    world = yamc.Sphere(radius=400.0, boundary="vacuum")
    a, b = yamc.Sphere(radius=2.0), yamc.Sphere(radius=3.0)
    cells = [yamc.Cell(name="rod", region=a.below, material=_iron("Fe56")),
             yamc.Cell(name="skin", region=a.above & b.below, material=_iron("Fe54")),
             yamc.Cell(name="space", region=b.above & world.below)]
    return yamc.Model(geometry=yamc.Geometry(cells), source=_source(), verbose=[])


@pytest.mark.parametrize("mesh", [
    yamc.RegularRectangularMesh(lower_left=[-4, -4, -4], upper_right=[4, 4, 4], shape=[1, 1, 1]),
    yamc.RegularCylindricalMesh(r_bounds=(0, 4), z_bounds=(-4, 4), shape=(1, 1, 1)),
], ids=["rectangular", "cylindrical"])
def test_one_element_holding_void_and_two_materials_activates_each_material(mesh):
    """One element over two materials and void: each material keeps its own
    inventory (Mn56 from the Fe56, Fe53 from the Fe54), as whole cells give."""
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h"))]
    by_mesh, cells = _mesh_and_cells(_two_irons(), steps, mesh)
    _assert_agree(by_mesh, cells)
    for dose in (by_mesh, cells):
        assert {"Mn56", "Fe53"} <= {n for n, v in dose.by_nuclide.items() if np.sum(v) > 0}


def _bar():
    """An iron bar along x from 0 to 40 cm, irradiated from its x=0 end."""
    world = yamc.Sphere(radius=400.0, boundary="vacuum")
    bar = (yamc.Plane("x", 0.0).above & yamc.Plane("x", 40.0).below
           & yamc.Cylinder("x", radius=2.0).below)
    cells = [yamc.Cell(name="rod", region=bar, material=_iron()),
             yamc.Cell(name="space", region=~bar & world.below)]
    src = yamc.NeutronSource(position=(-0.5, 0, 0), energy=yamc.sources.Discrete([14.06e6], [1.0]))
    return yamc.Model(geometry=yamc.Geometry(cells), source=src, verbose=[])


def test_mesh_r2s_puts_the_source_where_the_bar_is_activated():
    near = yamc.RegularRectangularMesh(lower_left=[-5, -5, 5], upper_right=[5, 5, 15],
                                       shape=[1, 1, 1])
    far = yamc.RegularRectangularMesh(lower_left=[35, -5, 5], upper_right=[45, 5, 15],
                                      shape=[1, 1, 1])
    tallies = [yamc.Tally(scores=["flux"], name=n, mesh=m, particle="photon")
               for n, m in (("near", near), ("far", far))]
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h"))]

    def run(**kw):
        return yamc.simulate_decay_photons(
            _bar(), yamc.PulseSchedule(steps), tallies=tallies, total_particles=PARTICLES, seed=3,
            method="r2s", **kw)

    mesh = run(mesh=yamc.RegularRectangularMesh(lower_left=[0, -2, -2], upper_right=[40, 2, 2],
                                                shape=[8, 1, 1]))
    cells = run()

    def ratio(d):
        return _total(d["near"])[0] / _total(d["far"])[0]

    # The whole bar emitting uniformly is symmetric end to end; the mesh
    # follows the activation down the bar.
    assert 0.7 < ratio(cells) < 1.4
    assert ratio(mesh) > 5 * ratio(cells)


def test_mesh_r2s_moves_voxel_parts_with_their_body():
    mesh = yamc.RegularRectangularMesh(lower_left=[-3, -3, -3], upper_right=[3, 3, 3],
                                       shape=[2, 2, 2])
    moved = _total(yamc.simulate_decay_photons(
        _model(),
        yamc.PulseSchedule([
            yamc.Pulse(rate=1e12, duration=(1, "h")),
            yamc.Cooldown(duration=(1, "s"), layout={"rod": (0, 0, -30)}),
            yamc.Cooldown(duration=(1, "s"), layout={"rod": None}),
        ]),
        tallies=[yamc.Tally(scores=["flux"], name="dose", mesh=MESH, particle="photon")],
        total_particles=PARTICLES, seed=3, method="r2s", mesh=mesh,
    )["dose"])
    # 30 cm further from the box, it sees a fraction of what it did.
    assert moved[0] > 0 and 0 < moved[1] < 0.3 * moved[0] and moved[2] == 0.0


def test_mesh_is_refused_for_n1s_and_away_from_the_activated_cells():
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h"))]
    tally = yamc.Tally(scores=["flux"], name="dose", mesh=MESH, particle="photon")

    def run(method, mesh):
        return yamc.simulate_decay_photons(
            _model(), yamc.PulseSchedule(steps), tallies=[tally], total_particles=200, method=method,
            mesh=mesh)

    with pytest.raises(ValueError, match="mesh is for method"):
        run("n1s", SHELL_MESH)
    with pytest.raises(ValueError, match="no material-filled cell under the mesh"):
        run("r2s", yamc.RegularRectangularMesh(lower_left=[100, 100, 100],
                                               upper_right=[101, 101, 101], shape=[1, 1, 1]))


def _tet_ball(tmp_path):
    """The iron ball of `_model`, as a tet mesh."""
    cq = pytest.importorskip("cadquery")
    from yamc.cad.mesher import _CadMesher

    assembly = cq.Assembly()
    assembly.add(cq.Workplane().sphere(2.0), name="rod")
    c2y = _CadMesher()
    c2y.add_cadquery_object(assembly, material_tags=["rod"])
    c2y.mesh(tet_volumes=["rod"], target_edge_length=1.0)
    path = os.path.join(tmp_path, "ball.arrow")
    c2y.to_arrow(path)
    return yamc.MeshGeometry.from_arrow(path, {"rod": _iron()}, graveyard_offset=40.0)


def test_tet_mesh_r2s_agrees_with_cells(tmp_path):
    """On the model's own tet mesh every tet is in one cell: each is a region."""
    geometry = _tet_ball(tmp_path)
    model = yamc.Model(geometry=geometry, source=_source(), verbose=[])
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h"))]
    by_mesh, cells = _mesh_and_cells(model, steps, geometry)
    _assert_agree(by_mesh, cells)


def test_tet_mesh_r2s_over_two_volumes_activates_each_material(tmp_path):
    """Two tet-meshed volumes of different irons, scored in one tally: each
    tet keeps its own volume's material (Mn56 from Fe56, Fe53 from Fe54)."""
    cq = pytest.importorskip("cadquery")
    from yamc.cad.mesher import _CadMesher

    ball = cq.Workplane().sphere(2.0)
    assembly = cq.Assembly()
    assembly.add(ball, name="rod")
    assembly.add(cq.Workplane().sphere(3.0).cut(ball), name="skin")
    c2y = _CadMesher()
    c2y.add_cadquery_object(assembly, material_tags=["rod", "skin"])
    c2y.mesh(tet_volumes=["rod", "skin"], target_edge_length=1.0)
    path = os.path.join(tmp_path, "two.arrow")
    c2y.to_arrow(path)
    geometry = yamc.MeshGeometry.from_arrow(
        path, {"rod": _iron("Fe56"), "skin": _iron("Fe54")}, graveyard_offset=40.0
    )
    model = yamc.Model(geometry=geometry, source=_source(), verbose=[])
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h"))]
    by_mesh, cells = _mesh_and_cells(model, steps, geometry)
    _assert_agree(by_mesh, cells)
    for dose in (by_mesh, cells):
        assert {"Mn56", "Fe53"} <= {n for n, v in dose.by_nuclide.items() if np.sum(v) > 0}


def test_a_tet_spanning_cells_or_a_wrong_mesh_is_refused(tmp_path):
    cq = pytest.importorskip("cadquery")
    from yamc.cad.mesher import _CadMesher

    assembly = cq.Assembly()
    assembly.add(cq.Workplane().box(4, 4, 4), name="box")
    c2y = _CadMesher()
    c2y.add_cadquery_object(assembly, material_tags=["box"])
    c2y.mesh(tet_volumes=["box"], target_edge_length=2.0)
    path = os.path.join(tmp_path, "box.arrow")
    c2y.to_arrow(path)
    box = yamc.MeshGeometry.from_arrow(path, {}, graveyard_offset=1.0)
    # The box's tets straddle the CSG ball's surface.
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h"))]
    tally = yamc.Tally(scores=["flux"], name="dose", mesh=MESH, particle="photon")

    def run(mesh):
        return yamc.simulate_decay_photons(
            _model(), yamc.PulseSchedule(steps), tallies=[tally], total_particles=200, method="r2s",
            mesh=mesh)

    with pytest.raises(ValueError, match="needs every tet inside one cell"):
        run(box)
    with pytest.raises(TypeError, match="mesh must be"):
        run((0, 0, 0))


@pytest.mark.parametrize("method", ["r2s", "n1s"])
def test_a_quiet_model_prints_nothing(method, capfd):
    """``verbose=[]`` quiets the transmutation and dose runs, as it does transport."""
    capfd.readouterr()
    _dose(_model(), [yamc.Pulse(rate=1e12, duration=(1, "h")), yamc.Cooldown(duration=(1, "h"))],
          method=method)
    assert capfd.readouterr().out == ""


def _has_covariance():
    return os.path.isfile(os.path.join("tests", "Fe56.arrow", "covariance.arrow"))


@pytest.mark.parametrize("sources", [None, ["cross_sections"]])
@pytest.mark.parametrize("method", ["n1s", "r2s", "r2s-mesh"])
def test_data_uncertainty_leaves_the_dose_and_adds_its_sigma(method, sources):
    """The draws ride on replica weights beside the nominal run, so the dose is the one a
    run without them gives; each step that scores gains a nuclear-data sigma, from the
    Fe56(n,p) cross section that makes the Mn56 and from its half-life. R2S on a mesh
    draws each region's inventory from the replica rates tallied inside it."""
    if not _has_covariance():
        pytest.skip("Fe56 fixture carries no covariance")
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h")), yamc.Cooldown(duration=(1, "h"))]
    tally = yamc.Tally(scores=["flux"], name="dose", mesh=MESH, particle="photon")
    mesh = (yamc.RegularRectangularMesh(lower_left=[-12, -12, -12], upper_right=[12, 12, 12],
                                        shape=[2, 2, 2])
            if method == "r2s-mesh" else None)
    def run(**kw):
        return yamc.simulate_decay_photons(
            _shell(), yamc.PulseSchedule(steps), tallies=[tally], total_particles=PARTICLES, seed=3,
            method=method.removesuffix("-mesh"), mesh=mesh, **kw)["dose"]

    plain = run()
    drawn = run(data_uncertainty=yamc.DataUncertainty(seed=1, samples=8, sources=sources))
    assert plain.data_standard_deviation is None
    assert drawn.activation_standard_deviation is None
    assert (plain.activation_standard_deviation is None) == (method == "n1s")
    # The decay photons carry the data replicas in place of the activation transport's
    # groups, so the R2S error leaves the activation noise out, and says so.
    assert not _leaves_out(plain)
    if method != "n1s":
        (finding,) = _leaves_out(drawn)
        assert finding["severity"] == "info"
        assert "nuclear-data replicas" in finding["message"]
    assert np.allclose(drawn.mean, plain.mean, rtol=1e-12, atol=0)
    data, total = np.array(drawn.data_standard_deviation), np.array(drawn.total_standard_deviation)
    assert data.shape == np.array(drawn.mean).shape
    assert np.all(data[np.array(drawn.mean) > 0] > 0)
    assert np.allclose(total, np.hypot(data, drawn.standard_deviation))
    info = drawn.data_uncertainty_info
    assert info["samples"] == 8 and "cross_sections" in info["sources"]
    # The per-volume conversion carries the sigmas too.
    assert drawn.to("cm/s/cm3").data_standard_deviation is not None


def test_data_uncertainty_refusals():
    steps = yamc.PulseSchedule([yamc.Pulse(rate=1e12, duration=(1, "h"))])
    tally = yamc.Tally(scores=["flux"], name="dose", mesh=MESH, particle="photon")
    with pytest.raises(ValueError, match="convergence"):
        yamc.simulate_decay_photons(_shell(), steps, tallies=[tally], total_particles=10,
                                    data_uncertainty=yamc.DataUncertainty(convergence=0.1))
    with pytest.raises(ValueError, match="cross_sections"):
        yamc.simulate_decay_photons(_shell(), steps, tallies=[tally], total_particles=10,
                                    data_uncertainty=yamc.DataUncertainty(sources=["half_life"]))
