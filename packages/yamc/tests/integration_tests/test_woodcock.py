"""End-to-end Python tests for Woodcock (delta) tracking.

The Rust API is exposed to Python via the ``tracking_mode`` keyword
argument on ``yamc.Model``.

These tests verify:
1. The default is ``"surface"`` so existing Python scripts keep working.
2. Passing ``tracking_mode="woodcock"`` produces a non-zero MT 105
   reaction rate on a Li6 sphere -- the algorithm runs end-to-end from
   Python.
3. Woodcock and Surface agree on the MT 105 reaction rate within
   statistical tolerance.
4. ``"surface"``, ``"woodcock"`` and ``"hybrid"`` are accepted; other
   strings (aliases like ``"delta"``) raise ``ValueError``.
5. The ``tracking_mode`` getter / setter round-trips.
"""

import math
import tempfile

import numpy as np
import yamc


def _assert_agree(surface, woodcock, what):
    """The (mean, standard deviation) of two runs agree within 4 of their combined
    standard errors, which chance alone exceeds for one seed in 16,000."""
    (ms, ss), (mw, sw) = surface, woodcock
    assert ms > 0.0, f"{what} is zero under surface tracking"
    assert mw > 0.0, f"{what} is zero under Woodcock"
    apart = (mw - ms) / math.hypot(ss, sw)
    assert abs(apart) < 4.0, (
        f"{what}: Woodcock {mw:.6e} and surface {ms:.6e} are {apart:+.1f} standard errors apart"
    )


def _build_li6_sphere_model(*, tracking_mode: str = "surface", seed: int = 42,
                            total_particles: int = 2000) -> yamc.Model:
    """Build a Li6 sphere model with a MT 105 collision-estimator tally.

    Mirrors the Rust ``test_woodcock_validation`` test rig so the
    Woodcock-vs-Surface match can be observed across both binding paths.
    """
    sphere = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=200.0,
                         boundary="vacuum")
    region = sphere.below

    material = yamc.Material(composition={"Li6": 1.0}, density=0.534,
                             temperature=294)
    material.read_nuclear_data({"Li6": "tests/Li6.arrow"})

    cell = yamc.Cell(name="li6_sphere", region=region, material=material)
    geometry = yamc.Geometry(cells=[cell])

    source = yamc.NeutronSource(position=[0.0, 0.0, 0.0],
                                energy=yamc.sources.Discrete([1e6], [1.0]))

    # Collision estimator, the natural one for Woodcock tracking.
    tally = yamc.Tally(scores=[105], name="mt_105_rxrate",
                       cells=cell, estimator="collision")

    model = yamc.Model(geometry=geometry, tallies=[tally], source=source,
                       tracking_mode=tracking_mode, verbose=[])
    return model, {"total_particles": total_particles, "seed": seed}


def test_default_tracking_mode_is_surface():
    """Existing scripts must not see a behaviour change."""
    model, _ = _build_li6_sphere_model()  # no tracking_mode arg
    assert model.tracking_mode == "surface"


def test_woodcock_runs_and_returns_nonzero():
    """Smoke test: Woodcock from Python produces a non-zero MT 105 rate."""
    model, run_kwargs = _build_li6_sphere_model(tracking_mode="woodcock")
    assert model.tracking_mode == "woodcock"
    results = model.simulate_transport(**run_kwargs)
    tally_result = results[model.tallies[0]]
    mean = tally_result.mean[0]
    assert mean > 0.0, (
        f"Woodcock + collision MT 105 returned zero mean ({mean})"
    )


def test_woodcock_matches_surface_within_statistics():
    """Same seed, same geometry: Woodcock and Surface agree on MT 105
    within their statistics.

    Demonstrates Woodcock is statistically equivalent to surface tracking
    from the Python API.
    """
    def run(mode):
        model, kwargs = _build_li6_sphere_model(tracking_mode=mode, total_particles=20_000)
        result = model.simulate_transport(**kwargs)[model.tallies[0]]
        return result.mean[0], result.standard_deviation[0]

    _assert_agree(run("surface"), run("woodcock"), "Li6 (n,t)")


def test_tracking_mode_accepts_hybrid():
    """``"hybrid"`` (delta tracking with a surface fallback in voids /
    low-density cells) is accepted and round-trips."""
    model, _ = _build_li6_sphere_model(tracking_mode="hybrid")
    assert model.tracking_mode == "hybrid"


def test_tracking_mode_rejects_aliases():
    """``"surface"``, ``"woodcock"`` and ``"hybrid"`` are accepted;
    aliases like ``"delta"`` raise ``ValueError`` to keep the surface
    small."""
    import pytest
    for alias in ("delta", "delta-tracking"):
        with pytest.raises(ValueError, match="tracking_mode"):
            _build_li6_sphere_model(tracking_mode=alias)


def test_tracking_mode_setter_round_trips():
    """Setting via attribute access works the same way."""
    model, _ = _build_li6_sphere_model()
    assert model.tracking_mode == "surface"
    for mode in ("woodcock", "hybrid", "surface"):
        model.tracking_mode = mode
        assert model.tracking_mode == mode


def test_tracking_mode_rejects_unknown_string():
    """An unknown value raises a clear ValueError."""
    import pytest
    with pytest.raises(ValueError, match="tracking_mode"):
        _build_li6_sphere_model(tracking_mode="bogus")


# ---------------------------------------------------------------------------
# Photon transport under Woodcock tracking
# ---------------------------------------------------------------------------
#
# Woodcock transports photons too: photon sources, coupled neutron->photon
# production, and N1S decay photons (all share the banked-secondary path).
# These mirror the Rust photon Woodcock tests.


def _build_fe_photon_model(*, source, tracking_mode="surface", photon_only,
                           estimator="collision", radius=10.0, seed=7,
                           total_particles=80_000):
    """Iron sphere with neutron (Fe56) + photon (Fe) data. Photon flux
    tally (collision estimator is free of the track-length leakage
    bias, so it gives a clean Woodcock-vs-Surface match)."""
    sphere = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=radius,
                         boundary="vacuum")
    material = yamc.Material(composition={"Fe56": 1.0}, density=7.874,
                             temperature=294)
    material.read_nuclear_data({"Fe56": "tests/Fe56.arrow"},
                               photon_data={"Fe": "tests/Fe.arrow"})
    cell = yamc.Cell(name="fe", region=sphere.below, material=material)
    geometry = yamc.Geometry(cells=[cell])
    tally = yamc.Tally(scores=["flux"], name="photon_flux", cells=cell,
                       estimator=estimator,
                       particle="photon" if photon_only else None)
    model = yamc.Model(geometry=geometry, tallies=[tally], source=source,
                       transport_secondary_photons=True, tracking_mode=tracking_mode,
                       verbose=[])
    return model, {"total_particles": total_particles, "seed": seed}


def test_woodcock_photon_source_runs_nonzero():
    """A photon source under Woodcock produces non-zero photon flux."""
    source = yamc.PhotonSource(position=[0.0, 0.0, 0.0],
                               energy=yamc.sources.Discrete([1.0e6], [1.0]))
    model, run_kwargs = _build_fe_photon_model(
        source=source, tracking_mode="woodcock",
        photon_only=False, estimator="track-length",
        seed=42, total_particles=5000)
    results = model.simulate_transport(**run_kwargs)
    mean = results[model.tallies[0]].mean[0]
    assert mean > 0.0, f"Woodcock photon flux was zero ({mean})"


def test_woodcock_photon_source_matches_surface():
    """Woodcock and Surface agree on photon flux within their statistics."""
    def run(mode):
        source = yamc.PhotonSource(position=[0.0, 0.0, 0.0],
                                   energy=yamc.sources.Discrete([1.0e6], [1.0]))
        model, run_kwargs = _build_fe_photon_model(
            source=source, tracking_mode=mode,
            photon_only=False, estimator="collision")
        res = model.simulate_transport(**run_kwargs)[model.tallies[0]]
        return res.mean[0], res.standard_deviation[0]

    _assert_agree(run("surface"), run("woodcock"), "photon flux")


def test_woodcock_coupled_neutron_photon():
    """Neutron source + transport_secondary_photons under Woodcock: secondary
    photons are produced, transported, and the photon-filtered flux
    matches surface tracking within their statistics."""
    def run(mode):
        source = yamc.NeutronSource(position=[0.0, 0.0, 0.0],
                                    energy=yamc.sources.Discrete([14.06e6], [1.0]))
        model, run_kwargs = _build_fe_photon_model(
            source=source, tracking_mode=mode,
            photon_only=True, estimator="collision",
            radius=20.0, seed=123)
        res = model.simulate_transport(**run_kwargs)[model.tallies[0]]
        return res.mean[0], res.standard_deviation[0]

    _assert_agree(run("surface"), run("woodcock"), "photon flux from neutrons")


# ---------------------------------------------------------------------------
# Free-gas thermal scattering, decay photons, and URR under Woodcock
# ---------------------------------------------------------------------------
#
# Free-gas thermal scattering and N1S decay photons composing with delta
# tracking, plus an xfail that pins the known URR + Woodcock self-shielding
# bias.


def _assert_flux_agrees(build_model, what):
    """Run build_model('surface') and build_model('woodcock') and compare the
    flux. Uses the summed tally total so it works for scalar and group
    tallies alike."""

    def total(mode):
        model, run_kwargs = build_model(mode)
        res = model.simulate_transport(**run_kwargs)[model.tallies[0]]
        return float(np.sum(res.mean)), float(
            np.sqrt(np.sum(np.asarray(res.standard_deviation) ** 2))
        )

    _assert_agree(total("surface"), total("woodcock"), what)


def test_woodcock_free_gas_matches_surface():
    """Free-gas thermal elastic scattering must compose with Woodcock.

    Light moderator (H2) at 294 K with a 1 eV source -- well below the
    free-gas threshold (400 kT ~ 10 eV at 294 K), so the free-gas target-
    velocity sampling is active. Free gas changes only the scatter
    kinematics (not Σ_t), so unlike URR it carries no flight-correlation
    subtlety; Woodcock and surface must agree within their statistics.
    """

    def build(mode):
        sphere = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=20.0,
                             boundary="vacuum")
        material = yamc.Material(composition={"H2": 1.0}, density=0.1,
                                 temperature=294)
        material.read_nuclear_data({"H2": "tests/H2.arrow"})
        cell = yamc.Cell(name="h2", region=sphere.below, material=material, id=1)
        source = yamc.NeutronSource(position=[0.0, 0.0, 0.0],
                                    energy=yamc.sources.Discrete([1.0], [1.0]))
        tally = yamc.Tally(scores=["flux"], name="flux", cells=cell,
                           estimator="collision")
        model = yamc.Model(geometry=yamc.Geometry(cells=[cell]),
                           tallies=[tally], source=source,
                           tracking_mode=mode, verbose=[])
        return model, {"total_particles": 40_000, "seed": 3}

    _assert_flux_agrees(build, "free-gas flux")


def test_woodcock_decay_photons_match_surface():
    """N1S decay photons must transport correctly under Woodcock.

    Neutron source on an Fe sphere with the SFR transmutation chain and
    photon data; secondary N1S decay photons are produced at neutron
    collisions and transported as photons. Fat dense sphere + collision
    estimator keeps the delta-tracking estimator's variance low, so the
    decay-photon flux matches surface tracking within its statistics.
    """
    chain = yamc.TransmutationChain.from_arrow("tests/transmutation-endf-b8.1-sfr.arrow")
    reduced = chain.reduce(["Fe56"], 5)
    tmp_dir = tempfile.mkdtemp(suffix=".chain.arrow")
    reduced.to_arrow(tmp_dir)

    def build(mode):
        material = yamc.Material(composition={"Fe56": 1.0}, density=7.874,
                                 temperature=294)
        material.read_nuclear_data({"Fe56": "tests/Fe56.arrow"},
                                   photon_data={"Fe": "tests/Fe.arrow"})
        sphere = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=20.0,
                             boundary="vacuum")
        cell = yamc.Cell(name="fe", region=sphere.below, material=material, id=1)
        source = yamc.NeutronSource(position=[0.0, 0.0, 0.0],
                                    energy=yamc.sources.Discrete([14.06e6], [1.0]))
        yamc.transmutation_decay_data = tmp_dir
        yamc.transmutation_reactions = tmp_dir
        yamc.transmutation_fission_yields = tmp_dir
        rn = yamc.Model(geometry=yamc.Geometry(cells=[cell]),
                        source=source).radionuclides()
        tally = yamc.Tally(scores=["flux"], name="decay_photons", cells=cell,
                           particle="photon", estimator="collision",
                           parent_nuclides=rn)
        model = yamc.Model(geometry=yamc.Geometry(cells=[cell]),
                           tallies=[tally], source=source,
                           transport_secondary_photons=True, use_decay_photons=True,
                           tracking_mode=mode, verbose=[])
        return model, {"total_particles": 200_000, "seed": 1}

    _assert_flux_agrees(build, "N1S decay-photon flux")


def test_woodcock_urr_matches_surface():
    """URR-bearing material (Co58) under Woodcock matches surface within
    its statistics once the URR band is held across delta-collisions at a given
    energy (preserving resonance self-shielding). Without that, the flux
    was badly under-estimated (Co58: ~0.94x at 500 keV, ~0.25x at 5 keV)
    because re-sampling the band per delta-collision makes the
    free-flight distance track the mean cross section instead of the
    sampled band."""

    def build(mode):
        sphere = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=30.0,
                             boundary="vacuum")
        material = yamc.Material(composition={"Co58": 1.0}, density=8.9,
                                 temperature=294)
        material.read_nuclear_data({"Co58": "tests/Co58.arrow"})
        cell = yamc.Cell(name="co", region=sphere.below, material=material, id=1)
        # 50 keV source -- inside Co58's unresolved resonance range.
        source = yamc.NeutronSource(position=[0.0, 0.0, 0.0],
                                    energy=yamc.sources.Discrete([5.0e4], [1.0]))
        tally = yamc.Tally(scores=["flux"], name="flux", cells=cell,
                           estimator="collision")
        model = yamc.Model(geometry=yamc.Geometry(cells=[cell]),
                           tallies=[tally], source=source,
                           tracking_mode=mode, verbose=[])
        return model, {"total_particles": 160_000, "seed": 5}

    _assert_flux_agrees(build, "URR flux")


def test_woodcock_disjoint_bodies_gap_is_zero():
    """Woodcock flights terminate at true vacuum exits.

    Two disjoint vacuum-bounded Be9 spheres with a +x beam from the
    centre of the first: every mesh bin past body A's boundary (x=3)
    must be exactly zero under woodcock, exactly as under surface tracking.
    A flight that tunneled across the gap into
    body B would have the track-length scorer deposit into gap voxels."""

    def build(mode):
        s_a = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=3.0,
                          boundary="vacuum")
        s_b = yamc.Sphere(x0=20.0, y0=0.0, z0=0.0, radius=3.0,
                          boundary="vacuum")
        mat_a = yamc.Material(composition={"Be9": 1.0}, density=1.85,
                              temperature=294)
        mat_a.read_nuclear_data({"Be9": "tests/Be9.arrow"})
        mat_b = yamc.Material(composition={"Be9": 1.0}, density=1.85,
                              temperature=294)
        mat_b.read_nuclear_data({"Be9": "tests/Be9.arrow"})
        cell_a = yamc.Cell(name="a", region=s_a.below, material=mat_a, id=1)
        cell_b = yamc.Cell(name="b", region=s_b.below, material=mat_b, id=2)
        source = yamc.NeutronSource(
            position=[0.0, 0.0, 0.0],
            direction=yamc.sources.Monodirectional([1.0, 0.0, 0.0]),
            energy=yamc.sources.Discrete([14.06e6], [1.0]))
        mesh = yamc.RegularRectangularMesh(
            lower_left=[-2.0, -0.5, -0.5],
            upper_right=[22.0, 0.5, 0.5],
            shape=[24, 1, 1])
        tally = yamc.Tally(scores=["flux"], name="beam", mesh=mesh)
        model = yamc.Model(geometry=yamc.Geometry(cells=[cell_a, cell_b]),
                           tallies=[tally], source=source,
                           tracking_mode=mode, verbose=[])
        return model, {"total_particles": 20_000, "seed": 42}

    for mode in ("surface", "woodcock"):
        model, run_kwargs = build(mode)
        results = model.simulate_transport(**run_kwargs)
        mean = results["beam"].mean
        # Bins fully past body A's boundary: x >= 4 -> bins 6..24.
        past_boundary = mean[6:]
        assert all(v == 0.0 for v in past_boundary), (
            f"{mode}: nonzero flux past the body-A vacuum boundary: "
            f"{[(i + 6, v) for i, v in enumerate(past_boundary) if v != 0.0][:4]}"
        )
        assert sum(mean[:5]) > 0.0, f"{mode}: no flux inside body A"
