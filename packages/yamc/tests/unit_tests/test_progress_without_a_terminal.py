"""Runs stopped by max_runtime or convergence targets print progress lines
when stdout is not a terminal (pytest captures it, as a log file would)."""

import yamc


def _model(tally_target=False):
    # Void, so transport needs no nuclear data. A sphere off to one side is
    # crossed by a tenth of the histories, so its flux has a spread, and the
    # first 100 histories, after which a line is printed, reach it.
    world = yamc.Sphere(radius=50.0, boundary="vacuum")
    target = yamc.Sphere(x0=20.0, radius=12.0)
    cells = [yamc.Cell(region=target.below), yamc.Cell(region=target.above & world.below)]
    geometry = yamc.Geometry(cells)
    tallies = [yamc.Tally(scores=["flux"], cells=cells[0], name="target")] if tally_target else []
    return yamc.Model(
        geometry=geometry,
        tallies=tallies,
        source=yamc.NeutronSource(position=(0.0, 0.0, 0.0), energy=14e6),
    )


def test_a_max_runtime_run_prints_progress_with_the_time_left(capfd):
    _model().simulate_transport(max_runtime=1.5, seed=1)
    out = capfd.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith("Progress:")]
    assert lines, out
    assert all("left of max_runtime" in line for line in lines), lines


def test_a_convergence_target_run_prints_its_projection(capfd):
    model = _model(tally_target=True)
    model.convergence_targets = [yamc.ConvergenceTarget("relative_error", 0.02, tally="target")]
    model.simulate_transport(seed=1)
    out = capfd.readouterr().out
    assert "convergence targets projected in ~" in out, out


def test_eta_off_prints_no_progress_line(capfd):
    model = _model()
    model.verbose = ["summary"]
    model.simulate_transport(max_runtime=0.5, seed=1)
    assert "Progress:" not in capfd.readouterr().out
