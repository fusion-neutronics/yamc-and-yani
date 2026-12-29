"""A particle with no surface ahead of it is reported as lost.

A void sphere with a transmission (not vacuum) surface, wrapped in an
unbounded void cell that nothing closes: every particle that crosses the
sphere is in a cell with no boundary ahead. That is how a missing vacuum
boundary shows up, so each history must land in ``model.lost_particles``
naming the outer cell, and the default ``max_lost_particles`` must abort.
The model is all void, so no nuclear data is needed.
"""

import pytest
import yamc


def _model(boundary, outer_cell, **model_kwargs):
    sphere = yamc.Sphere(radius=5.0, boundary=boundary, surface_id=1)
    cells = [yamc.Cell(name="inside", region=sphere.below, id=1)]
    if outer_cell:
        cells.append(yamc.Cell(name="outside", region=sphere.above, id=2))
    source = yamc.NeutronSource(
        energy=yamc.sources.Discrete([14.06e6], [1.0]), position=(0, 0, 0)
    )
    return yamc.Model(yamc.Geometry(cells), source=source, **model_kwargs)


def test_no_boundary_ahead_is_lost_in_the_outer_cell():
    model = _model("transmission", outer_cell=True, max_lost_particles=1000)
    model.simulate_transport(total_particles=20, seed=1)
    lost = model.lost_particles
    assert len(lost) == 20
    for lp in lost:
        assert lp.last_cell_id == 2
        assert lp.last_cell_name == "outside"
        assert lp.surface_id == 1
        r = sum(x * x for x in lp.position) ** 0.5
        assert r == pytest.approx(5.0, abs=1e-6)


def test_no_boundary_ahead_trips_the_default_cap():
    model = _model("transmission", outer_cell=True)
    with pytest.raises(ValueError, match="Maximum lost particles exceeded"):
        model.simulate_transport(total_particles=20, seed=1, threads=1)
    assert len(model.lost_particles) == 11


def test_the_first_lost_particle_is_warned_of_once_and_its_source_replays_it(recwarn):
    model = _model("transmission", outer_cell=True, max_lost_particles=1000)
    model.simulate_transport(total_particles=20, seed=1, threads=1)
    printed = "\n".join(str(w.message) for w in recwarn)
    assert printed.count("To replay this particle:") == 1
    snippet = printed[printed.index("source = ") : printed.index("\n    )") + 6]
    scope = {"yamc": yamc}
    exec(snippet, scope)
    first = model.lost_particles[0]
    particle = scope["source"].sample()
    assert tuple(particle.position) == tuple(first.position)
    assert tuple(particle.direction) == pytest.approx(tuple(first.direction), abs=1e-15)
    assert particle.energy == first.energy


def test_vacuum_boundary_loses_nothing():
    model = _model("vacuum", outer_cell=False)
    model.simulate_transport(total_particles=20, seed=1)
    assert len(model.lost_particles) == 0


def test_the_track_of_a_lost_particle_runs_from_birth_to_the_loss(tmp_path):
    model = _model("transmission", outer_cell=True)
    with pytest.raises(ValueError, match="Maximum lost particles exceeded"):
        model.simulate_transport(total_particles=20, seed=7, threads=1)
    lost = model.lost_particles[-1]
    assert (lost.seed, lost.history) == (7, 10)
    tracks = lost.track()
    (track,) = tracks.tracks
    assert track.history == lost.history
    assert [e.event_type for e in track.events] == ["source_birth", "surface_crossing", "lost"]
    assert tuple(track.events[0].position) == (0, 0, 0)
    assert tuple(track.events[-1].position) == tuple(lost.position)
    assert len(model.lost_particles) == 11
    tracks.to_vtkhdf(tmp_path / "lost.vtkhdf")
    assert (tmp_path / "lost.vtkhdf").exists()
