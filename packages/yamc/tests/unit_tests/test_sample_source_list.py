"""yamc.sources.sample_n shares draws out between sources by strength, and
the VTK-HDF source export's samples count is the total."""

import numpy as np
import pytest
import yamc


def _pair():
    near = yamc.NeutronSource(position=(0, 0, -7), energy=14.06e6, strength=3.0)
    far = yamc.NeutronSource(position=(0, 0, 7), energy=2.45e6, strength=1.0)
    return [near, far]


def test_draws_follow_the_strengths():
    positions, energies = yamc.sources.sample_n(_pair(), 20_000, seed=1)
    assert len(positions) == len(energies) == 20_000
    z = np.array(positions)[:, 2]
    assert np.mean(z < 0) == pytest.approx(0.75, abs=0.015)
    assert set(np.round(energies)) == {14.06e6, 2.45e6}


def test_a_seed_makes_it_reproducible():
    a = yamc.sources.sample_n(_pair(), 100, seed=7)
    b = yamc.sources.sample_n(_pair(), 100, seed=7)
    c = yamc.sources.sample_n(_pair(), 100, seed=8)
    assert a == b and a != c


def test_a_single_source_is_accepted():
    source = yamc.NeutronSource(position=(1, 2, 3), energy=1e6)
    positions, energies = yamc.sources.sample_n(source, 10, seed=1)
    assert positions == [[1.0, 2.0, 3.0]] * 10 and energies == [1e6] * 10


def test_bad_input_raises():
    with pytest.raises(ValueError, match="must not be empty"):
        yamc.sources.sample_n([], 10)
    with pytest.raises(TypeError, match="NeutronSource"):
        yamc.sources.sample_n(["not a source"], 10)
    zero = yamc.NeutronSource(position=(0, 0, 0), energy=1e6, strength=0.0)
    with pytest.raises(ValueError, match="add up to zero"):
        yamc.sources.sample_n([zero], 10)


def test_vtkhdf_samples_is_the_total(tmp_path):
    h5py = pytest.importorskip("h5py")
    from yamc.vtkhdf import source_to_vtkhdf

    path = tmp_path / "sources.vtkhdf"
    source_to_vtkhdf(str(path), _pair(), samples=4000)
    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root["NumberOfPoints"][0] == 4000
        ids = root["PointData"]["source_id"][()]
    assert np.mean(ids == 0) == pytest.approx(0.75, abs=0.03)
