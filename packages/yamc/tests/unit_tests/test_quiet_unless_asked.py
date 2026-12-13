"""Nothing is printed unless it is asked for: photon data loads follow the
"nuclear_data" verbosity, and the track summary follows "summary"."""

import subprocess
import sys
import textwrap
from pathlib import Path

import yamc


def _coupled_iron(verbose):
    yamc.neutron_cross_section_data = {"Fe56": "tests/Fe56.arrow"}
    yamc.photon_cross_section_data = {"Fe": "tests/Fe.arrow"}
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    sphere = yamc.Sphere(radius=10.0, boundary="vacuum")
    return yamc.Model(
        geometry=yamc.Geometry([yamc.Cell(region=sphere.below, material=iron)]),
        source=yamc.NeutronSource(position=(0, 0, 0), energy=14.06e6),
        transport_secondary_photons=True,
        verbose=verbose,
    )


def test_a_quiet_coupled_run_prints_nothing(capfd):
    _coupled_iron(verbose=[]).simulate_transport(total_particles=50, seed=1)
    out, err = capfd.readouterr()
    assert "Loaded photon data" not in out + err
    assert out.strip() == "", out


def test_photon_data_loads_follow_the_nuclear_data_verbosity():
    """Photon data is cached per process, so this runs in a fresh one where
    the iron data is loaded during the run."""
    script = textwrap.dedent(
        """
        import sys
        sys.path.insert(0, %r)
        import test_quiet_unless_asked as t
        t._coupled_iron(verbose=["nuclear_data"]).simulate_transport(total_particles=50, seed=1)
        """
    ) % str(Path(__file__).parent)
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, cwd=Path.cwd()
    )
    assert "Loaded photon data (Arrow): Z=26" in done.stdout, done.stdout + done.stderr


def test_the_track_summary_follows_the_summary_verbosity(capfd):
    model = _coupled_iron(verbose=[])
    model.simulate_transport(total_particles=20, seed=1, capture_tracks=5)
    assert "Tracked" not in capfd.readouterr().out
    model.verbose = ["summary"]
    model.simulate_transport(total_particles=20, seed=2, capture_tracks=5)
    assert "Tracked" in capfd.readouterr().out
