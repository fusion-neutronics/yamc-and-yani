"""Recording a surface source must not depend on the MPI rank count.

Skipped unless yamc was built with the ``mpi`` feature and ``mpirun`` is
available. Runs ``verify_mpi_surface_source.py`` serially and under
``mpirun -n 2``: every rank must hold the serial run's recording, byte for
byte, and the replay must score what the serial replay does.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yamc

pytestmark = pytest.mark.skipif(
    not yamc.parallel.has_mpi() or shutil.which("mpirun") is None,
    reason="requires a yamc build with the mpi feature and mpirun",
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
SCRIPT = HERE / "verify_mpi_surface_source.py"


def _run(ranks: int) -> tuple[list[str], float]:
    """Each rank's digest of the recording, and the replay's flux."""
    cmd = [sys.executable, str(SCRIPT)]
    if ranks > 1:
        cmd = ["mpirun", "-n", str(ranks)] + cmd
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, f"{ranks}-rank run failed:\n{proc.stdout}\n{proc.stderr}"
    assert "OK" in proc.stdout, f"unexpected output: {proc.stdout}"
    digests = re.findall(r"DIGEST=([0-9a-f]{64})", proc.stdout)
    assert len(digests) == ranks, f"rank count mismatch: {proc.stdout}"
    return digests, float(re.search(r"FLUX=(\S+)", proc.stdout).group(1))


def test_every_rank_holds_the_serial_recording():
    (serial,), flux = _run(1)
    digests, parallel_flux = _run(2)
    assert set(digests) == {serial}
    assert parallel_flux == pytest.approx(flux, rel=1e-9)
