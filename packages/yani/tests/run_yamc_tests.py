"""Run yamc's transmutation tests on the yani wheel, with `yani` standing in for `yamc`.

The two wheels share their bindings but build them with different features, so
yamc's suite passing says nothing about yani's build. Extra arguments go to pytest.
"""

import sys
from pathlib import Path

import pytest
import yani

TESTS = Path(__file__).resolve().parents[2] / "yamc" / "tests" / "unit_tests"
FILES = [
    "test_data_uncertainty_coverage.py",
    "test_material_transmute.py",
    "test_material_transmute_uncertainty.py",
    "test_transmutation_results_arrow.py",
    "test_transmutation_results_display.py",
    "test_transmute_displacement_damage.py",
    "test_transmute_many_materials.py",
]
# Spectra yani does not have: its `sources` is the `Histogram` alone.
SKIPPED = "not test_any_energy_distribution_is_a_spectrum"

if __name__ == "__main__":
    for name in [n for n in sys.modules if n.split(".")[0] == yani.__name__]:
        sys.modules["yamc" + name[len("yani"):]] = sys.modules[name]
    sys.exit(pytest.main([*(str(TESTS / f) for f in FILES), "-k", SKIPPED, *sys.argv[1:]]))
