import sys
from pathlib import Path

# vv/ is no package: its modules are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import benchmarks

# Clone the pinned benchmarks if need be, which makes their vv package importable.
benchmarks.checkout()
