"""Regenerate the HDF5 skeletons behind the two-block ``Model.to_vtkhdf`` file.

A VTK-HDF ``PartitionedDataSetCollection`` needs two HDF5 features that the
pure-Rust ``hdf5-pure`` crate cannot yet produce when it creates a file:

- groups that track link creation order
  (https://github.com/CramBL/hdf5-pure/issues/1540)
- soft links (https://github.com/CramBL/hdf5-pure/issues/1541)

It can add to a file that already has them, so ``crates/yamc-python`` embeds
one tiny skeleton per block order, holding only those parts, and fills it in
(see ``blocks`` in ``crates/yamc-python/src/hdf5_writer.rs``).
This script writes the skeletons. It needs h5py, which yamc itself does not.

Delete this script and the skeletons once both upstream issues are resolved
and a collection is created like any other file.

Usage::

    python scripts/make_vtkhdf_collection_templates.py
"""

from itertools import permutations
from pathlib import Path

import h5py

BLOCKS = ("geometry", "source")
OUT = Path(__file__).resolve().parent.parent / "crates/yamc-python/src/vtkhdf_templates"


def write_skeleton(path, order):
    """Write the creation-order-tracked groups and soft links for ``order``."""
    with h5py.File(path, "w") as f:
        root = f.create_group("VTKHDF", track_order=True)
        for name in order:
            root.create_group(name, track_order=True)
        assembly = root.create_group("Assembly", track_order=True)
        for name in order:
            assembly[name] = h5py.SoftLink(f"/VTKHDF/{name}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for order in permutations(BLOCKS):
        path = OUT / ("_".join(order) + ".h5")
        write_skeleton(path, order)
        print(f"wrote {path} ({path.stat().st_size} bytes)")
