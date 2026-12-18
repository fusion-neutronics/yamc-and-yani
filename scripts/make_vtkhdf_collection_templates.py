"""Regenerate the HDF5 skeletons behind the two-block ``Model.to_vtkhdf`` file.

A VTK-HDF ``PartitionedDataSetCollection`` needs an ``Assembly`` group of soft
links to its blocks, and the pure-Rust ``hdf5-pure`` crate cannot yet create a
soft link (https://github.com/CramBL/hdf5-pure/issues/1541). It can copy a
group that holds them from another file, so ``crates/yamc-python`` embeds one
tiny skeleton per block order and copies its ``/VTKHDF/Assembly`` into each
collection it writes (see ``blocks`` in
``crates/yamc-python/src/hdf5_writer.rs``). This script writes the skeletons.
It needs h5py, which yamc itself does not.

Delete this script and the skeletons once soft links can be created and a
collection is written like any other file.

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
