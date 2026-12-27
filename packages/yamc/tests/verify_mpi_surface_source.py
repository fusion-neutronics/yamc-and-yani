#!/usr/bin/env python3
"""A surface source is the same recording under MPI as serially, on every rank.

Run alone or under ``mpirun``; every rank prints a digest of what it recorded,
and rank 0 the flux the replay scores behind the surface, plus ``OK``.
"""
import hashlib
import sys

import yamc

DATA = "crates/yamc/tests"


def main() -> int:
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    iron.read_nuclear_data(
        {"Fe56": f"{DATA}/Fe56.arrow"}, photon_data={"Fe": f"{DATA}/Fe.arrow"}
    )
    split, edge = yamc.Sphere(radius=5.0), yamc.Sphere(radius=8.0, boundary="vacuum")
    cells = [
        yamc.Cell(name="inner", region=split.below, material=iron),
        yamc.Cell(name="outer", region=split.above & edge.below, material=iron),
    ]
    tally = yamc.Tally(scores=["flux"], cells=cells[1], name="outer")

    def model(source):
        return yamc.Model(
            geometry=yamc.Geometry(cells), source=source, tallies=[tally],
            transport_secondary_photons=True, verbose=[],
        )

    neutrons = yamc.NeutronSource(position=(0, 0, 0), energy=14.06e6)
    first = model(neutrons).simulate_transport(1001, seed=5, record_surfaces=split)
    source = first.surface_source
    digest = hashlib.sha256(source.to_arrow()).hexdigest()
    second = model(source.with_replays(2)).simulate_transport(seed=5)
    print(f"RANK={yamc.parallel.mpi_rank()} DIGEST={digest}", flush=True)
    if yamc.parallel.mpi_rank() == 0:
        print(f"RANKS={yamc.parallel.mpi_size()} FLUX={second['outer'].mean[0]:.12e}")
        print("OK", flush=True)
    yamc.parallel.mpi_finalize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
