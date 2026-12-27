"""Compare shields from one run of the blanket and vessel in front of them.

The first run stops at the vessel's outer surface and records what leaves it.
Each shield then starts from those particles, so the source, blanket and vessel
are only run through once.
"""

import time

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

lithium = yamc.enriched(0.17, target="Li6", percent=60)
breeder = yamc.Material({"Pb": 0.83, "Li": lithium}, density=9.4, name="lithium lead")
steel = yamc.materials.pnnl.material("Steel, Stainless 316")
air = yamc.materials.pnnl.material("Air (dry, near sea level)")
shields = {
    "steel": steel,
    "concrete": yamc.materials.pnnl.material("Concrete, Portland"),
    "water": yamc.materials.pnnl.material("Water, Liquid"),
}


def make_model(cells, source, tallies=()):
    geometry = yamc.Geometry(cells)
    return yamc.Model(geometry, tallies, source=source, transport_secondary_photons=True, verbose=[])


def inner_cells(vessel):
    """Cavity, blanket and vessel, up to the surface `vessel`."""
    wall, back = yamc.Sphere(radius=100.0), yamc.Sphere(radius=140.0)
    return [
        yamc.Cell(wall.below),
        yamc.Cell(wall.above & back.below, material=breeder),
        yamc.Cell(back.above & vessel.below, material=steel),
    ]


def shielded(material, source):
    """The whole machine with 40 cm of `material` behind the vessel."""
    vessel, outer = yamc.Sphere(radius=150.0), yamc.Sphere(radius=190.0)
    edge = yamc.Sphere(radius=220.0, boundary="vacuum")
    hall = yamc.Cell(outer.above & edge.below, material=air)
    shield = yamc.Cell(vessel.above & outer.below, material=material)
    doses = [
        yamc.Tally(name=p, scores="flux", cells=hall, particle=p, dose_coefficients=(p, "AP"))
        for p in ("neutron", "photon")
    ]
    return make_model([*inner_cells(vessel), shield, hall], source, doses)


def report(name, results, seconds):
    doses = results.with_source_strength(1e18)
    cells = []
    for particle in ("neutron", "photon"):
        dose = doses[particle].to("Sv/h")
        cells.append(f"{particle} {dose.mean[0]:9.3g} Sv/h +/- {dose.relative_error[0]:5.1%}")
    print(f"{name:>24}: {', '.join(cells)}, {seconds:5.1f} s")


# The first geometry ends at the vessel.
vessel = yamc.Sphere(radius=150.0, boundary="vacuum")
inner = make_model(inner_cells(vessel), yamc.NeutronSource())
start = time.perf_counter()
recorded = inner.simulate_transport(200_000, capture_surface_source=vessel.above).surface_source
print(f"{recorded} in {time.perf_counter() - start:.1f} s")

for name, material in shields.items():
    start = time.perf_counter()
    results = shielded(material, recorded).simulate_transport(200_000)
    report(f"{name}, split", results, time.perf_counter() - start)
    start = time.perf_counter()
    results = shielded(material, yamc.NeutronSource()).simulate_transport(200_000, seed=2)
    report(f"{name}, one piece", results, time.perf_counter() - start)
