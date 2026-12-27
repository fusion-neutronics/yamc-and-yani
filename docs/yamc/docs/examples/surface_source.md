# Which shield behind the vessel cuts the dose most?

A D-T source sits in a lithium-lead blanket and a steel vessel, and 40 cm of
shield goes behind the vessel. Steel, concrete or water? The blanket and the
vessel are the same in every case, and most of the run is spent in them. One
run through them records what leaves the vessel, and each shield then starts
from those particles.

**Uses:** ``capture_surface_source`` and a ``SurfaceSource``
([Surface source](../sources.md#surface-source)), coupled neutrons and
photons, and dose tallies with ``dose_coefficients``. The page is the script
[`surface_source.py`](https://github.com/fusion-energy/yamc-and-yani/blob/main/examples/python/surface_source.py).

## The model

``inner_cells`` makes the part in front of the vessel's outer surface, and
``shielded`` the whole machine with a shield and an air-filled hall around it.

```python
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
```

## The first run

The first geometry ends at the vessel, with a vacuum boundary there. The region
to record is everything beyond it, so every particle that leaks out is
recorded.

```python
# The first geometry ends at the vessel.
vessel = yamc.Sphere(radius=150.0, boundary="vacuum")
inner = make_model(inner_cells(vessel), yamc.NeutronSource())
start = time.perf_counter()
recorded = inner.simulate_transport(200_000, capture_surface_source=vessel.above).surface_source
print(f"{recorded} in {time.perf_counter() - start:.1f} s")
```

```text
SurfaceSource(neutrons=148281, photons=7173, n_histories=200000) in 21.7 s
```

## Three shields from one surface source

Each shield starts from the recorded particles. The geometry still holds the
blanket and the vessel, because the first run stopped at the vessel: particles
the shield sends back go on into them, and may come out again. The same model
run in one piece, with a fresh seed and as many histories, checks the answer.

```python
for name, material in shields.items():
    start = time.perf_counter()
    results = shielded(material, recorded).simulate_transport(200_000)
    report(f"{name}, split", results, time.perf_counter() - start)
    start = time.perf_counter()
    results = shielded(material, yamc.NeutronSource()).simulate_transport(200_000, seed=2)
    report(f"{name}, one piece", results, time.perf_counter() - start)
```

On four cores:

```text
            steel, split: neutron  5.87e+04 Sv/h +/-  0.9%, photon       544 Sv/h +/-  3.4%,  16.4 s
        steel, one piece: neutron  6.04e+04 Sv/h +/-  1.0%, photon       563 Sv/h +/-  3.3%,  36.0 s
         concrete, split: neutron   6.6e+03 Sv/h +/-  5.0%, photon     5e+03 Sv/h +/-  1.1%,   9.3 s
     concrete, one piece: neutron  6.49e+03 Sv/h +/-  4.9%, photon   5.1e+03 Sv/h +/-  1.1%,  28.2 s
            water, split: neutron  3.92e+03 Sv/h +/-  7.5%, photon  7.77e+03 Sv/h +/-  0.8%,   4.8 s
        water, one piece: neutron  3.73e+03 Sv/h +/-  7.4%, photon  7.78e+03 Sv/h +/-  0.8%,  23.6 s
```

## Conclusion

- **Concrete and water cut the dose five times as far as steel.** Neutrons
  carry almost all of the 5.9e4 Sv/h behind steel. Behind concrete and water
  the neutron and photon doses add up to about 1.2e4 Sv/h each, too close to
  tell apart here: water stops more neutrons, and lets more photons out.
- **The split agrees with one piece**: five of the six doses are within one and
  a half combined standard errors and the sixth within 2.2.
- **The split took 52 s for the three shields, the first run included, against
  88 s in one piece**, for the same errors. Each further shield costs 5 to
  16 s instead of 24 to 36 s.
- The errors are those of the first run's 200,000 histories. To lower them,
  record more histories, or give the runs
  [weight windows](../weight_windows.md), which both runs of a split accept.
