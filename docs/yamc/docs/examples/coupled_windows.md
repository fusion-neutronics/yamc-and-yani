# What gamma dose gets through a steel and concrete shield, and how fast can a run say?

A D-T source sits in a 50 cm void, inside 30 cm of steel and 80 cm of
concrete. Outside, the dose is mostly gammas: the capture gammas the concrete
makes near its outer face, and the few that come from deeper in. An analog run
spends almost all of its time inside the steel. The neutrons and the photons
they make need windows of their own, and both depend on energy as well as on
depth. How much faster do windows made for the coupled problem get the answer?

**Uses:** ``generate_weight_windows`` with its automatic choice of particles
and energy groups, ``energy_bins=None`` for one group, survival biasing beside
windows, and dose tallies with ``dose_coefficients``
([Weight windows](../weight_windows.md#secondary-and-decay-photons-coupled),
[Variance reduction](variance_reduction.md)).

## The model

```python
import time

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"

steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")
concrete = yamc.materials.pnnl.material("Concrete, Portland", name="concrete")
air = yamc.materials.pnnl.material("Air (dry, near sea level)", name="air")

radii = [50.0, 80.0, 160.0, 180.0]
spheres = [yamc.Sphere(radius=r) for r in radii[:-1]] + [yamc.Sphere(radius=radii[-1], boundary="vacuum")]
outside = yamc.Cell(region=spheres[2].above & spheres[3].below, material=air, name="outside")
geometry = yamc.Geometry(
    [
        yamc.Cell(region=spheres[0].below, name="cavity"),
        yamc.Cell(region=spheres[0].above & spheres[1].below, material=steel, name="steel"),
        yamc.Cell(region=spheres[1].above & spheres[2].below, material=concrete, name="concrete"),
        outside,
    ]
)
dose = {
    particle: yamc.Tally(
        scores=["flux"], cells=outside, particle=particle, dose_coefficients=(particle, "AP"), name=f"{particle} dose"
    )
    for particle in ("neutron", "photon")
}


def make_model(variance_reduction=()):
    return yamc.Model(
        geometry=geometry, source=yamc.NeutronSource(), tallies=list(dose.values()),
        transport_secondary_photons=True, variance_reduction=list(variance_reduction), verbose=[],
    )
```

## Four ways to run it

Each way gets the same two minutes, generation included: an analog run; the
default windows, for which ``generate_weight_windows`` sees that the source
makes neutrons and a tally scores photons, so makes a window for each, with
energy groups it chooses and aimed at the two dose tallies; the same with one
energy group of flux-based windows (``energy_bins=None``); and the default
windows with survival biasing too.

```python
budget = 120.0
neutrons_per_second = 1e18


def run(name, make_windows=None, survival=False):
    start = time.perf_counter()
    windows = make_windows() if make_windows else []
    generation = time.perf_counter() - start
    extra = [yamc.SurvivalBiasing()] if survival else []
    results = make_model(windows + extra).simulate_transport(max_runtime=budget - generation, seed=1)
    print(f"{name:>32}: generation {generation:5.1f} s, {results['photon dose'].n_histories:>10,} histories")
    for particle, tally in dose.items():
        result = results.with_source_strength(neutrons_per_second)[tally].to("uSv/h")
        error = result.relative_error[0]
        if result.mean[0] == 0:
            print(f"{particle:>40} dose: nothing reached it")
            continue
        print(f"{particle:>40} dose {result.mean[0]:.3g} uSv/h +/- {error:.1%}, "
              f"figure of merit {1 / (error**2 * budget):.3g} /s")


run("analog")
run("default windows", lambda: make_model().generate_weight_windows(max_runtime=40))
run(
    "one group of flux windows",
    lambda: make_model().generate_weight_windows(
        yamc.WeightWindowGeneratorDeGVR(energy_bins=None), max_runtime=40
    ),
)
run("default windows and survival", lambda: make_model().generate_weight_windows(max_runtime=40), survival=True)
```

```text
                          analog: generation   0.0 s,    723,431 histories
                                 neutron dose 7.58e+08 uSv/h +/- 10.2%, figure of merit 0.809 /s
                                  photon dose 7.96e+08 uSv/h +/- 1.5%, figure of merit 35.1 /s
                 default windows: generation  41.6 s,    639,483 histories
                                 neutron dose 7.97e+08 uSv/h +/- 11.9%, figure of merit 0.588 /s
                                  photon dose 8.09e+08 uSv/h +/- 6.6%, figure of merit 1.91 /s
       one group of flux windows: generation  43.4 s,     13,789 histories
                                 neutron dose 6.73e+08 uSv/h +/- 4.0%, figure of merit 5.18 /s
                                  photon dose 7.83e+08 uSv/h +/- 0.9%, figure of merit 93.6 /s
    default windows and survival: generation  42.8 s,  1,015,441 histories
                                 neutron dose 7.6e+08 uSv/h +/- 10.4%, figure of merit 0.765 /s
                                  photon dose 7.8e+08 uSv/h +/- 1.9%, figure of merit 23.6 /s
```

The four agree on both doses within their errors. Each run also printed
warnings, left out above: under the default windows nearly every history
reached the split budget of 10,000 copies, and a quarter of the splits needed
more than ``max_split``.

## Conclusion

- **One group of flux windows wins here.** It cut the photon dose's error to
  0.9% and the neutron dose's to 4% in the same two minutes, almost three
  times the analog figure of merit for the photons and six times for the
  neutrons, though it ran fifty times fewer histories: each one is split
  through the shield and scores many times.
- **The default energy-group windows lose to analog on this shield.** Their
  windows sit far below the weight that reaches them, so histories split to
  the budget and spend the run on copies; the photon figure of merit fell
  eighteenfold. The split-budget warning says so, and the fix is the run above
  with ``energy_bins=None``. Survival biasing beside them spreads the weight
  more evenly and recovers most of the analog figure of merit, but not more.
- **Read the warnings.** A window run that reports histories at the split
  budget is working against itself, whatever its error looks like; compare its
  figure of merit with a short analog run before trusting it to be faster.

