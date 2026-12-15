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

On four cores:

```text
                          analog: generation   0.0 s,  1,600,910 histories
                                 neutron dose 7.37e+08 uSv/h +/- 7.0%, figure of merit 1.72 /s
                                  photon dose 7.83e+08 uSv/h +/- 1.0%, figure of merit 78 /s
                 default windows: generation  36.1 s,  1,865,901 histories
                                 neutron dose 7.22e+08 uSv/h +/- 1.4%, figure of merit 45.1 /s
                                  photon dose 7.92e+08 uSv/h +/- 0.7%, figure of merit 170 /s
       one group of flux windows: generation  42.6 s,     32,920 histories
                                 neutron dose 7.34e+08 uSv/h +/- 2.5%, figure of merit 13.1 /s
                                  photon dose 7.84e+08 uSv/h +/- 0.7%, figure of merit 162 /s
    default windows and survival: generation  36.1 s,  2,446,607 histories
                                 neutron dose 7.36e+08 uSv/h +/- 6.6%, figure of merit 1.9 /s
                                  photon dose 7.89e+08 uSv/h +/- 1.2%, figure of merit 61.3 /s
```

The four agree on both doses within their errors. The windowed runs also
printed warnings, left out above: 40 s of generation on four cores left most
window bins in material without a window (94% of the neutrons', 87% of the
photons'), and 7 collisions in 10 found none and ran analog there.

## Conclusion

- **The default windows win here.** In the same two minutes they cut the
  neutron dose's error to 1.4% and the photon dose's to 0.7%: 26 times the
  analog figure of merit for the neutrons, twice for the photons. Four more
  generations, each on four cores, gave 6 to 46 times analog for the neutrons
  and 1.8 to 2.7 times for the photons. The photon dose was already the easier
  of the two for analog (1% error against 7%), so it has less to gain.
- **One group of flux windows comes close on the photons** and reaches nearly
  8 times analog for the neutrons, with almost sixty times fewer histories
  than the default windows: each one is split through the shield and scores
  many times.
- **Survival biasing beside the windows costs here.** It ran more histories,
  but the neutron figure of merit fell back to analog's and the photon one
  below it (45 to 65 over four more generations, against 78).
- **Energy groups hold up on a short generation.** A group's windows come from
  its flux extrapolated to full density, and where few histories reach a group
  that is noise raised to a high power, so there it takes the windows of one
  group instead. Before it did, this run split nearly every history to the
  split budget, and the photon figure of merit fell eighteenfold below
  analog's.
