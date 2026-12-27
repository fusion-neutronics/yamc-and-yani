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
                          analog: generation   0.0 s,    669,475 histories
                                 neutron dose 7.53e+08 uSv/h +/- 10.7%, figure of merit 0.732 /s
                                  photon dose 7.91e+08 uSv/h +/- 1.6%, figure of merit 32.1 /s
                 default windows: generation  52.9 s,    798,690 histories
                                 neutron dose 7.47e+08 uSv/h +/- 4.8%, figure of merit 3.64 /s
                                  photon dose 7.68e+08 uSv/h +/- 1.0%, figure of merit 79.3 /s
       one group of flux windows: generation  48.8 s,     13,349 histories
                                 neutron dose 7.04e+08 uSv/h +/- 4.6%, figure of merit 3.93 /s
                                  photon dose 7.75e+08 uSv/h +/- 1.0%, figure of merit 91.9 /s
    default windows and survival: generation  50.8 s,    643,130 histories
                                 neutron dose 6.77e+08 uSv/h +/- 16.9%, figure of merit 0.293 /s
                                  photon dose 7.69e+08 uSv/h +/- 1.9%, figure of merit 22.8 /s
```

The windowed runs also printed warnings, left out above: 40 s of generation
leaves many window bins in material without a window, and the default windows'
neutrons and photons run analog there.

Two minutes is short, so a figure of merit moves a lot from run to run. Over
five seeds, windows made afresh each time, the gains over analog were:

| windows | neutron dose | photon dose |
|---|---|---|
| default | 1.6 to 5.0, mean figure of merit 3.3 times analog's | 1.3 to 2.7, 2.2 times |
| one group of flux windows | 5.4 to 7.7, 6.5 times | 1.4 to 2.9, 1.9 times |

## Conclusion

- **Windows pay for themselves even in two minutes.** Generation included,
  both kinds beat analog on both doses with every seed. The photon dose was
  already the easier of the two for analog (1.6% error against 11%), so it has
  less to gain.
- **One group of flux windows is the better choice for the neutrons here**, by
  about two to one, and the two kinds are level on the photons. It runs some
  sixty times fewer histories: each one is split through the shield and scores
  many times. The default windows' energy groups have more to learn from the
  same 40 s of generation.
- **Survival biasing beside the windows costs here.** Both figures of merit
  fell below analog's.
