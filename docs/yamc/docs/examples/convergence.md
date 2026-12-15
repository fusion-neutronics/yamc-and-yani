# How many particles does a shielding answer need?

A D-T source sits in the middle of a 60 cm water sphere. Three answers are
wanted: the flux in the outer 10 cm, its spectrum, and a map of the flux
across its middle. How many particles does each need, how do you tell whether
an error bar can be trusted, and how do you stop a run once it is good enough?

**Uses:** the printed statistical checks, ``worst_bin``, ``convergence_history``,
running until converged with ``convergence=``, ``ConvergenceTarget`` and
``max_runtime`` ([Simulating transport](../simulate_transport.md#running-until-converged),
[Results](../results.md#statistical-reliability)).

## The model

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"

water = yamc.materials.pnnl.material("Water, Liquid", name="water")

inner = yamc.Sphere(radius=50.0)
edge = yamc.Sphere(radius=60.0, boundary="vacuum")
core = yamc.Cell(region=inner.below, material=water, name="core")
shell = yamc.Cell(
    region=inner.above & edge.below, material=water, name="shell",
    volume=4 / 3 * np.pi * (60.0**3 - 50.0**3),
)
geometry = yamc.Geometry([core, shell])
source = yamc.NeutronSource()  # 14.06 MeV, isotropic, at the origin

flux = yamc.Tally(scores=["flux"], cells=shell, name="flux")
shell_spectrum = yamc.Tally(
    scores=["flux"], cells=shell, energy_bins=np.geomspace(0.1, 15e6, 31).tolist(), name="spectrum"
)
grid = yamc.RegularRectangularMesh(lower_left=[-40, -40, -2], upper_right=[40, 40, 2], shape=[20, 20, 1])
flux_map = yamc.Tally(scores=["flux"], mesh=grid, name="flux map")


def make_model(tallies=(flux, shell_spectrum, flux_map)):
    return yamc.Model(geometry=geometry, source=source, tallies=list(tallies), verbose=[])
```

## Is a short run good enough?

Printing a result shows its mean and error, and ten checks on whether that
error can be believed.

```python
short = make_model().simulate_transport(total_particles=2_000, seed=1)
print(short["flux"])
```

```text
TallyResult 'flux'   shape=[1]   particles=2000   elapsed=0.074 s
  mean . . . . . . . 2.8099e0 +/- 2.31e-1 cm/source-particle   (8.21% rel err)
  figure of merit .. 2.007e3
  variance of var. . 2.692e-2   skewness 6.165   kurtosis 51.838
  large-score tail slope .. 2.42
  statistical checks: FAILED (9/10)
    mean stable....................... pass
    relative error < 0.10............. pass
    per-bin relative error < 0.10..... pass
    relative error decreasing......... pass
    relative error falls as 1/sqrt(N). pass
    variance of variance < 0.10....... pass
    variance of variance decreasing... pass
    variance of variance falls as 1/N. pass
    figure of merit stable............ pass
    large-score tail slope > 3........ FAIL
```

The shell flux has an 8% error after 2,000 histories, but an error estimate
is itself an estimate, and one check fails: the largest scores fall off too
slowly for the variance to be well estimated yet (a tail slope of 2.4, where
above 3 is wanted). The mean is in fact 13% below where two million histories
put it, 3.236. The checks compare how the mean, its error and
the variance of that error moved as histories were added, and judge whether
they settled the way honest statistics do. The map is worse: ``worst_bin``
names the voxel that will take longest, and projects how many histories it
needs before its error and its variance of the variance both reach 0.10.

```python
for name in ("flux", "spectrum", "flux map"):
    worst = short[name].worst_bin
    print(f"{name:9s} worst bin {worst['index']}: relative error {worst['relative_error']:.2f}, "
          f"needs ~{worst['histories_needed']:,.0f} histories")
```

```text
flux      worst bin (0,): relative error 0.08, needs ~1,348 histories
spectrum  worst bin (0, 9): relative error 0.27, needs ~14,494 histories
flux map  worst bin (0, 0, 0, 1): relative error 1.00, needs ~200,000 histories
```

## Running until converged

With no particle count, time or target, a run goes on until every scored bin
of every tally passes the checks. Here that is the shell flux alone. ``convergence=`` picks how many checks:
``"loose"`` uses the mean and its error, ``"standard"`` adds the variance of
the variance, which catches an error held down by a few rare large scores, and
``"strict"`` adds the slope of the score distribution's tail.

```python
runs = {}
for level in ("loose", "standard", "strict"):
    runs[level] = make_model([flux]).simulate_transport(convergence=level, seed=1)
    result = runs[level]["flux"]
    print(f"{level:8s} {result.n_histories:>9,} histories  {runs[level].transport_time:6.1f} s  "
          f"shell flux {result.mean[0]:.4e} +/- {result.relative_error[0]:.2%}")
```

```text
loose        3,721 histories     0.1 s  shell flux 2.8789e+00 +/- 6.46%
standard     3,721 histories     0.0 s  shell flux 2.8789e+00 +/- 6.46%
strict      34,641 histories     0.4 s  shell flux 3.3034e+00 +/- 2.07%
```

Every bin is judged on its own, and the run stops only when all of them pass
at once, so a tally with hundreds of bins, like the map, can run far longer
than its slowest bin needs; for those, the precision targets below are the
better stop. Over the strict run the relative error falls as one over the
square root of the histories and the variance of the variance as one over the
histories: the signs of an honest error bar.

```python
history = runs["strict"]["flux"].convergence_history
n = np.array([point.n_histories for point in history])
error = np.array([point.relative_error for point in history])
vov = np.array([point.variance_of_variance for point in history])

fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(n, error, "o-", label="relative error")
ax.loglog(n, vov, "s-", label="variance of the variance")
ax.loglog(n, error[-1] * np.sqrt(n[-1] / n), "k--", lw=0.8, label=r"$1/\sqrt{N}$")
ax.loglog(n, vov[-1] * n[-1] / n, "k:", lw=0.8, label=r"$1/N$")
ax.set_xlabel("histories")
ax.set_title("Shell flux")
ax.legend()
fig.savefig("history.png", dpi=150, bbox_inches="tight")
```

![Relative error and variance of the variance of the shell flux against histories](convergence/history.png)

## Stopping on a precision target

Running until every bin converges wastes time when only one answer matters. A
``ConvergenceTarget`` stops the run once a tally is precise enough: here 1% on
the shell flux. For a mesh, whose total converges long before its outer voxels,
``"bin_relative_error"`` asks that 95% of the scored voxels reach the error.

```python
targets = {
    "shell flux to 1%": yamc.ConvergenceTarget("relative_error", 0.01, tally="flux"),
    "95% of map voxels to 5%": yamc.ConvergenceTarget("bin_relative_error", 0.05, tally="flux map"),
}
for label, target in targets.items():
    run = make_model()
    run.convergence_targets = [target]
    results = run.simulate_transport(seed=1)
    print(f"{label:24s} {results['flux'].n_histories:>9,} histories  {results.transport_time:5.1f} s  "
          f"stopped on {results.stop_reason}")
```

```text
shell flux to 1%           165,176 histories    2.2 s  stopped on convergence_targets
95% of map voxels to 5%  2,903,260 histories   37.8 s  stopped on convergence_targets
```

## Stopping on a time budget

``max_runtime`` caps the wall time in seconds, alone or with targets: the run
ends at whichever comes first, and ``stop_reason`` says which.

```python
run = make_model()
run.convergence_targets = [yamc.ConvergenceTarget("bin_relative_error", 0.01, tally="flux map")]
results = run.simulate_transport(max_runtime=10, seed=1)
print(results.stop_reason, f"{results['flux'].n_histories:,} histories")
```

```text
max_runtime 756,612 histories
```

Each target stopped the run on its own: 1% on the shell flux took 165,000
histories and two seconds, and 95% of the map's voxels to 5% took 2.9 million
and 38 s, the outer corners of the map being the slow part. The time budget
ran 757,000 histories in its 10 s and stopped before the map target.

## Conclusion

- **Read the checks, not just the error.** After 2,000 histories the shell
  flux reported 8% and was 13% low; the large-score tail check was the one
  that said so. ``"loose"`` and ``"standard"`` both stopped at 3,721
  histories with a mean 11% low, inside two of its errors; ``"strict"`` waits
  for the tail too, and stopped at 34,641 histories within 2% of the long run.
- **Run until converged for a few bins, set targets for many.** Every bin must
  pass every check at the same time, so a spectrum or a map can run far longer
  than its worst bin needs. A ``ConvergenceTarget`` stops on the precision that
  matters, and ``worst_bin`` says how many histories a tally's slowest bin
  will want before you start.
- **A time budget caps it all.** ``max_runtime`` with targets stops at
  whichever comes first, and ``stop_reason`` says which.

