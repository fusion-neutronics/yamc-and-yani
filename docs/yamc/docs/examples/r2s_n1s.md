# Do the one-step and two-step decay photon methods agree, and does a DD campaign matter?

A steel port plug, 60 cm across and 1 m long, faces a D-T neutron source
30 cm from its front end for a year. Once the source is off, how much dose is
there beside its front end and beside its back end, an hour to a year later?
yamc computes shutdown dose two ways: the one-step method (N1S), which
transports the decay photons in the same run as the neutrons, and the rigorous
two-step method (R2S), which solves each region's inventory and then
transports its photons. Do they agree, how fine must the R2S regions be, and
what does a D-D campaign before the D-T one add?

**Uses:** ``simulate_decay_photons()`` with ``method="n1s"`` and
``method="r2s"``, R2S on cells and on a mesh,
``generate_weight_windows(schedule=...)``, a schedule with D-D and D-T
pulses, the dose split by radionuclide, and its nuclear-data uncertainty
(``data_uncertainty``)
([Simulate decay photons](../simulate_decay_photons.md)).

## The plug

The plug is a cylinder of SS316 along z, from 0 to 100 cm, in a void room
2 m in radius, with the source 30 cm in front of it. The dose is the photon
dose for a front-on exposure (ICRP-116, ``"AP"``) on a cylindrical mesh around
the plug, 10 to 20 cm out from its side in ten 10 cm rings along it: where a
worker's hands and body would be. The first ring is beside the front end, the
last beside the back end.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"
yamc.transmutation_decay_data = "endf-b8.1"
yamc.transmutation_reactions = "endf-b8.1"
yamc.transmutation_fission_yields = "endf-b8.1"

steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")
plug_region = (
    yamc.Plane(axis="z", offset=0.0).above & yamc.Plane(axis="z", offset=100.0).below
    & yamc.Cylinder(axis="z", radius=30.0).below
)
room = yamc.Sphere(radius=200.0, boundary="vacuum")
plug = yamc.Cell(region=plug_region, material=steel, name="plug", volume=np.pi * 30.0**2 * 100.0)
geometry = yamc.Geometry([plug, yamc.Cell(region=~plug_region & room.below, name="room")])
dt = yamc.NeutronSource(position=(0.0, 0.0, -30.0))
model = yamc.Model(geometry=geometry, source=dt, verbose=[])

rings = yamc.RegularCylindricalMesh(r_bounds=(40.0, 50.0), z_bounds=(0.0, 100.0), shape=(1, 1, 10))
dose_tally = yamc.Tally(
    scores=["flux"], name="dose", mesh=rings, particle="photon", dose_coefficients=("photon", "AP")
)
tallies = [dose_tally]
along = np.arange(5.0, 100.0, 10.0)  # the middle of each ring, cm from the front end
```

## A year of D-T

A year at 1e16 neutrons a second, then cooling observed at five times from an
hour to a year:

```python
cooling = [(1, "h"), (1, "d"), (7, "d"), (30, "d"), (365, "d")]
steps: list[yamc.Pulse | yamc.Cooldown] = [yamc.Pulse(rate=1e16, duration=(365, "d"))]
elapsed = 0.0
for value, unit in cooling:
    seconds = value * {"h": 3600, "d": 86400}[unit]
    steps.append(yamc.Cooldown(duration=seconds - elapsed))
    elapsed = seconds
schedule = yamc.PulseSchedule(steps)
labels = ["1 hour", "1 day", "1 week", "1 month", "1 year"]
```

The same model and schedule go to each method. R2S runs with the plug as one
region, with ten 10 cm slices along it, and with 720 voxels 10 by 10 by 5 cm,
each region the source of its own photons. The back of the plug is a metre of
steel from the source, so N1S runs under weight windows made for this
schedule, which send more of its histories there:

```python
slices = yamc.RegularRectangularMesh(lower_left=[-30, -30, 0], upper_right=[30, 30, 100], shape=[1, 1, 10])
voxels = yamc.RegularRectangularMesh(lower_left=[-30, -30, 0], upper_right=[30, 30, 100], shape=[6, 6, 20])
windows = model.generate_weight_windows(schedule=schedule, tallies=tallies, max_runtime=(3, "min"))
model.variance_reduction = windows
n1s = yamc.simulate_decay_photons(model, schedule, tallies=tallies, total_particles=2_000_000)
model.variance_reduction = None  # R2S runs analog here
runs = {
    "N1S": n1s,
    "R2S, whole plug": yamc.simulate_decay_photons(
        model, schedule, tallies=tallies, total_particles=2_000_000, method="r2s"
    ),
    "R2S, 10 slices": yamc.simulate_decay_photons(
        model, schedule, tallies=tallies, total_particles=2_000_000, method="r2s", mesh=slices
    ),
    "R2S, 720 voxels": yamc.simulate_decay_photons(
        model, schedule, tallies=tallies, total_particles=2_000_000, method="r2s", mesh=voxels
    ),
}
print(f"{'':>23}" + "".join(f"{label:>20}" for label in labels))
for name, dose in runs.items():
    rates = dose["dose"].to("uSv/h")
    for where, ring in (("front", 0), ("back", -1)):
        cells = "".join(
            f"{rates.mean[step][ring]:>11.3g} +/-{rates.standard_deviation[step][ring] / rates.mean[step][ring]:5.1%}"
            for step in range(1, len(labels) + 1)
        )
        print(f"{name:>17} {where:>5}{cells}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained", sharey=True)
for ax, step in zip(axes, (2, 4)):
    for name, dose in runs.items():
        rates = dose["dose"].to("uSv/h")
        ax.errorbar(along, rates.mean[step], yerr=rates.standard_deviation[step], label=name, capsize=2)
    ax.set_yscale("log")
    ax.set_xlabel("distance along the plug from its front end [cm]")
    ax.set_title(f"{labels[step - 1]} after shutdown")
axes[0].set_ylabel("photon dose beside the plug [µSv/h]")
axes[0].legend()
fig.savefig("dose_along.png", dpi=100)
```

```text
                                     1 hour               1 day              1 week             1 month              1 year
              N1S front   1.06e+07 +/- 1.1%   3.73e+06 +/- 1.8%   3.42e+06 +/- 1.8%   2.88e+06 +/- 1.8%   6.16e+05 +/- 1.8%
              N1S  back   1.13e+05 +/- 8.6%    3.7e+04 +/-16.8%   3.16e+04 +/-13.4%    2.6e+04 +/-13.0%   6.02e+03 +/-12.4%
  R2S, whole plug front   4.09e+06 +/- 1.2%   1.41e+06 +/- 1.4%   1.29e+06 +/- 1.4%   1.08e+06 +/- 1.4%   2.28e+05 +/- 1.9%
  R2S, whole plug  back   4.16e+06 +/- 1.2%   1.49e+06 +/- 1.4%   1.36e+06 +/- 1.4%   1.14e+06 +/- 1.4%   2.38e+05 +/- 1.8%
   R2S, 10 slices front    1.5e+07 +/- 0.6%    5.5e+06 +/- 0.7%      5e+06 +/- 0.7%   4.21e+06 +/- 0.7%   8.88e+05 +/- 0.9%
   R2S, 10 slices  back   1.66e+05 +/- 5.8%   5.18e+04 +/- 7.3%   4.88e+04 +/- 7.2%   4.03e+04 +/- 7.4%   9.22e+03 +/- 9.1%
  R2S, 720 voxels front   1.19e+07 +/- 0.7%   4.35e+06 +/- 0.8%   3.98e+06 +/- 0.8%   3.37e+06 +/- 0.8%   7.02e+05 +/- 1.1%
  R2S, 720 voxels  back    1.4e+05 +/- 6.4%   4.16e+04 +/- 7.9%   3.96e+04 +/- 8.0%   3.52e+04 +/- 7.9%   6.27e+03 +/-10.9%
```

![Dose beside the plug along its length, a day and a month after shutdown, by each method](r2s_n1s/dose_along.png)

The radionuclides behind the dose beside the front end, an hour and a month
after shutdown, from N1S:

```python
by_nuclide = runs["N1S"]["dose"].by_nuclide
for step, label in ((1, "1 hour"), (4, "1 month")):
    share = {nuclide: rows[step][0] for nuclide, rows in by_nuclide.items()}
    total = sum(share.values())
    largest = sorted(share.items(), key=lambda kv: -kv[1])[:4]
    print(f"{label:>8}: " + ", ".join(f"{nuclide} {value / total:.0%}" for nuclide, value in largest))
```

```text
  1 hour: Mn56 64%, Co58 22%, Mn54 9%, Ni57 2%
 1 month: Co58 61%, Mn54 32%, Co60 4%, Co57 2%
```

## Six months of D-D first

Before its D-T year, the machine runs six months on deuterium, at 1e14
neutrons a second of 2.45 MeV, then waits a month. A pulse carries its own
source, so the D-D pulse names it. N1S takes a schedule with two sources in
one run:

```python
dd = yamc.NeutronSource(
    position=(0.0, 0.0, -30.0),
    energy=yamc.sources.fusion_neutron_spectrum(ion_temp=10000.0, reactants="DD"),
)
both = yamc.PulseSchedule(
    [yamc.Pulse(source=dd, rate=1e14, duration=(182, "d")), yamc.Cooldown(duration=(30, "d"))] + steps
)
model.variance_reduction = model.generate_weight_windows(schedule=both, tallies=tallies, max_runtime=(3, "min"))
with_dd = yamc.simulate_decay_photons(model, both, tallies=tallies, total_particles=2_000_000)
after = with_dd["dose"].to("uSv/h").mean
before = runs["N1S"]["dose"].to("uSv/h").mean
for where, ring in (("front", 0), ("back", -1)):
    print(
        f"{where:>5}: with D-D first / D-T alone = "
        + ", ".join(f"{label} {after[step + 2][ring] / before[step][ring]:.3f}" for step, label in enumerate(labels, 1))
    )
```

```text
front: with D-D first / D-T alone = 1 hour 1.019, 1 day 1.030, 1 week 1.030, 1 month 1.031, 1 year 1.048
 back: with D-D first / D-T alone = 1 hour 0.963, 1 day 0.936, 1 week 1.016, 1 month 1.039, 1 year 0.961
```

The ratios scatter about one by the statistical errors of the two runs, so
they show no effect of the D-D months. Run on its own, with the D-T year as
cooling, the D-D pulse gives about 0.01% of the dose beside the front end from
a day after shutdown on.

## How far can the nuclear data move the dose?

The errors above are the transport's alone. The activation cross sections
that make the emitters, their half-lives and their photon yields are
uncertain too. ``data_uncertainty`` draws them, sixteen replicas here, in the
same N1S run under the same windows:

```python
model.variance_reduction = windows
uncertain = yamc.simulate_decay_photons(
    model, schedule, tallies=tallies, total_particles=1_000_000,
    data_uncertainty=yamc.DataUncertainty(seed=1, samples=16),
)["dose"].to("uSv/h")
data_standard_deviation, info = uncertain.data_standard_deviation, uncertain.data_uncertainty_info
assert data_standard_deviation is not None and info is not None  # None without data_uncertainty
print(f"{'':>6}" + "".join(f"{label:>26}" for label in labels))
for where, ring in (("front", 0), ("back", -1)):
    row = ""
    for step in range(1, len(labels) + 1):
        mean = uncertain.mean[step][ring]
        statistical = uncertain.standard_deviation[step][ring] / mean
        data = data_standard_deviation[step][ring] / mean
        row += f"{mean:>10.3g} ±{statistical:5.1%} ±{data:5.1%}"
    print(f"{where:>6}{row}")
print("drawn:", ", ".join(info["sources"]))
```

```text
                          1 hour                     1 day                    1 week                   1 month                    1 year
 front  1.06e+07 ± 1.5% ± 2.3%   3.8e+06 ± 2.4% ± 2.1%  3.46e+06 ± 2.4% ± 2.1%  2.92e+06 ± 2.3% ± 2.1%  6.36e+05 ± 2.5% ± 2.2%
  back  9.82e+04 ± 9.4% ± 3.5%  3.07e+04 ±17.9% ± 2.9%   2.9e+04 ±17.9% ± 2.9%  2.46e+04 ±17.3% ± 3.0%  5.67e+03 ±15.4% ± 3.7%
drawn: cross_sections, half_life, decay_photon_lines
```

Each dose carries its statistical error first and its nuclear-data one
second. The cross sections, half-lives and photon yields move the dose by 2 to 4%,
from an hour to a year after shutdown. Beside the front end that is as much
as the transport's own error after a million histories; beside the back end,
behind a metre of steel, the transport's error is still four times larger.
Both are small next to what the choice of method and of R2S regions moves
it by above. Sixteen replicas give each nuclear-data sigma to about a fifth
of itself, which is enough to say it is a few per cent. The decay branching
ratios are held at their evaluated values (``data_uncertainty_info`` lists
what was not drawn). R2S takes ``data_uncertainty`` the same way, on cells
or on a mesh.

## What it shows

- **R2S is only as good as its regions.** With the plug as one region, its
  activity is spread evenly through a metre of steel: the dose beside the
  front end comes out at 0.38 of N1S's and the dose beside the back at 37
  times, the same at both ends because the source is the same everywhere.
  Ten slices along the plug get the fall along it but spread each slice's
  activity evenly across its 60 cm width, out towards the side the dose is
  scored beside, so they read 1.4 times N1S at the front. With 720 voxels,
  10 by 10 by 5 cm, R2S comes within 12 to 17% of N1S at the front, and at
  the back reads 1.1 to 1.35 times it, where N1S itself carries 9 to 17%.
- **N1S needs no regions.** It follows each neutron's activation where it
  happens, so its answer is the one R2S approaches as its mesh is refined; on
  this plug the windows made for the schedule bring the back of the plug,
  a metre of steel from the source, to 9 to 17% from 2 million histories.
- **Mn56 then cobalt and manganese.** An hour after shutdown two thirds of
  the dose beside the front end is Mn56 (2.6 h), from Fe56(n,p); a month
  after, Co58 from Ni58(n,p) and Mn54 from Fe54(n,p) give nine tenths of it.
- **Six months of D-D first makes no difference here.** Its fluence is a
  two-hundredth of the D-T year's, its neutrons are below or near the
  thresholds of the reactions that make Mn56, Mn54 and Co58, and what it makes
  decays through the D-T year.

## Conclusion

The two methods agree once R2S's regions are fine enough to follow the
activation: here 10 cm across and 5 cm along a 1 m plug brings it within
about 15% at the front, while coarser regions are off by 40% to a factor of
37, either way, depending on where they move the activity relative to where
the dose is scored. When the dose is wanted near a part whose activation
varies steeply, N1S gives it without choosing a mesh; R2S is the choice where
the activated inventory itself is wanted, or the decay photons must be
transported in a different geometry from the one that was irradiated. The
nuclear data move the dose by a few per cent here, less than the methods and
meshes can; it is the activation geometry, not the data, that needs care.

