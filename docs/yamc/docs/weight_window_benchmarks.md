# Weight-window benchmarks

YAMC's automatic weight windows are tuned and checked on a suite of shielding
problems kept in the repository, in
[`tools/vr_suite`](https://github.com/fusion-energy/yamc-and-yani/tree/main/tools/vr_suite).
Every change to how windows are generated or applied is run on it against the
current defaults and against analog transport, and a change goes in only if
the suite says it helps. When the [weight windows](weight_windows.md) page
quotes a speed-up "over the benchmark suite", these are the cases.

The suite is only as good as the problems in it. If you have a geometry where
weight windows matter to you, [add it](#add-your-geometry).

## The cases

Most cases are one shield between a point source and a detector: a slab of
the shield material 120 cm wide, the source 20 cm in front of it and a 20 cm
detector cube 10 cm behind it, scoring the flux. Ducts are 5 cm in radius:
straight on the source axis, offset 25 cm from it (no line of sight), or a
dogleg (on axis for the first half, then offset). Neutron sources are
14.1 MeV, photon sources 1.25 MeV.

| Case | Particles | Shield | What it tests |
|---|---|---|---|
| `n_solid_v10`, `_v20`, `_v40` | neutrons | 150 cm concrete | deep penetration, at 10, 20 and 40 cm window voxels |
| `n_straight` | neutrons | 150 cm concrete, straight duct | streaming in line of sight |
| `n_offset` | neutrons | 150 cm concrete, offset duct | streaming the source cannot see |
| `n_dogleg` | neutrons | 150 cm concrete, dogleg duct | streaming round a bend |
| `g_solid` | photons | 90 cm concrete | photon deep penetration |
| `g_offset`, `g_dogleg` | photons | 90 cm concrete with a duct | photon streaming |
| `c_offset` | neutrons and photons | 150 cm concrete, offset duct | the prompt photons behind a duct, from neutrons |
| `n_water` | neutrons | 100 cm water | neutrons that thermalise |
| `g_tungsten` | photons | 10 cm tungsten | high-Z, where photons attenuate fast |
| `c_steel_water` | neutrons and photons | 80 cm of 10 cm steel and water layers | a fusion-like shield and its capture photons |
| `d_steel` | neutrons, then decay photons | 40 cm steel | shutdown dose (N1S) at 10^6 s, when Co58, Co60 and Mn54 all count |
| `d_steel_water` | neutrons, then decay photons | 40 cm of steel and water layers | shutdown dose a year after shutdown, when Co60 leads |
| `n_two_detectors` | neutrons | the offset duct, and a second detector behind solid concrete | windows for two targets, one easy and one hard |
| `n_iron` | neutrons | an iron block the size of SINBAD's ISPRA-Fe mock-up | the flux above 1 MeV at 94 cm, where He et al. (PHYSOR 2020) report a 1049x speed-up over analog |
| `n_labyrinth` | neutrons | the Protvino concrete labyrinth (ICSBEP ALARM-CF-AIR-LAB-001, case 5A) | streaming through three legs, and a global mesh tally |
| `t_tokamak` | neutrons and photons | a parametric tokamak: plasma, first wall, 1 m of blanket, vessel, hall and a 3 m concrete bioshield | dose outside the bioshield, about eighteen decades below the plasma |
| `t_tokamak_d25` | neutrons and photons | the same at 25% of every density | the same path, shallow enough for an analog reference |

The steel is ITER's 316L(N)-IG with its impurities at their limits, including
0.05 wt% cobalt, which makes the Co60 behind much of a fusion machine's
long-term shutdown dose. The suite's
[README](https://github.com/fusion-energy/yamc-and-yani/blob/main/tools/vr_suite/README.md)
describes each case in full, with which emitters give the shutdown doses.

## Running it

From `tools/vr_suite`:

```bash
python run.py smoke                                   # every case, briefly, analog
python run.py generate g_offset                       # windows on the case's mesh, saved once
python run.py run g_offset analog --histories 250000000 --seeds 101 102 103 104
python run.py run g_offset ww --histories 100000 --seeds 2 3 4 5
python run.py run g_offset "ww:checks=collision" --histories 100000 --seeds 2 3 4 5
python interleave.py g_offset --arms analog ww --seconds 15 --seeds 21 22 23 24
```

`run.py` writes one JSON line per run to `out/results.jsonl` (or
`$VR_SUITE_OUT`): the detector's mean, relative error, time and figure of
merit. `interleave.py` is the one to use on a shared machine: it builds every
arm once and cycles the seeds over the arms, so a change in load falls on all
of them alike, and scores each run per CPU second. `refs.sh` runs the analog
references.

## How arms are compared

- **Figure of merit per CPU second**, `1 / (R^2 T)` for the detector's
  relative error `R` after `T` CPU seconds, so runs on different numbers of
  threads, and on a loaded machine, compare. `n_iron` and `n_labyrinth` also
  record the global figure of merit of He et al. over their mesh tallies, a
  bin without a score counting as 100%.
- **Several generations.** Window generation is bounded in time, so two
  generations of the same windows differ, and in the hardest cases by more
  than most changes being judged. An arm is generated with at least two
  seeds and run with three or more seeds on each, and its figures of merit
  are pooled.
- **Heavy tails.** Behind the offset ducts a single history can carry most of
  a run's score. Runs record the variance of the variance; where it is high,
  a figure of merit says little, and those cases need many more runs to judge
  anything.

## Results

The default windows, `model.generate_weight_windows()` given only a seed and a
15 minute `max_runtime`, against analog transport, on the transport and
window code of 14 December 2026:
figures of merit per CPU second from three runs of 60 s on 16 threads on
each of two generations, pooled per generation. The ranges are over the
generations, and generation is in CPU seconds.

| Case | Analog | Default windows | Speed-up | Generation, CPU s |
|---|---|---|---|---|
| `g_solid` | 0.15 | 474 to 506 | 3300x to 3500x | 61 to 73 |
| `g_tungsten` | 0.79 | 656 to 731 | 830x to 930x | 89 to 91 |
| `n_solid_v10` | 0.14 | 150 to 173 | 1100x to 1200x | 169 to 336 |
| `n_water` | 0.93 | 303 to 363 | 330x to 390x | 256 to 260 |
| `c_steel_water`, neutron detector | 0.10 | 80 | 780x | 568 to 606 |
| `c_steel_water`, photon detector | 0.33 | 55 to 57 | 170x | (the same generations) |
| `g_dogleg` | 2.9 | 211 to 295 | 74x to 100x | 87 to 169 |
| `n_dogleg` | 1.1 | 38 to 40 | 34x to 35x | 190 to 215 |
| `g_offset` | 2.5 | 465 to 536 | 190x to 220x | 133 to 165 |
| `n_offset` | 0.95 | 17 to 18 | 18x to 19x | 173 to 237 |
| `n_straight` | 52 | 88 to 89 | 1.7x | 327 to 331 |
| `c_offset`, photon detector | 0.54 | 15 to 17 | 27x to 31x | 849 to 861 |
| `c_offset`, neutron detector | 0.34 | 8.6 to 11 | 25x to 33x | (the same generations) |
| `n_two_detectors`, behind the duct | 0.88 | 8.0 to 8.3 | 9.1x to 9.4x | 397 to 503 |
| `n_two_detectors`, behind solid concrete | 0.13 | 99 to 105 | 790x to 830x | (the same generations) |
| `n_iron`, at 54 cm | 0.11 | 1.6 to 2.2 | 14x to 19x | 248 to 251 |
| `n_iron`, at 94 cm | unconverged | 0.015 to 0.032 | | (the same generations) |
| `n_labyrinth` | one score | 6.9 to 7.0 | | 5080 to 5105 |
| `d_steel` | 0.080 | 7.5 to 8.8 | 94x to 110x | 5153 to 8220 |
| `d_steel_water` | 0.23 | 23 to 32 | 100x to 140x | 6380 to 8493 |

The windows' means agree with analog wherever both are measured. The two
furthest apart were checked with more runs. At `c_steel_water`'s photon
detector, 39 analog runs put the windows 0.7% to 1.4% high, at most 1.5
standard deviations. At `g_solid`, 120 analog runs put them 1.3% to 1.5% low,
at most 1.8 standard deviations, with or without the scatter aim, the
direction lobes or windows blended between voxels. The tokamaks are not in
this run.

`n_iron` was rerun on the code of 20 December 2026 with the default windows: two
generations, each of about 310 CPU s on 16 threads, then three runs of 120 s
on 16 threads on each. The figures of merit per CPU second were 4.9 and 6.5
at 54 cm (52x and 70x analog's 0.094) and 0.41 and 0.37 at 94 cm, where three
analog runs of 1,900 CPU s each scored one history between them. A 1% result
at 94 cm takes about 26,000 CPU s, against 310,000 in the table's run. The
generation stops after about 25 s whatever its `max_runtime`, and its
importance pass never scores the detectors at 74 cm and deeper
(`importance_unreached`). Generations that did score them gained little for
what they cost:

| Generation | CPU s | 54 cm | 94 cm |
|---|---|---|---|
| default (`max_runtime`, 15 minutes) | 310 | 4.9, 6.5 | 0.41, 0.37 |
| `total_particles=4e6` | 1,500 to 1,800 | 4.1, 3.8 | 0.63, 0.58 |
| finer groups above 1 MeV, `total_particles=4e6` | 3,700 to 4,000 | 6.5, 6.6 | 0.84, 0.82 |
| probe given its whole share of the 15 minutes (an experiment, not an option) | 12,400 | 5.5, 5.6 | 0.71, 0.94 |

The finer groups were `energy_bins=[1e-5, 1e5, 1e6, 1.5e6, 2e6, 3e6, 4.5e6,
7e6, 1e7, 2e7]` with `importance=True`. Windows aimed at the 94 cm detector
alone did best at 54 cm (8.0 and 9.0) but were heavy-tailed at 94 cm, with a
variance of the variance of up to 0.8.

A straight duct is the case analog transport already does well: the particles
that matter fly straight down it. There a 1% answer takes analog about 190 CPU
seconds, less than generating windows does.

The coupled offset duct remains the most heavy-tailed case: over three runs
the variance of the variance reaches 0.24 at its photon detector and 0.22 at
its neutron one, so its figures of merit are rough.

At 94 cm in the iron block the analog runs have a relative error of 0.52 and
a variance of the variance of 1, too few scores for a figure of merit. The
windows' runs reach 0.10 to 0.16 there.

In the labyrinth analog transport scored once in 48 CPU minutes. Both
generations of windows score, and they agree (1.494e-6 and 1.468e-6, each
±0.7%). Generation takes about 5,100 CPU seconds, under six minutes on 16
threads, and the global mesh tally scores in every one of its 3,204 bins,
where analog leaves about 690 unscored.

The two shutdown dose cases spend most of their time generating: windows for
the neutrons and then for the decay photons, 5,200 to 8,500 CPU seconds, at
most nine minutes on 16 threads.

## Add your geometry

If you have a problem where variance reduction matters to you (a penetration
through a shield, a gap between blanket modules, a port plug, a bioshield
labyrinth, a shutdown dose behind a cryostat), it is welcome in the suite.
Once it is a case, every change to the automatic windows is judged on it, so
they get better at problems like yours, and a change that would make them
worse there does not go in.

[Open an issue](https://github.com/fusion-energy/yamc-and-yani/issues/new)
with:

- **The geometry**: a YAMC script, a STEP file (YAMC meshes CAD itself, see
  [CAD geometry](geometry.md#cad-geometry)), a tet mesh, or drawings with
  dimensions we can build it from. A simplified model that keeps the part
  that makes the problem hard (the duct, the gap, the depth) is often better
  than the full one: a case should run in minutes.
- **The materials** and their compositions, or names from the
  [PNNL compendium](pnnl_materials.md).
- **The source**: particle, energy spectrum, position and direction.
- **What you want to know**: the tally (a flux, a dose, a heating, a
  shutdown dose and its cooling time) and where.
- **Any reference you have**: a measurement, an analog run, or the speed-up
  another code or method (FW-CADIS, say) gave you.

Say also whether the model can be public: cases live in the repository, so
only geometry you are free to share can go in. A model that cannot be shared
can often be turned into a generic one with the same difficulty.
