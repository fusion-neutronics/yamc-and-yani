# Weight-window benchmarks

YAMC's automatic weight windows are tuned and checked on a suite of shielding
problems kept in the repository, in
[`tools/vr_suite`](https://github.com/fusion-neutronics/yamc-and-yani/tree/main/tools/vr_suite).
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
[README](https://github.com/fusion-neutronics/yamc-and-yani/blob/main/tools/vr_suite/README.md)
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
15 minute `max_runtime`, against analog transport, on commit `7bede9c`:
figures of merit per CPU second from three runs of 30 s on 16 threads on
each of two generations, pooled per generation. The ranges are over the
generations, and generation is in CPU seconds.

| Case | Analog | Default windows | Speed-up | Generation, CPU s |
|---|---|---|---|---|
| `g_solid` | 0.026 | 38 to 49 | 1500x to 1900x | 481 to 560 |
| `g_tungsten` | 0.14 | 87 to 94 | 640x to 690x | 827 to 1090 |
| `n_solid_v10` | 0.15 | 166 to 179 | 1100x to 1200x | 249 to 276 |
| `n_water` | 0.91 | 336 to 356 | 370x to 390x | 422 to 434 |
| `c_steel_water` | 0.12 | 27 to 29 | 230x to 240x | 2344 to 3028 |
| `g_dogleg` | 0.56 | 35 to 43 | 62x to 76x | 519 to 1245 |
| `n_dogleg` | 1.1 | 37 to 42 | 34x to 38x | 341 to 812 |
| `g_offset` | 0.43 | 6.7 to 6.9 | 16x | 1211 to 1392 |
| `n_offset` | 0.91 | 5.4 to 5.6 | 6x | 741 to 982 |
| `n_straight` | 47 | 75 to 83 | 1.6x to 1.8x | 583 to 596 |
| `c_offset`, photon detector | 0.15 | 0.78 to 1.2 | 5x to 8x | 4825 to 6053 |
| `c_offset`, neutron detector | 0.11 | 1.7 to 2.0 | 15x to 18x | (the same generations) |
| `n_labyrinth` | no score | 6.6 to 6.8 | | 7494 to 8395 |

The means agree with analog within its error, every case within 1.2
standard deviations. The shutdown dose case, `d_steel`, is not in this run.

A straight duct is the case analog transport already does well: the particles
that matter fly straight down it. There a 1% answer takes analog about 210 CPU
seconds, less than generating windows does.

The coupled offset duct's photon detector is still the weak point. Its runs
are heavy-tailed (a variance of the variance up to 0.58 over three runs), and
`results.diagnose()` finds most of its second moment coming from roulette
survivors in a few window bins (`scores_from_roulette_survivors`). Its
figures of merit say little beyond the order of magnitude.

In the labyrinth analog transport scored nothing in 16 CPU minutes. Both
generations of windows score, and they agree (1.509e-6 and 1.505e-6, each
±1.0%). Its generation takes 8 to 9 of the 15 minutes allowed, and its global mesh
tally still has bins deep in the labyrinth whose variance of the variance is
above 0.1 (`tally_undersampled`).

## Add your geometry

If you have a problem where variance reduction matters to you (a penetration
through a shield, a gap between blanket modules, a port plug, a bioshield
labyrinth, a shutdown dose behind a cryostat), it is welcome in the suite.
Once it is a case, every change to the automatic windows is judged on it, so
they get better at problems like yours, and a change that would make them
worse there does not go in.

[Open an issue](https://github.com/fusion-neutronics/yamc-and-yani/issues/new)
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
