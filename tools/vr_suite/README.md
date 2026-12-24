# Weight-window benchmark suite

Concrete shields between a point source and a detector cell, with and without
ducts, for neutrons, photons and a coupled run: the cases issue #27 judges
where weight windows are checked on. `cases.py` builds them, `run.py` runs
them:

```bash
python run.py smoke                                   # every case, briefly, analog
python run.py generate g_offset                       # DeGVR windows, saved once
python run.py run g_offset analog --histories 250000000 --seeds 101 102 103 104
python run.py run g_offset ww --histories 100000 --seeds 2 3 4 5      # default checks
python run.py run g_offset "ww:checks=collision" --histories 100000 --seeds 2 3 4 5
```

`generate --default` makes the windows a user gets without choosing anything,
aimed at the case's tallies, and the arm `wwd` runs them. `generate` alone makes
global windows, which spread particles over the whole model: on `n_iron` they
follow the total flux, which slow neutrons dominate, and rarely score its tally
above 1 MeV, so judge that case by `wwd`.

Every arm of a case uses the same saved windows and seeds, so arms differ only
in how the windows are applied. Results go to `$VR_SUITE_OUT/results.jsonl`
(default `out/`), one line per run with the detector's mean, relative error,
transport time and figure of merit per transport second. `refs.sh` runs the
analog references.

On a shared machine, `interleave.py` compares the arms of a case fairly: it
builds every arm once, cycles the seeds over the arms so changes in load fall
on all of them alike, and scores each run per CPU second rather than per wall
second.

`t_tokamak` is model B of issue #26: a parametric tokamak plasma, a steel first
wall, 1 m of Li4SiO4 blanket and a 20 cm steel vessel following the plasma's
shape, an air hall, and a 3 m concrete bioshield, with a detector cube outside
the wall scoring neutron and photon dose (ICRP-116, AP) from a coupled run.
About eighteen decades of neutron attenuation lie between the plasma and the
detector, so no analog run scores there. `t_tokamak_d25` is the same at 25% of
every density, shallow enough for an analog reference (two runs of 3e6
histories score the photon dose to 20% to 40%). Every run records each tally's
first bin under `tallies`, so both doses are kept.

Two cases come from published speed-up claims, so ours can be set beside them:

- `n_iron` is the size of SINBAD's ISPRA-Fe mock-up: an iron block
  145 x 145 x 130 cm, with a 40 cm disc of U-235 fission neutrons against its
  face. Its tally is the flux above 1 MeV on the axis at 94 cm, what the
  benchmark's threshold detectors see, and the depth He et al. (PHYSOR 2020)
  report a 1049x speed-up over analog at. Below 1 MeV, neutrons stream through
  iron's 24 keV window and the total flux at 94 cm is easy.
- `n_labyrinth` is the Protvino concrete labyrinth (ICSBEP
  ALARM-CF-AIR-LAB-001, case 5A): three concrete walls making a three-leg
  labyrinth in a 1780 x 720 cm hall, with a road plate and a polyethylene plate
  in the middle leg, and a Cf-252 source. The walls are read off its published
  midplane cross-section, to about 10 cm; their height, the floor and roof,
  the source position and the exit detector are this model's own choices. It
  is a streaming test, not the validation benchmark.

Both also have a mesh tally, `global_flux`, and every run of them records the
global figure of merit of He et al., `fomg`: one over the CPU seconds times the
mean over the mesh's bins of the squared relative error, a bin without a score
counting as 100%.

Two cases are one geometry built twice, 150 cm of concrete with a 10 cm square
dogleg duct: `n_dogleg_solids` from solids and `n_dogleg_mesh` as a tet mesh. All
faces are flat, so the mesh is exact and the two must give the same answer; any
difference in cost is the tracking's.

Four cases widen the materials and targets:

- `n_water`: 14.1 MeV neutrons through 100 cm of water, where they thermalise.
- `g_tungsten`: 1.25 MeV photons through 10 cm of tungsten, high-Z, where
  photons attenuate fast.
- `c_steel_water`: a coupled run through 80 cm of alternating 10 cm layers of
  steel and water, a fusion-like shield, with the neutron and photon flux
  behind it.
- `n_two_detectors`: the neutron offset duct with a second detector behind
  solid concrete, 50 cm from the duct's exit: windows for two targets at once,
  one easy and one hard. Runs record every detector's figure of merit under
  `fom_tallies`, so windows for several targets can be judged by the one they
  serve worst.

The steel, here and in the tokamak, is ITER's 316L(N)-IG (`cases.STEEL`):
the alloying elements at the middle of their specified ranges and the
impurities at their limits, as activation studies take them. Its 0.05 wt%
cobalt matters for shutdown dose: Co59(n,g) makes Co60, the 5.3 year emitter
of 1.17 and 1.33 MeV gammas behind much of a fusion machine's long-term dose.
The PNNL compendium's 316, which the suite used before, has nickel but no
cobalt: behind 40 cm of it, after a year's irradiation, Co60 (from Ni60(n,p))
gave under 1% of the dose a day after shutdown.

Two cases are shutdown doses (N1S): the source's neutrons activate the
shield, and the detector scores the photon dose (ICRP-116, AP) of its decay
photons, binned by emitter. Each run's figure is that dose time-corrected for
two years at 1e14 n/s and the case's cooling time; runs also record it after
1 day, 10^6 s, 1 year and 10 years under `doses`. Which emitters give it
(analog, 2e7 to 4e7 histories):

| Cooling | `d_steel` | `d_steel_water` |
|---|---|---|
| 1 day | Co58 33%, Co60 25%, Mn54 21%, Fe59 9%, Ta182 5% | Co58 47%, Mn54 20%, Co60 13%, Ta182 10% |
| 10^6 s | Co58 33%, Co60 28%, Mn54 23%, Fe59 9%, Ta182 5% | Co58 47%, Mn54 22%, Co60 15%, Ta182 10% |
| 1 year | Co60 67%, Mn54 29%, Co58 3% | Co60 50%, Mn54 39%, Co58 6%, Ta182 5% |
| 10 years | Co60 100% | Co60 100% |

- `d_steel`: 40 cm of solid steel, judged at 10^6 s (11.6 days), the time
  ITER quotes shutdown dose rates at, when Co58, Co60 and Mn54 all count. The
  automatic windows' decay-photon half is weakest here (#124).
- `d_steel_water`: 40 cm of alternating 10 cm layers of steel and water,
  judged at a year, when Co60 leads. The automatic windows aim at the decay
  photons of every emitter in proportion to its dose at the moment it is
  made, whatever its half-life, so here they also serve emitters that have
  decayed by then.

## Before merging a change to weight windows

CI checks that windows give the right answers, and on a few shallow cases that
they beat an analog run. It cannot see windows getting worse on a deep shield:
that takes minutes per run. So run the suite on a build of main and on a build
of the change, each with its own output folder, and put both sets of numbers in
the pull request:

```bash
export VR_SUITE_OUT=out_main_g1         # out_change_g1 with the other build
python run.py generate CASE --default --seed 1
python run.py run CASE wwd --seconds 45 --seeds 1 2 3 4
```

- Repeat it with at least three generation seeds (`--seed 2`, `--seed 3`, each
  in its own folder). Windows made from different seeds can differ more than
  the change does: on the full-density tokamak, the particles tracked per
  history have varied by a factor of over 100 between generations.
- Compare the means as well as the figures of merit. Windows that miss a
  detector's dose can report a small error on a wrong answer.
- Leave the machine otherwise idle, or use `interleave.py`: the figure of merit
  is per wall second.
- A change to how windows are generated needs `t_tokamak` as well as the
  shallower cases, with enough generation histories (`--histories`) for its
  depth.
