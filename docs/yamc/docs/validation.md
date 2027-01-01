# Validation

yamc is checked against OpenMC on the same models with the same nuclear data,
and against measurement where an open benchmark exists. Each release's results
are graded and published, and every result can be inspected, plotted against
its references, on the verification and validation site:

**[The verification and validation site](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/)**,
built from [the benchmarks repository](https://github.com/fusion-energy/yamc-and-yani-verification-and-validation)
and the records attached to each release.

The models, OpenMC's results and the grading live in that repository; the code
that builds each model in yamc is this repository's `vv/`, so a change to
yamc's API is checked against the benchmarks in the same pull request.

## What is covered

| benchmark | what it tests | compared with |
| --- | --- | --- |
| [Neutron sphere](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/neutron/sphere.html), [broomstick](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/neutron/broomstick.html) | neutron transport, nuclide by nuclide, flux and reaction-rate spectra | OpenMC |
| [Photon sphere](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/photon/sphere.html), [broomstick](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/photon/broomstick.html) | photon transport, element by element | OpenMC |
| [Secondary-photon sphere](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/secondary-photon/sphere.html), [broomstick](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/secondary-photon/broomstick.html) | photons made by neutron reactions | OpenMC |
| [Decay-photon sphere](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/decay-photon/sphere.html), [broomstick](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/decay-photon/broomstick.html) | decay photon transport | OpenMC |
| [Multimaterial slab](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/neutron/multimaterial-slab.html), [tokamak](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/neutron/tokamak.html) | geometry, several materials, cell tallies | OpenMC |
| [Tokamak plasma](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/neutron/tokamak-plasma.html), [stellarator plasma](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/neutron/stellarator-plasma.html) | plasma source: shape, densities, temperatures, neutron energies | OpenMC |
| [Flux-driven](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/transmutation/material-flux-spectrum.html) and [transport-coupled depletion](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/transmutation/material-reaction-rate.html) | transmutation | OpenMC |
| [OKTAVIAN aluminium](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/oktavian/al27.html) and [manganese](https://fusion-energy.github.io/yamc-and-yani-verification-and-validation/benchmarks/oktavian/mn55.html) spheres | leakage spectra from a 14 MeV source | measurement |

A transport result is graded by χ² per bin against OpenMC's, with both codes'
statistical uncertainties, so the same bands hold at any particle count:
Excellent up to 1.5, Good up to 3, Fair up to 5, Poor beyond. A depletion
result is graded by the largest relative difference in a nuclide density. The
site marks every result whose grade moved since the release before.

## What is not covered yet

- **No graded numbers are published yet.** OpenMC's reference results are
  being regenerated for the current model definitions; until they are, the
  site lists yamc's results without a grade.
- **OKTAVIAN is shown, not graded**: the measured neutron uncertainties are
  counting statistics only.
- **Photon results** may differ in fluorescence lines where the two codes treat
  electrons differently.

If you know of an open, reproducible benchmark that is not covered,
[raise an issue](https://github.com/fusion-energy/yamc-and-yani/issues).

## Reproducing it

From a checkout of this repository, with yamc built or installed:

```bash
python vv plan --models neutron/sphere --libraries endf-b8.1 --codes yamc-cpu
```

```bash
VV_ITEMS=Fe56 python vv run --models neutron/sphere --libraries endf-b8.1 --codes yamc-cpu
```

`vv plan` says what a run would do and what is already recorded, and `vv run`
runs it. The release check, `python vv run --release-check yamc-cpu@<commit>`,
grades every result and compares each grade with the newest release's. See
`vv/README.md`.
