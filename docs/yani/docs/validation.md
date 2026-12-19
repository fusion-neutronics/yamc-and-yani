# Validation

YANI is run against every open, reproducible benchmark we have found. Each
release's results are graded against the measurements and against FISPACT-II's
published results for the same cases, and every case can be inspected, plotted
against its references, on the verification and validation site:

**[The verification and validation site](https://fusion-neutronics.github.io/yamc-and-yani-verification-and-validation/)**,
built from [the benchmarks repository](https://github.com/fusion-neutronics/yamc-and-yani-verification-and-validation)
and the records attached to each release.

The benchmark data, the other codes' results and the grading live in that
repository; the code that runs YANI on them is this repository's `vv/`, so a
change to YANI's API is checked against the benchmarks in the same pull request.

## What is covered

| benchmark | what is measured | cases | median difference from the measurement | median difference from FISPACT-II, same data |
| --- | --- | ---: | ---: | ---: |
| [FNS decay heat](https://fusion-neutronics.github.io/yamc-and-yani-verification-and-validation/benchmarks/inventory/fns_decay_heat.html) | specific decay heat after a 14 MeV irradiation | 132 | 10.8% | 0.05% |
| [Effective cross sections](https://fusion-neutronics.github.io/yamc-and-yani-verification-and-validation/benchmarks/inventory/effective_cross_sections.html) | spectrum-averaged cross sections in 23 neutron fields | 365 | 13.3% | 0.28% |
| [Fission decay heat](https://fusion-neutronics.github.io/yamc-and-yani-verification-and-validation/benchmarks/inventory/fission_decay_heat.html) | decay heat per fission after a burst or a finite irradiation | 13 | 4.3% | none published |

A difference is the mean of |ln(YANI/reference)| over a case's points, as a
percentage; the table gives the median over the cases. These are from a
development build of December 2026 (commit `328a526`) with TENDL-2017 cross
sections and UKAEA's `decay_2012` decay data; the site shows the newest
release's, and marks every case whose grade moved since the release before.

**FNS decay heat.** JAEA's Fusion Neutronics Source held a 1 g foil in a 14 MeV
field of about 1.1e10 n/cm²/s, withdrew it, and measured the heat its activation
products gave off as it cooled. 73 foils across three campaigns: two five minute
irradiations followed for about an hour, and one 7.6 hour irradiation followed
out to 400 days.

**Effective cross sections.** A foil is irradiated in a known field and the
product counted, giving the production rate per target atom per unit flux. That
is one fold of a cross section against a spectrum with nothing else in the way,
which makes it the most direct available test of the step YANI takes before any
solving happens. 89 of the 365 reactions measure an isomeric state directly, so
for those the branching fraction is not a correction to the answer, it is the
answer. See [isomeric branching](usage.md#weighted-from-a-solve).

**Fission decay heat.** The decay heat per fission of U233, U235, U238, Pu239
and Pu241 after a burst or a finite irradiation in a thermal or fast field, in
13 experiments, from seconds to days after. It tests the fission yields and the
decay data of the fission products together.

All three come from the IAEA's [CoNDERC](https://nds.iaea.org/conderc/)
collection. What makes these archives worth building on is that each carries
the measurement with its experimental uncertainty and the conditions needed to
reproduce it, and the first two also another code's calculated results for the
same cases. So a disagreement can be attributed rather than merely noted.

## How to read a comparison there

**The like-for-like line is a verification result.** The other code's published
results used TENDL-2017 cross sections and UKAEA's `decay_2012` decay library,
so that is what YANI is run with on that line. Two independently written codes
given identical evaluations should land on the same answer, and when they do,
that is evidence both implementations are right. A large win on identical data
would be evidence that one of them is wrong, and it should be read that way
rather than celebrated.

**Other libraries are a different question.** YANI can be pointed at
TENDL-2025, JEFF-4.0, ENDF/B-VIII.1, FENDL-3.2d or a mixture assembled
subsection by subsection, and each benchmark lists those it can be run with.
Where one of them tracks the measurement better, that is a statement about data
rather than about code. Both are worth knowing, and they are not the same
claim.

**Where a deviation is shared, it belongs to neither code.** Several foils sit
tens or hundreds of percent from the measurement in both codes at once. That is
the evaluation, and no amount of work on either code will move it.

## What is not covered

Stated here so it cannot be mistaken for coverage that exists.

- **Every activation field is a DT field**, at JAEA-FNS, FNG-Frascati or TU
  Dresden. Thermal and fast fission fields appear only in the fission decay
  heat benchmark, through the fission yields, not through activation.
- **Self-shielding** is compared against measurement on a single case.
- **Displacement damage (dpa)** is not compared against measurement or against
  another code on the site yet.
- **Nuclear-data uncertainty** is not propagated in the benchmark runs: the
  grades compare central values only. See
  [Nuclear-data uncertainty](usage.md#nuclear-data-uncertainty).

If you know of an open, reproducible benchmark that is not covered,
[raise an issue](https://github.com/fusion-neutronics/yamc-and-yani/issues)
and it will be added.

## Reproducing it

From a checkout of this repository, with YANI built or installed:

```bash
python vv plan --models inventory/fns_decay_heat --libraries tendl-2017+ukdd-2012 --codes yani
```

```bash
python vv run --models inventory/fns_decay_heat --libraries tendl-2017+ukdd-2012 --codes yani
```

`vv plan` says what a run would do and what is already recorded, and `vv run`
solves it, fetching the benchmark data at the tag `vv/benchmarks.py` pins. The
release check, `python vv run --release-check yani@<commit>`, grades every case
and compares each grade with the newest release's. See `vv/README.md`.
