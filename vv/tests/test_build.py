"""Every model spec builds and runs in yamc, with a handful of particles.

This is the check that a rename in yamc's API breaks the V&V in the pull request
that makes it, not weeks later. It runs too few particles to judge the physics:
it checks that every tally the spec asks for comes back, with the shape it
should have.
"""

from dataclasses import replace

import benchmarks
import numpy as np
import pytest
import yamc_runner

from vv import spec

# One item per kind, with data in every library the specs name. A fixed model
# (kind "cell") takes none.
ITEMS = {"nuclide": "Fe56", "element": "Fe", "cell": None}
CASES = [
    (s, library, variant)
    for s in map(spec.load, benchmarks.spec_paths())
    for library in s.libraries
    for variant in s.variant_list()
]


def test_there_are_specs():
    assert CASES


@pytest.mark.parametrize(
    "model, library, variant",
    CASES,
    ids=lambda x: x.model if isinstance(x, spec.Spec) else str(x or ""),
)
def test_spec_runs_in_yamc(model, library, variant):
    # A spec that names its items runs its first.
    item = (
        model.item_select[0]
        if isinstance(model.item_select, tuple)
        else ITEMS[model.item_kind]
    )
    problem = replace(model.problem(library, item, **variant), particles=100, batches=1)
    if problem.depletion:
        densities = yamc_runner.deplete(problem, spec.fold_region)["densities"]
        assert len(densities) == len(problem.depletion.timesteps)
        assert all(d and all(np.isfinite(v) for v in d.values()) for d in densities)
        return
    results = yamc_runner.run(problem, spec.fold_region)
    for t in problem.tallies:
        got = results["tallies"][t.name]
        assert t.scores and set(t.scores) <= set(got)
        for score, r in got.items():
            assert r["mean"].shape == r["std"].shape
            assert np.all(np.isfinite(r["mean"])), f"{t.name}/{score}"
            if t.group_structure or t.energy_bins:
                groups = len(results["energy_bins"][t.name]) - 1
                rows = (
                    (len(problem.decay_photons.timesteps),)
                    if problem.decay_photons
                    else ()
                )
                assert r["mean"].shape == (*rows, groups), f"{t.name}/{score}"
            else:
                assert r["mean"].shape == (), f"{t.name}/{score}"
    if any(t.reactions for t in problem.tallies):
        assert any(s.isdigit() for t in results["tallies"].values() for s in t)
