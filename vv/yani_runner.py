"""Solve a case model's problem in yani: one material in a fixed neutron field, through its schedule.

:func:`simulate` returns the code-neutral depletion results ``vv.quantities``
derives the measured quantity from::

    {"densities": [{nuclide: atom/b-cm}, ...],     # at the end of each step
     "decay_heat": [{nuclide: W}, ...],            # where the spec asks
     "fissions": float,                            # where the spec asks
     "data_releases": {...},                       # the release each library came from
     "data_gaps": {...}}                           # what the data does not give, as yani lists it

The problem's ``data`` names the evaluation of each of yani's five data
settings. A material element the cross-section library publishes no isotope of
cannot activate at all, so it is refused (``vv.job.NoData``) rather than
reported as a result: that is a gap in the library, named as such. :func:`identity`
and :func:`simulate` are what ``vv run`` calls (``vv.job`` in the benchmarks repository).
"""

from __future__ import annotations

import functools
import hashlib
import time
from pathlib import Path

import yani

SETTINGS = {
    "cross_sections": "neutron_cross_section_data",
    "reactions": "transmutation_reactions",
    "branching": "transmutation_branch_ratios",
    "decay": "transmutation_decay_data",
    "fission_yields": "transmutation_fission_yields",
}
"""Each part of a library, and the yani setting it goes to."""
_ATTEMPTS = 4


@functools.lru_cache(maxsize=None)
def _published(nuclide: str, library: str) -> bool:
    """Whether ``library`` publishes ``nuclide``: its manifest says no, or the data loads.

    Anything else, a dropped connection say, is retried and then raised, so a
    failure to reach the data is never reported as a gap in the library."""
    for attempt in range(_ATTEMPTS):
        try:
            yani.Nuclide(nuclide).read_nuclear_data(library)
            return True
        except Exception as exc:  # noqa: BLE001 - re-raised unless the manifest answered
            if "is not available in" in str(exc).lower():
                return False
            if attempt + 1 == _ATTEMPTS:
                raise RuntimeError(
                    f"could not ask whether {library} publishes {nuclide}: {exc}"
                ) from exc
            time.sleep(2.0 * (attempt + 1))
    raise AssertionError("unreachable")


def unpublished(composition, library: str) -> dict[str, list[str]]:
    """The entries of ``composition`` ``library`` publishes no nuclide of: an element, none of its natural isotopes."""
    out = {}
    for entry in sorted(composition):
        nuclides = yani.Element(entry).get_nuclides() if entry.isalpha() else [entry]
        if nuclides and not any(_published(n, library) for n in nuclides):
            out[entry] = list(nuclides)
    return out


def _fissions(results, material_id: int, steps, d) -> float:
    """Fissions in the material over the irradiating steps: each nuclide's fission rate times its atoms at the step's start."""
    total = 0.0
    for i, (dt, scale) in enumerate(zip(d.timesteps, d.flux_scale)):
        if scale <= 0:
            continue
        atoms = steps[i]  # at the step's start
        for nuclide, kinds in (
            results.get_reaction_rates(material_id, i + 1) or {}
        ).items():
            rate = sum(
                r for edges in kinds.values() for target, r in edges if target is None
            )
            total += rate * atoms.get(nuclide, 0.0) * d.volume * 1e24 * dt
    return total


def simulate(problem, code: str = "yani") -> dict:
    """``problem``'s depletion results in yani."""
    from vv.job import NoData

    d = problem.depletion
    m = problem.materials[d.material]
    for part, setting in SETTINGS.items():
        setattr(yani, setting, problem.data[part])
    missing = unpublished(m.composition, problem.data["cross_sections"])
    if missing:
        raise NoData(
            f"{problem.data['cross_sections']} publishes no evaluation for "
            + "; ".join(f"{e} ({', '.join(n)})" for e, n in missing.items())
            + ", so the material cannot activate: a gap in the library's coverage, not a result"
        )
    material = yani.Material(
        composition=dict(m.composition),
        fraction_type=m.fractions,
        density=m.density,
        volume=d.volume,
        temperature=m.temperature,
        name=d.material,
    )
    # The field's shape is a histogram; each step's rate is its total flux.
    source = yani.NeutronSource(
        energy=yani.sources.Histogram(list(d.flux_bins), list(d.flux))
    )
    total = sum(d.flux)
    schedule = yani.PulseSchedule(
        [
            yani.Pulse(duration=(dt, "s"), rate=total * scale, source=source)
            if scale > 0
            else yani.Cooldown(duration=(dt, "s"))
            for dt, scale in zip(d.timesteps, d.flux_scale)
        ]
    )
    results = material.transmute(schedule)
    material_id = material.id or 0
    states = results.step_materials(
        material_id
    )  # the initial composition, then the end of each step
    densities = [dict(s.get_atoms_per_barn_cm()) for s in states]
    out = {"densities": densities[1:]}
    if d.decay_heat:
        out["decay_heat"] = [dict(s.decay_heat(by_nuclide=True)) for s in states[1:]]
    if d.fissions:
        out["fissions"] = _fissions(results, material_id, densities, d)
    out["data_releases"] = results.data_releases
    out["data_gaps"] = results.data_gaps.get(material_id)
    return out


def identity() -> dict:
    """The yani build that runs. A build its commit does not pin (none, or
    uncommitted changes) is told apart by its compiled core's hash."""
    from vv import records

    commit, dirty = yani.__commit__, yani.__commit_dirty__
    sha = None
    if not commit or dirty:
        core = Path(yani._core.__file__)
        sha = hashlib.sha256(core.read_bytes()).hexdigest()[:12]
    return {
        "name": "yani",
        "version": yani.__version__,
        "commit": commit,
        "dirty": dirty,
        "binary_sha": sha,
        "backend": None,
        "build_id": records.build_id(yani.__version__, commit, dirty, sha),
    }
