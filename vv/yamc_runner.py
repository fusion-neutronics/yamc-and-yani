"""Build and run a spec's problem in yamc.

The yamc half of each model: :func:`build` turns a ``vv.spec.Problem`` into a
``yamc.Model`` and :func:`run` runs it, returning the same code-neutral shape as
the OpenMC runner in the benchmarks repository::

    {"tallies": {tally: {score: {"mean": array, "std": array}}},
     "energy_bins": {tally: array},           # spectrum tallies only
     "particles_per_second": float,
     "radionuclides": [...]}                  # D1S only

yamc transports neutrons and photons. Electrons and positrons are deposited
where they are made or turned into bremsstrahlung (the electron treatment), and
their energy is in the photon heating, so a tally over them is scored on the
photons.
"""

from __future__ import annotations

import re
from contextlib import contextmanager

import numpy as np
import yamc as mc

# The spec's (and OpenMC's) electron treatments, as yamc names them.
ELECTRON_TREATMENTS = {"led": "local", "ttb": "ttb"}
TRANSPORTED = ("neutron", "photon")
_NETWORK_SETTINGS = (
    "transmutation_decay_data",
    "transmutation_reactions",
    "transmutation_fission_yields",
)


def _element(name: str) -> str:
    return re.match(r"[A-Z][a-z]?", name).group(0)


def _surface(s):
    kw = {"boundary": None if s.boundary == "transmission" else s.boundary}
    if s.kind == "sphere":
        x0, y0, z0 = s.center
        return mc.Sphere(x0=x0, y0=y0, z0=z0, radius=s.radius, **kw)
    if s.kind == "cylinder":
        return mc.Cylinder(axis=s.axis, radius=s.radius, **kw)
    return mc.Plane(axis=s.axis, offset=s.offset, **kw)


@contextmanager
def _network(library: str):
    """Point yamc's transmutation network at ``library`` for the duration: D1S
    reads the library's full chain, as OpenMC's does."""
    for name in _NETWORK_SETTINGS:
        setattr(mc, name, library)
    try:
        yield
    finally:
        for name in _NETWORK_SETTINGS:
            setattr(mc, name, None)


def _source(problem):
    src = problem.source
    return (mc.NeutronSource if src.particle == "neutron" else mc.PhotonSource)(
        position=src.position,
        direction=mc.sources.Isotropic(),
        energy=mc.sources.Discrete(list(src.energies), list(src.probabilities)),
    )


def build(problem, fold_region) -> tuple[mc.Model, dict, list | None]:
    """The yamc model of ``problem``; its tallies keyed ``(tally, score)``, each a
    list with one yamc tally per transported particle it sums; and for D1S the
    radionuclides whose decay photons are tallied.

    ``fold_region`` is ``vv.spec.fold_region``. D1S models must be built inside
    :func:`_network`, which :func:`run` does.
    """
    surfaces = {name: _surface(s) for name, s in problem.surfaces.items()}
    photons = "photon" in problem.transport
    materials = {}
    for name, m in problem.materials.items():
        mat = mc.Material(
            composition=dict(m.composition),
            density=m.density,
            temperature=m.temperature,
            name=name,
        )
        # Photon data are chosen apart from neutron data and have no default:
        # each element's come from the same library, as OpenMC's do.
        elements = {_element(k): problem.library for k in m.composition}
        mat.read_nuclear_data(
            problem.library, photon_data=elements if photons else None
        )
        materials[name] = mat
    cells = {
        name: mc.Cell(
            name=name,
            material=materials[c.material] if c.material else None,
            region=fold_region(
                c.parsed_region,
                lambda sign, s: surfaces[s].below if sign == "-" else surfaces[s].above,
                lambda a, b: a & b,
                lambda a, b: a | b,
                lambda a: ~a,
            ),
        )
        for name, c in problem.cells.items()
    }

    source = _source(problem)
    geometry = mc.Geometry(list(cells.values()))
    parents = (
        mc.Model(geometry=geometry, source=source, verbose=[]).radionuclides()
        if problem.decay_photons
        else None
    )

    tallies = {}
    for t in problem.tallies:
        material = materials[problem.cells[t.cell].material]
        bins = t.group_structure or (list(t.energy_bins) if t.energy_bins else None)
        particles = sorted(
            {p if p in TRANSPORTED else "photon" for p in t.particles},
            key=TRANSPORTED.index,
        )
        for score in problem.tally_scores(
            t, material.reaction_mts if t.reactions else ()
        ):
            tallies[(t.name, score)] = [
                mc.Tally(
                    scores=[score],
                    name=f"{t.name}/{score}/{p}",
                    cells=cells[t.cell],
                    particle=p,
                    energy_bins=bins,
                    parent_nuclides=parents,
                )
                for p in particles
            ]

    model = mc.Model(
        geometry=geometry,
        tallies=[x for ts in tallies.values() for x in ts],
        source=source,
        transport_secondary_photons=photons and problem.source.particle == "neutron",
        use_decay_photons=problem.decay_photons is not None,
        electron_treatment=ELECTRON_TREATMENTS[problem.electron_treatment]
        if problem.electron_treatment
        else None,
        verbose=[],
    )
    return model, tallies, parents


def run(problem, fold_region, compute: str = "cpu") -> dict:
    """Run ``problem`` on ``compute`` ("cpu" or "gpu") and return its results."""
    with _network(problem.library):
        model, tallies, radionuclides = build(problem, fold_region)
        done = model.simulate_transport(
            total_particles=problem.particles * problem.batches,
            seed=problem.seed,
            compute=compute,
        )
        found = {t: done[t] for ts in tallies.values() for t in ts}
        if problem.decay_photons:
            # The time correction reads the same chain, so it runs inside the network too.
            d, source = problem.decay_photons, _source(problem)
            schedule = mc.PulseSchedule(
                [
                    mc.Pulse(source=source, rate=rate, duration=dt)
                    if rate > 0
                    else mc.Cooldown(duration=dt)
                    for dt, rate in zip(d.timesteps, d.source_rates)
                ]
            )
            found = {t: schedule.time_correct_tally(r) for t, r in found.items()}

    results = {
        "tallies": {},
        "energy_bins": {},
        "particles_per_second": done.particles_per_second,
    }
    for (name, score), ts in tallies.items():
        mean = sum(np.array(found[t].mean) for t in ts)
        std = np.sqrt(sum(np.array(found[t].standard_deviation) ** 2 for t in ts))
        if ts[0].energy_bins is None:
            mean, std = mean.squeeze(), std.squeeze()
        else:
            results["energy_bins"][name] = np.array(ts[0].energy_bins)
        results["tallies"].setdefault(name, {})[score] = {"mean": mean, "std": std}
    if radionuclides is not None:
        results["radionuclides"] = radionuclides
    return results
