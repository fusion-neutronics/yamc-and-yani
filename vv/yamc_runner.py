"""Build and run a spec's problem in yamc.

The yamc half of each model: :func:`build` turns a ``vv.spec.Problem`` into a
``yamc.Model`` and :func:`run` runs it, returning the same code-neutral shape as
the OpenMC runner in the benchmarks repository::

    {"tallies": {tally: {score: {"mean": array, "std": array}}},
     "energy_bins": {tally: array},           # spectrum tallies only
     "particles_per_second": float,
     "radionuclides": [...]}                  # D1S only

and for a depletion model :func:`deplete` returns ``{"densities": [{nuclide:
atom/b-cm}, ...]}``, the material at the end of each timestep.

yamc transports neutrons and photons. Electrons and positrons are deposited
where they are made or turned into bremsstrahlung (the electron treatment), and
their energy is in the photon heating, so a tally over them is scored on the
photons.

:func:`identity` and :func:`simulate` are what ``vv run`` calls (``vv.job`` in
the benchmarks repository).
"""

from __future__ import annotations

import hashlib
import re
from contextlib import contextmanager
from pathlib import Path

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


def _energy(src):
    if src.histogram:
        return mc.sources.Histogram(list(src.energies), list(src.probabilities))
    return mc.sources.Discrete(list(src.energies), list(src.probabilities))


def _source(src):
    if src.ring:
        radius, z = src.ring
        position = mc.sources.CylindricalRing(
            radius=mc.sources.Discrete([radius], [1.0]),
            phi=mc.sources.Uniform(0.0, 2 * np.pi),
            z=mc.sources.Discrete([z], [1.0]),
        )
    else:
        position = src.position
    return (mc.NeutronSource if src.particle == "neutron" else mc.PhotonSource)(
        position=position,
        direction=mc.sources.Monodirectional(src.direction)
        if src.direction
        else mc.sources.Isotropic(),
        energy=_energy(src),
        strength=src.strength,
    )


def _plasma_sources(src):
    """The sources of a plasma, whose strengths sum to that of the spec's source."""
    plasma, shape = src.plasma, dict(src.plasma.shape)
    arguments = {
        "mode": plasma.mode,
        "fuel": plasma.fuel,
        **{f"ion_density_{k}": v for k, v in plasma.ion_density.items()},
        **{f"ion_temperature_{k}": v for k, v in plasma.ion_temperature.items()},
    }
    if shape.pop("kind") == "tokamak":
        sources = mc.sources.tokamak_source(
            shape=mc.sources.TokamakShape(
                shafranov_factor=shape.pop("shafranov_shift"), **shape
            ),
            pedestal_radius=plasma.pedestal_rho * shape["minor_radius"],
            **arguments,
        )
    else:
        sources = mc.sources.stellarator_source(
            shape=mc.sources.StellaratorShape(**shape),
            pedestal_rho=plasma.pedestal_rho,
            **arguments,
        )
    for source in sources:
        source.strength *= src.strength
    return sources


def _sources(problem):
    sources = []
    for s in problem.sources:
        sources += _plasma_sources(s) if s.plasma else [_source(s)]
    return sources[0] if len(sources) == 1 else sources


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
    depleting = problem.depletion.material if problem.depletion else None
    for i, (name, m) in enumerate(problem.materials.items(), start=1):
        mat = mc.Material(
            composition=dict(m.composition),
            density=m.density,
            fraction_type=m.fractions,
            temperature=m.temperature,
            name=name,
            id=i,
            **(
                {"volume": problem.depletion.volume, "transmutable": True}
                if name == depleting
                else {}
            ),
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

    source = _sources(problem)
    geometry = mc.Geometry(list(cells.values()))
    parents = (
        mc.Model(geometry=geometry, source=source, verbose=[]).radionuclides()
        if problem.decay_photons
        else None
    )

    tallies = {}
    for t in problem.tallies:
        bins = t.group_structure or (list(t.energy_bins) if t.energy_bins else None)
        particles = sorted(
            {p if p in TRANSPORTED else "photon" for p in t.particles},
            key=TRANSPORTED.index,
        )
        mts = (
            materials[problem.cells[t.cell].material].reaction_mts
            if t.reactions
            else ()
        )
        # The spec's current is yamc's net current, towards the surface's above side.
        where = (
            {"surfaces": surfaces[t.surface]} if t.surface else {"cells": cells[t.cell]}
        )
        for score in problem.tally_scores(t, mts):
            tallies[(t.name, score)] = [
                mc.Tally(
                    scores=["current-net" if t.surface else score],
                    name=f"{t.name}/{score}/{p}",
                    particle=p,
                    energy_bins=bins,
                    parent_nuclides=parents,
                    **where,
                )
                for p in particles
            ]

    model = mc.Model(
        geometry=geometry,
        tallies=[x for ts in tallies.values() for x in ts],
        source=source,
        transport_secondary_photons=photons
        and any(s.particle == "neutron" for s in problem.sources),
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
            d = problem.decay_photons
            schedule = _schedule(d, _sources(problem), d.source_rates)
            found = {t: schedule.time_correct_tally(r) for t, r in found.items()}

    results = {
        "tallies": {},
        "energy_bins": {},
        "particles_per_second": done.particles_per_second,
    }
    # yamc scores per source particle; the spec's results are per unit strength.
    strength = sum(s.strength for s in problem.sources)
    for (name, score), ts in tallies.items():
        mean = strength * sum(np.array(found[t].mean) for t in ts)
        std = strength * np.sqrt(
            sum(np.array(found[t].standard_deviation) ** 2 for t in ts)
        )
        if ts[0].energy_bins is None:
            mean, std = mean.squeeze(), std.squeeze()
        else:
            results["energy_bins"][name] = np.array(ts[0].energy_bins)
        results["tallies"].setdefault(name, {})[score] = {"mean": mean, "std": std}
    if radionuclides is not None:
        results["radionuclides"] = radionuclides
    return results


def _schedule(d, source, rate_of_step):
    return mc.PulseSchedule(
        [
            mc.Pulse(source=source, rate=rate, duration=dt)
            if rate > 0
            else mc.Cooldown(duration=dt)
            for dt, rate in zip(d.timesteps, rate_of_step)
        ]
    )


def deplete(problem, fold_region) -> dict:
    """Deplete ``problem``'s material on the library's full chain and return its
    nuclide densities (atom/b-cm) at the end of each timestep."""
    d = problem.depletion
    with _network(problem.library):
        if d.coupled:
            model, _, _ = build(problem, fold_region)
            results = model.simulate_transmutation(
                method="coupled",
                schedule=_schedule(d, _sources(problem), d.source_rates),
                total_particles=problem.particles * problem.batches,
                seed=problem.seed,
            )
            material_id = list(problem.materials).index(d.material) + 1
        else:
            m = problem.materials[d.material]
            material = mc.Material(
                composition=dict(m.composition),
                density=m.density,
                fraction_type=m.fractions,
                temperature=m.temperature,
                name=d.material,
                id=1,
                volume=d.volume,
            )
            material.read_nuclear_data(problem.library)
            # The spectrum's shape is a histogram; each pulse's rate is the flux magnitude.
            spectrum = mc.NeutronSource(
                energy=mc.sources.Histogram(list(d.flux_bins), list(d.flux))
            )
            total = sum(d.flux)
            results = material.transmute(
                schedule=_schedule(d, spectrum, [x * total for x in d.flux_scale])
            )
            material_id = 1
    return {
        "densities": [
            results.get_material_nuclides(material_id=material_id, step=i)
            for i in range(1, len(d.timesteps) + 1)
        ]
    }


def identity() -> dict:
    """The yamc build that runs. A build its commit does not pin (none, or
    uncommitted changes) is told apart by its compiled core's hash."""
    from vv import records

    commit, dirty = mc.__commit__, mc.__commit_dirty__
    sha = None
    if not commit or dirty:
        core = Path(mc._core.__file__)
        sha = hashlib.sha256(core.read_bytes()).hexdigest()[:12]
    return {
        "name": "yamc",
        "version": mc.__version__,
        "commit": commit,
        "dirty": dirty,
        "binary_sha": sha,
        "backend": None,
        "build_id": records.build_id(mc.__version__, commit, dirty, sha),
    }


def simulate(problem, code: str = "yamc-cpu") -> dict:
    """``problem``'s results with the backend ``code`` names (``yamc-cpu`` or ``yamc-gpu``)."""
    from vv.spec import fold_region

    if problem.depletion is not None:
        return deplete(problem, fold_region)
    return run(problem, fold_region, compute=code.rsplit("-", 1)[-1])
