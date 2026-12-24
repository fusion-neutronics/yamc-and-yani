"""Benchmark cases for weight-window studies.

Each case is a concrete shield between a point source and a detector cell,
with or without a duct through it, small enough that an analog reference is
affordable. The cases rebuild the suite issue #27 judged entry splitting on:
solid shields at several window voxel sizes, straight, offset and dogleg
ducts, for neutrons, photons and a coupled neutron-photon run.

``build(name)`` returns a :class:`Case`: a function making the model for a
list of weight windows, the detector tally, the window mesh and the particles
to generate windows for.

The steel is ITER's 316L(N)-IG with its impurities at their specified limits,
cobalt among them, as activation studies take them: its Co59 makes Co60, the
decay gamma source that dominates shutdown dose in many fusion machines.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import partial
from typing import Callable

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.photon_cross_section_data = "endf-b8.1"
yamc.transmutation_decay_data = "endf-b8.1"
yamc.transmutation_reactions = "endf-b8.1"

HALF_WIDTH = 60.0  # cm, x and y extent of the world either side of 0
DUCT_RADIUS = 5.0  # cm
OFFSET = 25.0  # cm, x of an offset duct or of a dogleg's second leg


@dataclass
class Case:
    """One benchmark case."""

    name: str
    make_model: Callable[[list], yamc.Model]
    tally: str
    window_mesh: yamc.RegularRectangularMesh
    particles: list[str]
    description: str
    detector_particle: str
    extra: dict = field(default_factory=dict)
    # A mesh tally over the region a global calculation needs, scored by its
    # global figure of merit (see ``interleave.py``); None if the case has none.
    global_tally: str | None = None
    # For a shutdown-dose case: the detector tally's results to the dose and
    # its standard deviation at every cooling step of :data:`N1S_STEPS` (see
    # :func:`detector_result`), and the step the case is judged at. None for a
    # case scored on the tally itself.
    dose: Callable | None = None
    dose_step: str | None = None


def detector_result(results, case, tally=None):
    """The figure the case is judged on, from one run's ``results``: the mean,
    relative error and variance of the variance (None where there is none) of
    ``tally`` (default the case's). A shutdown-dose case's tally holds a bin
    per emitter; its figure is the dose they give at the case's
    :attr:`Case.dose_step`, time-corrected."""
    name = tally or case.tally
    r = results[name]
    if case.dose is not None and name == case.tally:
        mean, std = case.dose(r)
        i = list(N1S_STEPS).index(case.dose_step)
        return mean[i], (std[i] / mean[i] if mean[i] > 0 else float("nan")), None
    return r.mean[0], r.relative_error[0], (r.variance_of_variance or [None])[0]


def doses(results, case):
    """A shutdown-dose case's dose at every step of :data:`N1S_STEPS`, as
    ``{step: [mean, relative error]}``; None for any other case."""
    if case.dose is None:
        return None
    mean, std = case.dose(results[case.tally])
    return {
        step: [m, (e / m if m > 0 else float("nan"))] for step, m, e in zip(N1S_STEPS, mean, std)
    }


def global_error(results, case):
    """For a case with a :attr:`Case.global_tally`, the mean over its bins of
    the squared relative error, a bin without a score counting as 100%, and
    the count of such bins: the global figure of merit of He et al. (PHYSOR
    2020) is ``1 / (t * mean)``. ``None`` for a case without one."""
    if case.global_tally is None:
        return None
    r = results[case.global_tally]
    errors = [
        e if (m > 0 and e == e) else 1.0 for m, e in zip(r.mean, r.relative_error)
    ]
    return {
        "mean_re2": sum(e * e for e in errors) / len(errors),
        "bins": len(errors),
        "unscored": sum(1 for m in r.mean if not m > 0),
    }


def _concrete():
    return yamc.materials.pnnl.material("Concrete, Ordinary (NBS 04)", name="concrete")


STEEL = "SS316L(N)-IG"
# ITER's 316L(N)-IG, weight percent: the alloying elements at the middle of
# their specified ranges, the impurities (C, Si, P, S, B, Cu, Co, Nb, Ta, Ti)
# at their limits, iron the balance. Cobalt is held to 0.05% because Co59(n,g)
# makes Co60 (5.27 years, 1.17 and 1.33 MeV gammas), the impurity behind
# most of a fusion machine's long-term shutdown dose; ordinary 316 has 0.1% to
# 0.2%. Nb93 makes Nb94 and Ta181 makes Ta182, both long-lived gamma emitters.
STEEL_WEIGHT_PERCENT = {
    "C": 0.030,
    "Mn": 1.80,
    "Si": 0.50,
    "P": 0.025,
    "S": 0.010,
    "Cr": 17.50,
    "Ni": 12.25,
    "Mo": 2.50,
    "N": 0.070,
    "B": 0.0010,
    "Cu": 0.30,
    "Co": 0.05,
    "Nb": 0.10,
    "Ta": 0.01,
    "Ti": 0.15,
}
STEEL_DENSITY = 7.93  # g/cm3


def _steel(density_factor=1.0):
    """316L(N)-IG steel (see :data:`STEEL_WEIGHT_PERCENT`), its density scaled
    by ``density_factor``."""
    percent = dict(STEEL_WEIGHT_PERCENT)
    percent["Fe"] = 100.0 - sum(percent.values())
    return yamc.Material(
        composition={element: w / 100.0 for element, w in percent.items()},
        density=STEEL_DENSITY * density_factor,
        fraction_type="mass",
        name="steel",
    )


def _material(name):
    """:data:`STEEL` or a PNNL compendium material, by name."""
    if name == STEEL:
        return _steel()
    return yamc.materials.pnnl.material(name, name=name.split(",")[0].lower())


# A shutdown-dose (N1S) case's irradiation: the source at N1S_RATE neutrons
# per second for N1S_IRRADIATION, then cooling to each time of N1S_STEPS
# after shutdown. Each case is judged at one of them, and every run records
# them all. 10^6 s (11.6 days) is the time ITER quotes shutdown dose rates at.
N1S_RATE = 1.0e14
N1S_IRRADIATION = (2.0, "a")
N1S_STEPS = {"1 day": (1.0, "d"), "1e6 s": (1.0e6, "s"), "1 year": (1.0, "a"), "10 years": (10.0, "a")}


def _n1s_dose(source):
    """The time correction of a shutdown-dose case's tally: its emitters' bins
    to the dose at the end of every cooling step of :data:`N1S_STEPS`, as
    arrays (mean, standard deviation)."""
    steps = [yamc.Pulse(source=source, rate=N1S_RATE, duration=N1S_IRRADIATION)]
    elapsed = 0.0
    seconds = {"s": 1.0, "d": 86400.0, "a": 365.25 * 86400.0}
    for value, unit in N1S_STEPS.values():
        t = value * seconds[unit]
        steps.append(yamc.Cooldown(duration=(t - elapsed, "s")))
        elapsed = t
    schedule = yamc.PulseSchedule(steps)

    def dose(tally_result):
        d = schedule.time_correct_tally(tally_result, steps=list(range(1, 1 + len(N1S_STEPS))))
        return [float(_first(m)) for m in d.mean], [float(_first(e)) for e in d.standard_deviation]

    return dose


def _first(value):
    """The first element of a value or nested sequence of values."""
    while hasattr(value, "__len__"):
        value = value[0]
    return value


def _slab(z0, z1):
    return yamc.Plane(axis="z", offset=z0).above & yamc.Plane(axis="z", offset=z1).below


def _box(x0, x1, y0, y1, z0, z1):
    return (
        yamc.Plane(axis="x", offset=x0).above
        & yamc.Plane(axis="x", offset=x1).below
        & yamc.Plane(axis="y", offset=y0).above
        & yamc.Plane(axis="y", offset=y1).below
        & _slab(z0, z1)
    )


def _shield_case(
    name,
    *,
    particle,
    thickness,
    duct,
    voxel,
    energy,
    coupled=False,
    material=None,
    layers=None,
    second_detector=False,
    n1s=None,
    description="",
):
    """A shield ``thickness`` cm thick between a point source 20 cm in front
    of it and a 20 cm detector cube 10 cm behind it.

    ``duct`` is ``None``, ``"straight"`` (on the source axis), ``"offset"``
    (parallel to it, ``OFFSET`` cm away, so no line of sight) or ``"dogleg"``
    (on axis for the first half, then ``OFFSET`` cm away).

    The shield is ordinary concrete, or the ``material`` named (:data:`STEEL`
    or a PNNL compendium name), or (with no duct) ``layers``: a list of
    ``(material name, thickness)`` from the source side, repeated until
    ``thickness`` is filled. With ``second_detector`` a second 20 cm cube,
    ``detector2``, sits behind the shield at x = -30 cm, where no duct leads:
    two targets, one easy to reach and one hard, for windows serving several
    tallies at once.

    With ``n1s``, a cooling time of :data:`N1S_STEPS`, the case is a
    shutdown dose: the source's neutrons activate the shield, and the detector
    scores the photon dose (ICRP-116, AP) of the decay photons, binned by
    emitter, N1S style; the case is judged on that dose time-corrected for
    :data:`N1S_IRRADIATION` and that cooling (see :func:`detector_result`).
    """
    L = thickness
    z_lo, z_hi = -40.0, L + 40.0
    r = DUCT_RADIUS
    concrete = _concrete() if material is None else _material(material)
    slabs = []
    if layers:
        built = {}
        z = 0.0
        k = 0
        while z < L - 1e-9:
            mat_name, dz = layers[k % len(layers)]
            if mat_name not in built:
                built[mat_name] = _material(mat_name)
            top = min(z + dz, L)
            slabs.append((z, top, built[mat_name]))
            z = top
            k += 1

    if duct is None:
        duct_region = None
        det_x = 0.0
    elif duct == "straight":
        duct_region = yamc.Cylinder(axis="z", x0=0.0, y0=0.0, radius=r).below & _slab(0.0, L)
        det_x = 0.0
    elif duct == "offset":
        duct_region = yamc.Cylinder(axis="z", x0=OFFSET, y0=0.0, radius=r).below & _slab(0.0, L)
        det_x = OFFSET
    elif duct == "dogleg":
        leg1 = yamc.Cylinder(axis="z", x0=0.0, y0=0.0, radius=r).below & _slab(0.0, L / 2 + r)
        leg2 = yamc.Cylinder(axis="z", x0=OFFSET, y0=0.0, radius=r).below & _slab(L / 2 - r, L)
        link = _box(0.0, OFFSET, -r, r, L / 2 - r, L / 2 + r)
        duct_region = leg1 | leg2 | link
        det_x = OFFSET
    else:
        raise ValueError(duct)

    if particle == "photon":
        source = yamc.PhotonSource(position=(0.0, 0.0, -20.0), energy=yamc.sources.Discrete([energy], [1.0]))
    else:
        source = yamc.NeutronSource(position=(0.0, 0.0, -20.0), energy=yamc.sources.Discrete([energy], [1.0]))
    detector = _box(det_x - 10.0, det_x + 10.0, -10.0, 10.0, L + 10.0, L + 30.0)
    detector2 = _box(-40.0, -20.0, -10.0, 10.0, L + 10.0, L + 30.0) if second_detector else None

    def make_model(windows):
        # Every cell is bounded by the vacuum box, so a particle leaving through
        # a side wall leaves the geometry instead of staying in an unbounded slab.
        outer = (
            yamc.Plane(axis="x", offset=-HALF_WIDTH, boundary="vacuum").above
            & yamc.Plane(axis="x", offset=HALF_WIDTH, boundary="vacuum").below
            & yamc.Plane(axis="y", offset=-HALF_WIDTH, boundary="vacuum").above
            & yamc.Plane(axis="y", offset=HALF_WIDTH, boundary="vacuum").below
            & yamc.Plane(axis="z", offset=z_lo, boundary="vacuum").above
            & yamc.Plane(axis="z", offset=z_hi, boundary="vacuum").below
        )
        slab = outer & _slab(0.0, L)
        shield = slab if duct_region is None else slab & ~duct_region
        void = outer & ~_slab(0.0, L) & ~detector
        if detector2 is not None:
            void = void & ~detector2
        if slabs:
            shield_cells = [
                yamc.Cell(region=outer & _slab(z0, z1), material=m, name=f"layer_{i}")
                for i, (z0, z1, m) in enumerate(slabs)
            ]
        else:
            shield_cells = [yamc.Cell(region=shield, material=concrete, name="shield")]
        det_cell = yamc.Cell(region=detector, name="detector")
        cells = [*shield_cells, det_cell, yamc.Cell(region=void, name="void")]
        if duct_region is not None:
            cells.append(yamc.Cell(region=duct_region, name="duct"))
        det2_cell = None
        if detector2 is not None:
            det2_cell = yamc.Cell(region=detector2, name="detector2")
            cells.append(det2_cell)
        geometry = yamc.Geometry(cells)
        if n1s:
            emitters = yamc.Model(geometry=geometry, source=source).radionuclides()
            tallies = [
                yamc.Tally(
                    scores=["flux"],
                    cells=det_cell,
                    dose_coefficients=("photon", "AP"),
                    parent_nuclides=emitters,
                    name="detector_photon",
                )
            ]
        else:
            tallies = [
                yamc.Tally(scores=["flux"], cells=det_cell, particle=p, name=f"detector_{p}")
                for p in (["neutron", "photon"] if coupled else [particle])
            ]
        if det2_cell is not None:
            tallies.append(
                yamc.Tally(scores=["flux"], cells=det2_cell, particle=particle, name=f"detector2_{particle}")
            )
        return yamc.Model(
            geometry=geometry,
            source=source,
            tallies=tallies,
            variance_reduction=list(windows),
            transport_secondary_photons=coupled or bool(n1s),
            use_decay_photons=bool(n1s),
            verbose=[],
        )

    nx = int(round(2 * HALF_WIDTH / voxel))
    nz = int(round((z_hi - z_lo) / voxel))
    mesh = yamc.RegularRectangularMesh(
        lower_left=[-HALF_WIDTH, -HALF_WIDTH, z_lo],
        upper_right=[HALF_WIDTH, HALF_WIDTH, z_lo + nz * voxel],
        shape=[nx, nx, nz],
    )
    photons = coupled or bool(n1s)
    particles = ["neutron", "photon"] if photons else [particle]
    tally = f"detector_{'photon' if photons else particle}"
    return Case(
        name=name,
        make_model=make_model,
        tally=tally,
        window_mesh=mesh,
        particles=particles,
        description=description,
        detector_particle="photon" if photons else particle,
        dose=_n1s_dose(source) if n1s else None,
        dose_step=n1s,
        extra={
            "thickness": L,
            "duct": duct,
            "voxel": voxel,
            "target_cells": ["detector", "detector2"] if second_detector else ["detector"],
            "detector_tallies": [tally, f"detector2_{particle}"] if second_detector else [tally],
        },
    )


# Model B of issue #26: a tokamak whose blanket, vessel and bioshield put about
# eighteen decades of neutron attenuation between the plasma and a detector
# outside the bioshield, where the photons' dose is about 170 times the
# neutrons'. Lengths in cm.
TOKAMAK_SHAPE = dict(
    major_radius=906.0,
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_factor=0.44789,
)
BIOSHIELD_INNER = 1600.0  # radius of the hall
BIOSHIELD_THICKNESS = 300.0
HALL_HALF_HEIGHT = 900.0  # floor and roof inner faces at -/+ this


def _tokamak_case(name, *, density_factor=1.0, description=""):
    """Model B of issue #26: a parametric tokamak plasma source, a 2 cm steel
    first wall, 1 m of Li4SiO4 blanket and a 20 cm steel vessel following the
    plasma's shape (the steel :data:`STEEL`), an air hall, and a 3 m concrete
    bioshield (wall, floor and roof) with a 1 m detector cube outside the wall
    at the midplane. Neutron and photon dose (ICRP-116, AP) in the detector,
    from a coupled run.

    ``density_factor`` scales every material's density: at 0.25 the shielding
    is shallow enough for an analog reference, which is how #26 checked the
    local method where no reference exists at full density."""
    shape = yamc.sources.TokamakShape(**TOKAMAK_SHAPE)
    plasma = yamc.FluxSurface(shape, rho=1.0)
    first_wall_front = yamc.OffsetSurface(plasma, 15.0)
    first_wall_back = yamc.OffsetSurface(plasma, 17.0)
    blanket_back = yamc.OffsetSurface(plasma, 117.0)
    vessel_back = yamc.OffsetSurface(plasma, 137.0)
    f = density_factor
    steel = _steel(density_factor=f)
    concrete = _concrete()
    concrete = yamc.materials.pnnl.material(
        "Concrete, Ordinary (NBS 04)", name="concrete", density=concrete.density * f
    )
    breeder = yamc.Material(composition={"Li4SiO4": 1.0}, density=1.5 * f, name="breeder")
    air = yamc.Material(composition={"N": 0.7847, "O": 0.2105}, density=0.001225 * f, name="air")

    r_in, r_out = BIOSHIELD_INNER, BIOSHIELD_INNER + BIOSHIELD_THICKNESS
    h_in, h_out = HALL_HALF_HEIGHT, HALL_HALF_HEIGHT + BIOSHIELD_THICKNESS
    world_r, world_h = r_out + 200.0, h_out + 100.0
    hall_wall = yamc.Cylinder(axis="z", radius=r_in)
    outer_wall = yamc.Cylinder(axis="z", radius=r_out)
    world_wall = yamc.Cylinder(axis="z", radius=world_r, boundary="vacuum")
    roof_in, roof_out = yamc.Plane(axis="z", offset=h_in), yamc.Plane(axis="z", offset=h_out)
    floor_in, floor_out = yamc.Plane(axis="z", offset=-h_in), yamc.Plane(axis="z", offset=-h_out)
    world_top = yamc.Plane(axis="z", offset=world_h, boundary="vacuum")
    world_bottom = yamc.Plane(axis="z", offset=-world_h, boundary="vacuum")
    hall = hall_wall.below & floor_in.above & roof_in.below
    shield = outer_wall.below & floor_out.above & roof_out.below & ~hall
    world = world_wall.below & world_bottom.above & world_top.below
    detector = _box(r_out + 50.0, r_out + 150.0, -50.0, 50.0, -50.0, 50.0)

    def make_model(windows):
        cells = [
            yamc.Cell(region=plasma.below, name="plasma"),
            yamc.Cell(region=plasma.above & first_wall_front.below, name="scrape_off_layer"),
            yamc.Cell(region=first_wall_front.above & first_wall_back.below, material=steel, name="first_wall"),
            yamc.Cell(region=first_wall_back.above & blanket_back.below, material=breeder, name="blanket"),
            yamc.Cell(region=blanket_back.above & vessel_back.below, material=steel, name="vessel"),
            yamc.Cell(region=hall & vessel_back.above, material=air, name="hall"),
            yamc.Cell(region=shield, material=concrete, name="bioshield"),
            yamc.Cell(region=detector, name="detector"),
            yamc.Cell(region=world & ~hall & ~shield & ~detector, name="outside"),
        ]
        geometry = yamc.Geometry(cells)
        det_cell = cells[7]
        tallies = [
            yamc.Tally(scores=["flux"], cells=det_cell, dose_coefficients=(p, "AP"), name=f"detector_{p}")
            for p in ("neutron", "photon")
        ]
        sources = yamc.sources.tokamak_source(
            shape=shape,
            mode="H",
            ion_density_centre=1.09e20,
            ion_density_peaking_factor=1,
            ion_density_pedestal=1.09e20,
            ion_density_separatrix=3e19,
            ion_temperature_centre=45.9e3,
            ion_temperature_peaking_factor=8.06,
            ion_temperature_beta=6.0,
            ion_temperature_pedestal=6.09e3,
            ion_temperature_separatrix=0.1e3,
            pedestal_radius=0.8 * shape.minor_radius,
        )
        return yamc.Model(
            geometry=geometry,
            source=sources,
            tallies=tallies,
            variance_reduction=list(windows),
            transport_secondary_photons=True,
            verbose=[],
        )

    voxel = 50.0
    n_xy = int(round(2 * world_r / voxel))
    n_z = int(round(2 * world_h / voxel))
    mesh = yamc.RegularRectangularMesh(
        lower_left=[-world_r, -world_r, -world_h],
        upper_right=[-world_r + n_xy * voxel, -world_r + n_xy * voxel, -world_h + n_z * voxel],
        shape=[n_xy, n_xy, n_z],
    )
    return Case(
        name=name,
        make_model=make_model,
        tally="detector_photon",
        window_mesh=mesh,
        particles=["neutron", "photon"],
        description=description,
        detector_particle="photon",
        extra={"density_factor": density_factor, "voxel": voxel},
    )


def _registry():
    n = dict(particle="neutron", energy=14.1e6)
    g = dict(particle="photon", energy=1.25e6)
    return {
        # Neutron shields, at three window voxel sizes.
        "n_solid_v10": dict(thickness=150.0, duct=None, voxel=10.0, **n),
        "n_solid_v20": dict(thickness=150.0, duct=None, voxel=20.0, **n),
        "n_solid_v40": dict(thickness=150.0, duct=None, voxel=40.0, **n),
        # Neutron ducts.
        "n_straight": dict(thickness=150.0, duct="straight", voxel=10.0, **n),
        "n_offset": dict(thickness=150.0, duct="offset", voxel=10.0, **n),
        "n_dogleg": dict(thickness=150.0, duct="dogleg", voxel=10.0, **n),
        # Photons, a 1.25 MeV point source.
        "g_solid": dict(thickness=90.0, duct=None, voxel=10.0, **g),
        "g_offset": dict(thickness=90.0, duct="offset", voxel=10.0, **g),
        "g_dogleg": dict(thickness=90.0, duct="dogleg", voxel=10.0, **g),
        # Coupled: a 14.1 MeV neutron source, prompt photons at the detector.
        "c_offset": dict(thickness=150.0, duct="offset", voxel=10.0, coupled=True, **n),
        # Other materials: hydrogenous (neutrons thermalise), high-Z (photons
        # attenuate fast and make pairs), and a fusion-like layered shield of
        # steel and water with its capture photons.
        "n_water": dict(thickness=100.0, duct=None, voxel=10.0, material="Water, Liquid", **n),
        "g_tungsten": dict(thickness=10.0, duct=None, voxel=2.5, material="Tungsten", **g),
        "c_steel_water": dict(
            thickness=80.0,
            duct=None,
            voxel=10.0,
            coupled=True,
            layers=[(STEEL, 10.0), ("Water, Liquid", 10.0)],
            **n,
        ),
        # Shutdown dose (N1S): the decay photons of the activated shield,
        # after two years' irradiation. Behind solid steel at 10^6 s, Co58
        # (from Ni58(n,p)) gives a third of the dose, Co60 (from Co59(n,g),
        # much of it in the 132 eV resonance) 28% and Mn54 (from Fe54(n,p))
        # 23%. Behind steel and water layers at a year Co60 gives half and
        # Mn54 most of the rest; by ten years Co60 gives it all, in both.
        "d_steel": dict(thickness=40.0, duct=None, voxel=10.0, material=STEEL, n1s="1e6 s", **n),
        "d_steel_water": dict(
            thickness=40.0,
            duct=None,
            voxel=10.0,
            layers=[(STEEL, 10.0), ("Water, Liquid", 10.0)],
            n1s="1 year",
            **n,
        ),
        # Two targets: one behind the offset duct, one behind solid concrete.
        "n_two_detectors": dict(thickness=150.0, duct="offset", voxel=10.0, second_detector=True, **n),
    }


TOKAMAKS = {
    # Model B of #26 at full density, and at 25% density, where an analog
    # run reaches the detector and gives a reference (at 40%, 3e6 analog
    # histories scored the photon dose once and the neutron dose never).
    "t_tokamak": dict(density_factor=1.0),
    "t_tokamak_d25": dict(density_factor=0.25),
}


def _watt(a, b, low=1.0e4, high=2.0e7, n=200):
    """A Watt fission spectrum, ``exp(-E/a) sinh(sqrt(b E))`` (``a`` in eV,
    ``b`` per eV), as a histogram of ``n`` logarithmic bins from ``low`` to
    ``high`` eV, each bin's probability the spectrum's integral over it."""
    import numpy as np

    edges = np.geomspace(low, high, n + 1)
    fine = np.geomspace(low, high, 50 * n + 1)
    pdf = np.exp(-fine / a) * np.sinh(np.sqrt(b * fine))
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(fine))])
    at_edges = np.interp(edges, fine, cumulative)
    probabilities = np.diff(at_edges)
    return yamc.sources.Histogram(edges.tolist(), (probabilities / probabilities.sum()).tolist())


def _iron_block_case(name, *, description=""):
    """An iron block 145 x 145 x 130 cm (the depth along z), the size of the
    ISPRA-Fe mock-up of SINBAD, with a 40 cm radius disc of fission neutrons
    (a U-235 Watt spectrum) against its front face, as the EURACOS II
    converter sat. Not the benchmark: the converter, the surroundings and the
    activation detectors are not modelled. A small detector cell sits on the
    axis at each depth of :data:`IRON_DEPTHS`; the case's tally is the flux
    above 1 MeV in the one at 94 cm, the depth the GWWG paper (He et al.,
    PHYSOR 2020) reports its single-location speed-up at. ``global_flux`` is
    the flux above 1 MeV on a 5 cm mesh over the whole block, for the global
    figure of merit."""
    half, depth = 72.5, 130.0
    iron = yamc.materials.pnnl.material("Iron", name="iron")
    world = 95.0
    z_lo, z_hi = -20.0, 150.0

    def detector_region(d):
        return yamc.Cylinder(axis="z", x0=0.0, y0=0.0, radius=2.5).below & _slab(d - 1.0, d + 1.0)

    def make_model(windows):
        outer = (
            yamc.Plane(axis="x", offset=-world, boundary="vacuum").above
            & yamc.Plane(axis="x", offset=world, boundary="vacuum").below
            & yamc.Plane(axis="y", offset=-world, boundary="vacuum").above
            & yamc.Plane(axis="y", offset=world, boundary="vacuum").below
            & yamc.Plane(axis="z", offset=z_lo, boundary="vacuum").above
            & yamc.Plane(axis="z", offset=z_hi, boundary="vacuum").below
        )
        block = _box(-half, half, -half, half, 0.0, depth)
        detectors = [
            yamc.Cell(region=detector_region(d), material=iron, name=f"depth_{int(d)}")
            for d in IRON_DEPTHS
        ]
        rest = block
        for d in IRON_DEPTHS:
            rest = rest & ~detector_region(d)
        cells = [
            yamc.Cell(region=rest, material=iron, name="block"),
            *detectors,
            yamc.Cell(region=outer & ~block, name="void"),
        ]
        geometry = yamc.Geometry(cells)
        # Fast flux, above 1 MeV: what ISPRA-Fe's threshold detectors (such
        # as S-32(n,p)) see, and what iron attenuates. Below, neutrons stream
        # through iron's 24 keV window and the total flux at 94 cm is easy.
        fast = [1.0e6, 2.0e7]
        tallies = [
            yamc.Tally(
                scores=["flux"], cells=c, particle="neutron", energy_bins=fast, name=f"flux_{c.name}"
            )
            for c in detectors
        ]
        tallies.append(
            yamc.Tally(
                scores=["flux"],
                particle="neutron",
                mesh=yamc.RegularRectangularMesh(
                    lower_left=[-half, -half, 0.0], upper_right=[half, half, depth], shape=[29, 29, 26]
                ),
                energy_bins=fast,
                name="global_flux",
            )
        )
        # A disc, as 40 rings 1 cm apart, each weighted by its radius.
        radii = [i + 0.5 for i in range(40)]
        source = yamc.NeutronSource(
            position=yamc.sources.CylindricalRing(
                radius=yamc.sources.Discrete(radii, [r / sum(radii) for r in radii]),
                origin=[0.0, 0.0, -1.0],
            ),
            energy=_watt(0.988e6, 2.249e-6),
        )
        return yamc.Model(
            geometry=geometry,
            source=source,
            tallies=tallies,
            variance_reduction=list(windows),
            verbose=[],
        )

    n = int(round(2 * world / 10.0))
    nz = int(round((z_hi - z_lo) / 10.0))
    mesh = yamc.RegularRectangularMesh(
        lower_left=[-world, -world, z_lo], upper_right=[world, world, z_hi], shape=[n, n, nz]
    )
    return Case(
        name=name,
        make_model=make_model,
        tally="flux_depth_94",
        window_mesh=mesh,
        particles=["neutron"],
        description=description,
        detector_particle="neutron",
        extra={"voxel": 10.0, "target_cells": ["depth_94"], "target_tallies": ["flux_depth_94"]},
        global_tally="global_flux",
    )


IRON_DEPTHS = [14.0, 34.0, 54.0, 74.0, 94.0, 114.0]


# The Protvino concrete labyrinth (ICSBEP ALARM-CF-AIR-LAB-001, case 5A), as
# its horizontal midplane cross-section is published (V. Mogulian's model of
# it, vitmog.github.io/protvino-labyrinth): a 1780 x 720 cm hall, three
# concrete walls making a three-leg labyrinth, and two barriers in its middle
# leg, a road plate and a polyethylene plate. Coordinates read off that figure,
# to about 10 cm. Lengths in cm.
LABYRINTH_WALLS = [
    (-395.0, 485.0, 280.0, 360.0),  # top
    (325.0, 485.0, -120.0, 280.0),  # right of the middle leg
    (485.0, 890.0, -120.0, -35.0),  # its arm to the exit side
    (-395.0, 165.0, 45.0, 120.0),  # between the first and second legs
    (10.0, 165.0, -360.0, 45.0),  # left of the middle leg
    (165.0, 890.0, -360.0, -280.0),  # floor-plan bottom of the exit leg
]
LABYRINTH_ROAD_PLATE = (225.0, 325.0, 65.0, 75.0)
LABYRINTH_POLY_PLATE = (165.0, 265.0, -70.0, -60.0)
LABYRINTH_HEIGHT = 180.0


def _labyrinth_case(name, *, description=""):
    """The Protvino labyrinth (see :data:`LABYRINTH_WALLS`), with assumptions
    where the published figure says nothing: walls and plates
    :data:`LABYRINTH_HEIGHT` cm high on a 50 cm concrete floor under a 50 cm
    concrete roof, ordinary concrete, a road plate of concrete, the Cf-252
    point source (Watt spectrum, a = 1.025 MeV, b = 2.926 /MeV) at the
    figure's origin at mid-height, which the CNN paper (Miao et al., arXiv
    2610.40457) gives as the source position, and the exit detector a 40 cm
    air cube at the far end of the third leg. ``global_flux`` is a 20 cm mesh
    over the hall's floor plan, the full height in each voxel."""
    concrete = _concrete()
    air = yamc.materials.pnnl.material("Air (dry, near sea level)", name="air")
    poly = yamc.materials.pnnl.material("Polyethylene, Non-borated", name="polyethylene")
    hx, hy, h = 890.0, 360.0, LABYRINTH_HEIGHT
    z_lo, z_hi = -50.0, h + 50.0
    detector = _box(800.0, 840.0, -220.0, -180.0, 70.0, 110.0)

    def make_model(windows):
        outer = (
            yamc.Plane(axis="x", offset=-hx, boundary="vacuum").above
            & yamc.Plane(axis="x", offset=hx, boundary="vacuum").below
            & yamc.Plane(axis="y", offset=-hy, boundary="vacuum").above
            & yamc.Plane(axis="y", offset=hy, boundary="vacuum").below
            & yamc.Plane(axis="z", offset=z_lo, boundary="vacuum").above
            & yamc.Plane(axis="z", offset=z_hi, boundary="vacuum").below
        )
        hall = outer & _slab(0.0, h)
        walls = [_box(x0, x1, y0, y1, 0.0, h) for x0, x1, y0, y1 in LABYRINTH_WALLS]
        road = _box(*LABYRINTH_ROAD_PLATE, 0.0, h)
        plate = _box(*LABYRINTH_POLY_PLATE, 0.0, h)
        solid = walls[0]
        for w in walls[1:]:
            solid = solid | w
        cells = [
            yamc.Cell(region=outer & _slab(z_lo, 0.0), material=concrete, name="floor"),
            yamc.Cell(region=outer & _slab(h, z_hi), material=concrete, name="roof"),
            yamc.Cell(region=hall & solid, material=concrete, name="walls"),
            yamc.Cell(region=road, material=concrete, name="road_plate"),
            yamc.Cell(region=plate, material=poly, name="polyethylene_plate"),
            yamc.Cell(region=detector, material=air, name="detector"),
            yamc.Cell(region=hall & ~solid & ~road & ~plate & ~detector, material=air, name="air"),
        ]
        geometry = yamc.Geometry(cells)
        tallies = [
            yamc.Tally(scores=["flux"], cells=cells[5], particle="neutron", name="detector_neutron"),
            yamc.Tally(
                scores=["flux"],
                particle="neutron",
                mesh=yamc.RegularRectangularMesh(
                    lower_left=[-hx, -hy, 0.0], upper_right=[hx, hy, h], shape=[89, 36, 1]
                ),
                name="global_flux",
            ),
        ]
        source = yamc.NeutronSource(position=(0.0, 0.0, h / 2), energy=_watt(1.025e6, 2.926e-6))
        return yamc.Model(
            geometry=geometry,
            source=source,
            tallies=tallies,
            variance_reduction=list(windows),
            verbose=[],
        )

    mesh = yamc.RegularRectangularMesh(
        lower_left=[-hx, -hy, z_lo], upper_right=[hx, hy, z_hi], shape=[89, 36, 14]
    )
    return Case(
        name=name,
        make_model=make_model,
        tally="detector_neutron",
        window_mesh=mesh,
        particles=["neutron"],
        description=description,
        detector_particle="neutron",
        extra={"voxel": 20.0},
        global_tally="global_flux",
    )


def _box_tets(boxes):
    """Tets filling ``boxes``, a dict of names to lists of ``(x0, x1, y0, y1,
    z0, z1)`` that share faces or edges but do not overlap: ``(vertices, tets,
    names)`` for ``MeshGeometry.from_tets``. The planes of all the boxes cut
    space into cells, each split into six tets around the same diagonal, so
    the tets meet face to face."""
    planes = [
        sorted({b[2 * axis + end] for bs in boxes.values() for b in bs for end in (0, 1)})
        for axis in range(3)
    ]
    nx, ny, nz = (len(p) for p in planes)
    vertices = [[x, y, z] for z in planes[2] for y in planes[1] for x in planes[0]]
    tets, names = [], []
    for k, j, i in itertools.product(range(nz - 1), range(ny - 1), range(nx - 1)):
        middle = [(p[m] + p[m + 1]) / 2 for p, m in zip(planes, (i, j, k))]
        inside = [
            name
            for name, bs in boxes.items()
            for b in bs
            if all(b[2 * a] < middle[a] < b[2 * a + 1] for a in range(3))
        ]
        if not inside:
            continue
        for order in itertools.permutations(range(3)):
            at = [i, j, k]
            corners = [tuple(at)]
            for axis in order:
                at[axis] += 1
                corners.append(tuple(at))
            tets.append([a + nx * (b + ny * c) for a, b, c in corners])
            names.append(inside[0])
    used = {v: n for n, v in enumerate(sorted({v for t in tets for v in t}))}
    return [vertices[v] for v in used], [[used[v] for v in t] for t in tets], names


def _square_dogleg_case(name, *, mesh, description=""):
    """14.1 MeV neutrons through 150 cm of concrete with a 10 cm square
    dogleg duct: the same geometry of flat faces as solids or, with ``mesh``,
    as a tet mesh, so windows must give both the same answer and any extra
    cost is the mesh's own."""
    L, r, h = 150.0, DUCT_RADIUS, HALF_WIDTH
    leg1 = (-r, r, -r, r, 0.0, L / 2 + r)
    leg2 = (OFFSET - r, OFFSET + r, -r, r, L / 2 - r, L)
    link = (r, OFFSET - r, -r, r, L / 2 - r, L / 2 + r)
    detector = (OFFSET - 10.0, OFFSET + 10.0, -10.0, 10.0, L + 10.0, L + 30.0)
    z_lo, z_hi = -40.0, L + 40.0

    def geometry():
        concrete = _concrete()
        if mesh:
            # The concrete as the boxes around the duct.
            xs = [-h, -r, r, OFFSET - r, OFFSET + r, h]
            zs = [0.0, L / 2 - r, L / 2 + r, L]
            ducts = (leg1, leg2, link)
            shield = [(-h, h, -h, -r, 0.0, L), (-h, h, r, h, 0.0, L)] + [
                (x0, x1, -r, r, z0, z1)
                for x0, x1 in zip(xs, xs[1:])
                for z0, z1 in zip(zs, zs[1:])
                if not any(
                    d[0] < (x0 + x1) / 2 < d[1] and d[4] < (z0 + z1) / 2 < d[5] for d in ducts
                )
            ]
            return yamc.MeshGeometry.from_tets(
                *_box_tets({"shield": shield}), {"shield": concrete}, graveyard_offset=50.0
            )
        outer = (
            yamc.Plane(axis="x", offset=-h, boundary="vacuum").above
            & yamc.Plane(axis="x", offset=h, boundary="vacuum").below
            & yamc.Plane(axis="y", offset=-h, boundary="vacuum").above
            & yamc.Plane(axis="y", offset=h, boundary="vacuum").below
            & yamc.Plane(axis="z", offset=z_lo, boundary="vacuum").above
            & yamc.Plane(axis="z", offset=z_hi, boundary="vacuum").below
        )
        duct = _box(*leg1) | _box(*leg2) | _box(*link)
        shield = _slab(0.0, L) & ~duct & outer
        return yamc.Geometry(
            [
                yamc.Cell(region=shield, material=concrete, name="shield"),
                yamc.Cell(region=outer & ~shield, name="void"),
            ]
        )

    def make_model(windows):
        # A mesh tally: a mesh geometry has no cell to score in.
        tally = yamc.Tally(
            scores=["flux"],
            particle="neutron",
            mesh=yamc.RegularRectangularMesh(
                lower_left=detector[::2], upper_right=detector[1::2], shape=[1, 1, 1]
            ),
            name="detector_neutron",
        )
        return yamc.Model(
            geometry=geometry(),
            source=yamc.NeutronSource(
                position=(0.0, 0.0, -20.0), energy=yamc.sources.Discrete([14.1e6], [1.0])
            ),
            tallies=[tally],
            variance_reduction=list(windows),
            verbose=[],
        )

    n, nz = int(round(2 * h / 10.0)), int(round((z_hi - z_lo) / 10.0))
    return Case(
        name=name,
        make_model=make_model,
        tally="detector_neutron",
        window_mesh=yamc.RegularRectangularMesh(
            lower_left=[-h, -h, z_lo], upper_right=[h, h, z_hi], shape=[n, n, nz]
        ),
        particles=["neutron"],
        description=description,
        detector_particle="neutron",
        extra={"voxel": 10.0},
    )


BENCHMARKS = {
    # After the deep-penetration cases of the GWWG paper (He et al., PHYSOR
    # 2020) and the duct-streaming case of the CNN paper (Miao et al., 2026).
    "n_iron": _iron_block_case,
    "n_labyrinth": _labyrinth_case,
    # One geometry twice, as solids and as a mesh.
    "n_dogleg_solids": partial(_square_dogleg_case, mesh=False),
    "n_dogleg_mesh": partial(_square_dogleg_case, mesh=True),
}


CASES = list(_registry()) + list(TOKAMAKS) + list(BENCHMARKS)


def build(name: str) -> Case:
    """The case called ``name`` (one of :data:`CASES`)."""
    if name in TOKAMAKS:
        return _tokamak_case(name, **TOKAMAKS[name])
    if name in BENCHMARKS:
        return BENCHMARKS[name](name)
    spec = _registry()[name]
    return _shield_case(name, **spec)
