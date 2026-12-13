"""Generate the contact-dose build-up table by photon transport.

The contact dose treats an activated material as a half-space emitting photons
uniformly, and multiplies the uncollided surface flux q / (2 mu) by a build-up
factor for the photons that scatter and still reach the surface. This tool
computes that factor for each element and line energy, for the two dose
responses `contact_dose` folds against:

- air: E * (mu_en/rho)_air (absorbed dose in air),
- effective: the ICRP-116 AP photon fluence-to-effective-dose coefficient.

Each value is one photon transport run with yamc: a slab 15 mean free paths deep,
made laterally infinite by reflective sides, emits photons of energy E uniformly
and isotropically. The photon current leaving its top face is tallied in energy
and cosine bins; the flux is the current weighted by 1/cos, taken exactly over
each cosine bin for an angular flux flat within it, which keeps the variance
finite at grazing angles. The build-up is that flux folded with the response,
over q / (2 mu) folded the same way at E, with mu the NIST XCOM attenuation the
contact dose itself divides by. Geometry is in mean free paths, so the factor
does not depend on density.

Infinite-medium build-up factors (ANSI/ANS-6.4.3, RADONet) are not used: they
count photons scattered back from material beyond the surface, which a half-space
does not have, and overstate the contact build-up of light materials by up to
80% (water at 100 keV).

usage:
    python tools/contact_buildup.py table <out.csv> [particles]
    python tools/contact_buildup.py material '<json composition>' <fraction_type> <E eV> [particles]
"""
import json
import re
import sys

import numpy as np
import yamc
from yamc._core.data import mass_attenuation_coefficient, mass_energy_absorption_coefficient

yamc.photon_cross_section_data = "endf-b8.1"

# MeV: the ANSI/ANS-6.4.3 grid, widened to the 10 keV to 20 MeV the responses cover.
ENERGIES = [0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8,
            1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0]
ELEMENTS = range(1, 95)
COSINES = [0.0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
           0.9, 1.0]
DEPTH, WIDTH = 20.0, 2.0  # mean free paths: 15 and 30 agree to 0.4% for water at 100 keV
SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
           "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu "
           "Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np "
           "Pu").split()
# A nuclide for each element with no natural abundance: photon data is per element.
UNSTABLE = {"Tc": "Tc99", "Pm": "Pm147", "Po": "Po209", "At": "At211", "Rn": "Rn222", "Fr": "Fr223",
            "Ra": "Ra226", "Ac": "Ac227", "Pa": "Pa231", "Np": "Np237", "Pu": "Pu239"}


def loglog(x, xs, ys):
    """Log-log interpolation, zero outside the table."""
    x, xs, ys = np.asarray(x, float), np.asarray(xs, float), np.asarray(ys, float)
    out = np.exp(np.interp(np.log(x), np.log(xs), np.log(np.maximum(ys, 1e-300))))
    return np.where((x < xs[0]) | (x > xs[-1]), 0.0, out)


AIR = mass_energy_absorption_coefficient("air")
ICRP = yamc.data.dose_coefficients("photon", geometry="AP", data_source="icrp116")
RESPONSES = {
    "air": lambda e: e * loglog(e, AIR.energy, AIR.coefficients),
    "effective": lambda e: loglog(e, ICRP.energy, ICRP.coefficients),
}


def run(composition, fraction_type, energy, particles, seed=1):
    """{response: (build-up, relative sigma)} for a half-space of `composition` at `energy` eV."""
    material = yamc.Material(composition=composition, density=1.0, fraction_type=fraction_type,
                             temperature=294)
    # Mass fractions by mass number: they only set the geometry's scale in cm.
    masses = {n: d * int(re.match(r"[A-Za-z]+(\d+)", n).group(1))
              for n, d in material.get_atoms_per_barn_cm().items()}
    total = sum(masses.values())
    mu = sum(m / total * mass_attenuation_coefficient(re.match(r"[A-Za-z]+", n).group(0))
             .interpolate(energy) for n, m in masses.items())  # density 1 g/cm3
    mfp = 1.0 / mu
    depth, width = DEPTH * mfp, WIDTH * mfp
    def side(axis, at):
        return yamc.Plane(axis, at, boundary="reflective")

    lateral = (side("x", -width / 2).above & side("x", width / 2).below
               & side("y", -width / 2).above & side("y", width / 2).below)
    top = yamc.Plane("z", 0.0)
    slab = yamc.Cell(region=lateral & yamc.Plane("z", -depth, boundary="vacuum").above & top.below,
                     material=material)
    above = yamc.Cell(region=lateral & top.above & yamc.Plane("z", mfp, boundary="vacuum").below)
    edges = np.unique(np.r_[np.geomspace(1e3, energy * (1 - 1e-6), 300), energy * (1 + 1e-6)])
    tally = yamc.Tally(scores=["current-net"], surfaces=top, cosine_bins=COSINES, energy_bins=edges,
                       particle="photon", name="out")
    box = yamc.RegularRectangularMesh(lower_left=[-width / 2, -width / 2, -depth],
                                      upper_right=[width / 2, width / 2, 0.0], shape=[1, 1, 1])
    model = yamc.Model(geometry=yamc.Geometry([slab, above]), tallies=[tally], verbose=[],
                       source=yamc.PhotonSource(position=yamc.sources.MeshDistribution(box, [1.0]),
                                                energy=energy),
                       photon_cutoff_energy=1e3)
    result = model.simulate_transport(total_particles=particles, seed=seed)[tally]
    n_e, n_c = len(edges) - 1, len(COSINES) - 1
    mean = np.reshape(result.mean, -1)
    sd = np.reshape(result.standard_deviation, -1)
    # The tally's axes are (score, cosine, energy).
    mean, sd = mean.reshape(n_c, n_e).T, sd.reshape(n_c, n_e).T
    c = np.asarray(COSINES)
    per_cos = 2.0 / (c[:-1] + c[1:])  # mean of 1/mu over a bin, weighted by the current
    mid = np.sqrt(edges[:-1] * edges[1:])
    mid[-1] = energy
    out = {}
    for name, response in RESPONSES.items():
        r = response(mid)
        r0 = float(response(energy))
        if r0 <= 0.0:
            out[name] = (float("nan"), float("nan"))
            continue
        weights = per_cos[None, :] * r[:, None]
        # flux per unit area over q / (2 mu): areas and q cancel against width^2 * depth.
        scale = 2.0 * mu * depth / r0
        value = scale * float((mean * weights).sum())
        sigma = scale * float(np.sqrt(((sd * weights) ** 2).sum()))
        out[name] = (value, sigma / value)
    return out


def element_composition(z):
    symbol = SYMBOLS[z - 1]
    return {UNSTABLE.get(symbol, symbol): 1.0}


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "material":
        comp, ftype, energy = json.loads(sys.argv[2]), sys.argv[3], float(sys.argv[4])
        particles = int(sys.argv[5]) if len(sys.argv) > 5 else 400_000
        print(json.dumps({k: [round(v[0], 4), round(v[1], 4)] for k, v in
                          run(comp, ftype, energy, particles).items()}))
    elif mode == "table":
        path = sys.argv[2]
        particles = int(sys.argv[3]) if len(sys.argv) > 3 else 400_000
        with open(path, "w") as f:
            f.write("# Contact-dose build-up of a half-space, by yamc photon transport "
                    "(tools/contact_buildup.py).\n# Z,E_eV,air,effective\n")
            for z in ELEMENTS:
                for e_mev in ENERGIES:
                    b = run(element_composition(z), "atom", e_mev * 1e6, particles)
                    f.write(f"{z},{e_mev * 1e6:.6g},{b['air'][0]:.4f},{b['effective'][0]:.4f}\n")
                    f.flush()
                    print(z, e_mev, b, flush=True)
