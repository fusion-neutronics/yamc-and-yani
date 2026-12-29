"""Flux spectra in spheres of different elements, one curve per source.

Each element is a shell around a point source: 14 MeV neutrons, scored as
neutrons and as the photons they make, and 1 MeV photons.
"""
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.nuclear_data = "endf-b8.1"
PARTICLES = 100_000

inner = yamc.Sphere(radius=1.0)
outer = yamc.Sphere(radius=35.0, boundary="vacuum")


def spectra(element):
    """(label, energy bin edges, flux per unit lethargy, its error) of each curve."""
    material = yamc.Material(composition={element: 1.0}, density=1.0)
    shell = yamc.Cell(region=inner.above & outer.below, material=material)
    geometry = yamc.Geometry([yamc.Cell(region=inner.below), shell])

    neutrons = yamc.Tally(
        cells=shell, particle="neutron", energy_bins="VITAMIN-J-175", scores=["flux"],
        name="neutrons from 14 MeV neutrons")
    secondary = yamc.Tally(
        cells=shell, particle="photon", energy_bins="CCFE-24-PHOTON", scores=["flux"],
        name="photons from 14 MeV neutrons")
    primary = yamc.Tally(
        cells=shell, particle="photon", energy_bins="CCFE-24-PHOTON", scores=["flux"],
        name="photons from 1 MeV photons")

    for source, tallies in [
        (yamc.NeutronSource(energy=14.06e6), [neutrons, secondary]),
        (yamc.PhotonSource(energy=1e6), [primary]),
    ]:
        model = yamc.Model(
            geometry=geometry, tallies=tallies, source=source,
            transport_secondary_photons=True)
        results = model.simulate_transport(total_particles=PARTICLES, seed=1)
        for tally in tallies:
            edges = np.array(tally.energy_bins)
            lethargy = np.log(edges[1:] / edges[:-1])
            flux = np.ravel(results[tally].mean) / lethargy
            error = np.ravel(results[tally].standard_deviation) / lethargy
            yield tally.name, edges, flux, error


for element in ["Li", "Fe", "Pb"]:
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, edges, flux, error in spectra(element):
        curve = ax.stairs(flux, edges, label=label)
        centres = np.sqrt(edges[1:] * edges[:-1])
        ax.errorbar(centres, flux, yerr=error, fmt="none", color=curve.get_edgecolor())
    ax.set(
        xscale="log", yscale="log", xlabel="Energy (eV)",
        ylabel="Flux per unit lethargy (particle cm per source particle)",
        title=f"Flux spectra in a 35 cm sphere of {element}")
    ax.legend()
    fig.savefig(f"flux_spectra_{element}.png", dpi=150)
    plt.close(fig)
    print(f"Wrote flux_spectra_{element}.png")
