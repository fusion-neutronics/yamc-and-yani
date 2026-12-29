"""The whole of a small simulation: how much tritium a lithium shell breeds."""
import yamc

yamc.nuclear_data = "endf-b8.1"

# A 14 MeV neutron source in the middle of a hollow sphere of lithium.
inner = yamc.Sphere(radius=10)
outer = yamc.Sphere(radius=110, boundary="vacuum")
lithium = yamc.Material(composition={"Li": 1.0}, density=0.534)
cavity = yamc.Cell(region=inner.below)
blanket = yamc.Cell(region=inner.above & outer.below, material=lithium)

tritium = yamc.Tally(scores=["H3-production"], cells=blanket, name="tritium")
model = yamc.Model(
    geometry=yamc.Geometry([cavity, blanket]),
    source=yamc.NeutronSource(energy=14.06e6),
    tallies=[tritium],
)

result = model.simulate_transport(total_particles=10_000)[tritium]
print(f"{result.mean[0]:.3f} +/- {result.standard_deviation[0]:.3f} tritons per source neutron")

model.plot().to_html("model.html")
print("Wrote model.html")
