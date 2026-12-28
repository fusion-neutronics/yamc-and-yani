import yamc

# Configure cross section data paths
yamc.neutron_cross_section_data = {
    "Be9": "tests/Be9.arrow",
    "Fe54": "tests/Fe54.arrow",
    "Fe56": "tests/Fe56.arrow",
    "Fe57": "tests/Fe57.arrow",
    "Fe58": "tests/Fe58.arrow",
    "Li6": "tests/Li6.arrow",
    "Li7": "tests/Li7.arrow",
    "Pb208": "tests/Pb208.arrow",  # Added for product examples
}

print("=== Basic Nuclide Properties ===")
nuc1 = yamc.Nuclide('Li6')
print(f"Nuclide: {nuc1.name}")
print(f"Element: {nuc1.element}")
print(f"Atomic number: {nuc1.atomic_number}")
print(f"Mass number: {nuc1.mass_number}")
print(f"Available temperatures: {nuc1.available_temperatures}")
reaction_mts = nuc1.reaction_mts
if reaction_mts:
    print(f"Available reaction MTs: {reaction_mts[:10]}...")  # Show first 10
else:
    print("No reaction MTs available")

print("\n=== Cross Section Data ===")
# Get cross section data using both MT number and reaction name
energy, micro_n_gamma = nuc1.microscopic_cross_section(reaction='(n,gamma)', temperature='294')
energy, micro_mt_3 = nuc1.microscopic_cross_section(reaction=3, temperature='294')

print(f"(n,gamma) cross section at 1 eV: {micro_n_gamma[0]:.6f} barns")
print(f"MT 3 cross section at 1 eV: {micro_mt_3[0]:.6f} barns")
print(f"Energy grid points: {len(energy)}")

print("\n=== Reaction Products and Angular Distributions ===")
nuc_pb = yamc.Nuclide('Pb208')
nuc_pb.read_nuclear_data('tests/Pb208.arrow')
reactions = nuc_pb.reactions['294']

for mt, reaction in list(reactions.items())[:5]:
    for product in reaction.products[:1]:
        print(f"\n--- Reaction MT {mt} ---")
        print(f"  Particle: {product.particle}")
        print(f"  Emission mode: {product.emission_mode}")
        print(f"  Distribution types: {product.distribution_types}")

# Two-body scattering fixes the energy from the angle, so elastic scattering
# has an angle distribution alone
elastic = reactions[2].products[0]
print(f"\nElastic scattering cosine at 1 MeV: {elastic.angle_distribution.sample(1e6):.3f}")

# The other products have an energy distribution too
two_n = reactions[16].products[0]
outgoing_energy, mu = two_n.sample(14.06e6)
print(f"(n,2n) neutron at 14.06 MeV: E_out = {outgoing_energy:.2e} eV, mu = {mu:.3f}")

print("\n=== Reaction Sampling ===")
# Demonstrate reaction sampling (Monte Carlo physics)
print("Sampling reactions at different energies:")
energies_to_test = [1e-3, 1.0, 1e6, 14.1e6]  # thermal, eV, MeV, 14.1 MeV

for energy in energies_to_test:
    reaction = nuc1.sample_reaction(energy=energy, temperature='294', seed=42)
    if reaction:
        print(f"  Energy {energy:.1e} eV -> MT {reaction['mt_number']}")
    else:
        print(f"  Energy {energy:.1e} eV -> No reaction sampled")
