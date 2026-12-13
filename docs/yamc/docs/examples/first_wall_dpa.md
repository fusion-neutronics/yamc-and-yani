# How many dpa does the first wall take in a full-power year?

Every fast neutron that crosses the first wall knocks atoms out of their places
in its lattice, and a structural steel loses ductility as these displacements
add up. A first wall's life is therefore set in displacements per atom (dpa).
The blanket here is the one the [TBR example](tbr_sweep.md) chose, 60 cm of
lithium lead at 60% Li6 behind a 2 cm Eurofer first wall, now with 2 mm of
tungsten armour on its plasma side. At 500 MW of fusion power, how many dpa a
year do the armour, the Eurofer and the shield behind the blanket take, and how
long does the first wall last?

**Uses:** the ``damage-energy`` score and a flux spectrum on cells
([Tallies](../tallies.md)), and displacement damage with self-shielding from
``transmute()`` ([Materials](../materials.md#displacement-damage)) as a check.

## Materials

The armour is tungsten, the first wall Eurofer, the breeder the lead-lithium
eutectic with its lithium enriched to 60% Li6, and the shield SS316 from the
[PNNL collection](../materials.md#material-collections). The transmutation data
are needed only for the check at the end.

```python
import matplotlib.pyplot as plt
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.transmutation_decay_data = "endf-b8.1"
yamc.transmutation_reactions = "endf-b8.1"
yamc.transmutation_fission_yields = "endf-b8.1"

tungsten = yamc.Material(composition={"W": 1.0}, density=19.3, name="tungsten")
eurofer = yamc.Material(
    composition={"Fe": 0.89, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "C": 0.001},
    density=7.78,
    fraction_type="mass",
    name="eurofer",
)
breeder = yamc.Material(
    composition={"Pb": 0.83, "Li": yamc.enriched(0.17, target="Li6", percent=60.0)},
    density=9.4,
    name="lithium lead",
)
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")
```

## Geometry, source and tallies

Concentric spheres around a 4 m plasma, as in the TBR example, with the armour
added in front of the first wall. The source is the default ``NeutronSource``,
a 14.06 MeV isotropic point at the centre. Spherical shells have exact volumes,
so nothing has to be measured.

The ``damage-energy`` score (MT 444) is the energy that goes into displacing
atoms, in eV per source neutron. A second tally scores the flux spectrum in
the armour and the first wall on the 709 groups of CCFE-709, for the check at
the end.

```python
plasma = yamc.Sphere(radius=400.0)
armour_back = yamc.Sphere(radius=400.2)
first_wall_back = yamc.Sphere(radius=402.2)
breeder_back = yamc.Sphere(radius=462.2)
shield_back = yamc.Sphere(radius=492.2, boundary="vacuum")

armour = yamc.Cell(region=plasma.above & armour_back.below, material=tungsten, name="armour")
first_wall = yamc.Cell(region=armour_back.above & first_wall_back.below, material=eurofer, name="first wall")
shield = yamc.Cell(region=breeder_back.above & shield_back.below, material=steel, name="shield")
geometry = yamc.Geometry(
    [
        yamc.Cell(region=plasma.below, name="plasma"),
        armour,
        first_wall,
        yamc.Cell(region=first_wall_back.above & breeder_back.below, material=breeder, name="breeder"),
        shield,
    ]
)

damage = yamc.Tally(scores=["damage-energy"], cells=[armour, first_wall, shield], name="damage")
wall_spectrum = yamc.Tally(
    scores=["flux"], cells=[armour, first_wall], energy_group_structure="CCFE-709", name="spectrum"
)
model = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[damage, wall_spectrum], verbose=[])
results = model.simulate_transport(total_particles=1_000_000)
```

## From damage energy to dpa

The NRT model turns damage energy into displacements: a recoil that leaves
damage energy ``T`` displaces ``0.8 T / (2 E_d)`` atoms, where ``E_d`` is the
displacement threshold, 90 eV for tungsten and 40 eV for iron and chromium
(ASTM E521). Dividing by the cell's atoms and multiplying by the neutrons in a
year gives dpa per full-power year (FPY). 500 MW of D-T fusion makes 1.77e20
neutrons a second, 400 MW of them, and over the 201 m² of the first wall that
is a neutron wall load of 2.0 MW/m²:

```python
neutrons_per_second = 500e6 / (17.59e6 * 1.602176634e-19)
seconds_per_year = 365.25 * 24 * 3600
area = 4 * np.pi * 4.0**2  # m2
wall_load = neutrons_per_second * 14.06e6 * 1.602176634e-19 / area / 1e6  # MW/m2
print(f"{neutrons_per_second:.3g} neutrons/s, wall load {wall_load:.2f} MW/m2")

parts = [  # name, cell, material, displacement threshold in eV
    ("armour", armour, tungsten, 90.0),
    ("first wall", first_wall, eurofer, 40.0),
    ("shield", shield, steel, 40.0),
]
dpa_per_fpy = {}
for i, (name, cell, material, threshold) in enumerate(parts):
    assert cell.volume is not None  # exact, for a spherical shell
    atoms = sum(material.get_atoms_per_barn_cm().values()) * 1e24 * cell.volume
    energy = results[damage].mean[i]  # eV per source neutron
    error = results[damage].standard_deviation[i] / energy
    dpa_per_fpy[name] = 0.8 * energy / (2 * threshold) / atoms * neutrons_per_second * seconds_per_year
    print(f"{name:>10}: {dpa_per_fpy[name]:6.2f} dpa/FPY  ({error:.1%} statistical error)")
```

```text
1.77e+20 neutrons/s, wall load 1.99 MW/m2
    armour:   4.88 dpa/FPY  (0.1% statistical error)
first wall:  18.87 dpa/FPY  (0.1% statistical error)
    shield:   0.43 dpa/FPY  (0.2% statistical error)
```

## A check through transmute()

``transmute()`` with ``displacement_damage=True`` computes the same dpa by
another route: it folds each nuclide's MT 444 cross section against a group
spectrum, and takes each element's displacement threshold from its own table.
Within each group the flux inside a dense material dips at the energies where
its own cross sections peak, which a fold of the group flux cannot see, so
each layer is given its thickness as a
[self-shielding](../materials.md#resonance-self-shielding) shape. Fed the
armour's and the first wall's spectra from the transport run, a year at full
power should give what the damage-energy tally gave:

```python
per_second = results.with_source_strength(neutrons_per_second)[wall_spectrum].to("1/(cm2 s)")
flux = np.array(per_second.mean).reshape(2, -1)  # one row of 709 groups per cell
edges = np.array(yamc.group_structure("CCFE-709"))
for row, (name, cell, material, _), thickness in zip(flux, parts, [0.2, 2.0]):
    spectrum_source = yamc.NeutronSource(energy=yamc.sources.Histogram(edges.tolist(), row.tolist()))
    year = yamc.PulseSchedule([yamc.Pulse(rate=row.sum(), duration=(1, "a"), source=spectrum_source)])
    shielded = material.transmute(
        schedule=year, displacement_damage=True, self_shielding_shape=yamc.shapes.FoilLump(thickness=thickness)
    )
    unshielded = material.transmute(schedule=year, displacement_damage=True)
    dpa = shielded.get_dpa(material_id=material.id)
    dpa_unshielded = unshielded.get_dpa(material_id=material.id)
    info = shielded.get_displacement_damage_info(material_id=material.id)
    assert dpa and dpa_unshielded and info  # None only for a material the run does not have
    used = info["displacement_energies"]
    thresholds_used = ", ".join(f"{e} {used[e]['energy']:g} eV" for e in ("W", "Fe", "Cr") if e in used)
    print(f"{name:>10}: {dpa[-1]:6.2f} dpa/FPY from transmute(), {dpa_per_fpy[name]:6.2f} from the tally")
    print(f"{'':>10}  {dpa_unshielded[-1]:6.2f} without self-shielding; thresholds used: {thresholds_used}")
```

```text
    armour:   4.89 dpa/FPY from transmute(),   4.88 from the tally
              4.89 without self-shielding; thresholds used: W 90 eV
first wall:  18.98 dpa/FPY from transmute(),  18.87 from the tally
             20.02 without self-shielding; thresholds used: W 90 eV, Fe 40 eV, Cr 40 eV
```

## Where the damage comes from

The spectra in the armour and the first wall, per unit lethargy, show which
neutrons do the damage. The 14 MeV peak is the uncollided source; everything
below it has scattered at least once, most of it back out of the breeder. The
dips from about 28 keV up are iron's resonances, where the steel depresses its
own flux:

```python
lethargy = np.log(edges[1:] / edges[:-1])
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for row, (name, *_) in zip(flux, parts):
    ax.step(edges[1:], row / lethargy, where="pre", label=name)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1e2, 2e7)
ax.set_xlabel("energy [eV]")
ax.set_ylabel("flux per unit lethargy [1/(cm2 s)]")
ax.legend()
fig.savefig("first_wall_spectrum.png", dpi=100)
```

![Neutron spectra in the armour and the first wall](first_wall_dpa/first_wall_spectrum.png)

## What it shows

- The Eurofer takes about four times the dpa of the tungsten in front of it,
  18.9 against 4.9 a year. The two see the same spectrum, so the 2 mm of
  armour hardly shields the steel; a tungsten atom is heavy and has more than
  twice iron's displacement threshold, so the same neutrons displace fewer of
  them.
- Per MW/m² of neutron wall load the Eurofer takes 9.5 dpa a year. That ratio
  carries over to a machine with another wall load far better than the
  absolute value does.
- The blanket protects what is behind it: the shield, behind 60 cm of lithium
  lead, takes 0.43 dpa a year, 44 times less than the first wall.
- The two routes agree to within 1% once ``transmute()`` is given each
  layer's thickness. Without it the Eurofer's dpa comes out 6% high: the tally
  follows each neutron through iron's resonances, where the flux inside the
  dense steel dips at the energies its cross sections peak, while an
  unshielded fold weights each group's cross section by a flat flux. The thin
  tungsten armour, whose damage comes from neutrons above its resonances,
  hardly changes.

## Conclusion

At a neutron wall load of 2.0 MW/m², the Eurofer first wall takes about
19 dpa per full-power year and the tungsten armour about 5. A first wall whose
steel is allowed 20 dpa lasts about one full-power year at this load, and one
allowed 50 dpa about two and a half. The shield behind the blanket, at under
half a dpa a year, lasts the life of the machine.

A full-coverage sphere returns more neutrons into the first wall than a real
machine with ports and a divertor, and a torus spreads the wall load unevenly,
so a detailed model would show a peak above this average and less elsewhere.
