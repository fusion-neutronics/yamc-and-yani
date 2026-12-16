# How far can the nuclear data move a TBR and a waste class?

A tritium breeding ratio from a million histories can carry a statistical error
of a tenth of a per cent, but the cross sections it was computed with are only
known to a few per cent. The same goes for the activity of the steel the
neutrons pass through. How large is the uncertainty the nuclear data brings,
and which evaluations does it come from?

**Uses:** ``simulate_transport(data_uncertainty=...)`` and its per-nuclide
variance, ``Material.transmute(data_uncertainty=...)`` with ``attribution``,
and ``get_activity_uncertainty`` ([Results](../results.md#nuclear-data-uncertainty-diagnostics),
[Materials](../materials.md#nuclear-data-uncertainty)).

## The model

A D-T source in the middle of a 4 m sphere of plasma, a 2 cm Eurofer first
wall, 60 cm of lithium lead enriched to 60% Li6, and a 30 cm steel shield. The
TBR is the tritium made in the breeder per source neutron. The shield's flux
spectrum is tallied too, for its activation below.

```python
import numpy as np

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"
yamc.transmutation_decay_data = "endf-b8.1"
yamc.transmutation_reactions = "endf-b8.1"
yamc.transmutation_fission_yields = "endf-b8.1"

eurofer = yamc.Material(
    composition={"Fe": 0.89, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "C": 0.001},
    density=7.78,
    fraction_type="mass",
    name="eurofer",
)
breeder = yamc.Material(
    composition={"Pb": 0.83, "Li": yamc.enriched(0.17, target="Li6", percent=60.0)}, density=9.4, name="lithium lead"
)
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")

radii = [400.0, 402.0, 462.0, 492.0]
spheres = [yamc.Sphere(radius=r) for r in radii[:-1]] + [yamc.Sphere(radius=radii[-1], boundary="vacuum")]
fills = [eurofer, breeder, steel]
cells = [
    yamc.Cell(
        region=spheres[i].above & spheres[i + 1].below, material=fill, name=fill.name,
        volume=4 / 3 * np.pi * (radii[i + 1] ** 3 - radii[i] ** 3),
    )
    for i, fill in enumerate(fills)
]
geometry = yamc.Geometry([yamc.Cell(region=spheres[0].below, name="plasma"), *cells])

tbr = yamc.Tally(scores=["H3-production"], cells=cells[1], name="tbr")
shield_spectrum = yamc.Tally(
    scores=["flux"], cells=cells[2], energy_bins="CCFE-709", name="shield spectrum"
)
model = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[tbr, shield_spectrum], verbose=[])
```

## The TBR and its nuclear-data uncertainty

``data_uncertainty`` runs the transport once, and scores every history again
for each of a set of replicas, each with its own draw of the cross sections
from their evaluated covariances. The spread across the replicas, less the
part of it that is Monte Carlo noise, is the nuclear-data uncertainty. The
first-order variance is also split by nuclide.

```python
results = model.simulate_transport(
    total_particles=50_000, seed=1, data_uncertainty=yamc.DataUncertainty(seed=1, sources=["cross_sections"])
)
result = results["tbr"]
assert result.nuclear_data_standard_deviation is not None
assert result.nuclear_data_variance_by_nuclide is not None
print(
    f"TBR {result.mean[0]:.4f}  +/- {result.standard_deviation[0]:.4f} statistical"
    f"  +/- {result.nuclear_data_standard_deviation[0]:.4f} nuclear data"
)
by_nuclide = {nuclide: variance[0] for nuclide, variance in result.nuclear_data_variance_by_nuclide.items()}
total = sum(by_nuclide.values())
for nuclide, variance in sorted(by_nuclide.items(), key=lambda kv: -kv[1])[:5]:
    print(f"  {nuclide:>6}: {variance / total:6.1%} of the variance")
```

```text
TBR 1.4292  +/- 0.0054 statistical  +/- 0.0593 nuclear data
   Pb208:  79.8% of the variance
   Pb207:  10.3% of the variance
    Fe56:   5.1% of the variance
   Pb206:   2.9% of the variance
     Li6:   0.7% of the variance
```

## The shield's activity and where its uncertainty comes from

The shield is irradiated for two full-power years in its own spectrum at 500 MW
of fusion power and cooled for ten. ``Material.transmute`` with
``data_uncertainty`` solves the schedule again for each replica, with the
activation cross sections, half-lives, decay branching, decay energies and
photon lines all drawn. ``attribution=True`` also resamples each source alone,
and names the evaluations a nuclide's spread comes from. Left to itself the run
adds replicas until every standard deviation is known to 5%, about 200 of
them. Each replica rebuilds the resonance ranges of the steel's nuclides from
drawn parameters, so here ``samples=16`` caps it: each standard deviation is
then known to about ±18%, enough to say how large it is and where it comes
from.

```python
neutrons_per_second = 500e6 / (17.59e6 * 1.602176634e-19)
groups = np.array(results.with_source_strength(neutrons_per_second)["shield spectrum"].to("1/(cm2 s)").mean)
steel.transmutable, steel.volume = True, 1.0
shape = yamc.NeutronSource(energy=yamc.sources.Histogram("CCFE-709", groups.tolist()))
schedule = yamc.PulseSchedule(
    [yamc.Pulse(source=shape, rate=groups.sum(), duration=(2, "a")), yamc.Cooldown((1, "d")), yamc.Cooldown((10, "a"))]
)
run = steel.transmute(schedule=schedule, data_uncertainty=yamc.DataUncertainty(seed=1, samples=16, attribution=True))

for step, when in ((2, "a day after shutdown"), (3, "ten years after")):
    activity = run.get_activity_uncertainty(material_id=steel.id, step=step)
    print(f"{when:>22}: {activity.nominal:.3g} Bq/cm3 +/- {activity.relative_standard_deviation:.1%} ({activity.replicas} replicas)")
    for nuclide, estimate in sorted(
        run.get_activity_uncertainty(material_id=steel.id, step=step, by_nuclide=True).items(),
        key=lambda kv: -kv[1].nominal,
    )[:3]:
        print(f"{nuclide:>30}: {estimate.nominal / activity.nominal:5.1%} of it, +/- {estimate.relative_standard_deviation:.1%}")
```

```text
  a day after shutdown: 2.43e+10 Bq/cm3 +/- 3.4% (16 replicas)
                          Cr51: 27.4% of it, +/- 2.9%
                          Mo99: 25.9% of it, +/- 3.8%
                       Tc99_m1: 24.9% of it, +/- 3.9%
       ten years after: 3.62e+08 Bq/cm3 +/- 10.8% (16 replicas)
                          Fe55: 88.9% of it, +/- 12.1%
                          Ni63: 10.4% of it, +/- 1.7%
                          Co60:  0.4% of it, +/- 0.9%
```

Which data does the spread of the nuclide that dominates after ten years come
from?

```python
nuclide = max(
    run.get_activity_uncertainty(material_id=steel.id, step=3, by_nuclide=True).items(),
    key=lambda kv: kv[1].nominal,
)[0]
breakdown = run.get_uncertainty_breakdown(material_id=steel.id, nuclide=nuclide, step=3)
assert breakdown is not None  # None unless attribution=True
print(f"{nuclide}: share of its variance by source")
for source, variance in sorted(breakdown["by_source"].items(), key=lambda kv: -kv[1]):
    print(f"  {source:>16}: {variance / breakdown['variance']:6.1%}")
print("largest single contributors:")
for source, contributor, reaction, variance in breakdown["contributors"][:4]:
    print(f"  {source:>16}: {contributor} {reaction or '(whole evaluation)'}: {variance / breakdown['variance']:6.1%}")
```

```text
Fe55: share of its variance by source
    cross_sections:  97.8%
         half_life:   0.3%
   decay_branching:   0.0%
      decay_energy:   0.0%
  decay_photon_lines:   0.0%
     fission_yield:   0.0%
     flux_spectrum:   0.0%
  isomer_branching:   0.0%
largest single contributors:
    cross_sections: Fe54 (whole evaluation): 119.9%
    cross_sections: Fe54 (n,gamma): 119.9%
         half_life: Fe55 (whole evaluation):   0.6%
    cross_sections: Fe56 (whole evaluation):   0.5%
```

The cross sections carry almost all of it, and the contributors, first order
in each evaluation's covariance and ranked by what they give Fe55, name the
one evaluation: Fe54's capture, which makes Fe55. Its first-order share comes
out above the whole, as sixteen replicas measure the total to about a third
of itself; the contributors say which evaluation to look at, and the total is
the resampled one. Fe56's (n,2n), the other way to Fe55, gives half a per cent.

## Conclusion

- **The nuclear data, not the particle count, limits the TBR.** Fifty
  thousand histories give the TBR to 0.4%, while the cross sections move it
  by 4%, eleven times as much. Four fifths of that variance is Pb208, whose
  (n,2n) multiplies the neutrons the lithium then captures; Li6 itself adds
  under 1%. More histories would not help; better Pb208 data would.
- **The shield's activity a day after shutdown is known to 3%, ten years
  after to 11%.** A day after, Cr51 and the Mo99 and Tc99m pair share it, each
  known to a few per cent. Ten years after, nine tenths of it is Fe55, whose
  production is uncertain by 12%, nearly all of it Fe54's capture cross
  section; that is the number a waste classification of this steel rests on.
- **Sixteen replicas say how large and where from, not to the last digit.**
  Each standard deviation above is itself uncertain by about a fifth. A run
  left to its default adds replicas until each is known to 5%.

