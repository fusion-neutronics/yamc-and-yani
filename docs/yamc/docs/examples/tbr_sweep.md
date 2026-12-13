# What TBR does my blanket give, and how does it change with Li6 enrichment and thickness?

A fusion power plant has to breed the tritium it burns, so the first question a
blanket design faces is its tritium breeding ratio (TBR): tritium made per
fusion neutron. Above 1, with some margin for losses and the tritium held up in
the plant, the design can be self-sufficient. This example builds a lithium-lead
blanket, works out its TBR, and then sweeps the two choices that set it, the
Li6 enrichment and the breeder thickness, to find the designs that clear a
target of 1.15.

The model is a sphere: a 4 m radius plasma with a 14.06 MeV point source at its
centre, a 2 cm Eurofer first wall, the lithium-lead breeder, and a 30 cm steel
shield behind it. A sphere covers every direction, with no ports, divertor or
structure in the breeder, so its TBR is the most a design could give; it is the
right model for comparing choices, and a real blanket loses some of it.

## Materials

The first wall is Eurofer, the shield is SS316 from the
[PNNL collection](../materials.md#material-collections), and the breeder is the
lead-lithium eutectic, 17% lithium by atoms, with its lithium
[enriched](../materials.md#enrichment) in Li6. The breeder is built by a function because
the sweep changes its enrichment.

```python
import matplotlib.pyplot as plt

import yamc

yamc.neutron_cross_section_data = "endf-b8.1"

eurofer = yamc.Material(
    composition={"Fe": 0.89, "Cr": 0.09, "W": 0.011, "Mn": 0.004, "V": 0.002, "C": 0.001},
    density=7.78,
    fraction_type="mass",
    name="eurofer",
)
steel = yamc.materials.pnnl.material("Steel, Stainless 316", name="steel")


def lead_lithium(enrichment):
    """Pb-17Li with its lithium enriched to `enrichment` percent Li6."""
    return yamc.Material(
        composition={"Pb": 0.83, "Li": yamc.enriched(0.17, target="Li6", percent=enrichment)},
        density=9.4,
        name="lithium lead",
    )
```

## Geometry, source and tally

Concentric spheres make the four [cells](../geometry.md), with a vacuum
boundary on the outside. The [source](../sources.md) is the default
``NeutronSource``: a 14.06 MeV isotropic point at the origin. The
[tally](../tallies.md) scores ``"H3-production"`` in the breeder, which per
source neutron is the TBR, broken down with ``nuclides=`` into the tritium from
Li6 and from Li7.

```python
def blanket(enrichment, thickness):
    """The blanket model and its TBR tally, for a breeder `thickness` cm thick."""
    plasma = yamc.Sphere(radius=400.0)
    first_wall_back = yamc.Sphere(radius=402.0)
    breeder_back = yamc.Sphere(radius=402.0 + thickness)
    shield_back = yamc.Sphere(radius=432.0 + thickness, boundary="vacuum")
    breeder = yamc.Cell(
        region=first_wall_back.above & breeder_back.below, material=lead_lithium(enrichment), name="breeder"
    )
    geometry = yamc.Geometry(
        [
            yamc.Cell(region=plasma.below, name="plasma"),
            yamc.Cell(region=plasma.above & first_wall_back.below, material=eurofer, name="first wall"),
            breeder,
            yamc.Cell(region=breeder_back.above & shield_back.below, material=steel, name="shield"),
        ]
    )
    tbr = yamc.Tally(scores=["H3-production"], cells=breeder, nuclides=["Li6", "Li7"], name="tbr")
    model = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[tbr], verbose=[])
    return model, tbr
```

## One design

A starting design with natural lithium (7.6% Li6) and 60 cm of breeder,
[run](../simulate_transport.md) for 20,000 neutrons:

```python
model, tbr = blanket(enrichment=7.6, thickness=60.0)
result = model.simulate_transport(total_particles=20_000, seed=1)[tbr]
(li6, li7), (li6_err, li7_err) = result.mean, result.standard_deviation
print(f"TBR {li6 + li7:.3f}: Li6 {li6:.3f} +/- {li6_err:.3f}, Li7 {li7:.4f} +/- {li7_err:.4f}")
```

```text
TBR 0.938: Li6 0.917 +/- 0.007, Li7 0.0205 +/- 0.0002
```

Short of 1, and almost all of it from Li6: Li7 breeds only from neutrons above
about 3 MeV, through (n,n't), and in lithium lead most fast neutrons are spent
first on the lead's (n,2n) reactions, which is what makes the lead worth having.
The design needs more Li6, more breeder, or both.

## The sweep

Four enrichments, from natural to 90%, and breeders from 20 to 100 cm thick.
Each design runs on its own seed, so the points are independent.

```python
enrichments = [7.6, 30.0, 60.0, 90.0]
thicknesses = [20.0, 40.0, 60.0, 80.0, 100.0]
sweep = {}
for i, enrichment in enumerate(enrichments):
    for j, thickness in enumerate(thicknesses):
        model, tbr = blanket(enrichment, thickness)
        result = model.simulate_transport(total_particles=20_000, seed=1 + 10 * i + j)[tbr]
        total = sum(result.mean)
        error = sum(s**2 for s in result.standard_deviation) ** 0.5
        sweep[enrichment, thickness] = (total, error, result.mean[1])

print("thickness  " + "".join(f"{e:>14.1f}%" for e in enrichments))
for thickness in thicknesses:
    row = "".join(f"{sweep[e, thickness][0]:>9.3f} +/-{sweep[e, thickness][1]:.3f}" for e in enrichments)
    print(f"{thickness:>6.0f} cm {row}")
```

```text
thickness             7.6%          30.0%          60.0%          90.0%
    20 cm     0.345 +/-0.004    0.637 +/-0.005    0.810 +/-0.006    0.920 +/-0.007
    40 cm     0.674 +/-0.006    1.036 +/-0.007    1.217 +/-0.008    1.313 +/-0.008
    60 cm     0.933 +/-0.007    1.281 +/-0.008    1.446 +/-0.009    1.479 +/-0.009
    80 cm     1.133 +/-0.008    1.418 +/-0.008    1.555 +/-0.009    1.591 +/-0.009
   100 cm     1.243 +/-0.008    1.505 +/-0.009    1.616 +/-0.009    1.638 +/-0.009
```

```python
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for enrichment in enrichments:
    ax.errorbar(
        thicknesses,
        [sweep[enrichment, t][0] for t in thicknesses],
        yerr=[2 * sweep[enrichment, t][1] for t in thicknesses],
        marker="o",
        capsize=3,
        label=f"{enrichment:g}% Li6",
    )
ax.axhline(1.15, color="grey", linestyle="--", label="target 1.15")
ax.set_xlabel("Breeder thickness [cm]")
ax.set_ylabel("TBR")
ax.legend()
fig.savefig("tbr_sweep.png", dpi=100)
```

![TBR against breeder thickness for four Li6 enrichments](tbr_sweep/tbr_sweep.png)

## What it shows

Both choices help, and each makes the other worth less:

- Enrichment matters most in a thin breeder. At 20 cm, going from natural
  lithium to 90% Li6 multiplies the TBR by 2.7; at 100 cm by only 1.3, because
  a thick breeder of natural lithium already catches most neutrons by the time
  they slow down to where Li6 absorbs them.
- Thickness saturates. At 90% Li6 the last 20 cm add 0.05, against 0.39 for
  the 20 cm from 20 to 40.
- Enrichment beyond about 60% buys little: at 60 cm and above, 90% gives at
  most 0.04 more than 60%.

The error bars are two standard deviations. One standard deviation is 1.2% of
the TBR or less, so every step in the table is far larger than the noise.

## Conclusion

To clear a TBR of 1.15 this blanket needs about 85 cm of lithium lead with
natural lithium, 50 cm at 30% Li6, 37 cm at 60% or 32 cm at 90% (reading
between the points of the sweep). Enrichment
past 60% saves only a few centimetres, so the practical choices are a thick
blanket with little enrichment, or about 40 cm at 60%. Allowing for the 10 to
20% a real blanket loses, the 60% enriched, 60 cm design (1.45) keeps a margin
the thinner ones do not.

The numbers are for a full-coverage sphere. Ports, the divertor, coolant
channels and structural steel in the breeder take neutrons away from the
lithium, and a real blanket design typically gives 10 to 20% less, so these
designs set the upper bound a detailed model would be checked against.
