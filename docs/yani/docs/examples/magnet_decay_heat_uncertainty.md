# How well is a magnet's decay heat known?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

A decay heat from an activation code is only as good as the cross sections,
half-lives and decay energies behind it, and each has an evaluated
uncertainty. Whether a superconducting magnet's cryoplant can be sized on the
calculated value, or needs a margin, depends on how large that uncertainty
is. This example puts a nuclear-data uncertainty on the decay heat of the
winding pack from the [magnet decay heat example](magnet_decay_heat.md), and
says which inputs it comes from and which have no uncertainty data at all.

## Installing

```bash
pip install yani
```

## The winding pack

The spectrum and the winding pack are those of the
[magnet decay heat example](magnet_decay_heat.md): a 316L jacket, copper,
Nb3Sn and glass insulation, mixed by volume, behind the blanket and vacuum
vessel. For a real machine the spectrum comes from a transport calculation,
which [yamc](https://fusion-neutronics.github.io/yamc-and-yani/yamc/) does
with its
[flux spectrum tally](https://fusion-neutronics.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra);
its statistical uncertainty can be passed in too, as `flux_standard_deviation` on the
`Pulse`.

```python
import yani

yani.neutron_cross_section_data = "tendl-2025"
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_branch_ratios = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"      # TENDL has no decay data
yani.transmutation_fission_yields = "endf-b8.1"  # nor fission yields

magnet_spectrum = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e2, 1e4, 1e5, 1e6, 5e6, 1.5e7],
        probabilities=[0.25, 0.15, 0.17, 0.13, 0.17, 0.11, 0.02],
    )
)

pnnl = yani.materials.pnnl
winding_pack = yani.Material.mix_materials(
    [
        pnnl.material("Steel, Stainless 316L"),
        pnnl.material("Copper"),
        yani.Material(composition={"Nb": 3, "Sn": 1}, density=8.9),
        pnnl.material("Fiberglass, Type E"),
    ],
    [0.50, 0.25, 0.10, 0.15],
    fraction_type="volume",
    name="winding pack",
)
```

## Irradiate with uncertainty

One full-power year at 5e9 n/cm²/s, then cooling steps that end at a minute,
an hour, a day, a month, a year and ten years after shutdown. Passing a
[`DataUncertainty`](../usage.md#nuclear-data-uncertainty) runs an ensemble
alongside the nominal solve, each replica with its cross sections, half-lives,
branching ratios and decay energies drawn from their evaluated
uncertainties, and stops when every standard deviation is known to 5%:

```python
cooling = yani.cooldown_to([(1, "min"), (1, "h"), (1, "d"), (30, "d"), (1, "a"), (10, "a")])
labels = ["1 minute", "1 hour", "1 day", "1 month", "1 year", "10 years"]
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=5e9, duration=(1, "a"), source=magnet_spectrum)] + cooling
)
results = winding_pack.transmute(
    schedule=schedule, data_uncertainty=yani.DataUncertainty(seed=1)
)
```

The ensemble is a few hundred solves of a material with hundreds of nuclides:
this one took about 50 minutes on four cores.

## Read the decay heat with its spread

`get_decay_heat_uncertainty` gives an `Estimate` per step: the nominal value,
and the standard deviation over the ensemble. When the decay photon lines are
sampled, the gamma part of the heat has a range rather than one spread,
because the decay data do not say how a nuclide's line intensities are
correlated: `standard_deviation` takes them as independent and `standard_deviation_correlated` as
fully correlated.

```python
for step, label in enumerate(labels, start=2):    # step 1 is shutdown
    heat = results.get_decay_heat_uncertainty(winding_pack.id, step, units="W/m3")
    low, high = heat.relative_standard_deviation, heat.relative_standard_deviation_correlated
    assert low is not None and high is not None
    print(f"{label:>9}: {heat.nominal:.3g} W/m3, {low:.1%} to {high:.1%}")
```

```text
 1 minute: 5.43 W/m3, 1.6% to 1.7%
   1 hour: 3.51 W/m3, 1.9% to 2.1%
    1 day: 0.662 W/m3, 2.1% to 2.1%
  1 month: 0.124 W/m3, 8.2% to 8.2%
   1 year: 0.0203 W/m3, 8.9% to 8.9%
 10 years: 0.00152 W/m3, 17.4% to 17.4%
```

For the first day the decay heat is known to about 2%. It is mostly Cu64
then, made by capture on Cu63, one of the best-measured cross sections there
is. After a month it is 8%, and after ten years 17%, as the heat passes to
nuclides made by threshold reactions such as Ni58(n,p)Co58 and Fe54(n,p)Mn54,
whose cross sections are known far less well. The two ends of each range
barely differ: the unstated correlations between photon intensities matter
for the gamma heat only when one or two lines carry most of it.

## Where it comes from, and what has no data

```python
by_nuclide = results.get_decay_heat_uncertainty(
    winding_pack.id, 4, units="W/m3", by_nuclide=True   # one day after shutdown
)
for name, heat in sorted(by_nuclide.items(), key=lambda kv: -kv[1].nominal)[:5]:
    assert heat.relative_standard_deviation is not None
    print(f"{name:>8}: {heat.nominal:.3g} W/m3 +- {heat.relative_standard_deviation:.1%}")

info = results.get_data_uncertainty_info(winding_pack.id)
assert info is not None
print(f"{info['samples']} replicas, converged: {info['converged']}")
print(f"{info['rate_fraction_covered_total']:.0%} of the reaction rate has a covariance")
```

```text
    Cu64: 0.447 W/m3 +- 1.0%
    Co58: 0.0887 W/m3 +- 13.8%
   Sn125: 0.0248 W/m3 +- 7.8%
    Mn54: 0.0176 W/m3 +- 19.4%
    Cr51: 0.0149 W/m3 +- 2.8%
384 replicas, converged: True
42% of the reaction rate has a covariance
```

The breakdown says where the spread comes from: Cu64's 1% against Co58's 14%
and Mn54's 19%. The run took 384 replicas to know every standard deviation to
5%, more than the minimum of 128, since the stopping rule allows for outputs
with heavy tails.

The last line is the one to read before quoting any of these numbers: only
42% of the production in the winding pack was driven from energies where the
evaluation states a variance for the reaction. The rest is sampled as if it
were known exactly, so the spreads above are a lower bound.
`info["rate_fraction_covered"]` gives the share channel by channel, and
`info["no_covariance_data"]` names the nuclides with no covariance at all.
