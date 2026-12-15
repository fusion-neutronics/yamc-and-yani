# Where does a vessel steel's Co60 come from?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

Co60 is the nuclide that sets the dose from activated steel for the first few
decades after shutdown. It can come from cobalt, a trace impurity that steel
makers can be asked to keep low, or from nickel, a main alloying element of
austenitic steel that cannot be removed. Which of the two dominates decides
whether a tighter cobalt specification is worth paying for. This example asks
yani where the Co60 in a vacuum vessel steel comes from, and does the same for
the other long-lived nuclides that decide its waste category.

## Installing

```bash
pip install yani
```

## Irradiate the steel

The vessel steel and spectrum are the ones in the
[vacuum vessel waste example](vacuum_vessel_waste.md): 316L(N)-IG with its
impurities at their specified maxima, including 0.05% cobalt, behind a
breeding blanket. For a real machine the spectrum comes from a transport
calculation, which
[yamc](https://fusion-neutronics.github.io/yamc-and-yani/yamc/) does with its
[flux spectrum tally](https://fusion-neutronics.github.io/yamc-and-yani/yamc/tallies/#neutron-and-photon-flux-spectra).
Six full-power years at 1e11 n/cm²/s:

```python
import yani

yani.neutron_cross_section_data = "tendl-2025"
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_branch_ratios = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"      # TENDL has no decay data
yani.transmutation_fission_yields = "endf-b8.1"  # nor fission yields

vessel_spectrum = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e2, 1e4, 1e5, 1e6, 5e6, 1.5e7],
        probabilities=[0.20, 0.12, 0.15, 0.13, 0.20, 0.15, 0.05],
    )
)

# 316L(N)-IG by mass, iron the balance, impurities at their specified maxima.
steel = yani.materials.fusion["316L(N)-IG-with-impurities"]

schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=1e11, duration=(6, "a"), source=vessel_spectrum)]
)
results = steel.transmute(schedule=schedule)
```

## Ask for the routes

[`get_production_routes`](../usage.md#production-routes) walks from the
nuclides the steel started with, and weights each route by what its own
reactions made over the step, so a route that a chain allows but that this
steel cannot take never appears. `reaction_depth=2` lets a route use two
neutron reactions, so a second capture on a product is counted too:

```python
for product in ["Co60", "Ni63", "Nb94", "C14"]:
    routes = results.get_production_routes(steel.id, product, step=1, reaction_depth=2)
    assert routes is not None
    print(product)
    for route in routes[:4]:
        print(f"  {route['route']:<36} {route['share']:6.1%}")
```

```text
Co60
  Co59(n,gamma)Co60                     65.7%
  Co59(n,gamma)Co60_m1(IT)Co60          23.4%
  Ni60(n,p)Co60_m1(IT)Co60               6.6%
  Ni60(n,p)Co60                          4.0%
Ni63
  Ni62(n,gamma)Ni63                     99.3%
  Cu63(n,p)Ni63                          0.4%
  Ni64(n,2n)Ni63                         0.3%
  Ni61(n,gamma)Ni62(n,gamma)Ni63         0.0%
Nb94
  Nb93(n,gamma)Nb94_m1(IT)Nb94          51.2%
  Nb93(n,gamma)Nb94                     38.7%
  Mo94(n,p)Nb94_m1(IT)Nb94               6.7%
  Mo94(n,p)Nb94                          2.2%
C14
  N14(n,p)C14                          100.0%
  N15(n,d)C14                            0.0%
  N15(n,np)C14                           0.0%
  C13(n,gamma)C14                        0.0%
```

Nine tenths of the Co60 comes from cobalt, by capture on Co59 straight to
Co60 or through its 10.5 minute isomer, and a tenth from Ni60(n,p). So in this
spectrum, at 0.05% cobalt, the cobalt specification is what controls Co60, and
halving it would nearly halve the Co60. The nickel route sets a floor: with
the cobalt taken out altogether, Ni60(n,p) still makes about a tenth as much.
That floor depends on the spectrum, since (n,p) needs fast neutrons and
capture is strongest at low energy. Behind more shielding the cobalt share
grows, and closer to the plasma the nickel share grows.

The others are each one reaction: Ni63 is capture on Ni62, which no
specification can avoid in a steel with 12% nickel. C14 is N14(n,p) on the
nitrogen the steel is alloyed with. Nb94 comes nine tenths from the niobium
impurity and a tenth from molybdenum, an alloying element at 2.5%. The
[low-activation materials example](low_activation_materials.md) and the
[impurity limits example](impurity_limits.md) follow these nuclides to the
waste category and contact dose they decide.

Each route also carries `production`, the atoms it made per barn-cm, so a
100% share of almost nothing can be told apart from 100% of the inventory, and
`steps`, the same route as `(parent, kind, target)` triples for code to read.
