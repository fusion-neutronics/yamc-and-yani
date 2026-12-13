# Does my own ENDF evaluation activate iron the way the library does?

**Examples: complete calculations, start to finish.** Each step links to the
[Usage](../usage.md) page that lists every option it uses.

Nuclear data evaluations are published as ENDF files, and yani reads Arrow.
This example takes the TENDL-2025 evaluations of iron's four stable isotopes,
converts their cross sections to Arrow on your own machine, and uses them to
activate a 1 g iron foil with 14 MeV neutrons. Finally the same irradiation is
run on yani's published TENDL-2025 data, so you can check the conversion
against it.

The same steps work for any neutron evaluation: one from another library, a
patched one, or a new one produced by a code such as TALYS.

## Installing

yani, plus NJOY to reconstruct the resonances and Doppler broaden the
evaluations. NJOY2016 is not on PyPI; [this wheel](https://github.com/shimwell/wheels)
puts an `njoy` executable in the environment's `bin/`:

```bash
pip install yani matplotlib
pip install --extra-index-url https://shimwell.github.io/wheels njoy2016
```

Any NJOY build works too. Pass its path to the converter as `njoy_exec`.

## Download the evaluations

TENDL serves each evaluation as its own file, about 4 MB each:

```python
import urllib.request

for a in (54, 56, 57, 58):
    name = f"n-Fe0{a}.tendl"
    url = f"https://tendl.imperial.ac.uk/tendl_2025/neutron_files/Fe/Fe0{a}/lib/endf/{name}"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, open(name, "wb") as f:
        f.write(response.read())
```

## Convert them to Arrow

`convert_neutron_xs` runs NJOY on an evaluation and writes the cross sections
an activation calculation reads. Ask for the temperature the material will be
at, here room temperature:

```python
import yani

for a in (54, 56, 57, 58):
    yani.convert_neutron_xs(f"n-Fe0{a}.tendl", "my_data/neutron", temperatures=[294.0])
```

This takes about four minutes and writes `my_data/neutron/Fe54.arrow/` and the
other three. Each nuclide's name comes from the evaluation itself, not from the
file name.

## Activate the foil

The cross sections are the only part converted here. The rest of the
transmutation network, which reactions make which products and how they decay,
comes from published libraries as usual. TENDL has no decay data, so that comes
from ENDF/B-VIII.1:

```python
yani.transmutation_reactions = "tendl-2025"
yani.transmutation_branch_ratios = "tendl-2025"
yani.transmutation_decay_data = "endf-b8.1"
yani.transmutation_fission_yields = "endf-b8.1"

# Mostly 14 MeV neutrons, with a tail of ones that have scattered on the way.
source = yani.NeutronSource(
    energy=yani.sources.Histogram(
        boundaries=[1e-5, 1, 1e3, 1e5, 1e6, 1e7, 1.35e7, 1.45e7],
        probabilities=[0.01, 0.02, 0.04, 0.08, 0.12, 0.05, 0.68],
    )
)
# Five minutes at 1e10 n/cm2/s, then cooling from one minute to one day.
cooling = yani.cooldown_steps((1, "min"), (1, "d"), 40)
schedule = yani.PulseSchedule(
    steps=[yani.Pulse(rate=1e10, duration=(5, "min"), source=source)] + cooling
)


def decay_heat(cross_sections: str) -> list[float]:
    """The foil's decay heat after each cooling step, in W."""
    yani.neutron_cross_section_data = cross_sections
    foil = yani.Material(composition={"Fe": 1.0}, density=7.874, volume=1 / 7.874)  # 1 g
    results = foil.transmute(schedule=schedule)
    # After the initial state and the irradiation step: one per cooling step.
    return [m.decay_heat() for m in results.step_materials(material_id=foil.id)[2:]]


converted = decay_heat("my_data/neutron")
```

Pointing `neutron_cross_section_data` at the folder makes yani read each
nuclide from `<folder>/<Nuclide>.arrow`. The element `Fe` is expanded over
natural abundance, so the folder needs all four isotopes.

## Compare with the published data

yani's published TENDL-2025 data is processed from the same evaluations, so
the two decay heat curves should lie on top of each other. A material keeps
the cross sections it first read, so the function above builds a new foil for
each run:

```python
import matplotlib.pyplot as plt
import numpy as np

published = decay_heat("tendl-2025")
minutes = np.cumsum([step.duration for step in cooling]) / 60

fig, ax = plt.subplots()
ax.plot(minutes, converted, label="converted here")
ax.plot(minutes, published, "--", label="published tendl-2025")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Cooling time [min]")
ax.set_ylabel("Decay heat [W]")
ax.legend()
fig.savefig("decay_heat.png", dpi=150)
```

![Decay heat of the iron foil against cooling time, converted here and published](../images/endf_to_transmutation.png)

The two agree to better than one part in a billion. For the whole first day
the heat is almost all Mn56 (half-life 2.6 hours), made by Fe56(n,p), with
Mn57 from Fe57(n,p) adding a tenth of it in the first minutes. If your own
conversion differs from the published one, the two were processed differently,
for example at another temperature.
