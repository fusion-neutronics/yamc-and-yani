# Fusion material list

Every material in `yamc.materials.nmm`, the fusion materials of
[neutronics_material_maker](https://github.com/fusion-energy/neutronics_material_maker).
See [Material collections](materials.md#material-collections) for how to use them.

A density that is given as "conditions" depends on the temperature and the pressure,
or on the temperature only. The amounts are relative numbers of atoms or masses. An
element symbol is expanded with yamc's natural abundances.

The table below is generated from the bundled data when these docs are built, so it
always matches the shipped collection.

```python exec="1"
import re

import yamc

nmm = yamc.materials.nmm

print(f"**{len(nmm)} materials.**\n")
print("| Name | Density (g/cm³) | Composition | By | Source |")
print("|------|-----------------|-------------|----|--------|")
for name in nmm:
    e = nmm.entry(name)
    density = "conditions" if e["density"] is None else f"{e['density']:.4g}"
    comp = ", ".join(f"{k} {v:g}" for k, v in e["composition"].items())
    source = e["source"].replace("|", "\\|")
    source = re.sub(r"https?://\S*[^\s.,]", r"<\g<0>>", source)
    print(f"| {name} | {density} | {comp} | {e['fraction']} | {source} |")
```
