# Reference outputs

Files here are not golden dumps. A golden dump is a `path -> value` map that
`tests/golden.rs` compares whole; these are single artefacts that a unit test
checks against directly, and they live apart so the golden harness does not
try to parse them.

| File | What it is |
|---|---|
| `doppler-w186.txt.xz` | W186 cross sections from NJOY's RECONR (0 K) and BROADR (293.6 K, 900 K). `tests/doppler.rs` holds `endf::doppler::broaden` to BROADR with them; see below. |

## `doppler-w186.txt.xz`

NJOY2016 (2016.80, commit `ab27c64`) run on ENDF/B-VIII.1 W186
(`n-074_W_186.endf`, MAT 7443): RECONR to a 0 K PENDF, then BROADR to 293.6 K
and 900 K, both at a fractional tolerance of 0.001. With the evaluation as
`tape20`, the deck is

```text
reconr
20 21
'W186 0 K pendf'/
7443 0/
0.001/
0/
broadr
20 21 22
7443 2 0 0 0./
0.001/
293.6 900.0/
0/
stop
```

run as `njoy < input`, which writes the 0 K PENDF to `tape21` and the
broadened one to `tape22`. BROADR broadens to the top of the resolved range,
10 keV. The reference keeps MT=2 and MT=102: the 0 K tables to 1.05 keV,
every point, and the broadened tables to 1 keV, every third point, which keeps
the file near 100 KB and still samples every resonance BROADR resolved. Write
it from the tapes with

```sh
DOPPLER_NJOY_DIR=/path/to/njoy/run \
  cargo test -p endf --test integration doppler:: -- --ignored regenerate_njoy_reference
```

`tests/doppler.rs` broadens the 0 K tables at the broadened tables' energies
and compares.

The file was first written with 2016.79 (commit `ac5adf5`); 2016.80 writes it
byte for byte the same.
