# Whole evaluations the conversion tests read

Whole ENDF/B-VIII.1 evaluations, unmodified apart from xz compression, for
the tests in `tests/sections.rs` and `tests/completion.rs` that convert a real
evaluation: the neutron ones through the real NJOY, the photon one through
the photon route, which needs no NJOY. They are here rather than in
`crates/endf/fixtures` because every file there needs a reader golden, and
these are only inputs to a conversion.

| File | Read by | sha256 of the uncompressed file |
|---|---|---|
| `n-003_Li_006.endf.xz` | the heating, full-scope load and completion tests | `67d3ec796411702a4846034f776e02679d7fbcce704d16308d4ea953176cf2da` |
| `n-092_U_240.endf.xz` | the fission-partials total nu-bar test | `0969dbd6a01474b756710f2a123993b01e516733ee21e0c905e1828904e1cf5c` |
| `photoat-026_Fe_000.endf.xz` | the photon route test | `13caf8d5a34d1d2860dda816fd9ff87e6acf99b7722e9ea7b2b6566f74e459bc` |
| `atom-026_Fe_000.endf.xz` | the photon route test | `4189d5da0462890ee5499566139adce847f3a372ca11df4f324a576af3330217` |

They come from the NNDC tarballs pinned in
`crates/nuclear-data-build/src/recipe.rs`, and are compressed with `xz -9`:

| Files | Tarball | sha256 of the tarball |
|---|---|---|
| `n-*` | `neutrons-version.VIII.1.tar.gz` | `decff90016bfb5c25c8d4c7fb8d81f94ff2f104853165f0fe6a21bf61c4164e4` |
| `photoat-*` | `photoat-version.VIII.1.tar.gz` | `d39dfc8708b62dd8647bd7ff0af36741f629260d70724f71be13c949c62aa79f` |
| `atom-*` | `atomic_relax-version.VIII.1.tar.gz` | `95845646a25982aa84d7e4c3459bd51332ee35f345f8d84a9d62181a448ccd23` |

`n-040_Zr_090.endfb80.endf.xz` is ENDF/B-VIII.0 Zr90, the principal atom of
`crates/endf/fixtures/tsl-ZrinZrH.endf.xz`, read by `tests/thermal_split_runs.rs`.
It is NJOY2016's own test tape `tests/resources/n-040_Zr_090-ENDF8.0.endf`
(commit `ab27c6414a0f25b173f2b637e6dc7e428fdaff00`), sha256
`8d23b7edb1e8f6ff68824858a20dbb2f0d63507bb813f89fff70d33ff5c83682` uncompressed.
