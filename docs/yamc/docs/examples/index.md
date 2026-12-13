# Examples

**Examples: complete fusion neutronics analyses, start to finish.** Each page
answers one question an analyst working on a fusion device would ask. It builds
the materials, geometry, source and tallies, runs the simulation, sweeps or
compares, and ends with plots, numbers and a conclusion. Each step uses only the
options the analysis needs and links to the [Usage guide](../usage_guide.md)
page that explains them, which is where every option is listed.

- [What TBR does my blanket give, and how does it change with Li6 enrichment and thickness?](tbr_sweep.md)
  A lithium-lead blanket, its tritium breeding ratio, and a sweep of enrichment
  and breeder thickness against a target of 1.15.
- [How much faster does variance reduction get a deep-shielding answer?](variance_reduction.md)
  Survival biasing for a TBR, and weight windows for neutrons through a concrete
  bioshield and photons from a cobalt source, each against an analog run of the
  same length.
- [How hot does a liquid breeder get under nuclear heating?](thermal_coupling.md)
  Nuclear heating coupled to a heat conduction solve, with the temperature fed
  back into the breeder's density until both settle.
- [Does my own ENDF evaluation give the same answer as the published library?](endf_to_transport.md)
  Converting an evaluation to yamc's format and comparing its leakage spectrum
  with the published data.
- [How much does a shield cut the dose beside a port plug pulled out for maintenance?](maintenance_dose.md)
  A year of DT operation, then a port plug pulled out into the hall and a
  tungsten wall put up in front of it: the dose rate where a worker stands at
  each step, and the radionuclides that set it, from one model whose plug and
  shield are bodies moved, added and taken away by the schedule.
