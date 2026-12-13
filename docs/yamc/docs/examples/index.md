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
- [How many dpa does the first wall take in a full-power year?](first_wall_dpa.md)
  The damage energy in tungsten armour, a Eurofer first wall and the shield
  behind the blanket at 500 MW, turned into dpa a year with the NRT model and
  checked against the dpa ``transmute()`` gives from the same spectra.
- [How much heat does the blanket make, and where?](blanket_heating.md)
  Neutron and photon heating in each part of the blanket at 500 MW, its energy
  multiplication, and the power density through the depth of the breeder.
- [How thick a concrete shield does a D-T neutron generator need?](generator_shield.md)
  The dose rate 3 m from a 1e10 n/s generator behind 25 cm to 1.5 m of
  concrete, with automatic weight windows, the thickness that meets 2.5 µSv/h,
  and how far a removal cross section estimate falls short.
- [How much dose does one shot of an ICF device give, in its hall and outside it?](icf_shot_dose.md)
  The dose per shot through a hall and its 2 m concrete wall with neutron and
  photon weight windows, the dose in silicon electronics in the hall, and the
  shots a year before the dose outside the wall reaches 1 mSv.
