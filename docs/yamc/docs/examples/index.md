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
- [How much gets out of a neutron generator's shield tank, and where?](shield_tank.md)
  Flux on cells, materials and meshes, neutron and photon spectra, the current
  and the ``leakage`` out of each face of a steel and water tank, and the dose
  electronics on its skin would take.
- [Where does a blanket module make its tritium, and where is its first wall damaged?](blanket_module.md)
  A CadQuery blanket module with tets in its first wall and breeder: tritium
  per box, per tet and on a regular mesh, and dpa across the first wall.
- [What do five years at full power do to a tungsten first wall?](first_wall_transmutation.md)
  Coupled transport and transmutation: the rhenium, osmium, tantalum and gas
  made in the armour, the TBR as the breeder burns, and a pulsed week against
  a steady one.
- [When can the activated first wall and shield leave the site?](activation_waste.md)
  Activity, decay heat and contact dose over a century of cooling, the
  nuclides behind them, and how long each part takes to reach the UK waste
  and clearance limits.
- [Do the one-step and two-step decay photon methods agree?](r2s_n1s.md)
  N1S against R2S for a port plug, how fine the R2S activation mesh
  must be before the two agree, and how far the nuclear data move the dose.
- [How many particles does a shielding answer need?](convergence.md)
  The statistical checks, ``worst_bin``, running until converged at each
  level, precision targets on a tally and a mesh, and a time budget.
- [What happens to a 14 MeV neutron in a blanket?](blanket_histories.md)
  Neutron and photon histories followed collision by collision, drawn over the
  geometry: where they scatter, what takes their energy, and which nuclides
  make the photons.
- [How far can the nuclear data move a TBR and a waste class?](data_uncertainty.md)
  The nuclear-data uncertainty of a TBR beside its statistical error, the
  nuclides it comes from, and the uncertainty of a steel shield's activity by
  source and evaluation.
- [What gamma dose gets through a steel and concrete shield, and how fast can a run say?](coupled_windows.md)
  Coupled neutron and photon weight windows with automatic energy groups,
  against one group, survival biasing, and an analog run of the same length.
- [Which shield behind the vessel cuts the dose most?](surface_source.md)
  One run through a blanket and vessel records what leaves the vessel, and
  three shields are compared from that surface source, checked against the
  whole model run in one piece.
- [Can one sector stand for the whole machine?](sector_model.md)
  An 18-port tokamak as a whole machine, as a 20° sector with periodic sides
  and as a 10° half-sector between mirrors: the same TBR, port plug heating
  and leakage, and one port's answer for a nineteenth of the particles. Then
  half a field period of a stellarator between stellarator planes against
  the whole machine, a field period and mirrors.
- [Which structural alloy lets the vacuum vessel become low level waste?](vessel_material.md)
  Eurofer97, F82H, 316L(N)-IG and V-4Cr-4Ti from the fusion materials
  collection, thirty years in a vessel's spectrum: contact dose and time to
  low level waste, compared on equal impurities.

For short scripts to run and edit without installing anything, see
[Run in your browser](online.md).
