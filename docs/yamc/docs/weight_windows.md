# Weight windows

!!! example "See it in use"
    Used in: [How much faster is variance reduction behind a shield?](examples/variance_reduction.md), [How thick a shield does a neutron generator need?](examples/generator_shield.md), [How much dose does one ICF shot give?](examples/icf_shot_dose.md), [How fast do coupled weight windows get a gamma dose?](examples/coupled_windows.md).

Weight windows are a variance-reduction technique for deep-penetration and
streaming problems: places where an analog simulation almost never sends a
particle, so the tally there is dominated by a handful of lucky histories (or
stays zero). A weight window defines, per mesh voxel and energy group, a target
weight band. A particle above the band is split into several lower-weight
copies (more histories where the tally needs them); a particle below the band is
rouletted (killed or promoted); a particle inside the band is left alone.
Weight is conserved in expectation, so the tally means are unchanged and only
the variance is reduced.

Weight windows are checked at collisions and, under surface tracking, as
particles enter window voxels (see [where windows are
checked](#where-windows-are-checked)). ``compute='gpu'`` runs neutron windows
only (see [On the GPU](#on-the-gpu)). They compose with the rest
of the ``variance_reduction`` list; see [Models](models.md) for that list and
for survival biasing.

## Generating windows automatically (DeGVR)

The usual workflow is to generate the windows from a cheap pre-pass rather
than write bounds by hand. With no arguments the generator chooses everything
from the model, and what it returns, one window or a list of them for a
coupled run, goes straight into the model:

<!-- doctest: skip -->
```python
windows = model.generate_weight_windows()
model.variance_reduction = windows
```

- **The mesh:** the geometry's bounding box, in voxels as wide along each
  axis as the importance allows: a short probe generation measures how fast
  the importance changes along each axis where the response flows, and each
  axis gets voxels across which it falls about fivefold (see
  [the window mesh](#the-window-mesh)).
- **The particles:** those the sources emit, and photons too when the model
  transports secondary photons and a tally scores them.
- **The energy groups and windows:** windows from forward importances aimed at
  the model's own tallies, every bin of every tally to the same relative
  error (see [windows from forward importance](#windows-from-forward-importance)).
  A detector cell's tally gives windows aimed at the detector, a mesh tally
  windows for the mesh, and several tallies windows for all of them at once.
  Where enough scores show it, a bin's window also depends on where a
  particle heads (see [windows by direction](#windows-by-direction)).

Over the benchmark suite in [``tools/vr_suite``](weight_window_benchmarks.md) these defaults gave roughly 10x
one group of flux-based windows, and 200x to 1000x analog on its deep cases
(water, tungsten, an ISPRA-Fe-sized iron block). Generation takes longer than
one group of flux-based windows: seconds to minutes. ``max_runtime`` bounds
it, as in ``model.generate_weight_windows(max_runtime=(10, "min"))``, and
``energy_bins=None`` asks for that one group, which is quicker to generate.

Underneath, ``model.generate_weight_windows`` runs the density-extrapolation
method (DeGVR): two short transport passes at reduced material density, then a
per-(voxel, group) extrapolation to full density, and the importance pass
after them. It returns a [``WeightWindowBounds``](#applying-windows-directly)
per particle to pass into a production run.

<!-- doctest: skip -->
```python
import yamc

mesh = yamc.RegularRectangularMesh(
    lower_left=[-1100, -1100, -1100], upper_right=[1100, 1100, 1100], shape=[50, 50, 50]
)
tally = yamc.Tally(scores=["flux"], name="flux", mesh=mesh)
model = yamc.Model(geometry=geometry, source=source, tallies=[tally])

# 1. Generate windows on the same mesh you want to resolve. Each pass stops
#    once the window mesh is converged, so no particle budget is needed.
windows = model.generate_weight_windows(
    yamc.WeightWindowGeneratorDeGVR(mesh=mesh)
)

# 2. Run production transport with the windows applied.
prod = yamc.Model(
    geometry=geometry, source=source, tallies=[tally], variance_reduction=[windows]
)
results = prod.simulate_transport(total_particles=2_000_000)
```

Each pass stops at the first of three conditions: the window mesh converged
(``relative_error``, default 0.1), ``total_particles`` (histories per pass)
or its share of ``max_runtime``. ``max_runtime`` is a budget for the whole
generation, not for each pass: the passes share it in the proportions they
take when nothing binds (with windows from importances, the importance pass
takes as long as the two before it for each of its energy groups), and the
time a pass leaves by converging early goes to the passes after it. The
mesh counts as converged once 95% of the voxels that have scored, in every
energy group and particle field, have a relative error at or below
``relative_error``. A voxel reached for the first time has an error near 1, so
the pass keeps running while the scored region is still growing into the
shield; voxels that never score (outside the geometry) do not count. The same
target applies to both passes. Pass ``relative_error=None`` to stop on the
budgets alone. The model's own ``convergence_targets`` do not apply: they watch
the model's tallies, which the generation passes do not carry.

The same per-voxel metric is available to any run as a convergence target,
``yamc.ConvergenceTarget("bin_relative_error", 0.05, tally="flux")``, which ends
a mesh-tally run once 95% of its scored voxels reach 5% (CPU only).

Generation has a cost, so for a fair efficiency comparison charge its
wall-clock time against the weight-window budget: time the generation and run
the production pass for the remaining time (see
[``max_runtime``](simulate_transport.md)).

<!-- doctest: skip -->
```python
import time

t0 = time.time()
windows = model.generate_weight_windows(
    yamc.WeightWindowGeneratorDeGVR(mesh=mesh)
)
t_gen = time.time() - t0

prod = yamc.Model(geometry=geometry, source=source, tallies=[tally], variance_reduction=[windows])
results = prod.simulate_transport(total_particles=10_000_000_000, max_runtime=(20, "min") )
# analog baseline for the same total wall-clock, including generation:
analog = model.simulate_transport(total_particles=10_000_000_000,
                                  max_runtime=t_gen + results.elapsed)
```

``WeightWindowGeneratorDeGVR`` parameters, all optional:

| parameter | default | meaning |
|---|---|---|
| ``mesh`` | ``None`` | the regular mesh the windows are defined on; ``None`` chooses one over the geometry's bounding box (see [the window mesh](#the-window-mesh)) |
| ``particle`` | ``None`` | particle type the windows act on, or a list for a coupled generation; ``None`` chooses from the model: the sources' particles, and photons too when the model transports secondary photons and a tally scores them (one window comes back for one particle, a list for both) |
| ``energy_bins`` | ``"auto"`` | ``"auto"`` chooses the groups during generation, and with it the windows come from importances aimed at the model's tallies (below); energy group edges (eV) give the groups; ``None`` is a single group of flux-based windows, quicker to generate |
| ``density_reduction`` | ``None`` (auto) | reduced-density factor ``N`` for the extrapolation; ``None`` computes it from a particle-free optical-depth ray-trace (source to deepest voxel), ``N = max(5, tau / 7)`` (continuous). Pass a float (``>= 2``) to override. |
| ``ratio`` | ``5`` | upper/lower bound ratio (window width) |
| ``survival_factor`` | ``3`` | sets the roulette survival weight |
| ``max_split`` | ``10`` | most copies one split may create |
| ``weight_floor`` | ``1e-38`` | absolute weight below which a particle plays roulette, the floor being its survivor weight |

### The window mesh

With no ``mesh`` the generation chooses one over the geometry's bounding box.
How fine it should be is a trade. A window can only fall as fast as particles
can be split to follow it, so voxels much wider than the importance changes
across leave the windows too coarse to follow it. But the passes that generate
windows split particles to fill every voxel alike, so a history's particles,
and the time it takes, grow with the voxels: within a budget each voxel then
gets fewer histories, and too many voxels leave most of their importances
unresolved. On the benchmark suite, meshes of 250,000 voxels (1.7 cm cubes
around a tungsten shield, 10 cm in a labyrinth) ran their importance passes at
7,000 to 10,000 particles a history and gave windows no better than analog.

So the generation measures where the importance changes before choosing. A
probe generation runs first on about 8,000 cubes, with a fifth of
``max_runtime``. Its importance pass credits each voxel with the score that
passed through it, the flux times the importance there: where the response
flows. Along each axis, every pair of neighbouring voxels' windows differ by
some e-folds per cm; weighed by the score through the pair, the gradient below
which 95% of the response crossed sets that axis's voxel width to a fivefold
fall of importance (1.6 e-folds). At one e-fold a voxel, concrete shields got
five to ten times the voxels of mean-free-path cubes, more than the passes
could resolve. A slab shield gets voxels thin through it and wide across it, a
duct narrow voxels across it and long ones along it, where splitting a
particle streaming down the duct at every voxel would only make correlated
copies. No axis's voxels are more than 8 times wider than another's, and the
widths are then scaled alike to between 1,000 and 50,000 voxels. The windows
are generated on that mesh in the time left, and
``windows.generation["mesh"]`` records the probe and the gradients.

With tallies to credit, most of that time used to go on the chosen mesh's two
flux passes, whose windows the importance pass then replaced wherever it
resolved an importance. So the probe does the flux work for both meshes.
Its flux passes stop at a relative error of 0.2 (or at a looser
``relative_error``): they only need windows good enough to carry particles to
the tallies. They may take a quarter of the probe's time and then a third of
what is left: the probe's importance pass stops on its own target long before
the time a whole generation's holds back for it. Held back that time, a coupled
probe's asymptotic pass had a thirteenth of the probe's. Behind the coupled
offset duct its photon flux needed 10.5 s of its 13.8 s on 16 threads, so on 8
threads it stopped short in four generations of four, and the chosen mesh ran
its own flux passes, as after any probe cut short (below), at 3.5 times the CPU
time, for windows no better (figures of merit of 12 to 17 against 12 to 25 over 400 runs
of each set). Its importance pass explores under them for 8% of its time, then
refines under windows from what it found until the credited tallies reach a
relative error of 0.1. If its flux passes reached their relative error, the
chosen mesh then runs no flux passes: the probe's windows, read at each
voxel's centre, stand in for them, both as the windows the importance pass
runs under and as the windows kept where it resolves no importance. Where
none of the model's tallies scores at all, they are kept whole
(``generation["importance"]["known_share"]`` 0): with no flux passes on this
mesh there is no flux to aim at instead. Its importance pass first runs one and a half times as long as the probe took,
whatever the tallies' error, then, under windows rebuilt from what it found,
until the credited tallies reach 3%, within six times the probe's time and the
``max_runtime`` left. That first stage is what ends the pass on most models,
so it sets most of the generation's cost: over two generations of each of five
benchmark cases (photons through tungsten and an offset concrete duct,
neutrons along a straight and an offset duct, a coupled steel and water
shield), one and a half times the probe's time kept the figure of merit of
three times (0.94 to 1.15 of it) for 30% to 50% less generation time, and
three quarters of it lost about 30% of the figure of merit on three of them. ``generation["mesh"]["probe_guided"]`` says so, and
``generation["fiducial"]`` and ``["asymptotic"]`` are then the probe's passes.
The probe's importance pass also measured the mean of every bin of the
model's tallies, which weighs that bin's scores
([below](#windows-from-forward-importance)), so the chosen mesh's importance
pass spends none of its time measuring them again
(``generation["importance"]["tally_means_from_probe"]``). Over two
generations of each case with more than one tally bin, that cut the
generation's CPU time by 40% to 47% behind the steel and water layers and by
24% to 28% in the labyrinth, for the same figure of merit (1.0 times it over
three 30-second runs of each set of windows), and the time to a relative
error of 1% by 19% to 40%. Behind the coupled offset duct, where runs
are dominated by a few histories, it cost 15% less on average for the same
figure of merit within the runs' spread. The probe measures those means
itself only until they are good to a fifth (95% of the scored bins at a
relative error of 0.2), within a quarter of its importance pass: behind the
steel and water layers that took 2.7 s rather than 9.7 s, and over four
generations of each it cut the generation's CPU time by a quarter (1,028 s to
782 s on average) and the time to a relative error of 1% by 17%, for the
same figure of merit (0.97 times it over six 30-second runs of each set of
windows). The labyrinth's flux map never gets there and is measured for the
whole quarter.
A probe whose flux passes a budget cut short, a ``total_particles`` of a few
thousand say, leaves too little for the importance pass to start from (in
4,000-history generations of a rod it resolved an importance in 2% to 30% of
the window bins under the probe's windows, against 80% under the chosen
mesh's own), so the chosen mesh then runs its own flux passes, as does a model
without tallies, whose importance pass credits the flux in the window mesh.

Over two generations of each on the
[benchmark suite](weight_window_benchmarks.md) (three 20-second runs of each
set of windows on 16 threads), against the chosen mesh running its own flux
passes, the probe-guided generation takes a fifth to a sixth of the CPU time
on water, the straight neutron duct and the neutron dogleg, for 0.86 to 0.99
times the figure of merit; half the time on solid concrete, for 1.1 times;
and 0.3 to 0.6 times the time on the offset neutron and photon ducts, for 2.5
to 3 times the figure of merit pooled over the runs (1.3 to 1.6 times in the
median run: the old generation's windows there had runs dominated by a single
history). Behind the coupled offset duct, where a run dominated by a single
history came from either generation, the median run's figure of merit is two
thirds of the old generation's, for 0.9 times its CPU time. Running the
importance pass three times as long as the probe
rather than as long costs up to 400 more CPU seconds, and repays them before a
relative error of 0.1% on all of these but the straight duct. Stopping the
probe's flux passes at 0.1 rather than 0.2 gained nothing.

Against the mean-free-path cubes the generation chose before (below), over
two generations of each on the
[benchmark suite](weight_window_benchmarks.md), the adapted mesh's figure of
merit is 13 times higher in the labyrinth; 1.5 to 1.7 times higher on the
straight neutron duct, the tungsten shield, the shutdown dose behind steel,
and the offset neutron and photon ducts; 1.1 to 1.2 times higher on water,
solid concrete and the neutron dogleg; and about the same (0.85 to 0.94) on
the photon dogleg and the steel and water layers. It is worse behind the
coupled offset duct, about 0.4 times in a typical run, with one run in six
dominated by a single history: there the steepest gradients the probe finds
run across the duct, and the voxels through the shield come out wider than
the mean-free-path cubes. The probe and the finer meshes cost generation
time on the quick cases (water 18 s to 3 minutes, the neutron ducts 30 to 40
s to 2 to 6 minutes) and save it on the slow ones (the steel and water layers
9.5 minutes to 4.5, tungsten 14 to 10), within the same ``max_runtime``.

Without windows from importances (``energy_bins=None``, or ``targets``), the
voxels are instead cubes about one mean free path of the source particle
wide, at the source energy, in its most attenuating material (about 10 cm for
14 MeV neutrons in concrete), within the same limits; photons made in the run
follow the neutrons that make them, so a coupled generation's cubes are the
neutrons'.

A probe that resolves no gradient, with no importance at all
(``generation["mesh"]["gradient"]`` None) or none between neighbouring voxels
on any axis, met a problem too deep for a fifth of the time on its 8,000
voxels. The rest of the generation then gets the coarsest mesh, about 1,000
near cubes, so its passes spread their histories over the fewest bins. On the
quarter-density tokamak of the [benchmark suite](weight_window_benchmarks.md),
with a ``max_runtime`` of 900 s on 16 threads, one probe in five resolved
nothing. Mean-free-path cubes, which the generation took there before, come
to the 50,000-voxel limit (43 x 43 x 27), and the importance pass on them
reached neither detector; two earlier generations on that mesh gave runs that
scored once in six. Generated for 720 s (about what a probe leaves of 900) on
12 x 12 x 7 voxels, both of two generations reached both detectors, and their
runs were as good as those on the meshes the probe chose when it resolved a
gradient (13 x 13 x 7 to 14 x 14 x 8): a photon dose figure of merit of 0.01
to 0.5 per CPU second over three 60 s runs, against 0.005 to 0.6. On the
probe's own 8,000 voxels the same 720 s also reached both detectors, but its
runs reached only 0.001 to 0.02.

Whether windows should depend on energy, and where the group edges should go,
depends on the source, materials and geometry, so it is hard to pick before a
run. ``energy_bins="auto"`` leaves it to the generation. Both passes score each
particle's flux in fine groups, two per decade from 1e-5 eV (1 eV for photons)
to 1 GeV, under windows of one group, built from the groups' flux summed. They
also score the flux summed over energy, and a ``relative_error`` stop watches
that alone, so the generation takes as many histories as one group would: the
fine groups' bins never all reach the target, and passes waiting for them ran
to their time limit.

The groups' windows are aligned to the windows of one group, the flux summed
over every energy. Each group takes the shape of its own extrapolated flux
only in the voxels where that extrapolation is in its attenuation regime, the
asymptotic flux no higher than the fiducial one, and resolved, with a relative
error below 100%; it takes the windows of one group elsewhere. Neutrons slowed
down by collisions (thermal and epithermal, and in concrete everything below
about 1 MeV) grow with density in the passes instead of falling, by 4 to 20
times between the two densities, and raising that growth to the power
``N - 1`` turns their shape into nonsense. A group few histories reach is as bad:
the same power turns a few percent of noise into windows orders of magnitude
out. On a coupled steel and concrete shield given 40 s on 4 threads,
neighbouring photon groups' windows sat up to 1e10 times apart, and the run
under them split nearly every history to the budget, until such groups
borrowed the one-group windows. Where it is used, a group's own shape is
scaled to agree with the one-group windows on a flux-weighted log average, so
a particle changing group is neither split nor rouletted on average. Then
adjacent groups are merged, from the lowest energy up, while in every voxel
where each takes its own shape (with a relative error below 30%) the merged
groups' windows stay within ``ratio`` of each other.

The same alignment applies to groups given in ``energy_bins``. Groups each
scaled to its own flux peak, as generation did before, sat 10 to 200 times
apart behind a concrete shield, and every neutron slowing down there was
rouletted.

Automatic groups keep the energy edges of the model's tallies. Every edge of a
tally's ``energy_bins``, for a tally that scores the particle (no ``particle``
filter, or that particle), is added to the groups the generation starts from,
and merging never joins groups across it. A tally of the flux above a
threshold then has windows that follow what it counts. In a thick shield the
fast flux falls far faster than the total, and windows that lump fast
neutrons with slower ones never send them deep. On ``n_iron`` of
[``tools/vr_suite``](weight_window_benchmarks.md), the flux above 1 MeV at 94 cm in an iron block:

| Windows | Figure of merit (per CPU second, geometric mean of 4 seeds) |
|---|---|
| analog | about 0.0003 (one score in four 60 s runs) |
| one group | about 0.0006 |
| automatic groups, before: merged into one | about 0.0003 |
| automatic groups keeping the tally's 1 MeV edge | 0.065 |

```python
gen = yamc.WeightWindowGeneratorDeGVR(mesh=mesh, energy_bins="auto")
windows = model.generate_weight_windows(gen)
print(windows.energy_bins)                       # the groups chosen
print(windows.generation["fine_energy_bins"])    # the fine groups they came from
```

Over the benchmark suite in [``tools/vr_suite``](weight_window_benchmarks.md) (four seeds, figures of merit
per CPU second against windows of one group, default checks), aligned groups
gain 1.4x to 2.2x on solid concrete shields and lose in ducts: down to 0.3x
for a neutron dogleg at an ordinary generation budget, where the groups' flux
shapes are noisy. Groups scaled each to its own peak, as before, averaged 0.6x
for three groups chosen by hand and 0.06x chosen automatically. A window
shaped like a group's flux says nothing about whether a particle at that
energy will reach anything that matters, so one group remains the safe choice
for windows built from the flux.

By default ``density_reduction`` is auto: ``N`` is derived, before the two
generation passes, from the problem's optical thickness ``tau`` (a particle-free
ray-trace from the source to the deepest mesh voxel at the source energy) as
``N = max(5, tau / 7)`` (continuous; ``tau`` is taken as a high percentile of
the per-voxel optical depth so a single oblique corner voxel does not skew it).
``model.estimate_density_reduction(gen)`` returns the ``(N, tau)`` it would
pick without running generation. Pass an explicit float to
``density_reduction`` to override.

``N`` trades generation cost against window quality:

- A smaller ``N`` makes the reduced-density passes thicker. The histories the
  first pass needs grow as about ``exp(1.2 * span)``, ``span`` being the
  number of e-folds its flux falls across the mesh at density / ``N``, so
  generation cost grows steeply as ``N`` falls.
- A larger ``N`` multiplies the two passes' statistical errors by ``N - 2``
  and ``N - 1`` in the extrapolated window, and makes the window shallower at
  depth. The production run slows, and in thick concrete it stopped reaching
  the deep region from about ``N = tau / 3``.

The automatic ``N`` sits between the two. In a study of ten 1D shield cases
(six materials, neutron and photon sources, optical depths 10 to 33) and five
3D models, counting generation plus a production run to a 5% geometric-mean
error over the lowest-flux quarter of the mesh, the best ``N`` was 4 to 6 in
most models and did not grow with depth, and ``max(5, tau / 7)`` cost on
average 1.18 times the best ``N`` of each model (1.7 at worst)
(``examples/python/degvr_density_reduction_study.py``). Above an optical depth
of 35, deeper than the study went, the ``tau / 7`` term keeps the first pass
at most 7 mean free paths thick.

The floor assumes the default ``relative_error`` of 0.1, which the
extrapolation multiplies by up to ``N - 1``, so with a looser target a smaller
``N`` may serve better. When comparing ``N`` values yourself,
let generation run to its convergence target: with ``max_runtime`` capping
generation, a small ``N`` looks cheap only because its passes stop before they
converge.

### Shields too deep for one generation

A model whose optical depth ``tau`` is above 50 is too deep for one
generation. The benchmark suite's tokamak (``t_tokamak``: a plasma, a blanket
and steel vessel, an air hall and a 3 m concrete bioshield, ``tau`` about 119)
puts about eighteen decades of attenuation between its plasma and the detector
outside the bioshield. No generation's passes carried a particle that far, and
windows from them read the dose there orders of magnitude low, or not at all.

With no ``mesh`` and an automatic ``N``, such a model's windows come from a
density ramp:

1. A whole generation, as above, on the model with every density scaled to
   where ``tau`` is 30 (a quarter of the tokamak's), with a fifth of
   ``max_runtime``.
2. Its windows carried to a higher density, at most 2.5 times higher: every
   lower bound ``l`` below 1, on the generation's scale where the source
   particles start near 1, becomes ``l ** r`` for a density ratio ``r``, as
   importances fall about as the exponential of an optical depth that grows
   with density. A window above 1 is kept: it is where particles are worth
   less than at birth because they leak, not because a shield is in the way,
   and stretched it roulettes nearly every particle beside the source.
3. An importance pass at that density, under the carried windows in place of
   flux passes, keeping them wherever it resolves no importance. Its windows
   are carried to the next density in turn, up to the model's own.

In step 3 a history may hold 1,000 split copies and make 30,000, a tenth and
about a thirtieth of [what a run allows](#what-the-windows-did). Carried
windows are wrong in places, and a few histories that split there without end
can use up a pass before it has flown enough others to correct them. With only
``total_particles`` set, a pass's histories are fixed and splitting them less
would teach it less, so a run's limits apply.

The passes after the first generation share the rest of ``max_runtime`` in
proportion to their densities (without a budget, each runs six times as long
as the first generation took). Their mesh is the first generation's with the
density ratio times its voxels along each axis, the gradients being that much
steeper, within 15,000 voxels: 86 by 210 by 163 cm for the tokamak.
``windows.generation["density_ramp"]`` lists each density with its pass, and
an explicit ``density_reduction`` makes one generation instead.

Every window the ramp's passes run under, and every window it returns, is
blended between voxel centres (``interpolated``, see [Between voxel
centres](#between-voxel-centres)), and that is what makes it work. Across one
of the bioshield's 1.5 m voxels the neutron windows fall by five or six
decades, so a window constant over the voxel is far too high for the neutrons
at its back. Roulette raises the few that survive to weights far above what
their paths are worth, and the dose becomes a lottery that reads low with an
error too small to show it. The same windows on the tokamak, 600 s runs on 16
threads, two seeds each (relative errors in brackets):

| Density | Neutron dose, windows constant over each voxel | blended |
|---|---|---|
| 80% | 1.2e-11 (12%), 2.0e-11 (31%) | 9.1e-11 (5%), 9.2e-11 (5%) |
| 90% | 1.2e-13 (30%), 9.8e-12 (62%) | 2.7e-12 (24%), 2.4e-12 (8%) |

At 25% and 40% density blending moved neither dose beyond its error. Windows
carried up cost nothing to make, but carried too far they read low even
blended: windows from 40% carried to 80% read the neutron dose there 6 times
low. An importance pass at 80% under them gave the windows of the table, and
those carried on 1.11-fold from a pass at 90% read the full-density dose
within the errors of a pass there.

With none of that done by hand, ``model.generate_weight_windows(max_runtime=7200,
threads=16)`` on the full-density tokamak ramps through 26%, 50% and 100% of
its density and stops after 6,581 s. Two 900 s runs under its windows read
the neutron dose at 8.3e-14 (10%) and 7.6e-14 (4.5%), and the photon dose at
7.7e-12 (11%) and 6.3e-12 (11%). A second generation, with another seed,
made windows whose two runs read 8.0e-14 (10%) and 1.2e-13 (38%) for the
neutron dose, and 7.0e-12 (17%) and 1.2e-11 (25%) for the photon dose. No
dose reads low, but the tails are still heavy: the variance of the variance
is above 0.4 in five of the eight doses (up to 0.97), so a dose this deep
needs a longer run than 900 s, or several, before its error can be trusted.

A shorter budget gives windows that read low, and below some length nothing
in the run shows it. Windows from generations of each ``max_runtime`` on 16
threads, with two 900 s runs under each (seeds 741 and 742):

| ``max_runtime`` | Neutron dose | Photon dose |
|---|---|---|
| 7200 s | 7.4e-14 (11%), 7.6e-14 (14%) | 7.2e-12 (9%), 7.1e-12 (11%) |
| 3600 s | 6.5e-14 (5%), 6.6e-14 (4%) | 8.4e-12 (24%), 7.5e-12 (13%) |
| 1800 s | 1.6e-14 (10%), 2.1e-14 (15%) | 3.8e-12 (33%), 3.1e-12 (27%) |
| 900 s | 1.4e-15 (86%), 1.4e-15 (56%) | 4.7e-14 (99%), 9.7e-14 (100%) |

The 15-minute windows fail where it shows, with errors near 100%. The
30-minute ones read the neutron dose 4 times low and the photon dose 2 times
low with errors of 10% to 33%, and the neutron dose's variance of the
variance stayed below 0.2. What tells them apart is the ramp's first
generation: under the 1- and 2-hour budgets it reached the 0.03 relative
error it stops on, and under the 30-minute one it ran out of time at 0.036.
``windows.diagnose()`` warns of that (``density_ramp_cut_short``), with about
how much longer would have reached it.

### What generation did

The windows ``generate_weight_windows`` returns carry a ``generation`` dict
saying how they were made. Windows built by hand, and the copies
``model.variance_reduction`` returns, give ``None``:

<!-- doctest: skip -->
```python
g = windows.generation
if g is not None:
    print(g["density_reduction"], g["optical_depth"])  # N, and the tau behind an automatic N
    for name in ("fiducial", "asymptotic"):
        p = g[name]
        print(name, p["n_histories"], p["stop_reason"], p["transport_time"], p["bin_relative_error"])
```

``optical_depth`` is ``None`` when ``density_reduction`` was given.
``bin_relative_error`` is the relative error that 95% of this particle's
scored window-mesh bins reached, the quantity ``relative_error`` stops a pass
on. A pass that stopped on ``"total_particles"`` or ``"max_runtime"`` with
``bin_relative_error`` above the target built the windows from a flux field
that had not converged, and the voxels it had not reached get no window (a
negative lower bound). ``n_histories`` and ``transport_time`` show which pass
the generation time went to. Under the default checks, which check the fiducial windows as
the asymptotic pass enters voxels, the two passes take about the same time:
over the benchmark suite with ``relative_error=0.1``, 0.5 to 1.8 s for the
fiducial pass and 0.8 to 3.2 s for the asymptotic one. Checked at collisions
only, the asymptotic pass needed up to 600,000 histories and ten times as long
to converge. Splitting the target between the passes (a tighter one for the
cheap fiducial pass) cost 30 to 50% more in all. Each pass also has ``weight_window_stats``, as on
``TransportResults``: ``None`` for the fiducial pass, which runs without
windows, and what the fiducial windows did for the asymptotic pass.

Converged on average is not converged everywhere. ``window_relative_error``
gives, for every window bin in the order of ``lower_bounds``, how uncertain
the extrapolated flux behind that window is (NaN where there is no window).
The extrapolation ``F (H / F)^(N - 1)`` multiplies the passes' errors by about
N, so a voxel both passes resolved to 10% carries a window uncertain by about
half at N = 5, and a voxel they barely reached carries one that is mostly
noise. ``windows.to_vtkhdf(...)`` writes it beside the bounds, and
``windows.diagnose()`` checks the windows on their own, before any run:

<!-- doctest: skip -->
```python
for f in windows.diagnose():
    print(f["code"], f["message"])  # e.g. noisy_windows, generation_cut_short, steep_neighbours
```

It reports:

- a pass that stopped on its budget before converging (``generation_cut_short``);
- for windows from a density ramp, a first generation that stopped on its
  budget before its tallies reached its target (``density_ramp_cut_short``):
  every later step starts from its windows, and on the tokamak such windows
  read the dose 4 times low with errors that looked sound (see [Shields too
  deep for one generation](#shields-too-deep-for-one-generation));
- window bins uncertain by more than 100% (``noisy_windows``, worst first in ``bins``);
- for windows from importances, the model's tallies the importance pass never
  scored, so the windows do not aim at them (``importance_unreached``, with
  what lengthens the pass: on the automatic window mesh a particle budget,
  ``total_particles``, since a longer ``max_runtime`` does not; or give
  ``targets`` for a target behind a deep shield), and windows
  of which fewer than 10% of bins have an importance, the rest taking theirs
  from the weight that entered them (``importance_sparse``);
- for the photon windows of a decay-photon model (``use_decay_photons=True``),
  that they aim at every emitter before time correction
  (``decay_photons_not_time_corrected``, see [N1S decay photons](#n1s-decay-photons));
- a tally analog converges on so fast that the windows pay for their
  generation in one run only below 1% relative error on it, or never
  (``analog_break_even``, see [Are the windows worth it?](#are-the-windows-worth-it));
- the checks of ``model.check_weight_windows()`` that need no source.

#### Are the windows worth it?

Windows pay for their generation only if a run under them reaches its target
sooner than an analog run would, generation included. Through a streaming
path, a duct on the source axis or a void in line of sight, analog can be
nearly as fast: on ``n_straight`` in the [benchmark suite](weight_window_benchmarks.md),
150 cm of concrete with a straight duct, the default windows ran at 88 per CPU
second against analog's 52, but took 330 CPU s to generate, while analog
reached 1% in about 190.

So after the generation, for a model with tallies, two short runs of them
follow, one analog and one under the windows, each for 5% of the time the
generation took, or of ``total_particles`` when they alone bound it. Under a
``max_runtime`` the generation keeps to ``max_runtime / 1.1``, so the call
with its two runs keeps to ``max_runtime``. In each
tally's slowest bin, the one a run waits on, their rates
``1 / (relative error^2 x s)``, ``a`` analog and ``w`` under the windows, give
the relative error below which generating the windows and running under them
beats running analog, ``sqrt((1/a - 1/w) / generation seconds)``. When that is
below 1%, or the windows are no faster than analog, the generation prints a
warning and ``diagnose()`` reports ``analog_break_even`` with the two rates,
the gain, the generation's seconds and the ``break_even_error``. A tally the
analog run left above 30% in a bin, or did not score where the windows did,
needs the windows and is not flagged. Both runs are in
``windows.generation["pilots"]``: ``generation_time``, and ``analog`` and
``windowed``, each with ``n_histories``, ``transport_time`` and
``tally_estimates``. The importance pass's own estimates of the tallies would
cost nothing more but do not show the windows' rate: it runs under the flux
windows while it estimates the importance, and on ``n_straight`` scored the
detector about a hundred times slower than the finished windows. There, on 8
threads, the pilots gave 1.3x analog for a 22 s generation and flagged the
windows as paying off in one run only below 0.50%, while a 150 cm solid
concrete shield (which analog never scored) and a 90 cm photon shield (93%
in the analog pilot) were not flagged.

Windows generated once and reused over several runs pay off at coarser
targets than one run's: the break-even error is for one run.

The windows' scale is set at the source. Generation first scales each energy
group's windows to its flux peak, then scales them all by one factor, so the
model's source particles start at their window's survival weight
(``survival_factor * lower``) on a geometric average over 4096 sampled births.
They are then neither split nor rouletted at their first collision.
``source_scale`` is that factor. It is 1 for a point source at the flux peak,
which is born there already. A source spread over voxels of very different
flux, such as a plasma or a source inside a shield, moves the windows: scaled
to the peak instead, its particles born away from the peak would start above
their windows and be split at once. ``source_scale`` is ``None`` for the photons of a coupled
run, which no source emits; their windows stay scaled to the photon flux peak.

Before raising it to the power ``N - 1``, generation smooths each voxel's
ratio ``H / F``: its logarithm becomes the average of its own and its 26
neighbours', each weighted by the inverse of its variance (from the passes'
relative errors), the voxel's own counting 26 times, as much as all its
neighbours together. A voxel few histories reached then takes its neighbours'
ratio rather than its own noise raised fourfold or more, and a resolved voxel
keeps its own, as it must at a shield's face, where the ratio steps.
``window_relative_error`` is the smoothed one. Over the benchmark suite in
[``tools/vr_suite``](weight_window_benchmarks.md) (four seeds, figures of merit per CPU second against the
unsmoothed windows, default checks), smoothing gained 1.10x on a geometric
average and cost nothing anywhere: 1.48x for a photon offset duct, 1.33x for a
neutron dogleg, 1.0x to 1.1x on solid shields. Counting the voxel's own ratio
once gained more on average (1.18x) but cost 21% on 40 cm voxels, where the
average reached across a shield's face. Clamping the ratio at 1, so the flux
never grows with density, lost on solid shields and with energy groups, and
is not done.

### Windows from forward importance

DeGVR's windows follow the flux: each voxel's window is its extrapolated flux,
so every voxel gets about the same number of particles. ``importance=True``
builds them from forward importances instead:

<!-- doctest: skip -->
```python
generator = yamc.WeightWindowGeneratorDeGVR(mesh=mesh, energy_bins="auto", importance=True)
windows = model.generate_weight_windows(generator, relative_error=0.1)
print(windows.generation["importance"])  # the importance pass
```

After the two passes, one more runs at full density under the flux-based
windows of the groups the importance is estimated in. Every track keeps a
ledger of the window bins it entered and the weight it entered them with; a
split copy, and a photon a neutron made, start with their parent's. What is
credited to the bins on the scoring track's ledger:

- **The model's tallies, when it has any.** Every score of every tally,
  weighted by the inverse of its bin's mean. On the mesh the generation
  picks, the probe's importance pass has already measured those means
  ([The window mesh](#the-window-mesh)), so the pass credits from its start
  (``generation["importance"]["tally_means_from_probe"]``); otherwise up to
  a first quarter of the pass's budget measures them under the same windows,
  stopping once 95% of the scored bins have a relative error of 0.2, as
  weights need no better (not for a single tally of one bin, whose one weight
  the windows' scaling removes, so the whole budget credits its scores). Every bin of every tally
  then counts for the same relative error: the objective FW-CADIS sets for a
  set of tallies, here with their own cells or mesh, energy bins and dose
  responses, and no deterministic solver. A detector cell's tally gives
  windows aimed at the detector; a mesh tally, windows for the whole mesh.
  A N1S tally's emitter bins (``parent_nuclides``) are parts of one dose, so
  the emitters scored in one place share one weight, the inverse of their
  summed mean: weighted each by its own, the rarest emitters, which add least
  to the dose, would take the windows.
  ``generation["importance"]["tallies"]`` names the tallies credited.
- **Otherwise, the flux in every voxel of the window mesh**, weighted by the
  inverse of that voxel's flux as the windows estimate it: every voxel to the
  same relative error.

A flight in the importance pass stops at every face between window bins,
voids included, so a track-length score is credited to the bin it was scored
in: a single flight across a void detector would otherwise credit all of it
to the bin the flight started in. Under Woodcock tracking a flight enters the
bins it crosses before its delta-collision scores, so those scores go to the
bin the collision is in.

A bin's importance is the score credited to it over the weight that entered
it, the score a particle there goes on to make, and its window is the
inverse. A bin without one (entered fewer than 20 times, or by particles
that never went on to score) takes its window from the weight that entered
it, matched on a log average to the bins with one, so a particle arriving
at that weight is neither split nor rouletted there on average; a bin
entered fewer than 20 times gets no window, and particles there run analog.
A flux-based window is not on the importance windows' scale: behind 130 cm
of iron, the bins around a detector that the importance pass left without
an importance kept flux-based windows four decades above the windows in
front of them, which rouletted what reached the detector, and at the edges
of a concrete slab low-energy photon bins kept windows a thousandfold below
their neighbours, where a photon scattered in split until its history's
budget was spent. These windows are also no lower than the lowest window an
importance set in their energy group: a bin a few light particles entered
would otherwise split a particle straying into it as if it were the most
important place in the model.
``generation["importance"]["unresolved_raised"]`` counts the windows raised.
With ``energy_bins="auto"`` the importance is estimated in a coarse set of
groups (about one per decade or two) with the tallies' energy edges, and
adjacent groups are merged while their windows agree within ``ratio``; with
given ``energy_bins``, in those. A coupled generation credits both particles, so a
neutron's importance counts the photons it will make, and both particles'
windows share one scale. The extra pass runs at most as long as the two
before it took, for each energy group, unless the generation is bounded by
``total_particles`` alone: then each of its stages runs its share of them, so
a fixed seed gives the same windows on any machine.

A window more than ``max_split`` above the median of its neighbours (the
windowed voxels sharing a face with it, in its group) is lowered to that, and
one more than ``max_split`` cubed below it is raised to that:
``generation["importance"]["peaks_lowered"]`` and ``["troughs_raised"]``
count them. A single voxel far less important than everything around it is
almost always a bin credited a few small scores by chance, and its window
would roulette the particles entering it to weights the windows around it
cannot split back down: rare, heavy scores wherever those survivors go. A
window far below its neighbours is often real (a duct one voxel wide really
is more important than the shield around it), so troughs get more room. A
window a thousand times (``max_split`` cubed) below them is a flux-based
window where a single light particle crossed during generation, and a
particle entering it splits until its history's copy budget is spent. The
windows where the source particles start are left as they are: every source
particle enters them, so their importance is never a chance, and the windows
are scaled to them. A point source's voxel is often a deep trough, as particles
leave it in every direction while each neighbour sees only those heading its
way, and raising it lowered every other window against the source. On the
suite in [``tools/vr_suite``](weight_window_benchmarks.md) (pooled figures of merit per CPU second, 16
threads, 3 seeds of 20 s on each of two generations) keeping it raised the
neutron straight duct's from 17 and 30 to 31 and 33 (analog's is 32) and the
tungsten photon shield's from 5.4 and 12 to 16 and 30, with 12 and 42
particles a history in place of 206 and 146. Windows whose source voxel is not
that deep a trough are unchanged. Behind
a 40 cm steel slab the two limits took the automatic windows for the one-day
shutdown dose from a quarter of analog's figure of merit to 2.1 to 4.7 times
it on five generations of six, and they are neutral on the suite's shields
and ducts. That case's decay-photon windows, only a few percent of which rest
on an importance, can still lose to analog: its neutron windows alone, with
the decay photons transported without windows, gave 2x to 3x analog on every
generation.

The pass runs under windows of the importance's groups, not one group's, so
that each group reaches as deep as its own flux. In an iron shield, windows of
one group follow the total flux, which neutrons below 1 MeV carry through
iron's 24 keV window; they never send faster neutrons deep, and the fast
group's importance there stays unknown.

Energy is where flux-based windows go wrong and importance does not: the flux
of slowed-down neutrons grows with density in the passes, and a flux-shaped
window says nothing about whether a neutron at that energy will reach anything
that matters. Over the benchmark suite in [``tools/vr_suite``](weight_window_benchmarks.md) (four seeds,
figures of merit per CPU second, against flux-based windows of one group, all
with the default checks):

| Case | one group, from importance | groups chosen from importance (`energy_bins="auto"`) |
|---|---|---|
| neutron shield, 10 cm voxels | 3.1x | 3.1x |
| neutron shield, 20 cm voxels | 2.9x | 2.9x * |
| neutron shield, 40 cm voxels | 2.2x | 2.5x * |
| neutron straight duct | 8.9x | 9.1x |
| neutron offset duct | 2.0x | 2.3x |
| neutron dogleg | 3.5x | 4.7x |
| photon shield | 2.1x | 6.9x |
| photon offset duct | 4.6x | 9.2x |
| photon dogleg | 2.8x | 5.1x |
| coupled offset duct (photons) | 1.8x | 2.7x |
| **geometric mean** | **3.0x** | **4.2x** |
| worst | 1.8x | 2.3x |

\* from a run with a smaller budget for the importance pass (one group's time rather than one per group), which gave 3.2x overall.

Every case gains, and choosing the groups from the importances gains more than
one group. Groups shaped by the flux instead average 0.7x to 1.1x of one
group: they gain on solid shields and lose in ducts. The means agree with the
analog references within the statistics. Generation takes about twice as long
with one group and up to six times as long with groups (2 s to 40 s on these
cases), most of it in the extra pass. ``energy_bins="auto"`` uses importances
unless ``importance=False``.

### Windows for one target

DeGVR windows are global: they spread the effort so every voxel of the mesh
is reached about evenly. Most shielding questions need one place, such as a
detector, a dose point or the hall behind one wall, and global windows spend
most of their histories elsewhere. ``targets`` makes local windows for cells:

<!-- doctest: skip -->
```python
generator = yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle="neutron", targets=[detector])
windows = model.generate_weight_windows(generator, relative_error=0.1)
print(windows.generation["local"])  # the corridor and the density ramp
```

Generation runs two cheap analog passes at density / N, one from the sources
and one from the targets (particles born in the target cells, with the
sources' energies), and multiplies their fluxes voxel by voxel. That product,
the contributon, is large along the paths that carry particles from the
sources to the targets, and the voxels holding half of it are the corridor.
Outside it the windows are raised by the square of the shortfall, up to
10,000-fold, so particles that wander off the corridor are rouletted rather
than followed. The windows themselves come from passes at densities rising
1.6-fold per step to the full density, each under windows predicted from the
one before, so none rests on a long extrapolation. ``generation["local"]``
gives the ``reverse`` pass, the ``ramp`` and the corridor's size.

Local windows are for the particle the sources emit, with given
``energy_bins``, or for a coupled run's neutrons and photons at once (below).
They gain most with checks at voxel crossings, which
the default makes under surface tracking: over the benchmark suite (see
[Where windows are checked](#where-windows-are-checked)), local windows with
the default checks gained 4.1x over global windows checked at collisions
only (geometric mean over the cases; 5x to 9x on the neutron shields, 11x on the
photon dogleg), against 1.3x for local windows checked at collisions only.
Made for the neutrons alone, in a coupled run they serve the neutrons, not
the secondary photons at the target, and there they did not help.

For the photons at a coupled run's target, generate both particles' windows
together:

<!-- doctest: skip -->
```python
generator = yamc.WeightWindowGeneratorDeGVR(
    mesh=mesh, particle=["neutron", "photon"], targets=[detector]
)
neutron_windows, photon_windows = model.generate_weight_windows(generator, relative_error=0.1)
print(neutron_windows.generation["local"]["importance"])  # the importance pass
```

After the corridor and the ramp, one more pass at full density estimates each
particle's forward importance for the targets, the classic weight-window
generator's idea: every track keeps a ledger of the window bins it entered and the
weight it entered them with, a photon starts with the ledger of the neutron
that made it, and every score of the neutron or photon flux in the target
cells is credited to every bin on the scoring track's ledger. A bin's
importance is the score credited to it over the weight that entered it, the
score a particle there goes on to make, so a neutron's includes the photons it
will make. Each particle's flux at the targets is weighted by the inverse of
what the pass measured for it, so both reach about the same relative error.
The windows are the inverse of the importance, on one scale for both
particles (matched to the corridor's neutron windows, then to the source): a
particle anywhere, neutron or photon, then carries about the same expected
contribution to the target. Importance refines rather than replaces: a
neutron window moves at most 100-fold from the corridor's, and a photon
window at most 100-fold from the neutron window in the same bin (a photon
starts with the weight of the neutron that made it). A bin entered fewer than
20 times, or whose entries went on to score fewer than 10 times, keeps that
reference window: an importance credited by a few scores is mostly noise.

Over a coupled case of the benchmark suite in [``tools/vr_suite``](weight_window_benchmarks.md) (14.1 MeV
neutrons, 150 cm of concrete with an offset duct, the photon flux at a
detector behind it; four seeds, figures of merit per CPU second) and the
tokamak model of issue #26 at a quarter of its density (``t_tokamak_d25``,
photon dose outside a 3 m bioshield):

| Case | Windows | Photon result | Figure of merit |
|---|---|---|---|
| coupled offset duct | global | 1.0e-4 to 2.6e-4 (+/- 12% to 52%) | 0.20 |
| | local, for the neutrons | mostly 0.7e-4 to 1.1e-4, once 6.0e-4 (+/- 72%) | 0.32, from runs that under-sample |
| | coupled, from importances | 1.6e-4 to 2.0e-4 (+/- 8% to 12%) | 0.70 |
| | analog reference | 1.69e-4 +/- 1% | |
| tokamak, 25% density | global | no score | 0 |
| | local, for the neutrons | 1.5e-3 to 4.5e-3 (+/- 20% to 44%) | 0.028 |
| | coupled, from importances | 2.5e-3 to 3.7e-3 (+/- 12% to 20%) | 0.095 |

At the tokamak's full density neither local method converged in two minutes,
and the coupled windows scored no neutron dose at all: their importance pass
saw no neutron reach the detector, so the neutron windows served the photons
alone. Full depth needs more than one pass's importances.

## Saving windows

Generation is the expensive part, so windows can be saved and loaded in
another session or on another machine. ``to_arrow`` writes the bounds, the
mesh, energy bins, particle, roulette settings and the ``generation`` report
to an Arrow IPC file, or returns its bytes with no path, and ``from_arrow``
loads them back:

<!-- doctest: skip -->
```python
windows.to_arrow("bioshield_windows.arrow")

# later, in another session
windows = yamc.WeightWindowBounds.from_arrow("bioshield_windows.arrow")
print(windows.generation)  # the report, as it was when they were made
```

## Applying windows directly

If you already have bounds (e.g. from a previous generation, via
``windows.lower_bounds`` / ``windows.upper_bounds``, or an analytic importance
map) you can build a ``WeightWindowBounds`` yourself. Bounds are flat, indexed
``group * num_voxels + voxel``; pass ``lower_bounds`` and either ``upper_bounds``
or a ``ratio`` that fills them in. A negative lower bound marks a "no window"
voxel that is skipped.

<!-- doctest: skip -->
```python
windows = yamc.WeightWindowBounds(
    mesh=mesh,
  lower_bounds=[1.0] * mesh.num_bins,  # one energy group, one bound per voxel
    upper_bounds=None,         # or omit and pass ratio=
    ratio=5.0,
    particle="neutron",
    survival_factor=3.0,       # > 1
    max_split=10,
    weight_floor=1e-38,
)
```

Windows read back: ``windows.mesh`` and ``windows.energy_bins`` give their
mesh and group edges, and ``windows.window(position, energy)`` the
``(lower, upper)`` window a particle there gets, or ``None`` where it gets
none (outside the mesh or the energy bins, or a voxel without a window).
``windows.to_vtkhdf("windows.vtkhdf")`` writes the bounds for ParaView, one
``lower_bound`` and ``upper_bound`` array per energy group (``lower_bound_E0``,
... when there are energy bins), NaN where a voxel has no window:

<!-- doctest: skip -->
```python
print(windows.window((0.0, 0.0, 50.0), 1.0e6))  # (lower, upper), or None
windows.to_vtkhdf("windows.vtkhdf")
```

## Where windows are checked

A window is checked at collisions and, under surface tracking (the default
``tracking_mode``), as a particle enters a window voxel more than
``crossing_factor`` (default 3) times outside it. Checked at collisions only,
a particle that crosses several voxels in one flight, down a duct, across a
void or through thin material, reaches the last of them with the weight of its
last collision, however far the windows fell on the way, and nothing beyond is
sampled the way the windows intend. At a face the flight stops, the window
acts, and the rest of the flight is sampled afresh: flights are memoryless, so
the tallies stay unbiased. ``weight_window_stats["crossing_checks"]`` counts
the checks made between collisions: at faces, and between them where blended
windows fall steeply (see [Between voxel centres](#between-voxel-centres)).

In a void a face check plays roulette but never splits. Copies made there
would fly the same straight line, scoring alike, until they reached material:
they would cost their tracking and lower no variance. A check at a face that
lies on a cell surface only plays roulette too, as the cell beyond may be a
void. Instead a particle that has just crossed a cell surface into material is
checked there, where its copies' flights part. On the suite in
[``tools/vr_suite``](weight_window_benchmarks.md) (pooled figures of merit per CPU second, 4 threads, 3 seeds
of 20 s) this raised the coupled offset duct's from 1.6 to 2.6, the neutron
dogleg's from 22 to 25 and the neutron straight duct's from 18 to 19 under the
default windows, and on windows falling steeply across voids from 7.0 to 9.2
(straight duct) and 53 to 60 (tungsten shield), with 10% to 60% fewer
particles a history; the photon dogleg's went from 26 to 24, and the photon
offset duct's median over 35 seeds stayed at 4.6.

A photon made in the run (a secondary photon from a neutron collision, or a
N1S decay photon) is also checked where it is born, as at a collision, when its
window checks at collisions. It starts with its neutron's weight, which the
photon windows there may put far outside their band: checked at birth, it is
split or rouletted before its first flight rather than after it. On the
coupled steel-water shield of [``tools/vr_suite``](weight_window_benchmarks.md) this raised the photon
detector's figure of merit from 7.3 to 10.5 per CPU second, and the neutron
detector's from 30 to 39, as fewer photons are transported (6 seeds each, the
means unchanged). Behind the coupled offset duct, where a few heavy photons
streaming down the duct dominate the photon detector's error, it made no
clear difference.

``checks`` and ``crossing_factor`` change where and how often:

<!-- doctest: skip -->
```python
windows.checks = ["collision"]  # at collisions only
windows.checks = ["collision", "exit"]  # at collisions and as a particle leaves a voxel
windows.crossing_factor = 1.0  # act at a face whenever the weight is outside the window
windows.checks = None  # back to the default
```

``"entry"`` checks a particle against the window of the voxel it enters,
``"exit"`` against the window of the voxel it leaves, and ``"collision"`` at
collisions, in any combination. Stopping flights costs time, so
``crossing_factor`` acts at a face only when the weight is that many times
outside the window and leaves smaller corrections to the next collision.
Delta tracking (``tracking_mode="woodcock"`` or ``"hybrid"``) has no flight
from face to face to stop at: there, unset checks check at collisions only,
and checks set to include ``"entry"`` or ``"exit"`` are refused.

The default comes from the benchmark suite in [``tools/vr_suite``](weight_window_benchmarks.md): concrete
shields, solid and with straight, offset and dogleg ducts, for 14.1 MeV
neutrons, 1.25 MeV photons and a coupled run, with DeGVR windows on 10 to 40
cm voxels. Figures of merit per CPU second, over 4 to 12 seeds, against
collision checks only:

| Checks | Geometric mean over the cases | Worst case | Best case |
|---|---|---|---|
| collision, entry at factor 3 (default) | 1.9x | 0.85x (neutron dogleg) | 19x (photon shield) |
| entry at factor 3 | 1.9x | 0.63x (coupled, offset duct) | 23x (photon shield) |
| collision, entry and exit at factor 3 | 1.8x | 0.78x (coupled, offset duct) | 19x (photon shield) |
| collision, exit at factor 1 | 1.7x | 0.72x (neutron dogleg) | 13x (photon shield) |
| collision, exit at factor 3 | 1.7x | 0.88x (neutron shield) | 9x (photon shield) |
| collision, entry at factor 1 | 1.6x | 0.32x (neutron dogleg) | 23x (photon shield) |
| collision, entry at factor 10 | 1.6x | 0.94x (straight duct) | 8x (photon shield) |
| collision, exit at factor 10 | 1.3x | 0.67x (coupled, offset duct) | 4x (photon dogleg) |

Photons gain most: they fly furthest between collisions, so collision checks
lag the windows furthest, and in the photon shield collision checks alone
under-sampled the detector (every run flagged ``tally_undersampled``, and the
best-case figures above are uncertain for it). Neutrons in a solid shield gain
1.4x to 1.7x. Where a duct carries neutrons around a bend, checks at a factor
of 1 split the particles streaming down the first leg, most of which never
turn the corner, and cost more than they save (0.32x); a factor of 3 nearly
breaks even and 10 gains 1.2x there. Compare ``results.time_to_error`` with
``checks=["collision"]`` or a larger ``crossing_factor`` on a short run where
that matters.

### Between voxel centres

A window is constant over its voxel, so windows that fall steeply fall in
steps at the voxel faces: a particle colliding just short of a face is checked
against the window of the voxel it is in, however far the next one sits below.
``interpolated=True`` blends the window at a point between the centres of the
eight voxels around it instead (the logarithms of the bounds, weighted
trilinearly by nearness), so windows falling by a constant factor per voxel
fall by a constant factor per centimetre:

<!-- doctest: skip -->
```python
windows.interpolated = True
print(windows.window((x, y, z), energy))  # the blended window at that point
```

A neighbour without a window drops out of the blend, and beyond the outermost
voxel centres the window is the outermost voxel's. Crossing checks see the
blended window at the face, the same from both sides.

Where the blended window falls by more than ``max_split`` from one face of a
voxel to the next (or from where a flight starts to the next face), one check
at the far face could not split a particle down to it. Such a stretch of
flight is also checked between the faces: where the weight first comes
``crossing_factor`` above the window, as a face check would act, or, for a
particle still that far above after its last check, where the window has
fallen by another ``crossing_factor``. The copies fly on from there and are
checked again further along, so the weight follows the window down the
stretch rather than arriving at the far face many splits too heavy. Where
these checks fall depends only on the particle's path, not on how far it flies
before its next collision, so stopping there keeps flights memoryless and the
tallies unbiased. In a void, and for windows that are not blended, checks stay
at the faces.

Over the benchmark suite in [``tools/vr_suite``](weight_window_benchmarks.md) (the same DeGVR windows with
the default checks, blended or not, four seeds each, figures of merit per CPU
second), blending gains most where windows fall steeply across coarse voxels
and costs a little in ducts:

| Case | Figure of merit, blended / not | Mean against the analog reference, not blended | blended |
|---|---|---|---|
| neutron shield, 40 cm voxels | 1.20x | +1% | +1% |
| neutron shield, 20 cm voxels | 0.97x | +2% | +2% |
| neutron shield, 10 cm voxels | 1.11x | +8% (1.0 sigma) | +5% (0.8 sigma) |
| photon shield | 1.24x | -33% (2.5 sigma) | -15% (0.6 sigma) |
| photon offset duct | 1.01x | -31% (2.4 sigma) | +5% (0.2 sigma) |
| photon dogleg | 1.02x | 0% | +6% (0.5 sigma) |
| neutron offset duct | 1.01x | -12% (1.3 sigma) | -8% (0.8 sigma) |
| neutron dogleg | 0.89x | +1% | +2% |
| neutron straight duct | 0.86x | -2% | -2% |
| coupled offset duct (photons) | 0.96x | +15% (0.4 sigma) | +10% (0.3 sigma) |

The geometric mean is 1.02x, but the photon rows say more than the figures of
merit: there the windows taken voxel by voxel under-sampled the detector,
reading about a third low with errors too small to show it, and blended they
did not. Photons fly furthest between checks, so a step in the windows they
cross unchecked costs them most. Turn it on for photon windows, and for
neutron windows on coarse meshes. Windows from a [density
ramp](#shields-too-deep-for-one-generation) are blended already: behind a 3 m
bioshield, the same windows read the neutron dose 6 times low without it.


A run with ``weight_window_maps=True`` counts, per voxel,
``unchecked_heavy_crossings``: faces a particle crossed more than
``max_split`` times above the window with no check there (checks at
collisions only, under delta tracking or by choice, or a ``crossing_factor``
above ``max_split``). ``results.diagnose()`` reports them, and a tally whose
bins look under-sampled (``tally_undersampled``), which is how a duct's
heavy, rare contributions show.

### Where a tally's large scores came from

Roulette gives a particle that survives it the window's weight. Where the
window is right for the particles there, that costs nothing. Where it is right
on average but far too high for the few that go on to score (those that head
down a duct, or reach a detector by a path the rest do not take), the
survivors carry a weight far above what their path is worth, and the tally is
a lottery: rare, large scores carry its mean and its error, and a run can read
low with an error too small to show it.

A run with ``weight_window_maps=True`` traces this. Each track remembers the
window bin in which roulette last raised its weight (a split copy, and a photon
a neutron made, take their parent's), each score is credited to it, and per
tally the run adds up, over histories, the score from each bin and its product
with the history's whole score in the tally. The second sums split the tally's
second moment (the sum over histories of the squared score, which sets its
error) among the bins, and the first its mean. A bin with a far larger share
of the second moment than of the mean is where the lottery is drawn:

<!-- doctest: skip -->
```python
import numpy as np

results = model.simulate_transport(max_runtime=60, weight_window_maps=True)
for f in results.diagnose():
    if f["code"] == "scores_from_roulette_survivors":
        print(f["message"])  # which tally, what share, and where
maps = results.weight_window_maps
assert maps is not None
entry = maps["photon"]
shares = entry["score_origins"]["detector"]  # per tally that scored
second = np.reshape(shares["second_moment_share"], entry["shape"])
mean = np.reshape(shares["mean_share"], entry["shape"])
```

``results.diagnose()`` reports ``scores_from_roulette_survivors`` for a tally
when the bins whose share of its second moment is at least five times their
share of its mean carry a quarter of it or more (a warning at a half), naming
the worst bin's place and energy. What the bins do not hold came from
particles no roulette raised (``unrouletted_share`` in its ``values``).
``windows.to_vtkhdf(path, results=results)`` writes both shares per tally
beside the windows, as ``second_moment_share <tally>`` and ``mean_share
<tally>``.

On a coupled offset duct (photons at a detector behind 150 cm of concrete),
52% of the photon detector's second moment came from photons that roulette
raised in two bins, though they made 6% of its mean: one in the duct at 51 cm
for photons of 30 to 100 keV, which scatter off its walls and fly on along it.

### Windows by direction

Where particles stream, a bin's importance depends on where a particle heads:
a photon in a duct flying on along it is worth far more than one heading into
the wall. One window per bin is right on average there and wrong for both. A
photon rouletted up to the window that then flies along the duct reaches the
detector far heavier than its path is worth, and a few such photons carry the
tally (``scores_from_roulette_survivors`` above names where).

Windows from importances (the default) therefore learn each bin's importance
by direction too. Over the entries into a bin and the turns within it (a
collision that changes a particle's direction), the importance pass sums the
score each went on to make times its direction, and the weight it entered
with times its direction. The importance is modelled as a lobe: toward a
direction ``u`` it is ``(1 - a) + a g(u)`` of the bin's average over
directions, ``g`` a von Mises-Fisher density (a mean direction and a
concentration) relative to an even one, and ``a`` the lobe's share. The
entering weights' directions are fitted with a von Mises-Fisher distribution;
weighting them by the importance gives the scores' directions, and the lobe
is fitted so that their mean and the mean of their outer product (a third
sum, of the score times the direction's outer product) match the scores'.
The mean alone cannot tell the share from the concentration: a wide lobe
carrying all the importance and a narrow one carrying part of it move the
scores' mean alike, and the spread about it tells them apart. The share is
measured per bin, between 0.1 and 0.9. A bin whose lobe would carry less
than a tenth of its importance, or whose importance is nearly even over
directions, gets no lobe. A bin with fewer than 20 entries or 30 credited
scores of its own pools its sums with its face neighbours' in the same
energy group, and gets a lobe from those if together they reach both: a
sparse bin beside bins with lobes would otherwise roulette the particles
heading the way that matters as hard as those heading away.

A lobe acts in two ways.

- **The window depends on the direction.** A particle heading into the lobe
  meets a lower bound lowered by the importance there, so it is not rouletted
  up to a weight far above what its path is worth; one heading away meets a
  window raised, at most twofold and at most by ``1 / (1 - a)``, the
  importance behind the lobe over its average. Toward the lobe the upper
  bound stays: copies
  split from a particle head the same way until their next collision, and
  along a duct, where the lobe points, they reach the tally together, the time
  of many particles for the variance of one.
- **Prompt photons head into the lobe.** A photon a reaction emits evenly
  over directions (a capture photon, for one) in a bin with a lobe is sent
  into it more often, its weight divided by the lobe's importance toward the
  direction drawn, so the tallies stay unbiased. Photons born where few
  heading their way would score are no longer the lottery tickets.

<!-- doctest: skip -->
```python
windows = model.generate_weight_windows()
for w in windows:
    print(w.particle, w.generation["importance"]["lobes"])  # bins with a lobe, concentrations, shares
    w.to_vtkhdf(f"{w.particle}.vtkhdf")  # lobe_direction, lobe_concentration, lobe_scale, lobe_share
# One window for every direction instead:
for w in windows:
    w.direction_lobes = None
```

``direction_lobes`` holds, per bin, ``None`` or ``(mean, concentration,
scale, share)``: the unit direction the importance peaks in, how narrow the
lobe is (it falls by e at about ``sqrt(2 / concentration)`` radians from the
peak), the importance averaged over the directions particles entered the bin
with, over its average over all directions, and the share of the importance
the lobe carries. ``to_vtkhdf`` writes the lobes' directions as a vector
field (arrows in ParaView's Glyph filter), with their concentrations, scales
and shares. When ``scores_from_roulette_survivors`` still
fires, its suggestion says whether the worst bin has a lobe: with one, a
longer generation sharpens it; without, the bin had too few scores.

Over the benchmark suite in [``tools/vr_suite``](weight_window_benchmarks.md)
(default windows, three runs of 30 s on 16 threads, figures of merit per CPU
second, pooled), with lobes that carried a fixed half of the importance (the
first version, before the share was measured), the same windows with their
lobes and without
(``direction_lobes = None``), so the two columns differ only in what the
lobes do in transport:

| Case | Analog | Without lobes | With lobes |
|---|---|---|---|
| Photon dogleg | 0.56 | 32 | 43 |
| Steel and water, coupled | 0.12 | 24 | 29 |
| Coupled offset duct, neutron detector | 0.11 | 1.7 | 2.0 |
| Photon slab (concrete) | 0.026 | 45 | 50 |
| Photons in tungsten | 0.14 | 79 | 87 |
| Photon offset duct | 0.43 | 6.6 | 6.9 |
| Water | 0.91 | 339 | 356 |
| Solid shield (neutrons, 10 cm voxels) | 0.15 | 159 | 166 |
| Neutron dogleg | 1.1 | 42 | 42 |
| Straight duct | 47 | 86 | 83 |
| Neutron offset duct | 0.91 | 6.0 | 5.4 |
| Coupled offset duct, photon detector | 0.15 | 1.2 | 0.78 |

Lobes pay where photons born in the shield head every way and only some of
them are worth keeping, and are within the noise on the neutron cases. The
means agree with analog within its error.

The coupled duct's photons are made by neutrons all along the duct and its
walls. Its photon detector is still the hardest case, and lobes do not fix it:
its runs are heavy-tailed (the variance of the variance reaches 0.58), and
``scores_from_roulette_survivors`` finds most of the second moment coming from
roulette survivors in a few bins. The three runs above spread from 0.65 to
1.2 with lobes and 0.94 to 1.5 without; on another generation the two gave
1.20 and 1.22.

Toward a lobe only the lower bound drops. Lowering both, as the first
version did, split the particles heading into the lobe, and the copies of a
split head the same way until their next collision. On the straight duct the
lobes point down the duct, and the duct and the detector are void: copies split
at the duct wall reach the detector together, the time of many particles for
the variance of one, and particles per history tripled. On the same windows
(three 30 s runs each, pooled):

| Case | Both bounds lowered | Lower bound only | Upper bound lowered at most twofold |
|---|---|---|---|
| Straight duct, generation 1 | 39 | 85 | 71 |
| Straight duct, generation 2 | 30 | 68 | |
| Neutron offset duct | 4.8 | 6.3 | 4.9 |
| Coupled offset duct, photon detector | 0.78 | 1.2 | 0.33 |
| Coupled offset duct, neutron detector | 2.5 | 2.4 | 2.4 |
| Photon offset duct | 7.5 | 6.0 | 8.3 |
| Photon dogleg | 52 | 47 | 50 |
| Solid shield (neutrons, 10 cm voxels) | 192 | 168 | 193 |
| Water | 401 | 344 | 383 |

Where copies part soon after a split the extra splitting paid: in the
shields, at their next collision, and on the photon ducts, at the next wall
as they head for the bend or along the duct. Lowering the upper bound at most
twofold kept most of that, but still lost a sixth on the straight duct, the
case where the windows gain least (see
[the benchmarks](weight_window_benchmarks.md)), and the offset ducts' runs
turned heavy-tailed (the coupled duct's photon runs spread from 0.18 to 2.0).

The share was first fixed at one half. Measured per bin it is mostly
higher: in the median bin the lobe carries 0.7 to 0.9 of the importance,
depending on the case, and in a tenth of the bins less than 0.3 to 0.6. On
default windows from three generations per
case (seeds 1 to 3, 120 s on 16 threads), each run 1,000 times for 20,000
histories on one thread, the same windows with lobes fitted with a measured
share, with the fixed half, and without lobes (figures of merit per CPU
second, the three generations' runs pooled):

| Case | Measured share | Fixed half | No lobes |
|---|---|---|---|
| Coupled offset duct, photon detector | 7.3 | 4.2 | 4.7 |
| Coupled offset duct, neutron detector | 4.2 | 3.3 | 3.6 |
| Photon offset duct | 196 | 126 | 124 |
| Neutron offset duct | 8.3 | 7.7 | 7.6 |
| Photon dogleg | 103 | 105 | 92 |
| Steel and water, coupled, neutron detector | 41 | 40 | 39 |
| Steel and water, coupled, photon detector | 15.3 | 14.2 | 14.4 |

The measured shares lower the windows further toward a lobe and send more
of the particles heading away from it to roulette: 3% to 9% less CPU per
history than the fixed half. The means agree within two standard errors.

A lobe raises a window at most twofold. Unbounded, a bin by the neutron
offset duct's source with a narrow lobe raised the window of the neutrons
heading away from it 13-fold, and that generation lost (3.1 against 5.0);
with the bound it gains (5.9). The bound costs the coupled duct about half
its photon gain in the generation that gained most (2.0 against 3.95), as
there a strong raise toward the walls is right. With the share measured, the
importance behind a lobe bounds the raise too, at ``1 / (1 - a)``. Bounded by
that alone (up to tenfold), the windows above gained at most 4% (on the
neutron and photon offset ducts) and lost 2% to 14% on the other five
figures, the most on the coupled duct's photons, so the twofold bound
stays.

A source's particles are not sent into their birth bin's lobe. Tried on the
unbounded windows with a fixed share, it lost 4x on the photon offset duct
(1.1 against 4.3), a quarter on the coupled duct's photons, and gained
nowhere. With measured shares and the twofold bound, on six generations per
case (each window set run 1,000 times as above, pooled), it no longer loses
4x but does not pay reliably either: the neutron offset duct lost 12%, the
coupled duct's photons gained 4%, its neutrons 46% and the photon offset
duct 20%, and from one generation to the next it ranged from 0.6 to 2.3 of
the windows without it, the coupled duct's neutron mean sitting 0.9% (two
standard errors) lower.

### Aimed scatters

Windows see one voxel at a time, and a void voxel cannot tell a particle
heading for the detector from one heading away. In a shield with a duct, a
particle scattered in the duct wall into the narrow cone that streams up the
duct crosses void voxels (where checks do not split, see ``checks``) and
reaches the detector unsplit, often thousands of times above its window
there: a handful of such histories can carry a run's variance, and the run
looks converged until one arrives.

Windows therefore aim scatters (``scatter_aim``, on by default): photon
windows a photon's coherent and incoherent scatters, neutron windows a
neutron's elastic scatters. A coherent scatter in a bin with a tally region
in sight draws eight outcomes from the physical sampler, keeps one with a
probability that grows with its importance, and corrects the weight so every
result's expectation is unchanged (see [the method](method.md#aimed-scatters)).
An outcome's importance is the larger of what its window toward its direction
says and how much uncollided track its ray makes in a tally region, on the
windows' scale.

Eight physical draws find the narrow cone that streams up a duct only as
often as the physics sends a photon there, so an incoherent scatter instead
draws one outcome heading straight at a tally region, beside two physical
ones. That outcome counts for the physics' chance of the direction over its
own; the physical draws heading into a region count for nothing, so each
direction is still covered exactly once, and the physical draws only have to
cover the directions away from the regions. The streaming direction is then
found at every scatter, with the small weight the physics gives it, and the
photons it sends up the duct arrive near the weight the windows expect there.
Prompt photons emitted evenly by neutron collisions in such a bin, N1S
decay photons and a shutdown dose run's copies of them are aimed the same
way when they are born, and so are the two
photons of a positron's annihilation, together along the axis they share. A
coherent scatter keeps
its eight physical draws and adds one heading at a tally region too. As
coherent scattering is sharply forward at high energy, each of its outcomes
counts for the physics' chance of its direction over the chance of drawing
it either way, so an outcome heading at a region that happens to lie in the
forward peak cannot carry a large share of a result.

A neutron's elastic scatter draws eight whole elastic scatters from the
physical sampler, cosine and energy together. Off a nuclide at rest (above
the free-gas range, 400 kT by default, and not bound by a thermal scattering
table) it draws one outcome heading at a tally region too, weighed as a
coherent scatter's are: at high energy elastic scattering is sharply forward
too. Hydrogen's scatters, whose target moves at every energy, and scatters
in the free-gas range or bound by a thermal scattering table draw nothing
toward a region and only four physical outcomes: each is traced toward the
regions, and with nothing drawn toward them the choice among them rarely
matters much. On the neutron shields below, four instead of eight cut the
CPU of a run by 2% to 21% for about the same variance. Leaving these
scatters unaimed instead was worse: it gained up to half in water on one
set of windows but lost 8% to 13% through concrete and 8% to 49% behind
the offset and dogleg ducts. Inelastic scatters are not aimed.

The regions aimed at are the cells of the tallies binned by cell, and the
boxes of the tallies binned by a mesh, that score the particle: a photon
tally with a particle filter gives neutrons none. A tally binned by material
or surface, or with neither cells nor a mesh, gives none, nor does a region
whose box is over a quarter of the geometry's (there is nowhere in
particular to aim), and with more than 32 regions none is aimed at.

A scatter aims only where, from one of 64 points in the voxel, an uncollided
ray at the middle energy of the bin's group carries a region's importance
(its uncollided track in the region, on the windows' scale) to ten times the
bin's own, so in the bulk of a shield the windows alone guide the particles.
Aiming wherever a region was in sight (within five mean free paths) cost a
third of the neutron figure of merit through a concrete slab, for draws and
ray traces that changed nothing; for photons, the rule above raised the
figure of merit by a third behind the offset duct, and by two thirds or more
for the prompt photons behind steel and water layers. Many points,
because down a duct a region is seen only from inside the duct and from the
wall within a mean free path or so of it, which at the duct's mouth can be a
small corner of a voxel.

A voxel that touches a duct only along an edge can still have no point
that sees the region, though a photon scattered there can head down the
duct, unaimed and far above the windows. So in a run a photon's scatter
also aims where one of the 26 voxels around its own sees a region. Behind
the photon offset duct, on four sets of default windows, this raised the
figure of merit by a third to nearly double on three of them, where 9 to 56
runs of 1,000 had held half the variance and now more than 100 did. Behind
the coupled offset duct one set of four had half its variance in one run (a
figure of merit of 0.9); this raised it to 8.2, and moved the others by 3%
at most. Through the photon slabs it moved the figure of merit by -16% to
+3%. Neutron scatters judge sight from their own voxel alone: from the
voxels around it they lost a fifth to two fifths through concrete and
behind the neutron offset duct. So do photon scatters in a generation's
passes, where the voxels around cost a generation on the tungsten slab
twice the CPU in one seed of four and left the coupled duct's windows a
fifth worse.
Which voxels see a region is worked out once, for all their energy groups,
before transport starts and on the run's threads, and kept with the rest of
the aim's setup for the model's later runs while its tallies, materials,
windows and source stay the same.

Most voxels see no region, and tracing rays from every voxel was most of
what aiming cost to set up. So 32,768 lines are first cast through each
region, from points in its box in directions spread over the sphere. Each
credits every voxel it crosses with what a ray from there, back along the
line through the region, carries, so one line serves every voxel along it.
Only a voxel a line saw the region from, or one next to it, then traces its
own 1,024 rays (points in the voxel paired with points in the regions),
stopping once it sees. Lines alone would not do. They also see through
slivers of a voxel that its 64 points miss: on one window set each behind
the neutron offset and dogleg ducts, aiming in those voxels too gave
figures of merit 11% and 8% lower. And down a duct few lines from the
region reach the duct's mouth, but a voxel that sees only through a corner
lies next to one that sees along most of its rays. A ray also stops looking for the next boundary where its
optical depth already rules it out, which saves most on free-form surfaces,
searched in proportion to the distance. On the quarter-density tokamak
behind its bioshield (`tools/vr_suite`), the first run of 200 histories on
16 threads under default windows took 14 s, against 31 s with every
voxel tracing rays of its own, and on a 1 m window mesh 29 s, against
239 s. On those windows and behind the suite's photon, neutron and coupled
ducts and slabs, the voxels that see a region are those that did before,
but for one or two of the 140 to 8,600 per case and up to 13 more. On eight
default window sets behind those ducts and slabs, each scored by 1,000 runs
of 20,000 histories, 93% of the runs scored exactly as before, and the
figure of merit rose 0% to 7% from the cheaper setup.

Nor is a region aimed at whose score comes mostly from the source's own
particles arriving uncollided. Down a straight duct the source sees, nine
tenths of the detector's neutron flux, and nearly all its variance, came
from source neutrons that streamed straight to it: aiming the scatters cut
the variance of the rest by more than half, but the rest was 2% of it, and
the aim cost two thirds more CPU time. Before a run, rays from source
particles to points in each region (as if the source emitted evenly)
estimate the share of the source's importance, the inverse of its windows
where it is born, that its uncollided particles carry there, and a region
where that is at least half is left to the windows. With several regions,
each is taken to hold an even share of the source's importance.

<!-- doctest: skip -->
```python
windows = model.generate_weight_windows()
photon = next(w for w in windows if w.particle == "photon")
photon.scatter_aim = False  # scatters drawn as the physics alone gives them
```

Scatters are aimed under surface tracking (the default ``tracking_mode``);
delta tracking (``"woodcock"``, ``"hybrid"``) and the GPU kernels scatter
unaimed, and so is a shutdown dose run's neutron transport, which scores
nothing to aim at.

On a set of benchmark shields, aiming changes the detector's figure of merit,
1/(R² T) with R its flux's relative error and T the CPU time, as below. The
photon shields are 90 cm of concrete between a 1.25 MeV point source and a
20 cm detector cube (10 cm of tungsten for the last photon row). The neutron
ones are 150 cm of concrete (100 cm of water for the last neutron row) before
a 14.1 MeV neutron source, scored on the neutron flux at the detector. The
coupled ones are 150 cm of concrete and 80 cm of alternating 10 cm layers of
steel and water before the same neutron source, scored on the prompt photons
at the detector. Each pair is two sets of windows generated independently,
and each figure comes from 1,000 runs of 20,000 histories, so the rare heavy
history a run can draw is counted.

| Shield | Without aiming | With aiming |
|---|---|---|
| Photons, duct offset from the source (no line of sight) | 35 / 28 | 609 / 588 |
| Photons, dogleg duct | 258 / 219 | 265 / 237 |
| Photons, no duct | 375 / 383 | 361 / 393 |
| Photons, 10 cm tungsten, no duct | 598 / 635 | 674 / 587 |
| Neutrons, straight duct (the source sees the detector) | 57 / 69 | 57 / 69 |
| Neutrons, duct offset from the source | 3.8 / 3.7 | 7.2 / 9.5 |
| Neutrons, dogleg duct | 36 / 32 | 34 / 35 |
| Neutrons, no duct | 152 / 168 | 157 / 168 |
| Neutrons, 100 cm water, no duct | 368 / 353 | 325 / 338 |
| Coupled, duct offset from the source, prompt photons | 1.6 / 2.1 | 14.1 / 15.2 |
| Coupled, steel and water layers, prompt photons | 32 / 27 | 57 / 44 |

Without aiming the coupled duct case is heavy-tailed: half the variance comes
from 5 and 13 runs of the 1,000. Aimed, it takes 22 and 24. Behind the
neutron offset duct aiming doubles the figure of merit but leaves a heavier
tail: half the variance comes from 4 and 10 runs, against 23 and 26 without.
Down the straight duct no scatter is aimed (see above). In the dogleg ducts
the aim about pays for its extra CPU (about 80% more for photons, 55% for
neutrons), and where nothing streams it moves the figure of merit within
about a tenth either way. In water, where most scatters are off hydrogen, it
cut the variance by a fifth for two fifths more CPU when each hydrogen
scatter drew eight physical outcomes; with four, the CPU drops by 8% and 21%
on two sets of windows for about the same variance, and the figure of merit
rises by 2% and 25%.

## Checks before a run

Windows that cannot work as set are caught before any transport. A bound that
is not finite, or an upper bound that is not above its lower bound, is refused
when the windows are built. A run then warns, before transporting anything,
when the windows where most source particles are born sit more than ten times
below or above the source weight, when the energy bins miss most source
particles, or when ``weight_floor`` is above some lower bounds.
``model.check_weight_windows()`` makes the same checks without running, and
more: neighbouring voxels, or neighbouring energy groups, whose windows differ
by more than ``max_split``, and bins without a window. It returns findings, the
dicts ``results.diagnose()`` returns (below); the run prints the ones whose
``severity`` is ``"warning"``.

## What the windows did

A run with windows reports what they did: how often they split, rouletted and
killed, and whether they acted at all. ``results.weight_window_stats`` is a
dict of counts, or ``None`` for a run without windows and for combined,
reloaded or transmutation-step results:

<!-- doctest: skip -->
```python
s = results.weight_window_stats
if s is not None:
    print(s["split_copies"] / s["histories"])  # split copies per source history
    print(s["histories_at_split_budget"])  # histories whose split budget ran out
    print(s["no_window"] / (s["checks"] + s["no_window"]))  # collisions with no window
```

The keys are ``histories``, ``particles`` and ``max_particles_per_history``;
``checks`` (collisions at which a window was checked) and ``no_window``
(collisions outside the window mesh or energy bins, or in a voxel without a
window, where the windows do nothing); ``split_events``, ``split_copies``,
``max_split_copies_per_history`` and ``splits_capped_at_max_split`` (splits
that needed more than ``max_split`` copies); ``split_copies_into_void`` (split
copies that reached a void before their first collision, under surface
tracking: copies part only where each collides, so these cross the void
together, scoring alike); ``split_budget``,
``histories_at_split_budget`` and ``splits_cut_short``; ``roulette_kills`` and
``roulette_survivals``; ``weight_floor_roulettes`` and ``weight_floor_kills``.
The run summary prints most of them on one line. ``coverage`` gives, for each
particle with a window, the fraction of the geometry's bounding box the window
mesh covers and the axes it stops short on, for example
``{"neutron": {"fraction": 0.5, "short_on": ["z"]}}``; particles outside the
mesh run analog.

Three things also print a warning, whatever the ``verbose`` setting:

- **The split budget.** A history stops splitting once it holds 10,000 split
  copies: the copies it has made, less the particles weight-window roulette has
  killed. So a history that splits on the way into a shield and is rouletted on
  the way back can still split where it arrives too heavy. It also stops once it
  has made a million copies in all, so a history that splits and is rouletted
  over and over cannot hold up the end of a run. The tallies stay unbiased, but what the history reaches last gets fewer, heavier particles.
  A few such histories is normal and there is
  nothing to change: with DeGVR windows on 3D concrete, steel and air models,
  up to 1.5% of histories reached the budget, and a budget a hundred times
  larger cut the deepest tally's error per history by up to a quarter but
  transported up to about 80% more particles, so the run was no more
  efficient. The run warns when 5% of histories reach it, which usually means
  the windows split far more than the flux falls: they drop faster than the
  flux from voxel to voxel, or sit far below the source weight.
- **The weight floor.** A particle below ``weight_floor`` plays a roulette with
  the floor as its survival weight, which keeps the tallies unbiased. Where
  the floor is below the particle's window, that roulette stands for the
  window's own (which would raise the weight at most ``max_split`` times in
  one step) and is counted with the window's roulettes: a weight can fall far
  below its window between two checks. Where the floor is above the window it
  overrides the window there, and only those roulettes count as
  ``weight_floor_roulettes``. Keep ``weight_floor`` below every lower bound,
  as the default (1e-38) is.
- **No window acting at any collision**, for example energy bins that miss
  the source: the windows then do nothing.

The split budget is not a setting: the warnings point at the windows instead.

### Where the windows acted

The counts above say whether the windows acted, not where. A run with
``weight_window_maps=True`` keeps the same outcomes for every energy group and
voxel of each window's mesh:

<!-- doctest: skip -->
```python
import numpy as np

results = model.simulate_transport(total_particles=100_000, weight_window_maps=True)
maps = results.weight_window_maps  # None for a run without weight_window_maps=True
assert maps is not None
m = maps["neutron"]
shape = m["shape"]  # (n_groups, nz, ny, nx), the order of lower_bounds
splits = np.reshape(m["split_copies"], shape)
too_heavy = np.reshape(m["mean_log_above"], shape)
windows.to_vtkhdf("windows.vtkhdf", results=results)  # bounds and maps, for ParaView
```

Each entry has ``checks``, ``in_window``, ``above_window`` and
``below_window`` (the checks that found the weight inside, above and at or
below its window), ``split_events``, ``split_copies``, ``roulette_kills``,
``roulette_survivals``, ``weight_floor_events``, ``splits_cut_short`` and
``no_window``, plus two measures of how well the windows fit the particles
that reach them:

- ``mean_log_above``: how many e-folds too heavy particles arrive, over the
  checks above the window. Up to about ``ln(max_split)`` (2.3 for the default
  10) is what windows falling with the flux give. Much more means the windows
  fall faster than particles can follow, or particles stream across voxels
  without a collision to check them.
- ``mean_log_below``: how many e-folds too light particles arrive, over the
  checks at or below the window, typically particles scattering back from
  deeper voxels. Large values mean particles split on the way in only to be
  rouletted on the way back.

Every run, with maps or without, records which windows each particle ran
under: ``results.runs[0]["weight_windows"]`` maps the particle to the
windows' ``fingerprint``, a hash of their mesh, energy bins, bounds and
settings that saving and loading them keeps. ``to_vtkhdf(path,
results=...)`` refuses windows whose fingerprint is not the run's, so a map
cannot be written beside the bounds of another generation on the same mesh,
and when comparing runs the record says which windows each used:

<!-- doctest: skip -->
```python
used = results.runs[0]["weight_windows"]  # {"neutron": "3f9a...", ...}
assert used["neutron"] == windows.fingerprint
```

Maps hold about 120 bytes per bin (energy group times voxel), 120 MB for a million
bins, and on a 3,300-voxel concrete shield they slowed transport by about
12%, so they are off by default. They cost no extra particles, and the means
do not change.

### Findings: what to change

``results.diagnose()`` turns all of the above into findings, each a dict a
person can read and a program can act on, with no English to parse:

<!-- doctest: skip -->
```python
for f in results.diagnose():
    print(f["severity"], f["code"], f["values"])
    print("  ", f["message"], f["suggest"])
    worst_bins = f["bins"]  # flat window bins, worst first: index lower_bounds or the maps
```

``code`` names the check, ``severity`` is ``"warning"`` (the windows work
against the run, and the run printed it) or ``"info"``, ``particle`` says whose
windows, ``values`` holds the numbers behind it and ``bins`` the window bins it
applies to. The findings of ``model.check_weight_windows()``, made before the
run, come first, then those from what the windows did:

| ``code`` | Found | Usual change |
|---|---|---|
| ``windows_below_source_weight``, ``windows_above_source_weight`` | windows where the source is born sit more than tenfold from the source weight | scale the windows so the source weight falls in the window at the source |
| ``energy_bins_above_source``, ``energy_bins_below_source`` | the energy bins miss most source particles | extend the energy bins |
| ``weight_floor_above_windows``, ``weight_floor_roulettes`` | ``weight_floor`` above some windows | lower ``weight_floor`` |
| ``steep_neighbours`` | neighbouring voxels whose windows differ by more than ``max_split`` (info: generated windows nearly always have such steps, and smoothing them did not make runs more efficient) | nothing, unless the run reports ``splits_capped``, ``arrive_too_heavy`` or ``tally_undersampled`` there: then a finer window mesh there |
| ``steep_groups`` | neighbouring energy groups whose windows differ by more than ``max_split`` in a voxel | expected deep in a shield; fewer groups if the maps show heavy splitting there |
| ``missing_windows``, ``no_window_collisions``, ``windows_never_acted`` | bins, or collisions, with no window; with the model (before a run), ``missing_windows`` counts only voxels that hold material, since void and the space outside the geometry need none | a longer generation, or a mesh and energy bins over where particles go |
| ``particles_without_windows`` | the model transports a particle its tallies score, and no window is for it, so it runs analog (a coupled model given neutron windows only) | windows for every particle the tallies need: ``generate_weight_windows()`` makes them |
| ``mesh_short_of_geometry`` | the window mesh stops short of the geometry | extend the mesh, unless that part needs no windows |
| ``split_budget`` | more than 5% of histories reached the split budget | regenerate the windows, or a coarser window mesh |
| ``splits_capped`` | more than 20% of splits needed more than ``max_split`` copies | a finer window mesh where the windows fall steeply |
| ``split_copies_cross_voids`` (info) | more than a quarter of split copies reached a void before their first collision, and they are more than 5% of the particles transported: they crossed it together, costing the tracking of many particles for the variance of fewer there | nothing if the figure of merit is good; if poor, the windows split at the edge of a void heading into it (a duct wall, a shield facing a detector gap): compare a lower ``max_split`` |
| ``arrive_too_heavy`` | in these bins particles arrive more than one split's worth too heavy (a warning when over 1% of checks do, or when a tally is under-sampled) | a finer mesh or smoother windows there; for a streaming path, a lower ``crossing_factor`` or exit checks too; through a thick shield whose windows fall faster than one split follows, a larger ``max_split`` (compare runs: it can cost elsewhere) |
| ``arrive_too_light`` | in these bins particles arrive far below their window and are rouletted | expected behind a steep window; costly when kills far outnumber copies |
| ``unchecked_heavy_crossings`` | particles crossed into these bins far too heavy with no check there (a duct, a void; a warning when a bin saw more such crossings than checks, or when a tally is under-sampled) | entry checks: the default under surface tracking, with ``crossing_factor`` at most ``max_split`` |
| ``tally_unscored`` | a tally scored nothing in a run with windows | check the windows on the way to it against the source weight, and the generation report; compare a short run without windows |
| ``tally_undersampled`` | a tally's scored bins have a variance of the variance above 0.10, or its large-score tail is too slow | find where its large scores came from and where particles arrive heavy (above and below); do not trust those bins until the checks pass |
| ``scores_from_roulette_survivors`` | much of a tally's second moment came from particles that roulette last raised in a few window bins, though they made little of its mean: the tally is a lottery drawn there | a finer window mesh or more energy groups there, if the particles that go on to score differ by where they are or their energy; if only by where they head (a duct mouth), run longer and do not trust the error |
| ``tally_disagrees_with_generation`` | a tally differs from the windows' generation's estimate of it by more than five standard errors in some bins: the model changed since the windows were made, or one of the two missed contributions the other made (a heavy tail) | if the model is unchanged, run longer, find where the large scores came from, and compare windows from another generation; if it changed, generate windows for it |

``arrive_too_heavy``, ``arrive_too_light``, ``unchecked_heavy_crossings`` and
``scores_from_roulette_survivors`` come only from a run with
``weight_window_maps=True``, and a run without maps points at them in its
``suggest``. A ``tally_undersampled`` finding names its
tally in ``tally``, and its ``bins`` index that tally's ``mean``. It is also the
one finding a run without windows gives: there, too few particles reach the
tally at all, and the finding suggests generating windows.

## Judging windows

Windows change only the variance and the cost, never the mean. A run with windows that disagrees with an analog run by more than its statistics is a bug, so report it. Everything else comes down to whether the windows put particles where the tally needs them, at a cost worth paying. Read the diagnostics in this order.

**Before the run.** ``model.check_weight_windows()`` lists windows that cannot work, or will work badly: windows far above or below the source weight, energy bins that miss the source, a ``weight_floor`` above some windows, and bins with no window. It lists steps between neighbouring windows larger than ``max_split`` too, for information: generated windows nearly always have them, and they cost a run little. ``windows.window(position, energy)`` gives the window at any point, and ``windows.to_vtkhdf(...)`` shows the whole map in ParaView next to the geometry. A voxel without a window (a negative lower bound, NaN in the file) leaves particles there analog.

**After generation.** ``windows.generation`` says whether each DeGVR pass converged. If a pass stopped on ``"total_particles"`` or ``"max_runtime"`` with ``bin_relative_error`` above the target, it built the windows from a field that had not converged, and the deep voxels it never reached have no window. Run generation longer before judging the windows.

**After the run.** ``results.weight_window_stats`` says what the windows did:

| Sign | Likely cause | What to change |
|---|---|---|
| Large ``no_window`` share of collisions | the mesh or energy bins miss where particles go, or voxels have no window | the window mesh, or a longer generation |
| ``histories_at_split_budget`` above a few percent (the run warns at 5%) | windows falling faster than the flux, or far below the source weight | regenerate the windows, or use a coarser window mesh |
| ``splits_capped_at_max_split`` a large share of ``split_events`` | neighbouring windows differ by more than ``max_split``, or windows lag where particles stream | a finer window mesh |
| ``weight_floor_roulettes`` above zero | ``weight_floor`` above some windows | lower ``weight_floor`` |
| ``particles`` per history far above analog with no gain at depth | windows splitting where the tally does not need it | windows built for this tally's region |
| ``coverage`` fraction below 1 | the window mesh stops short of the geometry, so particles outside it run analog | a window mesh over the whole geometry |

**What one run cannot see.** Every diagnostic counts what particles did. A
path no particle took in the run, a duct the windows rouletted everything away
from, leaves nothing to count: the maps are empty there, the tally's
statistical checks pass on the contributions that were sampled, and the answer
reads low with a small error. Only another estimate shows it, so windows from
importances carry one: the generation's importance pass runs the model's
tallies under windows of its own, and keeps what they gave
(``generation["importance"]["tally_estimates"]``, for tallies of up to
100,000 bins). A run with those windows compares each tally bin the
generation resolved to 20% with it (when the run is long enough to resolve
the bin too, at the generation's spread of scores per history), and names the tally
(``tally_disagrees_with_generation``) when a bin differs by more than five
standard errors, the two errors combined. Two unbiased estimates of the same
model differ that much by chance in about one tally of 100,000 bins in
twenty. When they do differ, the lower one usually missed contributions the
other made, and neither error can be trusted. The comparison only sees what
the generation sampled: when the answer matters, compare runs with different
windows too (another mesh, another generation, or analog on a smaller
version of the problem). Windows that agree are evidence; one run's clean
diagnostics are not.

**Is it worth it?** ``results.time_to_error(tally, 0.05, bins=...)`` projects
the transport time for the chosen bins (for example the voxels of the region
you care about) to reach a 5% relative error, from the 1/sqrt(N) fall of each
bin's error and this run's transport time per history. In combined results
only the runs that scored the selected tally contribute time and histories.
If any of those runs lacks transport timing, the projection uses their
combined elapsed time instead. Transport time leaves out loading
data and setting up, so a short trial run projects the same time as a long
one, and it is the one number to compare windows, meshes and settings by: the
smaller, the better. Add the generation's ``transport_time`` (above) to
compare the whole cost. It returns ``inf`` while a chosen bin has not scored.
With fewer than two histories there is no variance estimate, so the call
raises ``ValueError`` rather than reporting that the target has been met.
It trusts the error estimates, so check the bins' ``variance_of_variance`` too.

Otherwise, compare the per-bin ``relative_error`` and ``figure_of_merit`` in the region you care about, not the ``aggregate_figure_of_merit``, which the bins near the source dominate. The tally's ``worst_bin`` names the voxel projected to need the most histories, and a per-bin ``variance_of_variance`` above 0.10 marks voxels whose error is itself unreliable. The figure of merit drifts with run length, because each run has a fixed overhead: in a test model it rose about four times from 10,000 to a million histories. So compare runs of similar length, on the same machine.

## Photon sources

<!-- run-online: weight_windows -->

Weight windows are per particle type: set ``particle=`` on both the
generator and the bounds, and the collision handler applies each window only to
matching particles. For a photon source ([``PhotonSource``](sources.md)),
build the window with ``particle="photon"`` and run as above. The photon
transport path splits and roulettes photons at their collisions and the tally
means stay unbiased.

<!-- doctest: skip -->
```python
src = yamc.PhotonSource(energy=2e6)
model = yamc.Model(geometry=geom, source=src, tallies=[flux],
                   transport_secondary_photons=True)
photon_ww = model.generate_weight_windows(
    yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle="photon"))
prod = yamc.Model(geometry=geom, source=src, tallies=[flux],
                  transport_secondary_photons=True, variance_reduction=[photon_ww])
results = prod.simulate_transport(total_particles=200_000)
```

### Secondary and decay photons (coupled)

Photons produced inside the run (secondary photons from neutron collisions with
``transport_secondary_photons=True``, and N1S decay photons with
``use_decay_photons=True``) travel the same photon transport path, so a
``particle="photon"`` window acts on them where they are born and at their
collisions.

To generate a neutron window and a photon window for a coupled
neutron-gamma problem in a single call, pass a list of particle types.
One coupled pair of reduced-density passes tallies both fields and returns one
window per particle, in the requested order; apply them together:

<!-- doctest: skip -->
```python
mesh = yamc.RegularRectangularMesh(lower_left=[-3, -3, 0], upper_right=[3, 3, 40],
                                   shape=[1, 1, 8])
src = yamc.NeutronSource(position=(0, 0, 0.5), energy=14.1e6)
model = yamc.Model(geometry=geom, source=src, tallies=[n_flux, p_flux],
                   transport_secondary_photons=True)

neutron_ww, photon_ww = model.generate_weight_windows(
    yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle=["neutron", "photon"]))

prod = yamc.Model(geometry=geom, source=src, tallies=[n_flux, p_flux],
                  transport_secondary_photons=True,
                  variance_reduction=[neutron_ww, photon_ww])
results = prod.simulate_transport(total_particles=200_000)
```

A single-string ``particle`` still returns one ``WeightWindowBounds`` (unchanged);
a list returns a ``list`` in the same order. See
``examples/python/coupled_np_degvr.py``.

For a photon window, the auto ``density_reduction`` ray-trace uses a photon
energy rather than the driving 14 MeV neutron energy
(photon attenuation at 14 MeV is nothing like at ~1 MeV). For neutron-driven
secondary / decay photons it defaults to ~1 MeV, a typical gamma energy; override
with ``photon_energy=`` on the generator if your spectrum is harder or softer.
This only affects generation efficiency, never bias.

### N1S decay photons

A shutdown-dose (N1S, ``use_decay_photons=True``) run is a coupled run whose
photon field is the decay photons emitted at activation sites, so the same
``particle="photon"`` (or coupled ``["neutron", "photon"]``) generation makes
windows for them. Tally the decay dose as usual with
``parent_nuclides=model.radionuclides()`` (which, like the N1S run itself, needs
``yamc.transmutation_decay_data`` and ``yamc.transmutation_reactions`` set, see
[Transmutation data](nuclear_data.md#transmutation-data)); the pulse-schedule
time correction is applied afterwards unchanged (it is a linear post-scaling and
does not bias the windowed run). See ``examples/python/decay_photon_degvr.py``.

The generation does not know the schedule, though. It aims the decay-photon
windows at the dose of every emitter as the run scores it, before time
correction (the dose at shutdown after an irradiation long enough to bring
every emitter to saturation), and its importance pass follows one decay photon
per collision. On a 40 cm steel slab such windows ran at 25x analog at
shutdown and 39x a year after it, against 35x and 195x for windows made for
the schedule, which weigh each emitter by its time correction, and
``windows.diagnose()`` notes this (``decay_photons_not_time_corrected``).
Given the schedule, ``model.generate_weight_windows(schedule=schedule,
tallies=tallies)`` makes windows for it instead, for
``yamc.simulate_decay_photons``, which gives the time-corrected dose of every
step of the same model directly, whether its bodies move between steps or
not: see [Shutdown dose windows](#shutdown-dose-windows-simulate_decay_photons).

One caveat: reducing material density for the DeGVR passes lowers the activation
rate as well as the attenuation, so the decay-photon source scales with density
and the log-linear-in-density extrapolation is more approximate than for pure
attenuation. The window stays unbiased regardless (windows are unbiased for any
bounds); only its efficiency is affected. Use a modest generation budget (the N1S
activation path runs twice at reduced density).

### Shutdown dose windows (``simulate_decay_photons``)

The windows above are for one model in one geometry. A shutdown dose over a
schedule (``yamc.simulate_decay_photons``, see
[A machine that changes between steps](simulate_decay_photons.md#a-machine-that-changes-between-steps))
moves neutrons in each irradiated layout and copies of their decay photons in
each observed one, and a copy's score counts towards each step's dose times
its radionuclide's time correction factor. Its windows are generated for the
schedule, by ``generate_weight_windows`` given the schedule and the dose's
tallies, and the run takes them from the model:

<!-- doctest: skip -->
```python
machine.variance_reduction = machine.generate_weight_windows(
    schedule=schedule, tallies=[worker], max_runtime=(5, "min"))
dose = yamc.simulate_decay_photons(machine, schedule, tallies=[worker],
                                   max_runtime=(1, "h"))
```

Only that run uses them, by either method: ``simulate_transport`` refuses a
model that carries them, as only the dose run knows the schedule a decay
photon's weight counts for. For one model that never changes,
``simulate_decay_photons`` gives what a single-model run
(``use_decay_photons=True``) and ``schedule.time_correct_tally`` give, with
the same standard error, so it is the run to make windows for.

They differ from a model's windows in three ways.

- **One field per particle and layout.** There is a neutron window for each
  layout a pulse irradiates in, and a photon window for each layout a step
  is observed in. A body taken out or moved changes where photons matter,
  and the windows follow it.
- **A decay photon counts for its dose.** A copy's weight is checked against
  its photon window times its class factor, ``sum_s TCF(s) u_s`` over the
  steps ``s`` it is observed in, ``u_s`` a weight per step (about one over
  the step's dose, relative to the other steps in the same layout,
  ``windows.step_weights``). A photon from a radionuclide that has decayed
  away by the steps observed (Mn56 a day after shutdown) then counts for
  little and is rouletted as it is born, and one from a radionuclide that
  dominates the dose is split, before either flies. The copies of one decay
  photon in different layouts are split and rouletted on the same random
  numbers, so differences between layouts keep their correlation.
- **A decay photon is aimed where it is born.** Before its window acts on
  it, each copy is aimed at the tally regions in sight, as the photons of
  its layout are at a scatter (see
  [Aimed scatters](#aimed-scatters)), its
  weight multiplied to match. On the slabs below (steps at shutdown, a day,
  1e6 s and a year after; three seeds of 90 s on 16 threads) it raised the
  figure of merit 1.5 times at shutdown and 3 times at the later steps on
  steel, and 1.04, 1.2, 1.7 and 1.7 times on copper.

Generation runs, within the budget:

1. Neutron flux windows (DeGVR, without its importance pass) in the first
   irradiated layout, on the mesh ``Model.generate_weight_windows`` picks
   without a ``mesh``: a fifth of the budget at most.
2. A pilot run of the schedule under them, for each step's dose in every
   tally bin: a quarter of what is left.
3. An importance run of the schedule under them. Every score is credited to
   the window bins its track and its ancestors entered with what it adds to
   every step's dose, each over that dose, so every step and tally bin counts
   for the same relative error. Each decay photon is followed as 8 copies
   per layout, sharing its weight, for more photon paths per neutron
   history (fewer histories in the budget, but more of the paths that reach
   a distant tally). Only the first copy counts towards a bin's entries
   below, so a bin is judged by the decay photons that entered it. The
   first quarter of the run is under the flux windows alone, so every decay
   photon is transported to the end; the rest is under windows made from
   that quarter (as in step 4), which roulette most decay photons as they
   are born, as a run's windows do, and the windows come from both parts.
   Where the first quarter resolved no neutron importance, the rest runs
   under the flux windows too.
4. The windows: the inverse importance in every bin entered 20 times by
   tracks of which 10 went on to score. A neutron bin without one keeps its
   flux window; a photon bin entered 20 times without one gets a window from
   the weight that entered it (a flux, matched on a log average to the
   photon windows that rest on an importance), so photons born where few go
   on to score are rouletted rather than transported at full weight; both
   are raised to the lowest resolved window of their group. A photon bin the
   pass barely entered gets no window. One scale for all of them puts the
   source neutrons at their survival weight. A photon bin whose importance
   depends on direction gets a direction lobe, fitted as
   [for ``Model.generate_weight_windows``](#windows-by-direction) from sums
   the importance run keeps by direction, and a run sends the copies of a
   decay photon born there into it more often, their weight adjusted to
   match: a decay photon born by a duct wall heading down the duct is worth
   far more than one heading into the wall. Neutron windows get no lobes.

The arguments:

- ``schedule``, ``tallies``: as given to ``simulate_decay_photons``. The
  windows serve only a schedule whose steps sit in the same layouts, every
  body placed, moved or taken out alike (its rates and durations may change;
  the windows then aim less well, never wrongly). Windows the model already
  carries are not used, as without a schedule. ``generator`` and
  ``relative_error`` are not used either: the mesh and energy groups are
  chosen from the model, and the generation stops on its budget.
- ``total_particles``: histories in place of, or as well as, ``max_runtime``:
  a quarter for the pilot, the rest for the importance run, a quarter of
  that for its first part (the flux windows take what DeGVR needs).
- ``seed``: the flux windows' passes take it, and the pilot and the
  importance run's two parts each a seed derived from it, so no run replays
  another's histories.
- ``threads``: as for a run.
- ``max_runtime``: the whole generation's wall time, seconds or a
  ``(value, unit)`` tuple. Four minutes on 8 threads served the benchmarks
  below; one minute gave 85% (steel) to 94% (copper) of their figure of
  merit. A large model needs more, and
  ``windows.generation["importance"]["resolved_score_share"]`` says whether
  it got it: per window, the share of the score the importance pass credited
  that passed through bins with an importance, so the share of the scoring
  paths along which the window rests on one. Under half, the generation
  warns (``importance_paths_unresolved``, also from ``windows.diagnose()``).
  On the maintenance example (37^3 mesh, 16 threads):

  | generation | photon windows' ``resolved_score_share`` per layout | ``known_share`` | gain over analog, steps 0 to 4 |
  |---|---|---|---|
  | 30 s | 0, 0, 0, 0 | 0 | 0.8 to 11 |
  | 2 min | 0.13, 0.94, 0.23, 0.07 | 0.01 to 0.03 | 8 to 94 |
  | 8 min | 0.83, 0.99, 0.87, 0.79 | 0.016 to 0.018 | 20 to 196 |

  From 2 to 8 minutes the steps whose layouts went from a quarter to four
  fifths (3 and 4: the plug out behind the shield, then taken away) gained three
  to four times more, while the share of bins with an importance
  (``known_share``) hardly moved: most of the mesh is rarely entered and
  never resolves, however well the windows serve the dose.

What comes back:

<!-- doctest: skip -->
```python
windows.generation            # how they were made: mesh_shape, the flux pass,
                              # pilot, importance and importance_rest
                              # histories, times and particles per history,
                              # the share of each window resting on an
                              # importance
windows.diagnose()            # windows resting on an importance along under
                              # half of the dose's paths
windows.step_weights          # u_s per step
windows.window("photon", 3)   # the photon WeightWindowBounds in step 3's layout
windows.window("neutron", 0)  # None in a layout no pulse irradiates
windows.to_arrow("sdr_windows.arrow")
windows = yamc.DecayPhotonWeightWindows.from_arrow("sdr_windows.arrow")
machine.variance_reduction = windows
```

The dose run refuses windows made for another schedule (other steps, or a
body placed, moved or taken out otherwise in a step), and the model refuses
them beside windows for one geometry (``WeightWindowBounds``). With
``method="r2s"`` the neutron transport runs under the neutron window of the
irradiated layout and each step's photon transport under the photon window of
the step's layout, scaled to that step's decay photons, which start at unit
weight (see
[Rigorous two-step](simulate_decay_photons.md#rigorous-two-step-r2s)). Each tally's result says what the
windows did in the run and which steps a few histories carry, with what to
change (``dose["worker"].diagnose()``; see
[Is the result to be trusted?](simulate_decay_photons.md#is-the-result-to-be-trusted)).

On the slabs of #124 (a 14.1 MeV point source 20 cm in front of 40 cm of 316
steel or 30 cm of copper, a year at 1e14 n/s, the dose in a 20 cm cube 10 cm
behind at shutdown and a day later), windows from a four-minute generation on
8 threads (about 1750 CPU s) gave, over three generations and four seeds of
90 s each (figures of merit per CPU second, pooled over the seeds):

| | steel, shutdown | steel, 1 day | copper, shutdown | copper, 1 day |
|---|---|---|---|---|
| analog | 0.73 | 0.055 | 1.5 | 2.7 |
| ``Model.generate_weight_windows`` on the model as built | 0.0028 | 0.0015 | 281 | 174 |
| shutdown dose windows | 20 | 4.4 to 4.8 | 190 to 195 | 164 to 168 |

The single-model windows (decay photons on, the tally binned by emitter,
applied to the same schedule) aim at the untimed decay-photon dose: on copper
they do best, on steel they split 1250 particles a history and lose to analog
by two orders of magnitude. The shutdown dose windows gain 28 and 80 times on
steel and 130 and 62 times on copper, with every generation within 10% of the
others. Without the photon fallback windows (photon bins without a resolved
importance left without a window) they gained 11 and 30 times on steel and 18
and 9 times on copper.

On the two examples whose bodies move, with the same four-minute generation
and four seeds of 90 s (one generation each; gains over analog per step):

- The changing machine of ``examples/python/shutdown_dose_changing_machine.py``
  (11 steps, the dose in a hot-cell voxel the port plug is carried to):
  1.8 to 12 times, 12 in the six days with the plug in the hot cell; the
  single-model windows gained 0.33 to 4.2 times, and more in two steps (the
  DT pulse, and 30 days after the plug is taken away).
- [The maintenance example](examples/maintenance_dose.md) (5 steps, the dose
  at a worker the plug is set down beside): 17 to 34 times in the first four
  steps (8 seeds), where the single-model windows gained 0.01 to 1.5 times.
  The last step, 30 days after the plug is taken away and 400 times below
  the dose beside it, is the weak one: one seed in 8 scored a photon worth
  14 times the step's mean, so pooled over the 8 seeds the windows did worse
  than analog there (the other 7 gave 2.4 times). The generation resolved an
  importance in 1.5% of the window bins, so most of the windows were
  fallbacks; give such a model a longer generation and check the dose's
  relative error and its variance of the variance step by step.

What each part is worth, on the same cases (one generation each, gains over
analog; the shutdown dose windows' own row first):

| | steel, shutdown | steel, 1 day | copper, shutdown | copper, 1 day | machine, plug in the hot cell | maintenance, steps 0 to 3 |
|---|---|---|---|---|---|---|
| shutdown dose windows | 28 | 79 to 88 | 127 to 130 | 61 to 63 | 12 | 17 to 34 |
| no check where a decay photon is born | 17 | 40 | 51 | 25 | | |
| no class factor (``f_k = 1``) | 38 | 72 | 148 | 53 | 1.3 | 8 to 14 |
| one copy per decay photon in the importance run | 30 | 111 | 134 | 71 | 12 | 7 to 27 |
| a one-minute generation | 11 | 22 | 115 | 53 | | |

The class factor moves effort from the doses that are cheap to the ones that
are not (on the machine from the pulse to the cooling days, where it gains
ten times); checking each photon where it is born is worth 1.6 to 2.5
times; the 8 copies pay where photons rarely reach the tally (maintenance)
and cost 15 to 30% a day after shutdown on the slabs, where they often do.

These figures were measured before two changes: the pilot and the importance
run now sample histories of their own, and a photon bin's entries count decay
photons rather than their copies (fewer photon windows rest on an
importance). Rerun on the slabs after them (one generation, two seeds each),
the windows gained 22 and 76 times on steel and 117 and 55 times on copper,
against 26 to 28, 73 to 96, 125 to 134 and 56 to 63 times for the three
earlier generations on the same seeds.

The importance run in two parts (step 3) came later. Run whole under the
flux windows, it transported every decay photon and its copies to the end:
5,900 to 18,700 particles a history on the slabs and the maintenance
example, against 72 to 254 in its second part now, which ran 43 to 199 times
the histories a second of the first, and the whole run 30 to 146 times the
histories of the whole run before in the same time. Figures of merit against
the run whole under the flux windows, on the same slabs (shutdown and a day
later; three generations each on 8 threads, four seeds of 90 s each) and
the maintenance example (steps 0 to 4; three four-minute generations, 12
seeds each), every mean within 0.7% and 1.7 standard errors of the
other's:

| | generation | figure of merit, two parts over one |
|---|---|---|
| copper | 1 min | 0.97, 1.00 |
| copper | 4 min | 1.04, 1.06 |
| steel | 1 min | 1.26, 1.30 |
| steel | 4 min | 1.13, 1.12 |
| maintenance | 4 min | 4.2, 2.6, 0.92, 1.5, 1.3 |

On steel the windows of a one-minute generation now do nearly as well as
those of a four-minute one did (79 and 30 against 82 and 31, per CPU
second); on copper the generation's length hardly matters either way.

The photon windows' direction lobes (step 4) came later still. On the steel
slab with a 5 cm radius duct through it, straight along the source's axis or
a dogleg whose second half is 25 cm off it, the dose cube behind the duct's
exit (three four-minute generations on 8 threads each, four seeds of 90 s;
figures of merit per CPU second, shutdown and a day later):

| | straight duct | dogleg duct |
|---|---|---|
| analog | 6.3, 1.0 | 2.6, 0.38 |
| no lobes | 149, 68 | 140, 67 |
| photon lobes | 183, 94 | 179, 82 |

Every generation gained over its no-lobe counterpart. Against the same
windows run without their lobes (the straight duct, 12 seeds a generation),
the lobes gained 1.18 to 1.25 times at shutdown and 1.35 to 1.41 times a day
later; over 48 runs with lobes and 48 without, the means differed by 0.03%
and 0.10% (0.4 and 1.1 standard errors). On the maintenance example (five
generations, four seeds each) the lobes gave 1.06, 1.05, 1.12, 0.94 and
1.00 times the figure of merit without them at steps 0 to 4, every mean
within 1.1 standard errors; its photon windows have lobes in 17 to 660 of
253,265 bins a layout.

The importance run keeps sums by direction for the photon bins only.
Neutron lobes as well gave 0.96 to 1.00 times the figure of merit of the
photon lobes alone on the ducted slabs, and the sums cost memory: on the
maintenance example on 16 threads the pass took 3.7 GB with the photon
bins' sums, 4.2 GB with every bin's and 2.3 GB without any.

With ``method="r2s"`` the same windows serve both transports. On the steel
slab above (two years at 1e14 n/s, the dose at shutdown and 1 d, 1e6 s, 1 a
and 10 a after; the steel activated on a 6 x 6 x 20 mesh), two four-minute
generations on 16 threads and eight seeds of 200 s on 16 threads each gave
these figures of merit per CPU second, taken from the spread of the dose
over the seeds (the runs predate ``standard_deviation`` carrying the neutron
transport's noise, which dominates here):

| | shutdown | 1 d | 1e6 s | 1 a | 10 a |
|---|---|---|---|---|---|
| analog | 0.29 | 0.082 | 0.081 | 0.026 | 0.021 |
| shutdown dose windows | 0.33 | 0.45 | 0.53 | 0.18 | 0.10 |
| photon window only | 0.41 | 0.088 | 0.077 | 0.033 | 0.022 |

With eight seeds each figure is good to about a factor of two, but the
windows gained 4.7 to 7 times at every step after shutdown, and the means
agreed with analog's within 1.7% (under one standard error). Most of that is
the neutron window's: the photon window alone cut the reported error about
fourfold and left the spread over seeds where analog's was. At shutdown
neither gained. Scaling each step's photon window by the geometric mean of
its source's importance in place of the arithmetic one (as CADIS takes it)
gave the same spread and nearly twice the reported error, so the
arithmetic mean stays.

## On the GPU

``compute='gpu'`` plays neutron and photon windows where the CPU does (at
collisions, on entering a voxel, and between faces where blended windows fall
steeply), with the same blended bounds (``interpolated``) and direction lobes:
below the weight floor or at or below the window a particle plays roulette,
and above it it splits into copies of the same state, each on its own
random-number stream. Neutron copies beyond the kernel's four in-thread slots
go to the device bank and finish in later launches, still counted in their own
history's variance. The bank holds 16 copies per source neutron; a copy with
no room left stays with its parent, which keeps its weight, as the CPU leaves
a particle whole once its split budget is spent. No weight is lost either
way, so the tallies stay unbiased, though the windows can then gain less than
on the CPU. The split budget counts each thread's copies rather than each
history's, and a bank that is still not empty after 10,000 launches of copies
stops the run with an error. A photon's copies all fly in its own thread, up
to 16 splits deep; a split nested deeper than that is not made, and the photon
goes on whole.

What the kernel does not play is refused before the run, naming the setting
to change: windows checked on leaving a voxel, or not at collisions (set
``windows.checks = ["collision", "entry"]``), and ``weight_window_maps=True``.
Neutron windows run on the neutron-only path, so they are refused beside
secondary or decay photons, a photon source, and the device fission bank
(``gpu_fission_bank=False`` runs fissile models without it). Photon windows run
with a photon source and with secondary photons. Scatters go unaimed on the GPU whatever ``scatter_aim`` says, as under
delta tracking. A shutdown dose's windows run on the CPU only, and so does
generating windows.

<!-- doctest: skip -->
```python
windows = model.generate_weight_windows(max_runtime=(5, "min"))
model.variance_reduction = [windows]
result = model.simulate_transport(total_particles=10_000_000, compute="gpu")
```

## Notes

- With or without windows the tally means agree within statistics;
  only the variance (and the run cost) differ. Judge the benefit by coverage and
  the per-bin relative error or ``figure_of_merit`` in the deep region. The
  ``aggregate_figure_of_merit`` measures the tally total, which the bins near
  the source dominate.
- Windows help most under exponential attenuation (thick shields, many decades
  of flux drop), where analog cannot reach at all. For pure void streaming (an air duct),
  analog already fills the domain and the gain is smaller.
- A weight-window history can be expensive (it can process thousands of split
  copies), so a timed run stops on ``max_runtime`` at the end of a chunk and may
  overrun the budget by up to one chunk; read the run's measured ``elapsed``.
- Generating windows is CPU only: ``generate_weight_windows`` takes a
  ``compute`` argument that accepts only ``'cpu'`` (the default). Applying
  them runs on the GPU in part (see [On the GPU](#on-the-gpu)).
