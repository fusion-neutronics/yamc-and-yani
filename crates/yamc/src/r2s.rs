//! Rigorous two-step (R2S) shutdown dose rate, on cells or cell-under-mesh.
//!
//! N1S ([`crate::shutdown_dose`]) carries each decay photon from the neutron
//! reaction that made its emitter, so it only sees emitters made in one
//! reaction from the irradiated composition: an activation product that is
//! itself activated (Co59 -> Co60 -> Co61, or the W and Re chains) and burnup
//! of the parents are missed. R2S solves the inventory of activated regions
//! instead:
//!
//! 1. **Activation.** The neutrons are transported in the irradiation model
//!    and every region's inventory is solved through the whole schedule.
//!    - Cells: every material-filled cell is a region, with its material and
//!      its volume (the user's, or estimated by sampling its box).
//!    - Cell-under-mesh: every (element, material-filled cell) overlap is a
//!      region with the cell's material and the overlap's volume. On a
//!      rectangular or cylindrical mesh the volume is estimated by jittered
//!      sampling of the element (uniform in volume); a tet lies in one cell,
//!      so it is one region, its volume exact.
//!
//!    A first transport tallies each region's spectrum on [`GROUPS`], which
//!    decides which products it carries; a second scores its rates,
//!    `sigma(E) * TL` of the flights inside it at the energies they flew at,
//!    a flight going to the region of its cell, or on a mesh being split
//!    between the elements it crosses (`yani_transmute::RegionSplit`). So
//!    there is no group structure in the rates: a group flux collapsed
//!    afterwards has no flux dip across a resonance, and over-produced
//!    capture products by up to 90%. Each region is solved as
//!    `Model::transmute`'s independent method solves a material.
//! 2. **Decay photons.** At the end of every step, each region emits the decay
//!    photons of its inventory then (lines and continua, photons/s), uniformly
//!    over its volume, in the step's configuration. A photon transport per
//!    step scores the tallies, binned by the emitting radionuclide.
//!
//! The source is uniform within a region, so cells with a steep flux gradient
//! should be split, or a mesh used. A region is sampled where it was
//! activated and carried to where it is in the step's configuration by
//! `decay_site`, as N1S emitters are: a cell of a moved body moves with it,
//! a cell of a body taken out emits nothing, and a host cell's activation
//! that a body now covers is displaced to a free point of the host. The pulses must all
//! irradiate one configuration with one source. Voxels no neutron reaches are
//! not activated.
//!
//! Standard deviations carry the neutron transport's noise as well as the
//! photon transport's: each region is also solved from each of
//! `NEUTRON_GROUPS` groups of the rates transport's chunks, and each decay
//! photon carries its emission in every group over the nominal one, as it
//! does a data replica's below.
//!
//! With nuclear-data uncertainty, the activation is solved per replica as
//! `Model::transmute` solves it, each region from the replica rates the
//! transport tallied in it, and each decay photon is born
//! carrying, per replica, its (region, emitter)'s emission rate in that
//! replica over the nominal one (its atoms, and its decay constant where the
//! half-life was drawn): a likelihood ratio, so one photon transport per step
//! scores every replica, and the replicas' spread is the dose's data
//! uncertainty, correlated across regions and emitters as the inventories
//! are. The decay photon spectra are held at nominal.

mod activation;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use activation::{activate, Activated, Regions};

use rand::RngExt;
use rayon::prelude::*;

use yamc_nuclide::config::ChainUse;
use yamc_nuclide::nuclide_registry::NuclideId;
use yamc_particle::particle::{Particle, ParticleType};
use yamc_physics::photon::decay_photon_production::{decay_photon_spectra, DecayPhotonSpectrum};
use yamc_source::distribution::mesh::Element;
use yamc_tallies::filter::Filter;
use yamc_tallies::score::{FluxScore, Score};
use yamc_tallies::welford::WelfordTallyStats;
use yamc_tallies::{CylindricalMesh, EnergyFilter, MeshFilter, RegularRectangularMesh, Tally};

use crate::geo::BoundingBox;
use crate::geometry::backend::GeometryKind;
use crate::geometry::body::Motion;
use crate::model::{Model, TransportSettings};
use crate::shutdown_dose::{
    binned, check_inputs, configure, decay_site, dose_data_uncertainty, step_times, Budget,
    DoseDataUncertainty, DoseRun, DoseTally, Emitter, Layout, ShutdownDose, StagedRun, Step,
};
use crate::shutdown_dose_windows::DoseWindows;
use crate::track::NoOpTracker;
use crate::util::fast_rng::FastRng;
use crate::variance_reduction::{VarianceReduction, WeightWindowBounds};
use yamc_source::source::ParticleSource;
use yani_transmute::uncertainty::{DataUncertainty, Source};

/// atoms per (atom/b-cm x cm^3).
const BARN_PER_CM_SQ: f64 = 1.0e24;
/// Points sampled per cell for a volume the user did not give: enough for a
/// fraction of a percent on a cell that fills half its box, and the volume
/// only enters the inventory through reactions on activation products.
const VOLUME_SAMPLES: u64 = 100_000;
/// Jittered points per element axis for the cell-under-mesh volumes: 512 per
/// element resolve a cell to about 0.2% of it, and a part the points miss is
/// that small.
const VOXEL_SAMPLES_PER_AXIS: usize = 8;
/// The neutron groups a region's spectrum is tallied on, to screen the
/// products it carries: enough to say which are worth a cross section, at a
/// quarter of the per-thread tally memory of 709 on a large mesh. The rates
/// themselves are scored continuous-energy.
pub const GROUPS: &str = "VITAMIN-J-175";
/// Mesh regions solved at once, each folding its branching into its own copy
/// of the chain at a pulse: a bound on that memory, while keeping every thread
/// busy.
const TRANSMUTE_BATCH: usize = 256;
/// Rejected positions before a region is declared too thin to sample in.
const MAX_REJECTIONS: usize = 1_000_000;
/// Decay photons drawn per step to scale shutdown dose windows' photon
/// window for the step's photons (see [`CellDecaySource::scaled`]).
const SCALE_BIRTHS: usize = 4096;
/// Photons drawn from each (region, emitter) to find its importance (see
/// [`CellDecaySource::aim_births`]).
const ENTRY_BIRTHS: usize = 16;
/// Share of the mean importance added to every (region, emitter)'s when its
/// photons are drawn by importance (see [`CellDecaySource::aim_births`]).
const BIRTH_DEFENSIVE: f64 = 0.1;
/// Groups the activation transport's chunks are split into to measure its
/// noise in the dose. Each group's rates are an estimate from histories of
/// its own, every region's solved from them gives the activation that group
/// alone would have made, and each decay photon carries its emission in each
/// group over the nominal one, so one photon transport scores every group's
/// dose. Their spread over the groups, divided by the groups, is the dose's
/// variance from the activation transport, the correlation between regions
/// scored by the same histories included. Ten resolve it to about a quarter.
const NEUTRON_GROUPS: usize = 10;
/// The most memory the photon transports' per-group sums may take, over every
/// tally bin and thread, before the groups are left out.
const NEUTRON_GROUP_BYTES: f64 = 2.0 * 1024.0 * 1024.0 * 1024.0;

/// A radionuclide's decay photons: one spectrum per continuum and one for its
/// lines, picked by their share of its emission rate per atom.
pub(crate) struct DecaySpectrum {
    name: String,
    per_atom: f64,
    spectra: Vec<DecayPhotonSpectrum>,
    cumulative: Vec<f64>,
}

impl DecaySpectrum {
    fn new(name: &str, nuclide: &yani::ChainNuclide) -> Result<Option<Self>, String> {
        let (rates, spectra): (Vec<f64>, Vec<_>) = decay_photon_spectra(name, nuclide)?
            .into_iter()
            .filter(|(r, _)| *r > 0.0)
            .unzip();
        let cumulative: Vec<f64> = rates
            .iter()
            .scan(0.0, |s, r| {
                *s += r;
                Some(*s)
            })
            .collect();
        Ok(cumulative.last().copied().map(|per_atom| Self {
            name: name.to_string(),
            per_atom,
            spectra,
            cumulative,
        }))
    }

    fn sample<R: rand::Rng>(&self, rng: &mut R) -> f64 {
        let t = rng.random::<f64>() * self.per_atom;
        let i = self.cumulative.partition_point(|&c| c <= t);
        self.spectra[i.min(self.spectra.len() - 1)].sample(rng)
    }
}

/// The box a cell is sampled in, in configuration 0 (where R2S activates):
/// its bounds within the geometry's.
fn cell_box(geometry: &GeometryKind, cell: usize) -> Result<BoundingBox, String> {
    let world = geometry.bounding_box();
    let b = match geometry {
        GeometryKind::Csg(g) => g
            .cell_bounds_in(cell, 0)
            .ok_or_else(|| {
                format!(
                    "cell {} is not in the irradiated configuration",
                    describe(geometry, cell)
                )
            })?
            .intersection(&world),
        #[cfg(feature = "mesh")]
        GeometryKind::Mesh(_) => world,
    };
    if !b.is_finite() || b.volume() <= 0.0 {
        return Err(format!(
            "cell {} has no finite bounding box to sample decay photons in",
            describe(geometry, cell)
        ));
    }
    Ok(b)
}

fn describe(geometry: &GeometryKind, cell: usize) -> String {
    let c = &geometry.cells()[cell];
    match (&c.name, c.cell_id) {
        (Some(n), _) => format!("'{n}'"),
        (None, Some(id)) => format!("id {id}"),
        (None, None) => format!("index {cell}"),
    }
}

/// `b` as an element to sample in.
fn as_box(b: &BoundingBox) -> Element {
    Element::Box {
        lower: b.lower_left,
        width: b.width(),
    }
}

/// A uniform point of `cell` within `within`, in configuration 0, or `None`
/// after [`MAX_REJECTIONS`] misses.
fn point_in<R: rand::Rng>(
    geometry: &GeometryKind,
    cell: usize,
    within: &Element,
    rng: &mut R,
) -> Option<[f64; 3]> {
    (0..MAX_REJECTIONS)
        .map(|_| within.sample(rng))
        .find(|p| geometry.find_cell_index((p[0], p[1], p[2])) == Some(cell))
}

/// Where a region's photons are born: uniformly over the points of `cell`
/// within `within`, where the region was activated (configuration 0), then
/// carried to the observed configuration by `decay_site`.
struct Site {
    cell: usize,
    within: Element,
}

/// Decay photons emitted uniformly over regions, each (region, emitter) in
/// proportion to its rate. Every photon starts at unit weight, as a model's
/// source particles do, so the weight windows of a photon source fit them,
/// and the step's tallies are multiplied by the total rate
/// ([`CellDecaySource::rate`]) to come out per second.
pub(crate) struct CellDecaySource<'a> {
    geometry: &'a GeometryKind,
    /// The configuration observed.
    to: usize,
    emitters: &'a [DecaySpectrum],
    sites: Vec<Site>,
    /// (index into `sites`, emitter index, cumulative rate).
    entries: Vec<(u32, u16, f64)>,
    /// Per entry, each replica's rate over the nominal one, when the
    /// activation was solved per replica.
    ratios: Vec<Box<[f64]>>,
    /// Replicas each photon carries, when it carries any.
    replicas: Option<usize>,
    parents: Vec<String>,
    /// How the photons are drawn under a photon window: per entry, the
    /// cumulative chance of drawing it and the weight its photons then start
    /// at (see [`aim_births`](Self::aim_births)). Empty when each is drawn by
    /// its rate, at unit weight.
    births: Vec<(f64, f64)>,
}

impl<'a> CellDecaySource<'a> {
    fn total(&self) -> f64 {
        self.entries.last().map_or(0.0, |e| e.2)
    }

    /// The photons emitted per second, what a unit-weight photon stands for.
    pub(crate) fn rate(&self) -> f64 {
        self.total()
    }

    /// The emitters, in the order `sample`'s `ids` follow.
    pub(crate) fn parents(&self) -> &[String] {
        &self.parents
    }

    /// Replicas each photon carries, when it carries any.
    pub(crate) fn replicas(&self) -> Option<usize> {
        self.replicas
    }

    /// The fold of the tallies onto one row: a photon's class is its emitter.
    pub(crate) fn classes(&self) -> Arc<Vec<Vec<(u32, f64)>>> {
        Arc::new(vec![vec![(0, 1.0)]; self.parents.len()])
    }

    /// The run's result from its folded statistics and `folds`.
    pub(crate) fn finish(
        &self,
        per_tally: Vec<yamc_tallies::welford::WelfordTallyStats>,
        folds: &[Arc<yamc_tallies::welford::ClassFold>],
    ) -> DoseRun {
        DoseRun {
            parents: self.parents.clone(),
            coeffs: self.classes(),
            n_parents: self.parents.len().max(1),
            per_tally,
            class_sums: folds.iter().map(|f| f.take_sums()).collect(),
            data_uncertainty: None,
        }
    }

    /// One decay photon; `ids` maps `parents` to the run's nuclide ids.
    pub(crate) fn sample<R: rand::Rng>(&self, rng: &mut R, ids: &[NuclideId]) -> Particle {
        let (mut p, i, em) = self.draw(rng);
        p.parent_nuclide = Some(ids[em as usize]);
        p.decay_class = u32::from(em);
        p.replica = self.ratios.get(i).cloned();
        p
    }

    /// `window`, made for photons of any weight in units of its own, scaled
    /// for these photons, each born at unit weight. As with CADIS, the
    /// scale puts a photon born where the importance (one over the window)
    /// is its mean over the source at its survival weight: the factor is
    /// the mean of `1 / (survival_factor * lower)` over [`SCALE_BIRTHS`]
    /// photons drawn on a stream from `seed`, those born outside every
    /// window not counted. `None` when none was born in a window.
    fn scaled(&self, window: &WeightWindowBounds, seed: u64) -> Option<WeightWindowBounds> {
        let mut rng = FastRng::new(seed);
        let (mut sum, mut n) = (0.0, 0usize);
        for _ in 0..SCALE_BIRTHS {
            let (p, _, _) = self.draw(&mut rng);
            if let Some((lower, _)) = window
                .locate(p.position, p.energy)
                .and_then(|b| window.bounds_near(b, p.position))
                .filter(|(l, _)| *l > 0.0)
            {
                sum += 1.0 / (window.survival_factor * lower);
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        let factor = sum / n as f64;
        if !(factor.is_finite() && factor > 0.0) {
            return None;
        }
        let mut out = window.clone();
        out.scale(factor);
        Some(out)
    }

    /// `window` [`scaled`](Self::scaled) for these photons, which are drawn
    /// from now on by where they matter under it (see
    /// [`aim_births`](Self::aim_births)).
    fn aim_at(&mut self, window: &WeightWindowBounds, seed: u64) -> Option<WeightWindowBounds> {
        let scaled = self.scaled(window, seed)?;
        self.aim_births(&scaled, seed);
        Some(scaled)
    }

    /// Draws the photons from now on by where they matter: each (region,
    /// emitter) in proportion to its rate times its photons' mean importance
    /// (one over `window`), found from [`ENTRY_BIRTHS`] of them, each photon
    /// starting at the weight that leaves every expectation as it was.
    ///
    /// Drawn by rate alone, most photons behind a shield start in its front
    /// face, where the activity is, and are rouletted as they are born, while
    /// the few born near its back carry the dose. [`BIRTH_DEFENSIVE`] of the
    /// mean importance is added to each, so an entry whose importance was
    /// missed is still drawn, at a weight of at most `(1 + BIRTH_DEFENSIVE) /
    /// BIRTH_DEFENSIVE`. An entry seen outside every window counts as an
    /// average one.
    fn aim_births(&mut self, window: &WeightWindowBounds, seed: u64) {
        use rayon::prelude::*;
        let this = &*self;
        // A region's emitters are entries in a row, and share its points.
        let regions: Vec<&[(u32, u16, f64)]> = this.entries.chunk_by(|a, b| a.0 == b.0).collect();
        let importance: Vec<Option<f64>> = regions
            .into_par_iter()
            .enumerate()
            .flat_map_iter(|(r, entries)| {
                let mut rng = FastRng::new(yamc_rng::expand_seed(yamc_rng::history_seed(
                    seed, r as u64,
                )));
                let (site, em, _) = entries[0];
                let points: Vec<[f64; 3]> = (0..ENTRY_BIRTHS)
                    .map(|_| this.born_at(site, em, &mut rng).0)
                    .collect();
                let mean = |em: u16| {
                    let seen: Vec<f64> = points
                        .iter()
                        .filter_map(|&p| {
                            let energy = this.emitters[em as usize].sample(&mut rng);
                            let (lower, _) = window
                                .locate(p, energy)
                                .and_then(|b| window.bounds_near(b, p))?;
                            (lower > 0.0).then_some(1.0 / lower)
                        })
                        .collect();
                    (!seen.is_empty()).then(|| seen.iter().sum::<f64>() / seen.len() as f64)
                };
                entries.iter().map(|e| e.1).map(mean).collect::<Vec<_>>()
            })
            .collect();
        let rate = |i: usize| self.entries[i].2 - if i > 0 { self.entries[i - 1].2 } else { 0.0 };
        let (mut sum, mut known) = (0.0, 0.0);
        for (i, imp) in importance.iter().enumerate() {
            if let Some(x) = imp {
                sum += rate(i) * x;
                known += rate(i);
            }
        }
        let mean = sum / known;
        if !(mean.is_finite() && mean > 0.0) {
            return;
        }
        let total = self.total();
        let share: Vec<f64> = importance
            .iter()
            .map(|x| (x.unwrap_or(mean) / mean + BIRTH_DEFENSIVE) / (1.0 + BIRTH_DEFENSIVE))
            .collect();
        // The entries of unknown importance at the mean leave these shares'
        // rate-weighted mean at one, but for rounding.
        let norm: f64 = share
            .iter()
            .enumerate()
            .map(|(i, x)| rate(i) * x)
            .sum::<f64>()
            / total;
        let mut cumulative = 0.0;
        self.births = share
            .iter()
            .enumerate()
            .map(|(i, x)| {
                cumulative += rate(i) * x;
                (cumulative, norm / x)
            })
            .collect();
    }

    /// One decay photon without its emitter's labels, with the index of
    /// its (region, emitter) entry and the emitter.
    fn draw<R: rand::Rng>(&self, rng: &mut R) -> (Particle, usize, u16) {
        let u = rng.random::<f64>();
        let (i, weight) = match self.births.last() {
            Some(&(total, _)) => {
                let i = self.births.partition_point(|b| b.0 <= u * total);
                let i = i.min(self.births.len() - 1);
                (i, self.births[i].1)
            }
            None => {
                let i = self.entries.partition_point(|e| e.2 <= u * self.total());
                (i.min(self.entries.len() - 1), 1.0)
            }
        };
        let mut p = self.born_in(i, rng);
        p.weight = weight;
        (p, i, self.entries[i].1)
    }

    /// One decay photon of entry `i`, at unit weight.
    fn born_in<R: rand::Rng>(&self, i: usize, rng: &mut R) -> Particle {
        let (site, em, _) = self.entries[i];
        let energy = self.emitters[em as usize].sample(rng);
        let (position, direction) = self.born_at(site, em, rng);
        let mut p = Particle::new(position, direction, energy);
        p.configuration = self.to as u16;
        p.particle_type = ParticleType::Photon;
        p.weight = 1.0;
        p
    }

    /// Where a photon of emitter `em` in region `site` is born, and heading
    /// where, in the observed configuration.
    fn born_at<R: rand::Rng>(&self, site: u32, em: u16, rng: &mut R) -> ([f64; 3], [f64; 3]) {
        let site = &self.sites[site as usize];
        let point = point_in(self.geometry, site.cell, &site.within, rng).unwrap_or_else(|| {
            panic!(
                "no point of cell {} found in {MAX_REJECTIONS} draws in its region",
                describe(self.geometry, site.cell)
            )
        });
        let mu = 2.0 * rng.random::<f64>() - 1.0;
        let phi = std::f64::consts::TAU * rng.random::<f64>();
        let st = (1.0 - mu * mu).max(0.0).sqrt();
        let emitter = Emitter {
            cell: site.cell,
            position: point,
            direction: [st * phi.cos(), st * phi.sin(), mu],
            configuration: 0,
            stage: 0,
            parent: em as usize,
        };
        decay_site(self.geometry, &emitter, self.to, rng).unwrap_or_else(|| {
            panic!(
                "cell {} has no site in the observed configuration: its body is taken \
                     out, or its host is too full of bodies to take the activity they displace",
                describe(self.geometry, site.cell)
            )
        })
    }
}

/// The mesh cell-under-mesh R2S activates on, its elements numbered as a
/// tally on it numbers its bins.
#[derive(Clone)]
pub enum R2sMesh {
    Rectangular(RegularRectangularMesh),
    Cylindrical(CylindricalMesh),
    /// Every tetrahedron of a tet mesh, each inside a single cell: the
    /// model's own `MeshGeometry`, or one conforming to its cells.
    #[cfg(feature = "mesh")]
    Tetrahedral(Arc<yamt::MeshGeometry>),
}

impl R2sMesh {
    fn len(&self) -> usize {
        match self {
            Self::Rectangular(m) => m.num_voxels(),
            Self::Cylindrical(m) => m.num_bins(),
            #[cfg(feature = "mesh")]
            Self::Tetrahedral(m) => m.topology.tetrahedra.len(),
        }
    }

    /// Element `e`.
    fn element(&self, e: usize) -> Element {
        match self {
            Self::Rectangular(m) => {
                let ([nx, ny, _], ll, w) = (m.shape(), m.lower_left(), m.width());
                let i = [e % nx, (e / nx) % ny, e / (nx * ny)];
                Element::Box {
                    lower: std::array::from_fn(|k| ll[k] + w[k] * i[k] as f64),
                    width: w,
                }
            }
            Self::Cylindrical(m) => {
                let [nr, np, _] = m.shape();
                let [ir, ip, iz] = [e % nr, (e / nr) % np, e / (nr * np)];
                let (r, p, z) = (m.r_grid(), m.phi_grid(), m.z_grid());
                Element::Cylindrical {
                    origin: m.origin(),
                    r: [r[ir], r[ir + 1]],
                    phi: [p[ip], p[ip + 1]],
                    z: [z[iz], z[iz + 1]],
                }
            }
            #[cfg(feature = "mesh")]
            Self::Tetrahedral(m) => {
                let t = &m.topology;
                Element::Tetrahedron(t.tetrahedra[e].map(|v| t.vertices[v as usize]))
            }
        }
    }

    /// The spatial filter whose bins are the elements: for a tet mesh, every
    /// tet-meshed volume in one set of bins, so the spectra cost one tally.
    fn filter(&self) -> Result<Filter, String> {
        Ok(match self {
            Self::Rectangular(m) => Filter::Mesh(MeshFilter::new(m.clone())),
            Self::Cylindrical(m) => Filter::Mesh(MeshFilter::new_cylindrical(m.clone())),
            #[cfg(feature = "mesh")]
            Self::Tetrahedral(m) => {
                let volumes: Vec<u32> = (0..m.topology.num_volumes)
                    .filter(|&v| !m.topology.volume_tet_ranges[v as usize].is_empty())
                    .collect();
                if volumes.is_empty() {
                    return Err("the mesh has no tetrahedra to activate".into());
                }
                Filter::UnstructuredMesh(yamc_tallies::UnstructuredMeshFilter::over_volumes(
                    Arc::clone(m),
                    volumes,
                ))
            }
        })
    }
}

/// Simulate the shutdown dose rate over `steps` by R2S, on the cells of the
/// irradiated configuration or, with `mesh`, on the parts of its cells in
/// each mesh element.
///
/// Inputs and result are those of
/// [`crate::shutdown_dose::simulate_decay_photons`]; `total_particles` in
/// `settings` applies to the neutron transport and to each step's photon
/// transport, and `max_runtime` to the whole calculation, each transport
/// stopping on its share of the time left. See the module docs for the method.
///
/// With `threads` set, the volume sampling, screening and inventory solves run
/// in a pool of that many workers, as the transports do, not on every core.
#[allow(clippy::too_many_arguments)]
pub fn simulate_r2s(
    model: &Model,
    configurations: &[Layout],
    sources: &[Vec<ParticleSource>],
    steps: &[Step],
    tallies: &[Arc<Tally>],
    settings: &TransportSettings,
    mesh: Option<&R2sMesh>,
    data: Option<&DataUncertainty>,
) -> Result<ShutdownDose, String> {
    let run = || {
        r2s(
            model,
            configurations,
            sources,
            steps,
            tallies,
            settings,
            mesh,
            data,
        )
    };
    match settings.threads {
        Some(n) => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .map_err(|e| format!("Failed to build a pool of {n} threads for R2S: {e}"))?
            .install(run),
        None => run(),
    }
}

#[allow(clippy::too_many_arguments)]
fn r2s(
    model: &Model,
    configurations: &[Layout],
    sources: &[Vec<ParticleSource>],
    steps: &[Step],
    tallies: &[Arc<Tally>],
    settings: &TransportSettings,
    mesh: Option<&R2sMesh>,
    data: Option<&DataUncertainty>,
) -> Result<ShutdownDose, String> {
    check_inputs(configurations.len(), steps, tallies, settings)?;
    let windows = schedule_windows(model, configurations, steps)?;
    let (weights, data) = data.map(dose_data_uncertainty).transpose()?.unzip();
    let (mut model, order) = irradiated_model(model, configurations, sources, steps)?;
    let config_of = |c: usize| order.iter().position(|&i| i == c).expect("a permutation");
    // One neutron transport, then up to one photon transport per step.
    let budget = Budget::new(settings);
    let activation_settings = budget.share(settings, 1 + steps.len());

    // 1. Activation, per region, over the steps that take time, under the
    // neutron window of the irradiated configuration, aimed at the dose
    // through the activation it makes.
    if let Some(w) = windows {
        model.variance_reduction = window_of(w.window(ParticleType::Neutron, order[0]).cloned());
    }
    let timed: Vec<yani_transmute::ScheduleStep> = steps
        .iter()
        .filter(|s| s.duration > 0.0)
        .map(|s| yani_transmute::ScheduleStep {
            rate: s.rate,
            dt: s.duration,
            is_pulse: s.rate > 0.0,
        })
        .collect();
    let loaded = yani_transmute::load_configured_chain(ChainUse::transmutation(
        true,
        model
            .geometry
            .materials()
            .iter()
            .flat_map(|m| m.nuclides.keys().map(String::as_str)),
    ))
    .map_err(|e| format!("Failed to load the transmutation chain for R2S: {e}"))?;
    let chain = Arc::clone(&loaded.chain);
    // The activation transport's groups, unless their sums would not fit in
    // the photon transports.
    let threads = rayon::current_num_threads() as f64;
    let bins: usize = tallies.iter().map(|t| t.num_bins()).sum();
    let group_bytes = bins as f64 * (2 * NEUTRON_GROUPS + 2) as f64 * 8.0 * threads;
    let groups_fit = group_bytes <= NEUTRON_GROUP_BYTES;
    let activated = activate(
        &mut model,
        mesh.map_or(Regions::Cells, Regions::Mesh),
        &timed,
        loaded,
        &activation_settings,
        weights.as_ref().zip(data.as_ref()),
        data.is_none() && groups_fit,
    )?;
    let emitters = decay_emitters(&activated, &chain)?;

    // 2. One photon transport per step, in its configuration, each tally
    // folded by emitter onto one row.
    let replicas = match data.as_ref().and_then(|d| d.samples) {
        Some(n) => Replicas::Data(n),
        // Without data replicas, the photons carry the activation transport's
        // groups in their place.
        None => match activated.iter().find_map(|a| a.groups.as_ref()) {
            Some(g) => Replicas::Groups(g.len()),
            None => Replicas::None,
        },
    };
    let mut photons = StepSources {
        geometry: &model.geometry,
        activated: &activated,
        chain: &chain,
        emitters: &emitters,
        parents: emitters.iter().map(|e| e.name.clone()).collect(),
        index: (0u16..)
            .zip(&emitters)
            .map(|(i, e)| (e.name.as_str(), i))
            .collect(),
        replicas,
        boxes: HashMap::new(),
    };
    let mut doses = StepDoses::new(tallies, &photons.parents, steps.len(), replicas);
    // What the photon transports' windows did, over every step.
    let mut counts: Option<yamc_physics::util::bank::WeightWindowCounts> = None;
    // Steps whose photon transport ran analog under them.
    let mut unwindowed: Vec<usize> = Vec::new();
    // Composition index at the end of each step (0 is the initial one).
    let mut composition = 0;
    for (i, step) in steps.iter().enumerate() {
        composition += (step.duration > 0.0) as usize;
        let mut source = photons.at(composition, config_of(step.configuration))?;
        let mut run = None;
        if source.total() > 0.0 {
            let mut pass = model.clone();
            pass.sources = Vec::new();
            pass.transport_secondary_photons = true;
            pass.tallies = tallies
                .iter()
                .map(|t| binned(t, &[]))
                .collect::<Result<_, _>>()?;
            if let Some(w) = windows {
                let window = w.window(ParticleType::Photon, step.configuration);
                let window = window.and_then(|w| source.aim_at(w, settings.seed ^ i as u64));
                if window.is_none() {
                    unwindowed.push(i);
                }
                pass.variance_reduction = window_of(window);
            }
            pass.run_staged(
                &budget.share(settings, steps.len() - i),
                StagedRun::Cells {
                    source: &source,
                    out: &mut run,
                },
            )?;
            if windows.is_some()
                && let Some(c) = pass.last_weight_window_counts.as_ref()
            {
                counts.get_or_insert_with(Default::default).merge(c);
            }
        }
        doses.record(i, source.rate(), run.as_ref());
    }

    // Why the error leaves the activation transport's noise out, if it does.
    use crate::ww_diagnose::ActivationNoise;
    let left_out = match replicas {
        Replicas::Data(_) => Some(ActivationNoise::DataUncertainty),
        _ if !groups_fit => Some(ActivationNoise::Memory(group_bytes / 1024f64.powi(3))),
        Replicas::None => Some(ActivationNoise::OneBatch),
        Replicas::Groups(_) => None,
    };
    let findings = crate::ww_diagnose::r2s_steps_without_windows(&unwindowed)
        .into_iter()
        .inspect(|f| yamc_nuclide::output::warn(f.printed()))
        .chain(left_out.map(crate::ww_diagnose::r2s_error_without_activation_noise))
        .collect();
    Ok(ShutdownDose {
        times: step_times(steps),
        tallies: doses.tallies,
        radionuclides: photons.parents,
        histories: 0,
        weight_window_counts: counts,
        findings,
        data_uncertainty: data.map(|d| data_drawn(&d, replicas, &activated)),
    })
}

/// `window` as a model's variance reduction, or none.
fn window_of(window: Option<WeightWindowBounds>) -> Vec<VarianceReduction> {
    window
        .map(|w| VarianceReduction::WeightWindowBounds(Box::new(w)))
        .into_iter()
        .collect()
}

/// The windows made for the schedule, when `model` carries some: each
/// transport takes its own from them.
fn schedule_windows<'a>(
    model: &'a Model,
    configurations: &[Layout],
    steps: &[Step],
) -> Result<Option<&'a DoseWindows>, String> {
    let windows = model.dose_windows();
    if let Some(w) = windows {
        w.check_schedule(configurations, steps)?;
        if !model.weight_windows().is_empty() {
            return Err(
                "the model carries weight windows for one geometry as well as windows made \
                 for a shutdown dose schedule: keep one (model.variance_reduction)"
                    .into(),
            );
        }
    }
    Ok(windows)
}

/// The model the activation transport runs, and which of `configurations` each
/// of its own is. The irradiated one goes first: the transport runs in
/// configuration 0, and the regions are sampled there.
fn irradiated_model(
    model: &Model,
    configurations: &[Layout],
    sources: &[Vec<ParticleSource>],
    steps: &[Step],
) -> Result<(Model, Vec<usize>), String> {
    let pulses: BTreeSet<(usize, Option<usize>)> = steps
        .iter()
        .filter(|s| s.rate > 0.0)
        .map(|s| (s.configuration, s.source))
        .collect();
    if pulses.len() > 1 {
        return Err(
            "R2S needs every pulse to irradiate the same configuration with the same source; \
             use method='n1s' for a schedule whose pulses differ"
                .into(),
        );
    }
    let &(irradiated, source) = pulses.first().expect("check_inputs requires a pulse");
    let mut order: Vec<usize> = (0..configurations.len()).collect();
    order.swap(0, irradiated);
    let layouts: Vec<Layout> = order.iter().map(|&i| configurations[i].clone()).collect();
    let mut model = configure(model, &layouts)?;
    if let Some(i) = source {
        model.sources = sources
            .get(i)
            .ok_or_else(|| format!("a pulse names source set {i}, which does not exist"))?
            .clone();
    }
    if model.sources.is_empty()
        || model
            .sources
            .iter()
            .any(|s| !s.emits_only(ParticleType::Neutron) || s.recorded().is_some())
    {
        return Err(
            "R2S irradiates with neutron sources: give the pulses one, or the model".into(),
        );
    }
    model.tallies = Vec::new();
    model.convergence_targets = Vec::new();
    model.use_decay_photons = false;
    model.transport_secondary_photons = false;
    Ok((model, order))
}

/// The decay photon emitters among the regions' nuclides, by name.
fn decay_emitters(
    activated: &[Activated],
    chain: &HashMap<String, yani::ChainNuclide>,
) -> Result<Vec<DecaySpectrum>, String> {
    let names: BTreeSet<&String> = activated
        .iter()
        .flat_map(|a| a.atoms.iter().flat_map(|m| m.keys()))
        .collect();
    names
        .into_iter()
        .filter_map(|name| {
            let nuclide = chain.get(name)?;
            DecaySpectrum::new(name, nuclide).transpose()
        })
        .collect()
}

/// What each decay photon carries its emission in, over the nominal one.
#[derive(Clone, Copy)]
enum Replicas {
    /// This many draws of the nuclear data.
    Data(usize),
    /// This many groups of the activation transport's histories.
    Groups(usize),
    None,
}

impl Replicas {
    fn count(self) -> Option<usize> {
        match self {
            Self::Data(n) | Self::Groups(n) => Some(n),
            Self::None => None,
        }
    }
}

/// Makes each step's decay photon source from the activated regions.
struct StepSources<'a> {
    geometry: &'a GeometryKind,
    activated: &'a [Activated],
    chain: &'a HashMap<String, yani::ChainNuclide>,
    emitters: &'a [DecaySpectrum],
    /// The emitters' names, and each one's index.
    parents: Vec<String>,
    index: HashMap<&'a str, u16>,
    replicas: Replicas,
    /// The cells' boxes, as they are needed.
    boxes: HashMap<usize, BoundingBox>,
}

impl<'a> StepSources<'a> {
    /// The photons the regions emit at composition `k`, seen in
    /// configuration `to`.
    fn at(&mut self, k: usize, to: usize) -> Result<CellDecaySource<'a>, String> {
        let mut out = CellDecaySource {
            geometry: self.geometry,
            to,
            emitters: self.emitters,
            sites: Vec::new(),
            entries: Vec::new(),
            ratios: Vec::new(),
            replicas: self.replicas.count(),
            parents: self.parents.clone(),
            births: Vec::new(),
        };
        let mut total = 0.0;
        for a in self.activated {
            // A region of a body taken out emits nothing.
            if self.geometry.motion(a.cell, 0, to) == Motion::Absent {
                continue;
            }
            let mut rates: Vec<(&String, u16, f64)> = a.atoms[k]
                .iter()
                .filter_map(|(name, &atoms)| {
                    let &em = self.index.get(name.as_str())?;
                    let rate = atoms * self.emitters[em as usize].per_atom;
                    (rate > 0.0).then_some((name, em, rate))
                })
                .collect();
            if rates.is_empty() {
                continue;
            }
            rates.sort_unstable_by_key(|r| r.0);
            let site = out.sites.len() as u32;
            out.sites.push(Site {
                cell: a.cell,
                within: self.sampled_in(a)?,
            });
            for &(_, em, rate) in &rates {
                total += rate;
                out.entries.push((site, em, total));
            }
            let names = rates.iter().map(|r| r.0);
            match self.replicas {
                Replicas::None => {}
                Replicas::Data(n) => match a.ratios(k, self.chain) {
                    Some(per) => out
                        .ratios
                        .extend(names.map(|name| per.iter().map(|m| m[name]).collect())),
                    None => out.ratios.extend(names.map(|_| nominal(n))),
                },
                Replicas::Groups(n) => match a.group_ratios(k) {
                    Some(per) => out.ratios.extend(names.map(|name| {
                        let ratio = |m: &HashMap<&str, f64>| m.get(name.as_str()).copied();
                        per.iter().map(|m| ratio(m).unwrap_or(1.0)).collect()
                    })),
                    None => out.ratios.extend(names.map(|_| nominal(n))),
                },
            }
        }
        Ok(out)
    }

    /// Where points of region `a` are drawn: a box element clips to the
    /// cell's bounds, to waste fewer draws; a curved element or a tet is
    /// sampled whole.
    fn sampled_in(&mut self, a: &Activated) -> Result<Element, String> {
        let cell = match self.boxes.get(&a.cell) {
            Some(b) => b.clone(),
            None => {
                let b = cell_box(self.geometry, a.cell)?;
                self.boxes.insert(a.cell, b.clone());
                b
            }
        };
        Ok(match a.element {
            None => as_box(&cell),
            Some(Element::Box { lower, width }) => as_box(
                &BoundingBox::new(lower, std::array::from_fn(|k| lower[k] + width[k]))
                    .intersection(&cell),
            ),
            Some(other) => other,
        })
    }
}

/// `n` replicas emitting as the nominal does.
fn nominal(n: usize) -> Box<[f64]> {
    vec![1.0; n].into_boxed_slice()
}

/// The tallies' doses, filled a step at a time.
struct StepDoses {
    parents: Vec<String>,
    replicas: Replicas,
    tallies: Vec<DoseTally>,
    /// Each tally's bins.
    bins: Vec<usize>,
}

impl StepDoses {
    fn new(tallies: &[Arc<Tally>], parents: &[String], steps: usize, replicas: Replicas) -> Self {
        let bins = tallies.iter().map(|t| t.num_bins()).collect();
        let tallies = tallies
            .iter()
            .map(|t| DoseTally {
                by_nuclide: parents
                    .iter()
                    .map(|p| (p.clone(), vec![vec![0.0; t.num_bins()]; steps]))
                    .collect(),
                data_standard_deviation: matches!(replicas, Replicas::Data(_)).then(Vec::new),
                activation_standard_deviation: matches!(replicas, Replicas::Groups(_))
                    .then(Vec::new),
                ..DoseTally::default()
            })
            .collect();
        Self {
            parents: parents.to_vec(),
            replicas,
            tallies,
            bins,
        }
    }

    /// Record step `step`, whose regions emit `rate` photons per second, from
    /// its photon `run` (`None`: they emit none).
    ///
    /// The run scores per source photon, so its scores are multiplied by the
    /// rate. Carried at the step's rate instead, ~1e10 on a steel slab, the
    /// photons met windows made for a source of unit weight split up to the
    /// history's budget, and photon windows left R2S at 1% to 2% of its
    /// analog figure of merit.
    fn record(&mut self, step: usize, rate: f64, run: Option<&DoseRun>) {
        for (k, dose) in self.tallies.iter_mut().enumerate() {
            let row = match run {
                Some(run) => StepRow::of(&run.per_tally[k], self.replicas),
                None => StepRow::zero(self.bins[k]),
            };
            let scaled = |v: Vec<f64>| v.into_iter().map(|x| x * rate).collect::<Vec<f64>>();
            dose.mean.push(scaled(row.mean));
            dose.standard_deviation.push(scaled(row.standard_deviation));
            if let Some(rows) = dose.activation_standard_deviation.as_mut() {
                rows.push(scaled(row.of_replicas));
            } else if let Some(rows) = dose.data_standard_deviation.as_mut() {
                rows.push(scaled(row.of_replicas));
            }
            let Some(run) = run else { continue };
            let n = run.per_tally[k].n_histories.max(1) as f64;
            for (em, sums) in &run.class_sums[k] {
                let parent = &self.parents[*em as usize];
                let rows = dose.by_nuclide.get_mut(parent).expect("an emitter");
                for (v, x) in rows[step].iter_mut().zip(sums) {
                    *v = x / n * rate;
                }
            }
        }
    }
}

/// One tally's doses at one step, per source photon.
struct StepRow {
    mean: Vec<f64>,
    standard_deviation: Vec<f64>,
    /// The part of the uncertainty the photons' replicas carry: the
    /// activation transport's noise for groups (`standard_deviation` holds it
    /// too), and the nuclear data's for draws.
    of_replicas: Vec<f64>,
}

impl StepRow {
    fn zero(bins: usize) -> Self {
        Self {
            mean: vec![0.0; bins],
            standard_deviation: vec![0.0; bins],
            of_replicas: vec![0.0; bins],
        }
    }

    fn of(stats: &WelfordTallyStats, replicas: Replicas) -> Self {
        // The groups' doses spread about their mean, the photon noise in
        // their differences removed, over the number of groups; the draws'
        // spread as it is.
        let averaged = match replicas {
            Replicas::Groups(g) => g as f64,
            Replicas::Data(_) | Replicas::None => 1.0,
        };
        let of_replicas = stats.replicas.as_ref().map_or_else(Vec::new, |r| {
            r.nuclear_data_variance(stats.n_histories)
                .iter()
                .map(|(v, _)| (v.max(0.0) / averaged).sqrt())
                .collect::<Vec<f64>>()
        });
        let mut standard_deviation = stats.std_err();
        if let Replicas::Groups(_) = replicas {
            for (s, a) in standard_deviation.iter_mut().zip(&of_replicas) {
                *s = s.hypot(*a);
            }
        }
        Self {
            mean: stats.mean.clone(),
            standard_deviation,
            of_replicas,
        }
    }
}

/// What the nuclear-data draws of `request` covered.
fn data_drawn(
    request: &DataUncertainty,
    replicas: Replicas,
    activated: &[Activated],
) -> DoseDataUncertainty {
    DoseDataUncertainty {
        samples: replicas.count().unwrap_or_default(),
        // What the inventories carry; the photons' spectra are nominal.
        sources: Source::IMPLEMENTED
            .iter()
            .filter(|&&s| {
                request.wants(s) && !matches!(s, Source::DecayPhotonLines | Source::DecayEnergy)
            })
            .map(|s| s.name().to_string())
            .collect(),
        not_perturbed: vec![
            "decay photon spectra (line intensities, energies and normalisations)".into(),
        ],
        half_lives_perturbed: activated
            .iter()
            .filter_map(|a| a.replicas.as_ref())
            .flat_map(|(e, _)| e.half_lives().iter().flat_map(|h| h.keys().cloned()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::{BoundaryType, HalfspaceType, Region, Surface, SurfaceKind};
    use crate::geometry::cell::Cell;
    use crate::geometry::Geometry;
    use crate::model::Verbose;
    use yamc_materials::Material;
    use yamc_source::distribution::angular::AngularDistribution;
    use yamc_source::distribution::energy::Discrete;
    use yamc_source::distribution::spatial::Point;
    use yamc_source::source::{
        ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
    };

    const RADIUS: f64 = 15.0;
    const IRON: [(&str, f64); 4] = [
        ("Fe54", 0.05845),
        ("Fe56", 0.91754),
        ("Fe57", 0.02119),
        ("Fe58", 0.00282),
    ];

    fn fixture(name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join(name)
    }

    /// The chain fixture's decay and reactions, or `None` without it.
    fn chain() -> Option<yani::LoadedChain> {
        let chain = fixture("transmutation-endf-b8.1-sfr.arrow");
        if !chain.join("reactions").is_dir() {
            return None;
        }
        let dir = |d: std::path::PathBuf| d.to_string_lossy().into_owned();
        Some(
            yani::load_chain_parts(
                &dir(chain.join("decay")),
                Some(&dir(chain.join("reactions"))),
                None,
                &[],
            )
            .expect("chain"),
        )
    }

    /// Natural iron in a sphere around a 14 MeV point source, inside a void
    /// world: deep enough that neutrons slow down into iron's resonances.
    fn model() -> Option<Model> {
        let mut paths = HashMap::new();
        for (name, _) in IRON {
            let path = fixture(&format!("{name}.arrow"));
            if !path.exists() {
                return None;
            }
            paths.insert(name.to_string(), path.to_string_lossy().into_owned());
        }
        let composition = IRON.iter().map(|&(n, f)| (n.to_string(), f)).collect();
        let mut m = Material::new(composition, "atom", "g/cm3", Some(7.874)).expect("iron");
        m.set_material_id(1);
        m.set_temperature("294");
        m.volume = Some(4.0 / 3.0 * std::f64::consts::PI * RADIUS.powi(3));
        m.read_nuclear_data(&paths, None).expect("read iron");
        let sphere = |id, radius, boundary| {
            Arc::new(Surface {
                surface_id: Some(id),
                kind: SurfaceKind::Sphere {
                    x0: 0.0,
                    y0: 0.0,
                    z0: 0.0,
                    radius,
                },
                boundary,
                name: None,
            })
        };
        let (ball, world) = (
            sphere(1, RADIUS, BoundaryType::Transmission),
            sphere(2, 100.0, BoundaryType::Vacuum),
        );
        let inside = Region::new_from_halfspace(HalfspaceType::Below(Arc::clone(&ball)));
        let outside = Region::new_from_halfspace(HalfspaceType::Above(ball))
            .intersection(&Region::new_from_halfspace(HalfspaceType::Below(world)));
        let cells = vec![
            Cell::new(Some(1), inside, Some("rod".into()), Some(0)),
            Cell::new(Some(2), outside, Some("space".into()), None),
        ];
        let geometry = Geometry::new(cells, vec![Arc::new(m)]).expect("geometry");
        let source = ParticleSource::Neutron(Source {
            space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
            angle: AngularDistribution::Isotropic,
            energy: SourceEnergyDistribution::Discrete(
                Discrete::new(vec![1.406e7], vec![1.0]).unwrap(),
            ),
            strength: 1.0,
        });
        let mut model = Model::new(geometry, vec![source], vec![]);
        model.verbose = Verbose::silent();
        Some(model)
    }

    #[test]
    fn a_step_without_photons_records_zero_doses() {
        let mut t = Tally::new();
        t.scores = vec![Score::Flux(FluxScore)];
        let tallies = [Arc::new(t)];
        let parents = ["Co60".to_string()];
        let mut doses = StepDoses::new(&tallies, &parents, 1, Replicas::Groups(10));
        doses.record(0, 0.0, None);
        let dose = &doses.tallies[0];
        assert_eq!(dose.mean, [[0.0]]);
        assert_eq!(dose.standard_deviation, [[0.0]]);
        assert_eq!(dose.by_nuclide["Co60"], [[0.0]]);
        let rows = dose.activation_standard_deviation.as_ref();
        assert_eq!(rows.map(Vec::len), Some(1));
        assert!(dose.data_standard_deviation.is_none());
    }

    /// Drawing decay photons by importance moves the draws to the regions and
    /// emitters that matter and leaves every expectation alone: each (region,
    /// emitter)'s share of the weight stays its share of the rate, whether
    /// its window is low, high or missing, and the total stays one a photon.
    #[test]
    fn births_drawn_by_importance_keep_each_regions_rate() {
        let world = Arc::new(Surface {
            surface_id: Some(1),
            kind: SurfaceKind::Sphere {
                x0: 0.0,
                y0: 0.0,
                z0: 0.0,
                radius: 50.0,
            },
            boundary: BoundaryType::Vacuum,
            name: None,
        });
        let inside = Region::new_from_halfspace(HalfspaceType::Below(world));
        let geometry = GeometryKind::Csg(
            Geometry::new(vec![Cell::new(Some(1), inside, None, None)], vec![]).expect("geometry"),
        );
        let line = |name: &str, energy: f64| DecaySpectrum {
            name: name.into(),
            per_atom: 1.0,
            spectra: vec![DecayPhotonSpectrum::Lines {
                energies: vec![energy],
                intensities: vec![1.0],
            }],
            cumulative: vec![1.0],
        };
        let emitters = [line("soft", 1.0e5), line("hard", 1.0e6)];
        // Three 10 cm boxes in a row along x, one voxel each.
        let sites = (0..3)
            .map(|k| Site {
                cell: 0,
                within: Element::Box {
                    lower: [10.0 * k as f64, 0.0, 0.0],
                    width: [10.0; 3],
                },
            })
            .collect();
        let rates = [900.0, 50.0, 30.0, 10.0, 6.0, 4.0];
        let mut total = 0.0;
        let entries = rates
            .iter()
            .enumerate()
            .map(|(i, r)| {
                total += r;
                (i as u32 / 2, i as u16 % 2, total)
            })
            .collect();
        let mut source = CellDecaySource {
            geometry: &geometry,
            to: 0,
            emitters: &emitters,
            sites,
            entries,
            ratios: Vec::new(),
            replicas: None,
            parents: vec!["soft".into(), "hard".into()],
            births: Vec::new(),
        };
        // The front box hardly matters, the back one a thousand times more,
        // and the hard line in the middle one has no window.
        let lower = vec![1.0, 0.1, 1.0e-3, 0.5, -1.0, 1.0e-4];
        let window = WeightWindowBounds {
            mesh: RegularRectangularMesh::new([0.0; 3], [30.0, 10.0, 10.0], [3, 1, 1]),
            particle: ParticleType::Photon,
            energy_bins: Some(vec![1.0, 3.0e5, 1.0e8]),
            upper_bounds: lower.iter().map(|l| 5.0 * l).collect(),
            lower_bounds: lower,
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 1e-38,
            checks: None,
            crossing_factor: 1.0,
            interpolated: false,
            scatter_aim: false,
            direction_lobes: None,
        };
        source.aim_births(&window, 3);

        let n = 200_000;
        let mut rng = FastRng::new(9);
        let (mut drawn, mut weight) = ([0usize; 6], [0.0f64; 6]);
        for _ in 0..n {
            let (p, i, em) = source.draw(&mut rng);
            assert_eq!(usize::from(em), i % 2);
            assert_eq!((p.position[0] / 10.0) as usize, i / 2);
            drawn[i] += 1;
            weight[i] += p.weight;
        }
        for i in 0..6 {
            // Each draw of an entry has one weight, so its share of the
            // weight is as uncertain as its count.
            assert!(drawn[i] > 0, "entry {i} was never drawn");
            let (got, want) = (weight[i] / n as f64, rates[i] / total);
            let sigma = got / (drawn[i] as f64).sqrt();
            assert!(
                (got - want).abs() < 5.0 * sigma,
                "entry {i}: {got} of the weight, {want} of the rate"
            );
        }
        let back = (drawn[4] + drawn[5]) as f64 / n as f64;
        assert!(back > 0.5, "the box that matters got {back} of the photons");
    }

    /// The atoms of `nuclide` summed over every region at each step's end.
    fn total(activated: &[Activated], nuclide: &str) -> Vec<f64> {
        let steps = activated[0].atoms.len();
        (0..steps)
            .map(|k| {
                activated
                    .iter()
                    .map(|a| a.atoms[k].get(nuclide).copied().unwrap_or(0.0))
                    .sum()
            })
            .collect()
    }

    /// Each mesh region's rates are the flights inside it, scored at the
    /// energies they flew at, so the regions of a cell the mesh covers make
    /// exactly what the whole cell makes on the same histories: resonance
    /// capture (Fe58 to Fe59) and threshold reactions (Fe56 to Mn56) alike.
    /// A group flux collapsed afterwards has no flux dip across the
    /// resonances and over-produced the capture.
    #[test]
    fn mesh_regions_activate_as_their_whole_cell_does() {
        let (Some(loaded), Some(model)) = (chain(), model()) else {
            eprintln!("skipping: nuclear-data fixtures missing");
            return;
        };
        let steps = vec![
            yani_transmute::ScheduleStep {
                rate: 1.0e12,
                dt: 30.0 * 86_400.0,
                is_pulse: true,
            },
            yani_transmute::ScheduleStep {
                rate: 0.0,
                dt: 86_400.0,
                is_pulse: false,
            },
        ];
        let settings = TransportSettings {
            total_particles: Some(4000),
            seed: 5,
            ..Default::default()
        };
        let cells = activate(
            &mut model.clone(),
            Regions::Cells,
            &steps,
            loaded.clone(),
            &settings,
            None,
            false,
        )
        .expect("cells");
        let mesh = R2sMesh::Rectangular(RegularRectangularMesh::new(
            [-16.0; 3],
            [16.0; 3],
            [2, 2, 2],
        ));
        let by_mesh = activate(
            &mut model.clone(),
            Regions::Mesh(&mesh),
            &steps,
            loaded,
            &settings,
            None,
            false,
        )
        .expect("mesh");
        assert_eq!(by_mesh.len(), 8, "one region per element");
        for nuclide in ["Fe59", "Mn56", "Mn54"] {
            let (a, b) = (total(&by_mesh, nuclide), total(&cells, nuclide));
            assert_eq!((a[0], b[0]), (0.0, 0.0), "{nuclide}: none at the start");
            for (k, (a, b)) in a.iter().zip(&b).enumerate().skip(1) {
                assert!(*b > 0.0, "{nuclide} step {k}: the cell made none");
                assert!(
                    (a / b - 1.0).abs() < 1e-6,
                    "{nuclide} step {k}: the regions make {a:e} atoms, the cell {b:e}"
                );
            }
        }
    }

    /// Each region is also solved from each group of the activation
    /// transport's chunks. With 4000 histories in ten equal chunks the
    /// groups' rates average to the nominal ones exactly, and the activation
    /// is linear in them at this fluence, so the groups' atoms average to the
    /// nominal atoms while each group's differ: they carry the noise.
    #[test]
    fn mesh_regions_solved_per_group_average_to_the_nominal() {
        let (Some(loaded), Some(model)) = (chain(), model()) else {
            eprintln!("skipping: nuclear-data fixtures missing");
            return;
        };
        let steps = vec![
            yani_transmute::ScheduleStep {
                rate: 1.0e12,
                dt: 30.0 * 86_400.0,
                is_pulse: true,
            },
            yani_transmute::ScheduleStep {
                rate: 0.0,
                dt: 86_400.0,
                is_pulse: false,
            },
        ];
        let settings = TransportSettings {
            total_particles: Some(4000),
            seed: 5,
            ..Default::default()
        };
        let mesh = R2sMesh::Rectangular(RegularRectangularMesh::new(
            [-16.0; 3],
            [16.0; 3],
            [2, 2, 2],
        ));
        let activated = activate(
            &mut model.clone(),
            Regions::Mesh(&mesh),
            &steps,
            loaded,
            &settings,
            None,
            true,
        )
        .expect("mesh");
        let mut moved = 0.0_f64;
        for a in &activated {
            let groups = a.groups.as_ref().expect("groups were asked for");
            assert_eq!(groups.len(), NEUTRON_GROUPS, "ten chunks, ten groups");
            for nuclide in ["Mn56", "Fe59"] {
                for k in 1..=steps.len() {
                    let nominal = a.atoms[k][nuclide];
                    let per_group: Vec<f64> = groups.iter().map(|g| g[k][nuclide]).collect();
                    let mean = per_group.iter().sum::<f64>() / per_group.len() as f64;
                    assert!(
                        (mean / nominal - 1.0).abs() < 1e-6,
                        "{nuclide} step {k}: groups average {mean:e}, nominal {nominal:e}"
                    );
                    for x in per_group {
                        moved = moved.max((x / nominal - 1.0).abs());
                    }
                }
            }
            // Stable nuclides are no group's to carry.
            assert!(groups[0][1].keys().all(|n| !n.starts_with("Fe56")));
            let ratios = a.group_ratios(1).expect("past the initial composition");
            assert_eq!(ratios.len(), NEUTRON_GROUPS);
            assert!(a.group_ratios(0).is_none());
        }
        assert!(moved > 0.01, "the groups carry the noise: {moved}");
    }

    /// A copy of the cached W186 directory with the converter's covariance
    /// and resonance parameters, or `None` without the fixtures.
    fn w186(tmp: &std::path::Path) -> Option<std::path::PathBuf> {
        const ENDF: &[u8] = include_bytes!("../../endf/fixtures/n-074_W_186_mf2_mf32.endf.xz");
        let cached = std::path::PathBuf::from(yamc_test_cache::nuclide("W186")?);
        let dir = tmp.join("W186.arrow");
        std::fs::create_dir_all(&dir).expect("mkdir");
        for entry in std::fs::read_dir(&cached).expect("read cached W186") {
            let entry = entry.expect("dir entry");
            if entry.path().is_file() {
                std::fs::copy(entry.path(), dir.join(entry.file_name())).expect("copy");
            }
        }
        let mut raw = Vec::new();
        lzma_rs::xz_decompress(&mut &ENDF[..], &mut raw).expect("decompress");
        let evaluation =
            endf::Material::from_str(&String::from_utf8(raw).expect("text")).expect("W186");
        assert!(yamc_convert::covariance::write_covariance(&evaluation, &dir).expect("cov"));
        assert!(
            yamc_convert::resonance_parameters::write_resonance_parameters(&evaluation, &dir)
                .expect("resonance parameters")
        );
        Some(dir)
    }

    /// Each mesh piece of a flight scores the replica ratio integrated over
    /// that piece alone, so the replicas of the regions of a cell the mesh
    /// covers make, replica by replica, what the whole cell's replicas make on
    /// the same histories. A W186 sphere around a 1 keV source, whose capture
    /// sits in the sampled resonances.
    #[test]
    fn mesh_region_replicas_sum_to_their_cells() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let (Some(dir), Some(loaded)) = (w186(tmp.path()), chain()) else {
            eprintln!("skipping: W186 or chain fixture missing");
            return;
        };
        let radius = 5.0;
        let mut m = Material::new(
            HashMap::from([("W186".to_string(), 1.0)]),
            "atom",
            "g/cm3",
            Some(19.3),
        )
        .expect("material");
        m.set_material_id(1);
        m.set_temperature("294");
        m.read_nuclear_data(
            &HashMap::from([("W186".to_string(), dir.to_string_lossy().into_owned())]),
            None,
        )
        .expect("read W186");
        let sphere = Arc::new(Surface {
            surface_id: Some(1),
            kind: SurfaceKind::Sphere {
                x0: 0.0,
                y0: 0.0,
                z0: 0.0,
                radius,
            },
            boundary: BoundaryType::Vacuum,
            name: None,
        });
        let mut cell = Cell::new(
            Some(1),
            Region::new_from_halfspace(HalfspaceType::Below(sphere)),
            Some("ball".into()),
            Some(0),
        );
        cell.volume = Some(4.0 / 3.0 * std::f64::consts::PI * radius.powi(3));
        let geometry = Geometry::new(vec![cell], vec![Arc::new(m)]).expect("geometry");
        let source = ParticleSource::Neutron(Source {
            space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
            angle: AngularDistribution::Isotropic,
            energy: SourceEnergyDistribution::Discrete(
                Discrete::new(vec![1.0e3], vec![1.0]).unwrap(),
            ),
            strength: 1.0,
        });
        let mut model = Model::new(geometry, vec![source], vec![]);
        model.verbose = Verbose::silent();
        let steps = vec![yani_transmute::ScheduleStep {
            rate: 1.0e10,
            dt: 1.0,
            is_pulse: true,
        }];
        let settings = TransportSettings {
            total_particles: Some(3000),
            seed: 5,
            threads: Some(1),
            ..Default::default()
        };
        let request = DataUncertainty {
            seed: 31,
            samples: Some(8),
            sources: vec![yani_transmute::uncertainty::Source::CrossSections],
            ..Default::default()
        };
        let (weights, request) = dose_data_uncertainty(&request).expect("request");
        let cells = activate(
            &mut model.clone(),
            Regions::Cells,
            &steps,
            loaded.clone(),
            &settings,
            Some((&weights, &request)),
            false,
        )
        .expect("cells");
        let mesh =
            R2sMesh::Rectangular(RegularRectangularMesh::new([-6.0; 3], [6.0; 3], [3, 3, 3]));
        let by_mesh = activate(
            &mut model,
            Regions::Mesh(&mesh),
            &steps,
            loaded,
            &settings,
            Some((&weights, &request)),
            false,
        )
        .expect("mesh");
        assert!(by_mesh.len() > 1, "the mesh splits the ball");
        // Per replica, the W187 atoms made, summed over the regions.
        let made = |activated: &[Activated]| -> Vec<f64> {
            let mut sum = vec![0.0; 8];
            for a in activated {
                let (ensemble, scale) = a.replicas.as_ref().expect("replicas");
                for (k, inventory) in ensemble.inventories_at(0).iter().enumerate() {
                    sum[k] += inventory.get("W187").copied().unwrap_or(0.0) * scale;
                }
            }
            sum
        };
        let (a, b) = (made(&by_mesh), made(&cells));
        for (k, (a, b)) in a.iter().zip(&b).enumerate() {
            assert!(
                (a / b - 1.0).abs() < 1e-6,
                "replica {k}: the regions make {a:e} W187 atoms, the cell {b:e}"
            );
        }
        let (lo, hi) = b
            .iter()
            .fold((f64::MAX, 0.0_f64), |(l, h), &x| (l.min(x), h.max(x)));
        assert!(hi / lo - 1.0 > 1e-3, "the replicas move capture: {b:?}");
    }
}
