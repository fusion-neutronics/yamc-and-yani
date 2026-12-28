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

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use rand::RngExt;
use rayon::prelude::*;

use yamc_nuclide::config::ChainUse;
use yamc_nuclide::nuclide_registry::NuclideId;
use yamc_particle::particle::{Particle, ParticleType};
use yamc_physics::photon::decay_photon_production::{decay_photon_spectra, DecayPhotonSpectrum};
use yamc_source::distribution::mesh::Element;
use yamc_tallies::filter::Filter;
use yamc_tallies::score::{FluxScore, Score};
use yamc_tallies::{CylindricalMesh, EnergyFilter, MeshFilter, RegularRectangularMesh, Tally};

use crate::geo::BoundingBox;
use crate::geometry::backend::GeometryKind;
use crate::geometry::body::Motion;
use crate::model::{Model, TransportSettings};
use crate::shutdown_dose::{
    binned, check_inputs, configure, decay_site, dose_data_uncertainty, step_times, Budget,
    DoseDataUncertainty, DoseRun, DoseTally, Emitter, Layout, ShutdownDose, StagedRun, Step,
};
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
        for (l, u) in out.lower_bounds.iter_mut().zip(out.upper_bounds.iter_mut()) {
            if *l >= 0.0 {
                *l *= factor;
                *u *= factor;
            }
        }
        Some(out)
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

/// An activated region: a cell of the irradiation model, or its part in one
/// mesh element, and its atoms at every composition of the schedule.
struct Activated {
    cell: usize,
    element: Option<Element>,
    atoms: Vec<HashMap<String, f64>>,
    /// The replicas' inventories, and the atoms per unit of their density.
    replicas: Option<(yani_transmute::uncertainty::Ensemble, f64)>,
    /// Per group of `NEUTRON_GROUPS`, the radionuclides' atoms at every
    /// composition, solved from that group's rates.
    groups: Option<Vec<Vec<HashMap<String, f64>>>>,
}

impl Activated {
    /// Per replica, the emission rate of `emitter` (of the activated
    /// nuclides, `nominal` atoms) at composition `k` over the nominal one:
    /// its atoms and its decay constant. `None` without replicas, or at the
    /// initial composition, which every replica shares.
    fn ratios(
        &self,
        k: usize,
        chain: &HashMap<String, yani::ChainNuclide>,
    ) -> Option<Vec<HashMap<String, f64>>> {
        let (ensemble, scale) = self.replicas.as_ref().filter(|_| k > 0)?;
        let nominal = &self.atoms[k];
        Some(
            ensemble
                .inventories_at(k - 1)
                .into_iter()
                .zip(ensemble.half_lives())
                .map(|(inventory, half_lives)| {
                    nominal
                        .iter()
                        .filter(|(_, n)| **n > 0.0)
                        .map(|(name, &n)| {
                            let atoms = inventory.get(name).copied().unwrap_or(0.0) * scale;
                            let decay = match (half_lives.get(name), chain.get(name)) {
                                (Some(t), Some(c)) => c.half_life.map_or(1.0, |t0| t0 / t),
                                _ => 1.0,
                            };
                            (name.clone(), atoms / n * decay)
                        })
                        .collect()
                })
                .collect(),
        )
    }

    /// Per group, the emission rate of each radionuclide at composition `k`
    /// over the nominal one. `None` without groups, or at the initial
    /// composition, which every group shares.
    fn group_ratios(&self, k: usize) -> Option<Vec<HashMap<&str, f64>>> {
        let groups = self.groups.as_ref().filter(|_| k > 0)?;
        let nominal = &self.atoms[k];
        Some(
            groups
                .iter()
                .map(|g| {
                    g[k].iter()
                        .filter_map(|(name, &atoms)| {
                            let &n = nominal.get(name)?;
                            (n > 0.0).then_some((name.as_str(), atoms / n))
                        })
                        .collect()
                })
                .collect(),
        )
    }
}

/// Atoms of `m` in `volume` cm^3.
fn atoms_in(
    m: &yamc_materials::material::Material,
    volume: f64,
) -> Result<HashMap<String, f64>, String> {
    Ok(m.get_atoms_per_barn_cm()?
        .into_iter()
        .map(|(n, v)| (n, v * BARN_PER_CM_SQ * volume))
        .collect())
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

/// The material-filled cells in `element` and their volumes in it, by
/// jittered sampling: one point in each of its subcells, uniform in volume.
fn cells_under(geometry: &GeometryKind, element: &Element, seed: u64) -> Vec<(usize, f64)> {
    const N: usize = VOXEL_SAMPLES_PER_AXIS;
    let mut rng = FastRng::new(seed);
    let mut hits: Vec<(usize, u32)> = Vec::new();
    for i in 0..N * N * N {
        let s = [i % N, (i / N) % N, i / (N * N)];
        let p = element.point(std::array::from_fn(|k| {
            (s[k] as f64 + rng.random()) / N as f64
        }));
        let Some(c) = geometry.find_cell_index((p[0], p[1], p[2])) else {
            continue;
        };
        if geometry.material_for(&geometry.cells()[c]).is_none() {
            continue;
        }
        match hits.iter_mut().find(|h| h.0 == c) {
            Some(h) => h.1 += 1,
            None => hits.push((c, 1)),
        }
    }
    let per_hit = element.volume() / (N * N * N) as f64;
    hits.into_iter()
        .map(|(c, n)| (c, n as f64 * per_hit))
        .collect()
}

/// The material-filled cell tet `e` lies in, with the tet's volume, or `None`
/// for a tet in void. Its centroid and a point just inside each corner must
/// all be in that cell: a tet spanning cells has no single material.
fn tet_cell(
    geometry: &GeometryKind,
    e: usize,
    tet: &Element,
) -> Result<Option<(usize, f64)>, String> {
    let Element::Tetrahedron(v) = tet else {
        unreachable!("tet_cell is given tets")
    };
    let c: [f64; 3] = std::array::from_fn(|k| v.iter().map(|p| p[k]).sum::<f64>() / 4.0);
    let probes = std::iter::once(c).chain(
        v.iter()
            .map(|p| std::array::from_fn(|k| p[k] + 0.05 * (c[k] - p[k]))),
    );
    let mut cell = None;
    for (i, p) in probes.enumerate() {
        let here = geometry.find_cell_index((p[0], p[1], p[2]));
        if i == 0 {
            cell = here;
        } else if here != cell {
            let name = |c: Option<usize>| c.map_or("no cell".into(), |c| describe(geometry, c));
            return Err(format!(
                "tet {e} lies in cell {} and in {}; R2S on a tet mesh needs every tet \
                 inside one cell, as the tets of the model's own MeshGeometry are",
                name(cell),
                name(here)
            ));
        }
    }
    Ok(cell
        .filter(|&c| geometry.material_for(&geometry.cells()[c]).is_some())
        .map(|c| (c, tet.volume())))
}

/// The regions R2S activates: the parts of the material-filled cells in each
/// element of a mesh, or the cells whole.
#[derive(Clone, Copy)]
enum Regions<'a> {
    Mesh(&'a R2sMesh),
    Cells,
}

/// Every region of `model` the neutrons reach, with its cell's material,
/// solved through `steps` on the rates the flights inside it scored.
///
/// With `neutron_groups` and no `data`, each region is also solved per group of
/// `NEUTRON_GROUPS`.
fn activate(
    model: &mut Model,
    regions_of: Regions<'_>,
    steps: &[yani_transmute::ScheduleStep],
    loaded: yani::LoadedChain,
    settings: &TransportSettings,
    data: Option<(&crate::model::TransportDataUncertainty, &DataUncertainty)>,
    neutron_groups: bool,
) -> Result<Vec<Activated>, String> {
    let groups = yamc_nuclide::group_structures::get_group_structure(GROUPS)?.to_vec();
    // The (element, material-filled cell) parts, found before transport so
    // the spectra are tallied per part: an element over void and two
    // materials gives each material the flux it sees, not the element's
    // average over all three. On cells, each material-filled cell whole, its
    // volume estimated by sampling where the user gave none.
    let geometry = &model.geometry;
    let parts: Vec<(usize, usize, f64)> = match regions_of {
        Regions::Mesh(mesh) => {
            let parts_of = |v: usize| -> Result<Vec<(usize, usize, f64)>, String> {
                let element = mesh.element(v);
                Ok(match element {
                    Element::Tetrahedron(_) => {
                        tet_cell(geometry, v, &element)?.into_iter().collect()
                    }
                    _ => cells_under(
                        geometry,
                        &element,
                        settings.seed ^ (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    ),
                }
                .into_iter()
                .map(|(c, vol)| (v, c, vol))
                .collect())
            };
            (0..mesh.len())
                .into_par_iter()
                .map(parts_of)
                .collect::<Result<Vec<_>, String>>()?
                .into_iter()
                .flatten()
                .collect()
        }
        Regions::Cells => (0..geometry.num_cells())
            .filter(|&c| geometry.material_for(&geometry.cells()[c]).is_some())
            .map(|c| Ok((c, c, cell_volume(geometry, c, settings.seed)?)))
            .collect::<Result<_, String>>()?,
    };
    let no_part = || match regions_of {
        Regions::Mesh(_) => "no material-filled cell under the mesh sees a neutron; the mesh \
                             must cover the activated components"
            .to_string(),
        Regions::Cells => "no material-filled cell of the irradiation model sees a neutron".into(),
    };
    if parts.is_empty() {
        return Err(match regions_of {
            Regions::Mesh(_) => "no material-filled cell under the mesh; the mesh must cover \
                                 the activated components"
                .into(),
            Regions::Cells => {
                "the irradiation model has no material-filled cell to activate".into()
            }
        });
    }
    let keys = parts
        .iter()
        .map(|&(v, c, _)| {
            let id = geometry.cells()[c].cell_id.ok_or_else(|| {
                format!(
                    "{} has no id, so R2S cannot tally its parts",
                    describe(geometry, c)
                )
            })?;
            Ok((v as u32, id))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut t = Tally::new();
    t.name = Some("R2S region neutron spectra".into());
    t.scores = vec![Score::Flux(FluxScore)];
    match regions_of {
        Regions::Mesh(mesh) => {
            t.filters = vec![
                Filter::Energy(EnergyFilter::new(groups.clone())),
                mesh.filter()?,
            ];
            t.mesh_parts = Some(Arc::new(yamc_tallies::MeshParts::new(keys)));
        }
        Regions::Cells => {
            t.filters = vec![
                Filter::Energy(EnergyFilter::new(groups.clone())),
                Filter::Cell(yamc_tallies::CellFilter::from_ids(
                    keys.iter().map(|&(_, id)| id).collect(),
                )),
            ];
        }
    }
    t.reset_accumulation();
    let t = Arc::new(t);
    model.tallies = vec![Arc::clone(&t)];
    model.run_internal::<NoOpTracker>(settings, None, None, false)?;
    // Track length per source neutron, energy-major then part.
    let flux = t.finalize().mean;
    let (np, ng) = (parts.len(), groups.len() - 1);
    let geometry = &model.geometry;
    let regions: Vec<(usize, usize, usize, f64)> = parts
        .iter()
        .enumerate()
        .filter(|&(p, _)| (0..ng).any(|g| flux[g * np + p] > 0.0))
        .map(|(p, &(v, c, vol))| (p, v, c, vol))
        .collect();
    if regions.is_empty() {
        return Err(no_part());
    }

    // One cache-free copy of each cell's material, cloned per region: a
    // cleared cache keeps its allocation, so clearing per clone would hold a
    // transport cache for every one of a mesh's regions.
    let mut templates: HashMap<usize, yamc_materials::material::Material> = HashMap::new();
    for &(_, _, c, _) in &regions {
        templates.entry(c).or_insert_with(|| {
            let mut m = (**geometry
                .material_for(&geometry.cells()[c])
                .expect("regions are material-filled"))
            .clone();
            // Transport caches and bremsstrahlung tables, which an
            // inventory solve never reads.
            m.invalidate_xs_cache();
            m.ttb = None;
            m
        });
    }

    // Which products each region carries, screened on its tallied spectrum
    // as `Model::transmute` screens on its scouting one: the spectrum only has
    // to say which products are worth a cross section.
    let screened: Vec<BTreeSet<String>> = regions
        .par_iter()
        .map(|&(p, _, c, volume)| {
            let masses: Vec<f64> = (0..ng).map(|g| flux[g * np + p]).collect();
            let total: f64 = masses.iter().sum();
            let per_source = total / volume;
            let spectrum = yani_transmute::MultigroupSpectrum {
                boundaries: groups.clone(),
                masses: masses.iter().map(|x| x / total).collect(),
                flux_error: None,
            };
            let mut m = templates[&c].clone();
            let screening = yani_transmute::screen_activation_products(
                &mut m,
                &[spectrum],
                &unit_steps(steps, per_source),
                &loaded.chain,
                &loaded.branch,
                loaded.parts,
                None,
                None,
                yani_transmute::DEFAULT_PRODUCT_THRESHOLD,
            )
            .map_err(|e| format!("cell-under-mesh product screening: {e}"))?;
            let mut keep = screening.loaded();
            keep.extend(m.nuclides.keys().cloned());
            Ok(keep)
        })
        .collect::<Result<_, String>>()?;

    // The products' cross sections, in the transport material of each cell
    // they are carried in: the tally reads every cross section it scores
    // from the material the flight is in. They join the nuclear data, not the
    // composition, so the transport is unchanged.
    let mut by_slot: HashMap<u32, BTreeSet<String>> = HashMap::new();
    for (&(_, _, c, _), keep) in regions.iter().zip(&screened) {
        let slot = model.geometry.cells()[c]
            .material_idx
            .expect("regions are material-filled");
        by_slot
            .entry(slot)
            .or_default()
            .extend(keep.iter().cloned());
    }
    let activation = yani_transmute::activation_mts(&loaded.chain, &loaded.branch);
    let mt_filter = model.transport_mt_filter();
    for (slot, keep) in by_slot {
        let mut m = (*model.geometry.materials()[slot as usize]).clone();
        let missing: BTreeSet<String> = keep
            .into_iter()
            .filter(|n| !m.nuclide_data.contains_key(n))
            .collect();
        if missing.is_empty() {
            continue;
        }
        yani_transmute::preload_activation_data(
            &mut m,
            &loaded.chain,
            &activation,
            None,
            None,
            &missing,
        )
        .map_err(|e| format!("cell-under-mesh products: {e}"))?;
        m.invalidate_xs_cache();
        m.calculate_macroscopic_xs(&mt_filter, true);
        model.geometry.materials_mut()[slot as usize] = Arc::new(m);
    }

    // The replicas' draws are tabulated per transport material and read per
    // region through the id of the material the region was cut from.
    if data.is_some() {
        let slots: BTreeSet<u32> = regions
            .iter()
            .map(|&(_, _, c, _)| {
                model.geometry.cells()[c]
                    .material_idx
                    .expect("material-filled")
            })
            .collect();
        for slot in slots {
            let m = &mut model.geometry.materials_mut()[slot as usize];
            if m.get_material_id().is_none() {
                let mut owned = (**m).clone();
                owned.assign_material_id(None)?;
                *m = Arc::new(owned);
            }
        }
    }

    // Each region's rates, scored during a second transport as `sigma(E) *
    // TL` of the flights inside it, at the energies they flew at: no group
    // structure, and the flux dips at resonances and the thermal Maxwellian
    // are the transport's own.
    let geometry = &model.geometry;
    let cell_id = |c: usize| geometry.cells()[c].cell_id.expect("parts were keyed by id");
    let region_cells: HashMap<u32, Vec<usize>> = regions
        .iter()
        .enumerate()
        .map(|(r, &(_, _, c, _))| (r as u32, vec![c]))
        .collect();
    let region_materials: HashMap<u32, &yamc_materials::material::Material> = regions
        .iter()
        .enumerate()
        .map(|(r, &(_, _, c, _))| {
            let m = geometry
                .material_for(&geometry.cells()[c])
                .expect("regions are material-filled");
            (r as u32, m.as_ref())
        })
        .collect();
    let carried: HashMap<u32, std::collections::HashSet<String>> = screened
        .into_iter()
        .enumerate()
        .map(|(r, keep)| (r as u32, keep.into_iter().collect()))
        .collect();
    let split: Arc<dyn yani_transmute::RegionSplit> = match regions_of {
        Regions::Mesh(mesh) => Arc::new(MeshRegions {
            filter: mesh.filter()?,
            parts: yamc_tallies::MeshParts::new(
                regions.iter().map(|&(_, v, c, _)| (v as u32, cell_id(c))),
            ),
        }),
        Regions::Cells => Arc::new(CellRegions(
            regions
                .iter()
                .enumerate()
                .map(|(r, &(_, _, c, _))| (cell_id(c), r as u32))
                .collect(),
        )),
    };
    let mut tallies = yani_transmute::TransmutationTallies::new(
        &region_cells,
        &region_materials,
        &loaded.chain,
        &loaded.branch,
        &carried,
    )?;
    // What each source of the data uncertainty resamples, in the order
    // `Model::transmute` configures it.
    if let Some((weights, request)) = data {
        use yani_transmute::uncertainty::Source;
        if request.wants(Source::Statistical) {
            tallies = tallies.with_history_statistics();
        }
        if request.wants(Source::IsomerBranching) {
            tallies = tallies.with_isomer_intervals(&loaded.chain, &loaded.branch)?;
        }
        if request.wants(Source::CrossSections) {
            tallies = tallies.with_replicas(weights.replicas, weights.seed);
        }
    }
    // Without data uncertainty the photons carry the activation transport's
    // groups instead, for its noise in the dose.
    if data.is_none() && neutron_groups {
        tallies = tallies.with_batch_groups(NEUTRON_GROUPS);
    }
    let tallies = Arc::new(tallies.with_region_split(split));
    let cell_materials: HashMap<usize, Arc<yamc_materials::material::Material>> = regions
        .iter()
        .map(|&(_, _, c, _)| {
            let m = geometry
                .material_for(&geometry.cells()[c])
                .expect("regions are material-filled");
            (c, Arc::clone(m))
        })
        .collect();
    model.tallies = Vec::new();
    let run = TransportSettings {
        data_uncertainty: data
            .filter(|(_, r)| r.wants(yani_transmute::uncertainty::Source::CrossSections))
            .map(|(w, _)| *w),
        ..settings.clone()
    };
    model.run_internal::<NoOpTracker>(&run, None, Some(Arc::clone(&tallies)), false)?;

    // With data uncertainty, each region's replicas, solved from its cell's
    // composition with the nuclear data they resample, the cross-material
    // covariance read across the cells' materials in slot order.
    let replica_data = match data {
        Some((_, request)) => {
            let mut initial: BTreeMap<u32, yamc_materials::material::Material> = BTreeMap::new();
            for &(_, _, c, _) in &regions {
                let slot = model.geometry.cells()[c]
                    .material_idx
                    .expect("material-filled");
                if let std::collections::btree_map::Entry::Vacant(e) = initial.entry(slot) {
                    let mut m = initial_state(&templates[&c])?;
                    yani_transmute::load_replica_data(&mut m, &loaded.chain, request)
                        .map_err(|e| e.to_string())?;
                    e.insert(m);
                }
            }
            let materials: Vec<&yamc_materials::material::Material> = initial.values().collect();
            let cross =
                yani_transmute::transport_cross_material(&materials, &loaded.chain, request)
                    .map_err(|e| e.to_string())?;
            Some((request, initial, cross))
        }
        None => None,
    };
    let timesteps: Vec<f64> = steps.iter().map(|s| s.dt).collect();
    let source_rates: Vec<f64> = steps
        .iter()
        .map(|s| if s.is_pulse { s.rate } else { 0.0 })
        .collect();
    // The groups with histories, each with the factor its deviation from the
    // nominal rates is scaled by: `sqrt(n_g G / N)`, which makes a group of
    // `n_g` of the `N` histories spread as one of `N / G` would, so the
    // groups' spread over `G` is the nominal rates' variance whatever their
    // sizes. Fewer than two leave no spread to measure.
    let live: Vec<(usize, f64)> = tallies
        .batch_group_particles()
        .map(|particles| {
            let live: Vec<(usize, usize)> = particles
                .into_iter()
                .enumerate()
                .filter(|&(_, n)| n > 0)
                .collect();
            let total: usize = live.iter().map(|&(_, n)| n).sum();
            live.iter()
                .map(|&(g, n)| (g, (n as f64 * live.len() as f64 / total as f64).sqrt()))
                .collect()
        })
        .filter(|live: &Vec<(usize, f64)>| live.len() >= 2)
        .unwrap_or_default();

    // In batches: a region's branching is folded into its own copy of the
    // chain at each pulse, so the whole mesh at once would hold one per
    // region.
    let mut activated = Vec::with_capacity(regions.len());
    for (b, batch) in regions.chunks(TRANSMUTE_BATCH).enumerate() {
        let solved: Vec<Result<Activated, String>> = batch
            .par_iter()
            .enumerate()
            .map(|(k, &(_, v, c, volume))| {
                let region = (b * TRANSMUTE_BATCH + k) as u32;
                let nominal = tallies.get_reaction_rates(region, volume, 1.0);
                let atoms = region_inventories(
                    &tallies,
                    region,
                    &templates[&c],
                    &cell_materials[&c],
                    volume,
                    steps,
                    &loaded,
                    &nominal,
                    None,
                )
                .map_err(|e| format!("cell-under-mesh inventories: {e}"))?;
                // Each group's activation, its radionuclides alone: the
                // others emit nothing.
                let groups = (!live.is_empty())
                    .then(|| {
                        live.iter()
                            .map(|&(g, scale)| {
                                let own = tallies.get_group_reaction_rates(region, volume, 1.0, g);
                                let rates = group_rates(&nominal, &own, scale);
                                let atoms = region_inventories(
                                    &tallies,
                                    region,
                                    &templates[&c],
                                    &cell_materials[&c],
                                    volume,
                                    steps,
                                    &loaded,
                                    &rates,
                                    Some(&nominal),
                                )
                                .map_err(|e| format!("cell-under-mesh group inventories: {e}"))?;
                                Ok(atoms
                                    .into_iter()
                                    .map(|a| {
                                        a.into_iter()
                                            .filter(|(n, _)| {
                                                loaded
                                                    .chain
                                                    .get(n)
                                                    .is_some_and(|c| c.half_life.is_some())
                                            })
                                            .collect()
                                    })
                                    .collect())
                            })
                            .collect::<Result<Vec<_>, String>>()
                    })
                    .transpose()?;
                // A region the second transport left unscored has no rates
                // to resample: its photons keep the nominal emission.
                let tallied = replica_data.as_ref().and_then(|(request, ..)| {
                    region_tallied(
                        &tallies,
                        region,
                        &cell_materials[&c],
                        volume,
                        request,
                        &loaded.branch,
                    )
                });
                let replicas = match (&replica_data, tallied) {
                    (Some((request, initial, cross)), Some(tallied)) => {
                        let slot = model.geometry.cells()[c]
                            .material_idx
                            .expect("material-filled");
                        let mut state = initial[&slot].clone();
                        state.volume = Some(volume);
                        let (ensemble, _) = yani_transmute::transport_replicas(
                            &state,
                            &tallied,
                            &timesteps,
                            &source_rates,
                            &loaded.chain,
                            loaded.parts,
                            request,
                            cross,
                        )
                        .map_err(|e| format!("cell-under-mesh replicas: {e}"))?;
                        Some((ensemble, BARN_PER_CM_SQ * volume))
                    }
                    _ => None,
                };
                Ok(Activated {
                    cell: c,
                    element: match regions_of {
                        Regions::Mesh(mesh) => Some(mesh.element(v)),
                        Regions::Cells => None,
                    },
                    atoms,
                    replicas,
                    groups,
                })
            })
            .collect();
        for a in solved {
            activated.push(a?);
        }
    }
    Ok(activated)
}

/// `steps` with each pulse's rate turned into a flux: `per_source` n/cm^2
/// per source neutron.
fn unit_steps(
    steps: &[yani_transmute::ScheduleStep],
    per_source: f64,
) -> Vec<yani_transmute::TransmuteStep> {
    steps
        .iter()
        .map(|s| yani_transmute::TransmuteStep {
            dt: s.dt,
            irradiation: s.is_pulse.then_some((0, s.rate * per_source)),
        })
        .collect()
}

/// The atoms of region `region` at the start and after each of `steps`,
/// solved from `template`'s composition on the rates `tallies` scored for it,
/// as `Model::transmute`'s independent method solves a cell: each pulse takes the
/// rates per source neutron times its source rate, with the isomeric
/// branching folded at that rate against `material`, the cell's transport
/// material.
#[allow(clippy::too_many_arguments)]
fn region_inventories(
    tallies: &yani_transmute::TransmutationTallies,
    region: u32,
    template: &yamc_materials::material::Material,
    material: &yamc_materials::material::Material,
    volume: f64,
    steps: &[yani_transmute::ScheduleStep],
    loaded: &yani::LoadedChain,
    micro: &yani_transmute::ReactionRates,
    nominal: Option<&yani_transmute::ReactionRates>,
) -> Result<Vec<HashMap<String, f64>>, String> {
    use yani_transmute::TransmutationStepper;
    let (chain, branch) = (&loaded.chain, &loaded.branch);
    let mut state = initial_state(template)?;
    state.volume = Some(volume);
    let yields = tallies.get_fission_yield_weights(region);
    let mut atoms = vec![atoms_in(&state, volume)?];
    for s in steps {
        let (rates, folded) = if s.is_pulse && s.rate > 0.0 && !micro.is_empty() {
            let mut rates: yani_transmute::ReactionRates = micro
                .iter()
                .map(|(nuclide, reactions)| {
                    let scaled = reactions
                        .iter()
                        .map(|(kind, rate)| (kind.clone(), rate * s.rate))
                        .collect();
                    (nuclide.clone(), scaled)
                })
                .collect();
            let mut partials = if branch.curves().is_empty() {
                HashMap::new()
            } else {
                tallies.get_partial_rates(region, volume, s.rate)
            };
            if let Some(nominal) = nominal {
                scale_partials(&mut partials, micro, nominal);
            }
            let diagnostics = tallies
                .get_branching_diagnostics(region, volume, s.rate)
                .with_material(material);
            // A group's rates come from a nominal already guarded, as a
            // statistical replica's do.
            let (folded, _) = yani_transmute::apply_coupled_branching(
                chain,
                branch,
                &partials,
                &mut rates,
                nominal.is_none().then_some(&diagnostics),
            )?;
            (rates, (!partials.is_empty()).then_some(folded))
        } else {
            (HashMap::new(), None)
        };
        state = yani_transmute::ForwardEulerStepper
            .step(
                &state,
                folded.as_ref().unwrap_or(chain),
                &rates,
                &yields,
                loaded.parts,
                s.dt,
            )
            .map_err(|e| e.to_string())?;
        atoms.push(atoms_in(&state, volume)?);
    }
    Ok(atoms)
}

/// A group's rates: `nominal` moved `scale` times the group's own
/// deviation from it (`own`, which has no entry where the group scored
/// nothing), floored at zero.
fn group_rates(
    nominal: &yani_transmute::ReactionRates,
    own: &yani_transmute::ReactionRates,
    scale: f64,
) -> yani_transmute::ReactionRates {
    nominal
        .iter()
        .map(|(nuclide, reactions)| {
            let mine = own.get(nuclide);
            let moved = reactions
                .iter()
                .map(|(kind, &rate)| {
                    let g = mine.and_then(|m| m.get(kind)).copied().unwrap_or(0.0);
                    (kind.clone(), (rate + scale * (g - rate)).max(0.0))
                })
                .collect();
            (nuclide.clone(), moved)
        })
        .collect()
}

/// Each reaction's partials scaled as its total moved from `nominal` to
/// `rates`, so a group keeps the nominal split between the states.
fn scale_partials(
    partials: &mut yani_transmute::PartialRates,
    rates: &yani_transmute::ReactionRates,
    nominal: &yani_transmute::ReactionRates,
) {
    for (nuclide, reactions) in partials.iter_mut() {
        for (kind, states) in reactions.iter_mut() {
            let ratio = match (
                rates.get(nuclide).and_then(|r| r.get(kind)),
                nominal.get(nuclide).and_then(|r| r.get(kind)),
            ) {
                (Some(&r), Some(&n)) if n > 0.0 => r / n,
                _ => 1.0,
            };
            for (_, rate) in states.iter_mut() {
                *rate *= ratio;
            }
        }
    }
}

/// `template`'s composition as an inventory solve starts from: atoms per
/// barn-cm, in sum mode.
fn initial_state(
    template: &yamc_materials::material::Material,
) -> Result<yamc_materials::material::Material, String> {
    let mut state = template.clone();
    state.nuclides = template.get_atoms_per_barn_cm()?;
    state.density_units = yamc_materials::material::DensityUnits::Sum;
    state.fraction_type = yamc_materials::material::FractionType::Atom;
    state.density = None;
    Ok(state)
}

/// What `tallies` scored for region `region` (of `volume` cm^3, cut from a
/// cell of transport material `material`) that `request`'s replicas
/// resample, per source neutron, as `Model::transmute` gathers it for a
/// cell; `None` for a region no neutron reached.
fn region_tallied(
    tallies: &yani_transmute::TransmutationTallies,
    region: u32,
    material: &yamc_materials::material::Material,
    volume: f64,
    request: &DataUncertainty,
    branch: &Arc<yani::BranchTable>,
) -> Option<yani_transmute::TransportTallied> {
    use yani_transmute::uncertainty::Source;
    Some(yani_transmute::TransportTallied {
        spectrum: tallies.flux_spectrum(region, volume)?,
        rates: tallies.get_reaction_rates(region, volume, 1.0),
        partials: if branch.curves().is_empty() {
            HashMap::new()
        } else {
            tallies.get_partial_rates(region, volume, 1.0)
        },
        fy_weights: tallies.get_fission_yield_weights(region),
        statistics: request
            .wants(Source::Statistical)
            .then(|| tallies.get_reaction_rate_covariance(region, volume, 1.0))
            .flatten(),
        diagnostics: tallies
            .get_branching_diagnostics(region, volume, 1.0)
            .with_material(material),
        isomer: tallies.get_isomer_productions(region, volume, 1.0),
        replicas: tallies.replica_tallied(region, volume).map(|mut t| {
            t.resonance_parameters = crate::transmute::resonance_methods(material);
            t
        }),
        branch: Arc::clone(branch),
        draw_key: region,
    })
}

/// The cell-under-mesh regions, as [`yani_transmute::RegionSplit`] sees them:
/// a flight is split between the mesh's elements, and each element's piece
/// goes to the region of that element in the flight's cell.
struct MeshRegions {
    filter: Filter,
    parts: yamc_tallies::MeshParts,
}

impl yani_transmute::RegionSplit for MeshRegions {
    fn segment(
        &self,
        cell_id: Option<u32>,
        start: [f64; 3],
        end: [f64; 3],
        direction: [f64; 3],
        each: &mut dyn FnMut(u32, f64, f64),
    ) {
        let piece = |c: yamc_tallies::mesh::MeshCrossing| {
            if let Some(region) = self.parts.bin(c.bin, cell_id) {
                each(region as u32, c.start_fraction, c.length_fraction);
            }
        };
        match &self.filter {
            Filter::Mesh(m) => m
                .get_bins_crossed_iter(start, end, direction)
                .for_each(piece),
            #[cfg(feature = "mesh")]
            Filter::UnstructuredMesh(m) => m
                .get_bins_crossed(start, end, direction)
                .into_iter()
                .for_each(piece),
            _ => unreachable!("R2sMesh::filter makes a mesh filter"),
        }
    }

    fn point(&self, cell_id: Option<u32>, point: [f64; 3]) -> Option<u32> {
        let bin = match &self.filter {
            Filter::Mesh(m) => m.get_bin(point),
            #[cfg(feature = "mesh")]
            Filter::UnstructuredMesh(m) => m.get_bin(point),
            _ => unreachable!("R2sMesh::filter makes a mesh filter"),
        }?;
        self.parts.bin(bin, cell_id).map(|r| r as u32)
    }
}

/// The cells R2S activates whole, as [`yani_transmute::RegionSplit`] sees
/// them: a flight goes whole to the region of its cell, by cell id.
struct CellRegions(HashMap<u32, u32>);

impl yani_transmute::RegionSplit for CellRegions {
    fn segment(
        &self,
        cell_id: Option<u32>,
        _start: [f64; 3],
        _end: [f64; 3],
        _direction: [f64; 3],
        each: &mut dyn FnMut(u32, f64, f64),
    ) {
        if let Some(&region) = cell_id.and_then(|id| self.0.get(&id)) {
            each(region, 0.0, 1.0);
        }
    }

    fn point(&self, cell_id: Option<u32>, _point: [f64; 3]) -> Option<u32> {
        cell_id.and_then(|id| self.0.get(&id).copied())
    }
}

/// The volume of cell `cell`: the user's, or estimated by sampling its box.
fn cell_volume(geometry: &GeometryKind, cell: usize, seed: u64) -> Result<f64, String> {
    if let Some(v) = geometry.cells()[cell].volume {
        return Ok(v);
    }
    let b = cell_box(geometry, cell)?;
    let v = crate::stochastic_volume::estimate_volume(
        &b,
        crate::stochastic_volume::StopConditions {
            samples: Some(VOLUME_SAMPLES),
            ..Default::default()
        },
        seed.wrapping_add(cell as u64),
        |p| geometry.find_cell_index(p) == Some(cell),
    );
    if v.num_hits == 0 {
        return Err(format!(
            "cell {} is too thin to estimate its volume; give it a volume",
            describe(geometry, cell)
        ));
    }
    Ok(v.volume)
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
    // Windows made for the schedule, which the model carries: each transport
    // takes its own window from them.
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
    let (weights, data) = data.map(dose_data_uncertainty).transpose()?.unzip();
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
    let &(irr, irr_source) = pulses.first().expect("check_inputs requires a pulse");
    // The irradiated configuration goes first: the activation transport runs
    // in configuration 0, and the regions are sampled there.
    let mut order: Vec<usize> = (0..configurations.len()).collect();
    order.swap(0, irr);
    let layouts: Vec<Layout> = order.iter().map(|&i| configurations[i].clone()).collect();
    let config_of = |c: usize| order.iter().position(|&i| i == c).expect("a permutation");
    let mut model = configure(model, &layouts)?;
    if let Some(i) = irr_source {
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
    // One neutron transport, then up to one photon transport per step.
    let budget = Budget::new(settings);
    let activation_settings = budget.share(settings, 1 + steps.len());

    // 1. Activation, per region, over the steps that take time.
    model.tallies = Vec::new();
    model.convergence_targets = Vec::new();
    model.use_decay_photons = false;
    model.transport_secondary_photons = false;
    // Shutdown dose windows: the neutron window of the irradiated
    // configuration, aimed at the dose through the activation it makes.
    if let Some(w) = windows {
        model.variance_reduction = w
            .window(ParticleType::Neutron, irr)
            .map(|ww| VarianceReduction::WeightWindowBounds(Box::new(ww.clone())))
            .into_iter()
            .collect();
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
    // Composition index at the end of each step (0 is the initial one).
    let at_end: Vec<usize> = steps
        .iter()
        .scan(0, |k, s| {
            *k += (s.duration > 0.0) as usize;
            Some(*k)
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
    // The emitters among the regions' nuclides.
    let names: BTreeSet<&String> = activated
        .iter()
        .flat_map(|a| a.atoms.iter().flat_map(|m| m.keys()))
        .collect();
    let mut emitters = Vec::new();
    for name in names {
        if let Some(n) = chain.get(name.as_str())
            && let Some(e) = DecaySpectrum::new(name, n)?
        {
            emitters.push(e);
        }
    }
    let index: HashMap<&str, u16> = emitters
        .iter()
        .enumerate()
        .map(|(i, e)| (e.name.as_str(), i as u16))
        .collect();
    let parents: Vec<String> = emitters.iter().map(|e| e.name.clone()).collect();

    // 2. One photon transport per step, in its configuration, each tally
    // folded by emitter onto one row.
    let data_replicas = data.as_ref().and_then(|d| d.samples);
    // Without data replicas, the photons carry the activation transport's
    // groups in their place.
    let groups = activated
        .iter()
        .find_map(|a| a.groups.as_ref().map(Vec::len))
        .filter(|_| data_replicas.is_none());
    let replicas = data_replicas.or(groups);
    let mut boxes: HashMap<usize, BoundingBox> = HashMap::new();
    let mut out: Vec<DoseTally> = tallies
        .iter()
        .map(|t| DoseTally {
            by_nuclide: parents
                .iter()
                .map(|p| (p.clone(), vec![vec![0.0; t.num_bins()]; steps.len()]))
                .collect(),
            data_standard_deviation: data_replicas.map(|_| Vec::new()),
            activation_standard_deviation: groups.map(|_| Vec::new()),
            ..DoseTally::default()
        })
        .collect();
    // What the photon transports' windows did, over every step.
    let mut counts: Option<yamc_physics::util::bank::WeightWindowCounts> = None;
    // Steps whose photon transport ran analog under them.
    let mut unwindowed: Vec<usize> = Vec::new();
    for (i, step) in steps.iter().enumerate() {
        let to = config_of(step.configuration);
        let mut src = CellDecaySource {
            geometry: &model.geometry,
            to,
            emitters: &emitters,
            sites: Vec::new(),
            entries: Vec::new(),
            ratios: Vec::new(),
            replicas,
            parents: parents.clone(),
            births: Vec::new(),
        };
        let mut total = 0.0;
        for a in &activated {
            // A region of a body taken out emits nothing.
            if model.geometry.motion(a.cell, 0, to) == Motion::Absent {
                continue;
            }
            let mut inv: Vec<(&String, &f64)> = a.atoms[at_end[i]].iter().collect();
            inv.sort_unstable_by(|a, b| a.0.cmp(b.0));
            let rates: Vec<(&String, u16, f64)> = inv
                .into_iter()
                .filter_map(|(n, &atoms)| {
                    let &em = index.get(n.as_str())?;
                    let r = atoms * emitters[em as usize].per_atom;
                    (r > 0.0).then_some((n, em, r))
                })
                .collect();
            if rates.is_empty() {
                continue;
            }
            let cb = match boxes.get(&a.cell) {
                Some(b) => b.clone(),
                None => {
                    let b = cell_box(&model.geometry, a.cell)?;
                    boxes.insert(a.cell, b.clone());
                    b
                }
            };
            // A box element clips to the cell's bounds, to waste fewer draws;
            // a curved element or a tet is sampled whole.
            let within = match a.element {
                None => as_box(&cb),
                Some(Element::Box { lower, width }) => as_box(
                    &BoundingBox::new(lower, std::array::from_fn(|k| lower[k] + width[k]))
                        .intersection(&cb),
                ),
                Some(other) => other,
            };
            let s = src.sites.len() as u32;
            src.sites.push(Site {
                cell: a.cell,
                within,
            });
            let ratios = a.ratios(at_end[i], &chain);
            let group_ratios = groups.and_then(|_| a.group_ratios(at_end[i]));
            for (name, em, r) in rates {
                total += r;
                src.entries.push((s, em, total));
                if let Some(n) = replicas {
                    src.ratios.push(match (&ratios, &group_ratios) {
                        (Some(per), _) => per.iter().map(|m| m[name]).collect(),
                        (None, Some(per)) => per
                            .iter()
                            .map(|m| m.get(name.as_str()).copied().unwrap_or(1.0))
                            .collect(),
                        (None, None) => vec![1.0; n].into_boxed_slice(),
                    });
                }
            }
        }
        let fresh: Vec<Arc<Tally>> = tallies
            .iter()
            .map(|t| binned(t, &[]))
            .collect::<Result<_, _>>()?;
        let mut run = None;
        if total > 0.0 {
            let mut m = model.clone();
            m.sources = Vec::new();
            m.use_decay_photons = false;
            m.transport_secondary_photons = true;
            m.tallies = fresh.clone();
            m.convergence_targets = Vec::new();
            // Shutdown dose windows: the photon window of the step's
            // configuration, scaled to the step's photons.
            if let Some(w) = windows {
                let scaled = w
                    .window(ParticleType::Photon, step.configuration)
                    .and_then(|ww| src.scaled(ww, settings.seed ^ i as u64));
                if let Some(ww) = &scaled {
                    src.aim_births(ww, settings.seed ^ i as u64);
                }
                if scaled.is_none() {
                    unwindowed.push(i);
                }
                m.variance_reduction = scaled
                    .map(|ww| VarianceReduction::WeightWindowBounds(Box::new(ww)))
                    .into_iter()
                    .collect();
            }
            m.run_staged(
                &budget.share(settings, steps.len() - i),
                StagedRun::Cells {
                    source: &src,
                    out: &mut run,
                },
            )?;
            if windows.is_some()
                && let Some(c) = m.last_weight_window_counts.as_ref()
            {
                counts.get_or_insert_with(Default::default).merge(c);
            }
        }
        // Per source photon, so per second times the photons emitted per
        // second. Carried at the step's rate instead, ~1e10 on a steel slab,
        // the photons met windows made for a source of unit weight split up
        // to the history's budget, and photon windows left R2S at 1% to 2%
        // of its analog figure of merit.
        let rate = src.rate();
        for (k, (d, t)) in out.iter_mut().zip(&fresh).enumerate() {
            let w = t.num_bins();
            let Some(run) = run.as_ref() else {
                d.mean.push(vec![0.0; w]);
                d.standard_deviation.push(vec![0.0; w]);
                if let Some(a) = d.activation_standard_deviation.as_mut() {
                    a.push(vec![0.0; w]);
                }
                if let Some(data) = d.data_standard_deviation.as_mut() {
                    data.push(vec![0.0; w]);
                }
                continue;
            };
            let stats = &run.per_tally[k];
            let scaled = |v: &[f64]| v.iter().map(|x| x * rate).collect::<Vec<f64>>();
            d.mean.push(scaled(&stats.mean));
            // The photons' own error, and with groups the activation
            // transport's: the variance of the groups' doses over their
            // number, the photon noise in their differences removed.
            let photons = stats.std_err();
            let sd = match (groups, &stats.replicas) {
                (Some(g), Some(r)) => {
                    let activation: Vec<f64> = r
                        .nuclear_data_variance(stats.n_histories)
                        .iter()
                        .map(|(v, _)| (v.max(0.0) / g as f64).sqrt())
                        .collect();
                    let sd = photons
                        .iter()
                        .zip(&activation)
                        .map(|(s, a)| s.hypot(*a))
                        .collect();
                    if let Some(rows) = d.activation_standard_deviation.as_mut() {
                        rows.push(scaled(&activation));
                    }
                    sd
                }
                _ => photons,
            };
            d.standard_deviation.push(scaled(&sd));
            if let (Some(data), Some(r)) = (d.data_standard_deviation.as_mut(), &stats.replicas) {
                let sd: Vec<f64> = r
                    .nuclear_data_variance(stats.n_histories)
                    .iter()
                    .map(|(v, _)| v.max(0.0).sqrt())
                    .collect();
                data.push(scaled(&sd));
            }
            let n = stats.n_histories.max(1) as f64;
            for (em, sums) in &run.class_sums[k] {
                let row = &mut d
                    .by_nuclide
                    .get_mut(&parents[*em as usize])
                    .expect("an emitter")[i];
                for (v, x) in row.iter_mut().zip(sums) {
                    *v = x / n * rate;
                }
            }
        }
    }
    let mut findings: Vec<_> = crate::ww_diagnose::r2s_steps_without_windows(&unwindowed)
        .into_iter()
        .inspect(|f| yamc_nuclide::output::warn(f.printed()))
        .collect();
    // Why the error leaves the activation transport's noise out, if it does.
    use crate::ww_diagnose::ActivationNoise;
    let left_out = if data_replicas.is_some() {
        Some(ActivationNoise::DataUncertainty)
    } else if !groups_fit {
        Some(ActivationNoise::Memory(group_bytes / 1024f64.powi(3)))
    } else if groups.is_none() {
        Some(ActivationNoise::OneBatch)
    } else {
        None
    };
    findings.extend(left_out.map(crate::ww_diagnose::r2s_error_without_activation_noise));
    Ok(ShutdownDose {
        times: step_times(steps),
        tallies: out,
        radionuclides: parents,
        histories: 0,
        weight_window_counts: counts,
        findings,
        data_uncertainty: data.map(|d| DoseDataUncertainty {
            samples: replicas.unwrap_or_default(),
            // What the inventories carry; the photons' spectra are nominal.
            sources: Source::IMPLEMENTED
                .iter()
                .filter(|&&s| {
                    d.wants(s) && !matches!(s, Source::DecayPhotonLines | Source::DecayEnergy)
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
        }),
    })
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
