//! R2S's activation: every region of the irradiation model the neutrons
//! reach, solved through the schedule (see the parent module's docs).
//!
//! [`activate`] runs its two transports and the solves; each step between is
//! a function here.

use super::*;
use yamc_materials::material::Material;
use yani_transmute::uncertainty::Ensemble;
use yani_transmute::{ReactionRates, ScheduleStep, TransmutationTallies};

/// An activated region: a cell of the irradiation model, or its part in one
/// mesh element, and its atoms at every composition of the schedule.
pub(super) struct Activated {
    pub(super) cell: usize,
    pub(super) element: Option<Element>,
    pub(super) atoms: Vec<HashMap<String, f64>>,
    /// The replicas' inventories, and the atoms per unit of their density.
    pub(super) replicas: Option<(Ensemble, f64)>,
    /// Per group of `NEUTRON_GROUPS`, the radionuclides' atoms at every
    /// composition, solved from that group's rates.
    pub(super) groups: Option<Vec<Vec<HashMap<String, f64>>>>,
}

impl Activated {
    /// Per replica, the emission rate of `emitter` (of the activated
    /// nuclides, `nominal` atoms) at composition `k` over the nominal one:
    /// its atoms and its decay constant. `None` without replicas, or at the
    /// initial composition, which every replica shares.
    pub(super) fn ratios(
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
    pub(super) fn group_ratios(&self, k: usize) -> Option<Vec<HashMap<&str, f64>>> {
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
fn atoms_in(m: &Material, volume: f64) -> Result<HashMap<String, f64>, String> {
    Ok(m.get_atoms_per_barn_cm()?
        .into_iter()
        .map(|(n, v)| (n, v * BARN_PER_CM_SQ * volume))
        .collect())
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
pub(super) enum Regions<'a> {
    Mesh(&'a R2sMesh),
    Cells,
}

/// A region: a material-filled cell, or its part in one mesh element.
#[derive(Clone, Copy)]
struct Region {
    /// The mesh element; the cell's own index for a cell whole.
    element: usize,
    cell: usize,
    volume: f64,
}

/// The cell's material, which a region's has.
fn material(geometry: &GeometryKind, cell: usize) -> &Arc<Material> {
    geometry
        .material_for(&geometry.cells()[cell])
        .expect("regions are material-filled")
}

/// The slot of the cell's material in the geometry's.
fn material_slot(geometry: &GeometryKind, cell: usize) -> u32 {
    geometry.cells()[cell]
        .material_idx
        .expect("regions are material-filled")
}

/// The nuclear-data draws a region is solved under, when it is.
type Draws<'a> = Option<(
    &'a crate::model::TransportDataUncertainty,
    &'a DataUncertainty,
)>;

/// Every region of `model` the neutrons reach, with its cell's material,
/// solved through `steps` on the rates the flights inside it scored.
///
/// With `neutron_groups` and no `data`, each region is also solved per group of
/// `NEUTRON_GROUPS`.
pub(super) fn activate(
    model: &mut Model,
    regions_of: Regions<'_>,
    steps: &[ScheduleStep],
    loaded: yani::LoadedChain,
    settings: &TransportSettings,
    data: Draws<'_>,
    neutron_groups: bool,
) -> Result<Vec<Activated>, String> {
    // 1. A transport for each region's spectrum, which screens its products.
    let parts = region_parts(&model.geometry, regions_of, settings.seed)?;
    let spectra = Spectra::run(model, regions_of, &parts, settings)?;
    let reached = spectra.reached();
    if reached.is_empty() {
        return Err(match regions_of {
            Regions::Mesh(_) => "no material-filled cell under the mesh sees a neutron; the mesh \
                                 must cover the activated components"
                .into(),
            Regions::Cells => {
                "no material-filled cell of the irradiation model sees a neutron".into()
            }
        });
    }
    let regions: Vec<Region> = reached.iter().map(|&p| parts[p]).collect();
    let templates = templates(&model.geometry, &regions);
    let screened = reached
        .par_iter()
        .zip(&regions)
        .map(|(&p, r)| {
            let spectrum = spectra.of(p);
            screen_products(&templates[&r.cell], spectrum, r.volume, steps, &loaded)
        })
        .collect::<Result<Vec<_>, String>>()?;

    // 2. A second transport for its rates, scored as `sigma(E) * TL` of the
    // flights inside it, at the energies they flew at: no group structure,
    // and the flux dips at resonances and the thermal Maxwellian are the
    // transport's own.
    load_products(model, &regions, &screened, &loaded)?;
    if data.is_some() {
        name_materials(model, &regions)?;
    }
    let tallies = region_tallies(
        &model.geometry,
        regions_of,
        &regions,
        screened,
        &loaded,
        data,
        neutron_groups,
    )?;
    let tallies = Arc::new(tallies);
    model.tallies = Vec::new();
    let run = TransportSettings {
        data_uncertainty: data
            .filter(|(_, r)| r.wants(Source::CrossSections))
            .map(|(w, _)| *w),
        ..settings.clone()
    };
    model.run_internal::<NoOpTracker>(&run, None, Some(Arc::clone(&tallies)), false)?;

    // 3. The solves. In batches: a region's branching is folded into its own
    // copy of the chain at each pulse, so the whole mesh at once would hold
    // one per region.
    let solver = Solver {
        geometry: &model.geometry,
        templates: &templates,
        replicas: data
            .map(|(_, request)| {
                ReplicaData::load(&model.geometry, &regions, &templates, &loaded, request)
            })
            .transpose()?,
        live_groups: live_groups(&tallies),
        tallies: &tallies,
        steps,
        timesteps: steps.iter().map(|s| s.dt).collect(),
        source_rates: steps
            .iter()
            .map(|s| if s.is_pulse { s.rate } else { 0.0 })
            .collect(),
        loaded: &loaded,
    };
    let mut activated = Vec::with_capacity(regions.len());
    for (b, batch) in regions.chunks(TRANSMUTE_BATCH).enumerate() {
        let solved: Vec<Result<Activated, String>> = batch
            .par_iter()
            .enumerate()
            .map(|(k, r)| {
                let element = match regions_of {
                    Regions::Mesh(mesh) => Some(mesh.element(r.element)),
                    Regions::Cells => None,
                };
                solver.solve((b * TRANSMUTE_BATCH + k) as u32, r, element)
            })
            .collect();
        for a in solved {
            activated.push(a?);
        }
    }
    Ok(activated)
}

/// The (element, material-filled cell) parts, found before transport so the
/// spectra are tallied per part: an element over void and two materials gives
/// each material the flux it sees, not the element's average over all three.
/// On cells, each material-filled cell whole, its volume estimated by
/// sampling where the user gave none.
fn region_parts(
    geometry: &GeometryKind,
    regions_of: Regions<'_>,
    seed: u64,
) -> Result<Vec<Region>, String> {
    let parts: Vec<Region> = match regions_of {
        Regions::Mesh(mesh) => (0..mesh.len())
            .into_par_iter()
            .map(|e| {
                let element = mesh.element(e);
                let cells = match element {
                    Element::Tetrahedron(_) => {
                        tet_cell(geometry, e, &element)?.into_iter().collect()
                    }
                    _ => cells_under(
                        geometry,
                        &element,
                        seed ^ (e as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    ),
                };
                let part = |(cell, volume)| Region {
                    element: e,
                    cell,
                    volume,
                };
                Ok(cells.into_iter().map(part).collect())
            })
            .collect::<Result<Vec<Vec<Region>>, String>>()?
            .into_iter()
            .flatten()
            .collect(),
        Regions::Cells => (0..geometry.num_cells())
            .filter(|&c| geometry.material_for(&geometry.cells()[c]).is_some())
            .map(|c| {
                Ok(Region {
                    element: c,
                    cell: c,
                    volume: cell_volume(geometry, c, seed)?,
                })
            })
            .collect::<Result<_, String>>()?,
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
    Ok(parts)
}

/// The track length per source neutron in each part and group of [`GROUPS`].
struct Spectra {
    groups: Vec<f64>,
    parts: usize,
    /// Group-major, then part.
    flux: Vec<f64>,
}

impl Spectra {
    /// Tally them with a transport of `model`.
    fn run(
        model: &mut Model,
        regions_of: Regions<'_>,
        parts: &[Region],
        settings: &TransportSettings,
    ) -> Result<Self, String> {
        let groups = yamc_nuclide::group_structures::get_group_structure(GROUPS)?.to_vec();
        let geometry = &model.geometry;
        let keys = parts
            .iter()
            .map(|r| {
                let id = geometry.cells()[r.cell].cell_id.ok_or_else(|| {
                    format!(
                        "{} has no id, so R2S cannot tally its parts",
                        describe(geometry, r.cell)
                    )
                })?;
                Ok((r.element as u32, id))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut t = Tally::new();
        t.name = Some("R2S region neutron spectra".into());
        t.scores = vec![Score::Flux(FluxScore)];
        t.filters = vec![
            Filter::Energy(EnergyFilter::new(groups.clone())),
            match regions_of {
                Regions::Mesh(mesh) => mesh.filter()?,
                Regions::Cells => Filter::Cell(yamc_tallies::CellFilter::from_ids(
                    keys.iter().map(|&(_, id)| id).collect(),
                )),
            },
        ];
        if let Regions::Mesh(_) = regions_of {
            t.mesh_parts = Some(Arc::new(yamc_tallies::MeshParts::new(keys)));
        }
        t.reset_accumulation();
        let t = Arc::new(t);
        model.tallies = vec![Arc::clone(&t)];
        model.run_internal::<NoOpTracker>(settings, None, None, false)?;
        Ok(Self {
            groups,
            parts: parts.len(),
            flux: t.finalize().mean,
        })
    }

    fn in_groups(&self, part: usize) -> impl Iterator<Item = f64> + '_ {
        (0..self.groups.len() - 1).map(move |g| self.flux[g * self.parts + part])
    }

    /// The parts a neutron reached.
    fn reached(&self) -> Vec<usize> {
        (0..self.parts)
            .filter(|&p| self.in_groups(p).any(|x| x > 0.0))
            .collect()
    }

    /// The spectrum in `part`, and the track length it sums to.
    fn of(&self, part: usize) -> (yani_transmute::MultigroupSpectrum, f64) {
        let total: f64 = self.in_groups(part).sum();
        let spectrum = yani_transmute::MultigroupSpectrum {
            boundaries: self.groups.clone(),
            masses: self.in_groups(part).map(|x| x / total).collect(),
            flux_error: None,
        };
        (spectrum, total)
    }
}

/// One cache-free copy of each cell's material, cloned per region: a cleared
/// cache keeps its allocation, so clearing per clone would hold a transport
/// cache for every one of a mesh's regions.
fn templates(geometry: &GeometryKind, regions: &[Region]) -> HashMap<usize, Material> {
    let mut templates = HashMap::new();
    for r in regions {
        templates.entry(r.cell).or_insert_with(|| {
            let mut m = (**material(geometry, r.cell)).clone();
            // Transport caches and bremsstrahlung tables, which an inventory
            // solve never reads.
            m.invalidate_xs_cache();
            m.ttb = None;
            m
        });
    }
    templates
}

/// Which products a region of `template`'s composition carries, screened on
/// its tallied `spectrum` as `Model::transmute` screens on its scouting one:
/// the spectrum only has to say which products are worth a cross section.
fn screen_products(
    template: &Material,
    (spectrum, track_length): (yani_transmute::MultigroupSpectrum, f64),
    volume: f64,
    steps: &[ScheduleStep],
    loaded: &yani::LoadedChain,
) -> Result<BTreeSet<String>, String> {
    let mut m = template.clone();
    let screening = yani_transmute::screen_activation_products(
        &mut m,
        &[spectrum],
        &unit_steps(steps, track_length / volume),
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
}

/// Load the products' cross sections into the transport material of each cell
/// they are carried in: the tally reads every cross section it scores from
/// the material the flight is in. They join the nuclear data, not the
/// composition, so the transport is unchanged.
fn load_products(
    model: &mut Model,
    regions: &[Region],
    carried: &[BTreeSet<String>],
    loaded: &yani::LoadedChain,
) -> Result<(), String> {
    let mut by_slot: HashMap<u32, BTreeSet<String>> = HashMap::new();
    for (r, keep) in regions.iter().zip(carried) {
        by_slot
            .entry(material_slot(&model.geometry, r.cell))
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
    Ok(())
}

/// Give each region's material an id: the replicas' draws are tabulated per
/// transport material and read per region through the id of the material the
/// region was cut from.
fn name_materials(model: &mut Model, regions: &[Region]) -> Result<(), String> {
    let slots: BTreeSet<u32> = regions
        .iter()
        .map(|r| material_slot(&model.geometry, r.cell))
        .collect();
    for slot in slots {
        let m = &mut model.geometry.materials_mut()[slot as usize];
        if m.get_material_id().is_none() {
            let mut owned = (**m).clone();
            owned.assign_material_id(None)?;
            *m = Arc::new(owned);
        }
    }
    Ok(())
}

/// The tallies of every region's rates, with what each source of the data
/// uncertainty resamples in the order `Model::transmute` configures it.
fn region_tallies(
    geometry: &GeometryKind,
    regions_of: Regions<'_>,
    regions: &[Region],
    carried: Vec<BTreeSet<String>>,
    loaded: &yani::LoadedChain,
    data: Draws<'_>,
    neutron_groups: bool,
) -> Result<TransmutationTallies, String> {
    let numbered = || (0u32..).zip(regions);
    let cell_id = |c: usize| geometry.cells()[c].cell_id.expect("parts were keyed by id");
    let mut tallies = TransmutationTallies::new(
        &numbered().map(|(i, r)| (i, vec![r.cell])).collect(),
        &numbered()
            .map(|(i, r)| (i, material(geometry, r.cell).as_ref()))
            .collect(),
        &loaded.chain,
        &loaded.branch,
        &(0u32..)
            .zip(carried)
            .map(|(i, keep)| (i, keep.into_iter().collect()))
            .collect(),
    )?;
    match data {
        Some((weights, request)) => {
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
        // The photons carry the activation transport's groups instead, for
        // its noise in the dose.
        None if neutron_groups => tallies = tallies.with_batch_groups(NEUTRON_GROUPS),
        None => {}
    }
    Ok(tallies.with_region_split(match regions_of {
        Regions::Mesh(mesh) => Arc::new(MeshRegions {
            filter: mesh.filter()?,
            parts: yamc_tallies::MeshParts::new(
                regions.iter().map(|r| (r.element as u32, cell_id(r.cell))),
            ),
        }),
        Regions::Cells => Arc::new(CellRegions(
            numbered().map(|(i, r)| (cell_id(r.cell), i)).collect(),
        )),
    }))
}

/// The groups with histories, each with the factor its deviation from the
/// nominal rates is scaled by: `sqrt(n_g G / N)`, which makes a group of
/// `n_g` of the `N` histories spread as one of `N / G` would, so the groups'
/// spread over `G` is the nominal rates' variance whatever their sizes. Fewer
/// than two leave no spread to measure: none then.
fn live_groups(tallies: &TransmutationTallies) -> Vec<(usize, f64)> {
    let particles = tallies.batch_group_particles().unwrap_or_default();
    group_scales(particles)
}

/// [`live_groups`] from the histories of each group.
fn group_scales(particles: Vec<usize>) -> Vec<(usize, f64)> {
    let live: Vec<(usize, usize)> = particles
        .into_iter()
        .enumerate()
        .filter(|&(_, n)| n > 0)
        .collect();
    if live.len() < 2 {
        return Vec::new();
    }
    let total: usize = live.iter().map(|&(_, n)| n).sum();
    live.iter()
        .map(|&(g, n)| (g, (n as f64 * live.len() as f64 / total as f64).sqrt()))
        .collect()
}

/// The nuclear data the replicas resample.
struct ReplicaData<'a> {
    request: &'a DataUncertainty,
    /// Per material slot, the composition its regions start from with the
    /// data loaded.
    initial: BTreeMap<u32, Material>,
    /// The covariance across the cells' materials, read in slot order.
    cross: yani_transmute::CrossMaterial,
}

impl<'a> ReplicaData<'a> {
    fn load(
        geometry: &GeometryKind,
        regions: &[Region],
        templates: &HashMap<usize, Material>,
        loaded: &yani::LoadedChain,
        request: &'a DataUncertainty,
    ) -> Result<Self, String> {
        let mut initial = BTreeMap::new();
        for r in regions {
            let slot = material_slot(geometry, r.cell);
            if let std::collections::btree_map::Entry::Vacant(e) = initial.entry(slot) {
                let mut m = initial_state(&templates[&r.cell])?;
                yani_transmute::load_replica_data(&mut m, &loaded.chain, request)
                    .map_err(|e| e.to_string())?;
                e.insert(m);
            }
        }
        let materials: Vec<&Material> = initial.values().collect();
        let cross = yani_transmute::transport_cross_material(&materials, &loaded.chain, request)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            request,
            initial,
            cross,
        })
    }
}

/// Solves regions through the schedule on the rates `tallies` scored.
struct Solver<'a> {
    geometry: &'a GeometryKind,
    templates: &'a HashMap<usize, Material>,
    tallies: &'a TransmutationTallies,
    steps: &'a [ScheduleStep],
    /// The steps' durations, and their source rates.
    timesteps: Vec<f64>,
    source_rates: Vec<f64>,
    loaded: &'a yani::LoadedChain,
    /// See [`live_groups`].
    live_groups: Vec<(usize, f64)>,
    replicas: Option<ReplicaData<'a>>,
}

impl Solver<'_> {
    fn solve(&self, id: u32, r: &Region, element: Option<Element>) -> Result<Activated, String> {
        let nominal = self.tallies.get_reaction_rates(id, r.volume, 1.0);
        Ok(Activated {
            cell: r.cell,
            element,
            atoms: self
                .inventories(id, r, &nominal, None)
                .map_err(|e| format!("cell-under-mesh inventories: {e}"))?,
            groups: (!self.live_groups.is_empty())
                .then(|| self.group_inventories(id, r, &nominal))
                .transpose()?,
            replicas: match &self.replicas {
                Some(data) => self.replica_inventories(id, r, data)?,
                None => None,
            },
        })
    }

    /// Each group's activation, its radionuclides alone: the others emit
    /// nothing.
    fn group_inventories(
        &self,
        id: u32,
        r: &Region,
        nominal: &ReactionRates,
    ) -> Result<Vec<Vec<HashMap<String, f64>>>, String> {
        let decays = |n: &str| {
            let nuclide = self.loaded.chain.get(n);
            nuclide.is_some_and(|c| c.half_life.is_some())
        };
        self.live_groups
            .iter()
            .map(|&(g, scale)| {
                let own = self.tallies.get_group_reaction_rates(id, r.volume, 1.0, g);
                let rates = group_rates(nominal, &own, scale);
                let mut atoms = self
                    .inventories(id, r, &rates, Some(nominal))
                    .map_err(|e| format!("cell-under-mesh group inventories: {e}"))?;
                for a in &mut atoms {
                    a.retain(|n, _| decays(n));
                }
                Ok(atoms)
            })
            .collect()
    }

    /// The replicas' inventories, and the atoms per unit of their density. A
    /// region the second transport left unscored has no rates to resample:
    /// `None`, and its photons keep the nominal emission.
    fn replica_inventories(
        &self,
        id: u32,
        r: &Region,
        data: &ReplicaData<'_>,
    ) -> Result<Option<(Ensemble, f64)>, String> {
        let Some(tallied) = region_tallied(
            self.tallies,
            id,
            material(self.geometry, r.cell),
            r.volume,
            data.request,
            &self.loaded.branch,
        ) else {
            return Ok(None);
        };
        let mut state = data.initial[&material_slot(self.geometry, r.cell)].clone();
        state.volume = Some(r.volume);
        let (ensemble, _) = yani_transmute::transport_replicas(
            &state,
            &tallied,
            &self.timesteps,
            &self.source_rates,
            &self.loaded.chain,
            self.loaded.parts,
            data.request,
            &data.cross,
        )
        .map_err(|e| format!("cell-under-mesh replicas: {e}"))?;
        Ok(Some((ensemble, BARN_PER_CM_SQ * r.volume)))
    }

    /// The atoms of region `id` at the start and after each step, solved from
    /// its cell's composition on the rates `micro` per source neutron, as
    /// `Model::transmute`'s independent method solves a cell: each pulse takes
    /// the rates times its source rate, with the isomeric branching folded at
    /// that rate against the cell's transport material. With `nominal`, the
    /// partials are scaled as `micro` moved from it.
    fn inventories(
        &self,
        id: u32,
        r: &Region,
        micro: &ReactionRates,
        nominal: Option<&ReactionRates>,
    ) -> Result<Vec<HashMap<String, f64>>, String> {
        use yani_transmute::TransmutationStepper;
        let (chain, branch) = (&self.loaded.chain, &self.loaded.branch);
        let mut state = initial_state(&self.templates[&r.cell])?;
        state.volume = Some(r.volume);
        let yields = self.tallies.get_fission_yield_weights(id);
        let mut atoms = vec![atoms_in(&state, r.volume)?];
        for s in self.steps {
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
                    self.tallies.get_partial_rates(id, r.volume, s.rate)
                };
                if let Some(nominal) = nominal {
                    scale_partials(&mut partials, micro, nominal);
                }
                let diagnostics = self
                    .tallies
                    .get_branching_diagnostics(id, r.volume, s.rate)
                    .with_material(material(self.geometry, r.cell));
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
                    self.loaded.parts,
                    s.dt,
                )
                .map_err(|e| e.to_string())?;
            atoms.push(atoms_in(&state, r.volume)?);
        }
        Ok(atoms)
    }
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

/// A group's rates: `nominal` moved `scale` times the group's own
/// deviation from it (`own`, which has no entry where the group scored
/// nothing), floored at zero.
fn group_rates(nominal: &ReactionRates, own: &ReactionRates, scale: f64) -> ReactionRates {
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
    rates: &ReactionRates,
    nominal: &ReactionRates,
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
fn initial_state(template: &Material) -> Result<Material, String> {
    let mut state = template.clone();
    state.nuclides = template.get_atoms_per_barn_cm()?;
    state.density_units = yamc_materials::material::DensityUnits::Sum;
    state.fraction_type = yamc_materials::material::FractionType::Atom;
    state.density = None;
    state.set_composition_ranges(Vec::new());
    Ok(state)
}

/// What `tallies` scored for region `region` (of `volume` cm^3, cut from a
/// cell of transport material `material`) that `request`'s replicas
/// resample, per source neutron, as `Model::transmute` gathers it for a
/// cell; `None` for a region no neutron reached.
fn region_tallied(
    tallies: &TransmutationTallies,
    region: u32,
    material: &Material,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_are_scaled_by_their_share_of_the_histories() {
        assert_eq!(
            group_scales(vec![50, 0, 50]),
            [(0, 1.0), (2, 1.0)],
            "groups of one size are taken as they are"
        );
        let uneven = group_scales(vec![10, 90]);
        assert!((uneven[0].1 - 0.2f64.sqrt()).abs() < 1e-15);
        assert!((uneven[1].1 - 1.8f64.sqrt()).abs() < 1e-15);
        assert!(group_scales(vec![100, 0]).is_empty(), "one has no spread");
        assert!(group_scales(Vec::new()).is_empty());
    }
}
