//! The pieces most transport tests are built from: a sphere, a one-nuclide
//! material, its nuclear data, a point source, a tally and the run settings.

use std::collections::HashMap;
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region, RegionExpr, Surface, SurfaceKind};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TrackingMode, TransportSettings, Verbose};
use yamc_materials::Material;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::energy::EnergyFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::tally::Tally;
use yamc_test_cache::nuclide_path;

/// A vacuum sphere of `radius` cm at the origin.
pub fn vacuum_sphere(id: usize, radius: f64) -> Surface {
    Surface::sphere(0.0, 0.0, 0.0, radius, Some(id), Some(BoundaryType::Vacuum))
}

/// A sphere of `radius` cm at the origin.
pub fn centred_sphere(id: usize, radius: f64, boundary: BoundaryType) -> Arc<Surface> {
    Arc::new(Surface::sphere(
        0.0,
        0.0,
        0.0,
        radius,
        Some(id),
        Some(boundary),
    ))
}

/// The half-space below `surface`: inside a sphere, a cylinder or a torus.
pub fn below(surface: &Arc<Surface>) -> Region {
    Region::new_from_halfspace(HalfspaceType::Below(Arc::clone(surface)))
}

/// The half-space above `surface`.
pub fn above(surface: &Arc<Surface>) -> Region {
    Region::new_from_halfspace(HalfspaceType::Above(Arc::clone(surface)))
}

/// A material of one nuclide at `density` g/cm3.
pub fn nuclide_material(nuclide: &str, density: f64) -> Material {
    let nuclides = HashMap::from([(nuclide.to_string(), 1.0)]);
    Material::new(nuclides, "atom", "g/cm3", Some(density)).unwrap()
}

fn paths(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|&(name, path)| (name.to_string(), path.to_string()))
        .collect()
}

/// Read `material`'s data from `(name, path)` pairs: `nuclides` for neutron
/// transport and, unless empty, `elements` for photon transport.
pub fn read_data(material: &mut Material, nuclides: &[(&str, &str)], elements: &[(&str, &str)]) {
    let elements = (!elements.is_empty()).then(|| paths(elements));
    material
        .read_nuclear_data(&paths(nuclides), elements.as_ref())
        .unwrap();
}

/// [`read_data`], then set the photon data up for a run whose neutrons make
/// photons.
pub fn read_coupled_data(
    material: &mut Material,
    nuclides: &[(&str, &str)],
    elements: &[(&str, &str)],
) {
    read_data(material, nuclides, elements);
    material.init_photon_data(&paths(elements)).unwrap();
}

/// A material of one nuclide at `density` g/cm3 and 294 K, numbered 1, with its
/// neutron data read from `path`.
pub fn loaded_material(nuclide: &str, density: f64, path: &str) -> Material {
    let mut material = nuclide_material(nuclide, density);
    material.set_material_id(1);
    material.set_temperature("294");
    read_data(&mut material, &[(nuclide, path)], &[]);
    material
}

/// Fe56 as [`loaded_material`] makes it, with iron's photon data set up too.
pub fn coupled_iron() -> Material {
    let mut material = nuclide_material("Fe56", 7.874);
    material.set_material_id(1);
    material.set_temperature("294");
    read_coupled_data(
        &mut material,
        &[("Fe56", "tests/Fe56.arrow")],
        &[("Fe", "tests/Fe.arrow")],
    );
    material
}

/// One cell, number 1: a vacuum sphere of `radius` cm filled with `material`.
pub fn sphere_geometry(radius: f64, material: impl Into<Arc<Material>>) -> Geometry {
    let region = below(&Arc::new(vacuum_sphere(1, radius)));
    let cell = Cell::new(Some(1), region, None, Some(0));
    Geometry::new(vec![cell], vec![material.into()]).unwrap()
}

/// A source of strength 1 that is isotropic from `position`.
pub fn isotropic(position: [f64; 3], energy: SourceEnergyDistribution) -> Source {
    Source {
        space: SourceSpatialDistribution::Point(Point::new(position)),
        angle: AngularDistribution::Isotropic,
        energy,
        strength: 1.0,
    }
}

/// One energy, in eV.
pub fn line(energy: f64) -> SourceEnergyDistribution {
    SourceEnergyDistribution::Discrete(Discrete::new(vec![energy], vec![1.0]).unwrap())
}

fn point_source(energy: f64) -> Source {
    isotropic([0.0; 3], line(energy))
}

/// Neutrons of `energy` eV, isotropic from the origin.
pub fn point_neutrons(energy: f64) -> ParticleSource {
    ParticleSource::Neutron(point_source(energy))
}

/// Photons of `energy` eV, isotropic from the origin.
pub fn point_photons(energy: f64) -> ParticleSource {
    ParticleSource::Photon(point_source(energy))
}

/// Whether `nuclide`'s neutron data is in the fixture cache.
pub fn data_present(nuclide: &str) -> bool {
    std::path::Path::new(&yamc_test_cache::nuclide_path(nuclide)).is_dir()
}

/// A track-length tally of one score, ready to run.
pub fn tally_of(score: &str, filters: Vec<Filter>) -> Tally {
    let mut tally = Tally::new();
    tally.filters = filters;
    tally.scores = vec![score.parse().unwrap()];
    tally.reset_accumulation();
    tally
}

/// `histories` source particles from `seed`.
pub fn run_settings(histories: usize, seed: u64) -> TransportSettings {
    TransportSettings {
        total_particles: Some(histories),
        seed,
        ..Default::default()
    }
}

/// [`run_settings`] on one thread.
pub fn one_thread(histories: usize, seed: u64) -> TransportSettings {
    TransportSettings {
        threads: Some(1),
        ..run_settings(histories, seed)
    }
}

/// A model that prints nothing and tracks from surface to surface.
pub fn quiet_model(
    geometry: Geometry,
    sources: Vec<ParticleSource>,
    tallies: Vec<Arc<Tally>>,
) -> Model {
    let mut model = Model::new(geometry, sources, tallies);
    model.verbose = Verbose::silent();
    model.tracking_mode = TrackingMode::Surface;
    model
}

/// `AND` a list of (surface, above?) halfspaces into one intersection region.
pub fn box_region(parts: &[(Arc<Surface>, bool)]) -> Region {
    let mut iter = parts.iter().map(|(s, above)| {
        let hs = if *above {
            HalfspaceType::Above(Arc::clone(s))
        } else {
            HalfspaceType::Below(Arc::clone(s))
        };
        RegionExpr::Halfspace(hs)
    });
    let first = iter.next().expect("at least one halfspace");
    let expr = iter.fold(first, |acc, e| {
        RegionExpr::Intersection(Box::new(acc), Box::new(e))
    });
    Region { expr }
}

/// The plane `ax + by + cz = d`.
pub fn plane(id: usize, a: f64, b: f64, c: f64, d: f64, boundary: BoundaryType) -> Arc<Surface> {
    Arc::new(Surface {
        surface_id: Some(id),
        kind: SurfaceKind::Plane { a, b, c, d },
        boundary,
        name: None,
    })
}

/// Whether the committed Fe56 neutron and iron photon data are in place.
pub fn iron_data_present() -> bool {
    ["tests/Fe56.arrow", "tests/Fe.arrow"]
        .iter()
        .all(|p| std::path::Path::new(p).is_dir())
}

/// The committed SFR transmutation chain.
pub fn sfr_chain_path() -> String {
    format!(
        "{}/tests/transmutation-endf-b8.1-sfr.arrow",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// [`iron_data_present`], and the chain that states the decay photons.
pub fn decay_photon_data_present() -> bool {
    iron_data_present() && std::path::Path::new(&sfr_chain_path()).exists()
}

/// W186 with its unresolved resonances and tungsten's photon data, or `None`
/// when either is missing.
pub fn coupled_tungsten() -> Option<Material> {
    let neutron = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/W186.arrow");
    let photon = yamc_test_cache::element("W")?;
    if !neutron.join("urr.arrow").is_file() {
        return None;
    }
    let mut m = Material::new(
        HashMap::from([("W186".to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(19.3),
    )
    .ok()?;
    m.set_material_id(1);
    m.set_temperature("294");
    let photon_paths = HashMap::from([("W".to_string(), photon)]);
    m.read_nuclear_data(
        &HashMap::from([("W186".to_string(), neutron.to_string_lossy().into_owned())]),
        Some(&photon_paths),
    )
    .ok()?;
    m.init_photon_data(&photon_paths).ok()?;
    Some(m)
}

/// Be9 at 1e-6 g/cm3: close to a void, so each cell's flux is mostly the
/// uncollided track length of the half of the source heading into it.
pub fn thin_beryllium(id: u32, nuclide_dir: &str, element_dir: &str) -> Material {
    let mut material = nuclide_material("Be9", 1e-6);
    material.set_material_id(id);
    material.set_temperature("294");
    read_coupled_data(
        &mut material,
        &[("Be9", nuclide_dir)],
        &[("Be", element_dir)],
    );
    material
}

/// A 14 MeV point source at the centre of a 30 cm iron sphere, with the
/// window mesh inside the sphere.
pub fn iron_sphere_model() -> Model {
    let mut material = nuclide_material("Fe56", 7.87);
    material.set_material_id(1);
    material.set_temperature("294");
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/Fe56.arrow");
    read_data(&mut material, &[("Fe56", &data.to_string_lossy())], &[]);

    let geometry = sphere_geometry(30.0, material);

    let source = point_neutrons(14.06e6);

    Model::new(geometry, vec![source], Vec::new())
}

/// A 14 MeV point source in 20 cm of `comp`, with the flux in half-decade
/// energy bins, or `None` when a nuclide is missing.
pub fn half_decade_flux_model(
    comp: &[(&str, f64)],
    density: f64,
) -> Option<(Model, Arc<Tally>, TransportSettings)> {
    if comp
        .iter()
        .any(|(n, _)| !std::path::Path::new(&nuclide_path(n)).exists())
    {
        return None;
    }
    let composition: HashMap<String, f64> = comp.iter().map(|(n, f)| (n.to_string(), *f)).collect();
    let data: HashMap<String, String> = comp
        .iter()
        .map(|(n, _)| (n.to_string(), nuclide_path(n)))
        .collect();
    let mut material = Material::new(composition, "atom", "g/cm3", Some(density)).ok()?;
    material.set_material_id(1);
    material.set_temperature("294");
    material.read_nuclear_data(&data, None).ok()?;
    let geometry = sphere_geometry(20.0, material);
    let source = point_neutrons(14.0e6);
    let mut edges = vec![1.0e-5];
    let mut e = 1.0e-1;
    while e < 2.0e7 {
        edges.push(e);
        e *= 10f64.powf(0.5); // ~half-decade bins
    }
    edges.push(2.0e7);
    let tally = Arc::new(tally_of(
        "flux",
        vec![
            Filter::Cell(CellFilter::from_id(1)),
            Filter::Energy(EnergyFilter::new(edges)),
        ],
    ));
    let mut model = quiet_model(geometry, vec![source], vec![Arc::clone(&tally)]);
    model.gpu_max_steps_per_particle = 20_000;
    let settings = one_thread(400_000, 77_88);
    Some((model, tally, settings))
}

/// Everything the data at `path` states.
pub fn load_nuclide(path: &str) -> yamc_nuclide::nuclide::Nuclide {
    yamc_nuclide::nuclide_loader::load_nuclide(
        std::path::PathBuf::from(path),
        &yamc_nuclide::LoadScope::full(),
    )
    .expect("load")
}

/// A fissile nuclide in a bare sphere, of about three mean free paths at 14 MeV
/// so a history collides several times. U235 is kept small enough to stay well
/// subcritical.
pub struct FissileCase {
    pub nuclide: &'static str,
    pub data: String,
    pub density: f64,
    pub radius: f64,
}

/// The cases whose data is here.
pub fn fissile_cases() -> Vec<FissileCase> {
    let mut v = Vec::new();
    if std::path::Path::new("tests/U240.arrow").exists() {
        v.push(FissileCase {
            nuclide: "U240",
            data: "tests/U240.arrow".to_string(),
            density: 19.1,
            radius: 12.0,
        });
    }
    if let Some(path) = yamc_test_cache::nuclide("U235") {
        v.push(FissileCase {
            nuclide: "U235",
            data: path,
            density: 18.7,
            radius: 5.0,
        });
    }
    v
}

/// Energy bin edges, in eV.
pub fn spectrum_edges() -> Vec<f64> {
    vec![1.0e3, 1.0e5, 5.0e5, 1.0e6, 2.0e6, 4.0e6, 8.0e6, 1.5e7]
}

/// Assert that `got` is within a relative `rtol` of `want`.
pub fn assert_close(label: &str, got: f64, want: f64, rtol: f64) {
    let denom = want.abs().max(f64::MIN_POSITIVE);
    let rel = (got - want).abs() / denom;
    assert!(
        rel <= rtol,
        "{label}: got {got:.12e}, want {want:.12e} (relative {rel:.3e} > {rtol:.1e})"
    );
}
