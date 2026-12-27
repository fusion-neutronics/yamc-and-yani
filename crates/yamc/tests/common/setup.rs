//! The pieces most transport tests are built from: a sphere, a one-nuclide
//! material, its nuclear data and a point source.

use std::collections::HashMap;
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc_materials::Material;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};

/// A vacuum sphere of `radius` cm at the origin.
pub fn vacuum_sphere(id: usize, radius: f64) -> Surface {
    Surface::sphere(0.0, 0.0, 0.0, radius, Some(id), Some(BoundaryType::Vacuum))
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

fn point_source(energy: f64) -> Source {
    Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(Discrete::new(vec![energy], vec![1.0]).unwrap()),
        strength: 1.0,
    }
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
