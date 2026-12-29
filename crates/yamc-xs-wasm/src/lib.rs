//! WebAssembly bindings for plotting cross sections in the browser.
//!
//! The plotter pages on xsplot.com fetch the published data themselves and
//! hand the bytes over with [`CrossSections::add_file`]. What needs yamc's own
//! code is done here: heating-local (MT 901), which the data does not carry
//! and the loader builds from the photon data, and a material's macroscopic
//! cross sections.
//!
//! The storage backend is process-global (`yamc_nuclide::storage`), so a page
//! holds one [`CrossSections`].

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;
use wasm_bindgen::prelude::*;

use yamc_materials::Material;
use yamc_nuclide::arrow::nuclide_arrow::{
    heating_local_mts, read_heating_local, read_nuclide_from_arrow,
};
use yamc_nuclide::composition::{expand_element, merge_nuclides};
use yamc_nuclide::heating_local::{MT_HEATING, MT_HEATING_LOCAL};
use yamc_nuclide::load_scope::SectionScope;
use yamc_nuclide::nuclide::Nuclide;
use yamc_nuclide::storage::in_memory_storage::InMemoryStorage;
use yamc_nuclide::temperature::strip_k;
use yamc_nuclide::LoadScope;

#[wasm_bindgen(start)]
pub fn wasm_start() {
    console_error_panic_hook::set_once();
}

/// One element or nuclide of a material.
#[derive(Deserialize)]
struct Component {
    name: String,
    fraction: f64,
}

#[derive(Deserialize)]
struct Density {
    unit: String,
    value: Option<f64>,
}

/// A material as the plotter's `materials.json` holds it.
#[derive(Deserialize)]
struct Definition {
    #[serde(default)]
    elements: Vec<Component>,
    #[serde(default)]
    nuclides: Vec<Component>,
    density: Density,
    fraction_type: Option<String>,
}

impl Definition {
    fn material(&self) -> Result<Material, String> {
        let fraction_type = self.fraction_type.as_deref().unwrap_or("atom");
        let mut nuclides = HashMap::new();
        for e in &self.elements {
            merge_nuclides(
                &mut nuclides,
                &expand_element(&e.name, e.fraction, fraction_type)?,
            );
        }
        for n in &self.nuclides {
            *nuclides.entry(n.name.clone()).or_insert(0.0) += n.fraction;
        }
        Material::new(
            nuclides,
            fraction_type,
            &self.density.unit,
            self.density.value,
        )
    }
}

/// A cross section and the energies (eV) it is given at.
#[wasm_bindgen(getter_with_clone)]
pub struct Curve {
    pub energy: Vec<f64>,
    pub xs: Vec<f64>,
}

/// Every cross section the nuclide in `dir` holds at `temperature`, with no
/// transport data.
fn cross_sections(dir: &str, temperature: &str) -> Result<Nuclide, String> {
    let scope = LoadScope {
        sections: SectionScope::XsOnly,
        ..LoadScope::full().with_temperatures(Some(HashSet::from([temperature.to_string()])))
    };
    read_nuclide_from_arrow(Path::new(dir), &scope).map_err(|e| e.to_string())
}

/// The nuclear data a page has fetched, and what is plotted from it.
///
/// A nuclide lives in a directory of the page's choosing, named
/// `{nuclide}.arrow` and holding the published files. `reactions.arrow` and
/// `energy.arrow` may carry only the reactions and temperatures fetched so far.
/// Temperatures are the published labels, with or without the "K".
#[wasm_bindgen]
pub struct CrossSections {
    storage: InMemoryStorage,
}

impl Default for CrossSections {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl CrossSections {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        let storage = InMemoryStorage::new();
        yamc_nuclide::storage::set_storage(Box::new(storage.clone()));
        Self { storage }
    }

    /// Hand over one published file, replacing any already at `path`.
    #[wasm_bindgen(js_name = addFile)]
    pub fn add_file(&self, path: &str, bytes: Vec<u8>) {
        self.storage.add_file(path, bytes);
    }

    /// Drop every file handed over. What has been read from them stays valid.
    pub fn clear(&self) {
        self.storage.clear();
    }

    /// The MTs the nuclide in `dir` has a cross section for at `temperature`,
    /// ascending.
    #[wasm_bindgen(js_name = reactionMts)]
    pub fn reaction_mts(&self, dir: &str, temperature: &str) -> Result<Vec<i32>, String> {
        let temperature = strip_k(temperature);
        let nuclide = cross_sections(dir, temperature)?;
        let mut mts: Vec<i32> = nuclide
            .reactions_for_temp(temperature)
            .into_iter()
            .flat_map(|r| r.keys().copied())
            .collect();
        mts.sort_unstable();
        Ok(mts)
    }

    /// The MTs heating-local is built from, which `reactions.arrow` has to
    /// hold before `heatingLocal` is asked for. Needs
    /// `products.arrow` alone.
    #[wasm_bindgen(js_name = heatingLocalMts)]
    pub fn heating_local_mts(&self, dir: &str) -> Result<Vec<i32>, String> {
        heating_local_mts(Path::new(dir)).map_err(|e| e.to_string())
    }

    /// Heating-local (MT 901) of the nuclide in `dir`, in eV barns, or nothing
    /// where the nuclide has no heating (MT 301).
    ///
    /// Needs `products.arrow`, `distributions.arrow`, `fission_photon.arrow`
    /// where it is published, and every reaction of
    /// `heatingLocalMts` that is published at `temperature`.
    #[wasm_bindgen(js_name = heatingLocal)]
    pub fn heating_local(&self, dir: &str, temperature: &str) -> Result<Option<Curve>, String> {
        let reaction =
            read_heating_local(Path::new(dir), strip_k(temperature)).map_err(|e| e.to_string())?;
        Ok(reaction.map(|r| Curve {
            energy: r.energy.as_slice().to_vec(),
            xs: r.cross_section.as_slice().to_vec(),
        }))
    }

    /// The macroscopic cross section of a material for one reaction, on the
    /// union of its nuclides' energy grids.
    ///
    /// `definition` is the material as JSON: `elements` and `nuclides`, each a
    /// list of `{name, fraction}`; `density`, `{unit, value}`; and
    /// `fraction_type`, "atom" unless given. Its nuclides are read from
    /// `{root}/{nuclide}.arrow`, which must hold the total (MT 1) as well as
    /// `mt`, or what `heatingLocal` needs for MT 901.
    pub fn macroscopic(
        &self,
        root: &str,
        definition: &str,
        mt: i32,
        temperature: &str,
    ) -> Result<Curve, String> {
        let temperature = strip_k(temperature);
        let definition: Definition =
            serde_json::from_str(definition).map_err(|e| format!("material: {e}"))?;
        let mut material = definition.material()?;
        material.set_temperature(temperature);
        let names: Vec<String> = material.nuclides.keys().cloned().collect();
        for name in names {
            let dir = format!("{root}/{name}.arrow");
            let mut nuclide = cross_sections(&dir, temperature)?;
            if mt == MT_HEATING_LOCAL
                && let Some(i) = nuclide.get_temp_idx(temperature)
                && nuclide.reactions[i].contains_key(&MT_HEATING)
                && let Some(reaction) =
                    read_heating_local(Path::new(&dir), temperature).map_err(|e| e.to_string())?
            {
                nuclide.reactions[i].insert(mt, Arc::new(reaction));
            }
            material.nuclide_data.insert(name, Arc::new(nuclide));
        }
        let (xs, energy) = material.macroscopic_cross_section(mt, Some(temperature))?;
        Ok(Curve { energy, xs })
    }
}

/// The nuclides each element's natural abundance expands to, as a JSON object.
#[wasm_bindgen(js_name = elementNuclides)]
pub fn element_nuclides() -> String {
    let map: std::collections::BTreeMap<_, _> = yamc_nuclide::data::ELEMENT_NUCLIDES
        .iter()
        .map(|(element, nuclides)| {
            let mut nuclides = nuclides.to_vec();
            nuclides.sort_unstable();
            (*element, nuclides)
        })
        .collect();
    serde_json::to_string(&map).expect("a map of strings")
}
