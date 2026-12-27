//! What the nuclear-data replica tests share.

use std::collections::BTreeMap;

use yamc_materials::Material;
use yani_transmute::covariance_fold::transport_fields;
use yani_transmute::covariance_sample::Sampler;
use yani_transmute::xs_perturbation::{
    perturbed_material, resonance_sampling, sampled_names, ResonanceChange,
};

/// The material with replica `k`'s draw at `seed` applied to its data, for a
/// rerun to compare the replica weights with.
///
/// The draw is the one a run makes. It loads the resonance parameters beside
/// the covariance, so a nuclide whose folder has them has its parameters
/// sampled, and its first-order MF=32 rows are left out of the cells drawn.
/// Drawing those rows here instead would be a different draw of a different
/// field, and no replica would match its rerun.
pub fn rerun_material(m: &Material, seed: u64, k: u64) -> Material {
    let mut m = m.clone();
    m.ensure_covariance_loaded().expect("covariance");
    m.ensure_resonance_parameters_loaded()
        .expect("resonance parameters");
    let sampling = resonance_sampling(&m);
    let (fields, _) = transport_fields(&m, &sampled_names(&sampling));
    let cells = fields
        .iter()
        .filter_map(|(n, t)| t.field.clone().map(|f| (n.clone(), f)))
        .collect();
    let draw = Sampler::new(&cells, &[]).draw(seed, k);
    let mut resonance = BTreeMap::new();
    for (name, sampled) in &sampling {
        let Ok(r) = sampled else { continue };
        let grid = m.nuclide_data[name].energy.as_ref().expect("grid")["294"].as_slice();
        let change = ResonanceChange {
            temperature: "294".to_string(),
            by_mt: r.changes(seed, k, grid).expect("changes"),
        };
        resonance.insert(name.clone(), change);
    }
    perturbed_material(&m, &fields, &draw, &resonance)
        .expect("perturb")
        .0
}
