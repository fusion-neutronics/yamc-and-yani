//! What the energies of a pair depend on beside the photon's, for the GPU: the
//! constants of each element.

use std::sync::Arc;

use yamc_element::pair_production::PairConstants;
use yamc_element::photon::PhotonInteraction;

/// How many numbers [`GpuPairProduction::factors`] has for each element.
pub const PAIR_FACTORS: usize = 6;

/// The [`PairConstants`] of each element of each material, in the order of the other
/// photon tables.
#[derive(Clone, Debug)]
pub struct GpuPairProduction {
    /// [`PAIR_FACTORS`] for each element: the screening radius, the level and the four
    /// low energy factors.
    pub factors: Vec<f64>,
}

/// The constants of the elements of `materials`, which are lists of
/// `(name, element, density)`. Without any element there is one set of zeros, as a
/// buffer cannot be empty.
pub fn extract_pair_production_for_gpu(
    materials: &[Vec<(String, Arc<PhotonInteraction>, f64)>],
) -> GpuPairProduction {
    let mut factors: Vec<f64> = Vec::new();
    for (_, element, _) in materials.iter().flatten() {
        let constants = PairConstants::new(element.atomic_number);
        factors.extend([constants.radius, constants.level]);
        factors.extend(constants.low_energy);
    }
    if factors.is_empty() {
        factors = vec![0.0; PAIR_FACTORS];
    }
    GpuPairProduction { factors }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_elements_leave_one_set_of_zeros() {
        let pack = extract_pair_production_for_gpu(&[]);
        assert_eq!(pack.factors, [0.0; PAIR_FACTORS]);
    }
}
