//! The electrons a Compton scatter can hit, for the photon kernel: the table the CPU
//! draws from ([`ComptonElectrons`]) of every element, end to end.

use std::collections::HashMap;
use std::sync::Arc;

use yamc_element::compton::ComptonElectrons;
use yamc_element::photon::PhotonInteraction;

/// The vacancy of a subshell the relaxation data do not have.
pub const NO_VACANCY: u32 = u32::MAX;

/// The points of all elements and, after them, what is known of each subshell.
#[derive(Clone, Debug, Default)]
pub struct GpuComptonElectrons {
    /// The first point of each element of each material and how many it has, in the order
    /// `PhotonElementSelectInputs::mat_elem_meta` counts them: none for an element
    /// without profiles. An element of several materials has the same points in each.
    pub range: Vec<u32>,
    /// Of each point, as in [`yamc_element::compton::MomentumPoint`].
    pub momentum: Vec<f64>,
    pub density: Vec<f64>,
    /// The subshell of each point, as an index into the last two fields.
    pub shell: Vec<u32>,
    /// The table a bin is picked with (`yamc_rng::alias::AliasTable`). A bin has the
    /// place of its first point, counted from the first of the element.
    pub keep: Vec<f64>,
    pub other: Vec<u32>,
    /// What frees an electron of each subshell (eV).
    pub binding_energy: Vec<f64>,
    /// The shell of the relaxation tables that is then open, or [`NO_VACANCY`].
    pub vacancy: Vec<u32>,
}

impl GpuComptonElectrons {
    pub fn new(materials: &[Vec<(String, Arc<PhotonInteraction>, f64)>]) -> Self {
        let mut all = GpuComptonElectrons::default();
        let mut placed = HashMap::new();
        for (_, element, _) in materials.iter().flatten() {
            let range = *placed
                .entry(Arc::as_ptr(element))
                .or_insert_with(|| all.append(&element.compton));
            all.range.extend(range);
        }
        all
    }

    /// Adds the points of an element, and gives the first and how many there are.
    fn append(&mut self, electrons: &ComptonElectrons) -> [u32; 2] {
        let first = self.momentum.len() as u32;
        let first_shell = self.binding_energy.len() as u32;
        for point in electrons.points() {
            self.momentum.push(point.momentum);
            self.density.push(point.density);
            self.shell.push(first_shell + point.shell);
        }
        self.keep.extend_from_slice(electrons.bins().keep());
        self.other.extend_from_slice(electrons.bins().other());
        for shell in electrons.shells() {
            self.binding_energy.push(shell.binding_energy);
            self.vacancy
                .push(shell.vacancy.map_or(NO_VACANCY, |at| at as u32));
        }
        [first, electrons.points().len() as u32]
    }
}
