//! How an atom relaxes once a shell has lost an electron, as the atomic
//! relaxation data of an evaluation describe it (ENDF-6 File 28).
//!
//! Each shell has a list of the ways its vacancy is filled. An electron from an
//! outer shell drops into it, and the energy that frees leaves as a photon or takes
//! an electron from another outer shell with it (an Auger electron). Either opens
//! vacancies further out, which fill in the same way.

use rand::RngExt;
use smallvec::{smallvec, SmallVec};
use yamc_rng::alias::AliasTable;

use crate::photon::{isotropic_direction, PhotonInteraction, RelaxationProducts};

/// One way a vacancy is filled. A shell is an index into the element's shells, and
/// `None` for one the element has no data for.
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    /// The shell the electron that fills the vacancy comes from (SUBJ).
    pub from: Option<u32>,
    /// What leaves the atom.
    pub emits: Emitted,
    /// The energy it leaves with, in eV (ETR).
    pub energy: f64,
    /// The part of the vacancies that are filled this way (FTR).
    pub probability: f64,
}

/// What a [`Transition`] emits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Emitted {
    /// A photon: fluorescence.
    Photon,
    /// An electron, from this shell (SUBK).
    Electron(Option<u32>),
}

/// The ways the vacancy of one shell is filled.
#[derive(Debug, Clone, Default)]
pub struct Transitions {
    list: Vec<Transition>,
    table: AliasTable,
}

impl Transitions {
    /// The probabilities are scaled to add up to 1. A list whose probabilities are
    /// all zero says nothing, so is taken as empty.
    pub fn new(mut list: Vec<Transition>) -> Self {
        let total: f64 = list.iter().map(|t| t.probability).sum();
        list.retain(|_| total > 0.0);
        for transition in &mut list {
            transition.probability /= total;
        }
        let weights: Vec<f64> = list.iter().map(|t| t.probability).collect();
        Transitions {
            table: AliasTable::new(&weights),
            list,
        }
    }

    pub fn list(&self) -> &[Transition] {
        &self.list
    }

    /// The table a transition is picked with.
    pub fn table(&self) -> &AliasTable {
        &self.table
    }

    /// One of them, by probability: none when the data have none.
    fn pick<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> Option<&Transition> {
        if self.list.is_empty() {
            return None;
        }
        Some(&self.list[self.table.pick(rng.random())])
    }
}

impl PhotonInteraction {
    /// Fill the vacancy in shell `shell_idx`, and those that opens, for a photon of
    /// `energy` eV, which must have been enough to open it.
    ///
    /// `products` is cleared, then given what leaves the atom, evenly in every
    /// direction. The caller owns it so that its 650 bytes are written in place.
    ///
    /// Only what transport can see is followed. A vacancy bound by less than
    /// `photon_cutoff` eV is left with all it would lead to, and a transition below
    /// it opens its vacancies but emits nothing: no photon of either would be
    /// transported, and no electron could radiate one that would. That energy stays
    /// where it is. A cutoff of zero follows everything. (The K vacancy of a heavy
    /// atom leads to about a dozen transitions, nearly all of them below 1 keV.)
    pub fn atomic_relaxation<R: rand::Rng + ?Sized>(
        &self,
        shell_idx: usize,
        energy: f64,
        photon_cutoff: f64,
        products: &mut RelaxationProducts,
        rng: &mut R,
    ) {
        products.clear();
        if !self.has_atomic_relaxation || self.shells[shell_idx].binding_energy > energy {
            return;
        }
        // Lead and tungsten have at most seven open at once.
        let mut vacancies: SmallVec<[u32; 8]> = smallvec![shell_idx as u32];
        while let Some(vacancy) = vacancies.pop() {
            let shell = &self.shells[vacancy as usize];
            if shell.binding_energy < photon_cutoff {
                continue;
            }
            // Without data on how it is filled, a photon takes all of its energy.
            let (mut emitted, mut is_photon) = (shell.binding_energy, true);
            if let Some(transition) = shell.transitions.pick(rng) {
                emitted = transition.energy;
                vacancies.extend(transition.from);
                if let Emitted::Electron(from) = transition.emits {
                    is_photon = false;
                    vacancies.extend(from);
                }
            }
            if emitted >= photon_cutoff {
                products.push((emitted, isotropic_direction(rng), is_photon));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::photon::get_or_load_element;
    use rand::SeedableRng;
    use std::sync::Arc;

    fn iron() -> Arc<PhotonInteraction> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../yamc/tests/Fe.arrow");
        get_or_load_element("Fe", path).unwrap()
    }

    fn transition(from: Option<u32>, emits: Emitted, energy: f64, probability: f64) -> Transition {
        Transition {
            from,
            emits,
            energy,
            probability,
        }
    }

    #[test]
    fn probabilities_are_scaled_and_a_list_without_any_is_empty() {
        let half = transition(None, Emitted::Photon, 1.0, 0.2);
        let list = Transitions::new(vec![half.clone(), half.clone()]);
        assert_eq!(list.list()[0].probability, 0.5);
        let none = Transition {
            probability: 0.0,
            ..half
        };
        assert!(Transitions::new(vec![none]).list().is_empty());
    }

    /// Every electron and photon of the first transition of a vacancy turns up as
    /// often as its probability says.
    #[test]
    fn transitions_are_picked_by_probability() {
        let iron = iron();
        let k_shell = &iron.shells[0].transitions;
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        const N: usize = 400_000;
        let mut counts = vec![0usize; k_shell.list().len()];
        for _ in 0..N {
            let picked: *const Transition = k_shell.pick(&mut rng).unwrap();
            let i = k_shell.list().iter().position(|t| std::ptr::eq(t, picked));
            counts[i.unwrap()] += 1;
        }
        for (count, t) in counts.iter().zip(k_shell.list()) {
            let got = *count as f64 / N as f64;
            let sigma = (t.probability * (1.0 - t.probability) / N as f64).sqrt();
            assert!(
                (got - t.probability).abs() < 5.5 * sigma + 1e-9,
                "{got} {}",
                t.probability
            );
        }
    }

    /// The energy all products of a K vacancy take, and the part photons take, against
    /// the sums over the transitions.
    #[test]
    fn a_whole_cascade_emits_the_expected_energy() {
        let iron = iron();
        fn expected(shells: &[crate::photon::ElectronSubshell], i: usize) -> [f64; 2] {
            let shell = &shells[i];
            if shell.transitions.list().is_empty() {
                return [shell.binding_energy; 2];
            }
            let mut sum = [0.0; 2];
            for t in shell.transitions.list() {
                let mut each = [t.energy, 0.0];
                let mut opened = vec![t.from];
                match t.emits {
                    Emitted::Photon => each[1] = t.energy,
                    Emitted::Electron(from) => opened.push(from),
                }
                for i in opened.into_iter().flatten() {
                    let further = expected(shells, i as usize);
                    each = [each[0] + further[0], each[1] + further[1]];
                }
                sum = [
                    sum[0] + t.probability * each[0],
                    sum[1] + t.probability * each[1],
                ];
            }
            sum
        }
        let want = expected(&iron.shells, 0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(2);
        let mut products = RelaxationProducts::new();
        const N: usize = 100_000;
        let (mut sum, mut squares) = ([0.0; 2], [0.0; 2]);
        for _ in 0..N {
            iron.atomic_relaxation(0, 1.0e5, 0.0, &mut products, &mut rng);
            let all: f64 = products.iter().map(|p| p.0).sum();
            let photons: f64 = products.iter().filter(|p| p.2).map(|p| p.0).sum();
            for (i, e) in [all, photons].into_iter().enumerate() {
                sum[i] += e;
                squares[i] += e * e;
            }
        }
        for i in 0..2 {
            let mean = sum[i] / N as f64;
            let sigma = ((squares[i] / N as f64 - mean * mean) / N as f64).sqrt();
            assert!(
                (mean - want[i]).abs() < 5.0 * sigma + 1e-6 * want[i],
                "{i}: {mean} {sigma} {}",
                want[i]
            );
        }
    }
}
