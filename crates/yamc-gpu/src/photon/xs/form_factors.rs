//! The form factors the photon kernel samples angles from: the coherent one,
//! integrated over the squared momentum transfer, for Rayleigh scattering, and
//! the incoherent one, `S(x)`, for Compton scattering.

use std::sync::Arc;

use yamc_element::photon::PhotonInteraction;
use yamc_nuclide::reaction_product::Tabulated1D;

/// A table of points for each element of each material, end to end, in the order
/// `PhotonElementSelectInputs::mat_elem_meta` counts them. Element `i` has the
/// points from `first[i]` up to `first[i + 1]`, all of those the library has, and
/// none when the library has no table for it.
#[derive(Clone, Debug)]
pub struct ElementTables {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub first: Vec<u32>,
}

impl ElementTables {
    pub fn new<'a>(tables: impl IntoIterator<Item = &'a Tabulated1D>) -> Self {
        let mut all = ElementTables {
            x: Vec::new(),
            y: Vec::new(),
            first: vec![0],
        };
        for Tabulated1D::Tabulated1D { x, y, .. } in tables {
            let n = x.len().min(y.len());
            if n >= 2 {
                all.x.extend_from_slice(&x[..n]);
                all.y.extend_from_slice(&y[..n]);
            }
            all.first.push(all.x.len() as u32);
        }
        all
    }

    pub fn n_elements(&self) -> usize {
        self.first.len() - 1
    }

    /// The points of element `i`.
    pub fn element(&self, i: usize) -> (&[f64], &[f64]) {
        let points = self.first[i] as usize..self.first[i + 1] as usize;
        (&self.x[points.clone()], &self.y[points])
    }
}

/// The integrated coherent form factor of each element of `materials`.
pub fn coherent_form_factors(
    materials: &[Vec<(String, Arc<PhotonInteraction>, f64)>],
) -> ElementTables {
    let elements = materials.iter().flatten();
    ElementTables::new(elements.map(|(_, element, _)| &element.coherent_int_form_factor))
}

/// The incoherent form factor of each element of `materials`.
pub fn incoherent_form_factors(
    materials: &[Vec<(String, Arc<PhotonInteraction>, f64)>],
) -> ElementTables {
    let elements = materials.iter().flatten();
    ElementTables::new(elements.map(|(_, element, _)| &element.incoherent_form_factor))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(x: &[f64], y: &[f64]) -> Tabulated1D {
        Tabulated1D::Tabulated1D {
            x: x.to_vec(),
            y: y.to_vec(),
            breakpoints: vec![x.len() as i32],
            interpolation: vec![2],
        }
    }

    #[test]
    fn each_element_keeps_its_own_points() {
        let long: Vec<f64> = (0..1000).map(f64::from).collect();
        let tables = [
            table(&[0.0, 1.0], &[0.0, 2.0]),
            table(&[], &[]),
            table(&long, &long),
        ];
        let packed = ElementTables::new(&tables);
        assert_eq!(packed.n_elements(), 3);
        assert_eq!(packed.element(0), (&[0.0, 1.0][..], &[0.0, 2.0][..]));
        assert!(packed.element(1).0.is_empty());
        assert_eq!(packed.element(2), (&long[..], &long[..]));
    }

    #[test]
    fn no_materials_have_no_elements() {
        assert_eq!(coherent_form_factors(&[]).n_elements(), 0);
        assert_eq!(incoherent_form_factors(&[Vec::new()]).n_elements(), 0);
    }
}
