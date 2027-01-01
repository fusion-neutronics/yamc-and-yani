//! Every material's thick-target bremsstrahlung tables
//! ([`yamc_element::bremsstrahlung`]) in flat arrays, for the photon kernel.

use yamc_element::bremsstrahlung::Bremsstrahlung;

/// The tables of all materials, one after another. With `n_e` electron energies and
/// `n_k` shares, material `m` has its spectrum at `[(m * n_e + i) * n_k + j]` and its
/// peaks at `[m * n_e + i]`. Its rates and photons made are at
/// `[(2 * m + p) * n_e + i]`, `p` being 0 for electrons and 1 for positrons.
#[derive(Clone, Debug)]
pub struct GpuBremsstrahlung {
    pub energy: Vec<f64>,
    pub share: Vec<f64>,
    pub spectrum: Vec<f64>,
    pub peak: Vec<f64>,
    pub rate: Vec<f64>,
    pub emitted: Vec<f64>,
}

impl GpuBremsstrahlung {
    /// The tables of `materials`. One without any gets zeros, so that it makes no
    /// photons.
    pub fn new(materials: &[Option<&Bremsstrahlung>]) -> Self {
        let Some(first) = materials.iter().flatten().next() else {
            return Self::none();
        };
        let (n_e, n_k) = (first.energy.len(), first.share.len());
        let mut tables = Self {
            energy: first.energy.clone(),
            share: first.share.clone(),
            spectrum: Vec::with_capacity(materials.len() * n_e * n_k),
            peak: Vec::with_capacity(materials.len() * n_e),
            rate: Vec::with_capacity(materials.len() * 2 * n_e),
            emitted: Vec::with_capacity(materials.len() * 2 * n_e),
        };
        for (m, material) in materials.iter().enumerate() {
            if let Some(material) = material {
                assert_eq!(material.energy, tables.energy, "one energy grid for all");
                assert_eq!(material.share, tables.share, "one grid of shares for all");
                tables.spectrum.extend(&material.spectrum);
                tables.peak.extend(&material.peak);
                for slowing in [&material.electron, &material.positron] {
                    tables.rate.extend(&slowing.rate);
                    tables.emitted.extend(&slowing.emitted);
                }
            }
            tables.spectrum.resize((m + 1) * n_e * n_k, 0.0);
            tables.peak.resize((m + 1) * n_e, 0.0);
            tables.rate.resize((m + 1) * 2 * n_e, 0.0);
            tables.emitted.resize((m + 1) * 2 * n_e, 0.0);
        }
        tables
    }

    /// No bremsstrahlung in any material, which the kernel tells by the single
    /// energy. The arrays have an element each because a GPU buffer cannot be empty.
    pub fn none() -> Self {
        Self {
            energy: vec![0.0],
            share: vec![0.0],
            spectrum: vec![0.0],
            peak: vec![0.0],
            rate: vec![0.0],
            emitted: vec![0.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yamc_element::bremsstrahlung::Slowing;

    fn table(from: f64) -> Bremsstrahlung {
        let count = |n: usize, at: f64| (0..n).map(|i| from + at + i as f64).collect::<Vec<_>>();
        Bremsstrahlung {
            energy: vec![1.0, 2.0, 3.0],
            share: vec![0.0, 1.0],
            spectrum: count(6, 0.0),
            peak: count(3, 10.0),
            electron: Slowing {
                rate: count(3, 20.0),
                emitted: count(3, 30.0),
            },
            positron: Slowing {
                rate: count(3, 40.0),
                emitted: count(3, 50.0),
            },
        }
    }

    #[test]
    fn each_material_is_where_the_kernel_looks_for_it() {
        let (a, b) = (table(100.0), table(200.0));
        let all = GpuBremsstrahlung::new(&[Some(&a), None, Some(&b)]);
        let (n_e, n_k) = (all.energy.len(), all.share.len());
        assert_eq!((n_e, n_k), (3, 2));
        for (m, material) in [(0, &a), (2, &b)] {
            for i in 0..n_e {
                assert_eq!(all.peak[m * n_e + i], material.peak[i]);
                for (p, slowing) in [&material.electron, &material.positron].iter().enumerate() {
                    let at = (2 * m + p) * n_e + i;
                    assert_eq!(all.rate[at], slowing.rate[i]);
                    assert_eq!(all.emitted[at], slowing.emitted[i]);
                }
                for j in 0..n_k {
                    let at = (m * n_e + i) * n_k + j;
                    assert_eq!(all.spectrum[at], material.spectrum[i * n_k + j]);
                }
            }
        }
        // The material without tables makes nothing.
        assert!(all.emitted[2 * n_e..4 * n_e].iter().all(|&n| n == 0.0));
    }

    #[test]
    fn no_material_with_tables_is_no_bremsstrahlung() {
        assert_eq!(GpuBremsstrahlung::new(&[None, None]).energy.len(), 1);
        assert_eq!(GpuBremsstrahlung::new(&[]).energy.len(), 1);
    }
}
