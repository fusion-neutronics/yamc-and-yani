use super::*;

impl Material {
    // =========================================================================
    // Photon cross-section infrastructure
    // =========================================================================

    /// Initialize photon element data for this material.
    ///
    /// For each nuclide in the material, determines the corresponding element
    /// and loads photon interaction data from the global element cache (or from
    /// the provided path map). Populates `self.element_indices`, one entry per
    /// nuclide, and `self.cached_elements`, one entry per element.
    ///
    /// This should be called once during setup when `transport_secondary_photons=true`.
    ///
    /// # Arguments
    /// * `photon_data_paths` - Map of element name to Arrow data path
    ///   (e.g., {"Fe": "path/to/Fe.arrow", "Li": "path/to/Li.arrow"}).
    pub fn init_photon_data(
        &mut self,
        photon_data_paths: &HashMap<String, String>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use yamc_element::element::element_symbol_from_nuclide;
        use yamc_element::photon::get_or_load_element;

        // Track which elements we've already loaded (avoid duplicates)
        let mut seen_elements: HashMap<
            String,
            (usize, Arc<yamc_element::photon::PhotonInteraction>),
        > = HashMap::new();
        self.element_indices.clear();
        self.cached_elements.clear();

        // Sort nuclide names for deterministic ordering
        let mut nuclide_names: Vec<String> = self.nuclides.keys().cloned().collect();
        nuclide_names.sort();

        for nuclide_name in &nuclide_names {
            let element_sym = element_symbol_from_nuclide(nuclide_name);

            // An element already loaded for another of its nuclides
            if let Some((idx, _)) = seen_elements.get(&element_sym) {
                self.element_indices.push((nuclide_name.clone(), *idx));
                continue;
            }

            // Look up the path for this element
            let path = photon_data_paths.get(&element_sym).ok_or_else(|| {
                format!(
                    "No photon data path provided for element '{element_sym}' (from nuclide '{nuclide_name}')"
                )
            })?;

            // Load from Arrow (or get from global cache)
            let element_data = get_or_load_element(&element_sym, path)?;
            let idx = element_data.index;

            seen_elements.insert(element_sym.clone(), (idx, Arc::clone(&element_data)));
            self.element_indices.push((nuclide_name.clone(), idx));
            self.cached_elements.push((element_sym, element_data));
        }

        // Build element atom density cache if atom densities are already available
        if let Some(ref atoms_per_bcm) = self.cached_atoms_per_barn_cm {
            self.cached_element_atom_densities = self.photon_element_atom_densities(atoms_per_bcm);
        }

        Ok(())
    }

    /// The atom density (atoms/barn-cm) of each element in
    /// [`cached_elements`](Material::cached_elements), in its order: the sum
    /// over the element's nuclides in `atoms_per_bcm`.
    pub fn photon_element_atom_densities(&self, atoms_per_bcm: &HashMap<String, f64>) -> Vec<f64> {
        use yamc_element::element::element_symbol_from_nuclide;
        // Summed in nuclide name order, so the sums do not depend on the map's.
        let mut nuclides: Vec<(&String, &f64)> = atoms_per_bcm.iter().collect();
        nuclides.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let mut densities = vec![0.0; self.cached_elements.len()];
        for (nuclide, &density) in nuclides {
            let symbol = element_symbol_from_nuclide(nuclide);
            if let Some(k) = self.cached_elements.iter().position(|(s, _)| *s == symbol) {
                densities[k] += density;
            }
        }
        densities
    }

    /// Initialize thick-target bremsstrahlung data for this material.
    ///
    /// Must be called after `init_photon_data()` and while the global TTB energy
    /// grid is still in LINEAR space. Computes the PDF, CDF, and yield tables
    /// for both electrons and positrons.
    #[allow(clippy::type_complexity)]
    pub fn init_bremsstrahlung(&mut self) {
        let ttb_e_grid = yamc_element::photon::ttb_e_grid();
        let ttb_k_grid = yamc_element::photon::ttb_k_grid();

        if ttb_e_grid.is_empty() || ttb_k_grid.is_empty() {
            yamc_nuclide::output::warn(format!(
                "TTB energy grids not loaded -- skipping bremsstrahlung init for material {:?}",
                self.name
            ));
            return;
        }

        let atoms_per_bcm = self.cached_atoms_per_barn_cm.as_ref().unwrap_or_else(|| {
            panic!("cached_atoms_per_barn_cm is None. Call calculate_macroscopic_xs first.")
        });

        // Collect per-element data needed by init_bremsstrahlung.
        // We need: (atom_density, Z, &dcs, &stopping_power_radiative, &n_electrons, &ionization_energy, mean_excitation_energy)

        // Deduplicate elements (multiple nuclides may share the same element)
        let mut seen: HashMap<usize, usize> = HashMap::new(); // element_index -> position in vecs
        let mut elem_atom_densities: Vec<f64> = Vec::new();
        let mut elem_indices: Vec<usize> = Vec::new();

        for (nuclide_name, i_element) in &self.element_indices {
            let i_element = *i_element;
            let atom_density = atoms_per_bcm.get(nuclide_name).copied().unwrap_or(0.0);

            if let Some(&pos) = seen.get(&i_element) {
                // Accumulate atom density for same element
                elem_atom_densities[pos] += atom_density;
            } else {
                let pos = elem_indices.len();
                seen.insert(i_element, pos);
                elem_atom_densities.push(atom_density);
                elem_indices.push(i_element);
            }
        }

        // Build element_data tuples referencing the photon interaction data
        let elements: Vec<std::sync::Arc<yamc_element::photon::PhotonInteraction>> = elem_indices
            .iter()
            .map(|&idx| {
                yamc_element::photon::get_element_by_index(idx)
                    .expect("Photon element not found in global cache")
            })
            .collect();

        let element_data: Vec<(f64, u32, &[Vec<f64>], &[f64], &[f64], &[f64], f64)> = elements
            .iter()
            .enumerate()
            .map(|(pos, elem)| {
                (
                    elem_atom_densities[pos],
                    elem.atomic_number,
                    elem.dcs.as_slice(),
                    elem.stopping_power_radiative.as_slice(),
                    elem.n_electrons.as_slice(),
                    elem.ionization_energy.as_slice(),
                    elem.mean_excitation_energy,
                )
            })
            .collect();

        // For the collision stopping power, we need per-element AWRs that match
        // the deduplicated element order. Use the AWR of the first nuclide for
        // each element (they differ only slightly for isotopes).
        let elem_awrs: Vec<f64> = {
            let mut awrs = Vec::with_capacity(elem_indices.len());
            for &i_element in &elem_indices {
                // Find first nuclide mapping to this element
                let awr = self
                    .element_indices
                    .iter()
                    .find(|(_, idx)| *idx == i_element)
                    .and_then(|(name, _)| self.nuclide_data.get(name))
                    .and_then(|n| n.atomic_weight_ratio)
                    .unwrap_or(1.0);
                awrs.push(awr);
            }
            awrs
        };

        self.ttb = Some(yamc_element::bremsstrahlung::init_bremsstrahlung(
            &ttb_e_grid,
            &ttb_k_grid,
            &element_data,
            &elem_awrs,
        ));
    }

    /// Each element's macroscopic total photon cross section (1/cm) at `energy`
    /// (eV), coherent scattering included, in element name order: what photon
    /// transport flies and collides by, for a query outside a run.
    ///
    /// Each element's data comes from the photon paths given to this material,
    /// or else from the configured photon library, and is loaded on first use.
    /// The neutron data is not needed, and the state transport prepares
    /// ([`init_photon_data`](Self::init_photon_data)) is left alone.
    ///
    /// # Errors
    /// An `energy` that is not positive or is outside an element's tabulated
    /// range, an element with no photon source or whose data cannot be read,
    /// a material with no density, or a total of zero.
    fn photon_totals_by_element(&mut self, energy: f64) -> Result<Vec<(String, f64)>, String> {
        use yamc_element::element::element_symbol_from_nuclide;
        use yamc_element::photon::get_or_load_element;

        if !(energy.is_finite() && energy > 0.0) {
            return Err(format!(
                "photon energy must be positive and finite, got {energy} eV"
            ));
        }
        // Summed in nuclide name order, so the sums do not depend on the map's.
        let nuclides: std::collections::BTreeMap<_, _> =
            self.get_atoms_per_barn_cm()?.into_iter().collect();
        let mut densities = std::collections::BTreeMap::<String, f64>::new();
        for (nuclide, density) in nuclides {
            *densities
                .entry(element_symbol_from_nuclide(&nuclide))
                .or_default() += density;
        }
        self.ensure_photon_data_paths();
        let missing: Vec<&str> = densities
            .keys()
            .filter(|element| !self.photon_data_paths.contains_key(*element))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            return Err(
                yamc_nuclide::config::Config::global().missing_photon_cross_sections(&missing)
            );
        }

        let log_e = energy.ln();
        let mut totals = Vec::with_capacity(densities.len());
        for (element, density) in densities {
            let data = get_or_load_element(&element, &self.photon_data_paths[&element])
                .map_err(|e| e.to_string())?;
            // The grid is ln(E). A value past its ends would be extrapolated.
            let (low, high) = (data.energy[0], data.energy[data.energy.len() - 1]);
            const ROUNDING: f64 = 1e-9;
            if log_e < low - ROUNDING || log_e > high + ROUNDING {
                return Err(format!(
                    "photon energy {energy:e} eV is outside the {element} data, which runs from \
                     {:.3e} to {:.3e} eV",
                    low.exp(),
                    high.exp()
                ));
            }
            let total = density * data.calculate_xs_ln(energy, log_e).total;
            totals.push((element, total));
        }
        if totals.iter().map(|(_, total)| total).sum::<f64>() > 0.0 {
            Ok(totals)
        } else {
            Err("the material's total photon cross section is zero, so photons do not collide in it"
                .to_string())
        }
    }

    /// The photon mean free path in cm at `energy` (eV): one over the total
    /// macroscopic photon cross section.
    ///
    /// Loads the elements' photon data on first use; neutron data is not
    /// needed. Fails for an energy outside the data or an element with none.
    pub fn mean_free_path_photon(&mut self, energy: f64) -> Result<f64, String> {
        let totals = self.photon_totals_by_element(energy)?;
        Ok(1.0 / totals.iter().map(|(_, total)| total).sum::<f64>())
    }

    /// Sample the distance in cm a photon of `energy` (eV) flies to its next
    /// collision. Loads and fails as [`Self::mean_free_path_photon`] does.
    pub fn sample_distance_to_collision_photon<R: rand::Rng + ?Sized>(
        &mut self,
        energy: f64,
        rng: &mut R,
    ) -> Result<f64, String> {
        // 1 - xi is never zero, so the distance is finite.
        let xi: f64 = rng.random_range(0.0..1.0);
        Ok(-(1.0 - xi).ln() * self.mean_free_path_photon(energy)?)
    }

    /// Sample the symbol of the element a photon of `energy` (eV) collides
    /// with, each weighted by its macroscopic total cross section. Loads and
    /// fails as [`Self::mean_free_path_photon`] does.
    ///
    /// Transport uses [`Self::sample_element`], which reads the cross sections
    /// the flight already evaluated.
    pub fn sample_interacting_element_photon<R: rand::Rng + ?Sized>(
        &mut self,
        energy: f64,
        rng: &mut R,
    ) -> Result<String, String> {
        let mut totals = self.photon_totals_by_element(energy)?;
        let sum: f64 = totals.iter().map(|(_, total)| total).sum();
        let cutoff = rng.random_range(0.0..sum);
        let mut reached = 0.0;
        let chosen = totals
            .iter()
            .position(|(_, total)| {
                reached += total;
                reached > cutoff
            })
            .unwrap_or(totals.len() - 1); // rounding in the running sum
        Ok(totals.swap_remove(chosen).0)
    }

    /// Compute macroscopic photon cross sections at the given energy.
    ///
    /// Sums `atom_density * micro_xs` over the material's elements, each
    /// element's microscopic cross sections by log-log interpolation.
    ///
    /// # Arguments
    /// * `energy` - Photon energy in eV.
    ///
    /// # Returns
    /// `MacroPhotonXS` with total, coherent, incoherent, photoelectric, and
    /// pair production macroscopic cross sections in 1/cm (barn-cm units).
    #[inline]
    pub fn calculate_photon_xs(&self, energy: f64) -> MacroPhotonXS {
        self.sum_photon_xs(energy, |_| {})
    }

    /// [`calculate_photon_xs`](Self::calculate_photon_xs) through `cache`:
    /// the cached values when `cache` holds this material at this energy,
    /// otherwise a fresh evaluation that also leaves every element's
    /// microscopic cross sections in `cache` for the collision to sample the
    /// element and the reaction from.
    #[inline]
    pub fn cached_photon_xs(&self, energy: f64, cache: &mut PhotonXsCache) -> MacroPhotonXS {
        if cache.holds(self, energy) {
            return cache.macro_xs;
        }
        cache.micro.clear();
        let macro_xs = self.sum_photon_xs(energy, |micro| cache.micro.push(micro));
        cache.material = address(self);
        cache.energy = energy;
        cache.macro_xs = macro_xs;
        macro_xs
    }

    /// The macroscopic photon cross sections at `energy`, handing each
    /// element's microscopic ones to `each` in element order.
    #[inline]
    fn sum_photon_xs(
        &self,
        energy: f64,
        mut each: impl FnMut(yamc_element::photon::ElementMicroXS),
    ) -> MacroPhotonXS {
        debug_assert_eq!(
            self.cached_element_atom_densities.len(),
            self.cached_elements.len(),
            "cached_element_atom_densities not built; call calculate_macroscopic_xs first"
        );

        let mut macro_xs = MacroPhotonXS::default();
        let log_e = energy.ln();

        for (idx, (_name, element)) in self.cached_elements.iter().enumerate() {
            let micro = element.calculate_xs_ln(energy, log_e);
            let atom_density = self.cached_element_atom_densities[idx];

            macro_xs.total += atom_density * micro.total;
            macro_xs.coherent += atom_density * micro.coherent;
            macro_xs.incoherent += atom_density * micro.incoherent;
            macro_xs.photoelectric += atom_density * micro.photoelectric;
            macro_xs.pair_production += atom_density * micro.pair_production;
            macro_xs.heating += atom_density * micro.heating;
            each(micro);
        }

        macro_xs
    }

    /// Sample which element a photon interacts with.
    ///
    /// Uses cumulative macroscopic XS as weights:
    /// `prob += atom_density * micro.total`, stops when `prob > cutoff`.
    ///
    /// # Arguments
    /// * `macro_xs_total` - Total macroscopic photon XS (from `cached_photon_xs`).
    /// * `cache` - The cache `cached_photon_xs` filled for this material at
    ///   the photon's energy; the elements' totals are read from it.
    /// * `rng` - Random number generator.
    ///
    /// # Returns
    /// The sampled element and its microscopic cross sections.
    pub fn sample_element<'m, 'c, R: rand::Rng + ?Sized>(
        &'m self,
        macro_xs_total: f64,
        cache: &'c PhotonXsCache,
        rng: &mut R,
    ) -> (
        &'m PhotonInteraction,
        &'c yamc_element::photon::ElementMicroXS,
    ) {
        debug_assert!(
            cache.material == address(self) && cache.micro.len() == self.cached_elements.len(),
            "sample_element needs the cache cached_photon_xs filled for this material"
        );
        let cutoff = rng.random_range(0.0..macro_xs_total);

        let mut prob = 0.0;
        for (idx, micro) in cache.micro.iter().enumerate() {
            prob += self.cached_element_atom_densities[idx] * micro.total;
            if prob > cutoff {
                return (&self.cached_elements[idx].1, micro);
            }
        }

        // Fallback: return last element (shouldn't happen unless rounding)
        let element = &self
            .cached_elements
            .last()
            .expect("cached_elements is empty -- call init_photon_data first")
            .1;
        let micro = cache
            .micro
            .last()
            .expect("the cache holds one entry per element");
        (element, micro)
    }
}

/// One photon's cross sections at its current energy in its current
/// material: the macroscopic ones its flight is sampled against and each
/// element's microscopic ones, which its collision samples the element and
/// the reaction from. Filled by [`Material::cached_photon_xs`] and valid while
/// the photon keeps that energy in that material, so the collision, a
/// Woodcock fictitious collision, or a return to the material at the same
/// energy reads them instead of interpolating every element again. Holds no
/// borrow: the material is remembered by address only, to tell whether the
/// cached values are its own, so each rayon worker can keep one for its run.
#[derive(Debug)]
pub struct PhotonXsCache {
    material: usize,
    energy: f64,
    macro_xs: MacroPhotonXS,
    micro: Vec<yamc_element::photon::ElementMicroXS>,
}

impl Default for PhotonXsCache {
    fn default() -> Self {
        Self {
            // No material lives at address 0.
            material: 0,
            // NaN equals no energy, so a new cache holds nothing.
            energy: f64::NAN,
            macro_xs: MacroPhotonXS::default(),
            micro: Vec::new(),
        }
    }
}

impl PhotonXsCache {
    /// Whether the cache holds `material`'s cross sections at `energy`.
    #[inline]
    fn holds(&self, material: &Material, energy: f64) -> bool {
        self.energy == energy && self.material == address(material)
    }
}

/// A material's address, its identity for [`PhotonXsCache`].
#[inline]
fn address(material: &Material) -> usize {
    material as *const Material as usize
}
