use super::*;

impl OverlayXsData {
    /// Look up microscopic neutron cross section for a nuclide/MT at given energy.
    /// Interpolates linearly. Returns barns.
    pub fn lookup_neutron(&self, nuclide: &str, mt: i32, energy: f64) -> f64 {
        let xs_vec = match self.micro_xs.get(nuclide).and_then(|m| m.get(&mt)) {
            Some(v) => v,
            None => return 0.0,
        };
        if self.energy_grid.len() < 2 || xs_vec.len() != self.energy_grid.len() {
            return 0.0;
        }
        let (i, f) = self.log_grid.locate(&self.energy_grid, energy);
        match xs_vec.get(i + 1) {
            Some(high) => xs_vec[i] + f * (high - xs_vec[i]),
            None => xs_vec[i],
        }
    }

    /// Look up microscopic photon cross sections for a nuclide at given energy.
    /// Returns the full ElementMicroXS struct (coherent, incoherent, photoelectric,
    /// pair production, heating) in barns.
    pub fn lookup_photon(
        &self,
        nuclide: &str,
        energy: f64,
    ) -> Option<yamc_element::photon::ElementMicroXS> {
        self.photon_elements
            .get(nuclide)
            .map(|elem| elem.calculate_xs(energy))
    }

    /// Per-nuclide number density (atoms / barn-cm) to weight the microscopic
    /// XS by. Returns `1.0` for any nuclide without a stored density, so a
    /// unit-density nuclide overlay (empty `densities`) scores bare barns.
    pub fn density(&self, nuclide: &str) -> f64 {
        self.densities.get(nuclide).copied().unwrap_or(1.0)
    }

    /// The overlay's own nuclide list (stable order). Used by the combined
    /// material-response path, where `Tally::nuclides` is just `[Total]`.
    pub fn nuclide_names(&self) -> &[String] {
        &self.nuclide_names
    }

    /// Whether this overlay collapses to a single combined macroscopic bin
    /// (material response) vs one bin per nuclide (unit-density overlay).
    pub fn combine(&self) -> bool {
        self.combine
    }
}
