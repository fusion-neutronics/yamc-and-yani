/// Energy filter for tallies - filters events based on particle energy
/// Energy bins are defined by bin edges [E0, E1, E2, ..., En]
/// This creates bins: [E0, E1), [E1, E2), ..., [En-1, En]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EnergyFilter {
    /// Energy bin boundaries in eV, must be in ascending order
    /// For n boundaries, creates n-1 bins
    pub bins: Vec<f64>,
}

impl EnergyFilter {
    /// Create a new EnergyFilter with the given bin boundaries
    ///
    /// # Arguments
    /// * `bins` - Energy bin boundaries in eV, must be in ascending order
    ///
    /// # Returns
    /// A new EnergyFilter
    ///
    /// # Panics
    /// Panics where [`EnergyFilter::try_new`] refuses the bins
    pub fn new(bins: Vec<f64>) -> Self {
        Self::try_new(bins).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`EnergyFilter::new`] for boundaries a user gave.
    ///
    /// # Errors
    /// If there are fewer than 2 boundaries, or they do not strictly ascend
    /// (a NaN never does).
    pub fn try_new(bins: Vec<f64>) -> Result<Self, String> {
        if bins.len() < 2 {
            return Err("energy_bins requires at least 2 boundaries".into());
        }
        if !bins.is_sorted_by(|a, b| a < b) {
            return Err("energy_bins must be in strictly ascending order".into());
        }
        Ok(Self { bins })
    }

    /// Create an EnergyFilter from a named group structure
    ///
    /// # Arguments
    /// * `name` - Name of the group structure (e.g., "VITAMIN-J-175")
    ///
    /// # Returns
    /// * `Ok(EnergyFilter)` - Filter with boundaries from the named structure
    /// * `Err(String)` - Error if structure name is not recognized
    ///
    /// # Example
    /// ```
    /// use yamc_tallies::filter::energy::EnergyFilter;
    ///
    /// let filter = EnergyFilter::from_group_structure("VITAMIN-J-175").unwrap();
    /// assert_eq!(filter.num_bins(), 175);
    /// ```
    pub fn from_group_structure(name: &str) -> Result<Self, String> {
        use yamc_nuclide::group_structures::get_group_structure;

        let boundaries = get_group_structure(name)?;
        Ok(Self::new(boundaries.to_vec()))
    }

    /// Get the bin index for a given energy
    ///
    /// # Arguments
    /// * `energy` - The particle energy in eV
    ///
    /// # Returns
    /// `Some(bin_index)` if the energy falls within the filter range, `None` otherwise
    ///
    /// # Bin Convention
    /// Uses the following convention:
    /// - First bin: [E0, E1] (includes both boundaries)
    /// - Other bins: (Ei-1, Ei] (excludes lower, includes upper)
    /// - E < E0 or E > En is outside
    pub fn get_bin(&self, energy: f64) -> Option<usize> {
        // Energy must be >= first bin and <= last bin
        if energy < self.bins[0] || energy > *self.bins.last().unwrap() {
            return None;
        }

        // Binary search for the bin
        // We want to find i such that bins[i] < energy <= bins[i+1]
        // Exception: first bin includes energy == bins[0]
        let result = self.bins.binary_search_by(|&bin| {
            if bin < energy {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        });

        match result {
            Ok(i) => Some(i),
            Err(i) => {
                if i > 0 && i < self.bins.len() {
                    Some(i - 1)
                } else if i == 0 {
                    // Handle E == bins[0] case: should go to bin 0
                    Some(0)
                } else {
                    None
                }
            }
        }
    }

    /// Check if this filter matches a given energy (returns true if energy is in range)
    ///
    /// # Arguments
    /// * `energy` - The particle energy in eV to check
    ///
    /// # Returns
    /// `true` if the energy falls within any bin of this filter
    pub fn matches(&self, energy: f64) -> bool {
        self.get_bin(energy).is_some()
    }

    /// Get the number of energy bins
    pub fn num_bins(&self) -> usize {
        self.bins.len() - 1
    }
}
