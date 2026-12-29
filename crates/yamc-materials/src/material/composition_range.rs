//! A composition fraction the user gives as a range rather than a number.
//!
//! The material itself is built at the middle of every range. What a range
//! moves is kept as a direction: one nuclide map, the change in the nominal
//! fractions per unit of the ranged fraction. The balance, the largest
//! component without a range, takes up the change, so the fractions keep their
//! sum and every other component the value it was given.

use super::*;

/// One component of a composition as the user gave it.
pub struct CompositionEntry {
    /// The composition key: an element, a nuclide or a formula.
    pub key: String,
    /// Its fraction, the middle of `range` when it has one.
    pub fraction: f64,
    /// Its limits, when it was given as a range.
    pub range: Option<(f64, f64)>,
    /// What it expands to at `fraction`.
    pub nuclides: HashMap<String, f64>,
}

/// A component given as a range, and what moves with it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CompositionRange {
    /// The composition key as the user wrote it.
    pub key: String,
    pub low: f64,
    pub high: f64,
    /// The component whose fraction falls as this one's rises.
    pub balance: String,
    /// Nuclide -> change in its fraction per unit change of this component's.
    change: HashMap<String, f64>,
}

impl CompositionRange {
    /// The middle of the range, which the material is built at.
    pub fn nominal(&self) -> f64 {
        0.5 * (self.low + self.high)
    }

    /// The ranges among `entries`, each balanced by the largest entry without
    /// one. Errors when nothing can balance them, or when the balance would run
    /// out with every range at its top.
    pub fn of(entries: &[CompositionEntry]) -> Result<Vec<Self>, String> {
        let ranged: Vec<(&CompositionEntry, (f64, f64))> =
            entries.iter().filter_map(|e| Some((e, e.range?))).collect();
        if ranged.is_empty() {
            return Ok(Vec::new());
        }
        // The first of equals, so the choice follows the order as written.
        let balance = entries
            .iter()
            .filter(|e| e.range.is_none())
            .reduce(|best, e| if e.fraction > best.fraction { e } else { best })
            .ok_or(
                "every component is given as a Range, so none is left to balance them; give the \
                 main component as a number",
            )?;
        let rise: f64 = ranged.iter().map(|(e, (_, high))| high - e.fraction).sum();
        // A rounding of the sum is not a shortfall.
        if rise > balance.fraction * (1.0 + 1e-9) {
            return Err(format!(
                "with every Range at its top the fractions rise by {rise:.6}, more than the \
                 {:.6} of '{}', the component that balances them",
                balance.fraction, balance.key
            ));
        }
        Ok(ranged
            .into_iter()
            .map(|(e, (low, high))| {
                let mut change: HashMap<String, f64> = HashMap::new();
                for (entry, sign) in [(e, 1.0), (balance, -1.0)] {
                    for (nuclide, value) in &entry.nuclides {
                        *change.entry(nuclide.clone()).or_default() +=
                            sign * value / entry.fraction;
                    }
                }
                Self {
                    key: e.key.clone(),
                    low,
                    high,
                    balance: balance.key.clone(),
                    change,
                }
            })
            .collect())
    }
}

impl Material {
    /// The components given as ranges, in the order they were given. Empty on
    /// a material derived from another, whose composition is a result.
    pub fn composition_ranges(&self) -> &[CompositionRange] {
        &self.composition_ranges
    }

    /// Say which of this material's fractions were given as ranges, the
    /// material holding the middle of each.
    pub fn set_composition_ranges(&mut self, ranges: Vec<CompositionRange>) {
        self.composition_ranges = ranges;
    }

    /// Make this the material of `densities` [atoms/barn-cm], a composition
    /// with no ranges, keeping everything else set on it.
    pub fn set_atoms_per_barn_cm(&mut self, densities: HashMap<String, f64>) {
        self.nuclides = densities;
        self.density_units = DensityUnits::Sum;
        self.fraction_type = FractionType::Atom;
        self.density = None;
        self.composition_ranges = Vec::new();
        self.invalidate_xs_cache();
    }

    /// The atom densities [atoms/barn-cm] with each ranged component at
    /// `fractions`, in the order of [`Self::composition_ranges`]. The density
    /// is the material's own whatever the fractions.
    pub fn atoms_per_barn_cm_at(&self, fractions: &[f64]) -> Result<HashMap<String, f64>, String> {
        let mut nuclides = self.nuclides.clone();
        for (range, fraction) in self.composition_ranges.iter().zip(fractions) {
            let step = fraction - range.nominal();
            for (nuclide, change) in &range.change {
                *nuclides.entry(nuclide.clone()).or_default() += step * change;
            }
        }
        // A balance used up exactly can round to just below zero.
        nuclides.values_mut().for_each(|v| *v = v.max(0.0));
        Material::new(
            nuclides,
            self.fraction_type.as_str(),
            self.density_units.as_str(),
            self.density,
        )?
        .get_atoms_per_barn_cm()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(key: &str, fraction: f64, range: Option<(f64, f64)>) -> CompositionEntry {
        CompositionEntry {
            key: key.to_string(),
            fraction,
            range,
            nuclides: HashMap::from([(key.to_string(), fraction)]),
        }
    }

    fn steel(fraction_type: &str) -> Material {
        let entries = [
            entry("Cr52", 0.09, None),
            entry("Fe56", 0.88, None),
            entry("W184", 0.025, Some((0.02, 0.03))),
            entry("Co59", 0.005, Some((0.0, 0.01))),
        ];
        let nuclides = entries.iter().map(|e| (e.key.clone(), e.fraction));
        let mut m = Material::new(nuclides.collect(), fraction_type, "g/cm3", Some(7.8)).unwrap();
        m.set_composition_ranges(CompositionRange::of(&entries).unwrap());
        m
    }

    /// Moving a range is the same as writing the composition out by hand with
    /// the balance adjusted, in either kind of fraction.
    #[test]
    fn a_range_moves_its_component_against_the_balance() {
        for kind in ["mass", "atom"] {
            let m = steel(kind);
            assert_eq!(m.composition_ranges()[0].balance, "Fe56");
            let by_hand = [
                ("Cr52", 0.09),
                ("Fe56", 0.87),
                ("W184", 0.03),
                ("Co59", 0.01),
            ];
            let want = Material::new(
                by_hand.iter().map(|(n, v)| (n.to_string(), *v)).collect(),
                kind,
                "g/cm3",
                Some(7.8),
            )
            .unwrap()
            .get_atoms_per_barn_cm()
            .unwrap();
            let got = m.atoms_per_barn_cm_at(&[0.03, 0.01]).unwrap();
            for (nuclide, want) in want {
                assert!(
                    (got[&nuclide] / want - 1.0).abs() < 1e-12,
                    "{kind} {nuclide}"
                );
            }
            let absent = m.atoms_per_barn_cm_at(&[0.025, 0.0]).unwrap();
            assert!(absent["Co59"].abs() < 1e-18);
        }
    }

    #[test]
    fn ranges_nothing_can_balance_are_refused() {
        let all = [entry("Fe56", 0.5, Some((0.4, 0.6)))];
        assert!(CompositionRange::of(&all)
            .unwrap_err()
            .contains("every component"));
        let short = [
            entry("Fe56", 0.1, None),
            entry("W184", 0.5, Some((0.2, 0.8))),
        ];
        assert!(CompositionRange::of(&short).unwrap_err().contains("'Fe56'"));
    }

    /// A derived material's composition is a result, so it carries no ranges;
    /// a saved one is still the user's.
    #[test]
    fn ranges_survive_a_save_but_not_a_derivation() {
        let m = steel("mass");
        assert!(m.to_sum_mode().unwrap().composition_ranges().is_empty());
        let ranges = m.composition_ranges().to_vec();
        let back = Material::try_from(MaterialSerde::from(m)).unwrap();
        assert_eq!(back.composition_ranges(), ranges);
    }
}
