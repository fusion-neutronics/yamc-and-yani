//! Picking one of many by weight in constant time.

/// Build Vose alias tables for O(1) weighted sampling over `weights`.
///
/// `weights` are normalized internally (only their relative values matter), so
/// callers may pass unnormalized probabilities. Returns `(alias, prob_scaled)`
/// indexed by bin. Callers must ensure `weights` is non-empty with a positive
/// sum.
///
/// Vose's improvement to Walker's alias method:
/// - Walker, A.J. (1977). "An Efficient Method for Generating Discrete Random
///   Variables with General Distributions", ACM TOMS 3(3), 253-256.
/// - Vose, M.D. (1991). "A Linear Algorithm for Generating Random Numbers with
///   a Given Distribution", IEEE Trans. Softw. Eng. 17(9), 972-975.
pub fn build_alias_tables(weights: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let n = weights.len();
    let total: f64 = weights.iter().sum();
    // Normalize and scale by n.
    let scaled: Vec<f64> = weights.iter().map(|&p| p / total * n as f64).collect();

    let mut alias = vec![0usize; n];
    let mut prob_scaled = scaled.clone();

    // Separate into small and large based on the 1.0 threshold.
    let mut small: Vec<usize> = Vec::new();
    let mut large: Vec<usize> = Vec::new();
    for (i, &p) in scaled.iter().enumerate() {
        if p < 1.0 {
            small.push(i);
        } else {
            large.push(i);
        }
    }

    while let (Some(j), Some(k)) = (small.pop(), large.pop()) {
        alias[j] = k;
        prob_scaled[k] += prob_scaled[j] - 1.0;
        if prob_scaled[k] < 1.0 {
            small.push(k);
        } else {
            large.push(k);
        }
    }

    (alias, prob_scaled)
}

/// Picks an index with a chance in proportion to its weight, with one look-up
/// however many there are: the tables of [`build_alias_tables`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AliasTable {
    keep: Vec<f64>,
    other: Vec<u32>,
}

impl AliasTable {
    /// The table for `weights`, whose sum must be positive unless there are none.
    /// Only their relative values matter.
    pub fn new(weights: &[f64]) -> Self {
        let (alias, keep) = build_alias_tables(weights);
        AliasTable {
            keep,
            other: alias.into_iter().map(|i| i as u32).collect(),
        }
    }

    /// The index at `u`, evenly distributed over 0 to 1. The table must not be
    /// empty.
    #[inline]
    pub fn pick(&self, u: f64) -> usize {
        let place = u * self.keep.len() as f64;
        let column = (place as usize).min(self.keep.len() - 1);
        if place - (column as f64) < self.keep[column] {
            column
        } else {
            self.other[column] as usize
        }
    }

    /// The part of its column each index keeps.
    pub fn keep(&self) -> &[f64] {
        &self.keep
    }

    /// The index that has the rest of the column.
    pub fn other(&self) -> &[u32] {
        &self.other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The widths each index has over all columns add up to its weight.
    #[test]
    fn columns_share_out_the_weights() {
        for weights in [
            vec![2.0],
            vec![1.0, 1.0, 1.0],
            vec![0.0, 5.0, 0.0, 1.0],
            (1..200).map(|i| 1.0 / f64::from(i)).collect(),
        ] {
            let table = AliasTable::new(&weights);
            let mut widths = vec![0.0; weights.len()];
            for (i, (&keep, &other)) in table.keep.iter().zip(&table.other).enumerate() {
                widths[i] += keep.min(1.0);
                widths[other as usize] += (1.0 - keep).max(0.0);
            }
            let mean = weights.iter().sum::<f64>() / weights.len() as f64;
            for (width, weight) in widths.iter().zip(&weights) {
                assert!((width - weight / mean).abs() < 1e-11, "{width} {weight}");
            }
        }
    }

    #[test]
    fn an_even_sweep_picks_by_weight() {
        let weights = [0.1, 0.0, 0.6, 0.3];
        let table = AliasTable::new(&weights);
        const N: usize = 100_000;
        let mut counts = [0usize; 4];
        for k in 0..N {
            counts[table.pick((k as f64 + 0.5) / N as f64)] += 1;
        }
        for (count, weight) in counts.iter().zip(weights) {
            assert!(
                (*count as f64 / N as f64 - weight).abs() < 1e-4,
                "{counts:?}"
            );
        }
    }
}
