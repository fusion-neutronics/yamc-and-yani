//! The statistics of each voxel's sums over energy and parent nuclide bins.
//!
//! One history scores several bins of a voxel, so the error of their sum is
//! not found from the errors of the bins. Every history's sums are therefore
//! followed beside its bins: per voxel, each parent nuclide over all energies,
//! each energy over all parents, and all of both. That grows with the number
//! of bins, where a covariance grows with its square.

use crate::welford::WelfordBin;
use rustc_hash::FxHashMap;

/// The innermost axes of a mesh tally's bins, `parent -> energy -> mesh`, and
/// the sums each voxel has over the first two. The sums are laid out as the
/// bins are: whole blocks of those axes, each `sum -> mesh`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshSumAxes {
    parents: usize,
    energies: usize,
    voxels: usize,
}

impl MeshSumAxes {
    /// `None` when there is nothing to sum: one parent and one energy bin.
    pub fn new(parents: usize, energies: usize, voxels: usize) -> Option<Self> {
        (parents * energies > 1).then_some(Self {
            parents,
            energies,
            voxels,
        })
    }

    /// Bins in one block of the three axes.
    fn block(&self) -> usize {
        self.parents * self.energies * self.voxels
    }

    /// Sums per voxel and block.
    pub fn per_voxel(&self) -> usize {
        match (self.parents, self.energies) {
            (1, _) | (_, 1) => 1,
            (p, e) => p + e + 1,
        }
    }

    /// The sums of a tally of `bins` bins.
    pub fn len(&self, bins: usize) -> usize {
        bins / self.block() * self.per_voxel() * self.voxels
    }

    /// Which of a voxel's sums is the one over the axes left `None`; `None`
    /// when that is a single bin.
    pub fn sum(&self, parent: Option<usize>, energy: Option<usize>) -> Option<usize> {
        match (parent, energy) {
            _ if self.per_voxel() == 1 => {
                let summed = if self.parents == 1 { energy } else { parent };
                summed.is_none().then_some(0)
            }
            (Some(p), None) => Some(p),
            (None, Some(e)) => Some(self.parents + e),
            (None, None) => Some(self.parents + self.energies),
            (Some(_), Some(_)) => None,
        }
    }

    /// The index of voxel 0 of `sum` in the block holding `bin`.
    pub fn index(&self, bin: usize, sum: usize) -> usize {
        (bin / self.block() * self.per_voxel() + sum) * self.voxels
    }

    /// The indices of a voxel's sums, for the first parent and energy bin of
    /// the voxel; `None` for its other bins.
    pub fn of_first_bin(&self, bin: usize) -> Option<impl Iterator<Item = usize> + Clone> {
        let voxel = bin % self.block();
        let start = self.index(bin, 0) + voxel;
        (voxel < self.voxels).then(|| (0..self.per_voxel()).map(move |s| start + s * self.voxels))
    }

    /// Call `add` with every sum that `bin` is part of.
    #[inline]
    fn each(&self, bin: usize, mut add: impl FnMut(usize)) {
        let voxel = bin % self.voxels;
        if self.per_voxel() == 1 {
            return add(self.index(bin, 0) + voxel);
        }
        let row = bin % self.block() / self.voxels;
        let (p, e) = (row / self.energies, row % self.energies);
        for sum in [p, self.parents + e, self.parents + self.energies] {
            add(self.index(bin, sum) + voxel);
        }
    }

    /// The mean of every sum, from the bins' means.
    pub fn means(&self, bins: &[f64]) -> Vec<f64> {
        let mut sums = vec![0.0; self.len(bins.len())];
        for (bin, mean) in bins.iter().enumerate() {
            self.each(bin, |sum| sums[sum] += mean);
        }
        sums
    }
}

/// Sums of squared deviations of the sums' per-history scores, the companion
/// of the bins' `m2`. Their means are the sums of the bins' means.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshSums {
    pub axes: MeshSumAxes,
    pub m2: Vec<f64>,
}

/// One worker's statistics of the sums, and the history in progress.
#[derive(Debug)]
pub struct MeshSumWorker {
    pub axes: MeshSumAxes,
    pub welford: Vec<WelfordBin>,
    scratch: FxHashMap<u32, f64>,
}

impl MeshSumWorker {
    pub fn new(axes: MeshSumAxes, bins: usize) -> Self {
        Self {
            axes,
            welford: vec![WelfordBin::ZERO; axes.len(bins)],
            scratch: FxHashMap::default(),
        }
    }

    /// Fold in one history's score of each bin it touched.
    pub fn record(&mut self, scores: &FxHashMap<u32, f64>) {
        for (&bin, &x) in scores {
            self.axes.each(bin as usize, |sum| {
                *self.scratch.entry(sum as u32).or_insert(0.0) += x;
            });
        }
        for (sum, x) in self.scratch.drain() {
            self.welford[sum as usize].update(x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every sum is that of the bins it names, in every block.
    #[test]
    fn sums_cover_their_bins() {
        for (p, e) in [(1, 3), (4, 1), (2, 3)] {
            let (v, blocks) = (5, 2);
            let axes = MeshSumAxes::new(p, e, v).unwrap();
            let bins: Vec<f64> = (0..blocks * p * e * v).map(|i| (i * i) as f64).collect();
            let means = axes.means(&bins);
            assert_eq!(means.len(), blocks * axes.per_voxel() * v);
            let range = |bin: Option<usize>, n| bin.map_or(0..n, |i| i..i + 1);
            let choices = |n| (0..n).map(Some).chain([None]);
            for block in 0..blocks {
                let start = block * p * e * v;
                for (parent, energy) in choices(p).flat_map(|p| choices(e).map(move |e| (p, e))) {
                    let Some(sum) = axes.sum(parent, energy) else {
                        assert_eq!(range(parent, p).len() * range(energy, e).len(), 1);
                        continue;
                    };
                    for voxel in 0..v {
                        let want: f64 = range(parent, p)
                            .flat_map(|p| range(energy, e).map(move |e| (p, e)))
                            .map(|(i, j)| bins[start + (i * e + j) * v + voxel])
                            .sum();
                        assert_eq!(means[axes.index(start, sum) + voxel], want);
                    }
                }
            }
        }
        assert!(MeshSumAxes::new(1, 1, 9).is_none());
    }
}
