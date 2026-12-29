use super::*;

impl Tally {
    /// Standard and relative error in each voxel of `score` summed over the
    /// parent and energy bins left `None`, of `result` or the tally's last run.
    pub fn mesh_sum_errors(
        &self,
        result: Option<&crate::TallyResult>,
        score: usize,
        parent: Option<usize>,
        energy: Option<usize>,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let range = |bin: Option<usize>, count| bin.map_or(0..count, |i| i..i + 1);
        let mut offsets = Vec::new();
        for p in range(parent, self.num_parent_nuclide_bins()) {
            for e in range(energy, self.num_energy_bins()) {
                offsets.push(
                    self.get_bin_index_7d(score, 0, 0, 0, p, e, 0)
                        .ok_or("mesh sum bin index out of range")?,
                );
            }
        }
        let live;
        let (means, m2, sums, histories) = match result {
            Some(r) => (&r.mean, &r.m2, &r.mesh_sums, r.n_histories),
            None => {
                live = (self.get_mean(), self.get_m2(), self.get_mesh_sums());
                (&live.0, &live.1, &live.2, self.get_n_histories())
            }
        };
        let voxels = self.num_mesh_bins();
        // One bin has its own spread, several that of their sum.
        let m2 = if let [bin] = offsets[..] {
            m2.get(bin..bin + voxels)
        } else {
            let sums = sums.as_ref().ok_or(MISSING_MESH_SUMS)?;
            let sum = sums.axes.sum(parent, energy).ok_or("no such mesh sum")?;
            let start = sums.axes.index(offsets[0], sum);
            sums.m2.get(start..start + voxels)
        };
        let m2 = m2
            .filter(|_| means.len() == self.num_bins())
            .ok_or("the result does not match the tally's bins")?;
        if histories < 2 {
            return Err("a mesh uncertainty needs at least two histories".into());
        }
        let n = histories as f64;
        let scale = result.map_or(&[][..], |r| r.normalisation.scale.as_slice());
        Ok(m2
            .iter()
            .enumerate()
            .map(|(voxel, m2)| {
                let mean = offsets.iter().map(|i| means[i + voxel]).sum::<f64>();
                let error = (m2 / ((n - 1.0) * n)).max(0.0).sqrt();
                // At fixed score and voxel all parent/energy bins share a scale.
                let factor = match scale {
                    [] => 1.0,
                    [s] => *s,
                    _ => scale[offsets[0] + voxel],
                };
                let relative = if mean == 0.0 { 0.0 } else { error / mean.abs() };
                (error * factor.abs(), relative)
            })
            .unzip())
    }

    /// Extract a 2D slice of mesh tally data for a given basis plane.
    ///
    /// Returns a 2D grid where `values_2d[row][col]` contains the tally value
    /// at that voxel in the slice.
    ///
    /// Basis planes:
    /// - "xy": fixed z, x horizontal (cols), y vertical (rows)
    /// - "xz": fixed y, x horizontal (cols), z vertical (rows)
    /// - "yz": fixed x, y horizontal (cols), z vertical (rows)
    ///
    /// # Arguments
    /// * `basis` - The slice plane: "xy", "xz", or "yz" str
    /// * `slice_coord` - Position along the fixed axis (if None, uses mesh center) float
    /// * `score_index` - Which score to extract (0-indexed) int
    /// * `energy_index` - Which energy bin (None = sum over all energy bins) int
    /// * `value_type` - "mean", "standard_deviation", or "relative_error" str
    ///
    /// # Returns
    /// Ok(values_2d) or Err with message
    pub fn extract_mesh_slice(
        &self,
        basis: &str,
        slice_coord: Option<f64>,
        score_index: usize,
        energy_index: Option<usize>,
        value_type: &str,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.extract_mesh_slice_from(
            None,
            basis,
            slice_coord,
            score_index,
            energy_index,
            value_type,
        )
    }

    /// Slice a finalized, possibly scaled result, or the tally's last run.
    pub fn extract_mesh_slice_from(
        &self,
        result: Option<&crate::TallyResult>,
        basis: &str,
        slice_coord: Option<f64>,
        score_index: usize,
        energy_index: Option<usize>,
        value_type: &str,
    ) -> Result<Vec<Vec<f64>>, String> {
        let bin = self.mesh_slice_bin(basis, slice_coord)?;

        // Reuse the multi-slice extractor (single slice) and reshape the
        // flat row-major buffer into the `Vec<Vec<f64>>` grid this
        // function's callers expect.
        let slices = self.extract_mesh_slices_from(
            result,
            basis,
            &[bin],
            score_index,
            energy_index,
            value_type,
        )?;
        let (_, flat) = slices
            .into_iter()
            .next()
            .ok_or("extract_mesh_slice produced no slice")?;

        let dim = self.slice_mesh()?.shape();
        let (_, h_size, _) = Self::slice_geometry(basis, dim)?;
        Ok(flat.chunks(h_size).map(<[f64]>::to_vec).collect())
    }

    /// The rectangular mesh slices are taken from.
    fn slice_mesh(&self) -> Result<&crate::RegularRectangularMesh, String> {
        self.get_mesh_filter()
            .ok_or("Tally has no MeshFilter")?
            .rectangular_mesh()
            .ok_or_else(|| "a mesh slice requires a rectangular mesh".to_string())
    }

    /// The bin a slice parallel to `basis` through `coord`, by default the middle
    /// of the mesh, takes along the axis normal to it.
    pub fn mesh_slice_bin(&self, basis: &str, coord: Option<f64>) -> Result<usize, String> {
        let mesh = self.slice_mesh()?;
        let (axis, _, _) = Self::slice_geometry(basis, mesh.shape())?;
        let (low, high) = (mesh.lower_left()[axis], mesh.upper_right()[axis]);
        let coord = coord.unwrap_or(0.5 * (low + high));
        if !(low..high).contains(&coord) {
            return Err(format!(
                "slice_coord {coord:.4} is outside mesh bounds [{low:.4}, {high:.4})"
            ));
        }
        let bin = ((coord - low) / mesh.width()[axis]).floor() as usize;
        Ok(bin.min(mesh.shape()[axis] - 1))
    }

    /// Resolve the slice geometry for a basis plane: the fixed axis index
    /// (0=x, 1=y, 2=z) and the `(h_size, v_size)` of the resulting 2D grid.
    fn slice_geometry(basis: &str, dim: [usize; 3]) -> Result<(usize, usize, usize), String> {
        let [nx, ny, nz] = dim;
        match basis {
            "xy" => Ok((2, nx, ny)),
            "xz" => Ok((1, nx, nz)),
            "yz" => Ok((0, ny, nz)),
            _ => Err(format!(
                "Invalid basis '{basis}', must be 'xy', 'xz', or 'yz'"
            )),
        }
    }

    /// Extract multiple 2D slices from a mesh tally for the interactive viewer.
    ///
    /// Returns `Vec<(bin_index, flat_2d_row_major)>` where each slice is a flat
    /// `Vec<f64>` of length `h_size * v_size` in row-major order (v slow, h fast).
    /// Values come from the first cell, material, nuclide and parent-nuclide
    /// bin when the tally has more than one.
    pub fn extract_mesh_slices(
        &self,
        basis: &str,
        slice_indices: &[usize],
        score_index: usize,
        energy_index: Option<usize>,
        value_type: &str,
    ) -> Result<Vec<(usize, Vec<f64>)>, String> {
        self.extract_mesh_slices_from(
            None,
            basis,
            slice_indices,
            score_index,
            energy_index,
            value_type,
        )
    }

    /// The tally's own statistic a slice reads: `"mean"`,
    /// `"standard_deviation"` or `"relative_error"`.
    fn slice_values(
        &self,
        result: Option<&crate::TallyResult>,
        value_type: &str,
    ) -> Result<Vec<f64>, String> {
        match value_type {
            "mean" => Ok(result.map_or_else(|| self.get_mean(), |r| r.scaled(&r.mean))),
            "standard_deviation" => Ok(result.map_or_else(|| self.get_standard_deviation(), |r| r.scaled(&r.standard_deviation))),
            "relative_error" => Ok(result.map_or_else(|| self.get_rel_error(), |r| r.relative_error.clone())),
            _ => Err(format!(
                "Invalid value_type '{value_type}': value must be 'mean', 'standard_deviation', or 'relative_error'"
            )),
        }
    }

    fn extract_mesh_slices_from(
        &self,
        snapshot: Option<&crate::TallyResult>,
        basis: &str,
        slice_indices: &[usize],
        score_index: usize,
        energy_index: Option<usize>,
        value_type: &str,
    ) -> Result<Vec<(usize, Vec<f64>)>, String> {
        let mesh = self.slice_mesh()?;
        let dim = mesh.shape();

        let (fixed_axis, h_size, v_size) = Self::slice_geometry(basis, dim)?;

        let fixed_dim = dim[fixed_axis];

        // Validate score_index
        if score_index >= self.scores.len() {
            return Err(format!(
                "score_index {} out of range (tally has {} scores)",
                score_index,
                self.scores.len()
            ));
        }

        let num_energy_bins = self.num_energy_bins();
        let collapsed = energy_index.is_none()
            && num_energy_bins > 1
            && matches!(value_type, "standard_deviation" | "relative_error");
        let data = if collapsed {
            let (std, rel) = self.mesh_sum_errors(snapshot, score_index, Some(0), None)?;
            if value_type == "standard_deviation" {
                std
            } else {
                rel
            }
        } else {
            self.slice_values(snapshot, value_type)?
        };
        let num_bins = if collapsed {
            self.num_mesh_bins()
        } else {
            self.num_bins()
        };
        if data.len() != num_bins {
            return Err(format!(
                "slice data has {} values but the tally has {num_bins} bins",
                data.len()
            ));
        }

        let mut result = Vec::with_capacity(slice_indices.len());

        for &fixed_index in slice_indices {
            if fixed_index >= fixed_dim {
                return Err(format!(
                    "slice index {} out of range for {} axis (dimension {})",
                    fixed_index,
                    match basis {
                        "xy" => "z",
                        "xz" => "y",
                        "yz" => "x",
                        _ => "?",
                    },
                    fixed_dim
                ));
            }

            let mut flat = vec![0.0f64; h_size * v_size];

            for v in 0..v_size {
                for h in 0..h_size {
                    let (ix, iy, iz) = match basis {
                        "xy" => (h, v, fixed_index),
                        "xz" => (h, fixed_index, v),
                        "yz" => (fixed_index, h, v),
                        _ => unreachable!(),
                    };

                    // Share the mesh's own index mapping rather than
                    // open-coding `(iz * ny + iy) * nx + ix` here.
                    let mesh_bin = mesh.get_bin_from_indices([ix, iy, iz]);

                    let val = if collapsed {
                        data[mesh_bin]
                    } else if let Some(e_idx) = energy_index {
                        if e_idx >= num_energy_bins {
                            return Err(format!(
                                "energy_index {e_idx} out of range (tally has {num_energy_bins} energy bins)"
                            ));
                        }
                        let bin_idx = self
                            .get_bin_index_7d(score_index, 0, 0, 0, 0, e_idx, mesh_bin)
                            .ok_or("mesh slice bin index out of range")?;
                        data[bin_idx]
                    } else {
                        let mut sum = 0.0;
                        for e in 0..num_energy_bins {
                            let bin_idx = self
                                .get_bin_index_7d(score_index, 0, 0, 0, 0, e, mesh_bin)
                                .ok_or("mesh slice bin index out of range")?;
                            sum += data[bin_idx];
                        }
                        sum
                    };

                    flat[v * h_size + h] = val;
                }
            }

            result.push((fixed_index, flat));
        }

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use crate::filter::{mesh::MeshFilter, Filter};
    use crate::mesh::RegularRectangularMesh;
    use crate::welford::WelfordWorkerState;
    use crate::{EnergyFilter, FluxScore, ParentNuclideFilter, Score, Tally};

    /// Two energy bins by two voxels, finalized from the given histories, each
    /// `[(e0, v0), (e0, v1), (e1, v0), (e1, v1)]`.
    fn tally(histories: &[[f64; 4]]) -> Tally {
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        tally.filters = vec![
            Filter::Energy(EnergyFilter::new(vec![0.0, 1.0, 2.0])),
            Filter::Mesh(MeshFilter::new(RegularRectangularMesh::new(
                [0.0; 3],
                [2.0, 1.0, 1.0],
                [2, 1, 1],
            ))),
        ];
        assert_eq!(tally.num_bins(), 4);
        // Split between two workers, as a run's histories are.
        let worker = |histories: &[[f64; 4]]| {
            let mut state = WelfordWorkerState::new(&[4]).with_mesh_sums(&[tally.mesh_sum_axes()]);
            for h in histories {
                for (bin, &x) in h.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    state.add_contribution(0, bin, x);
                }
                state.finish_history();
            }
            state
        };
        let (a, b) = histories.split_at(histories.len() / 2);
        let mut stats = worker(a).combine(worker(b)).finalize();
        tally.install_finalized(stats.per_tally.remove(0));
        tally
    }

    /// The standard error of a voxel's sum over energy is that of the
    /// per-history sums, so correlated bins do not add in quadrature.
    #[test]
    fn the_error_of_a_sum_over_energy_counts_the_correlation() {
        // Voxel 0: the bins move together. Voxel 1: they cancel exactly.
        let histories = [
            [1.0, 1.0, 2.0, 3.0],
            [2.0, 3.0, 4.0, 1.0],
            [4.0, 2.0, 5.0, 2.0],
        ];
        let tally = tally(&histories);
        let (std, rel) = tally.mesh_sum_errors(None, 0, None, None).unwrap();
        let sums = [3.0, 6.0, 9.0];
        let mean = 6.0;
        let m2: f64 = sums.iter().map(|s: &f64| (s - mean).powi(2)).sum();
        let want = (m2 / (2.0 * 3.0)).sqrt();
        assert!((std[0] - want).abs() < 1e-12, "{std:?}");
        assert!((rel[0] - want / mean).abs() < 1e-12);
        assert!(std[1] < 1e-7, "{std:?}");

        // The slice with every energy bin summed shows the same numbers.
        let slice = tally
            .extract_mesh_slice("xy", None, 0, None, "standard_deviation")
            .unwrap();
        assert_eq!(slice, vec![std]);
        // One bin alone has its own error.
        let (one, _) = tally.mesh_sum_errors(None, 0, None, Some(1)).unwrap();
        let direct = tally
            .extract_mesh_slice("xy", None, 0, Some(1), "standard_deviation")
            .unwrap();
        assert!((one[0] - direct[0][0]).abs() < 1e-12);
    }

    #[test]
    fn a_sum_that_cannot_have_an_error_says_so() {
        let one_history = tally(&[[1.0; 4]]);
        let error = one_history.mesh_sum_errors(None, 0, None, None);
        assert!(error.unwrap_err().contains("two histories"));
    }

    /// Every choice of parent and energy bins, over two pooled runs, has the
    /// error of its own per-history sums.
    #[test]
    fn pooled_sums_over_any_axes_match_two_passes() {
        const HISTORIES: usize = 40;
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore); 2];
        tally.filters = vec![
            Filter::ParentNuclide(ParentNuclideFilter::new(vec!["Co60".into(), "Mn56".into()])),
            Filter::Energy(EnergyFilter::new(vec![0.0, 1.0, 2.0, 3.0])),
            Filter::Mesh(MeshFilter::new(RegularRectangularMesh::new(
                [0.0; 3],
                [2.0, 1.0, 1.0],
                [2, 1, 1],
            ))),
        ];
        let bins = tally.num_bins();
        // Sparse, uneven scores: about a third of the bins each history.
        let score = |h: usize, bin: usize| match (h * 7919 + bin * 104729) % 101 {
            r if r < 34 => 1.0 + r as f64 * (1.0 + bin as f64),
            _ => 0.0,
        };
        let run = |histories: std::ops::Range<usize>| {
            let mut state =
                WelfordWorkerState::new(&[bins]).with_mesh_sums(&[tally.mesh_sum_axes()]);
            for h in histories {
                for bin in (0..bins).filter(|&bin| score(h, bin) != 0.0) {
                    state.add_contribution(0, bin, score(h, bin));
                }
                state.finish_history();
            }
            state.finalize().per_tally.remove(0)
        };
        let mut pooled = run(0..15);
        pooled.combine(&run(15..HISTORIES)).unwrap();
        tally.install_finalized(pooled);

        let choices = |n: usize| (0..n).map(Some).chain([None]);
        for (parent, energy) in choices(2).flat_map(|p| choices(3).map(move |e| (p, e))) {
            let (std, rel) = tally.mesh_sum_errors(None, 1, parent, energy).unwrap();
            for voxel in 0..2 {
                let sums: Vec<f64> = (0..HISTORIES)
                    .map(|h| {
                        (0..6)
                            .filter(|i| parent.is_none_or(|p| p == i / 3))
                            .filter(|i| energy.is_none_or(|e| e == i % 3))
                            .map(|i| score(h, 12 + 2 * i + voxel))
                            .sum()
                    })
                    .collect();
                let n = HISTORIES as f64;
                let mean = sums.iter().sum::<f64>() / n;
                let m2: f64 = sums.iter().map(|s| (s - mean).powi(2)).sum();
                let want = (m2 / ((n - 1.0) * n)).sqrt();
                assert!(want > 0.0);
                assert!(
                    (std[voxel] / want - 1.0).abs() < 1e-12,
                    "{parent:?} {energy:?}"
                );
                assert!((rel[voxel] * mean / want - 1.0).abs() < 1e-12);
            }
        }
    }
}
