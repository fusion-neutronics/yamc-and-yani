use super::*;

impl Tally {
    /// Standard and relative errors for a sum over energy or parent bins,
    /// separately for each voxel. A snapshot must never read a later run.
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
        let live_mean;
        let live_products;
        let (means, products, histories, agg) = match result {
            Some(r) => (&r.mean, r.comoment.as_ref(), r.n_histories, r.agg),
            None => {
                live_mean = self.get_mean();
                live_products = self.get_comoment();
                (
                    &live_mean,
                    live_products.as_ref(),
                    self.get_n_histories(),
                    self.get_agg(),
                )
            }
        };
        let products = products.ok_or(MISSING_MESH_COVARIANCE)?;
        if means.len() != self.num_bins()
            || products.len() != crate::welford::packed_row(means.len(), means.len())
        {
            return Err("mesh covariance does not match the tally bins".into());
        }
        if histories < 2 {
            return Err("a mesh uncertainty needs at least two histories".into());
        }
        let n = histories as f64;
        let scale = result.map_or(&[][..], |r| r.normalisation.scale.as_slice());
        let mut std = Vec::with_capacity(self.num_mesh_bins());
        let mut rel = Vec::with_capacity(self.num_mesh_bins());
        for voxel in 0..self.num_mesh_bins() {
            let mean = offsets.iter().map(|i| means[i + voxel]).sum::<f64>();
            let m2 = if offsets.len() == means.len() && agg.n == histories {
                // The whole-tally moment avoids cancellation for nearly constant totals.
                agg.m2
            } else {
                let mut squares = 0.0;
                for (k, &i) in offsets.iter().enumerate() {
                    let row = crate::welford::packed_row(i + voxel, means.len());
                    squares += products[row];
                    for &j in &offsets[k + 1..] {
                        squares += 2.0 * products[row + j - i];
                    }
                }
                squares - n * mean * mean
            };
            let error = (m2 / ((n - 1.0) * n)).max(0.0).sqrt();
            // At fixed score and voxel all parent/energy bins share a scale.
            let factor = match scale {
                [] => 1.0,
                [s] => *s,
                _ => scale[offsets[0] + voxel],
            };
            std.push(error * factor.abs());
            rel.push(if mean == 0.0 { 0.0 } else { error / mean.abs() });
        }
        Ok((std, rel))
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
        let mesh_filter = self.get_mesh_filter().ok_or("Tally has no MeshFilter")?;
        let mesh = mesh_filter
            .rectangular_mesh()
            .ok_or("extract_mesh_slice requires a rectangular mesh")?;

        let (_, h_size, _) = Self::slice_geometry(basis, mesh.shape())?;
        let fixed_index = Self::slice_bin(mesh, basis, slice_coord)?;

        // Reuse the multi-slice extractor (single slice) and reshape the
        // flat row-major buffer into the `Vec<Vec<f64>>` grid this
        // function's callers expect.
        let slices = self.extract_mesh_slices_from(
            result,
            basis,
            &[fixed_index],
            score_index,
            energy_index,
            value_type,
        )?;
        let (_, flat) = slices
            .into_iter()
            .next()
            .ok_or("extract_mesh_slice produced no slice")?;

        let values_2d = flat
            .chunks(h_size)
            .map(|row| row.to_vec())
            .collect::<Vec<_>>();

        Ok(values_2d)
    }

    /// The mesh bin along the axis `basis` holds fixed that `slice_coord` (the
    /// mesh centre when `None`) falls in.
    pub fn slice_bin(
        mesh: &crate::RegularRectangularMesh,
        basis: &str,
        slice_coord: Option<f64>,
    ) -> Result<usize, String> {
        let dim = mesh.shape();
        let (axis, _, _) = Self::slice_geometry(basis, dim)?;
        let (lower, upper) = (mesh.lower_left()[axis], mesh.upper_right()[axis]);
        let coord = slice_coord.unwrap_or((lower + upper) / 2.0);
        if !(lower..upper).contains(&coord) {
            return Err(format!(
                "slice_coord {coord:.4} is outside mesh bounds [{lower:.4}, {upper:.4})"
            ));
        }
        let bin = ((coord - lower) / mesh.width()[axis]).floor() as usize;
        Ok(bin.min(dim[axis] - 1))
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
        let mesh_filter = self.get_mesh_filter().ok_or("Tally has no MeshFilter")?;
        let mesh = mesh_filter
            .rectangular_mesh()
            .ok_or("extract_mesh_slices requires a rectangular mesh")?;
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
    use crate::welford::{packed_row, AggMoments, ScorePdf, WelfordTallyStats};
    use crate::{EnergyFilter, FluxScore, Score, Tally};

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
        let n = histories.len() as f64;
        let mean: Vec<f64> = (0..4)
            .map(|i| histories.iter().map(|h| h[i]).sum::<f64>() / n)
            .collect();
        let m2 = (0..4)
            .map(|i| histories.iter().map(|h| (h[i] - mean[i]).powi(2)).sum())
            .collect();
        let mut products = vec![0.0; packed_row(4, 4)];
        for h in histories {
            for i in 0..4 {
                for j in i..4 {
                    products[packed_row(i, 4) + j - i] += h[i] * h[j];
                }
            }
        }
        tally.install_finalized(WelfordTallyStats {
            mean,
            m2,
            m3: Vec::new(),
            m4: Vec::new(),
            n_histories: histories.len() as u64,
            agg: AggMoments::ZERO,
            score_pdf: ScorePdf::default(),
            comoment: Some(products),
            replicas: None,
        });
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
}
