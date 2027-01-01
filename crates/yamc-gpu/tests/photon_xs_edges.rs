//! The GPU photon grid holds every subshell edge as a pair of points, so the
//! kernel's interpolation never spans an edge.
//!
//! Host only: these read the packed arrays the way the kernel does (a
//! lower-bound search, then linear in ln E) and compare them with the CPU's
//! cross sections either side of each edge. No GPU adapter is needed.
//!
//! Iron is the material's first element, so its grid is the master grid and
//! tungsten's edges fall inside iron's grid intervals: the case a grid of one
//! element's points could not represent at all.

use std::sync::Arc;

use yamc_element::photon::{get_or_load_element, PhotonInteraction};
use yamc_gpu::photon::xs::atomic_relaxation_xs::{
    extract_atomic_relaxation_for_gpu, CLOSED_SHELL_LN_XS,
};
use yamc_gpu::photon::xs::photon_xs::{extract_photon_material_xs, is_below_edge};

type Material = Vec<(String, Arc<PhotonInteraction>, f64)>;

fn element(symbol: &str) -> Option<Arc<PhotonInteraction>> {
    let path = yamc_test_cache::element(symbol)?;
    Some(get_or_load_element(symbol, &path).expect("the photon fixture loads"))
}

fn iron_tungsten() -> Option<Material> {
    Some(vec![
        ("Fe".to_string(), element("Fe")?, 0.08),
        ("W".to_string(), element("W")?, 0.02),
    ])
}

/// Each subshell edge of `el`, in ln E. An edge on the element's first grid
/// point is not a step on that grid and is left out, as the grid builder
/// leaves it single.
fn edges(el: &PhotonInteraction) -> Vec<f64> {
    el.shells
        .iter()
        .filter(|shell| shell.threshold > 0)
        .map(|shell| el.energy[shell.threshold])
        .collect()
}

/// The kernel's read of `values` at `log_e`.
fn kernel_lookup(grid: &[f64], values: &[f64], log_e: f64) -> f64 {
    let idx_hi = grid
        .partition_point(|&g| g < log_e)
        .clamp(1, grid.len() - 1);
    let idx_lo = idx_hi - 1;
    let frac = (log_e - grid[idx_lo]) / (grid[idx_hi] - grid[idx_lo]);
    values[idx_lo] + (values[idx_hi] - values[idx_lo]) * frac
}

/// A failure means an edge is held once (or not at all), so the kernel
/// interpolates across it.
#[test]
fn every_subshell_edge_is_a_pair_of_grid_points() {
    let Some(mat) = iron_tungsten() else {
        eprintln!("skip: Fe and W photon fixtures absent");
        return;
    };
    let xs = extract_photon_material_xs(std::slice::from_ref(&mat));
    let grid = &xs.log_energy_grid;
    assert!(grid.windows(2).all(|w| w[0] <= w[1]), "the grid is sorted");

    let mut distinct: Vec<f64> = mat.iter().flat_map(|(_, el, _)| edges(el)).collect();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    let iron = &mat[0].1.energy;
    let added = distinct.iter().filter(|e| !iron.contains(e)).count();
    assert_eq!(
        grid.len(),
        iron.len() + added + distinct.len(),
        "the grid is iron's points, the edges iron lacks, and a second point per edge"
    );

    for (symbol, el, _) in &mat {
        for e in edges(el) {
            let held = grid.iter().filter(|&&g| g == e).count();
            assert_eq!(
                held,
                2,
                "{symbol} edge at {:.2} eV is held {held} times",
                e.exp()
            );
            let i = grid.partition_point(|&g| g < e);
            assert!(is_below_edge(grid, i), "{symbol} edge at {:.2} eV", e.exp());
            assert!(
                !is_below_edge(grid, i + 1),
                "{symbol} edge at {:.2} eV",
                e.exp()
            );
        }
    }
}

/// A failure means the GPU's photoelectric cross section is smeared across an
/// edge: on the wrong side of the jump just below or just above it.
///
/// Read a millionth of the adjacent grid interval either side of each edge.
/// There the kernel's linear interpolation and the CPU's log-log one differ by
/// at most that share of the interval's change, so the error allowed is a
/// share of the largest value around the edge rather than of the value read:
/// the published data starts each subshell at zero on its edge, so just
/// above an edge where no other shell is open the CPU's value is zero.
#[test]
fn photoelectric_either_side_of_each_edge_matches_the_cpu() {
    let Some(mat) = iron_tungsten() else {
        eprintln!("skip: Fe and W photon fixtures absent");
        return;
    };
    let xs = extract_photon_material_xs(std::slice::from_ref(&mat));
    let grid = &xs.log_energy_grid;
    let cpu = |log_e: f64| -> f64 {
        mat.iter()
            .map(|(_, el, density)| density * el.calculate_xs_ln(log_e.exp(), log_e).photoelectric)
            .sum()
    };

    for (symbol, el, _) in &mat {
        for e in edges(el) {
            let lower = grid.partition_point(|&g| g < e);
            if lower == 0 || lower + 2 >= grid.len() {
                continue;
            }
            let (before, after) = (grid[lower - 1], grid[lower + 2]);
            let below = e - (1e-6 * (e - before)).max(1e-12);
            let above = e + (1e-6 * (after - e)).max(1e-12);
            let scale = [before, below, e, after]
                .into_iter()
                .map(cpu)
                .fold(0.0, f64::max);
            for (side, log_e) in [("below", below), ("above", above)] {
                let gpu = kernel_lookup(grid, &xs.xs_photoelectric, log_e);
                let want = cpu(log_e);
                assert!(
                    (gpu - want).abs() <= 1e-4 * scale,
                    "{symbol} edge at {:.2} eV, just {side}: GPU {gpu:.6e}, CPU {want:.6e}, \
                     values around the edge up to {scale:.6e}",
                    e.exp()
                );
            }
        }
    }
}

/// A failure means the GPU can pick a subshell below its own edge.
///
/// At the lower point of each of tungsten's edge pairs the shell is absent
/// ([`CLOSED_SHELL_LN_XS`]), and at the upper point it is the CPU's own value
/// on the edge.
#[test]
fn a_subshell_is_absent_at_the_lower_point_of_its_own_edge() {
    let Some(mat) = iron_tungsten() else {
        eprintln!("skip: Fe and W photon fixtures absent");
        return;
    };
    let xs = extract_photon_material_xs(std::slice::from_ref(&mat));
    let grid = &xs.log_energy_grid;
    let n_grid = grid.len();
    let ar = extract_atomic_relaxation_for_gpu(std::slice::from_ref(&mat), grid);
    let stride = ar.pe_subshell_xs_log.len() / (mat.len() * n_grid);

    let (slab, w) = (1, &mat[1].1);
    assert!(stride >= w.shells.len(), "the pack keeps every W subshell");
    for (s, shell) in w.shells.iter().enumerate() {
        if shell.threshold == 0 {
            continue;
        }
        let e = w.energy[shell.threshold];
        let lower = grid.partition_point(|&g| g < e);
        let at = |i: usize| ar.pe_subshell_xs_log[(slab * n_grid + i) * stride + s];
        assert_eq!(
            at(lower),
            CLOSED_SHELL_LN_XS,
            "W shell {s} is present below its edge at {:.2} eV",
            e.exp()
        );
        assert_eq!(
            at(lower + 1),
            shell.cross_section[0],
            "W shell {s} on its edge at {:.2} eV",
            e.exp()
        );
    }
}
