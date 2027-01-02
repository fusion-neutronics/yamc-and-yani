use hdf5_pure::{AttrValue, File, Group, LinkOrder, LinkTarget, SoftLink};
use tempfile::TempDir;
use yamc::geo::{BoundingBox, VoxelGrid};
use yamc_source::source::{ParticleSource, Source};
use yamc_tallies::filter::Filter;
use yamc_tallies::score::{FluxScore, HeatingScore, Score};
use yamc_tallies::welford::WelfordWorkerState;
use yamc_tallies::{CylindricalMesh, EnergyFilter, MeshFilter, RegularRectangularMesh, Tally};

use super::*;

/// Two voxels of 4 cm3 each.
fn mesh() -> RegularRectangularMesh {
    RegularRectangularMesh::new([0.0; 3], [4.0, 2.0, 1.0], [2, 1, 1])
}

/// A tally on [`mesh`] in two energy bins, of a score in every bin per
/// history, `[score][energy][voxel]`.
fn tally(scores: Vec<Score>, histories: &[&[f64]], summed: bool) -> Tally {
    let mut tally = Tally::new();
    tally.scores = scores;
    tally.filters = vec![
        Filter::Energy(EnergyFilter::new(vec![0.0, 1.0e6, 2.0e7])),
        Filter::Mesh(MeshFilter::new(mesh())),
    ];
    let axes = tally.mesh_sum_axes().filter(|_| summed);
    let mut state = WelfordWorkerState::new(&[tally.num_bins()]).with_mesh_sums(&[axes]);
    for history in histories {
        for (bin, &score) in history.iter().enumerate() {
            state.add_contribution(0, bin, score);
        }
        state.finish_history();
    }
    tally.install_finalized(state.finalize().per_tally.remove(0));
    tally
}

fn flux_tally(summed: bool) -> Tally {
    // The two energies of the first voxel cancel, those of the second add.
    let histories: [&[f64]; 2] = [&[8.0, 0.0, 0.0, 0.0], &[0.0, 8.0, 8.0, 8.0]];
    tally(vec![Score::Flux(FluxScore)], &histories, summed)
}

/// Write a file and read its `VTKHDF` group.
fn written(write: impl FnOnce(&std::path::Path) -> Result<()>) -> (TempDir, File) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("new/file.vtkhdf");
    write(&path).unwrap();
    let file = File::open(&path).unwrap();
    (directory, file)
}

fn values(file: &File, path: &str) -> Vec<f64> {
    let dataset = file.dataset(&format!("VTKHDF/{path}")).unwrap();
    dataset.read().unwrap()
}

fn arrays(group: &Group) -> Vec<String> {
    let mut names = group.datasets().unwrap();
    names.sort();
    names
}

fn error(result: Result<()>) -> String {
    result.unwrap_err().to_string()
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-12, "{actual:?} is not {expected:?}");
    }
}

#[test]
fn a_sum_over_energy_has_the_error_of_the_correlated_sum() {
    let (_directory, file) = written(|path| {
        write_tally(
            path,
            &flux_tally(true),
            &TallyArrays::default(),
            true,
            1.0,
            "cm",
        )
    });
    // Per history, 8 and 8 in voxel 0, 0 and 16 in voxel 1, over 4 cm3.
    close(&values(&file, "CellData/flux_mean"), &[2.0, 2.0]);
    close(
        &values(&file, "CellData/flux_standard_deviation"),
        &[0.0, 2.0],
    );
    close(&values(&file, "CellData/flux_relative_error"), &[0.0, 1.0]);
}

#[test]
fn a_sum_whose_spread_was_not_recorded_has_a_mean_only() {
    let tally = flux_tally(false);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("sum.vtkhdf");
    let all = TallyArrays::default();
    let result = write_tally(&path, &tally, &all, true, 1.0, "cm");
    assert!(matches!(result, Err(Error::Unsupported(m)) if m.contains("GPU")));
    assert!(!path.exists());

    let mean = TallyArrays {
        datasets: Some(vec!["mean".to_string()]),
        ..all
    };
    write_tally(&path, &tally, &mean, true, 1.0, "cm").unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        arrays(&file.group("VTKHDF/CellData").unwrap()),
        ["flux_mean"]
    );
}

#[test]
fn energy_bins_are_written_apart_with_their_edges() {
    let per_energy = TallyArrays {
        sum_energy: false,
        ..TallyArrays::default()
    };
    // Single bins have errors of their own.
    let (_directory, file) =
        written(|path| write_tally(path, &flux_tally(false), &per_energy, false, -2.0, "cm"));
    close(&values(&file, "CellData/flux_E0_mean"), &[-8.0, -8.0]);
    close(&values(&file, "CellData/flux_E1_mean"), &[-8.0, -8.0]);
    close(
        &values(&file, "CellData/flux_E1_standard_deviation"),
        &[8.0, 8.0],
    );
    close(
        &values(&file, "CellData/flux_E1_relative_error"),
        &[1.0, 1.0],
    );
    let attributes = file
        .dataset("VTKHDF/CellData/flux_E1_mean")
        .unwrap()
        .attrs();
    let attributes = attributes.unwrap();
    assert!(matches!(attributes["energy_low_eV"], AttrValue::F64(e) if e == 1.0e6));
    assert!(matches!(attributes["energy_high_eV"], AttrValue::F64(e) if e == 2.0e7));
}

#[test]
fn scores_are_picked_by_index_or_name() {
    let scores = vec![Score::Flux(FluxScore), Score::Heating(HeatingScore)];
    let histories: [&[f64]; 1] = [&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]];
    let tally = tally(scores, &histories, false);
    let picked = |scores| TallyArrays {
        scores: Some(scores),
        datasets: Some(vec!["mean".to_string()]),
        ..TallyArrays::default()
    };
    for key in [ScoreKey::Index(1), ScoreKey::Name("heating".to_string())] {
        let arrays_picked = picked(vec![key]);
        let (_directory, file) =
            written(|path| write_tally(path, &tally, &arrays_picked, false, 1.0, "cm"));
        let cell_data = file.group("VTKHDF/CellData").unwrap();
        assert_eq!(arrays(&cell_data), ["heating_mean"]);
        close(&values(&file, "CellData/heating_mean"), &[12.0, 14.0]);
    }

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("refused.vtkhdf");
    let refused = |arrays: &TallyArrays| error(write_tally(&path, &tally, arrays, true, 1.0, "cm"));
    for index in [-1, 2] {
        let message = refused(&picked(vec![ScoreKey::Index(index)]));
        assert_eq!(message, format!("Score index {index} out of range (0..1)"));
    }
    let message = refused(&picked(vec![ScoreKey::Name("fission".to_string())]));
    assert_eq!(message, "Score 'fission' not found in tally");
    let message = refused(&TallyArrays {
        datasets: Some(vec!["median".to_string()]),
        ..TallyArrays::default()
    });
    assert_eq!(message, "Unknown value type 'median'");
    assert!(!path.exists());
}

#[test]
fn tallies_with_no_mesh_paraview_can_show_are_refused() {
    let write = |filters| {
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        tally.filters = filters;
        let path = std::path::Path::new("never written");
        write_tally(path, &tally, &TallyArrays::default(), true, 1.0, "cm")
    };
    assert_eq!(error(write(vec![])), "Tally must have a mesh set");
    let edges = |last| vec![0.0, last];
    let mesh = CylindricalMesh::new(
        [0.0; 3],
        edges(1.0),
        edges(std::f64::consts::TAU),
        edges(1.0),
    );
    let result = write(vec![Filter::Mesh(MeshFilter::new_cylindrical(mesh))]);
    assert!(matches!(result, Err(Error::Unsupported(m)) if m.contains("cylindrical")));
}

#[test]
fn the_length_unit_scales_positions_and_not_values() {
    let write = |unit: &'static str| {
        let tally = flux_tally(true);
        written(move |path| write_tally(path, &tally, &TallyArrays::default(), true, 1.0, unit))
    };
    let (_in_cm, cm) = write("cm");
    let (_in_mm, mm) = write("mm");
    let spacing = |file: &File| match &file.group("VTKHDF").unwrap().attrs().unwrap()["Spacing"] {
        AttrValue::F64Array(spacing) => spacing.clone(),
        other => panic!("Spacing is {other:?}"),
    };
    close(&spacing(&cm), &[2.0, 2.0, 1.0]);
    close(&spacing(&mm), &[20.0, 20.0, 10.0]);
    let mean = "CellData/flux_mean";
    assert_eq!(values(&cm, mean), values(&mm, mean));

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("inch.vtkhdf");
    let all = TallyArrays::default();
    let message = error(write_tally(
        &path,
        &flux_tally(true),
        &all,
        true,
        1.0,
        "inch",
    ));
    assert!(
        message.starts_with("length_unit must be one of"),
        "{message}"
    );
}

#[test]
fn voxels_are_numbered_x_first() {
    let bounds = BoundingBox::new([0.0; 3], [2.0, 3.0, 4.0]);
    let grid = VoxelGrid::fit(&bounds, 24).unwrap();
    let position = |p: (f64, f64, f64)| p.0 > 1.0 && p.1 < 1.0 && p.2 < 1.0;
    let block = Block::region(&bounds, 24, position).unwrap();
    let (_directory, file) = written(|path| write_blocks(path, vec![block], "cm"));
    let dataset = file.dataset("VTKHDF/CellData/region").unwrap();
    let [nx, ny, nz] = grid.shape;
    assert_eq!(dataset.shape().unwrap(), [nz as u64, ny as u64, nx as u64]);
    let inside: Vec<i32> = dataset.read().unwrap();
    assert_eq!((inside[0], inside[nx - 1]), (0, 1));
    assert_eq!(inside[nx * ny - 1], 0);
}

#[test]
fn an_unbounded_region_and_an_unknown_array_are_refused() {
    let unbounded = BoundingBox::new([f64::NEG_INFINITY; 3], [1.0; 3]);
    assert!(Block::region(&unbounded, 27, |_| true).is_err());
    let bounds = BoundingBox::new([0.0; 3], [1.0; 3]);
    let named = ["density".to_string()];
    assert!(Block::ids("Cell", &bounds, 27, Some(&named), |_| [1, 1]).is_err());
}

#[test]
fn source_points_are_shared_out_by_strength() {
    let source = |strength| {
        ParticleSource::Neutron(Source {
            strength,
            ..Source::new()
        })
    };
    let sources = [source(0.0), source(1.0)];
    let block = Block::source(&sources, 50).unwrap();
    let (_directory, file) = written(|path| write_blocks(path, vec![block], "cm"));
    let ids = file.dataset("VTKHDF/PointData/source_id").unwrap();
    assert_eq!(ids.read::<i32>().unwrap(), [1; 50]);
    assert!(Block::source(&sources[..1], 5).is_err());
}

#[test]
fn a_collection_links_to_its_blocks_in_the_order_given() {
    let bounds = BoundingBox::new([0.0; 3], [2.0; 3]);
    let geometry = || Block::ids("Cell", &bounds, 8, None, |_| [1, 2]).unwrap();
    let source = || Block::source(&[ParticleSource::Neutron(Source::new())], 5).unwrap();
    for (blocks, order) in [
        (vec![geometry(), source()], ["geometry", "source"]),
        (vec![source(), geometry()], ["source", "geometry"]),
    ] {
        let (_directory, file) = written(|path| write_blocks(path, blocks, "cm"));
        let root = file.group("VTKHDF").unwrap();
        let assembly = root.group("Assembly").unwrap();
        let links = assembly.links_in_order(LinkOrder::CreationOrder);
        let links: Vec<_> = links.unwrap().map(|link| link.unwrap()).collect();
        let expected = order.map(|name| {
            let target = SoftLink::new(&format!("/VTKHDF/{name}")).unwrap();
            (name.to_string(), LinkTarget::Soft(target))
        });
        let found = links
            .iter()
            .map(|link| (link.name().to_string(), link.target().clone()));
        assert_eq!(found.collect::<Vec<_>>(), expected);
        // A link leads to the block's own data.
        let ids: Vec<i32> = (file
            .dataset("VTKHDF/Assembly/geometry/CellData/cell_id")
            .unwrap())
        .read()
        .unwrap();
        assert_eq!(ids, [1; 8]);
    }
}

#[test]
fn no_blocks_and_two_of_a_kind_are_refused() {
    let bounds = BoundingBox::new([0.0; 3], [1.0; 3]);
    let region = || Block::region(&bounds, 8, |_| true).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("refused.vtkhdf");
    for blocks in [vec![], vec![region(), region()]] {
        let message = error(write_blocks(&path, blocks, "cm"));
        assert!(message.contains("one block or more"), "{message}");
        assert!(!path.exists());
    }
}
