//! ENDF/B-VIII.1 Ac225's MF=31, converted and read back, fielded and drawn as
//! the transport replica weights draw it.

use std::collections::BTreeMap;

use yamc_nuclide::arrow::covariance_arrow::read_nubar_covariance;
use yani_transmute::covariance_fold::{nubar_change, nubar_field};
use yani_transmute::covariance_sample::Sampler;

/// MF=31 MT=452 an NC block (the sum of 455 and 456), MT=455 an LB=1 block
/// and MT=456 an LB=5 block.
const AC225_ENDF: &[u8] = include_bytes!("../../endf/fixtures/n-089_Ac_225_mf31_mf35.endf.xz");

#[test]
fn ac225_nubar_moves_by_its_components_with_their_stated_variance() {
    let tmp = tempfile::tempdir().expect("temp dir");
    let path = tmp.path().join("Ac225.endf");
    let mut raw = Vec::new();
    lzma_rs::xz_decompress(&mut &AC225_ENDF[..], &mut raw).expect("fixture decompresses");
    std::fs::write(&path, raw).expect("fixture writes");
    let material = endf::Material::from_file(&path).expect("evaluation parses");
    assert!(
        yamc_convert::nubar_covariance::write_nubar_covariance(&material, tmp.path())
            .expect("writes")
    );
    let blocks = read_nubar_covariance(tmp.path(), "Ac225")
        .expect("reads")
        .expect("the file is there");

    let field = nubar_field(&blocks).expect("455 and 456 expand");
    // The NC block on 452 adds no cells of its own.
    assert!(field
        .relative_cells
        .iter()
        .chain(&field.absolute_cells)
        .all(|c| c.mt == 455 || c.mt == 456));
    assert!(field.relative_cells.iter().any(|c| c.mt == 455));
    assert!(field.relative_cells.iter().any(|c| c.mt == 456));

    // At an energy inside both, the drawn change's variance is the one the
    // field states for its components, each weighted by its share of nubar.
    let e = 1.0e6;
    let (nu, nu_d) = (2.6, 0.03);
    let cell = |mt: i32| {
        field
            .relative_cells
            .iter()
            .position(|c| c.mt == mt && c.lo <= e && e < c.hi)
            .expect("a cell holds the energy")
    };
    let n = field.relative_cells.len();
    let (d, p) = (cell(455), cell(456));
    let cov = |a: usize, b: usize| field.relative[a * n + b];
    let (wd, wp) = (nu_d / nu, (nu - nu_d) / nu);
    let want = wd * wd * cov(d, d) + wp * wp * cov(p, p) + 2.0 * wd * wp * cov(d, p);
    assert!(want > 0.0);

    let key = "Ac225 MF=31".to_string();
    let sampler = Sampler::new(&BTreeMap::from([(key.clone(), field.clone())]), &[]);
    let draws = 4000;
    let changes: Vec<f64> = (0..draws)
        .map(|k| {
            let draw = sampler.draw(11, k);
            let relative = draw.relative(&key).expect("drawn");
            nubar_change(&field, relative, &[], e, nu, nu_d)
        })
        .collect();
    let mean = changes.iter().sum::<f64>() / draws as f64;
    let var = changes.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / (draws - 1) as f64;
    // Four thousand draws know a variance to about 2 %, and a lognormal draw
    // of a few-percent sigma adds about as much.
    assert!(
        (var / want - 1.0).abs() < 0.1,
        "sampled variance {var} against stated {want}"
    );
}
