//! End-to-end test for the GPU bremsstrahlung (TTB) data path.
//!
//! When `Model::ensure_photon_data_for_gpu` runs on a model with
//! `electron_treatment = Ttb` and `transport_secondary_photons = true`, every
//! material should end up with a populated `material.ttb`.
//!
//! This test stands up an Fe broomstick (same shape as the verification
//! notebook), runs the GPU photon prep, and asserts that the iron's tables are
//! made and are what the photon kernel is given.
//!
//! No GPU kernel involved; the test passes on hosts without a Vulkan adapter
//! (we don't call `run_on_gpu`).

#![cfg(feature = "gpu")]

use crate::common::setup::{nuclide_material, point_photons, read_data};
use std::sync::Arc;

use yamc::geo::{BoundaryType, Surface, SurfaceKind};
use yamc::geo::{HalfspaceType, Region};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::gpu::translate_photon::translate_photon_for_gpu;
use yamc::model::Model;

fn fe_broomstick(ttb_on: bool) -> Model {
    let cylinder = Surface {
        surface_id: Some(1),
        kind: SurfaceKind::Cylinder {
            axis: [0.0, 0.0, 1.0],
            origin: [0.0, 0.0, 0.0],
            radius: 1.0,
        },
        boundary: BoundaryType::Vacuum,
        name: None,
    };
    let z_bot = Surface {
        surface_id: Some(2),
        kind: SurfaceKind::Plane {
            a: 0.0,
            b: 0.0,
            c: 1.0,
            d: -50.0,
        },
        boundary: BoundaryType::Vacuum,
        name: None,
    };
    let z_top = Surface {
        surface_id: Some(3),
        kind: SurfaceKind::Plane {
            a: 0.0,
            b: 0.0,
            c: 1.0,
            d: 50.0,
        },
        boundary: BoundaryType::Vacuum,
        name: None,
    };
    let region = Region::new_from_halfspace(HalfspaceType::Below(Arc::new(cylinder)))
        .intersection(&Region::new_from_halfspace(HalfspaceType::Above(Arc::new(
            z_bot,
        ))))
        .intersection(&Region::new_from_halfspace(HalfspaceType::Below(Arc::new(
            z_top,
        ))));

    let mut material = nuclide_material("Fe56", 7.874);
    material.set_material_id(1);
    material.set_temperature("294");
    read_data(
        &mut material,
        &[("Fe56", "tests/Fe56.arrow")],
        &[("Fe", "tests/Fe.arrow")],
    );
    let cell = Cell::new(Some(1), region, Some("fe".into()), Some(0));
    let geometry = Geometry::new(vec![cell.clone()], vec![Arc::new(material)]).unwrap();
    let source = point_photons(1.0e6_f64);

    let mut model = Model::new(geometry, vec![source], vec![]);
    model.transport_secondary_photons = true;
    model.electron_treatment = if ttb_on {
        yamc::model::ElectronTreatment::Ttb
    } else {
        yamc::model::ElectronTreatment::Local
    };
    model
}

#[test]
fn gpu_prep_populates_material_ttb_when_enabled() {
    let mut model = fe_broomstick(true);
    model.ensure_photon_data_for_gpu().unwrap();

    // CPU's prep populates `material.ttb`; the GPU prep should now do
    // the same (and so the post-condition is identical).
    let mat = &model.geometry.materials()[0];
    assert!(
        mat.ttb.is_some(),
        "material.ttb should be Some after ensure_photon_data_for_gpu with ttb=true"
    );
    let ttb = mat.ttb.as_ref().unwrap();
    let last = ttb.energy.len() - 1;
    assert!(ttb.electron.emitted[last] > ttb.electron.emitted[last / 2]);
    // A positron radiates less than an electron.
    assert!(ttb.positron.emitted[last / 2] < ttb.electron.emitted[last / 2]);
}

#[test]
fn gpu_prep_skips_ttb_when_disabled() {
    let mut model = fe_broomstick(false);
    model.ensure_photon_data_for_gpu().unwrap();

    // With `electron_treatment = Local`, the prep should still
    // populate `cached_elements` (photon transport needs that) but
    // leave `material.ttb` alone.
    let mat = &model.geometry.materials()[0];
    assert!(mat.ttb.is_none(), "ttb should be None when disabled");
    assert!(
        !mat.cached_elements.is_empty(),
        "photon data should still load"
    );
}

#[test]
fn translate_packs_ttb_into_inputs_when_enabled() {
    let mut model = fe_broomstick(true);
    model.ensure_photon_data_for_gpu().unwrap();

    let inputs = translate_photon_for_gpu(&model).expect("translate ok");
    let ttb = model.geometry.materials()[0].ttb.as_ref().unwrap();
    assert_eq!(inputs.ttb.energy, ttb.energy);
    assert_eq!(inputs.ttb.share, ttb.share);
    assert_eq!(inputs.ttb.spectrum, ttb.spectrum);
    assert_eq!(inputs.ttb.peak, ttb.peak);
    let both = |a: &[f64], b: &[f64]| [a, b].concat();
    assert_eq!(
        inputs.ttb.rate,
        both(&ttb.electron.rate, &ttb.positron.rate)
    );
    assert_eq!(
        inputs.ttb.emitted,
        both(&ttb.electron.emitted, &ttb.positron.emitted)
    );
}

#[test]
fn translate_returns_empty_pack_when_ttb_disabled() {
    let mut model = fe_broomstick(false);
    model.ensure_photon_data_for_gpu().unwrap();

    let inputs = translate_photon_for_gpu(&model).expect("translate ok");
    // A single energy is how the kernel tells.
    assert_eq!(inputs.ttb.energy.len(), 1);
}
